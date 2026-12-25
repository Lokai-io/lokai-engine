// Chunk-local triangular delta solve; state orientation is [key, value].
// Decay intervals are products, never ratios of cumulative gates, so exact
// resets and underflow do not produce a division by zero.
extern "C" __global__ void lokai_chunk_delta_prepare_f32(
    const float* qkv, const float* alpha, const float* beta,
    const float* a, const float* dt, float* workspace,
    unsigned long long rows, unsigned long long khs,
    unsigned long long vhs, unsigned long long direct_a,
    unsigned long long modulo, unsigned long long policy) {
    constexpr int C = 16;
    const unsigned long long vh = blockIdx.x, start = blockIdx.y * C;
    const unsigned long long kh = modulo ? vh % khs : vh / (vhs / khs);
    const unsigned long long kd = khs * 128, vd = vhs * 128, qstride = kd * 2 + vd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float k[C][128], q[C][128];
    __shared__ float lower[C][C], b[C], decay[C], gamma[C];
    for (int i = 0; i < C; ++i) {
        const unsigned long long row = start + i;
        const bool valid = row < rows;
        k[i][tid] = valid ? qkv[row * qstride + kd + kh * 128 + tid] : 0.f;
        q[i][tid] = valid ? qkv[row * qstride + kh * 128 + tid] : 0.f;
    }
    if (tid < C) {
        const unsigned long long row = start + tid;
        float bv = 0.f, dv = 1.f;
        if (row < rows) lokai_linear_recurrent_gates(alpha[row * vhs + vh],
            beta[row * vhs + vh], a[vh], dt[vh], direct_a != 0, policy, bv, dv);
        b[tid] = bv; decay[tid] = dv;
    }
    __syncthreads();
    if (tid < C) {
        float product = 1.f;
        for (int j = 0; j <= tid; ++j) product *= decay[j];
        gamma[tid] = product;
    }
    const unsigned long long span = rows * vhs;
    float* ws_w = workspace;
    float* ws_u = ws_w + span * 128;
    float* ws_m = ws_u + span * 128;
    float* ws_gamma = ws_m + span * C;
    float* ws_tail = ws_gamma + span;
    for (int pair = warp; pair < C * C; pair += 4) {
        const int i = pair / C, j = pair % C;
        float kk = 0.f, qk = 0.f;
        #pragma unroll
        for (int x = 0; x < 4; ++x) {
            kk += k[i][lane + 32 * x] * k[j][lane + 32 * x];
            qk += q[i][lane + 32 * x] * k[j][lane + 32 * x];
        }
        for (int shift = 16; shift; shift >>= 1) {
            const float ks = __shfl_down_sync(0xffffffffU, kk, shift);
            const float qs = __shfl_down_sync(0xffffffffU, qk, shift);
            if (lane < shift) { kk += ks; qk += qs; }
        }
        if (lane == 0) {
            float interval = 1.f;
            for (int x = j + 1; x <= i; ++x) interval *= decay[x];
            lower[i][j] = j < i ? b[i] * interval * kk : 0.f;
            if (start + i < rows) ws_m[((vh * rows + start + i) * C) + j] =
                j <= i ? interval * qk : 0.f;
        }
    }
    __syncthreads();
    // Each channel solves its own triangular system. Solved values are private;
    // the shared lower triangle is complete at the preceding block barrier.
    float solved_w[C], solved_u[C];
    #pragma unroll
    for (int i = 0; i < C; ++i) {
        const unsigned long long row = start + i;
        float wi = b[i] * gamma[i] * k[i][tid];
        float ui = b[i] * (row < rows ? qkv[row * qstride + 2 * kd + vh * 128 + tid] : 0.f);
        #pragma unroll
        for (int j = 0; j < i; ++j) {
            wi -= lower[i][j] * solved_w[j];
            ui -= lower[i][j] * solved_u[j];
        }
        solved_w[i] = wi; solved_u[i] = ui;
    }
    #pragma unroll
    for (int i = 0; i < C; ++i) {
        const unsigned long long row = start + i, index = (vh * rows + row) * 128 + tid;
        if (row < rows) { ws_w[index] = solved_w[i]; ws_u[index] = solved_u[i]; }
    }
    if (tid < C && start + tid < rows) {
        const unsigned long long row = start + tid;
        const int count = (int)((rows - start) < C ? rows - start : C);
        float interval = 1.f;
        for (int j = tid + 1; j < count; ++j) interval *= decay[j];
        ws_gamma[vh * rows + row] = gamma[tid];
        ws_tail[vh * rows + row] = interval;
    }
}

extern "C" __global__ void lokai_chunk_delta_carry_f32(
    const float* qkv, const float* workspace, float* state, float* core,
    unsigned long long rows, unsigned long long khs,
    unsigned long long vhs, unsigned long long modulo) {
    constexpr int C = 16;
    const unsigned int lane = threadIdx.x & 31U, col = blockIdx.y * 4 + (threadIdx.x >> 5);
    const unsigned long long vh = blockIdx.x;
    const unsigned long long kh = modulo ? vh % khs : vh / (vhs / khs);
    const unsigned long long kd = khs * 128, vd = vhs * 128, stride = kd * 2 + vd;
    const unsigned long long base = vh * 128 * 128, span = rows * vhs;
    const float* w = workspace;
    const float* u = w + span * 128;
    const float* m = u + span * 128;
    const float* gamma = m + span * C;
    const float* tail = gamma + span;
    __shared__ float deltas[4][C];
    const unsigned int warp = threadIdx.x >> 5;
    float s[4];
    #pragma unroll
    for (int x = 0; x < 4; ++x) s[x] = state[base + (lane + 32 * x) * 128 + col];
    for (unsigned long long start = 0; start < rows; start += C) {
        #pragma unroll
        for (int i = 0; i < C; ++i) {
            const unsigned long long row = start + i;
            float prediction = 0.f;
            if (row < rows) {
                #pragma unroll
                for (int x = 0; x < 4; ++x)
                    prediction += s[x] * w[(vh * rows + row) * 128 + lane + 32 * x];
            }
            for (int shift = 16; shift; shift >>= 1) {
                const float ps = __shfl_down_sync(0xffffffffU, prediction, shift);
                if (lane < shift) prediction += ps;
            }
            if (lane == 0) deltas[warp][i] = row < rows
                ? u[(vh * rows + row) * 128 + col] - prediction : 0.f;
        }
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < C; ++i) {
            const unsigned long long row = start + i;
            if (row < rows) {
                float result = 0.f;
                #pragma unroll
                for (int x = 0; x < 4; ++x)
                    result += s[x] * qkv[row * stride + kh * 128 + lane + 32 * x];
                result *= gamma[vh * rows + row];
                if (lane <= i)
                    result += m[(vh * rows + row) * C + lane] * deltas[warp][lane];
                for (int shift = 16; shift; shift >>= 1) {
                    const float other = __shfl_down_sync(0xffffffffU, result, shift);
                    if (lane < shift) result += other;
                }
                if (lane == 0) core[row * vd + vh * 128 + col] = result;
            }
        }
        const int count = (int)((rows - start) < C ? rows - start : C);
        const float g = gamma[vh * rows + start + count - 1];
        #pragma unroll
        for (int x = 0; x < 4; ++x) s[x] *= g;
        #pragma unroll
        for (int i = 0; i < C; ++i) if (start + i < rows) {
            const unsigned long long row = start + i;
            const float value = deltas[warp][i] * tail[vh * rows + row];
            #pragma unroll
            for (int x = 0; x < 4; ++x)
                s[x] += qkv[row * stride + kd + kh * 128 + lane + 32 * x] * value;
        }
        __syncwarp();
    }
    #pragma unroll
    for (int x = 0; x < 4; ++x) state[base + (lane + 32 * x) * 128 + col] = s[x];
}
