#include <mma.h>

// Three TF32 products retain the leading F32 high/residual terms. This is a
// different numerical path, not a bit-exact F32 implementation.
using LokaiDeltaAccumulator = nvcuda::wmma::fragment<
    nvcuda::wmma::accumulator, 16, 16, 8, float>;

__device__ __forceinline__ void lokai_delta_mma_x3(
    LokaiDeltaAccumulator& acc, const float* a, int lda,
    const float* b, int ldb) {
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 8,
        nvcuda::wmma::precision::tf32, nvcuda::wmma::row_major> ah, al;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 8,
        nvcuda::wmma::precision::tf32, nvcuda::wmma::row_major> bh, bl;
    nvcuda::wmma::load_matrix_sync(ah, a, lda);
    nvcuda::wmma::load_matrix_sync(bh, b, ldb);
    #pragma unroll
    for (int i = 0; i < ah.num_elements; ++i) {
        const float value = ah.x[i];
        ah.x[i] = nvcuda::wmma::__float_to_tf32(value);
        al.x[i] = nvcuda::wmma::__float_to_tf32(__fsub_rn(value, ah.x[i]));
    }
    #pragma unroll
    for (int i = 0; i < bh.num_elements; ++i) {
        const float value = bh.x[i];
        bh.x[i] = nvcuda::wmma::__float_to_tf32(value);
        bl.x[i] = nvcuda::wmma::__float_to_tf32(__fsub_rn(value, bh.x[i]));
    }
    nvcuda::wmma::mma_sync(acc, al, bh, acc);
    nvcuda::wmma::mma_sync(acc, ah, bl, acc);
    nvcuda::wmma::mma_sync(acc, ah, bh, acc);
}

template <int V>
__device__ __forceinline__ void lokai_chunk_delta_tensor_body(
    const float* qkv, const float* workspace, float* state, float* core,
    unsigned long long rows, unsigned long long khs,
    unsigned long long vhs, unsigned long long modulo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int C = 16, THREADS = 256;
    const int tid = threadIdx.x, warp = tid >> 5, column = blockIdx.y * V;
    const unsigned long long vh = blockIdx.x;
    const unsigned long long kh = modulo ? vh % khs : vh / (vhs / khs);
    const unsigned long long kd = khs * 128, vd = vhs * 128, stride = kd * 2 + vd;
    const unsigned long long span = rows * vhs;
    const float* w = workspace;
    const float* u = w + span * 128;
    const float* m = u + span * 128;
    const float* gamma = m + span * C;
    const float* tail = gamma + span;
    __shared__ __align__(32) float s[128 * V];
    __shared__ __align__(32) float operand[C * 128];
    __shared__ __align__(32) float delta[C * V];
    __shared__ __align__(32) float prediction[C * V];
    for (int i = tid; i < 128 * V; i += THREADS)
        s[i] = state[vh * 128 * 128 + (i / V) * 128 + column + i % V];
    __syncthreads();
    for (unsigned long long start = 0; start < rows; start += C) {
        const int count = (int)((rows - start) < C ? rows - start : C);
        for (int i = tid; i < C * 128; i += THREADS)
            operand[i] = i / 128 < count ? w[(vh * rows + start + i / 128) * 128 + i % 128] : 0.f;
        __syncthreads();
        if (warp < V / 16) {
            LokaiDeltaAccumulator acc;
            nvcuda::wmma::fill_fragment(acc, 0.f);
            for (int k = 0; k < 128; k += 8)
                lokai_delta_mma_x3(acc, operand + k, 128, s + k * V + warp * 16, V);
            nvcuda::wmma::store_matrix_sync(prediction + warp * 16, acc, V, nvcuda::wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < C * V; i += THREADS)
            delta[i] = i / V < count ? u[(vh * rows + start + i / V) * 128 + column + i % V] - prediction[i] : 0.f;
        for (int i = tid; i < C * 128; i += THREADS) {
            const unsigned long long row = start + i / 128;
            operand[i] = i / 128 < count ? gamma[vh * rows + row] * qkv[row * stride + kh * 128 + i % 128] : 0.f;
        }
        __syncthreads();
        LokaiDeltaAccumulator result;
        nvcuda::wmma::fill_fragment(result, 0.f);
        if (warp < V / 16)
            for (int k = 0; k < 128; k += 8)
                lokai_delta_mma_x3(result, operand + k, 128, s + k * V + warp * 16, V);
        __syncthreads();
        for (int i = tid; i < C * C; i += THREADS)
            operand[i] = i / C < count ? m[(vh * rows + start + i / C) * C + i % C] : 0.f;
        __syncthreads();
        if (warp < V / 16) {
            for (int k = 0; k < C; k += 8)
                lokai_delta_mma_x3(result, operand + k, C, delta + k * V + warp * 16, V);
            nvcuda::wmma::store_matrix_sync(prediction + warp * 16, result, V, nvcuda::wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < C * V; i += THREADS)
            if (i / V < count) core[(start + i / V) * vd + vh * 128 + column + i % V] = prediction[i];
        for (int i = tid; i < 128 * C; i += THREADS) {
            const int row = i % C, key = i / C;
            operand[i] = row < count ? tail[vh * rows + start + row] * qkv[(start + row) * stride + kd + kh * 128 + key] : 0.f;
        }
        const float g = gamma[vh * rows + start + count - 1];
        for (int i = tid; i < 128 * V; i += THREADS) s[i] *= g;
        __syncthreads();
        // Each warp owns two disjoint state tiles; no host-visible carry.
        for (int tile = warp; tile < (128 / 16) * (V / 16); tile += THREADS / 32) {
            const int key = (tile / (V / 16)) * 16, value = (tile % (V / 16)) * 16;
            LokaiDeltaAccumulator acc;
            nvcuda::wmma::load_matrix_sync(acc, s + key * V + value, V, nvcuda::wmma::mem_row_major);
            for (int k = 0; k < C; k += 8)
                lokai_delta_mma_x3(acc, operand + key * C + k, C, delta + k * V + value, V);
            nvcuda::wmma::store_matrix_sync(s + key * V + value, acc, V, nvcuda::wmma::mem_row_major);
        }
        __syncthreads();
    }
    for (int i = tid; i < 128 * V; i += THREADS)
        state[vh * 128 * 128 + (i / V) * 128 + column + i % V] = s[i];
#endif
}

extern "C" __global__ void lokai_chunk_delta_carry16_tf32x3(
    const float* qkv, const float* workspace, float* state, float* core,
    unsigned long long rows, unsigned long long khs,
    unsigned long long vhs, unsigned long long modulo) {
    lokai_chunk_delta_tensor_body<16>(qkv, workspace, state, core, rows, khs, vhs, modulo);
}

extern "C" __global__ void lokai_chunk_delta_carry_tf32x3(
    const float* qkv, const float* workspace, float* state, float* core,
    unsigned long long rows, unsigned long long khs,
    unsigned long long vhs, unsigned long long modulo) {
    lokai_chunk_delta_tensor_body<32>(qkv, workspace, state, core, rows, khs, vhs, modulo);
}

extern "C" __global__ void lokai_chunk_delta_carry64_tf32x3(
    const float* qkv, const float* workspace, float* state, float* core,
    unsigned long long rows, unsigned long long khs,
    unsigned long long vhs, unsigned long long modulo) {
    lokai_chunk_delta_tensor_body<64>(qkv, workspace, state, core, rows, khs, vhs, modulo);
}
