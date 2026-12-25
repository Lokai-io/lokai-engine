// Two-dimensional recurrent-state candidate for the external Qwen3.5 linear-
// attention boundary. blockDim.x owns independent value columns while
// blockDim.y partitions the key-state reduction. Output RMS/gating remains a
// second grid with one block per (row, value head).

__device__ __constant__ unsigned long long lokai_linear_expf_table[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL,
    0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL,
    0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL,
    0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL,
    0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL,
    0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL,
    0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL,
    0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL,
    0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL
};

__device__ __forceinline__ double lokai_linear_double_from_bits(
    unsigned long long bits
) {
    union {
        unsigned long long bits;
        double value;
    } converted;
    converted.bits = bits;
    return converted.value;
}

__device__ __forceinline__ float lokai_linear_host_parity_expf(float x) {
    if (x != x) {
        return x + x;
    }
    if (x < -103.97208404541015625f) {
        return 0.0f;
    }
    if (x > 88.72283935546875f) {
        return __int_as_float(0x7f800000);
    }
    double xd = (double)x;
    double z = 46.166241308446828 * xd;
    long long k = __double2ll_rn(z);
    double kd = (double)k;
    double r = z - kd;
    unsigned long long ki = (unsigned long long)k;
    unsigned long long t = lokai_linear_expf_table[ki & 31ULL];
    t += ki << 47;
    double s = lokai_linear_double_from_bits(t);
    double p = fma(1.6938359250920212e-06, r, 0.00023459809789509004);
    double r2 = r * r;
    double y = fma(0.021660849396613134, r, 1.0);
    y = fma(p, r2, y);
    return (float)(y * s);
}

__device__ __forceinline__ void lokai_linear_recurrent_gates(
    float alpha, float beta, float a, float dt, bool direct_a,
    unsigned long long policy, float& beta_gate, float& decay_gate) {
    if ((policy & 2ULL) != 0ULL) { beta_gate = beta; decay_gate = alpha; return; }
    const float bx = fminf(60.0f, fmaxf(-60.0f, beta));
    const float be = (policy & 1ULL) != 0ULL ? lokai_linear_host_parity_expf(-bx) : expf(-bx);
    beta_gate = 1.0f / (1.0f + be);
    const float ax = fminf(60.0f, fmaxf(-60.0f, alpha + dt));
    const float av = direct_a ? a : -((policy & 1ULL) != 0ULL
        ? lokai_linear_host_parity_expf(fminf(60.0f, fmaxf(-60.0f, a)))
        : expf(fminf(60.0f, fmaxf(-60.0f, a))));
    const float ae = (policy & 1ULL) != 0ULL ? lokai_linear_host_parity_expf(ax) : expf(ax);
    const float log_gate = av * log1pf(ae);
    decay_gate = (policy & 1ULL) != 0ULL ? lokai_linear_host_parity_expf(log_gate) : expf(log_gate);
}

extern "C" __global__ void lokai_qwen35_prepare_recurrent_gates_f32(
    const float* alpha, const float* beta, const float* a, const float* dt,
    float* gates, unsigned long long rows, unsigned long long heads,
    unsigned long long direct_a, unsigned long long policy) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads) return;
    float b, d;
    lokai_linear_recurrent_gates(alpha[i], beta[i], a[i % heads], dt[i % heads],
        direct_a != 0ULL, policy, b, d);
    gates[i] = b; gates[rows * heads + i] = d;
}

// One warp owns a value column. Only four state values per lane remain live
// across the prompt; the state matrix is read/written at the boundaries only.
// Warp reduction changes the floating-point summation tree, not the recurrence.
template <bool WarpPrivateGates, bool PreparedGates = false>
__device__ __forceinline__ void lokai_linear_recurrent_register_warp_body(
    const float* qkv, const float* z, const float* alpha,
    const float* beta_projection, float* state, const float* a_state,
    const float* dt_bias, const float* linear_norm, float* core,
    unsigned long long rows, unsigned long long num_k_heads,
    unsigned long long num_v_heads, unsigned long long head_k_dim,
    unsigned long long head_v_dim, unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping, float eps,
    unsigned long long numeric_policy
) {
    (void)z; (void)linear_norm; (void)eps;
    if (head_k_dim != 128ULL || head_v_dim != 128ULL || blockDim.x != 128U) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int column = blockIdx.y * 4U + (threadIdx.x >> 5U);
    const unsigned long long vh = blockIdx.x;
    if (vh >= num_v_heads || column >= 128U) return;
    const unsigned long long kh = kv_head_modulo_mapping != 0ULL
        ? vh % num_k_heads : vh / (num_v_heads / num_k_heads);
    const unsigned long long key_dim = num_k_heads * 128ULL;
    const unsigned long long value_dim = num_v_heads * 128ULL;
    const unsigned long long qkv_dim = key_dim * 2ULL + value_dim;
    const unsigned long long state_base = vh * 128ULL * 128ULL;
    float local_state[4];
    #pragma unroll
    for (unsigned int i = 0; i < 4U; ++i) {
        local_state[i] = state[state_base + (lane + i * 32ULL) * 128ULL + column];
    }
    __shared__ float gates[2];
    for (unsigned long long row = 0; row < rows; ++row) {
        const float* input = qkv + row * qkv_dim;
        float beta_gate = 0.0f, decay_gate = 0.0f;
        if (WarpPrivateGates ? lane == 0U : threadIdx.x == 0U) {
            if (PreparedGates) {
                beta_gate = beta_projection[row * num_v_heads + vh];
                decay_gate = alpha[row * num_v_heads + vh];
            } else {
                lokai_linear_recurrent_gates(alpha[row * num_v_heads + vh],
                    beta_projection[row * num_v_heads + vh], a_state[vh], dt_bias[vh],
                    direct_ssm_a != 0ULL, numeric_policy, beta_gate, decay_gate);
            }
            if (!WarpPrivateGates) { gates[0] = beta_gate; gates[1] = decay_gate; }
        }
        if (WarpPrivateGates) {
            beta_gate = __shfl_sync(0xffffffffU, beta_gate, 0);
            decay_gate = __shfl_sync(0xffffffffU, decay_gate, 0);
        } else {
            __syncthreads();
            beta_gate = gates[0]; decay_gate = gates[1];
        }
        float keys[4], queries[4];
        float prediction = 0.0f;
        #pragma unroll
        for (unsigned int i = 0; i < 4U; ++i) {
            const unsigned long long kd = lane + i * 32ULL;
            keys[i] = input[key_dim + kh * 128ULL + kd];
            queries[i] = input[kh * 128ULL + kd];
            local_state[i] *= decay_gate;
            prediction += local_state[i] * keys[i];
        }
        for (unsigned int shift = 16U; shift != 0U; shift >>= 1U) {
            const float other = __shfl_down_sync(0xffffffffU, prediction, shift);
            if (lane < shift) prediction += other;
        }
        float delta = lane == 0U
            ? (input[2ULL * key_dim + vh * 128ULL + column] - prediction) * beta_gate
            : 0.0f;
        delta = __shfl_sync(0xffffffffU, delta, 0);
        float result = 0.0f;
        #pragma unroll
        for (unsigned int i = 0; i < 4U; ++i) {
            local_state[i] += keys[i] * delta;
            result += local_state[i] * queries[i];
        }
        for (unsigned int shift = 16U; shift != 0U; shift >>= 1U) {
            const float other = __shfl_down_sync(0xffffffffU, result, shift);
            if (lane < shift) result += other;
        }
        if (lane == 0U) core[row * value_dim + vh * 128ULL + column] = result;
        if (!WarpPrivateGates) __syncthreads();
    }
    #pragma unroll
    for (unsigned int i = 0; i < 4U; ++i) {
        state[state_base + (lane + i * 32ULL) * 128ULL + column] = local_state[i];
    }
}

#define LOKAI_REGISTER_WARP_ENTRY(name, private_gates, prepared_gates) \
extern "C" __global__ void name( \
    const float* qkv, const float* z, const float* alpha, \
    const float* beta, float* state, const float* a, const float* dt, \
    const float* norm, float* core, unsigned long long rows, \
    unsigned long long kh, unsigned long long vh, unsigned long long kd, \
    unsigned long long vd, unsigned long long direct_a, unsigned long long modulo, \
    float epsilon, unsigned long long policy) { \
    lokai_linear_recurrent_register_warp_body<private_gates, prepared_gates>(qkv, z, alpha, beta, \
        state, a, dt, norm, core, rows, kh, vh, kd, vd, direct_a, modulo, epsilon, policy); \
}
LOKAI_REGISTER_WARP_ENTRY(lokai_qwen35_linear_recurrent_rows_register_warp_f32, false, false)
LOKAI_REGISTER_WARP_ENTRY(lokai_qwen35_linear_recurrent_rows_warp_private_gates_f32, true, false)
LOKAI_REGISTER_WARP_ENTRY(lokai_qwen35_linear_recurrent_rows_prepared_warp_f32, true, true)
#undef LOKAI_REGISTER_WARP_ENTRY

extern "C" __global__ void lokai_qwen35_linear_recurrent_rows_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long rows,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    unsigned long long vh = blockIdx.x;
    unsigned long long hd = threadIdx.x;
    if (vh >= num_v_heads || hd >= head_v_dim) {
        return;
    }
    extern __shared__ float scratch[];
    float* recurrent = scratch;
    float* scalars = scratch + head_v_dim;
    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long value_dim = num_v_heads * head_v_dim;
    unsigned long long qkv_dim = 2ULL * key_dim + value_dim;
    unsigned long long kh = (kv_head_modulo_mapping != 0ULL)
        ? (vh % num_k_heads)
        : (vh / (num_v_heads / num_k_heads));
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;

    for (unsigned long long row = 0ULL; row < rows; ++row) {
        const float* qkv_row = qkv + row * qkv_dim;
        const float* z_row = z + row * value_dim;
        const float* alpha_row = alpha + row * num_v_heads;
        const float* beta_row = beta_projection + row * num_v_heads;
        float* core_row = core + row * value_dim;

        if (hd == 0ULL) {
            if ((numeric_policy & 2ULL) != 0ULL) {
                scalars[0] = beta_row[vh];
                scalars[1] = alpha_row[vh];
            } else {
                float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                scalars[0] = 1.0f / (1.0f + beta_exp);
                float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha_row[vh] + dt_bias[vh]));
                float a_signed = (direct_ssm_a != 0ULL)
                    ? a_state[vh]
                    : -((numeric_policy & 1ULL) != 0ULL
                        ? lokai_linear_host_parity_expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh])))
                        : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(alpha_x)
                    : expf(alpha_x);
                float softplus = log1pf(alpha_exp);
                scalars[1] = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(a_signed * softplus)
                    : expf(a_signed * softplus);
            }
        }
        __syncthreads();

        float kv_mem = 0.0f;
        for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
            unsigned long long index = state_base + kd * head_v_dim + hd;
            float next_state = state[index] * scalars[1];
            state[index] = next_state;
            kv_mem += next_state * qkv_row[k_base + kd];
        }
        float delta = (qkv_row[v_base + hd] - kv_mem) * scalars[0];
        float sum = 0.0f;
        if ((numeric_policy & 4ULL) != 0ULL) {
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                unsigned long long index = state_base + kd * head_v_dim + hd;
                float updated = state[index] + qkv_row[k_base + kd] * delta;
                state[index] = updated;
                sum += updated * qkv_row[q_base + kd];
            }
        } else {
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                unsigned long long index = state_base + kd * head_v_dim + hd;
                state[index] += qkv_row[k_base + kd] * delta;
            }
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                sum += state[state_base + kd * head_v_dim + hd] * qkv_row[q_base + kd];
            }
        }
        recurrent[hd] = sum;
        __syncthreads();

        if (hd == 0ULL) {
            float sum_sq = 0.0f;
            for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
                float value = recurrent[dim];
                sum_sq += value * value;
            }
            scalars[2] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
        }
        __syncthreads();
        unsigned long long output = vh * head_v_dim + hd;
        float z_value = z_row[output];
        float z_exp = (numeric_policy & 1ULL) != 0ULL
            ? lokai_linear_host_parity_expf(-z_value)
            : expf(-z_value);
        float z_silu = z_value / (1.0f + z_exp);
        core_row[output] = recurrent[hd] * scalars[2] * linear_norm[hd] * z_silu;
        __syncthreads();
    }
}

extern "C" __global__ void lokai_qwen35_linear_recurrent_rows_raw_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long rows,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    (void)z;
    (void)linear_norm;
    (void)eps;
    unsigned long long vh = blockIdx.x;
    unsigned long long tile_cols = blockDim.x;
    unsigned long long key_slices = blockDim.y;
    unsigned long long lane = threadIdx.x;
    unsigned long long key_slice = threadIdx.y;
    unsigned long long hd = (unsigned long long)blockIdx.y * tile_cols + lane;
    if (vh >= num_v_heads) {
        return;
    }
    bool active = hd < head_v_dim;
    extern __shared__ float scratch[];
    unsigned long long partial_count = tile_cols * key_slices;
    unsigned long long beta_slot = partial_count;
    unsigned long long alpha_slot = partial_count + 1ULL;
    unsigned long long key_slice_rows =
        (head_k_dim + key_slices - 1ULL) / key_slices;
    unsigned long long key_begin = key_slice * key_slice_rows;
    unsigned long long key_end = min(head_k_dim, key_begin + key_slice_rows);
    unsigned long long key_dim = num_k_heads * head_k_dim;
    unsigned long long value_dim = num_v_heads * head_v_dim;
    unsigned long long qkv_dim = 2ULL * key_dim + value_dim;
    unsigned long long kh = (kv_head_modulo_mapping != 0ULL)
        ? (vh % num_k_heads)
        : (vh / (num_v_heads / num_k_heads));
    unsigned long long q_base = kh * head_k_dim;
    unsigned long long k_base = key_dim + kh * head_k_dim;
    unsigned long long v_base = 2ULL * key_dim + vh * head_v_dim;
    unsigned long long state_base = vh * head_k_dim * head_v_dim;

    for (unsigned long long row = 0ULL; row < rows; ++row) {
        const float* qkv_row = qkv + row * qkv_dim;
        const float* alpha_row = alpha + row * num_v_heads;
        const float* beta_row = beta_projection + row * num_v_heads;
        float* core_row = core + row * value_dim;

        if (lane == 0ULL && key_slice == 0ULL) {
            if ((numeric_policy & 2ULL) != 0ULL) {
                scratch[beta_slot] = beta_row[vh];
                scratch[alpha_slot] = alpha_row[vh];
            } else {
                float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                scratch[beta_slot] = 1.0f / (1.0f + beta_exp);
                float alpha_x = fminf(60.0f, fmaxf(-60.0f, alpha_row[vh] + dt_bias[vh]));
                float a_signed = (direct_ssm_a != 0ULL)
                    ? a_state[vh]
                    : -((numeric_policy & 1ULL) != 0ULL
                        ? lokai_linear_host_parity_expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh])))
                        : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(alpha_x)
                    : expf(alpha_x);
                float softplus = log1pf(alpha_exp);
                scratch[alpha_slot] = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(a_signed * softplus)
                    : expf(a_signed * softplus);
            }
        }
        __syncthreads();

        float kv_partial = 0.0f;
        if (active && key_begin < key_end) {
            for (unsigned long long kd = key_begin; kd < key_end; ++kd) {
                unsigned long long index = state_base + kd * head_v_dim + hd;
                float next_state = state[index] * scratch[alpha_slot];
                state[index] = next_state;
                kv_partial += next_state * qkv_row[k_base + kd];
            }
        }
        scratch[key_slice * tile_cols + lane] = kv_partial;
        __syncthreads();

        if (key_slice == 0ULL) {
            float kv_mem = 0.0f;
            for (unsigned long long slice = 0ULL; slice < key_slices; ++slice) {
                kv_mem += scratch[slice * tile_cols + lane];
            }
            scratch[lane] = active
                ? (qkv_row[v_base + hd] - kv_mem) * scratch[beta_slot]
                : 0.0f;
        }
        __syncthreads();

        float output_partial = 0.0f;
        if (active && key_begin < key_end) {
            float delta = scratch[lane];
            if ((numeric_policy & 4ULL) != 0ULL) {
                for (unsigned long long kd = key_begin; kd < key_end; ++kd) {
                    unsigned long long index = state_base + kd * head_v_dim + hd;
                    float updated = state[index] + qkv_row[k_base + kd] * delta;
                    state[index] = updated;
                    output_partial += updated * qkv_row[q_base + kd];
                }
            } else {
                for (unsigned long long kd = key_begin; kd < key_end; ++kd) {
                    unsigned long long index = state_base + kd * head_v_dim + hd;
                    state[index] += qkv_row[k_base + kd] * delta;
                }
                for (unsigned long long kd = key_begin; kd < key_end; ++kd) {
                    output_partial +=
                        state[state_base + kd * head_v_dim + hd] * qkv_row[q_base + kd];
                }
            }
        }
        scratch[key_slice * tile_cols + lane] = output_partial;
        __syncthreads();

        if (key_slice == 0ULL && active) {
            float sum = 0.0f;
            for (unsigned long long slice = 0ULL; slice < key_slices; ++slice) {
                sum += scratch[slice * tile_cols + lane];
            }
            core_row[vh * head_v_dim + hd] = sum;
        }
        __syncthreads();
    }
}

// Prompt-only recurrence for the exact 16K/48V/128x128 Flash Next geometry.
// A block owns 32 value columns for the three value heads sharing one key
// head. Each thread keeps its 32-row state slice resident across the complete
// prompt, so prompt length no longer multiplies recurrent-state DRAM traffic.
extern "C" __global__ void lokai_qwen35_linear_recurrent_rows_keyhead_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long rows,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    (void)z;
    (void)linear_norm;
    (void)eps;
    constexpr unsigned int columns_per_block = 32U;
    constexpr unsigned int key_slices = 4U;
    constexpr unsigned int values_per_key = 3U;
    constexpr unsigned int key_size = 128U;
    constexpr unsigned int value_size = 128U;

    const unsigned int kh = blockIdx.x;
    const unsigned int value_tile = blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int slice = tid / columns_per_block;
    const unsigned int lane = tid % columns_per_block;
    const unsigned int hd = value_tile * columns_per_block + lane;
    if (num_k_heads != 16ULL || num_v_heads != 48ULL ||
        head_k_dim != key_size || head_v_dim != value_size ||
        kh >= num_k_heads || value_tile >= 4U ||
        blockDim.x != columns_per_block * key_slices) {
        return;
    }

    extern __shared__ float scratch[];
    float* shared_q = scratch;
    float* shared_k = shared_q + key_size;
    float* partial = shared_k + key_size;
    float* delta = partial + values_per_key * key_slices * columns_per_block;
    float* update = delta + values_per_key * columns_per_block;
    float* decay = update + values_per_key;

    const unsigned long long key_dim = num_k_heads * head_k_dim;
    const unsigned long long value_dim = num_v_heads * head_v_dim;
    const unsigned long long qkv_dim = 2ULL * key_dim + value_dim;
    const unsigned long long q_base = (unsigned long long)kh * head_k_dim;
    const unsigned long long k_base = key_dim + q_base;
    const unsigned int kd_begin = slice * columns_per_block;

    float local_state[values_per_key][columns_per_block];
#pragma unroll
    for (unsigned int value = 0U; value < values_per_key; ++value) {
        const unsigned int vh = kv_head_modulo_mapping != 0ULL
            ? kh + value * (unsigned int)num_k_heads
            : kh * values_per_key + value;
        const unsigned long long state_base =
            (unsigned long long)vh * head_k_dim * head_v_dim;
#pragma unroll
        for (unsigned int item = 0U; item < columns_per_block; ++item) {
            const unsigned int kd = kd_begin + item;
            local_state[value][item] =
                state[state_base + (unsigned long long)kd * head_v_dim + hd];
        }
    }

    for (unsigned long long row = 0ULL; row < rows; ++row) {
        const float* qkv_row = qkv + row * qkv_dim;
        const float* alpha_row = alpha + row * num_v_heads;
        const float* beta_row = beta_projection + row * num_v_heads;
        float* core_row = core + row * value_dim;

        if (tid < key_size) {
            shared_q[tid] = qkv_row[q_base + tid];
            shared_k[tid] = qkv_row[k_base + tid];
        }
        if (tid < values_per_key) {
            const unsigned int vh = kv_head_modulo_mapping != 0ULL
                ? kh + tid * (unsigned int)num_k_heads
                : kh * values_per_key + tid;
            if ((numeric_policy & 2ULL) != 0ULL) {
                update[tid] = beta_row[vh];
                decay[tid] = alpha_row[vh];
            } else {
                const float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                const float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                update[tid] = 1.0f / (1.0f + beta_exp);
                const float alpha_x = fminf(
                    60.0f,
                    fmaxf(-60.0f, alpha_row[vh] + dt_bias[vh])
                );
                const float a_signed = direct_ssm_a != 0ULL
                    ? a_state[vh]
                    : -((numeric_policy & 1ULL) != 0ULL
                        ? lokai_linear_host_parity_expf(
                            fminf(60.0f, fmaxf(-60.0f, a_state[vh])))
                        : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                const float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(alpha_x)
                    : expf(alpha_x);
                const float softplus = log1pf(alpha_exp);
                decay[tid] = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(a_signed * softplus)
                    : expf(a_signed * softplus);
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned int value = 0U; value < values_per_key; ++value) {
            float kv_partial = 0.0f;
#pragma unroll
            for (unsigned int item = 0U; item < columns_per_block; ++item) {
                const float next = local_state[value][item] * decay[value];
                local_state[value][item] = next;
                kv_partial += next * shared_k[kd_begin + item];
            }
            partial[(value * key_slices + slice) * columns_per_block + lane] =
                kv_partial;
        }
        __syncthreads();

        if (slice == 0U) {
#pragma unroll
            for (unsigned int value = 0U; value < values_per_key; ++value) {
                const unsigned int vh = kv_head_modulo_mapping != 0ULL
                    ? kh + value * (unsigned int)num_k_heads
                    : kh * values_per_key + value;
                float kv_mem = partial[(value * key_slices) * columns_per_block + lane];
#pragma unroll
                for (unsigned int part = 1U; part < key_slices; ++part) {
                    kv_mem += partial[
                        (value * key_slices + part) * columns_per_block + lane];
                }
                const unsigned long long v_index =
                    2ULL * key_dim + (unsigned long long)vh * head_v_dim + hd;
                delta[value * columns_per_block + lane] =
                    (qkv_row[v_index] - kv_mem) * update[value];
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned int value = 0U; value < values_per_key; ++value) {
            const float value_delta = delta[value * columns_per_block + lane];
            float output_partial = 0.0f;
            if ((numeric_policy & 4ULL) != 0ULL) {
#pragma unroll
                for (unsigned int item = 0U; item < columns_per_block; ++item) {
                    const unsigned int kd = kd_begin + item;
                    const float next = local_state[value][item]
                        + shared_k[kd] * value_delta;
                    local_state[value][item] = next;
                    output_partial += next * shared_q[kd];
                }
            } else {
#pragma unroll
                for (unsigned int item = 0U; item < columns_per_block; ++item) {
                    const unsigned int kd = kd_begin + item;
                    local_state[value][item] += shared_k[kd] * value_delta;
                }
#pragma unroll
                for (unsigned int item = 0U; item < columns_per_block; ++item) {
                    const unsigned int kd = kd_begin + item;
                    output_partial += local_state[value][item] * shared_q[kd];
                }
            }
            partial[(value * key_slices + slice) * columns_per_block + lane] =
                output_partial;
        }
        __syncthreads();

        if (slice == 0U) {
#pragma unroll
            for (unsigned int value = 0U; value < values_per_key; ++value) {
                const unsigned int vh = kv_head_modulo_mapping != 0ULL
                    ? kh + value * (unsigned int)num_k_heads
                    : kh * values_per_key + value;
                float sum = partial[(value * key_slices) * columns_per_block + lane];
#pragma unroll
                for (unsigned int part = 1U; part < key_slices; ++part) {
                    sum += partial[
                        (value * key_slices + part) * columns_per_block + lane];
                }
                core_row[(unsigned long long)vh * head_v_dim + hd] = sum;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned int value = 0U; value < values_per_key; ++value) {
        const unsigned int vh = kv_head_modulo_mapping != 0ULL
            ? kh + value * (unsigned int)num_k_heads
            : kh * values_per_key + value;
        const unsigned long long state_base =
            (unsigned long long)vh * head_k_dim * head_v_dim;
#pragma unroll
        for (unsigned int item = 0U; item < columns_per_block; ++item) {
            const unsigned int kd = kd_begin + item;
            state[state_base + (unsigned long long)kd * head_v_dim + hd] =
                local_state[value][item];
        }
    }
}

// Prompt-only exact-order recurrence. Each CTA owns 32 value columns from one
// value head, retains that 128x32 state tile in shared memory for all rows, and
// preserves the serial key-dimension reduction used by the qualified kernel.
extern "C" __global__ void lokai_qwen35_linear_recurrent_rows_valuehead_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long rows,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    (void)z;
    (void)linear_norm;
    (void)eps;
    constexpr unsigned int tile_columns = 32U;
    constexpr unsigned int key_size = 128U;
    constexpr unsigned int value_size = 128U;

    const unsigned int vh = blockIdx.x;
    const unsigned int value_tile = blockIdx.y;
    const unsigned int kd = threadIdx.x;
    const unsigned int hd_begin = value_tile * tile_columns;
    if (num_k_heads != 16ULL || num_v_heads != 48ULL ||
        head_k_dim != key_size || head_v_dim != value_size ||
        vh >= num_v_heads || value_tile >= 4U || blockDim.x != key_size) {
        return;
    }

    extern __shared__ float scratch[];
    float* state_tile = scratch;
    float* shared_q = state_tile + key_size * tile_columns;
    float* shared_k = shared_q + key_size;
    float* scalars = shared_k + key_size;
    float* deltas = scalars + 2U;

    const unsigned long long key_dim = num_k_heads * head_k_dim;
    const unsigned long long value_dim = num_v_heads * head_v_dim;
    const unsigned long long qkv_dim = 2ULL * key_dim + value_dim;
    const unsigned long long kh = kv_head_modulo_mapping != 0ULL
        ? (unsigned long long)vh % num_k_heads
        : (unsigned long long)vh / (num_v_heads / num_k_heads);
    const unsigned long long q_base = kh * head_k_dim;
    const unsigned long long k_base = key_dim + q_base;
    const unsigned long long v_base =
        2ULL * key_dim + (unsigned long long)vh * head_v_dim;
    const unsigned long long state_base =
        (unsigned long long)vh * head_k_dim * head_v_dim;

#pragma unroll
    for (unsigned int lane = 0U; lane < tile_columns; ++lane) {
        const unsigned int hd = hd_begin + lane;
        state_tile[kd * tile_columns + lane] =
            state[state_base + (unsigned long long)kd * head_v_dim + hd];
    }
    __syncthreads();

    for (unsigned long long row = 0ULL; row < rows; ++row) {
        const float* qkv_row = qkv + row * qkv_dim;
        const float* alpha_row = alpha + row * num_v_heads;
        const float* beta_row = beta_projection + row * num_v_heads;
        float* core_row = core + row * value_dim;

        shared_q[kd] = qkv_row[q_base + kd];
        shared_k[kd] = qkv_row[k_base + kd];
        if (kd == 0U) {
            if ((numeric_policy & 2ULL) != 0ULL) {
                scalars[0] = beta_row[vh];
                scalars[1] = alpha_row[vh];
            } else {
                const float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                const float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                scalars[0] = 1.0f / (1.0f + beta_exp);
                const float alpha_x = fminf(
                    60.0f,
                    fmaxf(-60.0f, alpha_row[vh] + dt_bias[vh])
                );
                const float a_signed = direct_ssm_a != 0ULL
                    ? a_state[vh]
                    : -((numeric_policy & 1ULL) != 0ULL
                        ? lokai_linear_host_parity_expf(
                            fminf(60.0f, fmaxf(-60.0f, a_state[vh])))
                        : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                const float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(alpha_x)
                    : expf(alpha_x);
                const float softplus = log1pf(alpha_exp);
                scalars[1] = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(a_signed * softplus)
                    : expf(a_signed * softplus);
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned int lane = 0U; lane < tile_columns; ++lane) {
            state_tile[kd * tile_columns + lane] *= scalars[1];
        }
        __syncthreads();

        if (kd < tile_columns) {
            float kv_mem = 0.0f;
#pragma unroll
            for (unsigned int item = 0U; item < key_size; ++item) {
                kv_mem += state_tile[item * tile_columns + kd] * shared_k[item];
            }
            const unsigned int hd = hd_begin + kd;
            deltas[kd] = (qkv_row[v_base + hd] - kv_mem) * scalars[0];
        }
        __syncthreads();

        if ((numeric_policy & 4ULL) != 0ULL) {
            if (kd < tile_columns) {
                float sum = 0.0f;
#pragma unroll
                for (unsigned int item = 0U; item < key_size; ++item) {
                    float updated = state_tile[item * tile_columns + kd]
                        + shared_k[item] * deltas[kd];
                    state_tile[item * tile_columns + kd] = updated;
                    sum += updated * shared_q[item];
                }
                core_row[(unsigned long long)vh * head_v_dim + hd_begin + kd] = sum;
            }
        } else {
#pragma unroll
            for (unsigned int lane = 0U; lane < tile_columns; ++lane) {
                state_tile[kd * tile_columns + lane] += shared_k[kd] * deltas[lane];
            }
            __syncthreads();
            if (kd < tile_columns) {
                float sum = 0.0f;
#pragma unroll
                for (unsigned int item = 0U; item < key_size; ++item) {
                    sum += state_tile[item * tile_columns + kd] * shared_q[item];
                }
                core_row[(unsigned long long)vh * head_v_dim + hd_begin + kd] = sum;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned int lane = 0U; lane < tile_columns; ++lane) {
        const unsigned int hd = hd_begin + lane;
        state[state_base + (unsigned long long)kd * head_v_dim + hd] =
            state_tile[kd * tile_columns + lane];
    }
}

// Exact-order key-head grouping. The narrower 16-column tile allows all three
// value heads attached to a key head to retain state in shared memory while
// keeping every 128-element reduction in the original serial order.
extern "C" __global__ void lokai_qwen35_linear_recurrent_rows_keyhead_exact_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long rows,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    (void)z;
    (void)linear_norm;
    (void)eps;
    constexpr unsigned int tile_columns = 16U;
    constexpr unsigned int values_per_key = 3U;
    constexpr unsigned int key_size = 128U;
    constexpr unsigned int value_size = 128U;

    const unsigned int kh = blockIdx.x;
    const unsigned int value_tile = blockIdx.y;
    const unsigned int kd = threadIdx.x;
    const unsigned int hd_begin = value_tile * tile_columns;
    if (num_k_heads != 16ULL || num_v_heads != 48ULL ||
        head_k_dim != key_size || head_v_dim != value_size ||
        kh >= num_k_heads || value_tile >= 8U || blockDim.x != key_size) {
        return;
    }

    extern __shared__ float scratch[];
    float* state_tiles = scratch;
    float* shared_q = state_tiles + values_per_key * key_size * tile_columns;
    float* shared_k = shared_q + key_size;
    float* update = shared_k + key_size;
    float* decay = update + values_per_key;
    float* deltas = decay + values_per_key;

    const unsigned long long key_dim = num_k_heads * head_k_dim;
    const unsigned long long value_dim = num_v_heads * head_v_dim;
    const unsigned long long qkv_dim = 2ULL * key_dim + value_dim;
    const unsigned long long q_base = (unsigned long long)kh * head_k_dim;
    const unsigned long long k_base = key_dim + q_base;

#pragma unroll
    for (unsigned int value = 0U; value < values_per_key; ++value) {
        const unsigned int vh = kv_head_modulo_mapping != 0ULL
            ? kh + value * (unsigned int)num_k_heads
            : kh * values_per_key + value;
        const unsigned long long state_base =
            (unsigned long long)vh * head_k_dim * head_v_dim;
#pragma unroll
        for (unsigned int lane = 0U; lane < tile_columns; ++lane) {
            const unsigned int hd = hd_begin + lane;
            state_tiles[(value * key_size + kd) * tile_columns + lane] =
                state[state_base + (unsigned long long)kd * head_v_dim + hd];
        }
    }
    __syncthreads();

    for (unsigned long long row = 0ULL; row < rows; ++row) {
        const float* qkv_row = qkv + row * qkv_dim;
        const float* alpha_row = alpha + row * num_v_heads;
        const float* beta_row = beta_projection + row * num_v_heads;
        float* core_row = core + row * value_dim;

        shared_q[kd] = qkv_row[q_base + kd];
        shared_k[kd] = qkv_row[k_base + kd];
        if (kd < values_per_key) {
            const unsigned int vh = kv_head_modulo_mapping != 0ULL
                ? kh + kd * (unsigned int)num_k_heads
                : kh * values_per_key + kd;
            if ((numeric_policy & 2ULL) != 0ULL) {
                update[kd] = beta_row[vh];
                decay[kd] = alpha_row[vh];
            } else {
                const float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                const float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                update[kd] = 1.0f / (1.0f + beta_exp);
                const float alpha_x = fminf(
                    60.0f,
                    fmaxf(-60.0f, alpha_row[vh] + dt_bias[vh])
                );
                const float a_signed = direct_ssm_a != 0ULL
                    ? a_state[vh]
                    : -((numeric_policy & 1ULL) != 0ULL
                        ? lokai_linear_host_parity_expf(
                            fminf(60.0f, fmaxf(-60.0f, a_state[vh])))
                        : expf(fminf(60.0f, fmaxf(-60.0f, a_state[vh]))));
                const float alpha_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(alpha_x)
                    : expf(alpha_x);
                const float softplus = log1pf(alpha_exp);
                decay[kd] = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(a_signed * softplus)
                    : expf(a_signed * softplus);
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned int value = 0U; value < values_per_key; ++value) {
#pragma unroll
            for (unsigned int lane = 0U; lane < tile_columns; ++lane) {
                state_tiles[(value * key_size + kd) * tile_columns + lane] *= decay[value];
            }
        }
        __syncthreads();

        if (kd < values_per_key * tile_columns) {
            const unsigned int value = kd / tile_columns;
            const unsigned int lane = kd % tile_columns;
            const unsigned int vh = kv_head_modulo_mapping != 0ULL
                ? kh + value * (unsigned int)num_k_heads
                : kh * values_per_key + value;
            float kv_mem = 0.0f;
#pragma unroll
            for (unsigned int item = 0U; item < key_size; ++item) {
                kv_mem += state_tiles[
                    (value * key_size + item) * tile_columns + lane
                ] * shared_k[item];
            }
            const unsigned int hd = hd_begin + lane;
            const unsigned long long v_base =
                2ULL * key_dim + (unsigned long long)vh * head_v_dim;
            deltas[value * tile_columns + lane] =
                (qkv_row[v_base + hd] - kv_mem) * update[value];
        }
        __syncthreads();

        if ((numeric_policy & 4ULL) != 0ULL) {
            if (kd < values_per_key * tile_columns) {
                const unsigned int value = kd / tile_columns;
                const unsigned int lane = kd % tile_columns;
                const unsigned int vh = kv_head_modulo_mapping != 0ULL
                    ? kh + value * (unsigned int)num_k_heads
                    : kh * values_per_key + value;
                float sum = 0.0f;
#pragma unroll
                for (unsigned int item = 0U; item < key_size; ++item) {
                    const unsigned long long index =
                        (value * key_size + item) * tile_columns + lane;
                    float updated = state_tiles[index]
                        + shared_k[item] * deltas[value * tile_columns + lane];
                    state_tiles[index] = updated;
                    sum += updated * shared_q[item];
                }
                core_row[(unsigned long long)vh * head_v_dim + hd_begin + lane] = sum;
            }
        } else {
#pragma unroll
            for (unsigned int value = 0U; value < values_per_key; ++value) {
#pragma unroll
                for (unsigned int lane = 0U; lane < tile_columns; ++lane) {
                    state_tiles[(value * key_size + kd) * tile_columns + lane] +=
                        shared_k[kd] * deltas[value * tile_columns + lane];
                }
            }
            __syncthreads();
            if (kd < values_per_key * tile_columns) {
                const unsigned int value = kd / tile_columns;
                const unsigned int lane = kd % tile_columns;
                const unsigned int vh = kv_head_modulo_mapping != 0ULL
                    ? kh + value * (unsigned int)num_k_heads
                    : kh * values_per_key + value;
                float sum = 0.0f;
#pragma unroll
                for (unsigned int item = 0U; item < key_size; ++item) {
                    sum += state_tiles[
                        (value * key_size + item) * tile_columns + lane
                    ] * shared_q[item];
                }
                core_row[(unsigned long long)vh * head_v_dim + hd_begin + lane] = sum;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned int value = 0U; value < values_per_key; ++value) {
        const unsigned int vh = kv_head_modulo_mapping != 0ULL
            ? kh + value * (unsigned int)num_k_heads
            : kh * values_per_key + value;
        const unsigned long long state_base =
            (unsigned long long)vh * head_k_dim * head_v_dim;
#pragma unroll
        for (unsigned int lane = 0U; lane < tile_columns; ++lane) {
            const unsigned int hd = hd_begin + lane;
            state[state_base + (unsigned long long)kd * head_v_dim + hd] =
                state_tiles[(value * key_size + kd) * tile_columns + lane];
        }
    }
}

extern "C" __global__ void lokai_qwen35_linear_recurrent_rows_output_f32(
    const float* qkv,
    const float* z,
    const float* alpha,
    const float* beta_projection,
    float* state,
    const float* a_state,
    const float* dt_bias,
    const float* linear_norm,
    float* core,
    unsigned long long rows,
    unsigned long long num_k_heads,
    unsigned long long num_v_heads,
    unsigned long long head_k_dim,
    unsigned long long head_v_dim,
    unsigned long long direct_ssm_a,
    unsigned long long kv_head_modulo_mapping,
    float eps,
    unsigned long long numeric_policy
) {
    (void)qkv;
    (void)alpha;
    (void)beta_projection;
    (void)state;
    (void)a_state;
    (void)dt_bias;
    (void)num_k_heads;
    (void)head_k_dim;
    (void)direct_ssm_a;
    (void)kv_head_modulo_mapping;
    unsigned long long block = blockIdx.x;
    unsigned long long row = block / num_v_heads;
    unsigned long long vh = block - row * num_v_heads;
    unsigned long long hd = threadIdx.x;
    if (row >= rows || vh >= num_v_heads || hd >= head_v_dim) {
        return;
    }
    extern __shared__ float scratch[];
    unsigned long long value_dim = num_v_heads * head_v_dim;
    float* core_row = core + row * value_dim;
    const float* z_row = z + row * value_dim;
    unsigned long long output = vh * head_v_dim + hd;
    if (hd == 0ULL) {
        float sum_sq = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_v_dim; ++dim) {
            float value = core_row[vh * head_v_dim + dim];
            sum_sq += value * value;
        }
        scratch[0] = 1.0f / sqrtf(sum_sq / (float)head_v_dim + eps);
    }
    __syncthreads();
    float z_value = z_row[output];
    float z_exp = (numeric_policy & 1ULL) != 0ULL
        ? lokai_linear_host_parity_expf(-z_value)
        : expf(-z_value);
    float z_gate = (numeric_policy & 8ULL) != 0ULL
        ? (1.0f / (1.0f + z_exp))
        : (z_value / (1.0f + z_exp));
    core_row[output] = core_row[output] * scratch[0] * linear_norm[hd] * z_gate;
}
