// Tiled recurrent-state candidate for the external Qwen3.5 linear-attention
// boundary. State columns are independent across the row recurrence, so the raw
// pass uses multiple value-column tiles per head. Output RMS/gating runs after
// the recurrence in a second grid with one block per (row, value head).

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
    unsigned long long hd = (unsigned long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (vh >= num_v_heads) {
        return;
    }
    bool active = hd < head_v_dim;
    extern __shared__ float scratch[];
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

        if (threadIdx.x == 0U) {
            if ((numeric_policy & 2ULL) != 0ULL) {
                scratch[0] = beta_row[vh];
                scratch[1] = alpha_row[vh];
            } else {
                float beta_x = fminf(60.0f, fmaxf(-60.0f, beta_row[vh]));
                float beta_exp = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(-beta_x)
                    : expf(-beta_x);
                scratch[0] = 1.0f / (1.0f + beta_exp);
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
                scratch[1] = (numeric_policy & 1ULL) != 0ULL
                    ? lokai_linear_host_parity_expf(a_signed * softplus)
                    : expf(a_signed * softplus);
            }
        }
        __syncthreads();

        if (active) {
            float kv_mem = 0.0f;
            for (unsigned long long kd = 0ULL; kd < head_k_dim; ++kd) {
                unsigned long long index = state_base + kd * head_v_dim + hd;
                float next_state = state[index] * scratch[1];
                state[index] = next_state;
                kv_mem += next_state * qkv_row[k_base + kd];
            }
            float delta = (qkv_row[v_base + hd] - kv_mem) * scratch[0];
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
            core_row[vh * head_v_dim + hd] = sum;
        }
        __syncthreads();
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
    float z_silu = z_value / (1.0f + z_exp);
    core_row[output] = core_row[output] * scratch[0] * linear_norm[hd] * z_silu;
}
