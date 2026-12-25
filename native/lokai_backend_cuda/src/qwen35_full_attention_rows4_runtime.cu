// Isolated four-row candidate. This module intentionally duplicates the exact
// host-parity helpers so its source cannot perturb the qualified one-row PTX.
__device__ __constant__ unsigned long long lokai_rows4_expf_table[32] = {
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

__device__ __forceinline__ double lokai_rows4_double_from_bits(unsigned long long bits) {
    union {
        unsigned long long bits;
        double value;
    } converted;
    converted.bits = bits;
    return converted.value;
}

__device__ __forceinline__ float lokai_rows4_host_parity_expf(float x) {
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
    unsigned long long t = lokai_rows4_expf_table[ki & 31ULL];
    t += ki << 47;
    double s = lokai_rows4_double_from_bits(t);
    double p = fma(1.6938359250920212e-06, r, 0.00023459809789509004);
    double r2 = r * r;
    double y = fma(0.021660849396613134, r, 1.0);
    y = fma(p, r2, y);
    return (float)(y * s);
}

struct LokaiRows4HostRotaryCoefficients {
    float cosine[32];
    float sine[32];
};

struct LokaiHostRotaryCoefficientRows4 {
    LokaiRows4HostRotaryCoefficients rows[4];
};

extern "C" __global__ void lokai_qwen35_full_append_kv_rows4_host_parity_f32(
    const float* projected_k,
    const float* projected_v,
    const float* k_norm,
    float* k_cache,
    float* v_cache,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps,
    LokaiHostRotaryCoefficientRows4 rotary
) {
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    if (head >= kv_heads || row >= rows || rows != 4ULL || threadIdx.x != 0U) {
        return;
    }
    unsigned long long cache_row = cache_rows_before + row;
    unsigned long long source_base = (row * kv_heads + head) * head_dim;
    unsigned long long cache_base = (cache_row * kv_heads + head) * head_dim;
    // Normalize and rotate in F32; storage rounding happens only at commit.
    float normalized_key[256];
    if (head_dim > 256ULL) return;
    double sum = 0.0;
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        double value = (double)projected_k[source_base + dim];
        sum += value * value;
    }
    double inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        normalized_key[dim] = (float)(
            (double)projected_k[source_base + dim] * inv * (double)k_norm[dim]
        );
        v_cache[cache_base + dim] = projected_v[source_base + dim];
    }
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = 0ULL; dim < half; ++dim) {
        float cos_value = rotary.rows[row].cosine[dim];
        float sin_value = rotary.rows[row].sine[dim];
        float a = normalized_key[dim];
        float b = normalized_key[dim + half];
        normalized_key[dim] = __fsub_rn(
            __fmul_rn(a, cos_value),
            __fmul_rn(b, sin_value)
        );
        normalized_key[dim + half] = __fadd_rn(
            __fmul_rn(b, cos_value),
            __fmul_rn(a, sin_value)
        );
    }
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        k_cache[cache_base + dim] = normalized_key[dim];
    }
}

// Prompt-tile form of the qualified device-math append kernel. The exported
// symbol retains its rows4 name for ABI compatibility, but each independent
// (row, K/V head) block permits one launch to cover a complete 256-row tile.
extern "C" __global__ void lokai_qwen35_full_append_kv_rows4_device_f32(
    const float* projected_k,
    const float* projected_v,
    const float* k_norm,
    float* k_cache,
    float* v_cache,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    if (head >= kv_heads || row >= rows || rows == 0ULL || rows > 256ULL || threadIdx.x != 0U) {
        return;
    }
    unsigned long long cache_row = cache_rows_before + row;
    unsigned long long source_base = (row * kv_heads + head) * head_dim;
    unsigned long long cache_base = (cache_row * kv_heads + head) * head_dim;
    // Normalize and rotate in F32; storage rounding happens only at commit.
    float normalized_key[256];
    if (head_dim > 256ULL) return;
    double sum = 0.0;
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        double value = (double)projected_k[source_base + dim];
        sum += value * value;
    }
    double inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        normalized_key[dim] = (float)(
            (double)projected_k[source_base + dim] * inv * (double)k_norm[dim]
        );
        v_cache[cache_base + dim] = projected_v[source_base + dim];
    }
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = 0ULL; dim < half; ++dim) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float inv_freq = 1.0f / powf(rope_theta, exponent);
        float angle = (float)cache_row * inv_freq;
        float cos_value = cosf(angle);
        float sin_value = sinf(angle);
        float a = normalized_key[dim];
        float b = normalized_key[dim + half];
        normalized_key[dim] = a * cos_value - b * sin_value;
        normalized_key[dim + half] = b * cos_value + a * sin_value;
    }
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        k_cache[cache_base + dim] = normalized_key[dim];
    }
}

extern "C" __global__ void lokai_qwen35_full_attention_rows4_source_order_f32(
    const float* projected_q,
    const float* canonical_q,
    const float* q_norm,
    const float* k_cache,
    const float* v_cache,
    float* core,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps,
    unsigned int numeric_policy,
    LokaiHostRotaryCoefficientRows4 rotary
) {
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    if (head >= heads || row >= rows || rows != 4ULL) {
        return;
    }
    unsigned long long tid = threadIdx.x;
    extern __shared__ float shared[];
    float* query = shared;
    float* weights = shared + head_dim;
    unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
    unsigned long long prefix_rows = cache_rows_before + row + 1ULL;
    unsigned long long final_rows = cache_rows_before + rows;
    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    float* reduction = weights + final_rows;
    if (tid == 0ULL) {
        if ((numeric_policy & 8U) != 0U) {
            unsigned long long canonical_base = (row * heads + head) * head_dim;
            for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                query[dim] = canonical_q[canonical_base + dim];
            }
        } else if ((numeric_policy & 1U) != 0U) {
            for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                query[dim] = projected_q[q_base + dim];
            }
        } else {
            double sum = 0.0;
            for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                double value = (double)projected_q[q_base + dim];
                sum += value * value;
            }
            double inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
            for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                query[dim] = (float)(
                    (double)projected_q[q_base + dim] * inv * (double)q_norm[dim]
                );
            }
            unsigned long long half = rope_dim / 2ULL;
            for (unsigned long long dim = 0ULL; dim < half; ++dim) {
                float cos_value = rotary.rows[row].cosine[dim];
                float sin_value = rotary.rows[row].sine[dim];
                float a = query[dim];
                float b = query[dim + half];
                query[dim] = __fsub_rn(
                    __fmul_rn(a, cos_value),
                    __fmul_rn(b, sin_value)
                );
                query[dim + half] = __fadd_rn(
                    __fmul_rn(b, cos_value),
                    __fmul_rn(a, sin_value)
                );
            }
        }
    }

    if ((numeric_policy & 16U) != 0U) {
        __syncthreads();
        float scale = 1.0f / sqrtf((float)head_dim);
        for (unsigned long long source = tid; source < prefix_rows; source += blockDim.x) {
            unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
            float dot = 0.0f;
            for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                dot += query[dim] * k_cache[k_base + dim];
            }
            weights[source] = dot * scale;
        }
        __syncthreads();
    }

    if ((numeric_policy & 32U) != 0U) {
        float local_max = -3.402823466e+38f;
        for (unsigned long long source = tid; source < prefix_rows; source += blockDim.x) {
            float score = weights[source];
            if (score > local_max) {
                local_max = score;
            }
        }
        reduction[tid] = local_max;
        __syncthreads();
        if (tid == 0ULL) {
            float max_score = -3.402823466e+38f;
            for (unsigned long long lane = 0ULL; lane < blockDim.x; ++lane) {
                float score = reduction[lane];
                if (score > max_score) {
                    max_score = score;
                }
            }
            reduction[0] = max_score;
        }
        __syncthreads();
        float max_score = reduction[0];
        for (unsigned long long source = tid; source < prefix_rows; source += blockDim.x) {
            float delta = weights[source] - max_score;
            weights[source] = (numeric_policy & 4U) != 0U
                ? lokai_rows4_host_parity_expf(delta)
                : ((numeric_policy & 2U) != 0U
                    ? (float)exp((double)delta)
                    : expf(delta));
        }
        __syncthreads();
        if (tid == 0ULL) {
            float weight_sum = 0.0f;
            for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
                weight_sum += weights[source];
            }
            reduction[0] = weight_sum;
        }
        __syncthreads();
        float weight_sum = reduction[0];
        if (weight_sum > 0.0f) {
            for (unsigned long long source = tid; source < prefix_rows; source += blockDim.x) {
                weights[source] /= weight_sum;
            }
        }
    } else if (tid == 0ULL) {
        float max_score = -3.402823466e+38f;
        if ((numeric_policy & 16U) != 0U) {
            for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
                float score = weights[source];
                if (score > max_score) {
                    max_score = score;
                }
            }
        } else {
            float scale = 1.0f / sqrtf((float)head_dim);
            for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
                unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
                float dot = 0.0f;
                for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                    dot += query[dim] * k_cache[k_base + dim];
                }
                float score = dot * scale;
                weights[source] = score;
                if (score > max_score) {
                    max_score = score;
                }
            }
        }
        float weight_sum = 0.0f;
        for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
            float delta = weights[source] - max_score;
            float weight = (numeric_policy & 4U) != 0U
                ? lokai_rows4_host_parity_expf(delta)
                : ((numeric_policy & 2U) != 0U
                    ? (float)exp((double)delta)
                    : expf(delta));
            weights[source] = weight;
            weight_sum += weight;
        }
        if ((numeric_policy & 64U) != 0U) {
            reduction[0] = weight_sum;
        } else if (weight_sum > 0.0f) {
            for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
                weights[source] /= weight_sum;
            }
        }
    }
    __syncthreads();

    unsigned long long output_base = (row * heads + head) * head_dim;
    for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
        float value = 0.0f;
        for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
            unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
            value += weights[source] * v_cache[v_base + dim];
        }
        if ((numeric_policy & 64U) != 0U && reduction[0] > 0.0f) {
            value /= reduction[0];
        }
        float gate = projected_q[q_base + head_dim + dim];
        gate = fminf(60.0f, fmaxf(-60.0f, gate));
        float gate_exp = (numeric_policy & 4U) != 0U
            ? lokai_rows4_host_parity_expf(-gate)
            : ((numeric_policy & 2U) != 0U
                ? (float)exp((double)(-gate))
                : expf(-gate));
        core[output_base + dim] = value * (1.0f / (1.0f + gate_exp));
    }
}
