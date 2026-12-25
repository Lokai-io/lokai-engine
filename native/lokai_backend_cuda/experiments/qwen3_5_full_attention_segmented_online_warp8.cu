// Qwen3.5/Qwen3.6 full-attention experiment: eight-warp segmented online softmax.
//
// Each warp owns a disjoint source subsequence and keeps its softmax/value
// numerator live in registers. One deterministic block merge combines the
// eight subsequences. This removes the context-sized score buffer and the
// separate max, exp, normalization, and value passes used by the source-order
// reference kernel. It is intentionally canary-only because the reduction
// geometry differs from source-order accumulation.

__device__ __constant__ unsigned long long lokai_expf_table[32] = {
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

__device__ __forceinline__ double lokai_double_from_bits(unsigned long long bits) {
    union {
        unsigned long long bits;
        double value;
    } converted;
    converted.bits = bits;
    return converted.value;
}

__device__ __forceinline__ float lokai_host_parity_expf(float x) {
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
    unsigned long long t = lokai_expf_table[ki & 31ULL];
    t += ki << 47;
    double s = lokai_double_from_bits(t);
    double p = fma(1.6938359250920212e-06, r, 0.00023459809789509004);
    double r2 = r * r;
    double y = fma(0.021660849396613134, r, 1.0);
    y = fma(p, r2, y);
    return (float)(y * s);
}

__device__ __forceinline__ float lokai_policy_expf(float value, unsigned int policy) {
    if ((policy & 4U) != 0U) {
        return lokai_host_parity_expf(value);
    }
    if ((policy & 2U) != 0U) {
        return (float)exp((double)value);
    }
    return expf(value);
}

extern "C" __global__ void lokai_qwen35_full_attention_rows_source_order_f32(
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
    unsigned int numeric_policy
) {
    const unsigned int warp_width = 32U;
    const unsigned int max_warps = 8U;
    const unsigned int max_head_dim = 256U;
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    if (head >= heads || row >= rows || kv_heads == 0ULL ||
        heads % kv_heads != 0ULL || head_dim == 0ULL ||
        head_dim > max_head_dim || blockDim.x < warp_width) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & (warp_width - 1U);
    unsigned int warp = tid / warp_width;
    unsigned int warp_count = blockDim.x / warp_width;
    if (warp_count > max_warps) {
        warp_count = max_warps;
    }
    unsigned long long prefix_rows = cache_rows_before + row + 1ULL;
    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
    unsigned long long canonical_base = (row * heads + head) * head_dim;

    __shared__ float query[max_head_dim];
    __shared__ float partial_output[max_warps * max_head_dim];
    __shared__ float partial_max[max_warps];
    __shared__ float partial_sum[max_warps];
    __shared__ float partial_scale[max_warps];
    __shared__ float merged_sum;

    if ((numeric_policy & 8U) != 0U) {
        for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
            query[dim] = canonical_q[canonical_base + dim];
        }
    } else if ((numeric_policy & 1U) != 0U) {
        for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
            query[dim] = projected_q[q_base + dim];
        }
    } else if (tid == 0U) {
        double square_sum = 0.0;
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            double value = (double)projected_q[q_base + dim];
            square_sum += value * value;
        }
        double inv = 1.0 / sqrt(square_sum / (double)head_dim + (double)eps);
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            query[dim] = (float)(
                (double)projected_q[q_base + dim] * inv * (double)q_norm[dim]
            );
        }
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long position = prefix_rows - 1ULL;
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {
            float exponent = (float)(2ULL * dim) / (float)rope_dim;
            float inv_freq = 1.0f / powf(rope_theta, exponent);
            float angle = (float)position * inv_freq;
            float cosine = cosf(angle);
            float sine = sinf(angle);
            float a = query[dim];
            float b = query[dim + half];
            query[dim] = a * cosine - b * sine;
            query[dim + half] = b * cosine + a * sine;
        }
    }
    __syncthreads();

    if (warp < warp_count) {
        float output[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float local_max = -3.402823466e+38f;
        float local_sum = 0.0f;
        float scale = 1.0f / sqrtf((float)head_dim);
        for (unsigned long long source = warp; source < prefix_rows; source += warp_count) {
            unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
            float dot = 0.0f;
            #pragma unroll
            for (unsigned int item = 0U; item < 8U; ++item) {
                unsigned long long dim = (unsigned long long)lane +
                    (unsigned long long)item * warp_width;
                if (dim < head_dim) {
                    dot += query[dim] * k_cache[k_base + dim];
                }
            }
            #pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                dot += __shfl_down_sync(0xffffffffU, dot, offset);
            }

            float old_scale = 0.0f;
            float source_scale = 0.0f;
            float next_max = local_max;
            float next_sum = local_sum;
            if (lane == 0U) {
                float score = dot * scale;
                next_max = fmaxf(local_max, score);
                old_scale = local_sum > 0.0f
                    ? lokai_policy_expf(local_max - next_max, numeric_policy)
                    : 0.0f;
                source_scale = lokai_policy_expf(score - next_max, numeric_policy);
                next_sum = local_sum * old_scale + source_scale;
            }
            old_scale = __shfl_sync(0xffffffffU, old_scale, 0);
            source_scale = __shfl_sync(0xffffffffU, source_scale, 0);
            next_max = __shfl_sync(0xffffffffU, next_max, 0);
            next_sum = __shfl_sync(0xffffffffU, next_sum, 0);
            unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
            #pragma unroll
            for (unsigned int item = 0U; item < 8U; ++item) {
                unsigned long long dim = (unsigned long long)lane +
                    (unsigned long long)item * warp_width;
                if (dim < head_dim) {
                    output[item] = output[item] * old_scale +
                        source_scale * v_cache[v_base + dim];
                }
            }
            local_max = next_max;
            local_sum = next_sum;
        }
        #pragma unroll
        for (unsigned int item = 0U; item < 8U; ++item) {
            unsigned long long dim = (unsigned long long)lane +
                (unsigned long long)item * warp_width;
            if (dim < head_dim) {
                partial_output[(unsigned long long)warp * max_head_dim + dim] = output[item];
            }
        }
        if (lane == 0U) {
            partial_max[warp] = local_max;
            partial_sum[warp] = local_sum;
        }
    }
    __syncthreads();

    if (tid == 0U) {
        float global_max = -3.402823466e+38f;
        for (unsigned int item = 0U; item < warp_count; ++item) {
            if (partial_sum[item] > 0.0f) {
                global_max = fmaxf(global_max, partial_max[item]);
            }
        }
        float global_sum = 0.0f;
        for (unsigned int item = 0U; item < warp_count; ++item) {
            float factor = partial_sum[item] > 0.0f
                ? lokai_policy_expf(partial_max[item] - global_max, numeric_policy)
                : 0.0f;
            partial_scale[item] = factor;
            global_sum += partial_sum[item] * factor;
        }
        merged_sum = global_sum;
    }
    __syncthreads();

    unsigned long long output_base = (row * heads + head) * head_dim;
    for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
        float numerator = 0.0f;
        for (unsigned int item = 0U; item < warp_count; ++item) {
            numerator += partial_output[(unsigned long long)item * max_head_dim + dim] *
                partial_scale[item];
        }
        float value = merged_sum > 0.0f ? numerator / merged_sum : 0.0f;
        float gate = projected_q[q_base + head_dim + dim];
        gate = fminf(60.0f, fmaxf(-60.0f, gate));
        float gate_exp = lokai_policy_expf(-gate, numeric_policy);
        core[output_base + dim] = value * (1.0f / (1.0f + gate_exp));
    }
}
