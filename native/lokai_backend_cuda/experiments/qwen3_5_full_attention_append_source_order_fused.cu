extern "C" __global__ void lokai_qwen35_full_append_attention_rows_source_order_f32(
    const float* projected_q,
    const float* projected_k,
    const float* projected_v,
    const float* canonical_q,
    const float* q_norm,
    const float* k_norm,
    float* k_cache,
    float* v_cache,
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
    LokaiHostRotaryCoefficients rotary
) {
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    if (head >= heads || row >= rows || rows != 1ULL) {
        return;
    }

    unsigned long long tid = threadIdx.x;
    extern __shared__ float shared[];
    float* query = shared;
    float* current_key = query + head_dim;
    float* weights = current_key + head_dim;
    unsigned long long prefix_rows = cache_rows_before + 1ULL;
    float* reduction = weights + prefix_rows;
    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    unsigned long long q_base = head * 2ULL * head_dim;
    unsigned long long kv_base = kv_head * head_dim;
    unsigned long long cache_base =
        (cache_rows_before * kv_heads + kv_head) * head_dim;

    if (tid == 0ULL) {
        if ((numeric_policy & 8U) != 0U) {
            unsigned long long canonical_base = head * head_dim;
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
                float cos_value = rotary.cosine[dim];
                float sin_value = rotary.sine[dim];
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

        double key_sum = 0.0;
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            double value = (double)projected_k[kv_base + dim];
            key_sum += value * value;
        }
        double key_inv = 1.0 / sqrt(key_sum / (double)head_dim + (double)eps);
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            current_key[dim] = (float)(
                (double)projected_k[kv_base + dim]
                    * key_inv
                    * (double)k_norm[dim]
            );
        }
        unsigned long long half = rope_dim / 2ULL;
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {
            float cos_value = rotary.cosine[dim];
            float sin_value = rotary.sine[dim];
            float a = current_key[dim];
            float b = current_key[dim + half];
            current_key[dim] = __fsub_rn(
                __fmul_rn(a, cos_value),
                __fmul_rn(b, sin_value)
            );
            current_key[dim + half] = __fadd_rn(
                __fmul_rn(b, cos_value),
                __fmul_rn(a, sin_value)
            );
        }

        // One query head per KV group commits the row for future tokens. All
        // heads consume the current K/V directly, so no cross-block barrier is
        // required before this token's attention work.
        if ((head % repeats) == 0ULL) {
            for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                k_cache[cache_base + dim] = current_key[dim];
                v_cache[cache_base + dim] = projected_v[kv_base + dim];
            }
        }
    }

    if ((numeric_policy & 16U) != 0U) {
        __syncthreads();
        float scale = 1.0f / sqrtf((float)head_dim);
        for (unsigned long long source = tid; source < prefix_rows; source += blockDim.x) {
            float dot = 0.0f;
            if (source == cache_rows_before) {
                for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                    dot += query[dim] * current_key[dim];
                }
            } else {
                unsigned long long source_base =
                    (source * kv_heads + kv_head) * head_dim;
                for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                    dot += query[dim] * k_cache[source_base + dim];
                }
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
                ? lokai_host_parity_expf(delta)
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
                float dot = 0.0f;
                if (source == cache_rows_before) {
                    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                        dot += query[dim] * current_key[dim];
                    }
                } else {
                    unsigned long long source_base =
                        (source * kv_heads + kv_head) * head_dim;
                    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                        dot += query[dim] * k_cache[source_base + dim];
                    }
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
                ? lokai_host_parity_expf(delta)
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

    unsigned long long output_base = head * head_dim;
    for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
        float value = 0.0f;
        for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
            float source_value;
            if (source == cache_rows_before) {
                source_value = projected_v[kv_base + dim];
            } else {
                unsigned long long source_base =
                    (source * kv_heads + kv_head) * head_dim;
                source_value = v_cache[source_base + dim];
            }
            value += weights[source] * source_value;
        }
        if ((numeric_policy & 64U) != 0U && reduction[0] > 0.0f) {
            value /= reduction[0];
        }
        float gate = projected_q[q_base + head_dim + dim];
        gate = fminf(60.0f, fmaxf(-60.0f, gate));
        float gate_exp = (numeric_policy & 4U) != 0U
            ? lokai_host_parity_expf(-gate)
            : ((numeric_policy & 2U) != 0U
                ? (float)exp((double)(-gate))
                : expf(-gate));
        core[output_base + dim] = value * (1.0f / (1.0f + gate_exp));
    }
}
