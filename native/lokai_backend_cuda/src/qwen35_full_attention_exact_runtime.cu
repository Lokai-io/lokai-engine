// Candidate host-parity expf implementation. The range reduction, lookup data,
// and polynomial follow LLVM libc's Apache-2.0 WITH LLVM-exception AOR expf.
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

struct LokaiHostRotaryCoefficients {
    float cosine[32];
    float sine[32];
};

extern "C" __global__ void lokai_qwen35_full_append_kv_f32(
    const float* projected_k,
    const float* projected_v,
    const float* k_norm,
    float* k_cache,
    float* v_cache,
    unsigned long long row,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps,
    unsigned int use_supplied_rotary,
    LokaiHostRotaryCoefficients rotary
) {
    unsigned long long head = blockIdx.x;
    if (head >= kv_heads || threadIdx.x != 0U) {
        return;
    }
    unsigned long long source_base = head * head_dim;
    unsigned long long cache_base = (row * kv_heads + head) * head_dim;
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
        float cos_value;
        float sin_value;
        if (use_supplied_rotary != 0U) {
            cos_value = rotary.cosine[dim];
            sin_value = rotary.sine[dim];
        } else {
            float exponent = (float)(2ULL * dim) / (float)rope_dim;
            float inv_freq = 1.0f / powf(rope_theta, exponent);
            float angle = (float)row * inv_freq;
            cos_value = cosf(angle);
            sin_value = sinf(angle);
        }
        float a = normalized_key[dim];
        float b = normalized_key[dim + half];
        normalized_key[dim] = a * cos_value - b * sin_value;
        normalized_key[dim + half] = b * cos_value + a * sin_value;
    }
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        k_cache[cache_base + dim] = normalized_key[dim];
    }
}

// Exact cached-step variant. Rust supplies coefficients evaluated through the
// same host f32 libm contract as the compatibility oracle.
extern "C" __global__ void lokai_qwen35_full_append_kv_host_parity_f32(
    const float* projected_k,
    const float* projected_v,
    const float* k_norm,
    float* k_cache,
    float* v_cache,
    unsigned long long row,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps,
    LokaiHostRotaryCoefficients rotary
) {
    unsigned long long head = blockIdx.x;
    if (head >= kv_heads || threadIdx.x != 0U) {
        return;
    }
    unsigned long long source_base = head * head_dim;
    unsigned long long cache_base = (row * kv_heads + head) * head_dim;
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
        float cos_value = rotary.cosine[dim];
        float sin_value = rotary.sine[dim];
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

extern "C" __global__ void lokai_qwen35_full_attention_f32(
    const float* projected_q,
    const float* q_norm,
    const float* k_cache,
    const float* v_cache,
    float* core,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    if (head >= heads) {
        return;
    }
    extern __shared__ float shared[];
    float* query = shared;
    float* weights = shared + head_dim;
    unsigned long long q_base = head * 2ULL * head_dim;
    if (threadIdx.x == 0U) {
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
        unsigned long long position = rows - 1ULL;
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {
            float exponent = (float)(2ULL * dim) / (float)rope_dim;
            float inv_freq = 1.0f / powf(rope_theta, exponent);
            float angle = (float)position * inv_freq;
            float cos_value = cosf(angle);
            float sin_value = sinf(angle);
            float a = query[dim];
            float b = query[dim + half];
            query[dim] = a * cos_value - b * sin_value;
            query[dim + half] = b * cos_value + a * sin_value;
        }

        unsigned long long repeats = heads / kv_heads;
        unsigned long long kv_head = head / repeats;
        float scale = 1.0f / sqrtf((float)head_dim);
        float max_score = -3.402823466e+38f;
        for (unsigned long long source = 0ULL; source < rows; ++source) {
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
        float weight_sum = 0.0f;
        for (unsigned long long source = 0ULL; source < rows; ++source) {
            float weight = expf(weights[source] - max_score);
            weights[source] = weight;
            weight_sum += weight;
        }
        if (weight_sum > 0.0f) {
            for (unsigned long long source = 0ULL; source < rows; ++source) {
                weights[source] /= weight_sum;
            }
        }
    }
    __syncthreads();

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    unsigned long long output_base = head * head_dim;
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float value = 0.0f;
        for (unsigned long long source = 0ULL; source < rows; ++source) {
            unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
            value += weights[source] * v_cache[v_base + dim];
        }
        float gate = projected_q[q_base + head_dim + dim];
        gate = fminf(60.0f, fmaxf(-60.0f, gate));
        core[output_base + dim] = value * (1.0f / (1.0f + expf(-gate)));
    }
}

extern "C" __global__ void lokai_qwen35_full_attention_parallel_dot_f32(
    const float* projected_q,
    const float* q_norm,
    const float* k_cache,
    const float* v_cache,
    float* core,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long tid = threadIdx.x;
    if (head >= heads || tid >= head_dim) {
        return;
    }
    extern __shared__ float shared[];
    float* query = shared;
    float* dot_scratch = shared + head_dim;
    float* weights = dot_scratch + blockDim.x;
    unsigned long long q_base = head * 2ULL * head_dim;
    if (tid == 0U) {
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
        unsigned long long position = rows - 1ULL;
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {
            float exponent = (float)(2ULL * dim) / (float)rope_dim;
            float inv_freq = 1.0f / powf(rope_theta, exponent);
            float angle = (float)position * inv_freq;
            float cos_value = cosf(angle);
            float sin_value = sinf(angle);
            float a = query[dim];
            float b = query[dim + half];
            query[dim] = a * cos_value - b * sin_value;
            query[dim + half] = b * cos_value + a * sin_value;
        }
    }
    __syncthreads();

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    float scale = 1.0f / sqrtf((float)head_dim);
    float max_score = -3.402823466e+38f;
    for (unsigned long long source = 0ULL; source < rows; ++source) {
        unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
            dot += query[dim] * k_cache[k_base + dim];
        }
        dot_scratch[tid] = dot;
        __syncthreads();
        for (unsigned long long stride = blockDim.x / 2ULL; stride > 0ULL; stride >>= 1ULL) {
            if (tid < stride) {
                dot_scratch[tid] += dot_scratch[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0U) {
            float score = dot_scratch[0] * scale;
            weights[source] = score;
            if (score > max_score) {
                max_score = score;
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
        float weight_sum = 0.0f;
        for (unsigned long long source = 0ULL; source < rows; ++source) {
            float weight = expf(weights[source] - max_score);
            weights[source] = weight;
            weight_sum += weight;
        }
        if (weight_sum > 0.0f) {
            for (unsigned long long source = 0ULL; source < rows; ++source) {
                weights[source] /= weight_sum;
            }
        }
    }
    __syncthreads();

    unsigned long long output_base = head * head_dim;
    for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
        float value = 0.0f;
        for (unsigned long long source = 0ULL; source < rows; ++source) {
            unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
            value += weights[source] * v_cache[v_base + dim];
        }
        float gate = projected_q[q_base + head_dim + dim];
        gate = fminf(60.0f, fmaxf(-60.0f, gate));
        core[output_base + dim] = value * (1.0f / (1.0f + expf(-gate)));
    }
}

// Exact-tree candidate for PB1 decode. The reductions above warp width keep
// the same pairwise order as the shared-memory reference; only the final
// 32-lane tail moves to shuffle instructions. The next source's scratch-fill
// barrier is also the rendezvous for the prior source, so a second barrier at
// the end of every source would only serialize the block.
extern "C" __global__ void lokai_qwen35_full_attention_parallel_dot_warp_tail_f32(
    const float* projected_q,
    const float* q_norm,
    const float* k_cache,
    const float* v_cache,
    float* core,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long tid = threadIdx.x;
    if (head >= heads || blockDim.x != head_dim || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }
    extern __shared__ float shared[];
    float* query = shared;
    float* dot_scratch = shared + head_dim;
    float* weights = dot_scratch + blockDim.x;
    unsigned long long q_base = head * 2ULL * head_dim;
    if (tid == 0U) {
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
        unsigned long long position = rows - 1ULL;
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {
            float exponent = (float)(2ULL * dim) / (float)rope_dim;
            float inv_freq = 1.0f / powf(rope_theta, exponent);
            float angle = (float)position * inv_freq;
            float cos_value = cosf(angle);
            float sin_value = sinf(angle);
            float a = query[dim];
            float b = query[dim + half];
            query[dim] = a * cos_value - b * sin_value;
            query[dim + half] = b * cos_value + a * sin_value;
        }
    }
    __syncthreads();

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    float scale = 1.0f / sqrtf((float)head_dim);
    float max_score = -3.402823466e+38f;
    for (unsigned long long source = 0ULL; source < rows; ++source) {
        unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
        float dot = query[tid] * k_cache[k_base + tid];
        dot_scratch[tid] = dot;
        __syncthreads();
        for (unsigned int stride = blockDim.x / 2U; stride >= 32U; stride >>= 1U) {
            if (tid < stride) {
                dot_scratch[tid] += dot_scratch[tid + stride];
            }
            __syncthreads();
        }
        if (tid < 32U) {
            dot = dot_scratch[tid];
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                dot += __shfl_down_sync(0xffffffffU, dot, offset);
            }
            if (tid == 0U) {
                float score = dot * scale;
                weights[source] = score;
                if (score > max_score) {
                    max_score = score;
                }
            }
        }
    }

    if (tid == 0U) {
        float weight_sum = 0.0f;
        for (unsigned long long source = 0ULL; source < rows; ++source) {
            float weight = expf(weights[source] - max_score);
            weights[source] = weight;
            weight_sum += weight;
        }
        if (weight_sum > 0.0f) {
            for (unsigned long long source = 0ULL; source < rows; ++source) {
                weights[source] /= weight_sum;
            }
        }
    }
    __syncthreads();

    unsigned long long output_base = head * head_dim;
    for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
        float value = 0.0f;
        for (unsigned long long source = 0ULL; source < rows; ++source) {
            unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
            value += weights[source] * v_cache[v_base + dim];
        }
        float gate = projected_q[q_base + head_dim + dim];
        gate = fminf(60.0f, fmaxf(-60.0f, gate));
        core[output_base + dim] = value * (1.0f / (1.0f + expf(-gate)));
    }
}

extern "C" __global__ void lokai_qwen35_full_attention_bounded_online_f32(
    const float* projected_q,
    const float* q_norm,
    const float* k_cache,
    const float* v_cache,
    float* core,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long tid = threadIdx.x;
    if (head >= heads || tid >= head_dim || blockDim.x < 2U) {
        return;
    }
    extern __shared__ float shared[];
    float* query = shared;
    float* dot_scratch = shared + head_dim;
    unsigned long long q_base = head * 2ULL * head_dim;
    if (tid == 0U) {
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
        unsigned long long position = rows - 1ULL;
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {
            float exponent = (float)(2ULL * dim) / (float)rope_dim;
            float inv_freq = 1.0f / powf(rope_theta, exponent);
            float angle = (float)position * inv_freq;
            float cos_value = cosf(angle);
            float sin_value = sinf(angle);
            float a = query[dim];
            float b = query[dim + half];
            query[dim] = a * cos_value - b * sin_value;
            query[dim + half] = b * cos_value + a * sin_value;
        }
    }
    __syncthreads();

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    float scale = 1.0f / sqrtf((float)head_dim);
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float value = 0.0f;
    for (unsigned long long source = 0ULL; source < rows; ++source) {
        unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
            dot += query[dim] * k_cache[k_base + dim];
        }
        dot_scratch[tid] = dot;
        __syncthreads();
        for (unsigned long long stride = blockDim.x / 2ULL; stride > 0ULL; stride >>= 1ULL) {
            if (tid < stride) {
                dot_scratch[tid] += dot_scratch[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0U) {
            float score = dot_scratch[0] * scale;
            float next_max = fmaxf(running_max, score);
            float previous_scale = running_sum > 0.0f
                ? expf(running_max - next_max)
                : 0.0f;
            float weight = expf(score - next_max);
            running_sum = running_sum * previous_scale + weight;
            running_max = next_max;
            dot_scratch[0] = previous_scale;
            dot_scratch[1] = weight;
        }
        __syncthreads();
        float previous_scale = dot_scratch[0];
        float weight = dot_scratch[1];
        unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
        value = value * previous_scale + weight * v_cache[v_base + tid];
        __syncthreads();
    }

    if (tid == 0U) {
        dot_scratch[0] = running_sum;
    }
    __syncthreads();
    float denominator = dot_scratch[0];
    if (denominator > 0.0f) {
        value /= denominator;
    }
    unsigned long long output_base = head * head_dim;
    float gate = projected_q[q_base + head_dim + tid];
    gate = fminf(60.0f, fmaxf(-60.0f, gate));
    core[output_base + tid] = value * (1.0f / (1.0f + expf(-gate)));
}

extern "C" __global__ void lokai_qwen35_full_append_kv_rows_f32(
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
    if (head >= kv_heads || row >= rows || threadIdx.x != 0U) {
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

extern "C" __global__ void lokai_qwen35_full_attention_rows_parallel_dot_f32(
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
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    unsigned long long tid = threadIdx.x;
    if (head >= heads || row >= rows || tid >= head_dim) {
        return;
    }
    extern __shared__ float shared[];
    float* query = shared;
    float* dot_scratch = shared + head_dim;
    float* weights = dot_scratch + blockDim.x;
    unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
    unsigned long long prefix_rows = cache_rows_before + row + 1ULL;
    if (tid == 0U) {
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
            unsigned long long position = prefix_rows - 1ULL;
            for (unsigned long long dim = 0ULL; dim < half; ++dim) {
                float exponent = (float)(2ULL * dim) / (float)rope_dim;
                float inv_freq = 1.0f / powf(rope_theta, exponent);
                float angle = (float)position * inv_freq;
                float cos_value = cosf(angle);
                float sin_value = sinf(angle);
                float a = query[dim];
                float b = query[dim + half];
                query[dim] = a * cos_value - b * sin_value;
                query[dim + half] = b * cos_value + a * sin_value;
            }
        }
    }
    __syncthreads();

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    float scale = 1.0f / sqrtf((float)head_dim);
    float max_score = -3.402823466e+38f;
    for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
        unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
            dot += query[dim] * k_cache[k_base + dim];
        }
        dot_scratch[tid] = dot;
        __syncthreads();
        for (unsigned long long stride = blockDim.x / 2ULL; stride > 0ULL; stride >>= 1ULL) {
            if (tid < stride) {
                dot_scratch[tid] += dot_scratch[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0U) {
            float score = dot_scratch[0] * scale;
            weights[source] = score;
            if (score > max_score) {
                max_score = score;
            }
        }
        __syncthreads();
    }

    if (tid == 0U) {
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
        if (weight_sum > 0.0f) {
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

extern "C" __global__ void lokai_qwen35_full_attention_rows_bounded_online_f32(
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
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    unsigned long long tid = threadIdx.x;
    if (head >= heads || row >= rows || tid >= head_dim || blockDim.x < 2U) {
        return;
    }
    extern __shared__ float shared[];
    float* query = shared;
    float* dot_scratch = shared + head_dim;
    unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
    unsigned long long prefix_rows = cache_rows_before + row + 1ULL;
    if (tid == 0U) {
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
            unsigned long long position = prefix_rows - 1ULL;
            for (unsigned long long dim = 0ULL; dim < half; ++dim) {
                float exponent = (float)(2ULL * dim) / (float)rope_dim;
                float inv_freq = 1.0f / powf(rope_theta, exponent);
                float angle = (float)position * inv_freq;
                float cos_value = cosf(angle);
                float sin_value = sinf(angle);
                float a = query[dim];
                float b = query[dim + half];
                query[dim] = a * cos_value - b * sin_value;
                query[dim + half] = b * cos_value + a * sin_value;
            }
        }
    }
    __syncthreads();

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    float scale = 1.0f / sqrtf((float)head_dim);
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float value = 0.0f;
    for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
        unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
            dot += query[dim] * k_cache[k_base + dim];
        }
        dot_scratch[tid] = dot;
        __syncthreads();
        for (unsigned long long stride = blockDim.x / 2ULL; stride > 0ULL; stride >>= 1ULL) {
            if (tid < stride) {
                dot_scratch[tid] += dot_scratch[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0U) {
            float score = dot_scratch[0] * scale;
            float next_max = fmaxf(running_max, score);
            float previous_delta = running_max - next_max;
            float weight_delta = score - next_max;
            float previous_scale = running_sum > 0.0f
                ? ((numeric_policy & 4U) != 0U
                    ? lokai_host_parity_expf(previous_delta)
                    : ((numeric_policy & 2U) != 0U
                        ? (float)exp((double)previous_delta)
                        : expf(previous_delta)))
                : 0.0f;
            float weight = (numeric_policy & 4U) != 0U
                ? lokai_host_parity_expf(weight_delta)
                : ((numeric_policy & 2U) != 0U
                    ? (float)exp((double)weight_delta)
                    : expf(weight_delta));
            running_sum = running_sum * previous_scale + weight;
            running_max = next_max;
            dot_scratch[0] = previous_scale;
            dot_scratch[1] = weight;
        }
        __syncthreads();
        float previous_scale = dot_scratch[0];
        float weight = dot_scratch[1];
        unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
        value = value * previous_scale + weight * v_cache[v_base + tid];
        __syncthreads();
    }

    if (tid == 0U) {
        dot_scratch[0] = running_sum;
    }
    __syncthreads();
    float denominator = dot_scratch[0];
    if (denominator > 0.0f) {
        value /= denominator;
    }
    unsigned long long output_base = (row * heads + head) * head_dim;
    float gate = projected_q[q_base + head_dim + tid];
    gate = fminf(60.0f, fmaxf(-60.0f, gate));
    float gate_exp = (numeric_policy & 4U) != 0U
        ? lokai_host_parity_expf(-gate)
        : ((numeric_policy & 2U) != 0U
            ? (float)exp((double)(-gate))
            : expf(-gate));
    core[output_base + tid] = value * (1.0f / (1.0f + gate_exp));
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
    unsigned int numeric_policy,
    LokaiHostRotaryCoefficients rotary
) {
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    if (head >= heads || row >= rows) {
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
            ? lokai_host_parity_expf(-gate)
            : ((numeric_policy & 2U) != 0U
                ? (float)exp((double)(-gate))
                : expf(-gate));
        core[output_base + dim] = value * (1.0f / (1.0f + gate_exp));
    }
}

extern "C" __global__ void lokai_qwen35_full_attention_rows_source_order_gqa_fused_f32(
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
    const unsigned long long max_query_heads_per_kv = 8ULL;
    unsigned long long query_heads_per_kv = kv_heads == 0ULL ? 0ULL : heads / kv_heads;
    unsigned long long group_heads = (numeric_policy >> 8U) & 255U;
    unsigned long long groups_per_kv = group_heads == 0ULL
        ? 0ULL
        : (query_heads_per_kv + group_heads - 1ULL) / group_heads;
    unsigned long long group_block = blockIdx.x;
    unsigned long long kv_head = groups_per_kv == 0ULL ? kv_heads : group_block / groups_per_kv;
    unsigned long long group_within_kv = groups_per_kv == 0ULL ? 0ULL : group_block % groups_per_kv;
    unsigned long long group_head_start = group_within_kv * group_heads;
    unsigned long long row = blockIdx.y;
    if (kv_head >= kv_heads || row >= rows || kv_heads == 0ULL || heads % kv_heads != 0ULL ||
        group_heads < 2ULL || group_heads > max_query_heads_per_kv ||
        group_head_start >= query_heads_per_kv) {
        return;
    }
    if (query_heads_per_kv < 2ULL || query_heads_per_kv > max_query_heads_per_kv) {
        return;
    }
    unsigned long long query_heads_in_group = query_heads_per_kv - group_head_start;
    if (query_heads_in_group > group_heads) {
        query_heads_in_group = group_heads;
    }
    unsigned long long tid = threadIdx.x;
    unsigned long long prefix_rows = cache_rows_before + row + 1ULL;
    unsigned long long final_rows = cache_rows_before + rows;
    extern __shared__ float shared[];
    float* queries = shared;
    float* weights = queries + query_heads_in_group * head_dim;

    if (tid == 0ULL) {
        for (unsigned long long local_head = 0ULL;
             local_head < query_heads_in_group;
             ++local_head) {
            unsigned long long head =
                kv_head * query_heads_per_kv + group_head_start + local_head;
            unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
            unsigned long long query_base = local_head * head_dim;
            if ((numeric_policy & 8U) != 0U) {
                unsigned long long canonical_base = (row * heads + head) * head_dim;
                for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                    queries[query_base + dim] = canonical_q[canonical_base + dim];
                }
            } else if ((numeric_policy & 1U) != 0U) {
                for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                    queries[query_base + dim] = projected_q[q_base + dim];
                }
            } else {
                double sum = 0.0;
                for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                    double value = (double)projected_q[q_base + dim];
                    sum += value * value;
                }
                double inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
                for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                    queries[query_base + dim] = (float)(
                        (double)projected_q[q_base + dim] * inv * (double)q_norm[dim]
                    );
                }
                unsigned long long half = rope_dim / 2ULL;
                unsigned long long position = prefix_rows - 1ULL;
                for (unsigned long long dim = 0ULL; dim < half; ++dim) {
                    float exponent = (float)(2ULL * dim) / (float)rope_dim;
                    float inv_freq = 1.0f / powf(rope_theta, exponent);
                    float angle = (float)position * inv_freq;
                    float cos_value = cosf(angle);
                    float sin_value = sinf(angle);
                    float a = queries[query_base + dim];
                    float b = queries[query_base + dim + half];
                    queries[query_base + dim] = a * cos_value - b * sin_value;
                    queries[query_base + dim + half] = b * cos_value + a * sin_value;
                }
            }
        }
    }
    __syncthreads();

    if ((numeric_policy & 16U) != 0U) {
        for (unsigned long long source = tid; source < prefix_rows; source += blockDim.x) {
            unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
            float dots[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
                float key = k_cache[k_base + dim];
                for (unsigned long long local_head = 0ULL;
                     local_head < query_heads_in_group;
                     ++local_head) {
                    dots[local_head] += queries[local_head * head_dim + dim] * key;
                }
            }
            float scale = 1.0f / sqrtf((float)head_dim);
            for (unsigned long long local_head = 0ULL;
                 local_head < query_heads_in_group;
                 ++local_head) {
                weights[local_head * final_rows + source] = dots[local_head] * scale;
            }
        }
        __syncthreads();
    }

    if (tid == 0ULL) {
        for (unsigned long long local_head = 0ULL;
             local_head < query_heads_in_group;
             ++local_head) {
            float* head_weights = weights + local_head * final_rows;
            float max_score = -3.402823466e+38f;
            for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
                float score = head_weights[source];
                if (score > max_score) {
                    max_score = score;
                }
            }
            float weight_sum = 0.0f;
            for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
                float delta = head_weights[source] - max_score;
                float weight = (numeric_policy & 4U) != 0U
                    ? lokai_host_parity_expf(delta)
                    : ((numeric_policy & 2U) != 0U
                        ? (float)exp((double)delta)
                        : expf(delta));
                head_weights[source] = weight;
                weight_sum += weight;
            }
            if (weight_sum > 0.0f) {
                for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
                    head_weights[source] /= weight_sum;
                }
            }
        }
    }
    __syncthreads();

    for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {
        float values[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
            unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
            float source_value = v_cache[v_base + dim];
            for (unsigned long long local_head = 0ULL;
                 local_head < query_heads_in_group;
                 ++local_head) {
                values[local_head] +=
                    weights[local_head * final_rows + source] * source_value;
            }
        }
        for (unsigned long long local_head = 0ULL;
             local_head < query_heads_in_group;
             ++local_head) {
            unsigned long long head =
                kv_head * query_heads_per_kv + group_head_start + local_head;
            unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
            unsigned long long output_base = (row * heads + head) * head_dim;
            float gate = projected_q[q_base + head_dim + dim];
            gate = fminf(60.0f, fmaxf(-60.0f, gate));
            float gate_exp = (numeric_policy & 4U) != 0U
                ? lokai_host_parity_expf(-gate)
                : ((numeric_policy & 2U) != 0U
                    ? (float)exp((double)(-gate))
                    : expf(-gate));
            core[output_base + dim] =
                values[local_head] * (1.0f / (1.0f + gate_exp));
        }
    }
}

extern "C" __global__ void lokai_qwen36_qk_preprocess_host_rotary_f32(
    const float* projected_q,
    const float* projected_k,
    const float* q_norm,
    const float* k_norm,
    const float* rope_cos,
    const float* rope_sin,
    float* canonical_q,
    float* canonical_k,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    unsigned long long position_base,
    float eps
) {
    if (threadIdx.x != 0U || head_dim == 0ULL || rope_dim == 0ULL) {
        return;
    }
    unsigned long long q_head_rows = rows * heads;
    unsigned long long k_head_rows = rows * kv_heads;
    unsigned long long total_head_rows = q_head_rows + k_head_rows;
    for (unsigned long long global_head_row = blockIdx.x;
         global_head_row < total_head_rows;
         global_head_row += gridDim.x) {
        bool is_q = global_head_row < q_head_rows;
        unsigned long long local_head_row = is_q
            ? global_head_row
            : global_head_row - q_head_rows;
        unsigned long long row_heads = is_q ? heads : kv_heads;
        unsigned long long row = local_head_row / row_heads;
        unsigned long long source_stride = is_q ? 2ULL * head_dim : head_dim;
        unsigned long long source_base = local_head_row * source_stride;
        unsigned long long output_base = local_head_row * head_dim;
        const float* source = is_q ? projected_q : projected_k;
        const float* norm = is_q ? q_norm : k_norm;
        float* output = is_q ? canonical_q : canonical_k;

        double sum = 0.0;
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            double value = (double)source[source_base + dim];
            sum += value * value;
        }
        double inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            output[output_base + dim] = (float)(
                (double)source[source_base + dim] * inv * (double)norm[dim]
            );
        }

        unsigned long long position = position_base + row;
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long trig_base = position * half;
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {
            float cos_value = rope_cos[trig_base + dim];
            float sin_value = rope_sin[trig_base + dim];
            float a = output[output_base + dim];
            float b = output[output_base + dim + half];
            output[output_base + dim] = a * cos_value - b * sin_value;
            output[output_base + dim + half] = b * cos_value + a * sin_value;
        }
    }
}
