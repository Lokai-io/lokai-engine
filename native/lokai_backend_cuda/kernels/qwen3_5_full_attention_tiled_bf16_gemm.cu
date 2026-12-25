#ifndef LOKAI_IMAGE_POSITION
#define LOKAI_IMAGE_POSITION(p, d) ((float)(p))
#endif

__device__ __forceinline__ unsigned short lokai_tiled_f32_to_bf16_rne(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
    return (unsigned short)((bits + rounding_bias) >> 16U);
}

__device__ __forceinline__ float lokai_tiled_warp_max(float value) {
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value = fmaxf(value, __shfl_down_sync(0xFFFFFFFFU, value, offset));
    }
    return value;
}

__device__ __forceinline__ float lokai_tiled_warp_sum(float value) {
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value += __shfl_down_sync(0xFFFFFFFFU, value, offset);
    }
    return value;
}

extern "C" __global__ void lokai_qwen35_tiled_prepare_q_bf16(
    const float* __restrict__ projected_q,
    const float* __restrict__ q_norm,
    unsigned short* __restrict__ query_bf16,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long kv_head,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long query_heads = heads / kv_heads;
    unsigned long long logical_query = blockIdx.x;
    unsigned long long row = logical_query / query_heads;
    unsigned long long local_head = logical_query - row * query_heads;
    if (gridDim.y > 1) {
        kv_head = blockIdx.y;
        query_bf16 += kv_head * rows * query_heads * head_dim;
    }
    unsigned long long head = kv_head * query_heads + local_head;
    unsigned int lane = threadIdx.x;
    if (kv_heads == 0ULL || heads % kv_heads != 0ULL || kv_head >= kv_heads ||
        row >= rows || head >= heads || head_dim != 256ULL || rope_dim != 64ULL ||
        blockDim.x != 256U) {
        return;
    }
    __shared__ float query[256];
    __shared__ float warp_values[8];
    unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
    float raw = projected_q[q_base + lane];
    float square = raw * raw;
    square = lokai_tiled_warp_sum(square);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = square;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_tiled_warp_sum(value);
        if (lane == 0U) {
            warp_values[0] = value;
        }
    }
    __syncthreads();
    float inverse = rsqrtf(warp_values[0] / (float)head_dim + eps);
    query[lane] = raw * inverse * q_norm[lane];
    __syncthreads();

    unsigned long long half = rope_dim / 2ULL;
    unsigned long long output_base = logical_query * head_dim;
    if ((unsigned long long)lane < half) {
        float exponent = (float)(2U * lane) / (float)rope_dim;
        float inverse_frequency = 1.0F / powf(rope_theta, exponent);
        float angle = LOKAI_IMAGE_POSITION((cache_rows_before + row), lane) * inverse_frequency;
        float cosine = cosf(angle);
        float sine = sinf(angle);
        float first = query[lane];
        float second = query[lane + half];
        query_bf16[output_base + lane] =
            lokai_tiled_f32_to_bf16_rne(first * cosine - second * sine);
        query_bf16[output_base + lane + half] =
            lokai_tiled_f32_to_bf16_rne(second * cosine + first * sine);
    } else if ((unsigned long long)lane >= rope_dim) {
        query_bf16[output_base + lane] = lokai_tiled_f32_to_bf16_rne(query[lane]);
    }
}

extern "C" __global__ void lokai_standard_tiled_prepare_q_bf16(
    const float* __restrict__ projected_q,
    const unsigned short* __restrict__ q_norm,
    unsigned short* __restrict__ query_bf16,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long kv_head,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long query_heads = heads / kv_heads;
    unsigned long long logical_query = blockIdx.x;
    unsigned long long row = logical_query / query_heads;
    unsigned long long local_head = logical_query - row * query_heads;
    unsigned long long head = kv_head * query_heads + local_head;
    unsigned int lane = threadIdx.x;
    if (kv_heads == 0ULL || heads % kv_heads != 0ULL || kv_head >= kv_heads ||
        row >= rows || head >= heads || head_dim > 256ULL || rope_dim > head_dim ||
        blockDim.x != 256U) {
        return;
    }
    __shared__ float query[256];
    __shared__ float warp_values[8];
    unsigned long long q_base = (row * heads + head) * head_dim;
    float raw = lane < head_dim ? projected_q[q_base + lane] : 0.0f;
    float square = raw * raw;
    square = lokai_tiled_warp_sum(square);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = square;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_tiled_warp_sum(value);
        if (lane == 0U) {
            warp_values[0] = value;
        }
    }
    __syncthreads();
    float inverse = rsqrtf(warp_values[0] / (float)head_dim + eps);
    query[lane] = lane < head_dim ? raw * inverse * __uint_as_float((unsigned int)q_norm[lane] << 16U) : 0.0f;
    __syncthreads();

    unsigned long long half = rope_dim / 2ULL;
    unsigned long long output_base = logical_query * head_dim;
    if ((unsigned long long)lane < half) {
        float exponent = (float)(2U * lane) / (float)rope_dim;
        float inverse_frequency = 1.0F / powf(rope_theta, exponent);
        float angle = LOKAI_IMAGE_POSITION((cache_rows_before + row), lane) * inverse_frequency;
        float cosine = cosf(angle);
        float sine = sinf(angle);
        float first = query[lane];
        float second = query[lane + half];
        query_bf16[output_base + lane] =
            lokai_tiled_f32_to_bf16_rne(first * cosine - second * sine);
        query_bf16[output_base + lane + half] =
            lokai_tiled_f32_to_bf16_rne(second * cosine + first * sine);
    } else if ((unsigned long long)lane >= rope_dim && lane < head_dim) {
        query_bf16[output_base + lane] = lokai_tiled_f32_to_bf16_rne(query[lane]);
    }
}

extern "C" __global__ void lokai_standard_tiled_scatter_bf16(
    const float* __restrict__ unused_projected_q,
    const float* __restrict__ grouped_output,
    unsigned short* __restrict__ output,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long kv_head,
    unsigned long long head_dim
) {
    unsigned long long query_heads = heads / kv_heads;
    unsigned long long values = rows * query_heads * head_dim;
    for (unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values; index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long logical_query = index / head_dim;
        unsigned long long dim = index % head_dim;
        unsigned long long row = logical_query / query_heads;
        unsigned long long head = kv_head * query_heads + logical_query % query_heads;
        output[(row * heads + head) * head_dim + dim] =
            lokai_tiled_f32_to_bf16_rne(grouped_output[index]);
    }
}


extern "C" __global__ void lokai_qwen35_tiled_prepare_q_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ q_norm,
    float* __restrict__ query_f32,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long kv_head,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long query_heads = heads / kv_heads;
    unsigned long long logical_query = blockIdx.x;
    unsigned long long row = logical_query / query_heads;
    unsigned long long local_head = logical_query - row * query_heads;
    unsigned long long head = kv_head * query_heads + local_head;
    unsigned int lane = threadIdx.x;
    if (kv_heads == 0ULL || heads % kv_heads != 0ULL || kv_head >= kv_heads ||
        row >= rows || head >= heads || head_dim != 256ULL || rope_dim != 64ULL ||
        blockDim.x != 256U) {
        return;
    }
    __shared__ float query[256];
    __shared__ float warp_values[8];
    unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
    float raw = projected_q[q_base + lane];
    float square = lokai_tiled_warp_sum(raw * raw);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = square;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_tiled_warp_sum(value);
        if (lane == 0U) {
            warp_values[0] = value;
        }
    }
    __syncthreads();
    float inverse = rsqrtf(warp_values[0] / (float)head_dim + eps);
    query[lane] = raw * inverse * q_norm[lane];
    __syncthreads();

    unsigned long long half = rope_dim / 2ULL;
    unsigned long long output_base = logical_query * head_dim;
    if ((unsigned long long)lane < half) {
        float exponent = (float)(2U * lane) / (float)rope_dim;
        float inverse_frequency = 1.0F / powf(rope_theta, exponent);
        float angle = LOKAI_IMAGE_POSITION((cache_rows_before + row), lane) * inverse_frequency;
        float cosine = cosf(angle);
        float sine = sinf(angle);
        float first = query[lane];
        float second = query[lane + half];
        query_f32[output_base + lane] = first * cosine - second * sine;
        query_f32[output_base + lane + half] = second * cosine + first * sine;
    } else if ((unsigned long long)lane >= rope_dim) {
        query_f32[output_base + lane] = query[lane];
    }
}

extern "C" __global__ void lokai_qwen35_tiled_pack_k_v_bf16(
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ packed_k,
    unsigned short* __restrict__ packed_v_transposed,
    unsigned long long prefix_rows,
    unsigned long long kv_heads,
    unsigned long long kv_head,
    unsigned long long head_dim
) {
    unsigned long long values = prefix_rows * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long source = index / head_dim;
        unsigned long long dim = index - source * head_dim;
        unsigned long long input = (source * kv_heads + kv_head) * head_dim + dim;
        packed_k[index] = lokai_tiled_f32_to_bf16_rne(k_cache[input]);
        packed_v_transposed[dim * prefix_rows + source] =
            lokai_tiled_f32_to_bf16_rne(v_cache[input]);
    }
}

extern "C" __global__ void lokai_qwen35_tiled_pack_k_v_f32(
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ packed_k,
    float* __restrict__ packed_v_transposed,
    unsigned long long prefix_rows,
    unsigned long long kv_heads,
    unsigned long long kv_head,
    unsigned long long head_dim
) {
    unsigned long long values = prefix_rows * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long source = index / head_dim;
        unsigned long long dim = index - source * head_dim;
        unsigned long long input = (source * kv_heads + kv_head) * head_dim + dim;
        packed_k[index] = k_cache[input];
        packed_v_transposed[dim * prefix_rows + source] = v_cache[input];
    }
}

extern "C" __global__ void lokai_qwen35_tiled_causal_softmax_bf16(
    const float* __restrict__ scores,
    unsigned short* __restrict__ probabilities,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long query_heads,
    unsigned long long prefix_rows,
    unsigned long long head_dim
) {
    unsigned long long logical_query = blockIdx.x;
    unsigned long long row = logical_query / query_heads;
    unsigned int lane = threadIdx.x;
    if (row >= rows || blockDim.x != 256U || head_dim == 0ULL) {
        return;
    }
    unsigned long long allowed = cache_rows_before + row + 1ULL;
    unsigned long long score_base = logical_query * prefix_rows;
    __shared__ float warp_values[8];
    __shared__ float maximum;
    __shared__ float denominator;

    float local_max = -3.402823466e+38F;
    for (unsigned long long source = lane; source < allowed; source += blockDim.x) {
        local_max = fmaxf(local_max, scores[score_base + source]);
    }
    local_max = lokai_tiled_warp_max(local_max);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = local_max;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : -3.402823466e+38F;
        value = lokai_tiled_warp_max(value);
        if (lane == 0U) {
            maximum = value;
        }
    }
    __syncthreads();

    float local_sum = 0.0F;
    float scale = rsqrtf((float)head_dim);
    for (unsigned long long source = lane; source < allowed; source += blockDim.x) {
        local_sum += expf(scores[score_base + source] * scale - maximum * scale);
    }
    local_sum = lokai_tiled_warp_sum(local_sum);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = local_sum;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_tiled_warp_sum(value);
        if (lane == 0U) {
            denominator = value;
        }
    }
    __syncthreads();

    for (unsigned long long source = lane; source < prefix_rows; source += blockDim.x) {
        float probability = source < allowed && denominator > 0.0F
            ? expf(scores[score_base + source] * scale - maximum * scale) / denominator
            : 0.0F;
        probabilities[score_base + source] = lokai_tiled_f32_to_bf16_rne(probability);
    }
}

extern "C" __global__ void lokai_qwen35_tiled_causal_softmax_f32(
    const float* __restrict__ scores,
    float* __restrict__ probabilities,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long query_heads,
    unsigned long long prefix_rows,
    unsigned long long head_dim
) {
    unsigned long long logical_query = blockIdx.x;
    unsigned long long row = logical_query / query_heads;
    unsigned int lane = threadIdx.x;
    if (row >= rows || blockDim.x != 256U || head_dim == 0ULL) {
        return;
    }
    unsigned long long allowed = cache_rows_before + row + 1ULL;
    unsigned long long score_base = logical_query * prefix_rows;
    __shared__ float warp_values[8];
    __shared__ float maximum;
    __shared__ float denominator;

    float local_max = -3.402823466e+38F;
    for (unsigned long long source = lane; source < allowed; source += blockDim.x) {
        local_max = fmaxf(local_max, scores[score_base + source]);
    }
    local_max = lokai_tiled_warp_max(local_max);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = local_max;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : -3.402823466e+38F;
        value = lokai_tiled_warp_max(value);
        if (lane == 0U) {
            maximum = value;
        }
    }
    __syncthreads();

    float scale = rsqrtf((float)head_dim);
    float local_sum = 0.0F;
    for (unsigned long long source = lane; source < allowed; source += blockDim.x) {
        local_sum += expf((scores[score_base + source] - maximum) * scale);
    }
    local_sum = lokai_tiled_warp_sum(local_sum);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = local_sum;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_tiled_warp_sum(value);
        if (lane == 0U) {
            denominator = value;
        }
    }
    __syncthreads();

    for (unsigned long long source = lane; source < prefix_rows; source += blockDim.x) {
        probabilities[score_base + source] = source < allowed && denominator > 0.0F
            ? expf((scores[score_base + source] - maximum) * scale) / denominator
            : 0.0F;
    }
}

extern "C" __global__ void lokai_qwen35_tiled_gate_scatter_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ grouped_output,
    float* __restrict__ core,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long kv_head,
    unsigned long long head_dim
) {
    unsigned long long query_heads = heads / kv_heads;
    unsigned long long values = rows * query_heads * head_dim;
    if (gridDim.y > 1) {
        kv_head = blockIdx.y;
        grouped_output += kv_head * values;
    }
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long logical_query = index / head_dim;
        unsigned long long dim = index - logical_query * head_dim;
        unsigned long long row = logical_query / query_heads;
        unsigned long long local_head = logical_query - row * query_heads;
        unsigned long long head = kv_head * query_heads + local_head;
        unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
        float gate = fminf(60.0F, fmaxf(-60.0F, projected_q[q_base + head_dim + dim]));
        float sigmoid = 1.0F / (1.0F + expf(-gate));
        core[(row * heads + head) * head_dim + dim] = grouped_output[index] * sigmoid;
    }
}
