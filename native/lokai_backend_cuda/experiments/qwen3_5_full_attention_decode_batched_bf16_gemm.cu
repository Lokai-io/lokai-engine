__device__ __forceinline__ unsigned short lokai_decode_f32_to_bf16_rne(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
    return (unsigned short)((bits + rounding_bias) >> 16U);
}

__device__ __forceinline__ float lokai_decode_warp_max(float value) {
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value = fmaxf(value, __shfl_down_sync(0xFFFFFFFFU, value, offset));
    }
    return value;
}

__device__ __forceinline__ float lokai_decode_warp_sum(float value) {
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value += __shfl_down_sync(0xFFFFFFFFU, value, offset);
    }
    return value;
}

struct LokaiDecodeRotaryCoefficients {
    float cosine[32];
    float sine[32];
};

extern "C" __global__ void lokai_qwen35_decode_prepare_q_bf16_all(
    const float* __restrict__ projected_q,
    const float* __restrict__ q_norm,
    unsigned short* __restrict__ query_bf16,
    unsigned long long position,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps,
    unsigned int use_supplied_rotary,
    LokaiDecodeRotaryCoefficients supplied_rotary
) {
    unsigned long long head = blockIdx.x;
    unsigned int lane = threadIdx.x;
    if (head >= heads || head_dim != 256ULL || rope_dim != 64ULL || blockDim.x != 256U) {
        return;
    }
    __shared__ float query[256];
    __shared__ float warp_values[8];
    unsigned long long q_base = head * 2ULL * head_dim;
    float raw = projected_q[q_base + lane];
    float square = lokai_decode_warp_sum(raw * raw);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = square;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_decode_warp_sum(value);
        if (lane == 0U) {
            warp_values[0] = value;
        }
    }
    __syncthreads();
    query[lane] = raw * rsqrtf(warp_values[0] / (float)head_dim + eps) * q_norm[lane];
    __syncthreads();

    unsigned long long half = rope_dim / 2ULL;
    unsigned long long output_base = head * head_dim;
    if ((unsigned long long)lane < half) {
        float cosine;
        float sine;
        if (use_supplied_rotary != 0U) {
            cosine = supplied_rotary.cosine[lane];
            sine = supplied_rotary.sine[lane];
        } else {
            float exponent = (float)(2U * lane) / (float)rope_dim;
            float inverse_frequency = 1.0F / powf(rope_theta, exponent);
            float angle = (float)position * inverse_frequency;
            cosine = cosf(angle);
            sine = sinf(angle);
        }
        float first = query[lane];
        float second = query[lane + half];
        query_bf16[output_base + lane] =
            lokai_decode_f32_to_bf16_rne(first * cosine - second * sine);
        query_bf16[output_base + lane + half] =
            lokai_decode_f32_to_bf16_rne(second * cosine + first * sine);
    } else if ((unsigned long long)lane >= rope_dim) {
        query_bf16[output_base + lane] = lokai_decode_f32_to_bf16_rne(query[lane]);
    }
}

extern "C" __global__ void lokai_qwen35_decode_pack_k_v_bf16_all(
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ packed_k,
    unsigned short* __restrict__ packed_v_transposed,
    unsigned long long prefix_rows,
    unsigned long long kv_heads,
    unsigned long long head_dim
) {
    unsigned long long values = kv_heads * prefix_rows * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long dim = index % head_dim;
        unsigned long long row_and_head = index / head_dim;
        unsigned long long source = row_and_head % prefix_rows;
        unsigned long long kv_head = row_and_head / prefix_rows;
        unsigned long long input = (source * kv_heads + kv_head) * head_dim + dim;
        packed_k[index] = lokai_decode_f32_to_bf16_rne(k_cache[input]);
        unsigned long long value_output =
            (kv_head * head_dim + dim) * prefix_rows + source;
        packed_v_transposed[value_output] = lokai_decode_f32_to_bf16_rne(v_cache[input]);
    }
}

extern "C" __global__ void lokai_qwen35_decode_pack_k_v_bf16_natural_all(
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ packed_k,
    unsigned short* __restrict__ packed_v,
    unsigned long long prefix_rows,
    unsigned long long cache_capacity_rows,
    unsigned long long kv_heads,
    unsigned long long head_dim
) {
    unsigned long long values = kv_heads * prefix_rows * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long dim = index % head_dim;
        unsigned long long row_and_head = index / head_dim;
        unsigned long long source = row_and_head % prefix_rows;
        unsigned long long kv_head = row_and_head / prefix_rows;
        unsigned long long input = (source * kv_heads + kv_head) * head_dim + dim;
        unsigned long long output =
            (kv_head * cache_capacity_rows + source) * head_dim + dim;
        packed_k[output] = lokai_decode_f32_to_bf16_rne(k_cache[input]);
        packed_v[output] = lokai_decode_f32_to_bf16_rne(v_cache[input]);
    }
}

extern "C" __global__ void lokai_qwen35_decode_append_k_v_bf16_natural_all(
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ packed_k,
    unsigned short* __restrict__ packed_v,
    unsigned long long row,
    unsigned long long cache_capacity_rows,
    unsigned long long kv_heads,
    unsigned long long head_dim
) {
    unsigned long long values = kv_heads * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long kv_head = index / head_dim;
        unsigned long long dim = index - kv_head * head_dim;
        unsigned long long input = (row * kv_heads + kv_head) * head_dim + dim;
        unsigned long long output =
            (kv_head * cache_capacity_rows + row) * head_dim + dim;
        packed_k[output] = lokai_decode_f32_to_bf16_rne(k_cache[input]);
        packed_v[output] = lokai_decode_f32_to_bf16_rne(v_cache[input]);
    }
}

extern "C" __global__ void lokai_qwen35_decode_softmax_bf16_all(
    const float* __restrict__ scores,
    unsigned short* __restrict__ probabilities,
    unsigned long long heads,
    unsigned long long prefix_rows,
    unsigned long long head_dim
) {
    unsigned long long head = blockIdx.x;
    unsigned int lane = threadIdx.x;
    if (head >= heads || blockDim.x != 256U || prefix_rows == 0ULL || head_dim == 0ULL) {
        return;
    }
    unsigned long long base = head * prefix_rows;
    __shared__ float warp_values[8];
    __shared__ float maximum;
    __shared__ float denominator;

    float local_max = -3.402823466e+38F;
    for (unsigned long long source = lane; source < prefix_rows; source += blockDim.x) {
        local_max = fmaxf(local_max, scores[base + source]);
    }
    local_max = lokai_decode_warp_max(local_max);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = local_max;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : -3.402823466e+38F;
        value = lokai_decode_warp_max(value);
        if (lane == 0U) {
            maximum = value;
        }
    }
    __syncthreads();

    float scale = rsqrtf((float)head_dim);
    float local_sum = 0.0F;
    for (unsigned long long source = lane; source < prefix_rows; source += blockDim.x) {
        local_sum += expf(scores[base + source] * scale - maximum * scale);
    }
    local_sum = lokai_decode_warp_sum(local_sum);
    if ((lane & 31U) == 0U) {
        warp_values[lane >> 5U] = local_sum;
    }
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_decode_warp_sum(value);
        if (lane == 0U) {
            denominator = value;
        }
    }
    __syncthreads();

    for (unsigned long long source = lane; source < prefix_rows; source += blockDim.x) {
        float probability = denominator > 0.0F
            ? expf(scores[base + source] * scale - maximum * scale) / denominator
            : 0.0F;
        probabilities[base + source] = lokai_decode_f32_to_bf16_rne(probability);
    }
}

extern "C" __global__ void lokai_qwen35_decode_gate_scatter_f32_all(
    const float* __restrict__ projected_q,
    const float* __restrict__ grouped_output,
    float* __restrict__ core,
    unsigned long long heads,
    unsigned long long head_dim
) {
    unsigned long long values = heads * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long head = index / head_dim;
        unsigned long long dim = index - head * head_dim;
        unsigned long long q_base = head * 2ULL * head_dim;
        float gate = fminf(60.0F, fmaxf(-60.0F, projected_q[q_base + head_dim + dim]));
        core[index] = grouped_output[index] * (1.0F / (1.0F + expf(-gate)));
    }
}
