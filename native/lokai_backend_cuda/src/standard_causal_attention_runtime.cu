#ifndef LOKAI_IMAGE_POSITION
#define LOKAI_IMAGE_POSITION(p, d) ((float)(p))
#endif

static __device__ __forceinline__ float lokai_bf16_to_f32(unsigned short value) {
    return __uint_as_float(((unsigned int)value) << 16U);
}

static __device__ __forceinline__ unsigned short lokai_f32_to_bf16_rne(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
    return (unsigned short)((bits + rounding_bias) >> 16U);
}

// Four independent output rows per CTA; no intermediate tensor or host wait.
extern "C" __global__ void lokai_standard_bf16_gemv_f32(
    const unsigned short* __restrict__ input,
    const unsigned short* __restrict__ weight,
    float* __restrict__ output,
    unsigned long long input_size,
    unsigned long long output_size
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long row = (unsigned long long)blockIdx.x * 4ULL + (threadIdx.x >> 5U);
    if (row >= output_size) return;
    float sum = 0.0f;
    for (unsigned long long col = lane; col < input_size; col += 32ULL) {
        sum = fmaf(lokai_bf16_to_f32(weight[row * input_size + col]),
                   lokai_bf16_to_f32(input[col]), sum);
    }
    for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, stride);
    }
    if (lane == 0U) output[row] = sum;
}

extern "C" __global__ void lokai_standard_split_packed_query_gate_f32(
    const float* __restrict__ packed_query_gate,
    float* __restrict__ query,
    float* __restrict__ gate,
    unsigned long long values,
    unsigned long long head_dim
) {
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long dim = index % head_dim;
        unsigned long long head_row = index / head_dim;
        unsigned long long packed_base = head_row * head_dim * 2ULL;
        query[index] = packed_query_gate[packed_base + dim];
        gate[index] = packed_query_gate[packed_base + head_dim + dim];
    }
}

extern "C" __global__ void lokai_standard_rmsnorm_bf16(
    const float* __restrict__ input,
    const unsigned short* __restrict__ scale_bf16,
    unsigned short* __restrict__ output_bf16,
    unsigned long long rows,
    unsigned long long cols,
    float epsilon
) {
    __shared__ float square_sum[256];
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long base = row * cols;
        float local_sum = 0.0f;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = input[base + col];
            local_sum += value * value;
        }
        square_sum[threadIdx.x] = local_sum;
        __syncthreads();
        for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
            if (threadIdx.x < stride) {
                square_sum[threadIdx.x] += square_sum[threadIdx.x + stride];
            }
            __syncthreads();
        }
        float inverse = rsqrtf(square_sum[0] / (float)cols + epsilon);
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = input[base + col] * inverse * lokai_bf16_to_f32(scale_bf16[col]);
            output_bf16[base + col] = lokai_f32_to_bf16_rne(value);
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_standard_rope_coefficients_f32(
    float* __restrict__ cosine,
    float* __restrict__ sine,
    unsigned long long position,
    unsigned long long rope_dim,
    float rope_theta
) {
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         dim < half;
         dim += (unsigned long long)gridDim.x * blockDim.x) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, dim) / powf(rope_theta, exponent);
        cosine[dim] = cosf(angle);
        sine[dim] = sinf(angle);
    }
}

extern "C" __global__ void lokai_standard_append_kv_f32(
    const float* __restrict__ projected_k,
    const float* __restrict__ projected_v,
    const unsigned short* __restrict__ k_norm_bf16,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    unsigned long long row,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float epsilon
) {
    unsigned long long head = blockIdx.x;
    if (head >= kv_heads) return;
    extern __shared__ float scratch[];
    unsigned long long source_base = head * head_dim;
    unsigned long long cache_base = (row * kv_heads + head) * head_dim;
    float local_sum = 0.0f;
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float value = projected_k[source_base + dim];
        local_sum += value * value;
        v_cache[cache_base + dim] = projected_v[source_base + dim];
    }
    scratch[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(scratch[0] / (float)head_dim + epsilon);
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        k_cache[cache_base + dim] = projected_k[source_base + dim]
            * inverse * lokai_bf16_to_f32(k_norm_bf16[dim]);
    }
    __syncthreads();
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = threadIdx.x; dim < half; dim += blockDim.x) {
        float first = k_cache[cache_base + dim];
        float second = k_cache[cache_base + dim + half];
        float cos_value = cosine[dim];
        float sin_value = sine[dim];
        k_cache[cache_base + dim] = first * cos_value - second * sin_value;
        k_cache[cache_base + dim + half] = second * cos_value + first * sin_value;
    }
}

extern "C" __global__ void lokai_standard_append_kv_rows_f32(
    const float* __restrict__ projected_k,
    const float* __restrict__ projected_v,
    const unsigned short* __restrict__ k_norm_bf16,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    unsigned long long work = blockIdx.x;
    unsigned long long row = work / kv_heads;
    unsigned long long head = work - row * kv_heads;
    if (row >= rows || head >= kv_heads) return;
    extern __shared__ float scratch[];
    unsigned long long position = cache_rows_before + row;
    unsigned long long source_base = (row * kv_heads + head) * head_dim;
    unsigned long long cache_base = (position * kv_heads + head) * head_dim;
    float local_sum = 0.0f;
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float value = projected_k[source_base + dim];
        local_sum += value * value;
        v_cache[cache_base + dim] = projected_v[source_base + dim];
    }
    scratch[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(scratch[0] / (float)head_dim + epsilon);
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        k_cache[cache_base + dim] = projected_k[source_base + dim]
            * inverse * lokai_bf16_to_f32(k_norm_bf16[dim]);
    }
    __syncthreads();
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = threadIdx.x; dim < half; dim += blockDim.x) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, dim) / powf(rope_theta, exponent);
        float cos_value = cosf(angle);
        float sin_value = sinf(angle);
        float first = k_cache[cache_base + dim];
        float second = k_cache[cache_base + dim + half];
        k_cache[cache_base + dim] = first * cos_value - second * sin_value;
        k_cache[cache_base + dim + half] = second * cos_value + first * sin_value;
    }
}

extern "C" __global__ void lokai_standard_append_kv_rows_norm_f32(
    const float* __restrict__ projected_k,
    const float* __restrict__ projected_v,
    const float* __restrict__ k_norm_f32,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    unsigned long long cache_rows_before,
    const unsigned long long* __restrict__ cache_rows_before_device,
    unsigned long long rows,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    unsigned long long work = blockIdx.x;
    unsigned long long row = work / kv_heads;
    unsigned long long head = work - row * kv_heads;
    if (row >= rows || head >= kv_heads) return;
    extern __shared__ float scratch[];
    unsigned long long position_base = cache_rows_before_device
        ? cache_rows_before_device[0]
        : cache_rows_before;
    unsigned long long position = position_base + row;
    unsigned long long source_base = (row * kv_heads + head) * head_dim;
    unsigned long long cache_base = (position * kv_heads + head) * head_dim;
    float local_sum = 0.0f;
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float value = projected_k[source_base + dim];
        local_sum += value * value;
        v_cache[cache_base + dim] = projected_v[source_base + dim];
    }
    scratch[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(scratch[0] / (float)head_dim + epsilon);
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        k_cache[cache_base + dim] = projected_k[source_base + dim] * inverse * k_norm_f32[dim];
    }
    __syncthreads();
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = threadIdx.x; dim < half; dim += blockDim.x) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, dim) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        float first = k_cache[cache_base + dim];
        float second = k_cache[cache_base + dim + half];
        k_cache[cache_base + dim] = first * cosine - second * sine;
        k_cache[cache_base + dim + half] = second * cosine + first * sine;
    }
}

extern "C" __global__ void lokai_standard_causal_gqa_bf16(
    const float* __restrict__ projected_q,
    const unsigned short* __restrict__ q_norm_bf16,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ output_bf16,
    unsigned long long cache_rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float epsilon
) {
    unsigned long long head = blockIdx.x;
    unsigned int lane = threadIdx.x;
    if (head >= heads || lane >= head_dim) return;
    extern __shared__ float shared[];
    float* query = shared;
    float* reduction = shared + blockDim.x;
    float* online = reduction + blockDim.x;
    unsigned long long q_base = head * head_dim;
    float raw = projected_q[q_base + lane];
    reduction[lane] = raw * raw;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (lane < stride) reduction[lane] += reduction[lane + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)head_dim + epsilon);
    query[lane] = raw * inverse * lokai_bf16_to_f32(q_norm_bf16[lane]);
    __syncthreads();
    unsigned long long half = rope_dim / 2ULL;
    if ((unsigned long long)lane < half) {
        float first = query[lane];
        float second = query[lane + half];
        float cos_value = cosine[lane];
        float sin_value = sine[lane];
        query[lane] = first * cos_value - second * sin_value;
        query[lane + half] = second * cos_value + first * sin_value;
    }
    __syncthreads();

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);
    for (unsigned long long source = 0ULL; source < cache_rows; ++source) {
        unsigned long long cache_base = (source * kv_heads + kv_head) * head_dim;
        reduction[lane] = query[lane] * k_cache[cache_base + lane];
        __syncthreads();
        for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
            if (lane < stride) reduction[lane] += reduction[lane + stride];
            __syncthreads();
        }
        if (lane == 0U) {
            float score = reduction[0] * scale;
            float next_max = fmaxf(running_max, score);
            float previous_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
            float weight = expf(score - next_max);
            running_sum = running_sum * previous_scale + weight;
            running_max = next_max;
            online[0] = previous_scale;
            online[1] = weight;
            online[2] = running_sum;
        }
        __syncthreads();
        accumulator = accumulator * online[0] + online[1] * v_cache[cache_base + lane];
        __syncthreads();
    }
    output_bf16[q_base + lane] = lokai_f32_to_bf16_rne(accumulator / online[2]);
}

extern "C" __global__ void lokai_standard_causal_gqa_rows_bf16(
    const float* __restrict__ projected_q,
    const unsigned short* __restrict__ q_norm_bf16,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ output_bf16,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    unsigned long long work = blockIdx.x;
    unsigned long long row = work / heads;
    unsigned long long head = work - row * heads;
    unsigned int lane = threadIdx.x;
    if (row >= rows || head >= heads || lane >= head_dim) return;
    extern __shared__ float shared[];
    float* query = shared;
    float* reduction = shared + blockDim.x;
    float* online = reduction + blockDim.x;
    unsigned long long q_base = (row * heads + head) * head_dim;
    float raw = projected_q[q_base + lane];
    reduction[lane] = raw * raw;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (lane < stride) reduction[lane] += reduction[lane + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)head_dim + epsilon);
    query[lane] = raw * inverse * lokai_bf16_to_f32(q_norm_bf16[lane]);
    __syncthreads();
    unsigned long long half = rope_dim / 2ULL;
    unsigned long long position = cache_rows_before + row;
    if ((unsigned long long)lane < half) {
        float exponent = (float)(2ULL * lane) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, lane) / powf(rope_theta, exponent);
        float cos_value = cosf(angle);
        float sin_value = sinf(angle);
        float first = query[lane];
        float second = query[lane + half];
        query[lane] = first * cos_value - second * sin_value;
        query[lane + half] = second * cos_value + first * sin_value;
    }
    __syncthreads();

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    unsigned long long causal_rows = position + 1ULL;
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);
    for (unsigned long long source = 0ULL; source < causal_rows; ++source) {
        unsigned long long cache_base = (source * kv_heads + kv_head) * head_dim;
        reduction[lane] = query[lane] * k_cache[cache_base + lane];
        __syncthreads();
        for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
            if (lane < stride) reduction[lane] += reduction[lane + stride];
            __syncthreads();
        }
        if (lane == 0U) {
            float score = reduction[0] * scale;
            float next_max = fmaxf(running_max, score);
            float previous_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
            float weight = expf(score - next_max);
            running_sum = running_sum * previous_scale + weight;
            running_max = next_max;
            online[0] = previous_scale;
            online[1] = weight;
            online[2] = running_sum;
        }
        __syncthreads();
        accumulator = accumulator * online[0] + online[1] * v_cache[cache_base + lane];
        __syncthreads();
    }
    output_bf16[q_base + lane] = lokai_f32_to_bf16_rne(accumulator / online[2]);
}

extern "C" __global__ void lokai_standard_causal_gqa_rows_source_tiled_bf16(
    const float* __restrict__ projected_q,
    const unsigned short* __restrict__ q_norm_bf16,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ output_bf16,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    const unsigned int tile_sources = 64U;
    unsigned long long row = blockIdx.x / heads;
    unsigned long long head = blockIdx.x % heads;
    unsigned int thread = threadIdx.x;
    if (row >= rows || head >= heads) return;
    extern __shared__ float shared[];
    float* query = shared;
    float* reduction = query + head_dim;
    float* scores = reduction + head_dim;
    float* previous_scales = scores + tile_sources;
    float* weights = previous_scales + tile_sources;
    float* denominator = weights + tile_sources;
    unsigned long long q_base = (row * heads + head) * head_dim;
    float raw = projected_q[q_base + thread];
    reduction[thread] = raw * raw;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (thread < stride) reduction[thread] += reduction[thread + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)head_dim + epsilon);
    query[thread] = raw * inverse * lokai_bf16_to_f32(q_norm_bf16[thread]);
    __syncthreads();
    unsigned long long position = cache_rows_before + row;
    unsigned long long half = rope_dim / 2ULL;
    if (thread < half) {
        float exponent = (float)(2ULL * thread) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, thread) / powf(rope_theta, exponent);
        float first = query[thread];
        float second = query[thread + half];
        float cosine = cosf(angle);
        float sine = sinf(angle);
        query[thread] = first * cosine - second * sine;
        query[thread + half] = second * cosine + first * sine;
    }
    __syncthreads();
    unsigned int warp = thread >> 5U;
    unsigned int lane = thread & 31U;
    unsigned int segments = (unsigned int)head_dim / 32U;
    unsigned long long kv_head = head / (heads / kv_heads);
    unsigned long long causal_rows = position + 1ULL;
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);
    for (unsigned long long start = 0ULL; start < causal_rows; start += tile_sources) {
        unsigned int count = (unsigned int)min((unsigned long long)tile_sources, causal_rows - start);
        for (unsigned int source = warp; source < count; source += blockDim.x / 32U) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            float products[8];
            for (unsigned int segment = 0U; segment < segments; ++segment) {
                unsigned int dim = lane + segment * 32U;
                products[segment] = query[dim] * k_cache[base + dim];
            }
            // Keep the PB1 binary reduction tree, including cross-warp additions.
            for (unsigned int stride = segments >> 1U; stride > 0U; stride >>= 1U) {
                for (unsigned int segment = 0U; segment < stride; ++segment) {
                    products[segment] += products[segment + stride];
                }
            }
            float dot = products[0];
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                float other = __shfl_down_sync(0xFFFFFFFFU, dot, stride);
                if (lane < stride) dot += other;
            }
            if (lane == 0U) scores[source] = dot * scale;
        }
        __syncthreads();
        if (thread == 0U) {
            // Preserve source-order online softmax and its exact rescaling recurrence.
            for (unsigned int source = 0U; source < count; ++source) {
                float next_max = fmaxf(running_max, scores[source]);
                float previous_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
                float weight = expf(scores[source] - next_max);
                running_sum = running_sum * previous_scale + weight;
                running_max = next_max;
                previous_scales[source] = previous_scale;
                weights[source] = weight;
            }
            denominator[0] = running_sum;
        }
        __syncthreads();
        for (unsigned int source = 0U; source < count; ++source) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            accumulator = accumulator * previous_scales[source] + weights[source] * v_cache[base + thread];
        }
        __syncthreads();
    }
    output_bf16[q_base + thread] = lokai_f32_to_bf16_rne(accumulator / denominator[0]);
}

extern "C" __global__ void lokai_standard_causal_gqa_rows_source_tiled_gated_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ projected_gate,
    const float* __restrict__ q_norm_f32,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ output_f32,
    unsigned long long cache_rows_before,
    const unsigned long long* __restrict__ cache_rows_before_device,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    const unsigned int tile_sources = 64U;
    unsigned long long row = blockIdx.x / heads;
    unsigned long long head = blockIdx.x % heads;
    unsigned int thread = threadIdx.x;
    if (row >= rows || head >= heads) return;
    extern __shared__ float shared[];
    float* query = shared;
    float* reduction = query + head_dim;
    float* scores = reduction + head_dim;
    float* previous_scales = scores + tile_sources;
    float* weights = previous_scales + tile_sources;
    float* denominator = weights + tile_sources;
    unsigned long long q_base = (row * heads + head) * head_dim;
    float raw = projected_q[q_base + thread];
    reduction[thread] = raw * raw;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (thread < stride) reduction[thread] += reduction[thread + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)head_dim + epsilon);
    query[thread] = raw * inverse * q_norm_f32[thread];
    __syncthreads();
    unsigned long long position_base = cache_rows_before_device
        ? cache_rows_before_device[0]
        : cache_rows_before;
    unsigned long long position = position_base + row;
    unsigned long long half = rope_dim / 2ULL;
    if (thread < half) {
        float exponent = (float)(2ULL * thread) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, thread) / powf(rope_theta, exponent);
        float first = query[thread];
        float second = query[thread + half];
        float cosine = cosf(angle);
        float sine = sinf(angle);
        query[thread] = first * cosine - second * sine;
        query[thread + half] = second * cosine + first * sine;
    }
    __syncthreads();
    unsigned int warp = thread >> 5U;
    unsigned int lane = thread & 31U;
    unsigned int segments = (unsigned int)head_dim / 32U;
    unsigned long long kv_head = head / (heads / kv_heads);
    unsigned long long causal_rows = position + 1ULL;
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);
    for (unsigned long long start = 0ULL; start < causal_rows; start += tile_sources) {
        unsigned int count = (unsigned int)min((unsigned long long)tile_sources, causal_rows - start);
        for (unsigned int source = warp; source < count; source += blockDim.x / 32U) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            float products[8];
            for (unsigned int segment = 0U; segment < segments; ++segment) {
                unsigned int dim = lane + segment * 32U;
                products[segment] = query[dim] * k_cache[base + dim];
            }
            for (unsigned int stride = segments >> 1U; stride > 0U; stride >>= 1U) {
                for (unsigned int segment = 0U; segment < stride; ++segment) {
                    products[segment] += products[segment + stride];
                }
            }
            float dot = products[0];
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                float other = __shfl_down_sync(0xFFFFFFFFU, dot, stride);
                if (lane < stride) dot += other;
            }
            if (lane == 0U) scores[source] = dot * scale;
        }
        __syncthreads();
        if (thread == 0U) {
            for (unsigned int source = 0U; source < count; ++source) {
                float next_max = fmaxf(running_max, scores[source]);
                float previous_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
                float weight = expf(scores[source] - next_max);
                running_sum = running_sum * previous_scale + weight;
                running_max = next_max;
                previous_scales[source] = previous_scale;
                weights[source] = weight;
            }
            denominator[0] = running_sum;
        }
        __syncthreads();
        for (unsigned int source = 0U; source < count; ++source) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            accumulator = accumulator * previous_scales[source] + weights[source] * v_cache[base + thread];
        }
        __syncthreads();
    }
    float gate = fminf(60.0f, fmaxf(-60.0f, projected_gate[q_base + thread]));
    output_f32[q_base + thread] = (accumulator / denominator[0]) / (1.0f + expf(-gate));
}

// Decode-only companion to the exact source-order online-softmax path. It
// preserves that recurrence for scores and normalization, then collapses each
// source tile into equivalent coefficients so warps can accumulate V in
// parallel instead of making every output lane walk the complete tile.
extern "C" __global__ void lokai_standard_causal_gqa_rows_source_tiled_gated_warp_value_reduce_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ projected_gate,
    const float* __restrict__ q_norm_f32,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ output_f32,
    unsigned long long cache_rows_before,
    const unsigned long long* __restrict__ cache_rows_before_device,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    constexpr unsigned int tile_sources = 64U;
    unsigned long long row = blockIdx.x / heads;
    unsigned long long head = blockIdx.x % heads;
    unsigned int thread = threadIdx.x;
    if (row >= rows || head >= heads) return;
    extern __shared__ float shared[];
    float* query = shared;
    float* reduction = query + head_dim;
    float* scores = reduction + head_dim;
    float* previous_scales = scores + tile_sources;
    float* weights = previous_scales + tile_sources;
    float* denominator = weights + tile_sources;
    float* value_partials = denominator + 2U;
    unsigned long long q_base = (row * heads + head) * head_dim;
    float raw = projected_q[q_base + thread];
    reduction[thread] = raw * raw;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (thread < stride) reduction[thread] += reduction[thread + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)head_dim + epsilon);
    query[thread] = raw * inverse * q_norm_f32[thread];
    __syncthreads();
    unsigned long long position_base = cache_rows_before_device
        ? cache_rows_before_device[0]
        : cache_rows_before;
    unsigned long long position = position_base + row;
    unsigned long long half = rope_dim / 2ULL;
    if (thread < half) {
        float exponent = (float)(2ULL * thread) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, thread) / powf(rope_theta, exponent);
        float first = query[thread];
        float second = query[thread + half];
        float cosine = cosf(angle);
        float sine = sinf(angle);
        query[thread] = first * cosine - second * sine;
        query[thread + half] = second * cosine + first * sine;
    }
    __syncthreads();
    unsigned int warp = thread >> 5U;
    unsigned int lane = thread & 31U;
    unsigned int warps = blockDim.x >> 5U;
    unsigned int segments = (unsigned int)head_dim / 32U;
    unsigned long long kv_head = head / (heads / kv_heads);
    unsigned long long causal_rows = position + 1ULL;
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);
    for (unsigned long long start = 0ULL; start < causal_rows; start += tile_sources) {
        unsigned int count = (unsigned int)min((unsigned long long)tile_sources, causal_rows - start);
        for (unsigned int source = warp; source < count; source += warps) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            float products[8];
            for (unsigned int segment = 0U; segment < segments; ++segment) {
                unsigned int dim = lane + segment * 32U;
                products[segment] = query[dim] * k_cache[base + dim];
            }
            for (unsigned int stride = segments >> 1U; stride > 0U; stride >>= 1U) {
                for (unsigned int segment = 0U; segment < stride; ++segment) {
                    products[segment] += products[segment + stride];
                }
            }
            float dot = products[0];
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                float other = __shfl_down_sync(0xFFFFFFFFU, dot, stride);
                if (lane < stride) dot += other;
            }
            if (lane == 0U) scores[source] = dot * scale;
        }
        __syncthreads();
        if (thread == 0U) {
            for (unsigned int source = 0U; source < count; ++source) {
                float next_max = fmaxf(running_max, scores[source]);
                float previous_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
                float weight = expf(scores[source] - next_max);
                running_sum = running_sum * previous_scale + weight;
                running_max = next_max;
                previous_scales[source] = previous_scale;
                weights[source] = weight;
            }
            float suffix_scale = 1.0f;
            for (int source = (int)count - 1; source >= 0; --source) {
                weights[source] *= suffix_scale;
                suffix_scale *= previous_scales[source];
            }
            denominator[0] = running_sum;
            denominator[1] = suffix_scale;
        }
        __syncthreads();
        float partials[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned int source = warp; source < count; source += warps) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            for (unsigned int segment = 0U; segment < segments; ++segment) {
                unsigned int dim = lane + segment * 32U;
                partials[segment] += weights[source] * v_cache[base + dim];
            }
        }
        for (unsigned int segment = 0U; segment < segments; ++segment) {
            unsigned int dim = lane + segment * 32U;
            value_partials[warp * head_dim + dim] = partials[segment];
        }
        __syncthreads();
        float tile_accumulator = 0.0f;
        for (unsigned int source_warp = 0U; source_warp < warps; ++source_warp) {
            tile_accumulator += value_partials[source_warp * head_dim + thread];
        }
        accumulator = accumulator * denominator[1] + tile_accumulator;
        __syncthreads();
    }
    float gate = fminf(60.0f, fmaxf(-60.0f, projected_gate[q_base + thread]));
    output_f32[q_base + thread] = (accumulator / denominator[0]) / (1.0f + expf(-gate));
}

extern "C" __global__ void lokai_standard_prepare_split_query_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ q_norm_f32,
    float* __restrict__ prepared_q,
    unsigned long long cache_rows_before,
    const unsigned long long* __restrict__ cache_rows_before_device,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    unsigned long long head = blockIdx.x;
    unsigned int thread = threadIdx.x;
    if (head >= heads || thread >= head_dim) return;
    extern __shared__ float query[];
    unsigned long long q_base = head * head_dim;
    float raw = projected_q[q_base + thread];
    query[thread] = raw * raw;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (thread < stride) query[thread] += query[thread + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(query[0] / (float)head_dim + epsilon);
    query[thread] = raw * inverse * q_norm_f32[thread];
    __syncthreads();
    unsigned long long position = cache_rows_before_device
        ? cache_rows_before_device[0]
        : cache_rows_before;
    unsigned long long half = rope_dim / 2ULL;
    if (thread < half) {
        float exponent = (float)(2ULL * thread) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, thread) / powf(rope_theta, exponent);
        float first = query[thread];
        float second = query[thread + half];
        float cosine = cosf(angle);
        float sine = sinf(angle);
        query[thread] = first * cosine - second * sine;
        query[thread + half] = second * cosine + first * sine;
    }
    __syncthreads();
    prepared_q[q_base + thread] = query[thread];
}

// Split-source decode attention. Each block owns one query head and one
// contiguous context chunk, preserving source-order online softmax inside the
// chunk while exposing enough independent blocks to fill the GPU at PB1.
extern "C" __global__ void lokai_standard_causal_gqa_rows_source_split_gated_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ q_norm_f32,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ partial_values,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    unsigned long long cache_rows_before,
    const unsigned long long* __restrict__ cache_rows_before_device,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon,
    unsigned long long chunks,
    unsigned long long source_chunk_rows,
    unsigned int prepared_query
) {
    constexpr unsigned int tile_sources = 64U;
    unsigned long long head = blockIdx.x / chunks;
    unsigned long long chunk = blockIdx.x % chunks;
    unsigned int thread = threadIdx.x;
    if (head >= heads) return;
    extern __shared__ float shared[];
    float* query = shared;
    float* reduction = query + head_dim;
    float* scores = reduction + head_dim;
    float* previous_scales = scores + tile_sources;
    float* weights = previous_scales + tile_sources;
    float* denominator = weights + tile_sources;
    unsigned long long q_base = head * head_dim;
    if (prepared_query != 0U) {
        query[thread] = projected_q[q_base + thread];
        __syncthreads();
    } else {
        float raw = projected_q[q_base + thread];
        reduction[thread] = raw * raw;
        __syncthreads();
        for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
            if (thread < stride) reduction[thread] += reduction[thread + stride];
            __syncthreads();
        }
        float inverse = rsqrtf(reduction[0] / (float)head_dim + epsilon);
        query[thread] = raw * inverse * q_norm_f32[thread];
        __syncthreads();
    }
    unsigned long long position = cache_rows_before_device
        ? cache_rows_before_device[0]
        : cache_rows_before;
    if (prepared_query == 0U) {
        unsigned long long half = rope_dim / 2ULL;
        if (thread < half) {
            float exponent = (float)(2ULL * thread) / (float)rope_dim;
            float angle = LOKAI_IMAGE_POSITION(position, thread) / powf(rope_theta, exponent);
            float first = query[thread];
            float second = query[thread + half];
            float cosine = cosf(angle);
            float sine = sinf(angle);
            query[thread] = first * cosine - second * sine;
            query[thread + half] = second * cosine + first * sine;
        }
        __syncthreads();
    }
    unsigned long long causal_rows = position + 1ULL;
    unsigned long long source_begin = chunk * source_chunk_rows;
    unsigned long long source_end = min(causal_rows, source_begin + source_chunk_rows);
    unsigned long long partial_index = head * chunks + chunk;
    unsigned long long partial_base = partial_index * head_dim;
    if (source_begin >= source_end) {
        partial_values[partial_base + thread] = 0.0f;
        if (thread == 0U) {
            partial_max[partial_index] = -3.402823466e+38f;
            partial_sum[partial_index] = 0.0f;
        }
        return;
    }
    unsigned int warp = thread >> 5U;
    unsigned int lane = thread & 31U;
    unsigned int warps = blockDim.x >> 5U;
    unsigned int segments = (unsigned int)head_dim / 32U;
    unsigned long long kv_head = head / (heads / kv_heads);
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);
    for (unsigned long long start = source_begin; start < source_end; start += tile_sources) {
        unsigned int count = (unsigned int)min((unsigned long long)tile_sources, source_end - start);
        for (unsigned int source = warp; source < count; source += warps) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            float products[8];
            for (unsigned int segment = 0U; segment < segments; ++segment) {
                unsigned int dim = lane + segment * 32U;
                products[segment] = query[dim] * k_cache[base + dim];
            }
            for (unsigned int stride = segments >> 1U; stride > 0U; stride >>= 1U) {
                for (unsigned int segment = 0U; segment < stride; ++segment) {
                    products[segment] += products[segment + stride];
                }
            }
            float dot = products[0];
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                float other = __shfl_down_sync(0xFFFFFFFFU, dot, stride);
                if (lane < stride) dot += other;
            }
            if (lane == 0U) scores[source] = dot * scale;
        }
        __syncthreads();
        if (thread == 0U) {
            for (unsigned int source = 0U; source < count; ++source) {
                float next_max = fmaxf(running_max, scores[source]);
                float previous_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
                float weight = expf(scores[source] - next_max);
                running_sum = running_sum * previous_scale + weight;
                running_max = next_max;
                previous_scales[source] = previous_scale;
                weights[source] = weight;
            }
            denominator[0] = running_sum;
        }
        __syncthreads();
        for (unsigned int source = 0U; source < count; ++source) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            accumulator = accumulator * previous_scales[source]
                + weights[source] * v_cache[base + thread];
        }
        __syncthreads();
    }
    partial_values[partial_base + thread] = accumulator;
    if (thread == 0U) {
        partial_max[partial_index] = running_max;
        partial_sum[partial_index] = running_sum;
    }
}

// Query heads that share one KV head cooperate on each source chunk. K/V tiles
// are loaded once into shared memory while every head keeps the same reduction
// and source-order softmax arithmetic as the exact split path.
extern "C" __global__ void lokai_standard_causal_gqa_rows_source_split_grouped_query_gated_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ q_norm_f32,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ partial_values,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    unsigned long long cache_rows_before,
    const unsigned long long* __restrict__ cache_rows_before_device,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon,
    unsigned long long chunks,
    unsigned long long source_chunk_rows,
    unsigned int prepared_query
) {
    (void)prepared_query;
    constexpr unsigned int tile_sources = 64U;
    unsigned int grouped_heads = blockDim.x / (unsigned int)head_dim;
    unsigned long long query_heads_per_kv = heads / kv_heads;
    unsigned long long groups_per_kv = query_heads_per_kv / grouped_heads;
    unsigned long long head_group = blockIdx.x / chunks;
    unsigned long long chunk = blockIdx.x % chunks;
    unsigned long long kv_head = head_group / groups_per_kv;
    unsigned long long local_group = head_group % groups_per_kv;
    unsigned int thread = threadIdx.x;
    unsigned int group_head = thread / (unsigned int)head_dim;
    unsigned int dim = thread % (unsigned int)head_dim;
    if (kv_head >= kv_heads || group_head >= grouped_heads) return;
    unsigned long long head = kv_head * query_heads_per_kv
        + local_group * grouped_heads
        + group_head;

    extern __shared__ float shared[];
    float* query = shared;
    float* reduction = query + grouped_heads * head_dim;
    float* scores = reduction + grouped_heads * head_dim;
    float* previous_scales = scores + grouped_heads * tile_sources;
    float* weights = previous_scales + grouped_heads * tile_sources;
    float* source_tile = weights + grouped_heads * tile_sources;
    unsigned long long group_base = group_head * head_dim;
    unsigned long long q_base = head * head_dim;

    float raw = projected_q[q_base + dim];
    reduction[group_base + dim] = raw * raw;
    __syncthreads();
    for (unsigned int stride = (unsigned int)head_dim >> 1U; stride > 0U; stride >>= 1U) {
        if (dim < stride) {
            reduction[group_base + dim] += reduction[group_base + dim + stride];
        }
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[group_base] / (float)head_dim + epsilon);
    query[group_base + dim] = raw * inverse * q_norm_f32[dim];
    __syncthreads();

    unsigned long long position = cache_rows_before_device
        ? cache_rows_before_device[0]
        : cache_rows_before;
    unsigned long long half = rope_dim / 2ULL;
    if (dim < half) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, dim) / powf(rope_theta, exponent);
        float first = query[group_base + dim];
        float second = query[group_base + dim + half];
        float cosine = cosf(angle);
        float sine = sinf(angle);
        query[group_base + dim] = first * cosine - second * sine;
        query[group_base + dim + half] = second * cosine + first * sine;
    }
    __syncthreads();

    unsigned long long causal_rows = position + 1ULL;
    unsigned long long source_begin = chunk * source_chunk_rows;
    unsigned long long source_end = min(causal_rows, source_begin + source_chunk_rows);
    unsigned long long partial_index = head * chunks + chunk;
    unsigned long long partial_base = partial_index * head_dim;
    if (source_begin >= source_end) {
        partial_values[partial_base + dim] = 0.0f;
        if (dim == 0U) {
            partial_max[partial_index] = -3.402823466e+38f;
            partial_sum[partial_index] = 0.0f;
        }
        return;
    }

    unsigned int lane = dim & 31U;
    unsigned int warp_in_head = dim >> 5U;
    unsigned int head_warps = (unsigned int)head_dim >> 5U;
    unsigned int segments = (unsigned int)head_dim / 32U;
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);
    for (unsigned long long start = source_begin; start < source_end; start += tile_sources) {
        unsigned int count = (unsigned int)min((unsigned long long)tile_sources, source_end - start);
        unsigned long long tile_values = (unsigned long long)count * head_dim;
        for (unsigned long long offset = thread; offset < tile_values; offset += blockDim.x) {
            unsigned long long source = offset / head_dim;
            unsigned long long source_dim = offset % head_dim;
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            source_tile[offset] = k_cache[base + source_dim];
        }
        __syncthreads();

        for (unsigned int source = warp_in_head; source < count; source += head_warps) {
            float products[8];
            for (unsigned int segment = 0U; segment < segments; ++segment) {
                unsigned int source_dim = lane + segment * 32U;
                products[segment] = query[group_base + source_dim]
                    * source_tile[(unsigned long long)source * head_dim + source_dim];
            }
            for (unsigned int stride = segments >> 1U; stride > 0U; stride >>= 1U) {
                for (unsigned int segment = 0U; segment < stride; ++segment) {
                    products[segment] += products[segment + stride];
                }
            }
            float dot = products[0];
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                float other = __shfl_down_sync(0xFFFFFFFFU, dot, stride);
                if (lane < stride) dot += other;
            }
            if (lane == 0U) scores[group_head * tile_sources + source] = dot * scale;
        }
        __syncthreads();

        if (dim == 0U) {
            unsigned int score_base = group_head * tile_sources;
            for (unsigned int source = 0U; source < count; ++source) {
                float score = scores[score_base + source];
                float next_max = fmaxf(running_max, score);
                float previous_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
                float weight = expf(score - next_max);
                running_sum = running_sum * previous_scale + weight;
                running_max = next_max;
                previous_scales[score_base + source] = previous_scale;
                weights[score_base + source] = weight;
            }
        }
        __syncthreads();

        for (unsigned long long offset = thread; offset < tile_values; offset += blockDim.x) {
            unsigned long long source = offset / head_dim;
            unsigned long long source_dim = offset % head_dim;
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            source_tile[offset] = v_cache[base + source_dim];
        }
        __syncthreads();
        unsigned int score_base = group_head * tile_sources;
        for (unsigned int source = 0U; source < count; ++source) {
            accumulator = accumulator * previous_scales[score_base + source]
                + weights[score_base + source]
                    * source_tile[(unsigned long long)source * head_dim + dim];
        }
        __syncthreads();
    }

    partial_values[partial_base + dim] = accumulator;
    if (dim == 0U) {
        partial_max[partial_index] = running_max;
        partial_sum[partial_index] = running_sum;
    }
}

extern "C" __global__ void lokai_standard_causal_gqa_rows_source_split_merge_gated_f32(
    const float* __restrict__ projected_gate,
    const float* __restrict__ partial_values,
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sum,
    float* __restrict__ output_f32,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned long long chunks
) {
    unsigned long long head = blockIdx.x;
    unsigned int thread = threadIdx.x;
    if (head >= heads) return;
    extern __shared__ float merge[];
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    for (unsigned long long chunk = 0ULL; chunk < chunks; ++chunk) {
        unsigned long long partial_index = head * chunks + chunk;
        if (thread == 0U) {
            float chunk_max = partial_max[partial_index];
            float chunk_sum = partial_sum[partial_index];
            float next_max = fmaxf(running_max, chunk_max);
            merge[0] = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
            merge[1] = expf(chunk_max - next_max);
            running_sum = running_sum * merge[0] + chunk_sum * merge[1];
            running_max = next_max;
            merge[2] = running_sum;
        }
        __syncthreads();
        unsigned long long partial_base = partial_index * head_dim;
        accumulator = accumulator * merge[0] + partial_values[partial_base + thread] * merge[1];
        __syncthreads();
    }
    unsigned long long output_index = head * head_dim + thread;
    float gate = fminf(60.0f, fmaxf(-60.0f, projected_gate[output_index]));
    output_f32[output_index] = (accumulator / merge[2]) / (1.0f + expf(-gate));
}

// Decode-oriented companion to the exact online-softmax route above. Scores
// still use the same source tiling and Q/K dot order, but each tile computes
// its max and normalization in parallel before one stable online merge. The
// established kernel remains the default and exact rollback path.
__device__ __forceinline__ float lokai_parallel_norm_value(float value) { return value; }
__device__ __forceinline__ float lokai_parallel_norm_value(unsigned short value) { return lokai_bf16_to_f32(value); }
__device__ __forceinline__ void lokai_parallel_attention_store(float* output, unsigned long long index, float value) { output[index] = value; }
__device__ __forceinline__ void lokai_parallel_attention_store(unsigned short* output, unsigned long long index, float value) { output[index] = lokai_f32_to_bf16_rne(value); }

template<typename Norm, typename Output, bool Gated, bool Split = false>
__device__ void lokai_parallel_softmax_attention(
    const float* __restrict__ projected_q,
    const float* __restrict__ projected_gate,
    const Norm* __restrict__ q_norm_f32,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    Output* __restrict__ output_f32,
    unsigned long long cache_rows_before,
    const unsigned long long* __restrict__ cache_rows_before_device,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon,
    float* partial_values = nullptr,
    float* partial_max = nullptr,
    float* partial_sum = nullptr,
    unsigned long long chunks = 0ULL,
    unsigned long long source_chunk_rows = 0ULL
) {
    const unsigned int tile_sources = head_dim < 64ULL ? 32U : 64U;
    unsigned long long row = Split ? 0ULL : blockIdx.x / heads;
    unsigned long long head = Split ? blockIdx.x / chunks : blockIdx.x % heads;
    unsigned int thread = threadIdx.x;
    if (row >= rows || head >= heads) return;
    extern __shared__ float shared[];
    float* query = shared;
    float* reduction = query + head_dim;
    float* scores = reduction + head_dim;
    float* merge = scores + tile_sources;
    float* weights = merge + tile_sources;
    float* denominator = weights + tile_sources;
    unsigned long long q_base = (row * heads + head) * head_dim;
    float raw = projected_q[q_base + thread];
    reduction[thread] = raw * raw;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (thread < stride) reduction[thread] += reduction[thread + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)head_dim + epsilon);
    query[thread] = raw * inverse * lokai_parallel_norm_value(q_norm_f32[thread]);
    __syncthreads();
    unsigned long long position_base = cache_rows_before_device
        ? cache_rows_before_device[0]
        : cache_rows_before;
    unsigned long long position = position_base + row;
    unsigned long long half = rope_dim / 2ULL;
    if (thread < half) {
        float exponent = (float)(2ULL * thread) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, thread) / powf(rope_theta, exponent);
        float first = query[thread];
        float second = query[thread + half];
        float cosine = cosf(angle);
        float sine = sinf(angle);
        query[thread] = first * cosine - second * sine;
        query[thread + half] = second * cosine + first * sine;
    }
    __syncthreads();
    unsigned int warp = thread >> 5U;
    unsigned int lane = thread & 31U;
    unsigned int warps = blockDim.x >> 5U;
    unsigned int segments = (unsigned int)head_dim / 32U;
    unsigned long long kv_head = head / (heads / kv_heads);
    unsigned long long causal_rows = position + 1ULL;
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);
    unsigned long long source_begin = Split ? (blockIdx.x % chunks) * source_chunk_rows : 0ULL;
    unsigned long long source_end = Split ? min(causal_rows, source_begin + source_chunk_rows) : causal_rows;
    for (unsigned long long start = source_begin; start < source_end; start += tile_sources) {
        unsigned int count = (unsigned int)min((unsigned long long)tile_sources, source_end - start);
        for (unsigned int source = warp; source < count; source += warps) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            float products[8];
            for (unsigned int segment = 0U; segment < segments; ++segment) {
                unsigned int dim = lane + segment * 32U;
                products[segment] = query[dim] * k_cache[base + dim];
            }
            for (unsigned int stride = segments >> 1U; stride > 0U; stride >>= 1U) {
                for (unsigned int segment = 0U; segment < stride; ++segment) {
                    products[segment] += products[segment + stride];
                }
            }
            float dot = products[0];
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                float other = __shfl_down_sync(0xFFFFFFFFU, dot, stride);
                if (lane < stride) dot += other;
            }
            if (lane == 0U) scores[source] = dot * scale;
        }
        __syncthreads();

        float tile_max = thread < count ? scores[thread] : -3.402823466e+38f;
        for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
            tile_max = fmaxf(tile_max, __shfl_down_sync(0xFFFFFFFFU, tile_max, stride));
        }
        if (lane == 0U) reduction[warp] = tile_max;
        __syncthreads();
        tile_max = -3.402823466e+38f;
        if (thread < warps) tile_max = reduction[thread];
        if (warp == 0U) {
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                tile_max = fmaxf(tile_max, __shfl_down_sync(0xFFFFFFFFU, tile_max, stride));
            }
            if (lane == 0U) merge[3] = tile_max;
        }
        __syncthreads();
        tile_max = merge[3];

        float weight = thread < count ? expf(scores[thread] - tile_max) : 0.0f;
        if (thread < count) weights[thread] = weight;
        float tile_sum = weight;
        for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
            tile_sum += __shfl_down_sync(0xFFFFFFFFU, tile_sum, stride);
        }
        if (lane == 0U) reduction[warp] = tile_sum;
        __syncthreads();
        tile_sum = thread < warps ? reduction[thread] : 0.0f;
        if (warp == 0U) {
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                tile_sum += __shfl_down_sync(0xFFFFFFFFU, tile_sum, stride);
            }
            if (lane == 0U) {
                float next_max = fmaxf(running_max, tile_max);
                float previous_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
                float tile_scale = expf(tile_max - next_max);
                running_sum = running_sum * previous_scale + tile_sum * tile_scale;
                running_max = next_max;
                merge[0] = previous_scale;
                merge[1] = tile_scale;
                denominator[0] = running_sum;
            }
        }
        __syncthreads();
        float tile_accumulator = 0.0f;
        for (unsigned int source = 0U; source < count; ++source) {
            unsigned long long base = ((start + source) * kv_heads + kv_head) * head_dim;
            tile_accumulator += weights[source] * v_cache[base + thread];
        }
        accumulator = accumulator * merge[0] + tile_accumulator * merge[1];
        __syncthreads();
    }
    if (Split) {
        partial_values[(unsigned long long)blockIdx.x * head_dim + thread] = accumulator;
        if (thread == 0U) {
            partial_max[blockIdx.x] = running_max;
            partial_sum[blockIdx.x] = running_sum;
        }
        return;
    }
    float value = accumulator / denominator[0];
    if (Gated) {
        float gate = fminf(60.0f, fmaxf(-60.0f, projected_gate[q_base + thread]));
        value /= 1.0f + expf(-gate);
    }
    lokai_parallel_attention_store(output_f32, q_base + thread, value);
}

extern "C" __global__ void lokai_standard_causal_gqa_rows_source_tiled_gated_parallel_softmax_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ projected_gate,
    const float* __restrict__ q_norm_f32,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ output_f32,
    unsigned long long cache_rows_before,
    const unsigned long long* __restrict__ cache_rows_before_device,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    lokai_parallel_softmax_attention<float, float, true>(
        projected_q, projected_gate, q_norm_f32, k_cache, v_cache, output_f32,
        cache_rows_before, cache_rows_before_device, rows, heads, kv_heads, head_dim, rope_dim, rope_theta, epsilon);
}

extern "C" __global__ void lokai_standard_causal_gqa_rows_parallel_softmax_bf16(
    const float* __restrict__ projected_q,
    const unsigned short* __restrict__ q_norm_f32,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ output_f32,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    lokai_parallel_softmax_attention<unsigned short, unsigned short, false>(
        projected_q, nullptr, q_norm_f32, k_cache, v_cache, output_f32,
        cache_rows_before, nullptr, rows, heads, kv_heads, head_dim, rope_dim, rope_theta, epsilon);
}

extern "C" __global__ void lokai_standard_causal_gqa_rows_split_softmax_bf16(
    const float* __restrict__ projected_q,
    const unsigned short* __restrict__ q_norm_f32,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    unsigned short* __restrict__ output_f32,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon,
    float* partial_values,
    float* partial_max,
    float* partial_sum,
    unsigned long long chunks,
    unsigned long long source_chunk_rows
) {
    lokai_parallel_softmax_attention<unsigned short, unsigned short, false, true>(
        projected_q, nullptr, q_norm_f32, k_cache, v_cache, output_f32,
        cache_rows_before, nullptr, rows, heads, kv_heads, head_dim, rope_dim, rope_theta, epsilon,
        partial_values, partial_max, partial_sum, chunks, source_chunk_rows);
}

extern "C" __global__ void lokai_standard_causal_gqa_rows_source_split_merge_bf16(
    const float* __restrict__ projected_gate,
    const float* __restrict__ partial_values,
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sum,
    unsigned short* __restrict__ output_bf16,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned long long chunks
) {
    unsigned long long head = blockIdx.x;
    unsigned int thread = threadIdx.x;
    if (head >= heads) return;
    extern __shared__ float merge[];
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    for (unsigned long long chunk = 0ULL; chunk < chunks; ++chunk) {
        unsigned long long partial_index = head * chunks + chunk;
        if (thread == 0U) {
            float chunk_max = partial_max[partial_index];
            float chunk_sum = partial_sum[partial_index];
            float next_max = fmaxf(running_max, chunk_max);
            merge[0] = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
            merge[1] = expf(chunk_max - next_max);
            running_sum = running_sum * merge[0] + chunk_sum * merge[1];
            running_max = next_max;
            merge[2] = running_sum;
        }
        __syncthreads();
        unsigned long long partial_base = partial_index * head_dim;
        accumulator = accumulator * merge[0] + partial_values[partial_base + thread] * merge[1];
        __syncthreads();
    }
    unsigned long long output_index = head * head_dim + thread;
    output_bf16[output_index] = lokai_f32_to_bf16_rne(accumulator / merge[2]);
}

extern "C" __global__ void lokai_standard_residual_rmsnorm_bf16(
    float* __restrict__ residual,
    const float* __restrict__ delta,
    const unsigned short* __restrict__ scale_bf16,
    unsigned short* __restrict__ output_bf16,
    unsigned long long rows,
    unsigned long long cols,
    float epsilon
) {
    __shared__ float square_sum[256];
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long base = row * cols;
        float local_sum = 0.0f;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = residual[base + col] + delta[base + col];
            residual[base + col] = value;
            local_sum += value * value;
        }
        square_sum[threadIdx.x] = local_sum;
        __syncthreads();
        for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
            if (threadIdx.x < stride) square_sum[threadIdx.x] += square_sum[threadIdx.x + stride];
            __syncthreads();
        }
        float inverse = rsqrtf(square_sum[0] / (float)cols + epsilon);
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = residual[base + col] * inverse * lokai_bf16_to_f32(scale_bf16[col]);
            output_bf16[base + col] = lokai_f32_to_bf16_rne(value);
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_standard_silu_mul_bf16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    unsigned short* __restrict__ output_bf16,
    unsigned long long values
) {
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        float gate_value = gate[index];
        float activated = gate_value / (1.0f + expf(-gate_value));
        output_bf16[index] = lokai_f32_to_bf16_rne(activated * up[index]);
    }
}

extern "C" __global__ void lokai_standard_residual_add_f32(
    float* __restrict__ residual,
    const float* __restrict__ delta,
    unsigned long long values
) {
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        residual[index] += delta[index];
    }
}

extern "C" __global__ void lokai_standard_bf16_embedding_f32(
    const unsigned short* __restrict__ embedding,
    unsigned long long token_id,
    float* __restrict__ hidden,
    unsigned long long vocabulary_size,
    unsigned long long hidden_size
) {
    if (embedding == 0 || hidden == 0 || token_id >= vocabulary_size || hidden_size == 0ULL) {
        return;
    }
    for (unsigned long long column = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         column < hidden_size;
         column += (unsigned long long)gridDim.x * blockDim.x) {
        hidden[column] = lokai_bf16_to_f32(embedding[token_id * hidden_size + column]);
    }
}

extern "C" __global__ void lokai_standard_bf16_embedding_rows_f32(
    const unsigned short* __restrict__ embedding,
    const unsigned int* __restrict__ token_ids,
    float* __restrict__ hidden,
    unsigned long long rows,
    unsigned long long vocabulary_size,
    unsigned long long hidden_size
) {
    unsigned long long row = blockIdx.x;
    if (embedding == 0 || token_ids == 0 || hidden == 0 || row >= rows || hidden_size == 0ULL) {
        return;
    }
    unsigned long long token_id = (unsigned long long)token_ids[row];
    if (token_id >= vocabulary_size) return;
    unsigned long long source_base = token_id * hidden_size;
    unsigned long long destination_base = row * hidden_size;
    for (unsigned long long column = threadIdx.x; column < hidden_size; column += blockDim.x) {
        hidden[destination_base + column] = lokai_bf16_to_f32(embedding[source_base + column]);
    }
}

extern "C" __global__ void lokai_standard_zero_u64(unsigned long long* __restrict__ value) {
    if (blockIdx.x == 0U && threadIdx.x == 0U && value != 0) *value = 0ULL;
}

extern "C" __global__ void lokai_standard_set_u64(
    unsigned long long* __restrict__ output,
    unsigned long long value
) {
    if (blockIdx.x == 0U && threadIdx.x == 0U && output != 0) *output = value;
}

extern "C" __global__ void lokai_standard_topk_inplace_f32(
    float* __restrict__ values,
    const long long* __restrict__ source_indices,
    float* __restrict__ output_values,
    long long* __restrict__ output_indices,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long input_columns,
    unsigned long long segment_columns,
    unsigned long long top_k,
    int check_nonfinite
) {
    __shared__ float best_values[256];
    __shared__ unsigned long long best_indices[256];
    __shared__ unsigned long long best_positions[256];
    unsigned long long segment = (unsigned long long)blockIdx.x;
    unsigned long long start = segment * segment_columns;
    unsigned long long end = start + segment_columns;
    if (end > input_columns) end = input_columns;
    if (values == 0 || output_values == 0 || output_indices == 0 || nonfinite_count == 0 ||
        start >= input_columns || top_k == 0ULL || top_k > 256ULL || blockDim.x != 256U) return;

    unsigned int lane = threadIdx.x;
    for (unsigned long long rank = 0ULL; rank < top_k; ++rank) {
        float best = -3.4028234663852886e38f;
        unsigned long long best_index = 18446744073709551615ULL;
        unsigned long long best_position = 18446744073709551615ULL;
        for (unsigned long long column = start + lane; column < end; column += blockDim.x) {
            float candidate = values[column];
            unsigned long long candidate_index = source_indices == 0
                ? column
                : (unsigned long long)source_indices[column];
            if (rank == 0ULL && check_nonfinite != 0 && !isfinite(candidate)) {
                atomicAdd(nonfinite_count, 1ULL);
            }
            if (candidate > best || (candidate == best && candidate_index < best_index)) {
                best = candidate;
                best_index = candidate_index;
                best_position = column;
            }
        }
        best_values[lane] = best;
        best_indices[lane] = best_index;
        best_positions[lane] = best_position;
        __syncthreads();
        for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
            if (lane < stride) {
                float other_value = best_values[lane + stride];
                unsigned long long other_index = best_indices[lane + stride];
                if (other_value > best_values[lane] ||
                    (other_value == best_values[lane] && other_index < best_indices[lane])) {
                    best_values[lane] = other_value;
                    best_indices[lane] = other_index;
                    best_positions[lane] = best_positions[lane + stride];
                }
            }
            __syncthreads();
        }
        if (lane == 0U) {
            unsigned long long destination = segment * top_k + rank;
            output_values[destination] = best_values[0];
            output_indices[destination] = (long long)best_indices[0];
            if (best_positions[0] != 18446744073709551615ULL) {
                values[best_positions[0]] = -3.4028234663852886e38f;
            }
        }
        __syncthreads();
    }
}
