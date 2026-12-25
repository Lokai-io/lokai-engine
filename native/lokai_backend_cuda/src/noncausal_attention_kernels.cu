__device__ __forceinline__ float lokai_rotary_value(
    const float* __restrict__ values,
    const float* __restrict__ cos_values,
    const float* __restrict__ sin_values,
    unsigned long long row,
    unsigned long long head,
    unsigned long long dim,
    unsigned long long head_count,
    unsigned long long head_dim,
    unsigned long long qkv_offset
) {
    unsigned long long hidden = head_count * head_dim;
    unsigned long long base = row * (3ULL * hidden) + qkv_offset + head * head_dim;
    unsigned long long half = head_dim >> 1;
    unsigned long long pair = dim < half ? dim + half : dim - half;
    float value = values[base + dim];
    float paired = values[base + pair];
    float rotated = dim < half ? -paired : paired;
    unsigned long long trig = row * head_dim + dim;
    return value * cos_values[trig] + rotated * sin_values[trig];
}

__device__ __forceinline__ float lokai_warp_sum(float value) {
    value += __shfl_down_sync(0xffffffffU, value, 16);
    value += __shfl_down_sync(0xffffffffU, value, 8);
    value += __shfl_down_sync(0xffffffffU, value, 4);
    value += __shfl_down_sync(0xffffffffU, value, 2);
    value += __shfl_down_sync(0xffffffffU, value, 1);
    return value;
}

extern "C" __global__ void lokai_noncausal_attention_tiled_online_f32(
    const float* __restrict__ packed_qkv,
    const float* __restrict__ rotary_cos,
    const float* __restrict__ rotary_sin,
    const int* __restrict__ sequence_offsets,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long sequence_count,
    unsigned long long head_count,
    unsigned long long head_dim,
    float scale
) {
    constexpr unsigned int key_tile_rows = 16U;
    constexpr unsigned int values_per_lane = 8U;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long query_row =
        (unsigned long long)blockIdx.x * warps_per_block + warp;
    unsigned long long head = blockIdx.y;

    // The v1 component deliberately admits one sequence. Keep the validation
    // here as a final fail-closed guard for direct ABI callers.
    if (head >= head_count || sequence_count != 1ULL || head_dim == 0ULL ||
        head_dim > 256ULL) {
        return;
    }
    int start_i32 = sequence_offsets[0];
    int end_i32 = sequence_offsets[1];
    if (start_i32 < 0 || end_i32 <= start_i32 ||
        (unsigned long long)end_i32 > rows) {
        return;
    }
    unsigned long long sequence_start = (unsigned long long)start_i32;
    unsigned long long sequence_end = (unsigned long long)end_i32;
    bool active_query = query_row >= sequence_start && query_row < sequence_end;
    unsigned long long hidden = head_count * head_dim;

    float query[values_per_lane];
    float accumulator[values_per_lane];
#pragma unroll
    for (unsigned int index = 0U; index < values_per_lane; ++index) {
        unsigned long long dim = lane + (unsigned long long)index * 32ULL;
        query[index] = active_query && dim < head_dim
            ? lokai_rotary_value(
                  packed_qkv, rotary_cos, rotary_sin, query_row, head, dim,
                  head_count, head_dim, 0ULL)
            : 0.0F;
        accumulator[index] = 0.0F;
    }

    float running_max = -3.402823466e+38F;
    float running_sum = 0.0F;
    extern __shared__ float shared_values[];
    float* shared_keys = shared_values;
    float* shared_v = shared_values + key_tile_rows * head_dim;

    for (unsigned long long tile_start = sequence_start;
         tile_start < sequence_end;
         tile_start += key_tile_rows) {
        unsigned long long tile_rows = sequence_end - tile_start;
        if (tile_rows > key_tile_rows) {
            tile_rows = key_tile_rows;
        }
        unsigned long long tile_values = tile_rows * head_dim;
        for (unsigned long long linear = threadIdx.x;
             linear < tile_values;
             linear += blockDim.x) {
            unsigned long long local_row = linear / head_dim;
            unsigned long long dim = linear - local_row * head_dim;
            unsigned long long source_row = tile_start + local_row;
            shared_keys[linear] = lokai_rotary_value(
                packed_qkv, rotary_cos, rotary_sin, source_row, head, dim,
                head_count, head_dim, hidden);
            unsigned long long value_index =
                source_row * (3ULL * hidden) + 2ULL * hidden + head * head_dim + dim;
            shared_v[linear] = packed_qkv[value_index];
        }
        __syncthreads();

        if (active_query) {
            for (unsigned long long local_row = 0ULL;
                 local_row < tile_rows;
                 ++local_row) {
                float partial = 0.0F;
#pragma unroll
                for (unsigned int index = 0U; index < values_per_lane; ++index) {
                    unsigned long long dim = lane + (unsigned long long)index * 32ULL;
                    if (dim < head_dim) {
                        partial = fmaf(
                            query[index],
                            shared_keys[local_row * head_dim + dim],
                            partial);
                    }
                }
                float dot = lokai_warp_sum(partial);
                float score = __shfl_sync(0xffffffffU, dot, 0) * scale;
                float next_max = fmaxf(running_max, score);
                float retained_scale = expf(running_max - next_max);
                float incoming_scale = expf(score - next_max);
                running_sum = running_sum * retained_scale + incoming_scale;
#pragma unroll
                for (unsigned int index = 0U; index < values_per_lane; ++index) {
                    unsigned long long dim = lane + (unsigned long long)index * 32ULL;
                    if (dim < head_dim) {
                        accumulator[index] =
                            accumulator[index] * retained_scale +
                            incoming_scale * shared_v[local_row * head_dim + dim];
                    }
                }
                running_max = next_max;
            }
        }
        __syncthreads();
    }

    if (active_query && running_sum > 0.0F) {
#pragma unroll
        for (unsigned int index = 0U; index < values_per_lane; ++index) {
            unsigned long long dim = lane + (unsigned long long)index * 32ULL;
            if (dim < head_dim) {
                output[(query_row * head_count + head) * head_dim + dim] =
                    accumulator[index] / running_sum;
            }
        }
    }
}
