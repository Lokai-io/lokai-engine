// Probe-only Qwen3.5/Qwen3.6 decode attention. Each CTA owns one KV head and
// one of 24 source segments. Six warps process the six query heads in parallel
// while cooperatively staging each K/V tile exactly once in shared memory.

extern "C" __global__ void
lokai_qwen35_full_attention_gqa6_segmented24_tiled8_stage1_f32(
    const float* projected_q,
    const float* canonical_q,
    const float* q_norm,
    const float* k_cache,
    const float* v_cache,
    float* partial_output,
    float* partial_max,
    float* partial_sum,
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
    const unsigned int query_heads_per_kv = 6U;
    const unsigned int segment_count = 24U;
    const unsigned int tile_rows = 8U;
    const unsigned int max_head_dim = 256U;
    unsigned long long kv_head = blockIdx.x / segment_count;
    unsigned int segment = (unsigned int)(blockIdx.x % segment_count);
    unsigned long long row = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & (warp_width - 1U);
    unsigned int local_head = tid / warp_width;

    if (kv_heads == 0ULL || heads != kv_heads * query_heads_per_kv ||
        kv_head >= kv_heads || row >= rows || head_dim == 0ULL ||
        head_dim > max_head_dim || blockDim.x != query_heads_per_kv * warp_width) {
        return;
    }

    unsigned long long head = kv_head * query_heads_per_kv + local_head;
    unsigned long long prefix_rows = cache_rows_before + row + 1ULL;
    unsigned long long query_base = (unsigned long long)local_head * max_head_dim;
    unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
    __shared__ float queries[query_heads_per_kv * max_head_dim];
    __shared__ float key_tile[tile_rows * max_head_dim];
    __shared__ float value_tile[tile_rows * max_head_dim];

    if ((numeric_policy & 8U) != 0U || (numeric_policy & 1U) != 0U) {
        unsigned long long canonical_base = (row * heads + head) * head_dim;
        for (unsigned long long dim = lane; dim < head_dim; dim += warp_width) {
            queries[query_base + dim] = (numeric_policy & 8U) != 0U
                ? canonical_q[canonical_base + dim]
                : projected_q[q_base + dim];
        }
    } else if (lane == 0U) {
        double square_sum = 0.0;
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            double value = (double)projected_q[q_base + dim];
            square_sum += value * value;
        }
        double inv = 1.0 / sqrt(square_sum / (double)head_dim + (double)eps);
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
            float cosine = cosf(angle);
            float sine = sinf(angle);
            float a = queries[query_base + dim];
            float b = queries[query_base + dim + half];
            queries[query_base + dim] = a * cosine - b * sine;
            queries[query_base + dim + half] = b * cosine + a * sine;
        }
    }
    __syncthreads();

    float output[8];
    #pragma unroll
    for (unsigned int item = 0U; item < 8U; ++item) {
        output[item] = 0.0f;
    }
    float local_max = -3.402823466e+38f;
    float local_sum = 0.0f;
    float attention_scale = 1.0f / sqrtf((float)head_dim);

    unsigned long long tile_stride =
        (unsigned long long)segment_count * (unsigned long long)tile_rows;
    for (unsigned long long tile_base = (unsigned long long)segment;
         tile_base < prefix_rows;
         tile_base += tile_stride) {
        unsigned int active_tile_rows = 0U;
        #pragma unroll
        for (unsigned int tile_row = 0U; tile_row < tile_rows; ++tile_row) {
            unsigned long long source = tile_base +
                (unsigned long long)tile_row * (unsigned long long)segment_count;
            if (source < prefix_rows) {
                ++active_tile_rows;
            }
        }
        unsigned long long tile_values =
            (unsigned long long)active_tile_rows * head_dim;
        for (unsigned long long flat = tid; flat < tile_values; flat += blockDim.x) {
            unsigned int tile_row = (unsigned int)(flat / head_dim);
            unsigned long long dim = flat % head_dim;
            unsigned long long source = tile_base +
                (unsigned long long)tile_row * (unsigned long long)segment_count;
            unsigned long long kv_base = (source * kv_heads + kv_head) * head_dim;
            key_tile[(unsigned long long)tile_row * max_head_dim + dim] =
                k_cache[kv_base + dim];
            value_tile[(unsigned long long)tile_row * max_head_dim + dim] =
                v_cache[kv_base + dim];
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int tile_row = 0U; tile_row < tile_rows; ++tile_row) {
            if (tile_row < active_tile_rows) {
                float dot = 0.0f;
                #pragma unroll
                for (unsigned int item = 0U; item < 8U; ++item) {
                    unsigned long long dim = (unsigned long long)lane +
                        (unsigned long long)item * warp_width;
                    if (dim < head_dim) {
                        dot += queries[query_base + dim] *
                            key_tile[(unsigned long long)tile_row * max_head_dim + dim];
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
                    float score = dot * attention_scale;
                    bool prior_sum_live = local_sum > 0.0f;
                    bool maximum_unchanged = prior_sum_live && score <= local_max;
                    next_max = maximum_unchanged
                        ? local_max
                        : fmaxf(local_max, score);
                    old_scale = maximum_unchanged
                        ? 1.0f
                        : (prior_sum_live
                            ? lokai_policy_expf(local_max - next_max, numeric_policy)
                            : 0.0f);
                    source_scale = lokai_policy_expf(
                        score - next_max,
                        numeric_policy
                    );
                    next_sum = local_sum * old_scale + source_scale;
                }
                old_scale = __shfl_sync(0xffffffffU, old_scale, 0);
                source_scale = __shfl_sync(0xffffffffU, source_scale, 0);
                next_max = __shfl_sync(0xffffffffU, next_max, 0);
                next_sum = __shfl_sync(0xffffffffU, next_sum, 0);

                #pragma unroll
                for (unsigned int item = 0U; item < 8U; ++item) {
                    unsigned long long dim = (unsigned long long)lane +
                        (unsigned long long)item * warp_width;
                    if (dim < head_dim) {
                        float source_value = value_tile[
                            (unsigned long long)tile_row * max_head_dim + dim
                        ];
                        output[item] = output[item] * old_scale +
                            source_scale * source_value;
                    }
                }
                local_max = next_max;
                local_sum = next_sum;
            }
        }
        __syncthreads();
    }

    unsigned long long state = (row * heads + head) * segment_count + segment;
    unsigned long long output_base = state * head_dim;
    #pragma unroll
    for (unsigned int item = 0U; item < 8U; ++item) {
        unsigned long long dim = (unsigned long long)lane +
            (unsigned long long)item * warp_width;
        if (dim < head_dim) {
            partial_output[output_base + dim] = output[item];
        }
    }
    if (lane == 0U) {
        partial_max[state] = local_max;
        partial_sum[state] = local_sum;
    }
}
