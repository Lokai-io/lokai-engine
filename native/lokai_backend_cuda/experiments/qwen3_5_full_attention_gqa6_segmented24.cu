// Qwen3.5/Qwen3.6 cached full-attention experiment: preserve the accepted
// twenty-four source segments per query head while placing all six query heads
// that share a KV head in one CTA. Each warp still owns exactly one query head
// and one source segment. The geometry is intended to let the six warps reuse
// identical K/V cache lines without serializing their query-head arithmetic.
//
// This fragment is compiled after qwen3_5_full_attention_segmented_online_warp8.cu
// and reuses its numeric-policy exponential helper. It is intentionally probe-only.

extern "C" __global__ void
lokai_qwen35_full_attention_gqa6_segmented24_stage1_f32(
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

    for (unsigned long long source = segment; source < prefix_rows;
         source += segment_count) {
        unsigned long long kv_base = (source * kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (unsigned int item = 0U; item < 8U; ++item) {
            unsigned long long dim = (unsigned long long)lane +
                (unsigned long long)item * warp_width;
            if (dim < head_dim) {
                dot += queries[query_base + dim] * k_cache[kv_base + dim];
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
            next_max = maximum_unchanged ? local_max : fmaxf(local_max, score);
            old_scale = maximum_unchanged
                ? 1.0f
                : (prior_sum_live
                    ? lokai_policy_expf(local_max - next_max, numeric_policy)
                    : 0.0f);
            source_scale = lokai_policy_expf(score - next_max, numeric_policy);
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
                output[item] = output[item] * old_scale +
                    source_scale * v_cache[kv_base + dim];
            }
        }
        local_max = next_max;
        local_sum = next_sum;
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
