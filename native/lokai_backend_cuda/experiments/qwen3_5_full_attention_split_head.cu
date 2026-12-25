// Qwen3.5/Qwen3.6 cached full-attention experiment: split each query head
// across multiple CTAs, then merge the original per-segment online-softmax
// states. Keeping every segment state preserves the accepted warp24 reduction
// order while allowing those segments to execute in three independent CTAs.
//
// This fragment is compiled after qwen3_5_full_attention_segmented_online_warp8.cu
// and reuses its numeric-policy exponential helper. It is intentionally probe-only.

#define LOKAI_DEFINE_SPLIT_HEAD_STAGE1(KERNEL_NAME, SPLIT_COUNT, WARP_COUNT)             \
extern "C" __global__ void KERNEL_NAME(                                                \
    const float* projected_q,                                                          \
    const float* canonical_q,                                                          \
    const float* q_norm,                                                               \
    const float* k_cache,                                                              \
    const float* v_cache,                                                              \
    float* partial_output,                                                             \
    float* partial_max,                                                                \
    float* partial_sum,                                                                \
    unsigned long long cache_rows_before,                                              \
    unsigned long long rows,                                                           \
    unsigned long long heads,                                                          \
    unsigned long long kv_heads,                                                       \
    unsigned long long head_dim,                                                       \
    unsigned long long rope_dim,                                                       \
    float rope_theta,                                                                  \
    float eps,                                                                         \
    unsigned int numeric_policy                                                        \
) {                                                                                    \
    const unsigned int warp_width = 32U;                                               \
    const unsigned int warp_count = (WARP_COUNT);                                      \
    const unsigned int split_count = (SPLIT_COUNT);                                    \
    const unsigned int max_head_dim = 256U;                                            \
    unsigned long long head = blockIdx.x / split_count;                                \
    unsigned int split = (unsigned int)(blockIdx.x % split_count);                     \
    unsigned long long row = blockIdx.y;                                               \
    if (kv_heads == 0ULL || heads % kv_heads != 0ULL || head >= heads || row >= rows ||\
        head_dim == 0ULL || head_dim > max_head_dim ||                                 \
        blockDim.x != warp_count * warp_width) {                                       \
        return;                                                                        \
    }                                                                                  \
    unsigned long long query_heads_per_kv = heads / kv_heads;                          \
    unsigned long long kv_head = head / query_heads_per_kv;                            \
    unsigned int tid = threadIdx.x;                                                    \
    unsigned int lane = tid & (warp_width - 1U);                                       \
    unsigned int warp = tid / warp_width;                                              \
    unsigned long long prefix_rows = cache_rows_before + row + 1ULL;                   \
                                                                                       \
    __shared__ float query[256];                                                       \
                                                                                       \
    if ((numeric_policy & 8U) != 0U || (numeric_policy & 1U) != 0U) {                  \
        for (unsigned long long dim = tid; dim < head_dim; dim += blockDim.x) {         \
            unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;        \
            unsigned long long canonical_base = (row * heads + head) * head_dim;       \
            query[dim] = (numeric_policy & 8U) != 0U                                  \
                ? canonical_q[canonical_base + dim]                                    \
                : projected_q[q_base + dim];                                           \
        }                                                                              \
    } else if (tid == 0U) {                                                            \
        unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;            \
        double square_sum = 0.0;                                                       \
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {                   \
            double value = (double)projected_q[q_base + dim];                          \
            square_sum += value * value;                                               \
        }                                                                              \
        double inv = 1.0 / sqrt(square_sum / (double)head_dim + (double)eps);          \
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {                   \
            query[dim] = (float)((double)projected_q[q_base + dim] * inv *             \
                (double)q_norm[dim]);                                                  \
        }                                                                              \
        unsigned long long half = rope_dim / 2ULL;                                     \
        unsigned long long position = prefix_rows - 1ULL;                              \
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {                       \
            float exponent = (float)(2ULL * dim) / (float)rope_dim;                    \
            float inv_freq = 1.0f / powf(rope_theta, exponent);                        \
            float angle = (float)position * inv_freq;                                  \
            float cosine = cosf(angle);                                                \
            float sine = sinf(angle);                                                  \
            float a = query[dim];                                                      \
            float b = query[dim + half];                                               \
            query[dim] = a * cosine - b * sine;                                        \
            query[dim + half] = b * cosine + a * sine;                                 \
        }                                                                              \
    }                                                                                  \
    __syncthreads();                                                                   \
                                                                                       \
    float output[8];                                                                   \
    _Pragma("unroll")                                                                \
    for (unsigned int item = 0U; item < 8U; ++item) { output[item] = 0.0f; }           \
    float local_max = -3.402823466e+38f;                                               \
    float local_sum = 0.0f;                                                            \
    float attention_scale = 1.0f / sqrtf((float)head_dim);                             \
    unsigned long long segment = (unsigned long long)split * warp_count + warp;        \
    unsigned long long segment_count = (unsigned long long)split_count * warp_count;   \
    for (unsigned long long source = segment; source < prefix_rows; source += segment_count) { \
        unsigned long long kv_base = (source * kv_heads + kv_head) * head_dim;         \
        float dot = 0.0f;                                                              \
        _Pragma("unroll")                                                            \
        for (unsigned int item = 0U; item < 8U; ++item) {                              \
            unsigned long long dim = (unsigned long long)lane +                        \
                (unsigned long long)item * warp_width;                                 \
            if (dim < head_dim) { dot += query[dim] * k_cache[kv_base + dim]; }        \
        }                                                                              \
        _Pragma("unroll")                                                            \
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {                  \
            dot += __shfl_down_sync(0xffffffffU, dot, offset);                         \
        }                                                                              \
        float old_scale = 0.0f;                                                        \
        float source_scale = 0.0f;                                                     \
        float next_max = local_max;                                                    \
        float next_sum = local_sum;                                                    \
        if (lane == 0U) {                                                              \
            float score = dot * attention_scale;                                      \
            bool prior_sum_live = local_sum > 0.0f;                                   \
            bool maximum_unchanged = prior_sum_live && score <= local_max;            \
            next_max = maximum_unchanged ? local_max : fmaxf(local_max, score);        \
            old_scale = maximum_unchanged ? 1.0f :                                    \
                (prior_sum_live ? lokai_policy_expf(local_max - next_max, numeric_policy) : 0.0f); \
            source_scale = lokai_policy_expf(score - next_max, numeric_policy);        \
            next_sum = local_sum * old_scale + source_scale;                          \
        }                                                                              \
        old_scale = __shfl_sync(0xffffffffU, old_scale, 0);                            \
        source_scale = __shfl_sync(0xffffffffU, source_scale, 0);                      \
        next_max = __shfl_sync(0xffffffffU, next_max, 0);                              \
        next_sum = __shfl_sync(0xffffffffU, next_sum, 0);                              \
        _Pragma("unroll")                                                            \
        for (unsigned int item = 0U; item < 8U; ++item) {                              \
            unsigned long long dim = (unsigned long long)lane +                        \
                (unsigned long long)item * warp_width;                                 \
            if (dim < head_dim) {                                                      \
                output[item] = output[item] * old_scale +                              \
                    source_scale * v_cache[kv_base + dim];                             \
            }                                                                          \
        }                                                                              \
        local_max = next_max;                                                          \
        local_sum = next_sum;                                                          \
    }                                                                                  \
                                                                                       \
    unsigned long long state = (row * heads + head) * segment_count + segment;         \
    unsigned long long output_base = state * head_dim;                                 \
    _Pragma("unroll")                                                                \
    for (unsigned int item = 0U; item < 8U; ++item) {                                  \
        unsigned long long dim = (unsigned long long)lane +                            \
            (unsigned long long)item * warp_width;                                     \
        if (dim < head_dim) { partial_output[output_base + dim] = output[item]; }       \
    }                                                                                  \
    if (lane == 0U) { partial_max[state] = local_max; partial_sum[state] = local_sum; } \
}

extern "C" __global__ void lokai_qwen35_full_attention_split_head_merge_f32(
    const float* projected_q,
    const float* partial_output,
    const float* partial_max,
    const float* partial_sum,
    float* core,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned int segment_count,
    unsigned int numeric_policy
) {
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    unsigned int tid = threadIdx.x;
    if (head >= heads || row >= rows || head_dim == 0ULL || head_dim > 256ULL ||
        segment_count == 0U || segment_count > 32U || blockDim.x != 256U) {
        return;
    }
    __shared__ float scales[32];
    __shared__ float global_sum;
    if (tid == 0U) {
        unsigned long long state_base = (row * heads + head) * segment_count;
        float maximum = -3.402823466e+38f;
        for (unsigned int segment = 0U; segment < segment_count; ++segment) {
            if (partial_sum[state_base + segment] > 0.0f) {
                maximum = fmaxf(maximum, partial_max[state_base + segment]);
            }
        }
        float sum = 0.0f;
        for (unsigned int segment = 0U; segment < segment_count; ++segment) {
            float factor = partial_sum[state_base + segment] > 0.0f
                ? lokai_policy_expf(partial_max[state_base + segment] - maximum, numeric_policy)
                : 0.0f;
            scales[segment] = factor;
            sum += partial_sum[state_base + segment] * factor;
        }
        global_sum = sum;
    }
    __syncthreads();
    if ((unsigned long long)tid < head_dim) {
        unsigned long long state_base = (row * heads + head) * segment_count;
        float numerator = 0.0f;
        for (unsigned int segment = 0U; segment < segment_count; ++segment) {
            numerator += partial_output[(state_base + segment) * head_dim + tid] * scales[segment];
        }
        float value = global_sum > 0.0f ? numerator / global_sum : 0.0f;
        unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
        float gate = projected_q[q_base + head_dim + tid];
        gate = fminf(60.0f, fmaxf(-60.0f, gate));
        float gate_exp = lokai_policy_expf(-gate, numeric_policy);
        core[(row * heads + head) * head_dim + tid] = value * (1.0f / (1.0f + gate_exp));
    }
}

LOKAI_DEFINE_SPLIT_HEAD_STAGE1(
    lokai_qwen35_full_attention_split2_warp16_stage1_f32,
    2U,
    16U
)
LOKAI_DEFINE_SPLIT_HEAD_STAGE1(
    lokai_qwen35_full_attention_split3_warp12_stage1_f32,
    3U,
    8U
)
LOKAI_DEFINE_SPLIT_HEAD_STAGE1(
    lokai_qwen35_full_attention_split2_warp12_exact24_stage1_f32,
    2U,
    12U
)
LOKAI_DEFINE_SPLIT_HEAD_STAGE1(
    lokai_qwen35_full_attention_split4_warp6_exact24_stage1_f32,
    4U,
    6U
)
LOKAI_DEFINE_SPLIT_HEAD_STAGE1(
    lokai_qwen35_full_attention_split6_warp4_exact24_stage1_f32,
    6U,
    4U
)
LOKAI_DEFINE_SPLIT_HEAD_STAGE1(
    lokai_qwen35_full_attention_split8_warp3_exact24_stage1_f32,
    8U,
    3U
)
LOKAI_DEFINE_SPLIT_HEAD_STAGE1(
    lokai_qwen35_full_attention_split4_warp8_stage1_f32,
    4U,
    8U
)

#undef LOKAI_DEFINE_SPLIT_HEAD_STAGE1
