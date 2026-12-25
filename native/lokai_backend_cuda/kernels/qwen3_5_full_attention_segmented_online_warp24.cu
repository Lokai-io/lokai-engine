// Qwen3.5/Qwen3.6 cached full-attention production candidate: twenty-four-warp
// segmented online softmax with an exact max-rescale shortcut.
//
// This fragment is compiled after qwen3_5_full_attention_segmented_online_warp8.cu
// and intentionally reuses its numeric-policy exponential helper. The only
// instantiated shape is one query head per CTA with twenty-four source segments.

struct LokaiSegmentedRotaryCoefficients {
    float cosine[32];
    float sine[32];
};

#define LOKAI_DEFINE_SEGMENTED_WARP24_KERNEL(KERNEL_NAME, GROUP_HEADS, WARP_COUNT)        \
extern "C" __global__ void KERNEL_NAME(                                               \
    const float* projected_q,                                                         \
    const float* canonical_q,                                                         \
    const float* q_norm,                                                              \
    const float* k_cache,                                                             \
    const float* v_cache,                                                             \
    float* core,                                                                      \
    unsigned long long cache_rows_before,                                             \
    unsigned long long rows,                                                         \
    unsigned long long heads,                                                        \
    unsigned long long kv_heads,                                                     \
    unsigned long long head_dim,                                                     \
    unsigned long long rope_dim,                                                     \
    float rope_theta,                                                                \
    float eps,                                                                       \
    unsigned int numeric_policy,                                                     \
    unsigned int use_supplied_rotary,                                                \
    LokaiSegmentedRotaryCoefficients supplied_rotary                                 \
) {                                                                                  \
    const unsigned int warp_width = 32U;                                              \
    const unsigned int warp_count = (WARP_COUNT);                                     \
    const unsigned int max_head_dim = 256U;                                           \
    unsigned long long query_heads_per_kv = kv_heads == 0ULL ? 0ULL : heads / kv_heads; \
    unsigned long long groups_per_kv =                                                \
        (query_heads_per_kv + (GROUP_HEADS) - 1ULL) / (GROUP_HEADS);                  \
    unsigned long long group_block = blockIdx.x;                                      \
    unsigned long long kv_head = groups_per_kv == 0ULL                                \
        ? kv_heads                                                                    \
        : group_block / groups_per_kv;                                                \
    unsigned long long group_within_kv = groups_per_kv == 0ULL                        \
        ? 0ULL                                                                        \
        : group_block % groups_per_kv;                                                \
    unsigned long long group_head_start = group_within_kv * (GROUP_HEADS);            \
    unsigned long long row = blockIdx.y;                                              \
    if (kv_heads == 0ULL || heads % kv_heads != 0ULL || kv_head >= kv_heads ||        \
        row >= rows || head_dim == 0ULL || head_dim > max_head_dim ||                 \
        group_head_start >= query_heads_per_kv ||                                     \
        blockDim.x != (WARP_COUNT) * warp_width) {                                    \
        return;                                                                       \
    }                                                                                 \
    unsigned long long active_heads = query_heads_per_kv - group_head_start;          \
    if (active_heads > (GROUP_HEADS)) {                                               \
        active_heads = (GROUP_HEADS);                                                 \
    }                                                                                 \
    unsigned int tid = threadIdx.x;                                                   \
    unsigned int lane = tid & (warp_width - 1U);                                      \
    unsigned int warp = tid / warp_width;                                             \
    unsigned long long prefix_rows = cache_rows_before + row + 1ULL;                  \
                                                                                      \
    __shared__ float queries[(GROUP_HEADS) * 256];                                    \
    __shared__ float partial_output[(GROUP_HEADS) * (WARP_COUNT) * 256];              \
    __shared__ float partial_max[(GROUP_HEADS) * (WARP_COUNT)];                       \
    __shared__ float partial_sum[(GROUP_HEADS) * (WARP_COUNT)];                       \
    __shared__ float partial_scale[(GROUP_HEADS) * (WARP_COUNT)];                     \
    __shared__ float merged_sum[(GROUP_HEADS)];                                       \
                                                                                      \
    if ((numeric_policy & 8U) != 0U || (numeric_policy & 1U) != 0U) {                 \
        unsigned long long total_query_values = active_heads * head_dim;              \
        for (unsigned long long flat = tid; flat < total_query_values; flat += blockDim.x) { \
            unsigned long long local_head = flat / head_dim;                          \
            unsigned long long dim = flat % head_dim;                                 \
            unsigned long long head = kv_head * query_heads_per_kv +                  \
                group_head_start + local_head;                                        \
            unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;       \
            unsigned long long canonical_base = (row * heads + head) * head_dim;      \
            queries[local_head * max_head_dim + dim] = (numeric_policy & 8U) != 0U    \
                ? canonical_q[canonical_base + dim]                                   \
                : projected_q[q_base + dim];                                          \
        }                                                                             \
    } else if ((unsigned long long)tid < active_heads) {                              \
        unsigned long long local_head = tid;                                          \
        unsigned long long head = kv_head * query_heads_per_kv +                      \
            group_head_start + local_head;                                            \
        unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;           \
        unsigned long long query_base = local_head * max_head_dim;                    \
        double square_sum = 0.0;                                                      \
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {                  \
            double value = (double)projected_q[q_base + dim];                         \
            square_sum += value * value;                                              \
        }                                                                             \
        double inv = 1.0 / sqrt(square_sum / (double)head_dim + (double)eps);         \
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {                  \
            queries[query_base + dim] = (float)(                                      \
                (double)projected_q[q_base + dim] * inv * (double)q_norm[dim]          \
            );                                                                        \
        }                                                                             \
        unsigned long long half = rope_dim / 2ULL;                                    \
        unsigned long long position = prefix_rows - 1ULL;                             \
        for (unsigned long long dim = 0ULL; dim < half; ++dim) {                      \
            float cosine;                                                             \
            float sine;                                                               \
            if (use_supplied_rotary != 0U) {                                          \
                cosine = supplied_rotary.cosine[dim];                                 \
                sine = supplied_rotary.sine[dim];                                     \
            } else {                                                                  \
                float exponent = (float)(2ULL * dim) / (float)rope_dim;               \
                float inv_freq = 1.0f / powf(rope_theta, exponent);                   \
                float angle = (float)position * inv_freq;                             \
                cosine = cosf(angle);                                                 \
                sine = sinf(angle);                                                   \
            }                                                                         \
            float a = queries[query_base + dim];                                      \
            float b = queries[query_base + dim + half];                               \
            queries[query_base + dim] = a * cosine - b * sine;                        \
            queries[query_base + dim + half] = b * cosine + a * sine;                 \
        }                                                                             \
    }                                                                                 \
    __syncthreads();                                                                  \
                                                                                      \
    float outputs[(GROUP_HEADS)][8];                                                  \
    float local_max[(GROUP_HEADS)];                                                   \
    float local_sum[(GROUP_HEADS)];                                                   \
    _Pragma("unroll")                                                                \
    for (unsigned int local_head = 0U; local_head < (GROUP_HEADS); ++local_head) {     \
        local_max[local_head] = -3.402823466e+38f;                                    \
        local_sum[local_head] = 0.0f;                                                 \
        _Pragma("unroll")                                                            \
        for (unsigned int item = 0U; item < 8U; ++item) {                             \
            outputs[local_head][item] = 0.0f;                                         \
        }                                                                             \
    }                                                                                 \
    float attention_scale = 1.0f / sqrtf((float)head_dim);                            \
    for (unsigned long long source = warp; source < prefix_rows; source += warp_count) { \
        unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;         \
        float dots[(GROUP_HEADS)];                                                    \
        _Pragma("unroll")                                                            \
        for (unsigned int local_head = 0U; local_head < (GROUP_HEADS); ++local_head) { \
            dots[local_head] = 0.0f;                                                  \
        }                                                                             \
        _Pragma("unroll")                                                            \
        for (unsigned int item = 0U; item < 8U; ++item) {                             \
            unsigned long long dim = (unsigned long long)lane +                      \
                (unsigned long long)item * warp_width;                                \
            if (dim < head_dim) {                                                     \
                float key = k_cache[k_base + dim];                                    \
                _Pragma("unroll")                                                    \
                for (unsigned int local_head = 0U; local_head < (GROUP_HEADS); ++local_head) { \
                    if ((unsigned long long)local_head < active_heads) {              \
                        dots[local_head] +=                                            \
                            queries[(unsigned long long)local_head * max_head_dim + dim] * key; \
                    }                                                                 \
                }                                                                     \
            }                                                                         \
        }                                                                             \
        _Pragma("unroll")                                                            \
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {                 \
            _Pragma("unroll")                                                        \
            for (unsigned int local_head = 0U; local_head < (GROUP_HEADS); ++local_head) { \
                dots[local_head] += __shfl_down_sync(0xffffffffU, dots[local_head], offset); \
            }                                                                         \
        }                                                                             \
        float old_scales[(GROUP_HEADS)];                                              \
        float source_scales[(GROUP_HEADS)];                                           \
        float next_max[(GROUP_HEADS)];                                                \
        float next_sum[(GROUP_HEADS)];                                                \
        _Pragma("unroll")                                                            \
        for (unsigned int local_head = 0U; local_head < (GROUP_HEADS); ++local_head) { \
            old_scales[local_head] = 0.0f;                                            \
            source_scales[local_head] = 0.0f;                                         \
            next_max[local_head] = local_max[local_head];                             \
            next_sum[local_head] = local_sum[local_head];                             \
            if (lane == 0U && (unsigned long long)local_head < active_heads) {        \
                float score = dots[local_head] * attention_scale;                     \
                bool prior_sum_live = local_sum[local_head] > 0.0f;                   \
                bool maximum_unchanged = prior_sum_live && score <= local_max[local_head]; \
                next_max[local_head] = maximum_unchanged                              \
                    ? local_max[local_head]                                            \
                    : fmaxf(local_max[local_head], score);                            \
                old_scales[local_head] = maximum_unchanged                            \
                    ? 1.0f                                                            \
                    : (prior_sum_live                                                  \
                        ? lokai_policy_expf(                                           \
                            local_max[local_head] - next_max[local_head],              \
                            numeric_policy                                             \
                        )                                                             \
                        : 0.0f);                                                       \
                source_scales[local_head] = lokai_policy_expf(                        \
                    score - next_max[local_head],                                     \
                    numeric_policy                                                    \
                );                                                                    \
                next_sum[local_head] = local_sum[local_head] * old_scales[local_head] + \
                    source_scales[local_head];                                        \
            }                                                                         \
            old_scales[local_head] = __shfl_sync(0xffffffffU, old_scales[local_head], 0); \
            source_scales[local_head] = __shfl_sync(0xffffffffU, source_scales[local_head], 0); \
            next_max[local_head] = __shfl_sync(0xffffffffU, next_max[local_head], 0); \
            next_sum[local_head] = __shfl_sync(0xffffffffU, next_sum[local_head], 0); \
        }                                                                             \
        unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;         \
        _Pragma("unroll")                                                            \
        for (unsigned int item = 0U; item < 8U; ++item) {                             \
            unsigned long long dim = (unsigned long long)lane +                      \
                (unsigned long long)item * warp_width;                                \
            if (dim < head_dim) {                                                     \
                float source_value = v_cache[v_base + dim];                           \
                _Pragma("unroll")                                                    \
                for (unsigned int local_head = 0U; local_head < (GROUP_HEADS); ++local_head) { \
                    if ((unsigned long long)local_head < active_heads) {              \
                        outputs[local_head][item] = outputs[local_head][item] *         \
                            old_scales[local_head] + source_scales[local_head] * source_value; \
                    }                                                                 \
                }                                                                     \
            }                                                                         \
        }                                                                             \
        _Pragma("unroll")                                                            \
        for (unsigned int local_head = 0U; local_head < (GROUP_HEADS); ++local_head) { \
            local_max[local_head] = next_max[local_head];                             \
            local_sum[local_head] = next_sum[local_head];                             \
        }                                                                             \
    }                                                                                 \
                                                                                      \
    _Pragma("unroll")                                                                \
    for (unsigned int local_head = 0U; local_head < (GROUP_HEADS); ++local_head) {     \
        if ((unsigned long long)local_head < active_heads) {                          \
            _Pragma("unroll")                                                        \
            for (unsigned int item = 0U; item < 8U; ++item) {                         \
                unsigned long long dim = (unsigned long long)lane +                   \
                    (unsigned long long)item * warp_width;                            \
                if (dim < head_dim) {                                                 \
                    partial_output[((unsigned long long)local_head * warp_count + warp) * \
                        max_head_dim + dim] = outputs[local_head][item];               \
                }                                                                     \
            }                                                                         \
            if (lane == 0U) {                                                         \
                partial_max[local_head * warp_count + warp] = local_max[local_head];  \
                partial_sum[local_head * warp_count + warp] = local_sum[local_head];  \
            }                                                                         \
        }                                                                             \
    }                                                                                 \
    __syncthreads();                                                                  \
                                                                                      \
    if ((unsigned long long)tid < active_heads) {                                     \
        unsigned int local_head = tid;                                                \
        float global_max = -3.402823466e+38f;                                         \
        _Pragma("unroll")                                                            \
        for (unsigned int item = 0U; item < warp_count; ++item) {                     \
            unsigned long long partial = (unsigned long long)local_head * warp_count + item; \
            if (partial_sum[partial] > 0.0f) {                                        \
                global_max = fmaxf(global_max, partial_max[partial]);                 \
            }                                                                         \
        }                                                                             \
        float global_sum = 0.0f;                                                      \
        _Pragma("unroll")                                                            \
        for (unsigned int item = 0U; item < warp_count; ++item) {                     \
            unsigned long long partial = (unsigned long long)local_head * warp_count + item; \
            float factor = partial_sum[partial] > 0.0f                                \
                ? lokai_policy_expf(partial_max[partial] - global_max, numeric_policy) \
                : 0.0f;                                                               \
            partial_scale[partial] = factor;                                          \
            global_sum += partial_sum[partial] * factor;                              \
        }                                                                             \
        merged_sum[local_head] = global_sum;                                          \
    }                                                                                 \
    __syncthreads();                                                                  \
                                                                                      \
    unsigned long long total_output_values = active_heads * head_dim;                 \
    for (unsigned long long flat = tid; flat < total_output_values; flat += blockDim.x) { \
        unsigned long long local_head = flat / head_dim;                              \
        unsigned long long dim = flat % head_dim;                                     \
        float numerator = 0.0f;                                                       \
        _Pragma("unroll")                                                            \
        for (unsigned int item = 0U; item < warp_count; ++item) {                     \
            unsigned long long partial = local_head * warp_count + item;              \
            numerator += partial_output[partial * max_head_dim + dim] *               \
                partial_scale[partial];                                               \
        }                                                                             \
        float value = merged_sum[local_head] > 0.0f                                  \
            ? numerator / merged_sum[local_head]                                      \
            : 0.0f;                                                                   \
        unsigned long long head = kv_head * query_heads_per_kv +                      \
            group_head_start + local_head;                                            \
        unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;           \
        unsigned long long output_base = (row * heads + head) * head_dim;             \
        float gate = projected_q[q_base + head_dim + dim];                            \
        gate = fminf(60.0f, fmaxf(-60.0f, gate));                                     \
        float gate_exp = lokai_policy_expf(-gate, numeric_policy);                    \
        core[output_base + dim] = value * (1.0f / (1.0f + gate_exp));                 \
    }                                                                                 \
}

LOKAI_DEFINE_SEGMENTED_WARP24_KERNEL(
    lokai_qwen35_full_attention_rows_segmented_warp24_max_shortcut_f32,
    1ULL,
    24U
)

#undef LOKAI_DEFINE_SEGMENTED_WARP24_KERNEL
