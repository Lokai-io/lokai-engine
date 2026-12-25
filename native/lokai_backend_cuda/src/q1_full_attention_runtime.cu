// Q1 PB1 full attention. FP32 and BF16 caches have distinct entry points;
// query preparation, softmax, partial values and merging remain FP32.

extern "C" __global__ void lokai_q1_full_append_kv_f32(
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
    float eps
) {
    unsigned long long head = blockIdx.x;
    if (head >= kv_heads || threadIdx.x != 0U) return;
    unsigned long long source_base = head * head_dim;
    unsigned long long cache_base = (row * kv_heads + head) * head_dim;
    double sum = 0.0;
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        double value = (double)projected_k[source_base + dim];
        sum += value * value;
    }
    double inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        k_cache[cache_base + dim] = (float)(
            (double)projected_k[source_base + dim] * inv * (double)k_norm[dim]
        );
        v_cache[cache_base + dim] = projected_v[source_base + dim];
    }
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = 0ULL; dim < half; ++dim) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float inv_freq = 1.0f / powf(rope_theta, exponent);
        float angle = (float)row * inv_freq;
        float cos_value = cosf(angle);
        float sin_value = sinf(angle);
        float a = k_cache[cache_base + dim];
        float b = k_cache[cache_base + dim + half];
        k_cache[cache_base + dim] = a * cos_value - b * sin_value;
        k_cache[cache_base + dim + half] = b * cos_value + a * sin_value;
    }
}

// Preserve the source-order F64 norm reduction on lane zero, then distribute
// only independent normalization, cache publication, and RoPE pairs.
extern "C" __global__ void lokai_q1_full_append_kv_parallel_f32(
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
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long tid = threadIdx.x;
    if (head >= kv_heads) return;
    unsigned long long source_base = head * head_dim;
    unsigned long long cache_base = (row * kv_heads + head) * head_dim;
    __shared__ double shared_inv;
    if (tid == 0ULL) {
        double sum = 0.0;
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            double value = (double)projected_k[source_base + dim];
            sum += value * value;
        }
        shared_inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    }
    __syncthreads();
    if (tid < head_dim) {
        k_cache[cache_base + tid] = (float)(
            (double)projected_k[source_base + tid] * shared_inv * (double)k_norm[tid]
        );
        v_cache[cache_base + tid] = projected_v[source_base + tid];
    }
    __syncthreads();
    unsigned long long half = rope_dim / 2ULL;
    if (tid < half) {
        float exponent = (float)(2ULL * tid) / (float)rope_dim;
        float inv_freq = 1.0f / powf(rope_theta, exponent);
        float angle = (float)row * inv_freq;
        float cos_value = cosf(angle);
        float sin_value = sinf(angle);
        float a = k_cache[cache_base + tid];
        float b = k_cache[cache_base + tid + half];
        k_cache[cache_base + tid] = a * cos_value - b * sin_value;
        k_cache[cache_base + tid + half] = b * cos_value + a * sin_value;
    }
}

extern "C" __global__ void lokai_q1_full_attention_parallel_dot_f32(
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
    if (head >= heads || tid >= head_dim) return;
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
            if (tid < stride) dot_scratch[tid] += dot_scratch[tid + stride];
            __syncthreads();
        }
        if (tid == 0U) {
            float score = dot_scratch[0] * scale;
            weights[source] = score;
            if (score > max_score) max_score = score;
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

// Preserve the source-order F64 query norm reduction on lane zero, then
// distribute only independent normalization and RoPE pairs before the exact
// attention reduction begins.
extern "C" __global__ void lokai_q1_full_attention_parallel_query_dot_f32(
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
    if (head >= heads || tid >= head_dim) return;
    extern __shared__ float shared[];
    float* query = shared;
    float* dot_scratch = shared + head_dim;
    float* weights = dot_scratch + blockDim.x;
    unsigned long long q_base = head * 2ULL * head_dim;
    __shared__ double shared_inv;
    if (tid == 0U) {
        double sum = 0.0;
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            double value = (double)projected_q[q_base + dim];
            sum += value * value;
        }
        shared_inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    }
    __syncthreads();
    query[tid] = (float)(
        (double)projected_q[q_base + tid] * shared_inv * (double)q_norm[tid]
    );
    __syncthreads();
    unsigned long long half = rope_dim / 2ULL;
    if (tid < half) {
        unsigned long long position = rows - 1ULL;
        float exponent = (float)(2ULL * tid) / (float)rope_dim;
        float inv_freq = 1.0f / powf(rope_theta, exponent);
        float angle = (float)position * inv_freq;
        float cos_value = cosf(angle);
        float sin_value = sinf(angle);
        float a = query[tid];
        float b = query[tid + half];
        query[tid] = a * cos_value - b * sin_value;
        query[tid + half] = b * cos_value + a * sin_value;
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
            if (tid < stride) dot_scratch[tid] += dot_scratch[tid + stride];
            __syncthreads();
        }
        if (tid == 0U) {
            float score = dot_scratch[0] * scale;
            weights[source] = score;
            if (score > max_score) max_score = score;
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

// Decode source-split candidate. Query preparation remains a separate launch
// so normalization and RoPE are computed once per head rather than once per
// context chunk. The lane-zero F64 norm reduction preserves the established
// Q1 query preparation order while the expensive source traversal becomes
// parallel work below.
extern "C" __global__ void lokai_q1_full_prepare_split_query_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ q_norm,
    float* __restrict__ prepared_q,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long tid = threadIdx.x;
    if (head >= heads || tid >= head_dim) return;
    unsigned long long source_base = head * 2ULL * head_dim;
    unsigned long long output_base = head * head_dim;
    __shared__ double shared_inv;
    if (tid == 0ULL) {
        double sum = 0.0;
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            double value = (double)projected_q[source_base + dim];
            sum += value * value;
        }
        shared_inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    }
    __syncthreads();
    prepared_q[output_base + tid] = (float)(
        (double)projected_q[source_base + tid]
            * shared_inv
            * (double)q_norm[tid]
    );
    __syncthreads();
    unsigned long long half = rope_dim / 2ULL;
    if (tid < half) {
        unsigned long long position = rows - 1ULL;
        float exponent = (float)(2ULL * tid) / (float)rope_dim;
        float inv_freq = 1.0f / powf(rope_theta, exponent);
        float angle = (float)position * inv_freq;
        float cosine = cosf(angle);
        float sine = sinf(angle);
        float first = prepared_q[output_base + tid];
        float second = prepared_q[output_base + tid + half];
        prepared_q[output_base + tid] = first * cosine - second * sine;
        prepared_q[output_base + tid + half] = second * cosine + first * sine;
    }
}

__device__ __forceinline__ float read_cache(float x) { return x; }
__device__ __forceinline__ float read_cache(unsigned short x) {
    return __uint_as_float((unsigned int)x << 16);
}
__device__ __forceinline__ unsigned short pack_kv(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
    return (unsigned short)((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}

// Keep the reference reduction and RoPE order; round once after rotation.
// One CTA per (KV head, row), including one-row decode appends.
// Q8 history is a separate append-only allocation. A page stores four
// 128 x 256 signed-byte tiles followed by one float scale per column.
constexpr unsigned q1_ring_rows = 16384;
#if LOKAI_Q1_CHUNK_SOFTMAX && LOKAI_Q1_STRIPED_KV && LOKAI_Q1_GROUP == 6 && LOKAI_Q1_CACHE_QUERY && __CUDA_ARCH__ >= 800
#define LOKAI_Q1_ARCHIVE_MMA 1
__device__ __forceinline__ unsigned q8_page_offset(unsigned row) {
    return q1_ring_rows * 2048 + (row / 128) * 135168;
}
__device__ __forceinline__ unsigned mma_pos(unsigned major, unsigned k, unsigned M) {
    unsigned tile = major >> 4, g = major & 7, s = k & 3;
    unsigned x = (k >> 3), q = ((major >> 3) & 1) + ((k >> 2) & 1) * 2;
    return ((tile * M + x) * 32 + g * 4 + s) * 4 + q;
}
__device__ __forceinline__ unsigned page_byte(unsigned plane, unsigned row, unsigned col) {
    // Lane-major MMA fragments. Keys contract columns, values contract rows.
    if (plane) return 4 * mma_pos(col, row % 32, 4) + row / 32;
    unsigned x = (col % 32) * 8 + col / 32;
    return 4 * mma_pos(row, x / 4, 8) + x % 4;
}
__device__ __forceinline__ void page_dot(int* a, uint4 v, unsigned x, unsigned y) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
                 : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(x), "r"(y));
}
__device__ __forceinline__ uint4 signed_page(uint4 v) {
    return make_uint4(v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u);
}
// Keep three base-254 residual digits of each query and probability.
// The hardware dot products are int8; accumulation and normalization
// across pages stay in FP32.
template <int D> __device__ __forceinline__ float recover_digits(int (&acc)[D][4], unsigned i) {
    float x = float(acc[D - 1][i]);
#pragma unroll
    for (int d = D - 2; d >= 0; --d)
        x = __fmaf_rn(x, 1.f / 254.f, float(acc[d][i]));
    return x;
}
__device__ __forceinline__ int pack_digit(float& a) {
    int k = __float2int_rn(a);
    a = (a - k) * 254.f;
    return k & 255;
}
#endif

extern "C" __global__ void lokai_q1_full_append_kv_rows_bf16(
    const float* projected_k, const float* projected_v, const float* k_norm,
    unsigned short* k_cache, unsigned short* v_cache,
    unsigned long long rows_before, unsigned long long batch, unsigned long long kv_heads,
    unsigned long long head_dim, unsigned long long rope_dim, float rope_theta, float eps, unsigned int ring
) {
    const unsigned int t = threadIdx.x;
    const unsigned long long row = rows_before + blockIdx.y;
    const unsigned long long src = (blockIdx.y * kv_heads + blockIdx.x) * head_dim;
    const unsigned long long slot = ring ? row % q1_ring_rows : row;
    const unsigned long long dst = (slot * kv_heads + blockIdx.x) * head_dim;
    __shared__ double inv;
    __shared__ float key[256];
    if (!t) {
        double sum = 0.0;
        for (unsigned int i = 0; i < 256; ++i) {
            double v = (double)projected_k[src + i];
            sum += v * v;
        }
        inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    }
    __syncthreads();
    float normalized = (float)((double)projected_k[src + t] * inv * (double)k_norm[t]);
    key[t] = normalized;
    v_cache[dst + t] = pack_kv(projected_v[src + t]);
    __syncthreads();
    const unsigned int half = rope_dim / 2;
    if (t < half) {
        const float angle = (float)row * (1.0f / powf(rope_theta, (float)(2*t) / (float)rope_dim));
        const float c = cosf(angle), s = sinf(angle);
        const float a = key[t], b = key[t + half];
        k_cache[dst + t] = pack_kv(a*c - b*s);
        k_cache[dst + t + half] = pack_kv(b*c + a*s);
    } else if (t >= rope_dim) {
        k_cache[dst + t] = pack_kv(normalized);
    }
}

// Decode only. One block per head; Q and KV are independent until the
// following attention launch. Keep the reference's serial FP64 sum order
// while coalescing source reads and forming all the squares in parallel.
extern "C" __global__ void lokai_q1_prepare_qkv_decode_bf16(
    const float* __restrict__ projected_q, const float* __restrict__ q_norm,
    float* __restrict__ prepared_q,
    unsigned long long rows, unsigned long long heads, unsigned long long head_dim,
    unsigned long long rope_dim, float rope_theta, float eps,
    const float* projected_k, const float* projected_v, const float* k_norm,
    unsigned short* k_cache, unsigned short* v_cache, unsigned long long kv_heads, unsigned int ring
) {
    if (head_dim != 256 || blockDim.x != 256 || !rows || blockIdx.x >= heads + kv_heads) return;
    const unsigned int t = threadIdx.x;
    const bool kv = blockIdx.x >= heads;
    const unsigned int head = kv ? blockIdx.x - (unsigned int)heads : blockIdx.x;
    const unsigned long long pos = rows - 1;
    const unsigned long long slot = ring ? pos % q1_ring_rows : pos;
    const unsigned long long dst = kv ? (slot * kv_heads + head) * 256 : head * 256;
    const float raw = kv ? projected_k[head * 256 + t] : projected_q[head * 512 + t];
    const float factor = kv ? k_norm[t] : q_norm[t];
    __shared__ double squares[256], inv;
    __shared__ float normalized[256];
    squares[t] = (double)raw * (double)raw;
    if (kv) v_cache[dst + t] = pack_kv(projected_v[head * 256 + t]);
    __syncthreads();
    if (!t) {
        double sum = 0.0;
        #pragma unroll 16
        for (int i = 0; i < 256; ++i) sum += squares[i];
        inv = 1.0 / sqrt(sum / 256.0 + (double)eps);
    }
    __syncthreads();
    const float x = (float)((double)raw * inv * (double)factor);
    normalized[t] = x;
    __syncthreads();
    if (t < rope_dim / 2) {
        const unsigned int half = (unsigned int)rope_dim / 2;
        const float angle = (float)pos * (1.0f / powf(rope_theta, (float)(2*t) / (float)rope_dim));
        const float c = cosf(angle), s = sinf(angle);
        const float y = normalized[t + half];
        const float a = x*c - y*s, b = y*c + x*s;
        if (kv) {
            k_cache[dst+t] = pack_kv(a);
            k_cache[dst+t+half] = pack_kv(b);
        } else {
            prepared_q[dst+t] = a;
            prepared_q[dst+t+half] = b;
        }
    } else if (t >= rope_dim) {
        if (kv) k_cache[dst+t] = pack_kv(x);
        else prepared_q[dst+t] = x;
    }
}

template<typename TCache, bool Paired = false, bool Paged = false>
__device__ __forceinline__ void split_attention(
    const float* __restrict__ prepared_q,
    const TCache* __restrict__ k_cache,
    const TCache* __restrict__ v_cache,
    float* __restrict__ partial_values,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long chunks,
    unsigned long long source_chunk_rows, unsigned int sealed = 0
) {
// One CTA per (group of adjacent query heads, source chunk). Each warp
// computes one key against all queries sharing its KV head, then the CTA
// streams each value once. Preserve the original dot and source sum order.
#if LOKAI_Q1_GROUP > 0
    constexpr unsigned int G = LOKAI_Q1_GROUP;
    constexpr unsigned int T = 32;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31;
#if LOKAI_Q1_STRIPED_KV && LOKAI_Q1_GROUP == 6 && LOKAI_Q1_CHUNK_SOFTMAX
    // Neighboring CTAs consume all four KV heads of each row range.
    // Partial writes keep the head-major layout required by merge.
    const unsigned int first_head = (blockIdx.x % 4) * G;
    const unsigned int chunk = blockIdx.x / 4;
#else
    const unsigned int first_head = (blockIdx.x / chunks) * G;
    const unsigned int chunk = blockIdx.x % chunks;
#endif
    const unsigned int kv_head = first_head / 6;
    const unsigned int begin = chunk * source_chunk_rows;
    const unsigned int end = min((unsigned int)rows, begin + (unsigned int)source_chunk_rows);
#if LOKAI_Q1_CHUNK_SOFTMAX
    // For one shared KV head, normalize the complete source chunk once.
    // The launch validates that a chunk fits four sources per warp lane.
    __shared__ float scores[G][128];
#else
    __shared__ float scores[G][T], weights[G][T], factors[G][T];
#endif
    const float scale = rsqrtf(256.0f);
#if LOKAI_Q1_CACHE_QUERY
    float query[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            query[g][j] = prepared_q[(first_head + g) * 256 + lane + 32*j];
    }
#endif
    float output[G] = {};
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
#if LOKAI_Q1_CHUNK_SOFTMAX
    {
        const unsigned int start = begin;
        const unsigned int count = end - begin;
#else
    for (unsigned int start = begin; start < end; start += T) {
        const unsigned int count = min(T, end - start);
#endif
#if LOKAI_Q1_ARCHIVE_MMA
        if (Paged && begin < sealed) {
            constexpr int D = 3;
            const unsigned offset = q8_page_offset(begin);
            const unsigned char* page = reinterpret_cast<const unsigned char*>(k_cache) + offset;
            const unsigned char* key_bytes = page + kv_head * 32768;
            const float* ks = reinterpret_cast<const float*>(page + 131072) + kv_head * 256;
            __shared__ unsigned qreg[6][D][64];
            __shared__ float gains[6];
            for (unsigned h = warp; h < 6; h += 4) {
                float qq[8];
#pragma unroll
                for (int j = 0; j < 8; j++)
                    qq[j] = prepared_q[(first_head + h) * 256 + lane + 32 * j] * ks[lane + 32 * j];
                float mx = 0.f;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    mx = fmaxf(mx, fabsf(qq[j]));
#pragma unroll
                for (int j = 16; j; j >>= 1)
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, j));
                float div = mx > 0.f ? __fdividef(127.f, mx) : 0.f;
                if (!lane) gains[h] = mx * (1.f / (127.f * 16));
#pragma unroll
                for (unsigned w = 0; w < 2; w++) {
                    unsigned word[D] = {};
#pragma unroll
                    for (unsigned j = 0; j < 4; j++) {
                        float x = qq[4 * w + j] * div;
#pragma unroll
                        for (int d = 0; d < D; d++)
                            word[d] |= unsigned(pack_digit(x)) << (8 * j);
                    }
#pragma unroll
                    for (int d = 0; d < D; d++)
                        qreg[h][d][lane * 2 + w] = word[d];
                }
            }
            __syncthreads();
            const unsigned g = lane / 4, s = lane % 4;
#pragma unroll
            for (unsigned t = warp; t < 8; t += 4) {
                int acc[D][4] = {};
#pragma unroll 4
                for (unsigned i = 0; i < 8; i++) {
                    uint4 p =
                        signed_page(reinterpret_cast<const uint4*>(key_bytes)[(t * 8 + i) * 32 + lane]);
#pragma unroll
                    for (int d = 0; d < D; d++) {
                        unsigned* q = &qreg[g % 6][d][i * 8 + s];
                        page_dot(acc[d], p, q[0], q[4]);
                    }
                }
                if (s < 3) {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        unsigned dim = t * 16 + g + (j / 2) * 8;
                        scores[2 * s + j % 2][dim] = recover_digits(acc, j) * gains[2 * s + j % 2];
                    }
                }
            }
        } else
#endif
        for (unsigned int i = warp; i < count; i += (Paired ? 4U : 8U)) {
            const unsigned int row = Paged ? (start + i) % q1_ring_rows : start + i;
            const unsigned int key = (row * 4 + kv_head) * 256 + lane;
            float k[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = read_cache(k_cache[key + 32*j]);
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float dots[8];
#if LOKAI_Q1_CACHE_QUERY
                #pragma unroll
                for (int j = 0; j < 8; ++j) dots[j] = k[j] * query[g][j];
#else
                const unsigned int q = (first_head + g) * 256 + lane;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dots[j] = k[j] * prepared_q[q + 32*j];
#endif
                #pragma unroll
                for (int j = 0; j < 4; ++j) dots[j] += dots[j + 4];
                dots[0] += dots[2];
                dots[1] += dots[3];
                float dot = dots[0] + dots[1];
                #pragma unroll
                for (int j = 16; j; j >>= 1)
                    dot += __shfl_down_sync(0xffffffff, dot, j);
                if (!lane) scores[g][i] = dot * scale;
            }
        }
#if LOKAI_Q1_CHUNK_SOFTMAX
        __syncthreads();
        for (unsigned int h = warp; h < G; h += (Paired ? 4U : 8U)) {
            running_max = -3.402823466e+38f;
            running_sum = 0.0f;
            float score[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned int i = j * 32u + lane;
                score[j] = i < count ? scores[h][i] : -3.402823466e+38f;
                running_max = fmaxf(running_max, score[j]);
            }
            #pragma unroll
            for (int j = 16; j; j >>= 1)
                running_max = fmaxf(running_max, __shfl_xor_sync(0xffffffff, running_max, j));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float w = expf(score[j] - running_max);
                running_sum += w;
                scores[h][j * 32u + lane] = w;
            }
            #pragma unroll
            for (int j = 16; j; j >>= 1)
                running_sum += __shfl_down_sync(0xffffffff, running_sum, j);
            if (Paired && !lane) {
                const unsigned int ix = (first_head + h) * chunks + chunk;
                partial_max[ix] = running_max;
                partial_sum[ix] = running_sum;
            }
        }
        __syncthreads();
#if LOKAI_Q1_ARCHIVE_MMA
        if (Paged && begin < sealed) {
            constexpr int D = 3;
            const unsigned offset = q8_page_offset(begin);
            const unsigned char* page = reinterpret_cast<const unsigned char*>(v_cache) + offset;
            const unsigned char* val_bytes = page + kv_head * 32768;
            const float* vs = reinterpret_cast<const float*>(page + 131072) + kv_head * 256;
            __shared__ unsigned digits[6][D][32];
            for (unsigned g = warp; g < 6; g += 4) {
                unsigned pack[D] = {};
#pragma unroll
                for (unsigned j = 0; j < 4; j++) {
                    float a = scores[g][j * 32 + lane] * 127.f;
#pragma unroll
                    for (unsigned d = 0; d < D; d++)
                        pack[d] |= unsigned(pack_digit(a)) << (j * 8);
                }
#pragma unroll
                for (unsigned d = 0; d < D; d++)
                    digits[g][d][lane] = pack[d];
            }
            __syncthreads();
            const uint4* vp = reinterpret_cast<const uint4*>(val_bytes);
            const unsigned g = lane / 4, s = lane % 4;
            __shared__ float partial[6][256];
#pragma unroll 1
            for (unsigned t = warp; t < 16; t += 4) {
                int acc[D][4] = {};
#pragma unroll
                for (unsigned k = 0; k < 4; k++) {
                    uint4 pack = signed_page(vp[(t * 4 + k) * 32 + lane]);
#pragma unroll
                    for (unsigned d = 0; d < D; d++) {
                        unsigned* p = &digits[g % 6][d][k * 8 + s];
                        page_dot(acc[d], pack, p[0], p[4]);
                    }
                }
                if (s < 3) {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        unsigned dim = t * 16 + g + (j / 2) * 8;
                        partial[2 * s + j % 2][dim] = recover_digits(acc, j) * vs[dim] * (1.f / 127.f);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (unsigned h = 0; h < 6; h++)
                reinterpret_cast<float2*>(
                    partial_values)[((first_head + h) * chunks + chunk) * 128 + tid] =
                    reinterpret_cast<float2*>(&partial[h][0])[tid];
            return;
        }
#endif
        if (Paired) {
            // Two adjacent BF16 columns per lane. The cache layout and FP32
            // accumulation order are identical to the 256-thread path.
            float2 sums[G] = {};
            const unsigned int* values = reinterpret_cast<const unsigned int*>(v_cache);
            #pragma unroll 8
            for (unsigned int i = 0; i < count; ++i) {
                const unsigned int row = Paged ? (start + i) % q1_ring_rows : start + i;
                const unsigned int pair = values[(row * 4 + kv_head) * 128 + tid];
                const float x = __uint_as_float(pair << 16);
                const float y = __uint_as_float(pair & 0xffff0000U);
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    sums[g].x += scores[g][i] * x;
                    sums[g].y += scores[g][i] * y;
                }
            }
            #pragma unroll
            for (int g = 0; g < G; ++g)
                reinterpret_cast<float2*>(partial_values)[((first_head + g) * chunks + chunk) * 128 + tid] = sums[g];
            return;
        }
#if LOKAI_Q1_STRIPED_KV
        #pragma unroll 32
#else
        #pragma unroll 8
#endif
        for (unsigned int i = 0; i < count; ++i) {
            const float value = read_cache(v_cache[((start + i) * 4 + kv_head) * 256 + tid]);
            #pragma unroll
            for (int g = 0; g < G; ++g)
                output[g] += scores[g][i] * value;
        }
#else
        __syncthreads();
        if (warp < G) {
            // Prefix maxima are associative. All lanes produce their online
            // softmax scales concurrently; the sum still follows source order.
            float x = lane < count ? scores[warp][lane] : -3.402823466e+38f;
            float high = fmaxf(x, running_max);
            #pragma unroll
            for (int j = 1; j < 32; j <<= 1)
                high = fmaxf(high, __shfl_up_sync(0xffffffff, high, j));
            float prior = __shfl_up_sync(0xffffffff, high, 1);
            if (!lane) prior = running_max;
            factors[warp][lane] = (start == begin && !lane) ? 0.f : expf(prior - high);
            weights[warp][lane] = expf(x - high);
            running_max = __shfl_sync(0xffffffff, high, 31);
        }
        __syncthreads();
        #pragma unroll 4
        for (unsigned int i = 0; i < count; ++i) {
            const float value = read_cache(v_cache[((start + i) * 4 + kv_head) * 256 + tid]);
            #pragma unroll
            for (int g = 0; g < G; ++g)
                output[g] = output[g] * factors[g][i] + weights[g][i] * value;
        }
        if (warp < G && !lane) {
            #pragma unroll 4
            for (unsigned int i = 0; i < count; ++i)
                running_sum = running_sum * factors[warp][i] + weights[warp][i];
        }
        __syncthreads();
#endif
    }
    #pragma unroll
    for (int g = 0; g < G; ++g)
        partial_values[((first_head + g) * chunks + chunk) * 256 + tid] = output[g];
    if (!lane && warp < G) {
        const unsigned int out = (first_head + warp) * chunks + chunk;
        partial_max[out] = running_max;
        partial_sum[out] = running_sum;
    }
#else
    constexpr unsigned int tile_sources = 64U;
    unsigned long long head = blockIdx.x / chunks;
    unsigned long long chunk = blockIdx.x % chunks;
    unsigned int thread = threadIdx.x;
    if (head >= heads || thread >= head_dim) return;

    extern __shared__ float shared[];
    float* scores = shared;
    float* previous_scales = scores + tile_sources;
    float* weights = previous_scales + tile_sources;
    unsigned long long source_begin = chunk * source_chunk_rows;
    unsigned long long source_end = min(rows, source_begin + source_chunk_rows);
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
    unsigned long long query_base = head * head_dim;
    float accumulator = 0.0f;
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float scale = rsqrtf((float)head_dim);

    for (unsigned long long start = source_begin; start < source_end; start += tile_sources) {
        unsigned int count = (unsigned int)min(
            (unsigned long long)tile_sources,
            source_end - start
        );
        for (unsigned int source = warp; source < count; source += warps) {
            unsigned long long key_base =
                ((start + source) * kv_heads + kv_head) * head_dim;
            float products[8];
            for (unsigned int segment = 0U; segment < segments; ++segment) {
                unsigned int dim = lane + segment * 32U;
                products[segment] = prepared_q[query_base + dim]
                    * read_cache(k_cache[key_base + dim]);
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
                float previous_scale = running_sum > 0.0f
                    ? expf(running_max - next_max)
                    : 0.0f;
                float weight = expf(scores[source] - next_max);
                running_sum = running_sum * previous_scale + weight;
                running_max = next_max;
                previous_scales[source] = previous_scale;
                weights[source] = weight;
            }
        }
        __syncthreads();
        for (unsigned int source = 0U; source < count; ++source) {
            unsigned long long value_base =
                ((start + source) * kv_heads + kv_head) * head_dim;
            accumulator = accumulator * previous_scales[source]
                + weights[source] * read_cache(v_cache[value_base + thread]);
        }
        __syncthreads();
    }

    partial_values[partial_base + thread] = accumulator;
    if (thread == 0U) {
        partial_max[partial_index] = running_max;
        partial_sum[partial_index] = running_sum;
    }
#endif
}

extern "C" __global__ void lokai_q1_full_attention_source_split_f32(
    const float* __restrict__ prepared_q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ partial_values,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long chunks,
    unsigned long long source_chunk_rows
) {
    split_attention(prepared_q, k_cache, v_cache, partial_values, partial_max, partial_sum,
                    rows, heads, kv_heads, head_dim, chunks, source_chunk_rows);
}

extern "C" __global__ void lokai_q1_full_attention_source_split_bf16(
    const float* __restrict__ prepared_q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    float* __restrict__ partial_values,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long chunks,
    unsigned long long source_chunk_rows
) {
    split_attention(prepared_q, k_cache, v_cache, partial_values, partial_max, partial_sum,
                    rows, heads, kv_heads, head_dim, chunks, source_chunk_rows);
}

#if LOKAI_Q1_CHUNK_SOFTMAX && LOKAI_Q1_STRIPED_KV && LOKAI_Q1_GROUP == 6
extern "C" __global__ void lokai_q1_full_attention_source_split_pair_bf16(
    const float* __restrict__ prepared_q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    float* __restrict__ partial_values,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long chunks,
    unsigned long long source_chunk_rows
) {
    split_attention<unsigned short, true>(prepared_q, k_cache, v_cache, partial_values,
        partial_max, partial_sum, rows, heads, kv_heads, head_dim, chunks, source_chunk_rows);
}
#endif

#if LOKAI_Q1_ARCHIVE_MMA
// With a null destination, seal complete pages from the ring beginning
// at offset. Otherwise expand one segment into scratch; offset is the
// sealed length within that segment, and first its absolute row.
extern "C" __global__ void lokai_q1_history_pages(unsigned short* keys, unsigned short* values,
                                                  unsigned int offset, unsigned int first,
                                                  unsigned char* scratch, unsigned int rows) {
    const unsigned plane = blockIdx.x & 1;
    const unsigned page = blockIdx.x >> 3;
    const unsigned head = (blockIdx.x >> 1) & 3;
    const unsigned col = threadIdx.x;
    unsigned short* buf = plane ? values : keys;
    if (scratch) {
        // Materialize only one layer for prompt attention. Never rewrite
        // committed bytes; copy the partial BF16 tail at its true length.
        const unsigned base = page * 128;
        unsigned short* dst = reinterpret_cast<unsigned short*>(scratch) +
                              (plane * rows + base) * 1024 + head * 256 + col;
        if (base < offset) {
            const unsigned short* src = buf + q8_page_offset(first + base) / 2;
            const float scale = reinterpret_cast<const float*>(src + 65536)[head * 256 + col];
            const unsigned char* qp = reinterpret_cast<const unsigned char*>(src) + head * 32768;
#pragma unroll 8
            for (unsigned i = 0; i < 128; ++i)
                dst[1024 * i] = pack_kv((int(qp[page_byte(plane, i, col)]) - 128) * scale);
        } else {
            const unsigned short* src = buf + ((first + base) % q1_ring_rows) * 1024;
#pragma unroll 8
            for (unsigned i = 0; i < min(128U, rows - base); ++i)
                dst[1024 * i] = src[1024 * i + head * 256 + col];
        }
        return;
    }
    unsigned short* whole = buf + ((page * 128 + offset) % q1_ring_rows) * 1024;
    unsigned short* bf = whole + head * 256 + col;
    unsigned char* tmp = reinterpret_cast<unsigned char*>(buf) + q8_page_offset(page * 128 + offset);
    unsigned char* packed = tmp + head * 32768;
    float* ss = reinterpret_cast<float*>(tmp + 131072) + head * 256 + col;
    float m = 0.f;
#pragma unroll 8
    for (unsigned i = 0; i < 128; ++i)
        m = fmaxf(m, fabsf(read_cache(bf[1024 * i])));
    const float scale = m * (1.f / 127.f);
    *ss = scale;
#pragma unroll 8
    for (unsigned i = 0; i < 128; ++i) {
        float x = read_cache(bf[1024 * i]);
        int q = scale ? __float2int_rn(x / scale) : 0;
        packed[page_byte(plane, i, col)] = 128 + max(-127, min(127, q));
    }
}

extern "C" __global__ void
lokai_q1_history_split(const float* __restrict__ prepared_q, const unsigned short* __restrict__ k_cache,
                       const unsigned short* __restrict__ v_cache, float* __restrict__ partial_values,
                       float* __restrict__ partial_max, float* __restrict__ partial_sum,
                       unsigned long long rows, unsigned long long heads, unsigned long long kv_heads,
                       unsigned long long head_dim, unsigned long long chunks,
                       unsigned long long source_chunk_rows, unsigned int sealed) {
    split_attention<unsigned short, true, true>(prepared_q, k_cache, v_cache, partial_values,
                                                partial_max, partial_sum, rows, heads, kv_heads,
                                                head_dim, chunks, source_chunk_rows, sealed);
}
#endif

extern "C" __global__ void lokai_q1_full_attention_source_split_merge_f32(
    const float* __restrict__ projected_q,
    const float* __restrict__ partial_values,
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sum,
    float* __restrict__ core,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned long long chunks
) {
#if LOKAI_Q1_WARP_MERGE
    // One warp per 32 output columns. Compute 32 online-softmax scales
    // together; apply the scales and weighted partials in source order.
    const unsigned int head = blockIdx.x / 8;
    const unsigned int lane = threadIdx.x;
    const unsigned int thread = (blockIdx.x % 8) * 32 + lane;
    if (head >= heads) return;
    float running_max = -3.402823466e+38f;
    float accumulator = 0.0f;
    float running_sum = 0.0f;
    for (unsigned int start = 0; start < chunks; start += 32) {
        unsigned int n = min((unsigned int)chunks - start, 32U);
        unsigned int p = head * chunks + start;
        // Issue the column loads before the dependent prefix scan. A fixed
        // tile stays in registers; the tail reads only its valid partials.
        float tile[32];
        #pragma unroll
        for (unsigned int i = 0; i < 32; ++i)
            tile[i] = n == 32U ? partial_values[(p+i)*256 + thread] : 0.f;
        float x = lane < n ? partial_max[p + lane] : -3.402823466e+38f;
        float sum = lane < n ? partial_sum[p + lane] : 0.f;
        float high = fmaxf(x, running_max);
        #pragma unroll
        for (int j = 1; j < 32; j <<= 1)
            high = fmaxf(high, __shfl_up_sync(0xffffffff, high, j));
        float prev = __shfl_up_sync(0xffffffff, high, 1);
        if (!lane) prev = running_max;
        float prior = (!start && !lane) ? 0.f : expf(prev - high);
        float gain = expf(x - high);
        running_max = __shfl_sync(0xffffffff, high, 31);
        const float weighted_sum = sum * gain;
        if (n == 32U) {
            #pragma unroll
            for (unsigned int i = 0; i < 32; ++i) {
                float scale = __shfl_sync(0xffffffff, prior, i);
                float weight = __shfl_sync(0xffffffff, gain, i);
                float partial = __shfl_sync(0xffffffff, weighted_sum, i);
                accumulator = accumulator * scale + tile[i] * weight;
                running_sum = running_sum * scale + partial;
            }
        } else {
            #pragma unroll 8
            for (unsigned int i = 0; i < n; ++i) {
                float scale = __shfl_sync(0xffffffff, prior, i);
                float weight = __shfl_sync(0xffffffff, gain, i);
                float partial = __shfl_sync(0xffffffff, weighted_sum, i);
                accumulator = accumulator * scale + partial_values[(p+i)*256 + thread] * weight;
                running_sum = running_sum * scale + partial;
            }
        }
    }
    float normalization = running_sum;
#else
    unsigned long long head = blockIdx.x;
    unsigned int thread = threadIdx.x;
    if (head >= heads || thread >= head_dim) return;
#if LOKAI_Q1_REGISTER_MERGE
    // The recurrence is shared by all dimensions. Recompute two scalar
    // exponentials per lane instead of synchronizing twice per chunk.
    float running_max = -3.402823466e+38f;
    float running_sum = 0.0f;
    float accumulator = 0.0f;
    #pragma unroll 4
    for (unsigned int chunk = 0; chunk < chunks; ++chunk) {
        unsigned int p = head * chunks + chunk;
        float x = partial_max[p];
        float high = fmaxf(running_max, x);
        float prior = running_sum > 0.0f ? expf(running_max - high) : 0.0f;
        float gain = expf(x - high);
        running_sum = running_sum * prior + partial_sum[p] * gain;
        accumulator = accumulator * prior + partial_values[p * 256 + thread] * gain;
        running_max = high;
    }
    float normalization = running_sum;
#else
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
        accumulator = accumulator * merge[0]
            + partial_values[partial_base + thread] * merge[1];
        __syncthreads();
    }
    float normalization = merge[2];
#endif
#endif
    unsigned long long q_base = head * 2ULL * head_dim;
    float gate = projected_q[q_base + head_dim + thread];
    gate = fminf(60.0f, fmaxf(-60.0f, gate));
    core[head * head_dim + thread] =
        (accumulator / normalization) * (1.0f / (1.0f + expf(-gate)));
}

// Block-major prompt prefill appends every projected K/V row in source order.
// Each (row, head) owner preserves the PB1 scalar normalization and RoPE math.
extern "C" __global__ void lokai_q1_full_append_kv_rows_f32(
    const float* projected_k,
    const float* projected_v,
    const float* k_norm,
    float* k_cache,
    float* v_cache,
    unsigned long long rows_before,
    unsigned long long batch,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long batch_row = blockIdx.y;
    if (head >= kv_heads || batch_row >= batch || threadIdx.x != 0U) return;
    unsigned long long row = rows_before + batch_row;
    unsigned long long source_base =
        (batch_row * kv_heads + head) * head_dim;
    unsigned long long cache_base = (row * kv_heads + head) * head_dim;
    double sum = 0.0;
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        double value = (double)projected_k[source_base + dim];
        sum += value * value;
    }
    double inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        k_cache[cache_base + dim] = (float)(
            (double)projected_k[source_base + dim] * inv * (double)k_norm[dim]
        );
        v_cache[cache_base + dim] = projected_v[source_base + dim];
    }
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = 0ULL; dim < half; ++dim) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float inv_freq = 1.0f / powf(rope_theta, exponent);
        float angle = (float)row * inv_freq;
        float cos_value = cosf(angle);
        float sin_value = sinf(angle);
        float a = k_cache[cache_base + dim];
        float b = k_cache[cache_base + dim + half];
        k_cache[cache_base + dim] = a * cos_value - b * sin_value;
        k_cache[cache_base + dim + half] = b * cos_value + a * sin_value;
    }
}

// Every (prompt row, query head) computes the same source-order causal PB1
// attention as the sequential path after the batch K/V append has completed.
extern "C" __global__ void lokai_q1_full_attention_parallel_dot_rows_f32(
    const float* projected_q,
    const float* q_norm,
    const float* k_cache,
    const float* v_cache,
    float* core,
    unsigned long long rows_before,
    unsigned long long batch,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long batch_row = blockIdx.y;
    unsigned long long tid = threadIdx.x;
    if (head >= heads || batch_row >= batch || tid >= head_dim) return;
    unsigned long long position = rows_before + batch_row;
    unsigned long long rows = position + 1ULL;
    extern __shared__ float shared[];
    float* query = shared;
    float* dot_scratch = shared + head_dim;
    float* weights = dot_scratch + blockDim.x;
    unsigned long long query_row_stride = 2ULL * heads * head_dim;
    unsigned long long q_base =
        batch_row * query_row_stride + head * 2ULL * head_dim;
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
            if (tid < stride) dot_scratch[tid] += dot_scratch[tid + stride];
            __syncthreads();
        }
        if (tid == 0U) {
            float score = dot_scratch[0] * scale;
            weights[source] = score;
            if (score > max_score) max_score = score;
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

    unsigned long long output_base =
        (batch_row * heads + head) * head_dim;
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

// Graph-stable variants read the token row from one device-owned scalar. The
// scalar is shared by all full-attention blocks and advanced only after the
// complete 64-block body has executed.
extern "C" __global__ void lokai_q1_full_append_kv_device_row_f32(
    const float* projected_k,
    const float* projected_v,
    const float* k_norm,
    float* k_cache,
    float* v_cache,
    const unsigned long long* row_device,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long head = blockIdx.x;
    if (head >= kv_heads || threadIdx.x != 0U) return;
    unsigned long long row = *row_device;
    unsigned long long source_base = head * head_dim;
    unsigned long long cache_base = (row * kv_heads + head) * head_dim;
    double sum = 0.0;
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        double value = (double)projected_k[source_base + dim];
        sum += value * value;
    }
    double inv = 1.0 / sqrt(sum / (double)head_dim + (double)eps);
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        k_cache[cache_base + dim] = (float)(
            (double)projected_k[source_base + dim] * inv * (double)k_norm[dim]
        );
        v_cache[cache_base + dim] = projected_v[source_base + dim];
    }
    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = 0ULL; dim < half; ++dim) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float inv_freq = 1.0f / powf(rope_theta, exponent);
        float angle = (float)row * inv_freq;
        float cos_value = cosf(angle);
        float sin_value = sinf(angle);
        float a = k_cache[cache_base + dim];
        float b = k_cache[cache_base + dim + half];
        k_cache[cache_base + dim] = a * cos_value - b * sin_value;
        k_cache[cache_base + dim + half] = b * cos_value + a * sin_value;
    }
}

extern "C" __global__ void lokai_q1_full_attention_parallel_dot_device_rows_f32(
    const float* projected_q,
    const float* q_norm,
    const float* k_cache,
    const float* v_cache,
    float* core,
    const unsigned long long* row_device,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float eps
) {
    unsigned long long rows = *row_device + 1ULL;
    unsigned long long head = blockIdx.x;
    unsigned long long tid = threadIdx.x;
    if (head >= heads || tid >= head_dim) return;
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
            if (tid < stride) dot_scratch[tid] += dot_scratch[tid + stride];
            __syncthreads();
        }
        if (tid == 0U) {
            float score = dot_scratch[0] * scale;
            weights[source] = score;
            if (score > max_score) max_score = score;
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

extern "C" __global__ void lokai_q1_full_advance_device_row_u64(
    unsigned long long* row_device
) {
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *row_device += 1ULL;
    }
}
