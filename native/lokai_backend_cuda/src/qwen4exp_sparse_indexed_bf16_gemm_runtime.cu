#ifndef LOKAI_IMAGE_POSITION
#define LOKAI_IMAGE_POSITION(p, d) ((float)(p))
#endif

// Tensor-core attention over the exact token set selected by Qwen sparse
// indexed attention. GPU KV remains F32; RAM storage is explicitly specialized
// as F32 or BF16, matching the operands consumed by this attention program.

#include <cuda_bf16.h>
#include <mma.h>

// Consume the shared union through each row's selection indirection instead of
// materializing a separate K/V matrix for every query row. Four warps share Q
// and independently cover 16 selected tokens (QK) or 16 output dimensions (PV).
template <bool VectorLoads>
__device__ __forceinline__ void lokai_qsa_indexed_wmma_scores(
    const unsigned short* __restrict__ query,
    const unsigned short* __restrict__ staged_key,
    const unsigned int* __restrict__ selected_counts,
    const unsigned int* __restrict__ selected_slots,
    float* __restrict__ scores,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long selection_capacity,
    unsigned long long head_dim
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long row = (unsigned long long)blockIdx.z / kv_heads;
    unsigned long long kv_head = (unsigned long long)blockIdx.z % kv_heads;
    unsigned long long query_heads = heads / kv_heads;
    unsigned long long head_base = (unsigned long long)blockIdx.y * 16ULL;
    unsigned long long selected_base = (unsigned long long)blockIdx.x * 64ULL + warp * 16ULL;
    if (row >= rows || warp >= 4U || head_dim != 256ULL) return;
    __shared__ __align__(32) __nv_bfloat16 q_tile[16 * 256];
    __shared__ __align__(32) __nv_bfloat16 k_tile[4 * 16 * 256];
    __shared__ __align__(32) float products[4 * 16 * 16];
    unsigned int count = selected_counts[row];
    if (VectorLoads) {
        // Each lane copies eight adjacent BF16 values with one aligned load/store.
        for (unsigned int index = threadIdx.x; index < 16U * 32U; index += 128U) {
            const unsigned long long local_head = head_base + index / 32U;
            uint4 value = make_uint4(0U, 0U, 0U, 0U);
            if (local_head < query_heads) {
                const unsigned long long source =
                    (row * heads + kv_head * query_heads + local_head) * head_dim + (index % 32U) * 8U;
                value = *reinterpret_cast<const uint4*>(query + source);
            }
            reinterpret_cast<uint4*>(q_tile)[index] = value;
        }
        for (unsigned int index = lane; index < 16U * 32U; index += 32U) {
            const unsigned long long selected = selected_base + index / 32U;
            uint4 value = make_uint4(0U, 0U, 0U, 0U);
            if (selected < selection_capacity && selected < count) {
                const unsigned int unique = selected_slots[row * selection_capacity + selected];
                const unsigned long long source =
                    ((unsigned long long)unique * kv_heads + kv_head) * head_dim + (index % 32U) * 8U;
                value = *reinterpret_cast<const uint4*>(staged_key + source);
            }
            reinterpret_cast<uint4*>(k_tile)[warp * 16U * 32U + index] = value;
        }
    } else {
        for (unsigned int index = threadIdx.x; index < 16U * 256U; index += 128U) {
            unsigned long long local_head = head_base + index / 256U;
            unsigned long long source = (row * heads + kv_head * query_heads + local_head) * head_dim + index % 256U;
            reinterpret_cast<unsigned short*>(q_tile)[index] = local_head < query_heads ? query[source] : 0U;
        }
        for (unsigned int index = lane; index < 16U * 256U; index += 32U) {
            unsigned long long selected = selected_base + index / 256U;
            unsigned short value = 0U;
            if (selected < selection_capacity && selected < count) {
                unsigned int unique = selected_slots[row * selection_capacity + selected];
                value = staged_key[((unsigned long long)unique * kv_heads + kv_head) * head_dim + index % 256U];
            }
            reinterpret_cast<unsigned short*>(k_tile)[warp * 16U * 256U + index] = value;
        }
    }
    __syncthreads();
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> accumulator;
    nvcuda::wmma::fill_fragment(accumulator, 0.0f);
    for (unsigned int k = 0U; k < 256U; k += 16U) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b;
        nvcuda::wmma::load_matrix_sync(a, q_tile + k, 256);
        nvcuda::wmma::load_matrix_sync(b, k_tile + warp * 16U * 256U + k, 256);
        nvcuda::wmma::mma_sync(accumulator, a, b, accumulator);
    }
    nvcuda::wmma::store_matrix_sync(products + warp * 256U, accumulator, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();
    for (unsigned int index = lane; index < 256U; index += 32U) {
        unsigned long long local_head = head_base + index / 16U;
        unsigned long long selected = selected_base + index % 16U;
        if (local_head < query_heads && selected < selection_capacity) {
            scores[(row * heads + kv_head * query_heads + local_head) * selection_capacity + selected] = products[warp * 256U + index];
        }
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_indexed_wmma_scores_rows_bf16(
    const unsigned short* query, const unsigned short* staged_key,
    const unsigned int* selected_counts, const unsigned int* selected_slots,
    float* scores, unsigned long long rows, unsigned long long heads,
    unsigned long long kv_heads, unsigned long long selection_capacity, unsigned long long head_dim
) {
    lokai_qsa_indexed_wmma_scores<false>(query, staged_key, selected_counts, selected_slots,
        scores, rows, heads, kv_heads, selection_capacity, head_dim);
}

extern "C" __global__ void lokai_qwen4exp_qsa_indexed_wmma_scores_vector8_rows_bf16(
    const unsigned short* query, const unsigned short* staged_key,
    const unsigned int* selected_counts, const unsigned int* selected_slots,
    float* scores, unsigned long long rows, unsigned long long heads,
    unsigned long long kv_heads, unsigned long long selection_capacity, unsigned long long head_dim
) {
    lokai_qsa_indexed_wmma_scores<true>(query, staged_key, selected_counts, selected_slots,
        scores, rows, heads, kv_heads, selection_capacity, head_dim);
}

// Keep only the current K fragment in shared memory. The MMA order and BF16
// operands match the full-width kernel, but more CTAs can reside on an SM.
extern "C" __global__ void lokai_qwen4exp_qsa_indexed_wmma_scores_streamed_rows_bf16(
    const unsigned short* __restrict__ query,
    const unsigned short* __restrict__ staged_key,
    const unsigned int* __restrict__ selected_counts,
    const unsigned int* __restrict__ selected_slots,
    float* __restrict__ scores,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long selection_capacity,
    unsigned long long head_dim
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long row = (unsigned long long)blockIdx.z / kv_heads;
    unsigned long long kv_head = (unsigned long long)blockIdx.z % kv_heads;
    unsigned long long query_heads = heads / kv_heads;
    unsigned long long head_base = (unsigned long long)blockIdx.y * 16ULL;
    unsigned long long selected_base = (unsigned long long)blockIdx.x * 64ULL + warp * 16ULL;
    if (row >= rows || warp >= 4U || head_dim != 256ULL) return;
    __shared__ __align__(32) __nv_bfloat16 q_tile[16 * 256];
    __shared__ __align__(32) __nv_bfloat16 k_tile[4 * 16 * 16];
    __shared__ __align__(32) float products[4 * 16 * 16];
    for (unsigned int index = threadIdx.x; index < 16U * 256U; index += 128U) {
        unsigned long long local_head = head_base + index / 256U;
        unsigned long long source = (row * heads + kv_head * query_heads + local_head) * head_dim + index % 256U;
        reinterpret_cast<unsigned short*>(q_tile)[index] = local_head < query_heads ? query[source] : 0U;
    }
    __syncthreads();
    unsigned int count = selected_counts[row];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> accumulator;
    nvcuda::wmma::fill_fragment(accumulator, 0.0f);
    for (unsigned int k = 0U; k < 256U; k += 16U) {
        for (unsigned int index = lane; index < 256U; index += 32U) {
            unsigned long long selected = selected_base + index / 16U;
            unsigned short value = 0U;
            if (selected < selection_capacity && selected < count) {
                unsigned int unique = selected_slots[row * selection_capacity + selected];
                value = staged_key[((unsigned long long)unique * kv_heads + kv_head) * head_dim + k + index % 16U];
            }
            reinterpret_cast<unsigned short*>(k_tile)[warp * 256U + index] = value;
        }
        __syncwarp();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b;
        nvcuda::wmma::load_matrix_sync(a, q_tile + k, 256);
        nvcuda::wmma::load_matrix_sync(b, k_tile + warp * 256U, 16);
        nvcuda::wmma::mma_sync(accumulator, a, b, accumulator);
        __syncwarp();
    }
    nvcuda::wmma::store_matrix_sync(products + warp * 256U, accumulator, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();
    for (unsigned int index = lane; index < 256U; index += 32U) {
        unsigned long long local_head = head_base + index / 16U;
        unsigned long long selected = selected_base + index % 16U;
        if (local_head < query_heads && selected < selection_capacity) {
            scores[(row * heads + kv_head * query_heads + local_head) * selection_capacity + selected] = products[warp * 256U + index];
        }
    }
}

template <bool VectorLoads>
__device__ __forceinline__ void lokai_qsa_indexed_wmma_values(
    const unsigned short* __restrict__ probabilities,
    const unsigned short* __restrict__ staged_value,
    const unsigned int* __restrict__ selected_counts,
    const unsigned int* __restrict__ selected_slots,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long selection_capacity,
    unsigned long long head_dim
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long row = (unsigned long long)blockIdx.z / kv_heads;
    unsigned long long kv_head = (unsigned long long)blockIdx.z % kv_heads;
    unsigned long long query_heads = heads / kv_heads;
    unsigned long long head_base = (unsigned long long)blockIdx.y * 16ULL;
    unsigned long long dim_base = (unsigned long long)blockIdx.x * 64ULL + warp * 16ULL;
    if (row >= rows || warp >= 4U || head_dim != 256ULL) return;
    __shared__ __align__(32) __nv_bfloat16 p_tile[4 * 16 * 16];
    __shared__ __align__(32) __nv_bfloat16 v_tile[4 * 16 * 16];
    __shared__ __align__(32) float products[4 * 16 * 16];
    unsigned int count = selected_counts[row];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> accumulator;
    nvcuda::wmma::fill_fragment(accumulator, 0.0f);
    for (unsigned long long k = 0ULL; k < count; k += 16ULL) {
        for (unsigned int index = lane; index < 256U; index += 32U) {
            unsigned long long local_head = head_base + index / 16U;
            unsigned long long selected = k + index % 16U;
            unsigned short probability = 0U;
            if (local_head < query_heads && selected < count) {
                probability = probabilities[(row * heads + kv_head * query_heads + local_head) * selection_capacity + selected];
            }
            reinterpret_cast<unsigned short*>(p_tile)[warp * 256U + index] = probability;
            if (!VectorLoads) {
                selected = k + index / 16U;
                unsigned short value = 0U;
                if (selected < count) {
                    unsigned int unique = selected_slots[row * selection_capacity + selected];
                    value = staged_value[((unsigned long long)unique * kv_heads + kv_head) * head_dim + dim_base + index % 16U];
                }
                reinterpret_cast<unsigned short*>(v_tile)[warp * 256U + index] = value;
            }
        }
        if (VectorLoads) {
            // Each token row and dimension tile is 16-byte aligned. Keep the
            // same BF16 operands and MMA order, loading eight values at once.
            const unsigned long long selected = k + lane / 2U;
            uint4 value = make_uint4(0U, 0U, 0U, 0U);
            if (selected < count) {
                const unsigned int unique = selected_slots[row * selection_capacity + selected];
                const unsigned long long source =
                    ((unsigned long long)unique * kv_heads + kv_head) * head_dim + dim_base + (lane % 2U) * 8U;
                value = *reinterpret_cast<const uint4*>(staged_value + source);
            }
            reinterpret_cast<uint4*>(v_tile)[warp * 32U + lane] = value;
        }
        __syncwarp();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b;
        nvcuda::wmma::load_matrix_sync(a, p_tile + warp * 256U, 16);
        nvcuda::wmma::load_matrix_sync(b, v_tile + warp * 256U, 16);
        nvcuda::wmma::mma_sync(accumulator, a, b, accumulator);
        __syncwarp();
    }
    nvcuda::wmma::store_matrix_sync(products + warp * 256U, accumulator, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();
    for (unsigned int index = lane; index < 256U; index += 32U) {
        unsigned long long local_head = head_base + index / 16U;
        if (local_head < query_heads) {
            output[(row * heads + kv_head * query_heads + local_head) * head_dim + dim_base + index % 16U] = products[warp * 256U + index];
        }
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_indexed_wmma_values_rows_bf16(
    const unsigned short* probabilities, const unsigned short* staged_value,
    const unsigned int* selected_counts, const unsigned int* selected_slots,
    float* output, unsigned long long rows, unsigned long long heads,
    unsigned long long kv_heads, unsigned long long selection_capacity, unsigned long long head_dim
) {
    lokai_qsa_indexed_wmma_values<false>(probabilities, staged_value, selected_counts, selected_slots,
        output, rows, heads, kv_heads, selection_capacity, head_dim);
}

extern "C" __global__ void lokai_qwen4exp_qsa_indexed_wmma_values_vector8_rows_bf16(
    const unsigned short* probabilities, const unsigned short* staged_value,
    const unsigned int* selected_counts, const unsigned int* selected_slots,
    float* output, unsigned long long rows, unsigned long long heads,
    unsigned long long kv_heads, unsigned long long selection_capacity, unsigned long long head_dim
) {
    lokai_qsa_indexed_wmma_values<true>(probabilities, staged_value, selected_counts, selected_slots,
        output, rows, heads, kv_heads, selection_capacity, head_dim);
}

__device__ __forceinline__ unsigned short lokai_qsa_f32_to_bf16_rne(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
    return (unsigned short)((bits + rounding_bias) >> 16U);
}

__device__ __forceinline__ float lokai_qsa_bf16_to_f32(unsigned short value) {
    return __uint_as_float((unsigned int)value << 16U);
}

#if defined(LOKAI_HOST_KV_BF16)
using LokaiHostKv = unsigned short;
__device__ __forceinline__ LokaiHostKv lokai_qsa_store_host(float value) {
    return lokai_qsa_f32_to_bf16_rne(value);
}
__device__ __forceinline__ unsigned short lokai_qsa_read_host(const LokaiHostKv* source, unsigned long long index) {
    return source[index];
}
#else
using LokaiHostKv = float;
__device__ __forceinline__ LokaiHostKv lokai_qsa_store_host(float value) { return value; }
__device__ __forceinline__ unsigned short lokai_qsa_read_host(const LokaiHostKv* source, unsigned long long index) {
    return lokai_qsa_f32_to_bf16_rne(source[index]);
}
#endif

extern "C" __global__ void lokai_qwen4exp_qsa_mirror_gpu_kv_to_host(
    const float* __restrict__ key, const float* __restrict__ value,
    LokaiHostKv* __restrict__ host_key, LokaiHostKv* __restrict__ host_value,
    unsigned long long offset, unsigned long long values
) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < values; i += (unsigned long long)gridDim.x * blockDim.x) {
        host_key[offset + i] = lokai_qsa_store_host(key[offset + i]);
        host_value[offset + i] = lokai_qsa_store_host(value[offset + i]);
    }
}

__device__ __forceinline__ float lokai_qsa_warp_max(float value) {
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value = fmaxf(value, __shfl_down_sync(0xFFFFFFFFU, value, offset));
    }
    return value;
}

__device__ __forceinline__ float lokai_qsa_warp_sum(float value) {
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value += __shfl_down_sync(0xFFFFFFFFU, value, offset);
    }
    return value;
}

extern "C" __global__ void lokai_qwen4exp_qsa_pack_query_bf16(
    const float* __restrict__ query,
    unsigned short* __restrict__ query_bf16,
    unsigned long long values
) {
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        query_bf16[index] = lokai_qsa_f32_to_bf16_rne(query[index]);
    }
}

// Decode selections are emitted in ascending token order. Reuse that contract
// to map the current selection onto the preceding token's resident BF16 set
// without a host readback or a hash-table maintenance launch.
// The query pass nominates one writer per slot. Contention changes only
// which immutable row survives, never which token the model reads.
static __device__ __forceinline__ unsigned int lokai_qsa_revisit_slot(
    unsigned int token, unsigned int slots
) {
    return (token * 2654435761U) & (slots - 1U);
}

extern "C" __global__ void lokai_qwen4exp_qsa_pack_query_map_decode_cache_bf16(
    const float* __restrict__ query,
    unsigned short* __restrict__ query_bf16,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ previous_selected_ids,
    unsigned int* __restrict__ next_selected_ids,
    unsigned int* __restrict__ selected_previous_slots,
    unsigned long long query_values,
    unsigned long long selected_count,
    unsigned long long previous_selected_count, unsigned long long* winners, unsigned int slots,
    unsigned long long hot_start, unsigned long long generation
) {
    unsigned long long work = query_values > selected_count
        ? query_values
        : selected_count;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < work;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        if (index < query_values) {
            query_bf16[index] = lokai_qsa_f32_to_bf16_rne(query[index]);
        }
        if (index < selected_count) {
            unsigned int token = selected_ids[index];
            next_selected_ids[index] = token;
            unsigned int low = 0U;
            unsigned int high = (unsigned int)previous_selected_count;
            while (low < high) {
                unsigned int middle = low + ((high - low) >> 1U);
                if (previous_selected_ids[middle] < token) {
                    low = middle + 1U;
                } else {
                    high = middle;
                }
            }
            selected_previous_slots[index] =
                low < previous_selected_count && previous_selected_ids[low] == token
                    ? low
                    : 0xFFFFFFFFU;
            // One owner per line, independent of warp ordering. Later calls
            // supersede older nominations without a clear on each token.
            if (slots && token < hot_start && selected_previous_slots[index] == 0xffffffffU)
                atomicMax(&winners[lokai_qsa_revisit_slot(token, slots)], (generation << 32) | index);
        }
    }
}

static __device__ __forceinline__ void lokai_qsa_read_cached_kv_pair(
    const float* key_cache,
    const float* value_cache,
    const LokaiHostKv* host_key_cache,
    const LokaiHostKv* host_value_cache,
    const unsigned long long* physical_page_generations,
    const unsigned short* previous_packed_key,
    const unsigned short* previous_packed_value_transposed,
    unsigned int previous_slot,
    unsigned int token,
    unsigned long long kv_head,
    unsigned long long dim,
    unsigned long long previous_selected_count,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows,
    unsigned short& key,
    unsigned short& value
) {
    if (previous_slot != 0xFFFFFFFFU) {
        key = previous_packed_key[(kv_head * previous_selected_count + previous_slot) * head_dim + dim];
        value = previous_packed_value_transposed[(kv_head * head_dim + dim) * previous_selected_count + previous_slot];
        return;
    }
    const unsigned long long gpu_row = token % gpu_cache_capacity_rows;
    const bool gpu_row_is_current = token >= gpu_hot_start_row
        || (physical_page_generations != nullptr && physical_page_rows != 0ULL
            && physical_page_generations[gpu_row] == token);
    const bool use_host_tail = host_key_cache != nullptr && !gpu_row_is_current;
    const unsigned long long source =
        (((use_host_tail ? token : gpu_row) * kv_heads + kv_head) * head_dim) + dim;
#if defined(LOKAI_HOST_KV_BF16)
    key = use_host_tail ? lokai_qsa_read_host(host_key_cache, source) : lokai_qsa_f32_to_bf16_rne(key_cache[source]);
    value = use_host_tail ? lokai_qsa_read_host(host_value_cache, source) : lokai_qsa_f32_to_bf16_rne(value_cache[source]);
#else
    key = lokai_qsa_f32_to_bf16_rne((use_host_tail ? host_key_cache : key_cache)[source]);
    value = lokai_qsa_f32_to_bf16_rne((use_host_tail ? host_value_cache : value_cache)[source]);
#endif
}

extern "C" __global__ void lokai_qwen4exp_qsa_gather_selected_kv_cached_bf16(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_previous_slots,
    const unsigned short* __restrict__ previous_packed_key,
    const unsigned short* __restrict__ previous_packed_value_transposed,
    unsigned short* __restrict__ next_packed_key,
    unsigned short* __restrict__ next_packed_value_transposed,
    unsigned long long selected_count,
    unsigned long long previous_selected_count,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows
) {
    unsigned long long values = kv_heads * selected_count * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long local = index % (selected_count * head_dim);
        unsigned long long kv_head = index / (selected_count * head_dim);
        unsigned long long selected = local / head_dim;
        unsigned long long dim = local - selected * head_dim;
        unsigned long long value_target =
            (kv_head * head_dim + dim) * selected_count + selected;
        unsigned short key, value;
        lokai_qsa_read_cached_kv_pair(key_cache, value_cache, host_key_cache, host_value_cache,
            physical_page_generations, previous_packed_key, previous_packed_value_transposed,
            selected_previous_slots[selected], selected_ids[selected], kv_head, dim, previous_selected_count,
            kv_heads, head_dim, gpu_hot_start_row, gpu_cache_capacity_rows, physical_page_rows, key, value);
        next_packed_key[index] = key;
        next_packed_value_transposed[value_target] = value;
    }
}

template <bool VectorLoads>
static __device__ __forceinline__ void lokai_qsa_gather_selected_kv_cached_tiled(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_previous_slots,
    const unsigned short* __restrict__ previous_packed_key,
    const unsigned short* __restrict__ previous_packed_value_transposed,
    unsigned short* __restrict__ next_packed_key,
    unsigned short* __restrict__ next_packed_value_transposed,
    unsigned long long selected_count,
    unsigned long long previous_selected_count,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows
) {
    __shared__ __align__(16) unsigned short value_tile[32][VectorLoads ? 40 : 33];
    __shared__ unsigned int previous_slots[32];
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned long long selected_base = (unsigned long long)blockIdx.x * 32ULL;
    const unsigned long long dim_base = (unsigned long long)blockIdx.y * 32ULL;
    const unsigned long long kv_head = blockIdx.z;
    const unsigned long long dim = dim_base + lane;
#pragma unroll
    for (unsigned int local = warp; local < 32U; local += 8U) {
        const unsigned long long selected = selected_base + local;
        if (selected >= selected_count) continue;
        const unsigned int previous = selected_previous_slots[selected];
        if (lane == 0U) previous_slots[local] = previous;
        if (VectorLoads) {
            if (lane >= 4U) continue;
            const unsigned long long vector_dim = dim_base + lane * 8U;
            const unsigned long long target = (kv_head * selected_count + selected) * head_dim + vector_dim;
            uint4 key;
            if (previous != 0xFFFFFFFFU) {
                const unsigned long long source =
                    (kv_head * previous_selected_count + previous) * head_dim + vector_dim;
                key = *reinterpret_cast<const uint4*>(previous_packed_key + source);
            } else {
                unsigned int token = lane == 0U ? selected_ids[selected] : 0U;
                token = __shfl_sync(0xfU, token, 0);
                const unsigned long long gpu_row = token % gpu_cache_capacity_rows;
                bool host = false;
                if (lane == 0U) {
                    const bool current = token >= gpu_hot_start_row
                        || (physical_page_generations != nullptr && physical_page_rows != 0ULL
                            && physical_page_generations[gpu_row] == token);
                    host = host_key_cache != nullptr && !current;
                }
                host = __shfl_sync(0xfU, (int)host, 0) != 0;
                const unsigned long long source = ((host ? token : gpu_row) * kv_heads + kv_head)
                    * head_dim + vector_dim;
                uint4 value;
#if defined(LOKAI_HOST_KV_BF16)
                if (host) {
                    key = *reinterpret_cast<const uint4*>(host_key_cache + source);
                    value = *reinterpret_cast<const uint4*>(host_value_cache + source);
                } else
#endif
                {
#if defined(LOKAI_HOST_KV_BF16)
                    const float* key_src = key_cache + source;
                    const float* value_src = value_cache + source;
#else
                    const float* key_src = (host ? host_key_cache : key_cache) + source;
                    const float* value_src = (host ? host_value_cache : value_cache) + source;
#endif
                    unsigned int kb[4], vb[4];
#pragma unroll
                    for (unsigned int i = 0; i < 4U; ++i) {
                        kb[i] = (unsigned int)lokai_qsa_f32_to_bf16_rne(key_src[i * 2U])
                            | ((unsigned int)lokai_qsa_f32_to_bf16_rne(key_src[i * 2U + 1U]) << 16U);
                        vb[i] = (unsigned int)lokai_qsa_f32_to_bf16_rne(value_src[i * 2U])
                            | ((unsigned int)lokai_qsa_f32_to_bf16_rne(value_src[i * 2U + 1U]) << 16U);
                    }
                    key = make_uint4(kb[0], kb[1], kb[2], kb[3]);
                    value = make_uint4(vb[0], vb[1], vb[2], vb[3]);
                }
                reinterpret_cast<uint4*>(value_tile[local])[lane] = value;
            }
            *reinterpret_cast<uint4*>(next_packed_key + target) = key;
            continue;
        }
        unsigned short key;
        if (previous != 0xFFFFFFFFU) {
            key = previous_packed_key[(kv_head * previous_selected_count + previous) * head_dim + dim];
        } else {
            unsigned short value;
            lokai_qsa_read_cached_kv_pair(key_cache, value_cache, host_key_cache, host_value_cache,
                physical_page_generations, previous_packed_key, previous_packed_value_transposed,
                0xFFFFFFFFU, selected_ids[selected], kv_head, dim, previous_selected_count,
                kv_heads, head_dim, gpu_hot_start_row, gpu_cache_capacity_rows, physical_page_rows, key, value);
            value_tile[local][lane] = value;
        }
        next_packed_key[(kv_head * selected_count + selected) * head_dim + dim] = key;
    }
    __syncthreads();
    const unsigned long long selected = selected_base + lane;
    if (selected >= selected_count) return;
    const unsigned int previous = previous_slots[lane];
#pragma unroll
    for (unsigned int local = warp; local < 32U; local += 8U) {
        const unsigned long long dim = dim_base + local;
        // Cached V is already transposed; lanes read adjacent selected slots, not dimensions.
        next_packed_value_transposed[(kv_head * head_dim + dim) * selected_count + selected] =
            previous == 0xFFFFFFFFU ? value_tile[lane][local]
                : previous_packed_value_transposed[(kv_head * head_dim + dim) * previous_selected_count + previous];
    }
}

#define LOKAI_QSA_CACHED_GATHER(name, vector_loads) \
extern "C" __global__ void name( \
    const float* key, const float* value, const LokaiHostKv* host_key, const LokaiHostKv* host_value, \
    const unsigned long long* generations, const unsigned int* ids, const unsigned int* previous, \
    const unsigned short* prev_key, const unsigned short* prev_value, unsigned short* next_key, \
    unsigned short* next_value, unsigned long long count, unsigned long long prev_count, \
    unsigned long long kv_heads, unsigned long long dim, unsigned long long hot, \
    unsigned long long capacity, unsigned long long page_rows) { \
    lokai_qsa_gather_selected_kv_cached_tiled<vector_loads>(key, value, host_key, host_value, \
        generations, ids, previous, prev_key, prev_value, next_key, next_value, count, prev_count, \
        kv_heads, dim, hot, capacity, page_rows); \
}
LOKAI_QSA_CACHED_GATHER(lokai_qwen4exp_qsa_gather_selected_kv_cached_tiled_bf16, false)
LOKAI_QSA_CACHED_GATHER(lokai_qwen4exp_qsa_gather_selected_kv_cached_vector8_bf16, true)
#undef LOKAI_QSA_CACHED_GATHER

// Complete head rows make mapped-host misses contiguous; cached V is already transposed.
template<bool Revisit>
static __device__ __forceinline__ void lokai_qsa_cached_head(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_previous_slots,
    const unsigned short* __restrict__ previous_packed_key,
    const unsigned short* __restrict__ previous_packed_value_transposed,
    unsigned short* __restrict__ next_packed_key,
    unsigned short* __restrict__ next_packed_value_transposed,
    unsigned long long selected_count,
    unsigned long long previous_selected_count,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows,
    unsigned int* __restrict__ tags, const unsigned long long* __restrict__ winners,
    unsigned short* __restrict__ revisit, unsigned int slots
) {
    if (head_dim != 256ULL || blockDim.x != 256U || blockIdx.z >= kv_heads) return;
    __shared__ __align__(16) unsigned short missed_values[32][264];
    __shared__ unsigned int previous_slots[32];
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned long long base = (unsigned long long)blockIdx.x * 32ULL;
    const unsigned long long head = blockIdx.z;
    for (unsigned int row = warp; row < 32U; row += 8U) {
        const unsigned long long selected = base + row;
        if (selected >= selected_count) continue;
        const unsigned int previous = selected_previous_slots[selected];
        if (lane == 0U) previous_slots[row] = previous;
        const unsigned long long dim = lane * 8ULL;
        uint4 key;
        if (previous != 0xFFFFFFFFU) {
            const unsigned long long source = (head * previous_selected_count + previous) * head_dim + dim;
            key = *reinterpret_cast<const uint4*>(previous_packed_key + source);
        } else {
            unsigned int token = lane == 0U ? selected_ids[selected] : 0U;
            token = __shfl_sync(0xFFFFFFFFU, token, 0);
            const unsigned long long gpu_row = token % gpu_cache_capacity_rows;
            int host = 0;
            if (lane == 0U) {
                const bool current = token >= gpu_hot_start_row
                    || (physical_page_generations != nullptr && physical_page_rows != 0ULL
                        && physical_page_generations[gpu_row] == token);
                host = host_key_cache != nullptr && !current;
            }
            host = __shfl_sync(0xFFFFFFFFU, host, 0);
            const unsigned long long source = ((host ? token : gpu_row) * kv_heads + head) * head_dim + dim;
            uint4 value;
            unsigned int line = 0U;
            unsigned int owned = 0U;
            unsigned int hit = 0U;
            if (Revisit && host) {
                const unsigned int slot = lokai_qsa_revisit_slot(token, slots);
                line = (unsigned int)head * slots + slot;
                if (lane == 0U) {
                    owned = (unsigned int)winners[slot] == selected;
                    if (owned) hit = tags[line] == token + 1U;
                }
                owned = __shfl_sync(0xffffffffU, owned, 0);
                hit = __shfl_sync(0xffffffffU, hit, 0);
            }
            const unsigned long long cache_base = (unsigned long long)line * 512ULL + dim;
            if (Revisit && hit) {
                key = *reinterpret_cast<const uint4*>(revisit + cache_base);
                value = *reinterpret_cast<const uint4*>(revisit + cache_base + 256ULL);
            } else
#if defined(LOKAI_HOST_KV_BF16)
            if (host) {
                key = *reinterpret_cast<const uint4*>(host_key_cache + source);
                value = *reinterpret_cast<const uint4*>(host_value_cache + source);
            } else
#endif
            {
#if defined(LOKAI_HOST_KV_BF16)
                const float* keys = key_cache + source;
                const float* values = value_cache + source;
#else
                const float* keys = (host ? host_key_cache : key_cache) + source;
                const float* values = (host ? host_value_cache : value_cache) + source;
#endif
                unsigned int kb[4], vb[4];
#pragma unroll
                for (unsigned int i = 0; i < 4U; ++i) {
                    kb[i] = (unsigned int)lokai_qsa_f32_to_bf16_rne(keys[i * 2U])
                        | ((unsigned int)lokai_qsa_f32_to_bf16_rne(keys[i * 2U + 1U]) << 16U);
                    vb[i] = (unsigned int)lokai_qsa_f32_to_bf16_rne(values[i * 2U])
                        | ((unsigned int)lokai_qsa_f32_to_bf16_rne(values[i * 2U + 1U]) << 16U);
                }
                key = make_uint4(kb[0], kb[1], kb[2], kb[3]);
                value = make_uint4(vb[0], vb[1], vb[2], vb[3]);
            }
            if (Revisit && owned && !hit) {
                *reinterpret_cast<uint4*>(revisit + cache_base) = key;
                *reinterpret_cast<uint4*>(revisit + cache_base + 256ULL) = value;
                // The next consumer is a later kernel on this same stream.
                if (lane == 0U) tags[line] = token + 1U;
            }
            reinterpret_cast<uint4*>(missed_values[row])[lane] = value;
        }
        const unsigned long long target = (head * selected_count + selected) * head_dim + dim;
        *reinterpret_cast<uint4*>(next_packed_key + target) = key;
    }
    __syncthreads();
    const unsigned long long selected = base + lane;
    if (selected >= selected_count) return;
    const unsigned int previous = previous_slots[lane];
    for (unsigned int dim = warp; dim < 256U; dim += 8U) {
        next_packed_value_transposed[(head * head_dim + dim) * selected_count + selected] =
            previous == 0xFFFFFFFFU ? missed_values[lane][dim]
                : previous_packed_value_transposed[(head * head_dim + dim) * previous_selected_count + previous];
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_gather_selected_kv_cached_head_bf16(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_previous_slots,
    const unsigned short* __restrict__ previous_packed_key,
    const unsigned short* __restrict__ previous_packed_value_transposed,
    unsigned short* __restrict__ next_packed_key,
    unsigned short* __restrict__ next_packed_value_transposed,
    unsigned long long selected_count,
    unsigned long long previous_selected_count,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows
) {
    lokai_qsa_cached_head<false>(key_cache, value_cache, host_key_cache, host_value_cache,
        physical_page_generations, selected_ids, selected_previous_slots, previous_packed_key,
        previous_packed_value_transposed, next_packed_key, next_packed_value_transposed, selected_count,
        previous_selected_count, kv_heads, head_dim, gpu_hot_start_row, gpu_cache_capacity_rows,
        physical_page_rows, nullptr, nullptr, nullptr, 0U);
}

extern "C" __global__ void lokai_qwen4exp_qsa_gather_selected_kv_cached_revisit_bf16(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_previous_slots,
    const unsigned short* __restrict__ previous_packed_key,
    const unsigned short* __restrict__ previous_packed_value_transposed,
    unsigned short* __restrict__ next_packed_key,
    unsigned short* __restrict__ next_packed_value_transposed,
    unsigned long long selected_count,
    unsigned long long previous_selected_count,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows,
    unsigned int* tags, const unsigned long long* winners, unsigned short* revisit, unsigned int slots
) {
    lokai_qsa_cached_head<true>(key_cache, value_cache, host_key_cache, host_value_cache,
        physical_page_generations, selected_ids, selected_previous_slots, previous_packed_key,
        previous_packed_value_transposed, next_packed_key, next_packed_value_transposed, selected_count,
        previous_selected_count, kv_heads, head_dim, gpu_hot_start_row, gpu_cache_capacity_rows,
        physical_page_rows, tags, winners, revisit, slots);
}

// PB1 decode does not need materialized logits or probabilities. Keep one
// output dimension per thread and carry an online F32 softmax across the
// selected BF16 K/V set, collapsing QK, softmax, PV, and gate scatter into a
// single launch. The selected-token contract and durable F32 cache are
// unchanged; this is a default-off execution-topology canary.
extern "C" __global__ void lokai_qwen4exp_qsa_fused_pb1_attention_bf16(
    const unsigned short* __restrict__ query_bf16,
    const unsigned short* __restrict__ packed_key_bf16,
    const unsigned short* __restrict__ packed_value_transposed_bf16,
    const float* __restrict__ gate,
    float* __restrict__ output,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long selected_count
) {
    unsigned long long head = blockIdx.x;
    unsigned long long dim = threadIdx.x;
    if (head >= heads || dim >= head_dim || head_dim != 256ULL) return;

    __shared__ float warp_sums[8];
    __shared__ float update[3];
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long groups = heads / kv_heads;
    unsigned long long kv_head = head / groups;
    float query = lokai_qsa_bf16_to_f32(query_bf16[head * head_dim + dim]);
    float accumulator = 0.0F;
    float maximum = -3.402823466e+38F;
    float denominator = 0.0F;
    float scale = rsqrtf((float)head_dim);

    for (unsigned long long selected = 0; selected < selected_count; ++selected) {
        unsigned long long key_index =
            (kv_head * selected_count + selected) * head_dim + dim;
        float score = query * lokai_qsa_bf16_to_f32(packed_key_bf16[key_index]);
        score = lokai_qsa_warp_sum(score);
        if (lane == 0U) warp_sums[warp] = score;
        __syncthreads();

        if (warp == 0U) {
            float block_score = lane < 8U ? warp_sums[lane] : 0.0F;
            block_score = lokai_qsa_warp_sum(block_score);
            if (lane == 0U) {
                block_score *= scale;
                float next_maximum = fmaxf(maximum, block_score);
                float alpha = expf(maximum - next_maximum);
                float beta = expf(block_score - next_maximum);
                denominator = denominator * alpha + beta;
                maximum = next_maximum;
                update[0] = alpha;
                update[1] = beta;
                update[2] = denominator;
            }
        }
        __syncthreads();

        unsigned long long value_index =
            (kv_head * head_dim + dim) * selected_count + selected;
        float value = lokai_qsa_bf16_to_f32(
            packed_value_transposed_bf16[value_index]
        );
        accumulator = accumulator * update[0] + update[1] * value;
    }

    float gate_value = fminf(fmaxf(gate[head * head_dim + dim], -60.0F), 60.0F);
    output[head * head_dim + dim] =
        (accumulator / update[2]) / (1.0F + expf(-gate_value));
}

extern "C" __global__ void lokai_qwen4exp_qsa_gather_selected_kv_bf16(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ selected_ids,
    unsigned short* __restrict__ packed_key,
    unsigned short* __restrict__ packed_value_transposed,
    unsigned long long selected_count,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows
) {
    unsigned long long values = kv_heads * selected_count * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long local = index % (selected_count * head_dim);
        unsigned long long kv_head = index / (selected_count * head_dim);
        unsigned long long selected = local / head_dim;
        unsigned long long dim = local - selected * head_dim;
        unsigned long long token = selected_ids[selected];
        unsigned long long gpu_row = token % gpu_cache_capacity_rows;
        bool page_table_enabled =
            physical_page_generations != nullptr && physical_page_rows != 0ULL;
        bool gpu_row_is_current = token >= gpu_hot_start_row;
        if (!gpu_row_is_current && page_table_enabled) {
            gpu_row_is_current = physical_page_generations[gpu_row] == token;
        }
        bool use_host_tail = host_key_cache != nullptr && !gpu_row_is_current;
        unsigned long long source_token = use_host_tail ? token : gpu_row;
        unsigned long long source =
            (source_token * kv_heads + kv_head) * head_dim + dim;
        unsigned long long value_target =
            (kv_head * head_dim + dim) * selected_count + selected;
#if defined(LOKAI_HOST_KV_BF16)
        packed_key[index] = use_host_tail ? lokai_qsa_read_host(host_key_cache, source) : lokai_qsa_f32_to_bf16_rne(key_cache[source]);
        packed_value_transposed[value_target] =
            use_host_tail ? lokai_qsa_read_host(host_value_cache, source) : lokai_qsa_f32_to_bf16_rne(value_cache[source]);
#else
        const float* selected_key_cache = use_host_tail ? host_key_cache : key_cache;
        const float* selected_value_cache = use_host_tail ? host_value_cache : value_cache;
        packed_key[index] = lokai_qsa_f32_to_bf16_rne(selected_key_cache[source]);
        packed_value_transposed[value_target] = lokai_qsa_f32_to_bf16_rne(selected_value_cache[source]);
#endif
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_gather_selected_kv_rows_bf16(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_counts,
    unsigned short* __restrict__ packed_key,
    unsigned short* __restrict__ packed_value_transposed,
    unsigned long long rows,
    unsigned long long selection_capacity,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows
) {
    unsigned long long values =
        rows * kv_heads * selection_capacity * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long local = index;
        unsigned long long dim = local % head_dim;
        local /= head_dim;
        unsigned long long selected = local % selection_capacity;
        local /= selection_capacity;
        unsigned long long kv_head = local % kv_heads;
        unsigned long long row = local / kv_heads;
        unsigned long long batch = row * kv_heads + kv_head;
        unsigned long long key_target =
            (batch * selection_capacity + selected) * head_dim + dim;
        unsigned long long value_target =
            (batch * head_dim + dim) * selection_capacity + selected;
        if (selected >= (unsigned long long)selected_counts[row]) {
            packed_key[key_target] = 0U;
            packed_value_transposed[value_target] = 0U;
            continue;
        }
        unsigned long long token =
            selected_ids[row * selection_capacity + selected];
        unsigned long long cache_row = token % gpu_cache_capacity_rows;
        bool page_table_enabled =
            physical_page_generations != nullptr && physical_page_rows != 0ULL;
        bool gpu_row_is_current = token >= gpu_hot_start_row;
        if (!gpu_row_is_current && page_table_enabled) {
            gpu_row_is_current = physical_page_generations[cache_row] == token;
        }
        bool use_host_tail = host_key_cache != nullptr && !gpu_row_is_current;
        unsigned long long source_row = use_host_tail ? token : cache_row;
        unsigned long long source =
            (source_row * kv_heads + kv_head) * head_dim + dim;
#if defined(LOKAI_HOST_KV_BF16)
        packed_key[key_target] =
            use_host_tail ? lokai_qsa_read_host(host_key_cache, source) : lokai_qsa_f32_to_bf16_rne(key_cache[source]);
        packed_value_transposed[value_target] =
            use_host_tail ? lokai_qsa_read_host(host_value_cache, source) : lokai_qsa_f32_to_bf16_rne(value_cache[source]);
#else
        const float* selected_key_cache = use_host_tail ? host_key_cache : key_cache;
        const float* selected_value_cache = use_host_tail ? host_value_cache : value_cache;
        packed_key[key_target] = lokai_qsa_f32_to_bf16_rne(selected_key_cache[source]);
        packed_value_transposed[value_target] = lokai_qsa_f32_to_bf16_rne(selected_value_cache[source]);
#endif
    }
}

// Row selections overlap heavily. Build an exact union before touching mapped
// host K/V so every selected logical token crosses PCIe at most once per batch.
extern "C" __global__ void lokai_qwen4exp_qsa_clear_selected_union(
    unsigned long long* __restrict__ hash_entries,
    unsigned int* __restrict__ owner_tokens,
    unsigned int* __restrict__ unique_count,
    unsigned long long hash_capacity,
    unsigned long long occurrence_capacity
) {
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < hash_capacity;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        hash_entries[index] = 0xFFFFFFFFFFFFFFFFULL;
    }
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < occurrence_capacity;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        owner_tokens[index] = 0xFFFFFFFFU;
    }
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *unique_count = 0U;
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_build_selected_union(
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_counts,
    unsigned long long* __restrict__ hash_entries,
    unsigned int* __restrict__ owner_tokens,
    unsigned int* __restrict__ selected_owners,
    unsigned long long rows,
    unsigned long long selection_capacity,
    unsigned long long hash_capacity
) {
    unsigned long long occurrences = rows * selection_capacity;
    unsigned long long hash_mask = hash_capacity - 1ULL;
    for (unsigned long long occurrence =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         occurrence < occurrences;
         occurrence += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long row = occurrence / selection_capacity;
        unsigned long long selected = occurrence - row * selection_capacity;
        if (selected >= (unsigned long long)selected_counts[row]) {
            continue;
        }
        unsigned int token = selected_ids[occurrence];
        unsigned long long hash =
            ((unsigned long long)token * 0x9E3779B185EBCA87ULL) & hash_mask;
        unsigned long long desired =
            ((unsigned long long)token << 32U) | (unsigned int)occurrence;
        for (unsigned long long probe = 0ULL; probe < hash_capacity; ++probe) {
            unsigned long long prior = atomicCAS(
                hash_entries + hash,
                0xFFFFFFFFFFFFFFFFULL,
                desired
            );
            if (prior == 0xFFFFFFFFFFFFFFFFULL) {
                owner_tokens[occurrence] = token;
                selected_owners[occurrence] = (unsigned int)occurrence;
                break;
            }
            if ((unsigned int)(prior >> 32U) == token) {
                selected_owners[occurrence] = (unsigned int)prior;
                break;
            }
            hash = (hash + 1ULL) & hash_mask;
        }
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_compact_selected_union(
    const unsigned int* __restrict__ owner_tokens,
    unsigned int* __restrict__ owner_to_unique,
    unsigned int* __restrict__ unique_tokens,
    unsigned int* __restrict__ unique_count,
    unsigned long long occurrence_capacity
) {
    for (unsigned long long owner =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         owner < occurrence_capacity;
         owner += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned int token = owner_tokens[owner];
        if (token == 0xFFFFFFFFU) {
            continue;
        }
        unsigned int unique = atomicAdd(unique_count, 1U);
        unique_tokens[unique] = token;
        owner_to_unique[owner] = unique;
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_remap_selected_union(
    const unsigned int* __restrict__ selected_counts,
    const unsigned int* __restrict__ selected_owners,
    const unsigned int* __restrict__ owner_to_unique,
    unsigned int* __restrict__ selected_slots,
    unsigned long long rows,
    unsigned long long selection_capacity
) {
    unsigned long long occurrences = rows * selection_capacity;
    for (unsigned long long occurrence =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         occurrence < occurrences;
         occurrence += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long row = occurrence / selection_capacity;
        unsigned long long selected = occurrence - row * selection_capacity;
        if (selected < (unsigned long long)selected_counts[row]) {
            selected_slots[occurrence] =
                owner_to_unique[selected_owners[occurrence]];
        }
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_clear_token_union(
    unsigned int* __restrict__ token_to_slot,
    unsigned int* __restrict__ unique_count,
    unsigned long long token_capacity
) {
    for (unsigned long long token = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         token < token_capacity; token += (unsigned long long)gridDim.x * blockDim.x) {
        token_to_slot[token] = 0xFFFFFFFFU;
    }
    if (blockIdx.x == 0U && threadIdx.x == 0U) *unique_count = 0U;
}

extern "C" __global__ void lokai_qwen4exp_qsa_assign_token_union(
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_counts,
    unsigned int* __restrict__ token_to_slot,
    unsigned int* __restrict__ unique_tokens,
    unsigned int* __restrict__ unique_count,
    unsigned long long rows,
    unsigned long long selection_capacity,
    unsigned long long token_capacity
) {
    for (unsigned long long occurrence = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         occurrence < rows * selection_capacity;
         occurrence += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned long long row = occurrence / selection_capacity;
        if (occurrence - row * selection_capacity >= selected_counts[row]) continue;
        const unsigned int token = selected_ids[occurrence];
        if (token < token_capacity && atomicCAS(token_to_slot + token, 0xFFFFFFFFU, 0U) == 0xFFFFFFFFU) {
            const unsigned int slot = atomicAdd(unique_count, 1U);
            unique_tokens[slot] = token;
            atomicExch(token_to_slot + token, slot);
        }
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_remap_token_union(
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_counts,
    const unsigned int* __restrict__ token_to_slot,
    unsigned int* __restrict__ selected_slots,
    unsigned long long rows,
    unsigned long long selection_capacity,
    unsigned long long token_capacity
) {
    for (unsigned long long occurrence = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         occurrence < rows * selection_capacity;
         occurrence += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned long long row = occurrence / selection_capacity;
        if (occurrence - row * selection_capacity >= selected_counts[row]) continue;
        const unsigned int token = selected_ids[occurrence];
        // The causal selector guarantees in-range IDs. Contain a bad index here.
        selected_slots[occurrence] = token < token_capacity ? token_to_slot[token] : 0U;
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_stage_selected_union_bf16(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ unique_tokens,
    const unsigned int* __restrict__ unique_count,
    unsigned short* __restrict__ staged_key,
    unsigned short* __restrict__ staged_value,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows
) {
    unsigned long long unique_tokens_count = (unsigned long long)(*unique_count);
    unsigned long long values = unique_tokens_count * kv_heads * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long local = index;
        unsigned long long dim = local % head_dim;
        local /= head_dim;
        unsigned long long kv_head = local % kv_heads;
        unsigned long long unique = local / kv_heads;
        unsigned long long token = unique_tokens[unique];
        unsigned long long cache_row = token % gpu_cache_capacity_rows;
        bool page_table_enabled =
            physical_page_generations != nullptr && physical_page_rows != 0ULL;
        bool gpu_row_is_current = token >= gpu_hot_start_row;
        if (!gpu_row_is_current && page_table_enabled) {
            gpu_row_is_current = physical_page_generations[cache_row] == token;
        }
        bool use_host_tail = host_key_cache != nullptr && !gpu_row_is_current;
        unsigned long long source_row = use_host_tail ? token : cache_row;
        unsigned long long source =
            (source_row * kv_heads + kv_head) * head_dim + dim;
#if defined(LOKAI_HOST_KV_BF16)
        staged_key[index] =
            use_host_tail ? lokai_qsa_read_host(host_key_cache, source) : lokai_qsa_f32_to_bf16_rne(key_cache[source]);
        staged_value[index] =
            use_host_tail ? lokai_qsa_read_host(host_value_cache, source) : lokai_qsa_f32_to_bf16_rne(value_cache[source]);
#else
        const float* selected_key_cache = use_host_tail ? host_key_cache : key_cache;
        const float* selected_value_cache = use_host_tail ? host_value_cache : value_cache;
        staged_key[index] = lokai_qsa_f32_to_bf16_rne(selected_key_cache[source]);
        staged_value[index] = lokai_qsa_f32_to_bf16_rne(selected_value_cache[source]);
#endif
    }
}

__device__ __forceinline__ uint4 lokai_qsa_pack_bf16x8(const float* source) {
    const float4 a = *reinterpret_cast<const float4*>(source);
    const float4 b = *reinterpret_cast<const float4*>(source + 4);
    return make_uint4(
        (unsigned int)lokai_qsa_f32_to_bf16_rne(a.x) | ((unsigned int)lokai_qsa_f32_to_bf16_rne(a.y) << 16U),
        (unsigned int)lokai_qsa_f32_to_bf16_rne(a.z) | ((unsigned int)lokai_qsa_f32_to_bf16_rne(a.w) << 16U),
        (unsigned int)lokai_qsa_f32_to_bf16_rne(b.x) | ((unsigned int)lokai_qsa_f32_to_bf16_rne(b.y) << 16U),
        (unsigned int)lokai_qsa_f32_to_bf16_rne(b.z) | ((unsigned int)lokai_qsa_f32_to_bf16_rne(b.w) << 16U));
}

// Fetch a full aligned transaction per lane, including mapped BF16 RAM. The
// token/page choice and the F32-to-BF16 conversion match the scalar kernel.
extern "C" __global__ void lokai_qwen4exp_qsa_stage_selected_union_vector8_bf16(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ unique_tokens,
    const unsigned int* __restrict__ unique_count,
    unsigned short* __restrict__ staged_key,
    unsigned short* __restrict__ staged_value,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows
) {
    if ((head_dim & 7ULL) != 0ULL) return;
    const unsigned long long head_vectors = head_dim / 8ULL;
    const unsigned long long vectors_per_token = kv_heads * head_vectors;
    const unsigned long long vectors = (unsigned long long)(*unique_count) * vectors_per_token;
    for (unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < vectors; index += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned long long unique = index / vectors_per_token;
        const unsigned long long local = (index % vectors_per_token) * 8ULL;
        const unsigned long long token = unique_tokens[unique];
        const unsigned long long cache_row = token % gpu_cache_capacity_rows;
        bool current = token >= gpu_hot_start_row;
        if (!current && physical_page_generations != nullptr && physical_page_rows != 0ULL)
            current = physical_page_generations[cache_row] == token;
        const bool host = host_key_cache != nullptr && !current;
        const unsigned long long source = (host ? token : cache_row) * kv_heads * head_dim + local;
        uint4 key, value;
#if defined(LOKAI_HOST_KV_BF16)
        if (host) {
            key = *reinterpret_cast<const uint4*>(host_key_cache + source);
            value = *reinterpret_cast<const uint4*>(host_value_cache + source);
        } else {
            key = lokai_qsa_pack_bf16x8(key_cache + source);
            value = lokai_qsa_pack_bf16x8(value_cache + source);
        }
#else
        key = lokai_qsa_pack_bf16x8((host ? host_key_cache : key_cache) + source);
        value = lokai_qsa_pack_bf16x8((host ? host_value_cache : value_cache) + source);
#endif
        reinterpret_cast<uint4*>(staged_key)[index] = key;
        reinterpret_cast<uint4*>(staged_value)[index] = value;
    }
}

// One warp owns a logical token. Page selection is uniform and shared, while
// each lane copies eight adjacent values from each of the two KV heads.
extern "C" __global__ void lokai_qwen4exp_qsa_stage_selected_union_warp_bf16(
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const LokaiHostKv* __restrict__ host_key_cache,
    const LokaiHostKv* __restrict__ host_value_cache,
    const unsigned long long* __restrict__ physical_page_generations,
    const unsigned int* __restrict__ unique_tokens,
    const unsigned int* __restrict__ unique_count,
    unsigned short* __restrict__ staged_key,
    unsigned short* __restrict__ staged_value,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long gpu_hot_start_row,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows
) {
    if (head_dim != 256ULL || kv_heads != 2ULL) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long first = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) / 32ULL;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x / 32ULL;
    const unsigned int count = *unique_count;
    for (unsigned long long unique = first; unique < count; unique += stride) {
        unsigned long long source_row = 0;
        int host = 0;
        if (lane == 0) {
            const unsigned long long token = unique_tokens[unique];
            const unsigned long long cache_row = token % gpu_cache_capacity_rows;
            bool current = token >= gpu_hot_start_row;
            if (!current && physical_page_generations != nullptr && physical_page_rows != 0ULL)
                current = physical_page_generations[cache_row] == token;
            host = host_key_cache != nullptr && !current;
            source_row = host ? token : cache_row;
        }
        source_row = __shfl_sync(0xFFFFFFFFU, source_row, 0);
        host = __shfl_sync(0xFFFFFFFFU, host, 0);
#pragma unroll
        for (unsigned int head = 0; head < 2U; ++head) {
            const unsigned long long source = source_row * 512ULL + head * 256ULL + lane * 8ULL;
            const unsigned long long target = unique * 64ULL + head * 32ULL + lane;
            uint4 key, value;
#if defined(LOKAI_HOST_KV_BF16)
            if (host) {
                key = *reinterpret_cast<const uint4*>(host_key_cache + source);
                value = *reinterpret_cast<const uint4*>(host_value_cache + source);
            } else {
                key = lokai_qsa_pack_bf16x8(key_cache + source);
                value = lokai_qsa_pack_bf16x8(value_cache + source);
            }
#else
            key = lokai_qsa_pack_bf16x8((host ? host_key_cache : key_cache) + source);
            value = lokai_qsa_pack_bf16x8((host ? host_value_cache : value_cache) + source);
#endif
            reinterpret_cast<uint4*>(staged_key)[target] = key;
            reinterpret_cast<uint4*>(staged_value)[target] = value;
        }
    }
}

// A claimed row is consumed only by a subsequent kernel on this stream.
// Duplicate selectors can skip it while its owning warp finishes the copy.
extern "C" __global__ void lokai_qwen4exp_qsa_stage_selected_prefix_bf16(
    const float* key_cache, const float* value_cache,
    const LokaiHostKv* host_key, const LokaiHostKv* host_value,
    const unsigned long long* generations, const unsigned int* ids,
    const unsigned int* counts, unsigned int* valid,
    unsigned short* staged_key, unsigned short* staged_value,
    unsigned long long rows, unsigned long long capacity,
    unsigned long long kv_heads, unsigned long long head_dim,
    unsigned long long hot_start, unsigned long long gpu_rows,
    unsigned long long page_rows, unsigned long long logical_rows
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long warp = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) / 32ULL;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x / 32ULL;
    for (unsigned long long occurrence = warp; occurrence < rows * capacity; occurrence += stride) {
        unsigned long long row = occurrence / capacity;
        if (occurrence % capacity >= counts[row]) continue;
        unsigned int token = ids[occurrence];
        if ((unsigned long long)token >= logical_rows) continue;
        int claim = 0;
        if (lane == 0) claim = atomicCAS(valid + token, 0U, 1U) == 0U;
        claim = __shfl_sync(0xFFFFFFFFU, claim, 0);
        if (!claim) continue;
        unsigned long long cache_row = token % gpu_rows;
        bool current = token >= hot_start;
        if (!current && generations != nullptr && page_rows != 0ULL)
            current = generations[cache_row] == token;
        bool host = host_key != nullptr && !current;
        for (unsigned long long local = lane; local < kv_heads * head_dim; local += 32ULL) {
            unsigned long long source = (host ? token : cache_row) * kv_heads * head_dim + local;
            unsigned long long target = (unsigned long long)token * kv_heads * head_dim + local;
            staged_key[target] = host ? lokai_qsa_read_host(host_key, source)
                : lokai_qsa_f32_to_bf16_rne(key_cache[source]);
            staged_value[target] = host ? lokai_qsa_read_host(host_value, source)
                : lokai_qsa_f32_to_bf16_rne(value_cache[source]);
        }
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_gather_selected_union_rows_bf16(
    const unsigned short* __restrict__ staged_key,
    const unsigned short* __restrict__ staged_value,
    const unsigned int* __restrict__ selected_counts,
    const unsigned int* __restrict__ selected_slots,
    unsigned short* __restrict__ packed_key,
    unsigned short* __restrict__ packed_value_transposed,
    unsigned long long rows,
    unsigned long long selection_capacity,
    unsigned long long kv_heads,
    unsigned long long head_dim
) {
    unsigned long long values =
        rows * kv_heads * selection_capacity * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long local = index;
        unsigned long long dim = local % head_dim;
        local /= head_dim;
        unsigned long long selected = local % selection_capacity;
        local /= selection_capacity;
        unsigned long long kv_head = local % kv_heads;
        unsigned long long row = local / kv_heads;
        unsigned long long batch = row * kv_heads + kv_head;
        unsigned long long key_target =
            (batch * selection_capacity + selected) * head_dim + dim;
        unsigned long long value_target =
            (batch * head_dim + dim) * selection_capacity + selected;
        if (selected >= (unsigned long long)selected_counts[row]) {
            packed_key[key_target] = 0U;
            packed_value_transposed[value_target] = 0U;
            continue;
        }
        unsigned long long occurrence = row * selection_capacity + selected;
        unsigned long long unique = selected_slots[occurrence];
        unsigned long long source =
            (unique * kv_heads + kv_head) * head_dim + dim;
        packed_key[key_target] = staged_key[source];
        packed_value_transposed[value_target] = staged_value[source];
    }
}

// Preserve the exact packed K and transposed V layouts while making both
// global stores contiguous. The 33-column shared stride avoids bank conflicts
// during the V transpose.
extern "C" __global__ void lokai_qwen4exp_qsa_gather_selected_union_rows_tiled_bf16(
    const unsigned short* __restrict__ staged_key,
    const unsigned short* __restrict__ staged_value,
    const unsigned int* __restrict__ selected_counts,
    const unsigned int* __restrict__ selected_slots,
    unsigned short* __restrict__ packed_key,
    unsigned short* __restrict__ packed_value_transposed,
    unsigned long long rows,
    unsigned long long selection_capacity,
    unsigned long long kv_heads,
    unsigned long long head_dim
) {
    constexpr unsigned int selected_tile = 128U;
    constexpr unsigned int dim_tile = 32U;
    __shared__ unsigned short value_tile[selected_tile][dim_tile + 1U];

    unsigned int dim_lane = threadIdx.x & 31U;
    unsigned int selected_lane = threadIdx.x >> 5U;
    unsigned long long selected_base =
        (unsigned long long)blockIdx.x * selected_tile;
    unsigned long long dim_base = (unsigned long long)blockIdx.y * dim_tile;
    unsigned long long batch = (unsigned long long)blockIdx.z;
    unsigned long long row = batch / kv_heads;
    unsigned long long kv_head = batch - row * kv_heads;
    if (row >= rows || kv_head >= kv_heads) return;

    unsigned int count = selected_counts[row];
#pragma unroll
    for (unsigned int phase = 0U; phase < 16U; ++phase) {
        unsigned int local_selected = selected_lane + phase * 8U;
        unsigned long long selected = selected_base + local_selected;
        unsigned long long dim = dim_base + dim_lane;
        unsigned short key_value = 0U;
        unsigned short value_value = 0U;
        if (selected < selection_capacity && selected < (unsigned long long)count &&
            dim < head_dim) {
            unsigned long long occurrence = row * selection_capacity + selected;
            unsigned long long unique = selected_slots[occurrence];
            unsigned long long source =
                (unique * kv_heads + kv_head) * head_dim + dim;
            key_value = staged_key[source];
            value_value = staged_value[source];
        }
        value_tile[local_selected][dim_lane] = value_value;
        if (selected < selection_capacity && dim < head_dim) {
            unsigned long long key_target =
                (batch * selection_capacity + selected) * head_dim + dim;
            packed_key[key_target] = key_value;
        }
    }
    __syncthreads();

#pragma unroll
    for (unsigned int dim_phase = 0U; dim_phase < 4U; ++dim_phase) {
        unsigned int local_dim = selected_lane + dim_phase * 8U;
        unsigned long long dim = dim_base + local_dim;
#pragma unroll
        for (unsigned int selected_phase = 0U; selected_phase < 4U; ++selected_phase) {
            unsigned int local_selected = dim_lane + selected_phase * 32U;
            unsigned long long selected = selected_base + local_selected;
            if (selected < selection_capacity && dim < head_dim) {
                unsigned long long value_target =
                    (batch * head_dim + dim) * selection_capacity + selected;
                packed_value_transposed[value_target] =
                    value_tile[local_selected][local_dim];
            }
        }
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_append_tiered_kv_f32(
    const float* __restrict__ projected_key,
    const float* __restrict__ projected_value,
    const float* __restrict__ key_norm,
    float* __restrict__ gpu_key_cache,
    float* __restrict__ gpu_value_cache,
    LokaiHostKv* __restrict__ host_key_cache,
    LokaiHostKv* __restrict__ host_value_cache,
    unsigned long long* __restrict__ physical_page_generations,
    unsigned long long cache_rows_before,
    unsigned long long rows,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows,
    float rope_theta,
    float epsilon
) {
    unsigned long long work = blockIdx.x;
    unsigned long long row = work / kv_heads;
    unsigned long long head = work - row * kv_heads;
    if (row >= rows || head >= kv_heads || gpu_cache_capacity_rows == 0ULL) return;

    extern __shared__ float reduction[];
    unsigned long long position = cache_rows_before + row;
    unsigned long long gpu_row = position % gpu_cache_capacity_rows;
    unsigned long long source_base = (row * kv_heads + head) * head_dim;
    unsigned long long gpu_base = (gpu_row * kv_heads + head) * head_dim;
    unsigned long long host_base = (position * kv_heads + head) * head_dim;

    float local_sum = 0.0F;
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float key_value = projected_key[source_base + dim];
        float value = projected_value[source_base + dim];
        local_sum += key_value * key_value;
        gpu_value_cache[gpu_base + dim] = value;
        host_value_cache[host_base + dim] = lokai_qsa_store_host(value);
    }
    reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)head_dim + epsilon);
    for (unsigned long long dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
        float value = projected_key[source_base + dim] * inverse * key_norm[dim];
        gpu_key_cache[gpu_base + dim] = value;
        host_key_cache[host_base + dim] = lokai_qsa_store_host(value);
    }
    __syncthreads();

    unsigned long long half = rope_dim / 2ULL;
    for (unsigned long long dim = threadIdx.x; dim < half; dim += blockDim.x) {
        float exponent = (float)(2ULL * dim) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(position, dim) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        float first = gpu_key_cache[gpu_base + dim];
        float second = gpu_key_cache[gpu_base + dim + half];
        float rotated_first = first * cosine - second * sine;
        float rotated_second = second * cosine + first * sine;
        gpu_key_cache[gpu_base + dim] = rotated_first;
        gpu_key_cache[gpu_base + dim + half] = rotated_second;
        host_key_cache[host_base + dim] = lokai_qsa_store_host(rotated_first);
        host_key_cache[host_base + dim + half] = lokai_qsa_store_host(rotated_second);
    }
    __syncthreads();
    if (threadIdx.x == 0U && physical_page_generations != nullptr &&
        physical_page_rows != 0ULL) {
        physical_page_generations[gpu_row] = position;
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_mark_tiered_kv_pages(
    unsigned long long* __restrict__ physical_page_generations,
    unsigned long long cache_rows_before,
    unsigned long long gpu_cache_capacity_rows,
    unsigned long long physical_page_rows,
    unsigned long long rows
) {
    for (unsigned long long row =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         row < rows;
         row += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long position = cache_rows_before + row;
        unsigned long long gpu_row = position % gpu_cache_capacity_rows;
        physical_page_generations[gpu_row] = position;
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_softmax_bf16(
    const float* __restrict__ scores,
    unsigned short* __restrict__ probabilities,
    unsigned long long query_heads,
    unsigned long long selected_count,
    unsigned long long head_dim
) {
    unsigned long long query_head = blockIdx.x;
    unsigned int lane = threadIdx.x;
    if (query_head >= query_heads || blockDim.x != 256U || head_dim == 0ULL) return;

    unsigned long long base = query_head * selected_count;
    __shared__ float warp_values[8];
    __shared__ float maximum;
    __shared__ float denominator;
    float scale = rsqrtf((float)head_dim);

    float local_max = -3.402823466e+38F;
    for (unsigned long long selected = lane;
         selected < selected_count;
         selected += blockDim.x) {
        local_max = fmaxf(local_max, scores[base + selected] * scale);
    }
    local_max = lokai_qsa_warp_max(local_max);
    if ((lane & 31U) == 0U) warp_values[lane >> 5U] = local_max;
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : -3.402823466e+38F;
        value = lokai_qsa_warp_max(value);
        if (lane == 0U) maximum = value;
    }
    __syncthreads();

    float local_sum = 0.0F;
    for (unsigned long long selected = lane;
         selected < selected_count;
         selected += blockDim.x) {
        local_sum += expf(scores[base + selected] * scale - maximum);
    }
    local_sum = lokai_qsa_warp_sum(local_sum);
    if ((lane & 31U) == 0U) warp_values[lane >> 5U] = local_sum;
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_qsa_warp_sum(value);
        if (lane == 0U) denominator = value;
    }
    __syncthreads();

    for (unsigned long long selected = lane;
         selected < selected_count;
         selected += blockDim.x) {
        float probability = denominator > 0.0F
            ? expf(scores[base + selected] * scale - maximum) / denominator
            : 0.0F;
        probabilities[base + selected] = lokai_qsa_f32_to_bf16_rne(probability);
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_softmax_rows_bf16(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ selected_counts,
    unsigned short* __restrict__ probabilities,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long selection_capacity,
    unsigned long long head_dim
) {
    unsigned long long row_head = blockIdx.x;
    unsigned long long row = row_head / heads;
    unsigned int lane = threadIdx.x;
    if (row >= rows || blockDim.x != 256U || head_dim == 0ULL) return;

    unsigned int selected_count = selected_counts[row];
    unsigned long long base = row_head * selection_capacity;
    __shared__ float warp_values[8];
    __shared__ float maximum;
    __shared__ float denominator;
    float scale = rsqrtf((float)head_dim);

    float local_max = -3.402823466e+38F;
    for (unsigned long long selected = lane;
         selected < selected_count;
         selected += blockDim.x) {
        local_max = fmaxf(local_max, scores[base + selected] * scale);
    }
    local_max = lokai_qsa_warp_max(local_max);
    if ((lane & 31U) == 0U) warp_values[lane >> 5U] = local_max;
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : -3.402823466e+38F;
        value = lokai_qsa_warp_max(value);
        if (lane == 0U) maximum = value;
    }
    __syncthreads();

    float local_sum = 0.0F;
    for (unsigned long long selected = lane;
         selected < selected_count;
         selected += blockDim.x) {
        local_sum += expf(scores[base + selected] * scale - maximum);
    }
    local_sum = lokai_qsa_warp_sum(local_sum);
    if ((lane & 31U) == 0U) warp_values[lane >> 5U] = local_sum;
    __syncthreads();
    if (lane < 32U) {
        float value = lane < 8U ? warp_values[lane] : 0.0F;
        value = lokai_qsa_warp_sum(value);
        if (lane == 0U) denominator = value;
    }
    __syncthreads();

    for (unsigned long long selected = lane;
         selected < selection_capacity;
         selected += blockDim.x) {
        float probability = selected < selected_count && denominator > 0.0F
            ? expf(scores[base + selected] * scale - maximum) / denominator
            : 0.0F;
        probabilities[base + selected] = lokai_qsa_f32_to_bf16_rne(probability);
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_gate_scatter_f32(
    const float* __restrict__ grouped_output,
    const float* __restrict__ gate,
    float* __restrict__ output,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim
) {
    unsigned long long values = heads * head_dim;
    for (unsigned long long index =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         index < values;
         index += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long head = index / head_dim;
        unsigned long long dim = index - head * head_dim;
        float gate_value = fminf(60.0F, fmaxf(-60.0F, gate[head * head_dim + dim]));
        float sigmoid = 1.0F / (1.0F + expf(-gate_value));
        output[index] = grouped_output[index] * sigmoid;
    }
}
