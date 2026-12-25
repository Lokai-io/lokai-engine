// Selected-token attention with online FP32 normalization. Q/K/V remain BF16;
// this is a distinct arithmetic path from rounding normalized probabilities.
template <bool WarpLocal, bool AsyncValue = false>
__device__ __forceinline__ void lokai_qsa_online_rows_bf16_impl(
    const unsigned short* __restrict__ query,
    const unsigned short* __restrict__ keys,
    const unsigned short* __restrict__ values,
    const unsigned int* __restrict__ counts,
    const unsigned int* __restrict__ slots,
    float* __restrict__ output,
    unsigned long long rows, unsigned long long heads, unsigned long long kv_heads,
    unsigned long long capacity, unsigned long long head_dim
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31U;
    const unsigned int warp = tid >> 5U;
    const unsigned long long row = (unsigned long long)blockIdx.z / kv_heads;
    const unsigned long long kv = (unsigned long long)blockIdx.z % kv_heads;
    const unsigned long long qheads = heads / kv_heads;
    const unsigned long long head_base = (unsigned long long)blockIdx.y * 16ULL;
    if (row >= rows || head_dim != 256ULL || blockDim.x != 128U) return;
    __shared__ __align__(32) __nv_bfloat16 q[16 * 264];
    __shared__ __align__(32) __nv_bfloat16 kv_tile[64 * 264];
    __shared__ __align__(32) float products[4 * 256];
    __shared__ __align__(32) __nv_bfloat16 p[16 * 64];
    __shared__ float maximum[16], denominator[16], rescale[16];
    float result[32];
    #pragma unroll
    for (unsigned int j = 0; j < 32; ++j) result[j] = 0.0f;
    if (tid < 16U) { maximum[tid] = -3.402823466e+38F; denominator[tid] = 0.0f; }
    for (unsigned int i = tid; i < 16U * 32U; i += 128U) {
        const unsigned int h = i / 32U, d = i % 32U;
        uint4 value = make_uint4(0U, 0U, 0U, 0U);
        if (head_base + h < qheads) {
            value = *reinterpret_cast<const uint4*>(query +
                (row * heads + kv * qheads + head_base + h) * 256ULL + d * 8U);
        }
        reinterpret_cast<uint4*>(q)[h * 33U + d] = value;
    }
    __syncthreads();
    const unsigned int count = counts[row];
    for (unsigned int first = 0; first < count; first += 64U) {
        for (unsigned int i = tid; i < 64U * 32U; i += 128U) {
            const unsigned int k = i / 32U, d = i % 32U;
            uint4 value = make_uint4(0U, 0U, 0U, 0U);
            if (first + k < count) {
                const unsigned int slot = slots[row * capacity + first + k];
                value = *reinterpret_cast<const uint4*>(keys +
                    ((unsigned long long)slot * kv_heads + kv) * 256ULL + d * 8U);
            }
            reinterpret_cast<uint4*>(kv_tile)[k * 33U + d] = value;
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> dot;
        nvcuda::wmma::fill_fragment(dot, 0.0f);
        #pragma unroll
        for (unsigned int d = 0; d < 256U; d += 16U) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b;
            nvcuda::wmma::load_matrix_sync(a, q + d, 264);
            nvcuda::wmma::load_matrix_sync(b, kv_tile + warp * 16U * 264U + d, 264);
            nvcuda::wmma::mma_sync(dot, a, b, dot);
        }
        nvcuda::wmma::store_matrix_sync(products + warp * 256U, dot, 16, nvcuda::wmma::mem_row_major);
        __syncthreads();
#if __CUDA_ARCH__ >= 800
        if (AsyncValue) {
            // QK is finished with the shared tile. Stage V while the same CTA
            // computes softmax from the separate score buffer.
            for (unsigned int i = tid; i < 64U * 32U; i += 128U) {
                const unsigned int k = i / 32U, d = i % 32U;
                const bool valid = first + k < count;
                const unsigned int slot = valid ? slots[row * capacity + first + k] : 0U;
                const auto* source = values + ((unsigned long long)slot * kv_heads + kv) * 256ULL + d * 8U;
                const unsigned int destination = (unsigned int)__cvta_generic_to_shared(
                    reinterpret_cast<uint4*>(kv_tile) + k * 33U + d);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                    :: "r"(destination), "l"(source), "r"(valid ? 16 : 0) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
#endif
        const unsigned int h = tid / 8U, sublane = tid % 8U;
        float local_max = -3.402823466e+38F;
        #pragma unroll
        for (unsigned int j = 0; j < 8U; ++j) {
            const unsigned int k = sublane + j * 8U;
            if (first + k < count) local_max = fmaxf(local_max,
                products[(k / 16U) * 256U + h * 16U + k % 16U] * 0.0625f);
        }
        #pragma unroll
        for (unsigned int delta = 4U; delta; delta >>= 1U)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, delta, 8));
        const float next_max = fmaxf(maximum[h], local_max);
        const float alpha = denominator[h] == 0.0f ? 0.0f : expf(maximum[h] - next_max);
        float sum = 0.0f;
        #pragma unroll
        for (unsigned int j = 0; j < 8U; ++j) {
            const unsigned int k = sublane + j * 8U;
            const float value = first + k < count ? expf(
                products[(k / 16U) * 256U + h * 16U + k % 16U] * 0.0625f - next_max) : 0.0f;
            reinterpret_cast<unsigned short*>(p)[h * 64U + k] = lokai_qsa_f32_to_bf16_rne(value);
            sum += value;
        }
        #pragma unroll
        for (unsigned int delta = 4U; delta; delta >>= 1U)
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, delta, 8);
        if (sublane == 0U) {
            denominator[h] = denominator[h] * alpha + sum;
            maximum[h] = next_max;
            rescale[h] = alpha;
        }
#if __CUDA_ARCH__ >= 800
        if (AsyncValue) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        } else
#endif
        for (unsigned int i = tid; i < 64U * 32U; i += 128U) {
            const unsigned int k = i / 32U, d = i % 32U;
            uint4 value = make_uint4(0U, 0U, 0U, 0U);
            if (first + k < count) {
                const unsigned int slot = slots[row * capacity + first + k];
                value = *reinterpret_cast<const uint4*>(values +
                    ((unsigned long long)slot * kv_heads + kv) * 256ULL + d * 8U);
            }
            reinterpret_cast<uint4*>(kv_tile)[k * 33U + d] = value;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int group = 0; group < 4U; ++group) {
            const unsigned int dim = group * 64U + warp * 16U;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> weighted;
            nvcuda::wmma::fill_fragment(weighted, 0.0f);
            #pragma unroll
            for (unsigned int k = 0; k < 64U; k += 16U) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b;
                nvcuda::wmma::load_matrix_sync(a, p + k, 64);
                nvcuda::wmma::load_matrix_sync(b, kv_tile + k * 264U + dim, 264);
                nvcuda::wmma::mma_sync(weighted, a, b, weighted);
            }
            nvcuda::wmma::store_matrix_sync(products + warp * 256U, weighted, 16, nvcuda::wmma::mem_row_major);
            if (WarpLocal) {
                // Each warp owns its value tile and only reads its own WMMA output.
                __syncwarp();
                #pragma unroll
                for (unsigned int j = 0; j < 8U; ++j) {
                    const unsigned int index = j * 32U + lane, head = index / 16U;
                    result[group * 8U + j] = result[group * 8U + j] * rescale[head]
                        + products[warp * 256U + index];
                }
                __syncwarp();
            } else {
                __syncthreads();
                #pragma unroll
                for (unsigned int j = 0; j < 32U; ++j) {
                    const unsigned int index = j * 128U + tid;
                    const unsigned int head = index / 256U, d = index % 256U;
                    if (d / 64U == group) result[j] = result[j] * rescale[head]
                        + products[(d % 64U / 16U) * 256U + head * 16U + d % 16U];
                }
                __syncthreads();
            }
        }
        if (WarpLocal) __syncthreads();
    }
    #pragma unroll
    for (unsigned int j = 0; j < 32U; ++j) {
        const unsigned int index = WarpLocal ? (j % 8U) * 32U + lane : j * 128U + tid;
        const unsigned int head = WarpLocal ? index / 16U : index / 256U;
        const unsigned int d = WarpLocal ? (j / 8U) * 64U + warp * 16U + index % 16U : index % 256U;
        if (head_base + head < qheads) output[
            (row * heads + kv * qheads + head_base + head) * 256ULL + d]
            = denominator[head] > 0.0f ? result[j] / denominator[head] : 0.0f;
    }
}

#define LOKAI_QSA_ONLINE_ENTRY(name, warp_local, async_value) \
extern "C" __global__ void name( \
    const unsigned short* __restrict__ query, const unsigned short* __restrict__ keys, \
    const unsigned short* __restrict__ values, const unsigned int* __restrict__ counts, \
    const unsigned int* __restrict__ slots, float* __restrict__ output, \
    unsigned long long rows, unsigned long long heads, unsigned long long kv_heads, \
    unsigned long long capacity, unsigned long long head_dim \
) { \
    lokai_qsa_online_rows_bf16_impl<warp_local, async_value>(query, keys, values, counts, slots, output, \
        rows, heads, kv_heads, capacity, head_dim); \
}
LOKAI_QSA_ONLINE_ENTRY(lokai_qwen4exp_qsa_online_rows_bf16, false, false)
LOKAI_QSA_ONLINE_ENTRY(lokai_qwen4exp_qsa_online_rows_warp_local_bf16, true, false)
LOKAI_QSA_ONLINE_ENTRY(lokai_qwen4exp_qsa_online_rows_async_value_bf16, true, true)
#undef LOKAI_QSA_ONLINE_ENTRY

__device__ __forceinline__ void lokai_qsa_mma16x8_bf16(
    float (&c)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Eight GQA heads need an m16n8 tile, not a padded m16n16 tile. Keep the
// weighted-value fragments in registers across selected-token tiles.
extern "C" __global__ void lokai_qwen4exp_qsa_online_rows_eight_heads_bf16(
    const unsigned short* __restrict__ query, const unsigned short* __restrict__ keys,
    const unsigned short* __restrict__ values, const unsigned int* __restrict__ counts,
    const unsigned int* __restrict__ slots, float* __restrict__ output,
    unsigned long long rows, unsigned long long heads, unsigned long long kv_heads,
    unsigned long long capacity, unsigned long long head_dim
) {
    if (kv_heads == 0 || heads != 8ULL * kv_heads || head_dim != 256ULL || blockDim.x != 128U) return;
    const unsigned int tid = threadIdx.x, lane = tid & 31U, warp = tid >> 5U;
    const unsigned int group = lane >> 2U, sub = lane & 3U;
    const unsigned long long row = (unsigned long long)blockIdx.z / kv_heads;
    const unsigned long long kv = (unsigned long long)blockIdx.z % kv_heads;
    if (row >= rows || blockIdx.y != 0U) return;
    __shared__ __align__(32) unsigned short q[8 * 264], tile[64 * 264], p[8 * 64];
    __shared__ float scores[64 * 8], maximum[8], denominator[8], rescale[8];
    float result[4][4] = {};
    if (tid < 8U) { maximum[tid] = -3.402823466e+38F; denominator[tid] = 0.0f; }
    for (unsigned int i = tid; i < 8U * 32U; i += 128U) {
        const unsigned int h = i / 32U, d = i % 32U;
        reinterpret_cast<uint4*>(q)[h * 33U + d] = *reinterpret_cast<const uint4*>(
            query + (row * heads + kv * 8ULL + h) * 256ULL + d * 8U);
    }
    __syncthreads();
    const unsigned int count = counts[row];
    for (unsigned int first = 0; first < count; first += 64U) {
        for (unsigned int i = tid; i < 64U * 32U; i += 128U) {
            const unsigned int k = i / 32U, d = i % 32U;
            uint4 value = make_uint4(0U, 0U, 0U, 0U);
            if (first + k < count) {
                const unsigned int slot = slots[row * capacity + first + k];
                value = *reinterpret_cast<const uint4*>(keys +
                    ((unsigned long long)slot * kv_heads + kv) * 256ULL + d * 8U);
            }
            reinterpret_cast<uint4*>(tile)[k * 33U + d] = value;
        }
        __syncthreads();
        float dot[4] = {};
        #pragma unroll
        for (unsigned int d = 0; d < 256U; d += 16U) {
            unsigned int a[4], b[2];
            #pragma unroll
            for (unsigned int i = 0; i < 4U; ++i)
                a[i] = *reinterpret_cast<const unsigned int*>(tile +
                    (warp * 16U + group + (i & 1U) * 8U) * 264U + d + sub * 2U + (i >> 1U) * 8U);
            b[0] = *reinterpret_cast<const unsigned int*>(q + group * 264U + d + sub * 2U);
            b[1] = *reinterpret_cast<const unsigned int*>(q + group * 264U + d + sub * 2U + 8U);
            lokai_qsa_mma16x8_bf16(dot, a, b);
        }
        #pragma unroll
        for (unsigned int i = 0; i < 4U; ++i)
            scores[(warp * 16U + group + (i >> 1U) * 8U) * 8U + sub * 2U + (i & 1U)] = dot[i];
        __syncthreads();
        if (tid < 64U) {
            const unsigned int h = tid / 8U, s = tid % 8U;
            float local_max = -3.402823466e+38F;
            #pragma unroll
            for (unsigned int j = 0; j < 8U; ++j) {
                const unsigned int k = s + j * 8U;
                if (first + k < count) local_max = fmaxf(local_max, scores[k * 8U + h] * 0.0625f);
            }
            #pragma unroll
            for (unsigned int delta = 4U; delta; delta >>= 1U)
                local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, delta, 8));
            const float next = fmaxf(maximum[h], local_max);
            const float alpha = denominator[h] == 0.0f ? 0.0f : expf(maximum[h] - next);
            float sum = 0.0f;
            #pragma unroll
            for (unsigned int j = 0; j < 8U; ++j) {
                const unsigned int k = s + j * 8U;
                const float v = first + k < count ? expf(scores[k * 8U + h] * 0.0625f - next) : 0.0f;
                p[h * 64U + k] = lokai_qsa_f32_to_bf16_rne(v);
                sum += v;
            }
            #pragma unroll
            for (unsigned int delta = 4U; delta; delta >>= 1U)
                sum += __shfl_xor_sync(0xFFFFFFFFU, sum, delta, 8);
            if (s == 0U) {
                maximum[h] = next; denominator[h] = denominator[h] * alpha + sum; rescale[h] = alpha;
            }
        }
        for (unsigned int i = tid; i < 64U * 32U; i += 128U) {
            const unsigned int k = i / 32U, d = i % 32U;
            uint4 value = make_uint4(0U, 0U, 0U, 0U);
            if (first + k < count) {
                const unsigned int slot = slots[row * capacity + first + k];
                value = *reinterpret_cast<const uint4*>(values +
                    ((unsigned long long)slot * kv_heads + kv) * 256ULL + d * 8U);
            }
            reinterpret_cast<uint4*>(tile)[k * 33U + d] = value;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int chunk = 0; chunk < 4U; ++chunk) {
            const unsigned int dim = chunk * 64U + warp * 16U;
            float weighted[4] = {};
            #pragma unroll
            for (unsigned int k = 0; k < 64U; k += 16U) {
                unsigned int a[4], b[2];
                #pragma unroll
                for (unsigned int i = 0; i < 4U; ++i) {
                    const unsigned int feature = dim + group + (i & 1U) * 8U;
                    const unsigned int key = k + sub * 2U + (i >> 1U) * 8U;
                    a[i] = (unsigned int)tile[key * 264U + feature]
                        | ((unsigned int)tile[(key + 1U) * 264U + feature] << 16U);
                }
                b[0] = *reinterpret_cast<const unsigned int*>(p + group * 64U + k + sub * 2U);
                b[1] = *reinterpret_cast<const unsigned int*>(p + group * 64U + k + sub * 2U + 8U);
                lokai_qsa_mma16x8_bf16(weighted, a, b);
            }
            #pragma unroll
            for (unsigned int i = 0; i < 4U; ++i)
                result[chunk][i] = result[chunk][i] * rescale[sub * 2U + (i & 1U)] + weighted[i];
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned int chunk = 0; chunk < 4U; ++chunk) {
        #pragma unroll
        for (unsigned int i = 0; i < 4U; ++i) {
            const unsigned int h = sub * 2U + (i & 1U);
            const unsigned int d = chunk * 64U + warp * 16U + group + (i >> 1U) * 8U;
            output[(row * heads + kv * 8ULL + h) * 256ULL + d] =
                denominator[h] > 0.0f ? result[chunk][i] / denominator[h] : 0.0f;
        }
    }
}
