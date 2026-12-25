// Exact PB1 grouped Q4_K x Q8 attention projection probe.
// The candidate flattens up to four joined output ranges into one launch while
// preserving the production vector-header DP4A accumulation order per row.

__device__ __forceinline__ float lokai_probe_f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000U)) << 16U;
    unsigned int exp = (unsigned int)((h >> 10U) & 0x1FU);
    unsigned int mant = (unsigned int)(h & 0x03FFU);
    unsigned int out;
    if (exp == 0U) {
        if (mant == 0U) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1U;
                --e;
            }
            mant &= 0x03FFU;
            out = sign | ((unsigned int)(e + 127) << 23U) | (mant << 13U);
        }
    } else if (exp == 31U) {
        out = sign | 0x7F800000U | (mant << 13U);
    } else {
        out = sign | ((exp - 15U + 127U) << 23U) | (mant << 13U);
    }
    return __uint_as_float(out);
}

__device__ __forceinline__ int lokai_probe_dp4a(
    int left,
    int right,
    int accumulator
) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(result)
        : "r"(left), "r"(right), "r"(accumulator));
    return result;
}

__device__ __forceinline__ float lokai_probe_header_half(unsigned short bits) {
    if ((bits & 0x7C00U) == 0x7C00U) {
        return lokai_probe_f16_to_f32(bits);
    }
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ unsigned int lokai_probe_header_factors(
    uint4 header,
    unsigned int pair
) {
    unsigned int shift = (pair & 1U) << 4U;
    unsigned int scales = header.y >> shift;
    unsigned int minimums = header.z >> shift;
    unsigned int scale0;
    unsigned int scale1;
    unsigned int minimum0;
    unsigned int minimum1;
    if (pair < 2U) {
        scale0 = scales & 63U;
        scale1 = (scales >> 8U) & 63U;
        minimum0 = minimums & 63U;
        minimum1 = (minimums >> 8U) & 63U;
    } else {
        unsigned int mixed = header.w >> shift;
        scale0 = (mixed & 15U) | ((scales >> 2U) & 48U);
        scale1 = ((mixed >> 8U) & 15U) | ((scales >> 10U) & 48U);
        minimum0 = ((mixed >> 4U) & 15U) | ((minimums >> 2U) & 48U);
        minimum1 = ((mixed >> 12U) & 15U) | ((minimums >> 10U) & 48U);
    }
    return scale0 | (minimum0 << 6U) | (scale1 << 12U) | (minimum1 << 18U);
}

__device__ __forceinline__ float lokai_probe_q4_q8_vector_header_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    unsigned long long row,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int pair = lane >> 3U;
    unsigned int position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float acc = 0.0f;

    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        uint4 header = *(const uint4*)(payload + base);
        float d = lokai_probe_header_half((unsigned short)header.x);
        float dmin = lokai_probe_header_half((unsigned short)(header.x >> 16U));
        unsigned int factors = lokai_probe_header_factors(header, pair);
        unsigned long long packed_offset = base + 16ULL + pair * 32ULL + position;
        unsigned int packed = *(const unsigned int*)(payload + packed_offset);
        int q4_low = (int)(packed & 0x0F0F0F0FU);
        int q4_high = (int)((packed >> 4U) & 0x0F0F0F0FU);
        unsigned long long activation_block_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group1 * 32ULL + position
        );
        int sum0 = lokai_probe_dp4a(0x01010101, activation0, 0);
        int sum1 = lokai_probe_dp4a(0x01010101, activation1, 0);
        int dot0 = lokai_probe_dp4a(q4_low, activation0, 0);
        int dot1 = lokai_probe_dp4a(q4_high, activation1, 0);
        float activation_scale0 = q8_scales[block * 8ULL + group0];
        float activation_scale1 = q8_scales[block * 8ULL + group1];
        acc += activation_scale0 *
            (d * (float)(factors & 63U) * (float)dot0 -
             dmin * (float)((factors >> 6U) & 63U) * (float)sum0);
        acc += activation_scale1 *
            (d * (float)((factors >> 12U) & 63U) * (float)dot1 -
             dmin * (float)((factors >> 18U) & 63U) * (float)sum1);
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    return acc;
}

extern "C" __global__ void lokai_probe_quantize_q8_1_f32(
    const float* __restrict__ x,
    signed char* __restrict__ q8,
    float* __restrict__ q8_scales,
    unsigned long long value_count
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long group =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block + warp;
    unsigned long long index = group * 32ULL + lane;
    if (index >= value_count) {
        return;
    }
    float value = x[index];
    float maximum = fabsf(value);
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        maximum = fmaxf(maximum, __shfl_down_sync(0xFFFFFFFFU, maximum, offset));
    }
    maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
    float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
    int quantized = scale > 0.0f ? __float2int_rn(value / scale) : 0;
    quantized = max(-127, min(127, quantized));
    q8[index] = (signed char)quantized;
    if (lane == 0U) {
        q8_scales[group] = scale;
    }
}

extern "C" __global__ void lokai_probe_q4_k_q8_vector_headers_warp_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block + warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }
    float value = lokai_probe_q4_q8_vector_header_row(
        q8, q8_scales, payload, row, cols
    );
    if ((threadIdx.x & 31U) == 0U) {
        out[row] = value;
    }
}

extern "C" __global__ void lokai_probe_q4_k_q8_grouped_flat4_warp_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload0,
    const unsigned char* __restrict__ payload1,
    const unsigned char* __restrict__ payload2,
    const unsigned char* __restrict__ payload3,
    float* __restrict__ joined_out,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long projection_count,
    unsigned long long cols
) {
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long joined_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block + warp;
    unsigned long long prefix1 = rows0;
    unsigned long long prefix2 = prefix1 + rows1;
    unsigned long long prefix3 = prefix2 + rows2;
    unsigned long long total = prefix3 + rows3;
    if (joined_row >= total || projection_count < 2ULL || projection_count > 4ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    const unsigned char* payload;
    unsigned long long local_row;
    if (joined_row < prefix1) {
        payload = payload0;
        local_row = joined_row;
    } else if (joined_row < prefix2) {
        payload = payload1;
        local_row = joined_row - prefix1;
    } else if (joined_row < prefix3) {
        payload = payload2;
        local_row = joined_row - prefix2;
    } else {
        payload = payload3;
        local_row = joined_row - prefix3;
    }
    if (payload == 0) {
        return;
    }
    float value = lokai_probe_q4_q8_vector_header_row(
        q8, q8_scales, payload, local_row, cols
    );
    if ((threadIdx.x & 31U) == 0U) {
        joined_out[joined_row] = value;
    }
}
