// PB1 Q4_K x Q8_1 projection using one vectorized Q4 header load per lane.
// The dot products, accumulation order, and warp reduction match the reference
// Q8 warp-row kernels; only Q4 header reconstruction differs.

__device__ __forceinline__ float lokai_q4_q8_pb1_header_half(unsigned short bits) {
    if ((bits & 0x7C00U) == 0x7C00U) {
        return lokai_f16_to_f32(bits);
    }
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ unsigned int lokai_q4_q8_pb1_header_factors(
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

template<bool Pair>
__device__ __forceinline__ void lokai_q4_q8_pb1_vector_header_warp_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    const unsigned char* __restrict__ second_payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta
) {
    if (q8 == 0 || q8_scales == 0 || payload == 0 || out == 0 ||
        (Pair && second_payload == 0) || batch != 1ULL || rows == 0ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || blockIdx.y != 0U) {
        return;
    }

    unsigned int pair = lane >> 3U;
    unsigned int position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float acc = 0.0f;
    float second_acc = 0.0f;

    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        uint4 header = *(const uint4*)(payload + base);
        float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);
        float dmin = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));
        unsigned int factors = lokai_q4_q8_pb1_header_factors(header, pair);
        float second_d = 0.0f;
        float second_dmin = 0.0f;
        unsigned int second_factors = 0U;
        if (Pair) {
            uint4 second_header = *(const uint4*)(second_payload + base);
            second_d = lokai_q4_q8_pb1_header_half((unsigned short)second_header.x);
            second_dmin = lokai_q4_q8_pb1_header_half(
                (unsigned short)(second_header.x >> 16U)
            );
            second_factors = lokai_q4_q8_pb1_header_factors(second_header, pair);
        }

        unsigned long long packed_offset = base + 16ULL + pair * 32ULL + position;
        unsigned int packed = *(const unsigned int*)(payload + packed_offset);
        int q4_low = (int)(packed & 0x0F0F0F0FU);
        int q4_high = (int)((packed >> 4U) & 0x0F0F0F0FU);
        unsigned int second_packed =
            Pair ? *(const unsigned int*)(second_payload + packed_offset) : 0U;
        int second_q4_low = (int)(second_packed & 0x0F0F0F0FU);
        int second_q4_high = (int)((second_packed >> 4U) & 0x0F0F0F0FU);

        unsigned long long activation_block_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group1 * 32ULL + position
        );
        int sum0 = lokai_dp4a_s32(0x01010101, activation0, 0);
        int sum1 = lokai_dp4a_s32(0x01010101, activation1, 0);
        int dot0 = lokai_dp4a_s32(q4_low, activation0, 0);
        int dot1 = lokai_dp4a_s32(q4_high, activation1, 0);
        float activation_scale0 = q8_scales[block * 8ULL + group0];
        float activation_scale1 = q8_scales[block * 8ULL + group1];
        acc += activation_scale0 *
            (d * (float)(factors & 63U) * (float)dot0 -
             dmin * (float)((factors >> 6U) & 63U) * (float)sum0);
        acc += activation_scale1 *
            (d * (float)((factors >> 12U) & 63U) * (float)dot1 -
             dmin * (float)((factors >> 18U) & 63U) * (float)sum1);
        if (Pair) {
            int second_dot0 = lokai_dp4a_s32(second_q4_low, activation0, 0);
            int second_dot1 = lokai_dp4a_s32(second_q4_high, activation1, 0);
            second_acc += activation_scale0 *
                (second_d * (float)(second_factors & 63U) * (float)second_dot0 -
                 second_dmin * (float)((second_factors >> 6U) & 63U) * (float)sum0);
            second_acc += activation_scale1 *
                (second_d * (float)((second_factors >> 12U) & 63U) * (float)second_dot1 -
                 second_dmin * (float)((second_factors >> 18U) & 63U) * (float)sum1);
        }
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
        if (Pair) {
            second_acc += __shfl_down_sync(0xFFFFFFFFU, second_acc, offset);
        }
    }
    if (lane == 0U) {
        float value = acc;
        if (Pair) {
            value = (value * (1.0f / (1.0f + expf(-value)))) * second_acc;
        }
        lokai_write_axpby(out, row, alpha, value, beta);
    }
}

__device__ __forceinline__ float lokai_q4_q8_pb1_vector_header_row_value(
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
        float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);
        float dmin = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));
        unsigned int factors = lokai_q4_q8_pb1_header_factors(header, pair);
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
        int sum0 = lokai_dp4a_s32(0x01010101, activation0, 0);
        int sum1 = lokai_dp4a_s32(0x01010101, activation1, 0);
        int dot0 = lokai_dp4a_s32(q4_low, activation0, 0);
        int dot1 = lokai_dp4a_s32(q4_high, activation1, 0);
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

extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_f32(
    const signed char* q8,
    const float* q8_scales,
    const unsigned char* payload,
    float* out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta
) {
    lokai_q4_q8_pb1_vector_header_warp_row<false>(
        q8, q8_scales, payload, 0, out, batch, rows, cols, alpha, beta
    );
}

// PB1 down projection with the external residual published by the projection
// warp. Header reconstruction is vectorized, while accumulation, reduction,
// and residual publication remain identical to the exact reference kernel.
extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float residual_scale
) {
    if (q8 == 0 || q8_scales == 0 || payload == 0 || residual == 0 || out == 0 ||
        batch != 1ULL || rows == 0ULL || cols == 0ULL || (cols & 255ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || blockIdx.y != 0U) {
        return;
    }

    float acc = lokai_q4_q8_pb1_vector_header_row_value(
        q8, q8_scales, payload, row, cols
    );
    if (lane == 0U) {
        float projected = alpha * acc;
        out[row] = residual[row] + residual_scale * projected;
    }
}

extern "C" __global__ void lokai_mlf_q4_k_gate_up_silu_q8_1_dp4a_warp_row_f32(
    const signed char* q8,
    const float* q8_scales,
    const unsigned char* gate_payload,
    const unsigned char* up_payload,
    float* out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols
) {
    lokai_q4_q8_pb1_vector_header_warp_row<true>(
        q8, q8_scales, gate_payload, up_payload, out, batch, rows, cols, 1.0f, 0.0f
    );
}

extern "C" __global__ void lokai_mlf_q4_k_q8_1_grouped_flat4_warp_row_f32(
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
    float value = lokai_q4_q8_pb1_vector_header_row_value(
        q8, q8_scales, payload, local_row, cols
    );
    if ((threadIdx.x & 31U) == 0U) {
        joined_out[joined_row] = value;
    }
}
