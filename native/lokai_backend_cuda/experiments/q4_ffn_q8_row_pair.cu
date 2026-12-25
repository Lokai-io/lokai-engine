// PB1 Q4_K x Q8_1 experiment: one warp computes two adjacent output rows.
// Q8 activations/scales are reused while each row retains its own exact DP4A
// and floating-point accumulation order.

__device__ __forceinline__ float lokai_q4_q8_row_pair_half(unsigned short bits) {
    if ((bits & 0x7C00U) == 0x7C00U) {
        return lokai_f16_to_f32(bits);
    }
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ unsigned int lokai_q4_q8_row_pair_factors(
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

template<bool Pair, bool Residual, bool PrecomputedSums>
__device__ __forceinline__ void lokai_q4_q8_row_pair_warp(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    const unsigned char* __restrict__ second_payload,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta,
    float residual_scale
) {
    if (q8 == 0 || q8_scales == 0 || payload == 0 || out == 0 ||
        (Pair && second_payload == 0) || (Residual && residual == 0) ||
        batch != 1ULL || rows == 0ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row0 = 2ULL * (
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp
    );
    if (row0 >= rows || blockIdx.y != 0U) {
        return;
    }
    unsigned long long row1 = row0 + 1ULL;
    bool have_row1 = row1 < rows;

    unsigned int pair = lane >> 3U;
    unsigned int position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long blocks_per_row = cols >> 8U;
    const float* partial_sums = q8_scales + (cols >> 5U);
    unsigned long long row_stride = blocks_per_row * 144ULL;
    unsigned long long row0_base = row0 * row_stride;
    unsigned long long row1_base = row1 * row_stride;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float second_acc0 = 0.0f;
    float second_acc1 = 0.0f;

    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base0 = row0_base + block * 144ULL;
        unsigned long long base1 = row1_base + block * 144ULL;
        uint4 header0 = *(const uint4*)(payload + base0);
        uint4 header1 = have_row1 ? *(const uint4*)(payload + base1) : header0;
        float d0 = lokai_q4_q8_row_pair_half((unsigned short)header0.x);
        float dmin0 = lokai_q4_q8_row_pair_half((unsigned short)(header0.x >> 16U));
        float d1 = lokai_q4_q8_row_pair_half((unsigned short)header1.x);
        float dmin1 = lokai_q4_q8_row_pair_half((unsigned short)(header1.x >> 16U));
        unsigned int factors0 = lokai_q4_q8_row_pair_factors(header0, pair);
        unsigned int factors1 = lokai_q4_q8_row_pair_factors(header1, pair);

        float second_d0 = 0.0f;
        float second_dmin0 = 0.0f;
        float second_d1 = 0.0f;
        float second_dmin1 = 0.0f;
        unsigned int second_factors0 = 0U;
        unsigned int second_factors1 = 0U;
        if (Pair) {
            uint4 second_header0 = *(const uint4*)(second_payload + base0);
            uint4 second_header1 = have_row1
                ? *(const uint4*)(second_payload + base1)
                : second_header0;
            second_d0 = lokai_q4_q8_row_pair_half((unsigned short)second_header0.x);
            second_dmin0 = lokai_q4_q8_row_pair_half(
                (unsigned short)(second_header0.x >> 16U)
            );
            second_d1 = lokai_q4_q8_row_pair_half((unsigned short)second_header1.x);
            second_dmin1 = lokai_q4_q8_row_pair_half(
                (unsigned short)(second_header1.x >> 16U)
            );
            second_factors0 = lokai_q4_q8_row_pair_factors(second_header0, pair);
            second_factors1 = lokai_q4_q8_row_pair_factors(second_header1, pair);
        }

        unsigned long long packed_delta = 16ULL + pair * 32ULL + position;
        unsigned int packed0 = *(const unsigned int*)(payload + base0 + packed_delta);
        unsigned int packed1 = have_row1
            ? *(const unsigned int*)(payload + base1 + packed_delta)
            : packed0;
        int low0 = (int)(packed0 & 0x0F0F0F0FU);
        int high0 = (int)((packed0 >> 4U) & 0x0F0F0F0FU);
        int low1 = (int)(packed1 & 0x0F0F0F0FU);
        int high1 = (int)((packed1 >> 4U) & 0x0F0F0F0FU);
        unsigned int second_packed0 = Pair
            ? *(const unsigned int*)(second_payload + base0 + packed_delta)
            : 0U;
        unsigned int second_packed1 = Pair && have_row1
            ? *(const unsigned int*)(second_payload + base1 + packed_delta)
            : second_packed0;
        int second_low0 = (int)(second_packed0 & 0x0F0F0F0FU);
        int second_high0 = (int)((second_packed0 >> 4U) & 0x0F0F0F0FU);
        int second_low1 = (int)(second_packed1 & 0x0F0F0F0FU);
        int second_high1 = (int)((second_packed1 >> 4U) & 0x0F0F0F0FU);

        unsigned long long activation_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + position
        );
        unsigned long long partial0 =
            ((block * 8ULL + (unsigned long long)group0) << 3U) +
            (unsigned long long)(lane & 7U);
        unsigned long long partial1 =
            ((block * 8ULL + (unsigned long long)group1) << 3U) +
            (unsigned long long)(lane & 7U);
        int sum0 = PrecomputedSums
            ? __float2int_rn(partial_sums[partial0])
            : lokai_dp4a_s32(0x01010101, activation0, 0);
        int sum1 = PrecomputedSums
            ? __float2int_rn(partial_sums[partial1])
            : lokai_dp4a_s32(0x01010101, activation1, 0);
        int dot00 = lokai_dp4a_s32(low0, activation0, 0);
        int dot01 = lokai_dp4a_s32(high0, activation1, 0);
        int dot10 = lokai_dp4a_s32(low1, activation0, 0);
        int dot11 = lokai_dp4a_s32(high1, activation1, 0);
        float activation_scale0 = q8_scales[block * 8ULL + group0];
        float activation_scale1 = q8_scales[block * 8ULL + group1];

#define LOKAI_ROW_PAIR_ACCUM(ACC, D, DMIN, FACTORS, DOT0, DOT1) \
        ACC += activation_scale0 * \
            (D * (float)(FACTORS & 63U) * (float)DOT0 - \
             DMIN * (float)((FACTORS >> 6U) & 63U) * (float)sum0); \
        ACC += activation_scale1 * \
            (D * (float)((FACTORS >> 12U) & 63U) * (float)DOT1 - \
             DMIN * (float)((FACTORS >> 18U) & 63U) * (float)sum1)
        LOKAI_ROW_PAIR_ACCUM(acc0, d0, dmin0, factors0, dot00, dot01);
        if (have_row1) {
            LOKAI_ROW_PAIR_ACCUM(acc1, d1, dmin1, factors1, dot10, dot11);
        }
        if (Pair) {
            int second_dot00 = lokai_dp4a_s32(second_low0, activation0, 0);
            int second_dot01 = lokai_dp4a_s32(second_high0, activation1, 0);
            int second_dot10 = lokai_dp4a_s32(second_low1, activation0, 0);
            int second_dot11 = lokai_dp4a_s32(second_high1, activation1, 0);
            LOKAI_ROW_PAIR_ACCUM(
                second_acc0, second_d0, second_dmin0, second_factors0,
                second_dot00, second_dot01
            );
            if (have_row1) {
                LOKAI_ROW_PAIR_ACCUM(
                    second_acc1, second_d1, second_dmin1, second_factors1,
                    second_dot10, second_dot11
                );
            }
        }
#undef LOKAI_ROW_PAIR_ACCUM
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc0 += __shfl_down_sync(0xFFFFFFFFU, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFU, acc1, offset);
        if (Pair) {
            second_acc0 += __shfl_down_sync(0xFFFFFFFFU, second_acc0, offset);
            second_acc1 += __shfl_down_sync(0xFFFFFFFFU, second_acc1, offset);
        }
    }
    if (lane == 0U) {
        float value0 = acc0;
        if (Pair) {
            value0 = (value0 * (1.0f / (1.0f + expf(-value0)))) * second_acc0;
        }
        if (Residual) {
            out[row0] = residual[row0] + residual_scale * (alpha * value0);
        } else {
            lokai_write_axpby(out, row0, alpha, value0, beta);
        }
        if (have_row1) {
            float value1 = acc1;
            if (Pair) {
                value1 = (value1 * (1.0f / (1.0f + expf(-value1)))) * second_acc1;
            }
            if (Residual) {
                out[row1] = residual[row1] + residual_scale * (alpha * value1);
            } else {
                lokai_write_axpby(out, row1, alpha, value1, beta);
            }
        }
    }
}

extern "C" __global__ void lokai_probe_q4_k_q8_row_pair_f32(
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
    lokai_q4_q8_row_pair_warp<false, false, false>(
        q8, q8_scales, payload, 0, 0, out, batch, rows, cols, alpha, beta, 0.0f
    );
}

extern "C" __global__ void lokai_probe_q4_k_q8_row_pair_residual_f32(
    const signed char* q8,
    const float* q8_scales,
    const unsigned char* payload,
    const float* residual,
    float* out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float residual_scale
) {
    lokai_q4_q8_row_pair_warp<false, true, false>(
        q8, q8_scales, payload, 0, residual, out, batch, rows, cols, alpha,
        0.0f, residual_scale
    );
}

extern "C" __global__ void lokai_probe_q4_k_gate_up_silu_q8_row_pair_f32(
    const signed char* q8,
    const float* q8_scales,
    const unsigned char* gate_payload,
    const unsigned char* up_payload,
    float* out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols
) {
    lokai_q4_q8_row_pair_warp<true, false, false>(
        q8, q8_scales, gate_payload, up_payload, 0, out, batch, rows, cols,
        1.0f, 0.0f, 0.0f
    );
}

extern "C" __global__ void lokai_probe_q4_k_q8_row_pair_partial_sums_f32(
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
    lokai_q4_q8_row_pair_warp<false, false, true>(
        q8, q8_scales, payload, 0, 0, out, batch, rows, cols, alpha, beta, 0.0f
    );
}

extern "C" __global__ void lokai_probe_q4_k_q8_row_pair_partial_sums_residual_f32(
    const signed char* q8,
    const float* q8_scales,
    const unsigned char* payload,
    const float* residual,
    float* out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float residual_scale
) {
    lokai_q4_q8_row_pair_warp<false, true, true>(
        q8, q8_scales, payload, 0, residual, out, batch, rows, cols, alpha,
        0.0f, residual_scale
    );
}

extern "C" __global__ void lokai_probe_q4_k_gate_up_silu_q8_row_pair_partial_sums_f32(
    const signed char* q8,
    const float* q8_scales,
    const unsigned char* gate_payload,
    const unsigned char* up_payload,
    float* out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols
) {
    lokai_q4_q8_row_pair_warp<true, false, true>(
        q8, q8_scales, gate_payload, up_payload, 0, out, batch, rows, cols,
        1.0f, 0.0f, 0.0f
    );
}
