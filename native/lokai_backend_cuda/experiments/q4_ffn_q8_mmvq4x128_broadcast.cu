// MMVQ FFN candidate that removes redundant invariant loads within each
// 16-thread Q4_K block owner. Header values, pair factors, and Q8 scales are
// elected once and broadcast bit-for-bit; packed Q4/Q8 work remains lane-local.

template<bool Pair, bool Residual>
__device__ __forceinline__ void lokai_probe_q4_q8_mmvq4x128_row(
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
        batch != 1ULL || rows == 0ULL || cols == 0ULL ||
        (cols & 255ULL) != 0ULL || blockDim.x != 128U || blockIdx.y != 0U) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5U;
    unsigned int block_slot = tid >> 4U;
    unsigned int sublane = tid & 15U;
    unsigned int half_base = lane & 16U;
    unsigned int half_mask = half_base == 0U ? 0x0000FFFFU : 0xFFFF0000U;
    unsigned int pair = sublane >> 2U;
    unsigned int quartet = sublane & 3U;
    unsigned int pair_source_lane = half_base + (pair << 2U);
    unsigned int position0 = quartet << 2U;
    unsigned int position1 = position0 + 16U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long row = (unsigned long long)blockIdx.x;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long row_base = row * blocks_per_row * 144ULL;
    float acc = 0.0f;
    float second_acc = 0.0f;

    if (row < rows) {
        for (unsigned long long block = (unsigned long long)block_slot;
             block < blocks_per_row; block += 8ULL) {
            unsigned long long base = row_base + block * 144ULL;
            uint4 header = {0U, 0U, 0U, 0U};
            if (sublane == 0U) {
                header = *(const uint4*)(payload + base);
            }
            header.x = __shfl_sync(half_mask, header.x, half_base);
            header.y = __shfl_sync(half_mask, header.y, half_base);
            header.z = __shfl_sync(half_mask, header.z, half_base);
            header.w = __shfl_sync(half_mask, header.w, half_base);
            float d = 0.0f;
            float dmin = 0.0f;
            if (sublane == 0U) {
                d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);
                dmin = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));
            }
            d = __shfl_sync(half_mask, d, half_base);
            dmin = __shfl_sync(half_mask, dmin, half_base);
            unsigned int factors = quartet == 0U
                ? lokai_q4_q8_pb1_header_factors(header, pair)
                : 0U;
            factors = __shfl_sync(half_mask, factors, pair_source_lane);

            float second_d = 0.0f;
            float second_dmin = 0.0f;
            unsigned int second_factors = 0U;
            if (Pair) {
                uint4 second_header = {0U, 0U, 0U, 0U};
                if (sublane == 0U) {
                    second_header = *(const uint4*)(second_payload + base);
                }
                second_header.x = __shfl_sync(half_mask, second_header.x, half_base);
                second_header.y = __shfl_sync(half_mask, second_header.y, half_base);
                second_header.z = __shfl_sync(half_mask, second_header.z, half_base);
                second_header.w = __shfl_sync(half_mask, second_header.w, half_base);
                if (sublane == 0U) {
                    second_d = lokai_q4_q8_pb1_header_half(
                        (unsigned short)second_header.x
                    );
                    second_dmin = lokai_q4_q8_pb1_header_half(
                        (unsigned short)(second_header.x >> 16U)
                    );
                }
                second_d = __shfl_sync(half_mask, second_d, half_base);
                second_dmin = __shfl_sync(half_mask, second_dmin, half_base);
                second_factors = quartet == 0U
                    ? lokai_q4_q8_pb1_header_factors(second_header, pair)
                    : 0U;
                second_factors = __shfl_sync(
                    half_mask, second_factors, pair_source_lane
                );
            }

            unsigned long long packed_base = base + 16ULL + pair * 32ULL;
            unsigned int packed0 = *(const unsigned int*)(payload + packed_base + position0);
            unsigned int packed1 = *(const unsigned int*)(payload + packed_base + position1);
            int q4_low0 = (int)(packed0 & 0x0F0F0F0FU);
            int q4_low1 = (int)(packed1 & 0x0F0F0F0FU);
            int q4_high0 = (int)((packed0 >> 4U) & 0x0F0F0F0FU);
            int q4_high1 = (int)((packed1 >> 4U) & 0x0F0F0F0FU);

            unsigned int second_packed0 = Pair
                ? *(const unsigned int*)(second_payload + packed_base + position0)
                : 0U;
            unsigned int second_packed1 = Pair
                ? *(const unsigned int*)(second_payload + packed_base + position1)
                : 0U;
            int second_low0 = (int)(second_packed0 & 0x0F0F0F0FU);
            int second_low1 = (int)(second_packed1 & 0x0F0F0F0FU);
            int second_high0 = (int)((second_packed0 >> 4U) & 0x0F0F0F0FU);
            int second_high1 = (int)((second_packed1 >> 4U) & 0x0F0F0F0FU);

            unsigned long long activation_base = block << 8U;
            unsigned long long activation_group0 =
                activation_base + (unsigned long long)group0 * 32ULL;
            unsigned long long activation_group1 =
                activation_base + (unsigned long long)group1 * 32ULL;
            int activation00 = *(const int*)(q8 + activation_group0 + position0);
            int activation01 = *(const int*)(q8 + activation_group0 + position1);
            int activation10 = *(const int*)(q8 + activation_group1 + position0);
            int activation11 = *(const int*)(q8 + activation_group1 + position1);

            int sum0 = lokai_dp4a_s32(0x01010101, activation00, 0);
            sum0 = lokai_dp4a_s32(0x01010101, activation01, sum0);
            int sum1 = lokai_dp4a_s32(0x01010101, activation10, 0);
            sum1 = lokai_dp4a_s32(0x01010101, activation11, sum1);
            int dot0 = lokai_dp4a_s32(q4_low0, activation00, 0);
            dot0 = lokai_dp4a_s32(q4_low1, activation01, dot0);
            int dot1 = lokai_dp4a_s32(q4_high0, activation10, 0);
            dot1 = lokai_dp4a_s32(q4_high1, activation11, dot1);
            float scale0 = quartet == 0U ? q8_scales[block * 8ULL + group0] : 0.0f;
            float scale1 = quartet == 0U ? q8_scales[block * 8ULL + group1] : 0.0f;
            scale0 = __shfl_sync(half_mask, scale0, pair_source_lane);
            scale1 = __shfl_sync(half_mask, scale1, pair_source_lane);
            acc += scale0 *
                (d * (float)(factors & 63U) * (float)dot0 -
                 dmin * (float)((factors >> 6U) & 63U) * (float)sum0);
            acc += scale1 *
                (d * (float)((factors >> 12U) & 63U) * (float)dot1 -
                 dmin * (float)((factors >> 18U) & 63U) * (float)sum1);

            if (Pair) {
                int second_dot0 = lokai_dp4a_s32(second_low0, activation00, 0);
                second_dot0 = lokai_dp4a_s32(second_low1, activation01, second_dot0);
                int second_dot1 = lokai_dp4a_s32(second_high0, activation10, 0);
                second_dot1 = lokai_dp4a_s32(second_high1, activation11, second_dot1);
                second_acc += scale0 *
                    (second_d * (float)(second_factors & 63U) * (float)second_dot0 -
                     second_dmin * (float)((second_factors >> 6U) & 63U) * (float)sum0);
                second_acc += scale1 *
                    (second_d * (float)((second_factors >> 12U) & 63U) *
                         (float)second_dot1 -
                     second_dmin * (float)((second_factors >> 18U) & 63U) *
                         (float)sum1);
            }
        }
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
        if (Pair) {
            second_acc += __shfl_down_sync(0xFFFFFFFFU, second_acc, offset);
        }
    }
    __shared__ float partial[4];
    __shared__ float second_partial[4];
    if (lane == 0U) {
        partial[warp] = acc;
        if (Pair) {
            second_partial[warp] = second_acc;
        }
    }
    __syncthreads();

    if (warp != 0U || row >= rows) {
        return;
    }
    acc = lane < 4U ? partial[lane] : 0.0f;
    second_acc = Pair && lane < 4U ? second_partial[lane] : 0.0f;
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
        if (Residual) {
            out[row] = residual[row] + residual_scale * (alpha * value);
        } else {
            lokai_write_axpby(out, row, alpha, value, beta);
        }
    }
}

extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32(
    const signed char* q8, const float* q8_scales, const unsigned char* payload,
    const float* residual, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha,
    float residual_scale
) {
    lokai_probe_q4_q8_mmvq4x128_row<false, true>(
        q8, q8_scales, payload, 0, residual, out, batch, rows, cols, alpha, 0.0f,
        residual_scale
    );
}

extern "C" __global__ void lokai_mlf_q4_k_gate_up_silu_q8_1_dp4a_warp_row_f32(
    const signed char* q8, const float* q8_scales,
    const unsigned char* gate_payload, const unsigned char* up_payload,
    float* out, unsigned long long batch, unsigned long long rows,
    unsigned long long cols
) {
    lokai_probe_q4_q8_mmvq4x128_row<true, false>(
        q8, q8_scales, gate_payload, up_payload, 0, out, batch, rows, cols,
        1.0f, 0.0f, 0.0f
    );
}
