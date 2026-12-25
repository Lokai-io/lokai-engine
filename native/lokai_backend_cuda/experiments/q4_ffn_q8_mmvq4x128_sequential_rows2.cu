// PB1 Q4_K x Q8_1 FFN candidate that executes two adjacent output rows
// sequentially in one CTA. Each row retains the qualified 4x128 DP4A and F32
// accumulation order while the activation remains hot across the CTA lifetime.

template<bool Pair, bool Residual>
__device__ __forceinline__ void lokai_probe_q4_q8_mmvq4x128_sequential_rows2(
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
    unsigned int pair = sublane >> 2U;
    unsigned int quartet = sublane & 3U;
    unsigned int position0 = quartet << 2U;
    unsigned int position1 = position0 + 16U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long row_stride = blocks_per_row * 144ULL;
    unsigned long long first_row = (unsigned long long)blockIdx.x << 1U;
    __shared__ float partial[4];
    __shared__ float second_partial[4];

#pragma unroll 1
    for (unsigned int row_slot = 0U; row_slot < 2U; ++row_slot) {
        unsigned long long row = first_row + (unsigned long long)row_slot;
        if (row >= rows) {
            break;
        }
        unsigned long long row_base = row * row_stride;
        float acc = 0.0f;
        float second_acc = 0.0f;

        for (unsigned long long block = (unsigned long long)block_slot;
             block < blocks_per_row; block += 8ULL) {
            unsigned long long base = row_base + block * 144ULL;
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
            float scale0 = q8_scales[block * 8ULL + group0];
            float scale1 = q8_scales[block * 8ULL + group1];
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

#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
            if (Pair) {
                second_acc += __shfl_down_sync(0xFFFFFFFFU, second_acc, offset);
            }
        }
        if (lane == 0U) {
            partial[warp] = acc;
            if (Pair) {
                second_partial[warp] = second_acc;
            }
        }
        __syncthreads();

        if (warp == 0U) {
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
        __syncthreads();
    }
}

extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32(
    const signed char* q8, const float* q8_scales, const unsigned char* payload,
    const float* residual, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha,
    float residual_scale
) {
    lokai_probe_q4_q8_mmvq4x128_sequential_rows2<false, true>(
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
    lokai_probe_q4_q8_mmvq4x128_sequential_rows2<true, false>(
        q8, q8_scales, gate_payload, up_payload, 0, out, batch, rows, cols,
        1.0f, 0.0f, 0.0f
    );
}
