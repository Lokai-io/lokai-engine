// PB1 Q4_K x Q8_1 experiment: multiple warps cooperate on one output row.
// The current production kernel assigns one warp per row. This candidate
// splits the K dimension across warps and joins their partials once per row.

template<bool Pair, bool Residual, unsigned int WarpsPerRow>
__device__ __forceinline__ void lokai_probe_q4_q8_multiwarp_row(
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
        (blockDim.x & 31U) != 0U || WarpsPerRow == 0U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    if ((warps_per_block % WarpsPerRow) != 0U) {
        return;
    }
    unsigned int rows_per_block = warps_per_block / WarpsPerRow;
    unsigned int row_slot = warp / WarpsPerRow;
    unsigned int row_warp = warp % WarpsPerRow;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)rows_per_block +
        (unsigned long long)row_slot;

    unsigned int pair = lane >> 3U;
    unsigned int position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float acc = 0.0f;
    float second_acc = 0.0f;

    if (row < rows && blockIdx.y == 0U) {
        for (unsigned long long block = row_warp; block < blocks_per_row;
             block += WarpsPerRow) {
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
                    (second_d * (float)((second_factors >> 12U) & 63U) *
                         (float)second_dot1 -
                     second_dmin * (float)((second_factors >> 18U) & 63U) *
                         (float)sum1);
            }
        }
    }

    __shared__ float partial[32U * 32U];
    __shared__ float second_partial[32U * 32U];
    partial[warp * 32U + lane] = acc;
    if (Pair) {
        second_partial[warp * 32U + lane] = second_acc;
    }
    __syncthreads();

    if (row_warp != 0U || row >= rows || blockIdx.y != 0U) {
        return;
    }
    acc = 0.0f;
    second_acc = 0.0f;
#pragma unroll
    for (unsigned int worker = 0U; worker < WarpsPerRow; ++worker) {
        unsigned int partial_warp = row_slot * WarpsPerRow + worker;
        acc += partial[partial_warp * 32U + lane];
        if (Pair) {
            second_acc += second_partial[partial_warp * 32U + lane];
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
        if (Residual) {
            out[row] = residual[row] + residual_scale * (alpha * value);
        } else {
            lokai_write_axpby(out, row, alpha, value, beta);
        }
    }
}

#define LOKAI_Q4_Q8_MULTIWARP_ROW(WARPS) \
extern "C" __global__ void lokai_probe_q4_k_q8_multiwarp##WARPS##_row_f32( \
    const signed char* q8, const float* q8_scales, const unsigned char* payload, \
    float* out, unsigned long long batch, unsigned long long rows, \
    unsigned long long cols, float alpha, float beta \
) { \
    lokai_probe_q4_q8_multiwarp_row<false, false, WARPS>( \
        q8, q8_scales, payload, 0, 0, out, batch, rows, cols, alpha, beta, 0.0f \
    ); \
} \
extern "C" __global__ void lokai_probe_q4_k_q8_multiwarp##WARPS##_row_residual_f32( \
    const signed char* q8, const float* q8_scales, const unsigned char* payload, \
    const float* residual, float* out, unsigned long long batch, \
    unsigned long long rows, unsigned long long cols, float alpha, \
    float residual_scale \
) { \
    lokai_probe_q4_q8_multiwarp_row<false, true, WARPS>( \
        q8, q8_scales, payload, 0, residual, out, batch, rows, cols, alpha, 0.0f, \
        residual_scale \
    ); \
} \
extern "C" __global__ void lokai_probe_q4_k_gate_up_silu_q8_multiwarp##WARPS##_row_f32( \
    const signed char* q8, const float* q8_scales, \
    const unsigned char* gate_payload, const unsigned char* up_payload, float* out, \
    unsigned long long batch, unsigned long long rows, unsigned long long cols \
) { \
    lokai_probe_q4_q8_multiwarp_row<true, false, WARPS>( \
        q8, q8_scales, gate_payload, up_payload, 0, out, batch, rows, cols, 1.0f, \
        0.0f, 0.0f \
    ); \
}

LOKAI_Q4_Q8_MULTIWARP_ROW(2)
LOKAI_Q4_Q8_MULTIWARP_ROW(4)
#undef LOKAI_Q4_Q8_MULTIWARP_ROW

// Four warps compute consecutive packed blocks together, while warp zero
// commits both terms from each block in the original serial order. This keeps
// the trusted per-lane accumulation and final warp-reduction order intact.
__device__ __forceinline__ void lokai_probe_q4_q8_multiwarp4_ordered_residual(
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
        blockDim.x < 128U || (blockDim.x & 127U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned int rows_per_block = warps_per_block >> 2U;
    unsigned int row_slot = warp >> 2U;
    unsigned int row_warp = warp & 3U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)rows_per_block +
        (unsigned long long)row_slot;
    unsigned int pair = lane >> 3U;
    unsigned int position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float acc = 0.0f;
    __shared__ float term0[32U * 32U];
    __shared__ float term1[32U * 32U];

    for (unsigned long long round = 0ULL; round < blocks_per_row; round += 4ULL) {
        unsigned long long block = round + (unsigned long long)row_warp;
        float value0 = 0.0f;
        float value1 = 0.0f;
        if (row < rows && block < blocks_per_row && blockIdx.y == 0U) {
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
            value0 = activation_scale0 *
                (d * (float)(factors & 63U) * (float)dot0 -
                 dmin * (float)((factors >> 6U) & 63U) * (float)sum0);
            value1 = activation_scale1 *
                (d * (float)((factors >> 12U) & 63U) * (float)dot1 -
                 dmin * (float)((factors >> 18U) & 63U) * (float)sum1);
        }
        term0[warp * 32U + lane] = value0;
        term1[warp * 32U + lane] = value1;
        __syncthreads();
        if (row_warp == 0U && row < rows && blockIdx.y == 0U) {
#pragma unroll
            for (unsigned int worker = 0U; worker < 4U; ++worker) {
                if (round + (unsigned long long)worker < blocks_per_row) {
                    unsigned int partial_warp = row_slot * 4U + worker;
                    acc += term0[partial_warp * 32U + lane];
                    acc += term1[partial_warp * 32U + lane];
                }
            }
        }
        __syncthreads();
    }
    if (row_warp != 0U || row >= rows || blockIdx.y != 0U) {
        return;
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        out[row] = residual[row] + residual_scale * (alpha * acc);
    }
}

extern "C" __global__ void lokai_probe_q4_k_q8_multiwarp4_ordered_row_residual_f32(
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
    lokai_probe_q4_q8_multiwarp4_ordered_residual(
        q8, q8_scales, payload, residual, out, batch, rows, cols, alpha,
        residual_scale
    );
}
