// Cached-token Q4_K gate/up/SiLU projection that also emits its exact Q8_1
// representation. Each CTA owns one 32-value Q8 group, so quantization stays
// local and the qualified down projection can consume the result directly.

extern "C" __global__ void lokai_mlf_q4_k_gate_up_silu_q8_1_group32_f32_q8(
    const signed char* __restrict__ input_q8,
    const float* __restrict__ input_scales,
    const unsigned char* __restrict__ gate_payload,
    const unsigned char* __restrict__ up_payload,
    float* __restrict__ activated,
    signed char* __restrict__ output_q8,
    float* __restrict__ output_scales,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols
) {
    if (input_q8 == 0 || input_scales == 0 || gate_payload == 0 ||
        up_payload == 0 || activated == 0 || output_q8 == 0 ||
        output_scales == 0 || batch != 1ULL || rows == 0ULL ||
        (rows & 31ULL) != 0ULL || cols == 0ULL || (cols & 255ULL) != 0ULL ||
        blockDim.x != 256U || blockIdx.y != 0U) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5U;
    unsigned int team = warp >> 2U;
    unsigned int team_warp = warp & 3U;
    unsigned int local_tid = (team_warp << 5U) | lane;
    unsigned int block_slot = local_tid >> 4U;
    unsigned int sublane = local_tid & 15U;
    unsigned int half_base = lane & 16U;
    unsigned int half_mask = half_base == 0U ? 0x0000FFFFU : 0xFFFF0000U;
    unsigned int pair = sublane >> 2U;
    unsigned int quartet = sublane & 3U;
    unsigned int pair_source_lane = half_base + (pair << 2U);
    unsigned int position0 = quartet << 2U;
    unsigned int position1 = position0 + 16U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long group_base = (unsigned long long)blockIdx.x << 5U;

    __shared__ float gate_partial[8];
    __shared__ float up_partial[8];
    __shared__ float group_values[32];

    for (unsigned int row_slot = team; row_slot < 32U; row_slot += 2U) {
        unsigned long long row = group_base + (unsigned long long)row_slot;
        float gate_acc = 0.0f;
        float up_acc = 0.0f;
        if (row < rows) {
            unsigned long long row_base = row * blocks_per_row * 144ULL;
            for (unsigned long long block = (unsigned long long)block_slot;
                 block < blocks_per_row; block += 8ULL) {
                unsigned long long base = row_base + block * 144ULL;
                uint4 gate_header = *(const uint4*)(gate_payload + base);
                uint4 up_header = *(const uint4*)(up_payload + base);
                float gate_d = lokai_q4_q8_pb1_header_half(
                    (unsigned short)gate_header.x
                );
                float gate_dmin = lokai_q4_q8_pb1_header_half(
                    (unsigned short)(gate_header.x >> 16U)
                );
                float up_d = lokai_q4_q8_pb1_header_half(
                    (unsigned short)up_header.x
                );
                float up_dmin = lokai_q4_q8_pb1_header_half(
                    (unsigned short)(up_header.x >> 16U)
                );
                unsigned int gate_factors = quartet == 0U
                    ? lokai_q4_q8_pb1_header_factors(gate_header, pair)
                    : 0U;
                unsigned int up_factors = quartet == 0U
                    ? lokai_q4_q8_pb1_header_factors(up_header, pair)
                    : 0U;
                gate_factors = __shfl_sync(
                    half_mask, gate_factors, pair_source_lane
                );
                up_factors = __shfl_sync(
                    half_mask, up_factors, pair_source_lane
                );

                unsigned long long packed_base = base + 16ULL + pair * 32ULL;
                unsigned int gate_packed0 = *(const unsigned int*)(
                    gate_payload + packed_base + position0
                );
                unsigned int gate_packed1 = *(const unsigned int*)(
                    gate_payload + packed_base + position1
                );
                unsigned int up_packed0 = *(const unsigned int*)(
                    up_payload + packed_base + position0
                );
                unsigned int up_packed1 = *(const unsigned int*)(
                    up_payload + packed_base + position1
                );
                int gate_low0 = (int)(gate_packed0 & 0x0F0F0F0FU);
                int gate_low1 = (int)(gate_packed1 & 0x0F0F0F0FU);
                int gate_high0 = (int)((gate_packed0 >> 4U) & 0x0F0F0F0FU);
                int gate_high1 = (int)((gate_packed1 >> 4U) & 0x0F0F0F0FU);
                int up_low0 = (int)(up_packed0 & 0x0F0F0F0FU);
                int up_low1 = (int)(up_packed1 & 0x0F0F0F0FU);
                int up_high0 = (int)((up_packed0 >> 4U) & 0x0F0F0F0FU);
                int up_high1 = (int)((up_packed1 >> 4U) & 0x0F0F0F0FU);

                unsigned long long activation_base = block << 8U;
                unsigned long long activation_group0 =
                    activation_base + (unsigned long long)group0 * 32ULL;
                unsigned long long activation_group1 =
                    activation_base + (unsigned long long)group1 * 32ULL;
                int activation00 = *(const int*)(
                    input_q8 + activation_group0 + position0
                );
                int activation01 = *(const int*)(
                    input_q8 + activation_group0 + position1
                );
                int activation10 = *(const int*)(
                    input_q8 + activation_group1 + position0
                );
                int activation11 = *(const int*)(
                    input_q8 + activation_group1 + position1
                );

                int sum0 = lokai_dp4a_s32(0x01010101, activation00, 0);
                sum0 = lokai_dp4a_s32(0x01010101, activation01, sum0);
                int sum1 = lokai_dp4a_s32(0x01010101, activation10, 0);
                sum1 = lokai_dp4a_s32(0x01010101, activation11, sum1);
                int gate_dot0 = lokai_dp4a_s32(gate_low0, activation00, 0);
                gate_dot0 = lokai_dp4a_s32(gate_low1, activation01, gate_dot0);
                int gate_dot1 = lokai_dp4a_s32(gate_high0, activation10, 0);
                gate_dot1 = lokai_dp4a_s32(gate_high1, activation11, gate_dot1);
                int up_dot0 = lokai_dp4a_s32(up_low0, activation00, 0);
                up_dot0 = lokai_dp4a_s32(up_low1, activation01, up_dot0);
                int up_dot1 = lokai_dp4a_s32(up_high0, activation10, 0);
                up_dot1 = lokai_dp4a_s32(up_high1, activation11, up_dot1);
                float scale0 = input_scales[block * 8ULL + group0];
                float scale1 = input_scales[block * 8ULL + group1];
                gate_acc += scale0 *
                    (gate_d * (float)(gate_factors & 63U) * (float)gate_dot0 -
                     gate_dmin * (float)((gate_factors >> 6U) & 63U) *
                         (float)sum0);
                gate_acc += scale1 *
                    (gate_d * (float)((gate_factors >> 12U) & 63U) *
                         (float)gate_dot1 -
                     gate_dmin * (float)((gate_factors >> 18U) & 63U) *
                         (float)sum1);
                up_acc += scale0 *
                    (up_d * (float)(up_factors & 63U) * (float)up_dot0 -
                     up_dmin * (float)((up_factors >> 6U) & 63U) *
                         (float)sum0);
                up_acc += scale1 *
                    (up_d * (float)((up_factors >> 12U) & 63U) *
                         (float)up_dot1 -
                     up_dmin * (float)((up_factors >> 18U) & 63U) *
                         (float)sum1);
            }
        }

#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            gate_acc += __shfl_down_sync(0xFFFFFFFFU, gate_acc, offset);
            up_acc += __shfl_down_sync(0xFFFFFFFFU, up_acc, offset);
        }
        if (lane == 0U) {
            gate_partial[warp] = gate_acc;
            up_partial[warp] = up_acc;
        }
        __syncthreads();

        if (team_warp == 0U) {
            unsigned int team_base = team << 2U;
            gate_acc = lane < 4U ? gate_partial[team_base + lane] : 0.0f;
            up_acc = lane < 4U ? up_partial[team_base + lane] : 0.0f;
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                gate_acc += __shfl_down_sync(0xFFFFFFFFU, gate_acc, offset);
                up_acc += __shfl_down_sync(0xFFFFFFFFU, up_acc, offset);
            }
            if (lane == 0U) {
                float value =
                    (gate_acc * (1.0f / (1.0f + expf(-gate_acc)))) * up_acc;
                if (row < rows) {
                    activated[row] = value;
                }
                group_values[row_slot] = row < rows ? value : 0.0f;
            }
        }
        __syncthreads();
    }

    if (warp == 0U) {
        unsigned long long index = group_base + (unsigned long long)lane;
        float value = group_values[lane];
        float maximum = fabsf(value);
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            maximum = fmaxf(
                maximum,
                __shfl_down_sync(0xFFFFFFFFU, maximum, offset)
            );
        }
        maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
        float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
        int quantized = scale > 0.0f ? __float2int_rn(value / scale) : 0;
        quantized = max(-127, min(127, quantized));
        if (index < rows) {
            output_q8[index] = (signed char)quantized;
        }
        if (lane == 0U) {
            output_scales[blockIdx.x] = scale;
        }
    }
}
