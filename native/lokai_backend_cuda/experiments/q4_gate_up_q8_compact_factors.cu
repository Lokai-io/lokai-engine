// External-source candidate: preserve Q8 arithmetic and pack metadata before broadcast.
__device__ __forceinline__ unsigned int lokai_q4_gate_up_pack_pair_factors(
    const unsigned char* factors, unsigned int group0, unsigned int group1
) {
    unsigned int scale0, minimum0, scale1, minimum1;
    lokai_mlf_q4_k_group_factors(factors, group0, &scale0, &minimum0);
    lokai_mlf_q4_k_group_factors(factors, group1, &scale1, &minimum1);
    return scale0 | (minimum0 << 6U) | (scale1 << 12U) | (minimum1 << 18U);
}

extern "C" __global__ void lokai_mlf_q4_k_gate_up_silu_q8_1_dp4a_warp_row_f32(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ gate_payload,
    const unsigned char* __restrict__ up_payload,
    float* __restrict__ out,
    unsigned long long batch, unsigned long long rows, unsigned long long cols
) {
    if (!q8 || !q8_scales || !gate_payload || !up_payload || !out || !batch ||
        !rows || !cols || (cols & 255ULL) || blockDim.x < 32U || (blockDim.x & 31U)) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U) + warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= rows || batch_row >= batch) return;
    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned int source_lane = pair << 3U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    unsigned long long activation_row_base = batch_row * cols;
    unsigned long long activation_scale_row_base = batch_row * (cols >> 5U);
    float gate_acc = 0.0f, up_acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float gate_d = 0.0f, gate_dmin = 0.0f, up_d = 0.0f, up_dmin = 0.0f;
        unsigned int gate_factors = 0U, up_factors = 0U;
        if (segment == 0U) {
            gate_d = lokai_f16_to_f32((unsigned short)gate_payload[base] |
                ((unsigned short)gate_payload[base + 1ULL] << 8U));
            gate_dmin = lokai_f16_to_f32((unsigned short)gate_payload[base + 2ULL] |
                ((unsigned short)gate_payload[base + 3ULL] << 8U));
            up_d = lokai_f16_to_f32((unsigned short)up_payload[base] |
                ((unsigned short)up_payload[base + 1ULL] << 8U));
            up_dmin = lokai_f16_to_f32((unsigned short)up_payload[base + 2ULL] |
                ((unsigned short)up_payload[base + 3ULL] << 8U));
            gate_factors = lokai_q4_gate_up_pack_pair_factors(gate_payload + base + 4ULL, group0, group1);
            up_factors = lokai_q4_gate_up_pack_pair_factors(up_payload + base + 4ULL, group0, group1);
        }
        gate_d = __shfl_sync(0xFFFFFFFFU, gate_d, source_lane);
        gate_dmin = __shfl_sync(0xFFFFFFFFU, gate_dmin, source_lane);
        up_d = __shfl_sync(0xFFFFFFFFU, up_d, source_lane);
        up_dmin = __shfl_sync(0xFFFFFFFFU, up_dmin, source_lane);
        gate_factors = __shfl_sync(0xFFFFFFFFU, gate_factors, source_lane);
        up_factors = __shfl_sync(0xFFFFFFFFU, up_factors, source_lane);
        unsigned int gate_packed = *(const unsigned int*)(gate_payload + base + 16ULL + pair * 32ULL + position);
        unsigned int up_packed = *(const unsigned int*)(up_payload + base + 16ULL + pair * 32ULL + position);
        int gate_q4_low = (int)(gate_packed & 0x0F0F0F0FU);
        int gate_q4_high = (int)((gate_packed >> 4U) & 0x0F0F0F0FU);
        int up_q4_low = (int)(up_packed & 0x0F0F0F0FU);
        int up_q4_high = (int)((up_packed >> 4U) & 0x0F0F0F0FU);
        unsigned long long activation_block_base = activation_row_base + (block << 8U);
        int activation0 = *(const int*)(q8 + activation_block_base + group0 * 32ULL + position);
        int activation1 = *(const int*)(q8 + activation_block_base + group1 * 32ULL + position);
        int sum0 = lokai_dp4a_s32(0x01010101, activation0, 0);
        int sum1 = lokai_dp4a_s32(0x01010101, activation1, 0);
        int gate_dot0 = lokai_dp4a_s32(gate_q4_low, activation0, 0);
        int gate_dot1 = lokai_dp4a_s32(gate_q4_high, activation1, 0);
        int up_dot0 = lokai_dp4a_s32(up_q4_low, activation0, 0);
        int up_dot1 = lokai_dp4a_s32(up_q4_high, activation1, 0);
        float activation_scale0 = q8_scales[activation_scale_row_base + block * 8ULL + group0];
        float activation_scale1 = q8_scales[activation_scale_row_base + block * 8ULL + group1];
        gate_acc += activation_scale0 *
            (gate_d * (float)(gate_factors & 63U) * (float)gate_dot0 -
             gate_dmin * (float)((gate_factors >> 6U) & 63U) * (float)sum0);
        gate_acc += activation_scale1 *
            (gate_d * (float)((gate_factors >> 12U) & 63U) * (float)gate_dot1 -
             gate_dmin * (float)((gate_factors >> 18U) & 63U) * (float)sum1);
        up_acc += activation_scale0 *
            (up_d * (float)(up_factors & 63U) * (float)up_dot0 -
             up_dmin * (float)((up_factors >> 6U) & 63U) * (float)sum0);
        up_acc += activation_scale1 *
            (up_d * (float)((up_factors >> 12U) & 63U) * (float)up_dot1 -
             up_dmin * (float)((up_factors >> 18U) & 63U) * (float)sum1);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_acc += __shfl_down_sync(0xFFFFFFFFU, gate_acc, offset);
        up_acc += __shfl_down_sync(0xFFFFFFFFU, up_acc, offset);
    }
    if (lane == 0U) {
        float sigmoid = 1.0f / (1.0f + expf(-gate_acc));
        out[batch_row * rows + row] = (gate_acc * sigmoid) * up_acc;
    }
}
