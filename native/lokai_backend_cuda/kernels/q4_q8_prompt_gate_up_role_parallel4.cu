// Four-row gate/up projection with one warp per role. Gate and up retain the
// qualified per-row DP4A and floating-point accumulation order, while each CTA
// executes two output features without keeping both role accumulators live in
// the same warp.
__device__ __forceinline__ void lokai_prompt_q4_q8_gate_up_role_parallel4_impl(
    const signed char* q8, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols
) {
    if (!q8 || !scales || !gate || !up || !out || batch != 4ULL || !rows ||
        !cols || (cols & 255ULL) || blockDim.x != 256U || blockIdx.y != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int output_slot = warp >> 1U;
    bool up_role = (warp & 1U) != 0U;
    unsigned long long row = (unsigned long long)blockIdx.x * 4ULL + output_slot;
    bool active = row < rows;

    unsigned int pair = lane >> 3U, position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U, group1 = group0 + 1U;
    unsigned long long blocks = cols >> 8U;
    unsigned long long row_base = row * blocks * 144ULL;
    const unsigned char* payload = up_role ? up : gate;
    float acc[4] = {};

    if (active) {
        for (unsigned long long block = 0ULL; block < blocks; ++block) {
            unsigned long long base = row_base + block * 144ULL;
            uint4 header = *(const uint4*)(payload + base);
            float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);
            float dm = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));
            unsigned int word = (lane & 7U) == 0U
                ? lokai_q4_q8_pb1_header_factors(header, pair)
                : 0U;
            word = __shfl_sync(0xFFFFFFFFU, word, pair << 3U);
            unsigned long long packed_offset = base + 16ULL + pair * 32ULL + position;
            unsigned int q = *(const unsigned int*)(payload + packed_offset);
            int lo = (int)(q & 0x0F0F0F0FU);
            int hi = (int)((q >> 4U) & 0x0F0F0F0FU);
#pragma unroll
            for (unsigned int tile = 0U; tile < 4U; ++tile) {
                unsigned long long xb = (unsigned long long)tile * cols + (block << 8U);
                int x0 = *(const int*)(q8 + xb + group0 * 32ULL + position);
                int x1 = *(const int*)(q8 + xb + group1 * 32ULL + position);
                int sum0 = lokai_dp4a_s32(0x01010101, x0, 0);
                int sum1 = lokai_dp4a_s32(0x01010101, x1, 0);
                int dot0 = lokai_dp4a_s32(lo, x0, 0);
                int dot1 = lokai_dp4a_s32(hi, x1, 0);
                unsigned long long sb =
                    (unsigned long long)tile * (cols >> 5U) + block * 8ULL;
                float s0 = scales[sb + group0], s1 = scales[sb + group1];
                acc[tile] += s0 * (d * (float)(word & 63U) * (float)dot0 -
                    dm * (float)((word >> 6U) & 63U) * (float)sum0);
                acc[tile] += s1 * (d * (float)((word >> 12U) & 63U) * (float)dot1 -
                    dm * (float)((word >> 18U) & 63U) * (float)sum1);
            }
        }
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            acc[tile] += __shfl_down_sync(0xFFFFFFFFU, acc[tile], offset);
        }
    }

    __shared__ float role_values[8][4];
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            role_values[warp][tile] = acc[tile];
        }
    }
    __syncthreads();

    if (active && !up_role && lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            float gate_value = role_values[warp][tile];
            float value = (gate_value * (1.0f / (1.0f + expf(-gate_value)))) *
                role_values[warp + 1U][tile];
            out[(unsigned long long)tile * rows + row] = value;
        }
    }
}

extern "C" __global__ void lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols
) {
    if (batch == 4ULL) {
        lokai_prompt_q4_q8_gate_up_role_parallel4_impl(
            x, scales, gate, up, out, batch, rows, cols
        );
    } else {
        lokai_prompt_q4_q8_vector_tile4_dispatch<true, false>(
            x, scales, gate, up, 0, out, batch, rows, cols, 1.0f, 0.0f, 0.0f
        );
    }
}
