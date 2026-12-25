// Prompt-only tile-8 Q8 projections. One 64-thread CTA owns one output row,
// stages its complete Q4_K payload once, then lets two four-row warps consume
// that immutable source after a single CTA barrier.
template<bool Pair>
__device__ __forceinline__ void lokai_prompt_q4_q8_source_row_tile8_impl(
    const signed char* q8, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha, float beta
) {
    if (!q8 || !scales || !gate || !out || (Pair && !up) || !batch || !rows ||
        !cols || (cols & 255ULL) || blockDim.x != 64U) return;

    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) return;

    unsigned long long blocks = cols >> 8U;
    unsigned long long source_bytes = blocks * 144ULL;
    unsigned long long staged_bytes = source_bytes * (Pair ? 2ULL : 1ULL);
    // Qwen3.6 dense Q4 FFN requires 5,760 bytes for gate/up and 9,792 for down.
    if (staged_bytes > (Pair ? 5760ULL : 9792ULL)) return;

    __shared__ __align__(16) unsigned char source_row[Pair ? 5760 : 9792];
    unsigned long long row_base = row * source_bytes;
    for (unsigned long long offset = (unsigned long long)threadIdx.x * 16ULL;
         offset < source_bytes;
         offset += (unsigned long long)blockDim.x * 16ULL) {
        *(uint4*)(source_row + offset) = *(const uint4*)(gate + row_base + offset);
        if (Pair) {
            *(uint4*)(source_row + source_bytes + offset) =
                *(const uint4*)(up + row_base + offset);
        }
    }
    __syncthreads();

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long batch_base =
        (unsigned long long)blockIdx.y * 8ULL + (unsigned long long)warp * 4ULL;
    unsigned int active = 0U;
    if (batch_base < batch) {
        unsigned long long remaining = batch - batch_base;
        active = remaining >= 4ULL ? 4U : (unsigned int)remaining;
    }

    unsigned int pair = lane >> 3U;
    unsigned int position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    float acc[4] = {};
    float up_acc[4] = {};

    if (active) {
        const unsigned char* gate_row = source_row;
        const unsigned char* up_row = source_row + source_bytes;
        for (unsigned long long block = 0ULL; block < blocks; ++block) {
            unsigned long long base = block * 144ULL;
            uint4 header = *(const uint4*)(gate_row + base);
            float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);
            float dm = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));
            unsigned int word;
            if (Pair) {
                word = (lane & 7U) == 0U
                    ? lokai_q4_q8_pb1_header_factors(header, pair)
                    : 0U;
                word = __shfl_sync(0xFFFFFFFFU, word, pair << 3U);
            } else {
                word = lokai_q4_q8_pb1_header_factors(header, pair);
            }

            float ud = 0.0f;
            float udm = 0.0f;
            unsigned int uw = 0U;
            if (Pair) {
                uint4 up_header = *(const uint4*)(up_row + base);
                ud = lokai_q4_q8_pb1_header_half((unsigned short)up_header.x);
                udm = lokai_q4_q8_pb1_header_half((unsigned short)(up_header.x >> 16U));
                uw = (lane & 7U) == 0U
                    ? lokai_q4_q8_pb1_header_factors(up_header, pair)
                    : 0U;
                uw = __shfl_sync(0xFFFFFFFFU, uw, pair << 3U);
            }

            unsigned long long packed_offset = base + 16ULL + pair * 32ULL + position;
            unsigned int q = *(const unsigned int*)(gate_row + packed_offset);
            int lo = (int)(q & 0x0F0F0F0FU);
            int hi = (int)((q >> 4U) & 0x0F0F0F0FU);
            unsigned int uq = Pair
                ? *(const unsigned int*)(up_row + packed_offset)
                : 0U;
            int ulo = (int)(uq & 0x0F0F0F0FU);
            int uhi = (int)((uq >> 4U) & 0x0F0F0F0FU);

#pragma unroll
            for (unsigned int tile = 0U; tile < 4U; ++tile) {
                if (tile < active) {
                    unsigned long long xb =
                        (batch_base + tile) * cols + (block << 8U);
                    int x0 = *(const int*)(q8 + xb + group0 * 32ULL + position);
                    int x1 = *(const int*)(q8 + xb + group1 * 32ULL + position);
                    int sum0 = lokai_dp4a_s32(0x01010101, x0, 0);
                    int sum1 = lokai_dp4a_s32(0x01010101, x1, 0);
                    int dot0 = lokai_dp4a_s32(lo, x0, 0);
                    int dot1 = lokai_dp4a_s32(hi, x1, 0);
                    unsigned long long sb =
                        (batch_base + tile) * (cols >> 5U) + block * 8ULL;
                    float s0 = scales[sb + group0];
                    float s1 = scales[sb + group1];
                    acc[tile] += s0 * (d * (float)(word & 63U) * (float)dot0 -
                        dm * (float)((word >> 6U) & 63U) * (float)sum0);
                    acc[tile] += s1 * (d * (float)((word >> 12U) & 63U) * (float)dot1 -
                        dm * (float)((word >> 18U) & 63U) * (float)sum1);
                    if (Pair) {
                        int udot0 = lokai_dp4a_s32(ulo, x0, 0);
                        int udot1 = lokai_dp4a_s32(uhi, x1, 0);
                        up_acc[tile] += s0 * (ud * (float)(uw & 63U) * (float)udot0 -
                            udm * (float)((uw >> 6U) & 63U) * (float)sum0);
                        up_acc[tile] += s1 * (ud * (float)((uw >> 12U) & 63U) * (float)udot1 -
                            udm * (float)((uw >> 18U) & 63U) * (float)sum1);
                    }
                }
            }
        }
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            acc[tile] += __shfl_down_sync(0xFFFFFFFFU, acc[tile], offset);
            if (Pair) {
                up_acc[tile] += __shfl_down_sync(0xFFFFFFFFU, up_acc[tile], offset);
            }
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            if (tile < active) {
                float value = acc[tile];
                if (Pair) {
                    value = (value * (1.0f / (1.0f + expf(-value)))) * up_acc[tile];
                }
                lokai_write_axpby(
                    out,
                    (batch_base + tile) * rows + row,
                    alpha,
                    value,
                    beta
                );
            }
        }
    }
}

extern "C" __global__ void lokai_probe_q4_k_q8_tile8_f32(
    const signed char* x, const float* scales, const unsigned char* payload,
    float* out, unsigned long long batch, unsigned long long rows,
    unsigned long long cols, float alpha, float beta
) {
    lokai_prompt_q4_q8_source_row_tile8_impl<false>(
        x, scales, payload, 0, out, batch, rows, cols, alpha, beta
    );
}

extern "C" __global__ void lokai_probe_q4_k_gate_up_silu_q8_tile8_f32(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols
) {
    lokai_prompt_q4_q8_source_row_tile8_impl<true>(
        x, scales, gate, up, out, batch, rows, cols, 1.0f, 0.0f
    );
}
