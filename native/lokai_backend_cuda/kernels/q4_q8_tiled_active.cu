// Concatenate after Q4 production helpers and packed-factor experiments.
// Keep the production Q8 per-lane dot, scale, accumulation and reduction order.
template<bool Pair, unsigned int Tile, unsigned int Active>
__device__ __forceinline__ void lokai_probe_q4_q8_active_impl(
    const signed char* q8, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha, float beta
) {
    if (!q8 || !scales || !gate || !out || (Pair && !up) || !batch || !rows ||
        !cols || (cols & 255ULL) || blockDim.x < 32U || (blockDim.x & 31U)) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U) +
        (threadIdx.x >> 5U);
    unsigned long long batch_base = (unsigned long long)blockIdx.y * Tile;
    if (row >= rows || batch_base >= batch) return;
    const unsigned int active = Active;
    unsigned int pair = lane >> 3U, position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U, group1 = group0 + 1U;
    unsigned long long blocks = cols >> 8U;
    unsigned long long row_base = row * blocks * 144ULL;
    float acc[Active] = {}, up_acc[Active] = {};
    for (unsigned long long block = 0ULL; block < blocks; ++block) {
        unsigned long long base = row_base + block * 144ULL;
        float d = 0.0f, dm = 0.0f, ud = 0.0f, udm = 0.0f;
        if (lane == 0U) {
            d = lokai_probe_q8_half_hw((unsigned short)gate[base] | ((unsigned short)gate[base + 1ULL] << 8U));
            dm = lokai_probe_q8_half_hw((unsigned short)gate[base + 2ULL] | ((unsigned short)gate[base + 3ULL] << 8U));
            if (Pair) {
                ud = lokai_probe_q8_half_hw((unsigned short)up[base] | ((unsigned short)up[base + 1ULL] << 8U));
                udm = lokai_probe_q8_half_hw((unsigned short)up[base + 2ULL] | ((unsigned short)up[base + 3ULL] << 8U));
            }
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        dm = __shfl_sync(0xFFFFFFFFU, dm, 0);
        if (Pair) {
            ud = __shfl_sync(0xFFFFFFFFU, ud, 0);
            udm = __shfl_sync(0xFFFFFFFFU, udm, 0);
        }
        unsigned int word = lokai_probe_q4_factor_word(gate + base + 4ULL, lane);
        word = __shfl_sync(0xFFFFFFFFU, word, pair);
        unsigned int uw = Pair ? lokai_probe_q4_factor_word(up + base + 4ULL, lane) : 0U;
        if (Pair) uw = __shfl_sync(0xFFFFFFFFU, uw, pair);
        unsigned long long packed_offset = base + 16ULL + pair * 32ULL + position;
        unsigned int q = *(const unsigned int*)(gate + packed_offset);
        int lo = (int)(q & 0x0F0F0F0FU), hi = (int)((q >> 4U) & 0x0F0F0F0FU);
        unsigned int uq = Pair ? *(const unsigned int*)(up + packed_offset) : 0U;
        int ulo = (int)(uq & 0x0F0F0F0FU), uhi = (int)((uq >> 4U) & 0x0F0F0F0FU);
#pragma unroll
        for (unsigned int tile = 0U; tile < Active; ++tile) {
            if (tile < active) {
                unsigned long long xb = (batch_base + tile) * cols + (block << 8U);
                int x0 = *(const int*)(q8 + xb + group0 * 32ULL + position);
                int x1 = *(const int*)(q8 + xb + group1 * 32ULL + position);
                int sum0 = lokai_dp4a_s32(0x01010101, x0, 0);
                int sum1 = lokai_dp4a_s32(0x01010101, x1, 0);
                int dot0 = lokai_dp4a_s32(lo, x0, 0), dot1 = lokai_dp4a_s32(hi, x1, 0);
                unsigned long long sb = (batch_base + tile) * (cols >> 5U) + block * 8ULL;
                float s0 = scales[sb + group0], s1 = scales[sb + group1];
                acc[tile] += s0 * (d * (float)(word & 63U) * (float)dot0 - dm * (float)((word >> 6U) & 63U) * (float)sum0);
                acc[tile] += s1 * (d * (float)((word >> 12U) & 63U) * (float)dot1 - dm * (float)((word >> 18U) & 63U) * (float)sum1);
                if (Pair) {
                    int udot0 = lokai_dp4a_s32(ulo, x0, 0), udot1 = lokai_dp4a_s32(uhi, x1, 0);
                    up_acc[tile] += s0 * (ud * (float)(uw & 63U) * (float)udot0 - udm * (float)((uw >> 6U) & 63U) * (float)sum0);
                    up_acc[tile] += s1 * (ud * (float)((uw >> 12U) & 63U) * (float)udot1 - udm * (float)((uw >> 18U) & 63U) * (float)sum1);
                }
            }
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < Active; ++tile) {
            acc[tile] += __shfl_down_sync(0xFFFFFFFFU, acc[tile], offset);
            if (Pair) up_acc[tile] += __shfl_down_sync(0xFFFFFFFFU, up_acc[tile], offset);
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < Active; ++tile) {
            if (tile < active) {
                float value = acc[tile];
                if (Pair) value = (value * (1.0f / (1.0f + expf(-value)))) * up_acc[tile];
                lokai_write_axpby(out, (batch_base + tile) * rows + row, alpha, value, beta);
            }
        }
    }
}


template<bool Pair, unsigned int Tile>
__device__ __forceinline__ void lokai_probe_q4_q8_tiled(
    const signed char* q8, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha, float beta
) {
    unsigned long long start = (unsigned long long)blockIdx.y * Tile;
    if (start >= batch) return;
    unsigned long long active = batch - start;
    if (Tile == 1U) {
        lokai_probe_q4_q8_active_impl<Pair, Tile, 1>(q8, scales, gate, up, out, batch, rows, cols, alpha, beta);
    } else {
        if (active >= 4ULL) lokai_probe_q4_q8_active_impl<Pair, Tile, 4>(q8, scales, gate, up, out, batch, rows, cols, alpha, beta);
        else if (active == 3ULL) lokai_probe_q4_q8_active_impl<Pair, Tile, 3>(q8, scales, gate, up, out, batch, rows, cols, alpha, beta);
        else if (active == 2ULL) lokai_probe_q4_q8_active_impl<Pair, Tile, 2>(q8, scales, gate, up, out, batch, rows, cols, alpha, beta);
        else lokai_probe_q4_q8_active_impl<Pair, Tile, 1>(q8, scales, gate, up, out, batch, rows, cols, alpha, beta);
    }
}

#define LOKAI_PROBE_Q8_TILE(N) \
extern "C" __global__ void lokai_probe_q4_k_q8_tile##N##_f32( \
    const signed char* x, const float* scales, const unsigned char* payload, float* out, \
    unsigned long long batch, unsigned long long rows, unsigned long long cols, float alpha, float beta \
) { lokai_probe_q4_q8_tiled<false, N>(x, scales, payload, 0, out, batch, rows, cols, alpha, beta); } \
extern "C" __global__ void lokai_probe_q4_k_gate_up_silu_q8_tile##N##_f32( \
    const signed char* x, const float* scales, const unsigned char* gate, const unsigned char* up, float* out, \
    unsigned long long batch, unsigned long long rows, unsigned long long cols \
) { lokai_probe_q4_q8_tiled<true, N>(x, scales, gate, up, out, batch, rows, cols, 1.0f, 0.0f); }

LOKAI_PROBE_Q8_TILE(1)
LOKAI_PROBE_Q8_TILE(4)
#undef LOKAI_PROBE_Q8_TILE
