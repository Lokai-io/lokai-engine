// ABI-compatible experiment: each lane decodes one aligned Q4 header without
// lane-zero broadcasts. Keep the production Q8 dot and float reduction order.
__device__ __forceinline__ float lokai_q8_header_half(unsigned short bits) {
    if ((bits & 0x7C00U) == 0x7C00U) return lokai_f16_to_f32(bits);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ unsigned int lokai_q8_header_factors(
    uint4 header, unsigned int pair
) {
    unsigned int shift = (pair & 1U) << 4U;
    unsigned int s = header.y >> shift, m = header.z >> shift;
    unsigned int sc0, sc1, mn0, mn1;
    if (pair < 2U) {
        sc0 = s & 63U; sc1 = (s >> 8U) & 63U;
        mn0 = m & 63U; mn1 = (m >> 8U) & 63U;
    } else {
        unsigned int mixed = header.w >> shift;
        sc0 = (mixed & 15U) | ((s >> 2U) & 48U);
        sc1 = ((mixed >> 8U) & 15U) | ((s >> 10U) & 48U);
        mn0 = ((mixed >> 4U) & 15U) | ((m >> 2U) & 48U);
        mn1 = ((mixed >> 12U) & 15U) | ((m >> 10U) & 48U);
    }
    return sc0 | (mn0 << 6U) | (sc1 << 12U) | (mn1 << 18U);
}

template<bool Pair, unsigned int Tile>
__device__ __forceinline__ void lokai_probe_q4_q8_tiled(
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
    unsigned int active = (unsigned int)((batch - batch_base) < Tile ? batch - batch_base : Tile);
    unsigned int pair = lane >> 3U, position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U, group1 = group0 + 1U;
    unsigned long long blocks = cols >> 8U;
    unsigned long long row_base = row * blocks * 144ULL;
    float acc[Tile] = {}, up_acc[Tile] = {};
    for (unsigned long long block = 0ULL; block < blocks; ++block) {
        unsigned long long base = row_base + block * 144ULL;
        uint4 header = *(const uint4*)(gate + base);
        float d = lokai_q8_header_half((unsigned short)header.x);
        float dm = lokai_q8_header_half((unsigned short)(header.x >> 16U));
        unsigned int word = lokai_q8_header_factors(header, pair);
        float ud = 0.0f, udm = 0.0f;
        unsigned int uw = 0U;
        if (Pair) {
            uint4 up_header = *(const uint4*)(up + base);
            ud = lokai_q8_header_half((unsigned short)up_header.x);
            udm = lokai_q8_header_half((unsigned short)(up_header.x >> 16U));
            uw = lokai_q8_header_factors(up_header, pair);
        }
        unsigned long long packed_offset = base + 16ULL + pair * 32ULL + position;
        unsigned int q = *(const unsigned int*)(gate + packed_offset);
        int lo = (int)(q & 0x0F0F0F0FU), hi = (int)((q >> 4U) & 0x0F0F0F0FU);
        unsigned int uq = Pair ? *(const unsigned int*)(up + packed_offset) : 0U;
        int ulo = (int)(uq & 0x0F0F0F0FU), uhi = (int)((uq >> 4U) & 0x0F0F0F0FU);
#pragma unroll
        for (unsigned int tile = 0U; tile < Tile; ++tile) {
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
        for (unsigned int tile = 0U; tile < Tile; ++tile) {
            acc[tile] += __shfl_down_sync(0xFFFFFFFFU, acc[tile], offset);
            if (Pair) up_acc[tile] += __shfl_down_sync(0xFFFFFFFFU, up_acc[tile], offset);
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < Tile; ++tile) {
            if (tile < active) {
                float value = acc[tile];
                if (Pair) value = (value * (1.0f / (1.0f + expf(-value)))) * up_acc[tile];
                lokai_write_axpby(out, (batch_base + tile) * rows + row, alpha, value, beta);
            }
        }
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
