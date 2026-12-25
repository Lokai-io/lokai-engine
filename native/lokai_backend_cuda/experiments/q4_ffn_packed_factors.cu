// Concatenate after the production Q4 helpers. Preserve per-lane accumulation order.
__device__ __forceinline__ unsigned int lokai_probe_q4_factor_word(
    const unsigned char* scales, unsigned int lane
) {
    unsigned int word = 0U;
    if (lane < 4U) {
        unsigned int sc0, mn0, sc1, mn1;
        lokai_mlf_q4_k_group_factors(scales, lane * 2U, &sc0, &mn0);
        lokai_mlf_q4_k_group_factors(scales, lane * 2U + 1U, &sc1, &mn1);
        word = sc0 | (mn0 << 6U) | (sc1 << 12U) | (mn1 << 18U);
    }
    return word;
}

template<bool Pair>
__device__ __forceinline__ void lokai_probe_q4_packed_tile4(
    const float* x, const unsigned char* gate, const unsigned char* up,
    float* out, unsigned long long batch, unsigned long long rows,
    unsigned long long cols, float alpha, float beta, unsigned int batch_tile
) {
    if (x == 0 || gate == 0 || out == 0 || (Pair && up == 0) || batch == 0ULL ||
        rows == 0ULL || cols == 0ULL || (cols & 255ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U || batch_tile < 2U || batch_tile > 4U) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U) +
        (threadIdx.x >> 5U);
    unsigned long long batch_base = (unsigned long long)blockIdx.y * batch_tile;
    if (row >= rows || batch_base >= batch) return;
    unsigned int active = (unsigned int)(batch - batch_base);
    if (active > batch_tile) active = batch_tile;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    unsigned long long blocks = cols >> 8U;
    unsigned long long row_base = row * blocks * 144ULL;
    for (unsigned long long block = 0ULL; block < blocks; ++block) {
        unsigned long long base = row_base + block * 144ULL;
        float d = 0.0f, dm = 0.0f, ud = 0.0f, udm = 0.0f;
        if (lane == 0U) {
            d = lokai_f16_to_f32((unsigned short)gate[base] | ((unsigned short)gate[base + 1ULL] << 8U));
            dm = lokai_f16_to_f32((unsigned short)gate[base + 2ULL] | ((unsigned short)gate[base + 3ULL] << 8U));
            if (Pair) {
                ud = lokai_f16_to_f32((unsigned short)up[base] | ((unsigned short)up[base + 1ULL] << 8U));
                udm = lokai_f16_to_f32((unsigned short)up[base + 2ULL] | ((unsigned short)up[base + 3ULL] << 8U));
            }
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        dm = __shfl_sync(0xFFFFFFFFU, dm, 0);
        if (Pair) {
            ud = __shfl_sync(0xFFFFFFFFU, ud, 0);
            udm = __shfl_sync(0xFFFFFFFFU, udm, 0);
        }
        unsigned int factors = lokai_probe_q4_factor_word(gate + base + 4ULL, lane);
        unsigned int up_factors = Pair ? lokai_probe_q4_factor_word(up + base + 4ULL, lane) : 0U;
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned int word = __shfl_sync(0xFFFFFFFFU, factors, pair);
            unsigned int q = gate[base + 16ULL + (unsigned long long)pair * 32ULL + lane];
            float w0 = d * (float)(word & 63U) * (float)(q & 15U) - dm * (float)((word >> 6U) & 63U);
            float w1 = d * (float)((word >> 12U) & 63U) * (float)(q >> 4U) - dm * (float)((word >> 18U) & 63U);
            float uw0 = 0.0f, uw1 = 0.0f;
            if (Pair) {
                unsigned int uw = __shfl_sync(0xFFFFFFFFU, up_factors, pair);
                unsigned int uq = up[base + 16ULL + (unsigned long long)pair * 32ULL + lane];
                uw0 = ud * (float)(uw & 63U) * (float)(uq & 15U) - udm * (float)((uw >> 6U) & 63U);
                uw1 = ud * (float)((uw >> 12U) & 63U) * (float)(uq >> 4U) - udm * (float)((uw >> 18U) & 63U);
            }
#pragma unroll
            for (unsigned int tile = 0U; tile < 4U; ++tile) {
                if (tile < active) {
                    unsigned long long xb = (batch_base + tile) * cols + (block << 8U) + pair * 64ULL + lane;
                    float x0 = x[xb], x1 = x[xb + 32ULL];
                    acc[tile] += x0 * w0;
                    acc[tile] += x1 * w1;
                    if (Pair) {
                        up_acc[tile] += x0 * uw0;
                        up_acc[tile] += x1 * uw1;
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
            if (Pair) up_acc[tile] += __shfl_down_sync(0xFFFFFFFFU, up_acc[tile], offset);
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            if (tile < active) {
                float value = acc[tile];
                if (Pair) value = (value * (1.0f / (1.0f + expf(-value)))) * up_acc[tile];
                lokai_write_axpby(out, (batch_base + tile) * rows + row, alpha, value, beta);
            }
        }
    }
}

extern "C" __global__ void lokai_probe_q4_k_batch_warp_tile4_packed_factors_f32(
    const float* x, const unsigned char* payload, float* out,
    unsigned long long batch, unsigned long long rows, unsigned long long cols,
    float alpha, float beta, unsigned int batch_tile
) {
    lokai_probe_q4_packed_tile4<false>(x, payload, 0, out, batch, rows, cols, alpha, beta, batch_tile);
}

extern "C" __global__ void lokai_probe_q4_k_gate_up_silu_batch_warp_tile4_packed_factors_f32(
    const float* x, const unsigned char* gate, const unsigned char* up, float* out,
    unsigned long long batch, unsigned long long rows, unsigned long long cols, unsigned int batch_tile
) {
    lokai_probe_q4_packed_tile4<true>(x, gate, up, out, batch, rows, cols, 1.0f, 0.0f, batch_tile);
}
