// Preserve the production accumulation order while specializing active batch rows.
template <unsigned int Active>
__device__ __forceinline__ void lokai_q4_batch_warp_active(
    const float* __restrict__ x, const unsigned char* __restrict__ payload,
    float* __restrict__ out, unsigned long long row, unsigned long long batch_base,
    unsigned long long rows, unsigned long long cols, float alpha, float beta
) {
    unsigned int lane = threadIdx.x & 31U;
    float acc[Active] = {};
    unsigned long long blocks_per_row = cols >> 8;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        if (lane == 0U) {
            d = lokai_f16_to_f32((unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8));
            dmin = lokai_f16_to_f32((unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8));
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, 0);
        unsigned int scale_byte = lane < 12U ? (unsigned int)payload[base + 4ULL + lane] : 0U;
        unsigned long long x_block_offset = block << 8;
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned int group0 = pair << 1;
            unsigned int group1 = group0 + 1U;
            unsigned int qbyte = (unsigned int)payload[
                base + 16ULL + (unsigned long long)pair * 32ULL + lane];
            unsigned int sc0;
            unsigned int mn0;
            if (group0 < 4U) {
                sc0 = __shfl_sync(0xFFFFFFFFU, scale_byte, group0) & 0x3FU;
                mn0 = __shfl_sync(0xFFFFFFFFU, scale_byte, 4U + group0) & 0x3FU;
            } else {
                unsigned int i = group0 - 4U;
                unsigned int md = __shfl_sync(0xFFFFFFFFU, scale_byte, 8U + i);
                sc0 = (md & 0x0FU) |
                    ((__shfl_sync(0xFFFFFFFFU, scale_byte, i) >> 2) & 0x30U);
                mn0 = (md >> 4) |
                    ((__shfl_sync(0xFFFFFFFFU, scale_byte, 4U + i) >> 2) & 0x30U);
            }
            float w0 = d * (float)sc0 * (float)(qbyte & 0x0FU) - dmin * (float)mn0;
            unsigned int sc1;
            unsigned int mn1;
            if (group1 < 4U) {
                sc1 = __shfl_sync(0xFFFFFFFFU, scale_byte, group1) & 0x3FU;
                mn1 = __shfl_sync(0xFFFFFFFFU, scale_byte, 4U + group1) & 0x3FU;
            } else {
                unsigned int i = group1 - 4U;
                unsigned int md = __shfl_sync(0xFFFFFFFFU, scale_byte, 8U + i);
                sc1 = (md & 0x0FU) |
                    ((__shfl_sync(0xFFFFFFFFU, scale_byte, i) >> 2) & 0x30U);
                mn1 = (md >> 4) |
                    ((__shfl_sync(0xFFFFFFFFU, scale_byte, 4U + i) >> 2) & 0x30U);
            }
            float w1 = d * (float)sc1 * (float)(qbyte >> 4) - dmin * (float)mn1;
#pragma unroll
            for (unsigned int tile = 0U; tile < Active; ++tile) {
                unsigned long long x_base = (batch_base + (unsigned long long)tile) * cols + x_block_offset;
                acc[tile] += x[x_base + (unsigned long long)group0 * 32ULL + lane] * w0;
                acc[tile] += x[x_base + (unsigned long long)group1 * 32ULL + lane] * w1;
            }
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
#pragma unroll
        for (unsigned int tile = 0U; tile < Active; ++tile) {
            acc[tile] += __shfl_down_sync(0xFFFFFFFFU, acc[tile], offset);
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < Active; ++tile) {
            lokai_write_axpby(out, (batch_base + (unsigned long long)tile) * rows + row,
                alpha, acc[tile], beta);
        }
    }
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_batch_warp_tile4_f32(
    const float* __restrict__ x, const unsigned char* __restrict__ payload,
    float* __restrict__ out, unsigned long long batch, unsigned long long rows,
    unsigned long long cols, float alpha, float beta, unsigned int batch_tile
) {
    if (x == 0 || payload == 0 || out == 0 || batch == 0ULL || rows == 0ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL || (blockDim.x & 31U) != 0U ||
        batch_tile < 2U || batch_tile > 4U) return;
    unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned long long batch_base = (unsigned long long)blockIdx.y * batch_tile;
    if (row >= rows || batch_base >= batch) return;
    // Clamp before narrowing so large batches cannot wrap the remaining-row count.
    unsigned int active = batch - batch_base < batch_tile ? (unsigned int)(batch - batch_base) : batch_tile;
    switch (active) {
        case 1: lokai_q4_batch_warp_active<1>(x, payload, out, row, batch_base, rows, cols, alpha, beta); break;
        case 2: lokai_q4_batch_warp_active<2>(x, payload, out, row, batch_base, rows, cols, alpha, beta); break;
        case 3: lokai_q4_batch_warp_active<3>(x, payload, out, row, batch_base, rows, cols, alpha, beta); break;
        case 4: lokai_q4_batch_warp_active<4>(x, payload, out, row, batch_base, rows, cols, alpha, beta); break;
    }
}
