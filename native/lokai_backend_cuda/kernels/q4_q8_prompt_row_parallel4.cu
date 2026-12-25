// Exact four-row Q8 projections with one prompt row per warp. Warp zero owns
// each global Q4 source read and publishes the tile through shared memory, so
// all four row chains execute concurrently without multiplying source traffic.
template<bool Pair, bool Residual>
__device__ __forceinline__ void lokai_prompt_q4_q8_row_parallel4_impl(
    const signed char* q8, const float* scales, const unsigned char* gate,
    const unsigned char* up, const float* residual, float* out,
    unsigned long long batch, unsigned long long rows, unsigned long long cols,
    float alpha, float beta, float residual_scale
) {
    if (!q8 || !scales || !gate || !out || (Pair && !up) ||
        (Residual && !residual) || batch != 4ULL || !rows || !cols ||
        (cols & 255ULL) || blockDim.x != 128U || blockIdx.y != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int batch_row = threadIdx.x >> 5U;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows || batch_row >= 4U) return;

    unsigned int pair = lane >> 3U, position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U, group1 = group0 + 1U;
    unsigned long long blocks = cols >> 8U;
    unsigned long long row_base = row * blocks * 144ULL;
    __shared__ uint4 gate_header_shared;
    __shared__ uint4 up_header_shared;
    __shared__ unsigned int gate_q_shared[32];
    __shared__ unsigned int up_q_shared[32];
    float acc = 0.0f, up_acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks; ++block) {
        unsigned long long base = row_base + block * 144ULL;
        unsigned long long packed_offset = base + 16ULL + pair * 32ULL + position;
        if (batch_row == 0U) {
            if (lane == 0U) gate_header_shared = *(const uint4*)(gate + base);
            gate_q_shared[lane] = *(const unsigned int*)(gate + packed_offset);
            if (Pair) {
                if (lane == 0U) up_header_shared = *(const uint4*)(up + base);
                up_q_shared[lane] = *(const unsigned int*)(up + packed_offset);
            }
        }
        __syncthreads();

        uint4 header = gate_header_shared;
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
        float ud = 0.0f, udm = 0.0f;
        unsigned int uw = 0U;
        if (Pair) {
            uint4 up_header = up_header_shared;
            ud = lokai_q4_q8_pb1_header_half((unsigned short)up_header.x);
            udm = lokai_q4_q8_pb1_header_half((unsigned short)(up_header.x >> 16U));
            uw = (lane & 7U) == 0U
                ? lokai_q4_q8_pb1_header_factors(up_header, pair)
                : 0U;
            uw = __shfl_sync(0xFFFFFFFFU, uw, pair << 3U);
        }
        unsigned int q = gate_q_shared[lane];
        int lo = (int)(q & 0x0F0F0F0FU), hi = (int)((q >> 4U) & 0x0F0F0F0FU);
        unsigned int uq = Pair ? up_q_shared[lane] : 0U;
        int ulo = (int)(uq & 0x0F0F0F0FU), uhi = (int)((uq >> 4U) & 0x0F0F0F0FU);
        unsigned long long xb = (unsigned long long)batch_row * cols + (block << 8U);
        int x0 = *(const int*)(q8 + xb + group0 * 32ULL + position);
        int x1 = *(const int*)(q8 + xb + group1 * 32ULL + position);
        int sum0 = lokai_dp4a_s32(0x01010101, x0, 0);
        int sum1 = lokai_dp4a_s32(0x01010101, x1, 0);
        int dot0 = lokai_dp4a_s32(lo, x0, 0), dot1 = lokai_dp4a_s32(hi, x1, 0);
        unsigned long long sb = (unsigned long long)batch_row * (cols >> 5U) + block * 8ULL;
        float s0 = scales[sb + group0], s1 = scales[sb + group1];
        acc += s0 * (d * (float)(word & 63U) * (float)dot0 -
            dm * (float)((word >> 6U) & 63U) * (float)sum0);
        acc += s1 * (d * (float)((word >> 12U) & 63U) * (float)dot1 -
            dm * (float)((word >> 18U) & 63U) * (float)sum1);
        if (Pair) {
            int udot0 = lokai_dp4a_s32(ulo, x0, 0), udot1 = lokai_dp4a_s32(uhi, x1, 0);
            up_acc += s0 * (ud * (float)(uw & 63U) * (float)udot0 -
                udm * (float)((uw >> 6U) & 63U) * (float)sum0);
            up_acc += s1 * (ud * (float)((uw >> 12U) & 63U) * (float)udot1 -
                udm * (float)((uw >> 18U) & 63U) * (float)sum1);
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
        if (Pair) up_acc += __shfl_down_sync(0xFFFFFFFFU, up_acc, offset);
    }
    if (lane == 0U) {
        float value = acc;
        if (Pair) value = (value * (1.0f / (1.0f + expf(-value)))) * up_acc;
        unsigned long long index = (unsigned long long)batch_row * rows + row;
        if (Residual) {
            float projected = alpha * value;
            out[index] = residual[index] + residual_scale * projected;
        } else {
            lokai_write_axpby(out, index, alpha, value, beta);
        }
    }
}

extern "C" __global__ void lokai_probe_q4_k_q8_vector_header_tile4_f32(
    const signed char* x, const float* scales, const unsigned char* payload,
    float* out, unsigned long long batch, unsigned long long rows,
    unsigned long long cols, float alpha, float beta
) {
    if (batch == 4ULL) {
        lokai_prompt_q4_q8_row_parallel4_impl<false, false>(
            x, scales, payload, 0, 0, out, batch, rows, cols, alpha, beta, 0.0f
        );
    } else {
        lokai_prompt_q4_q8_vector_tile4_dispatch<false, false>(
            x, scales, payload, 0, 0, out, batch, rows, cols, alpha, beta, 0.0f
        );
    }
}

extern "C" __global__ void lokai_probe_q4_k_q8_vector_header_tile4_residual_f32(
    const signed char* q8, const float* scales, const unsigned char* payload,
    const float* residual, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha,
    float residual_scale
) {
    if (batch == 4ULL) {
        lokai_prompt_q4_q8_row_parallel4_impl<false, true>(
            q8, scales, payload, 0, residual, out, batch, rows, cols, alpha, 0.0f,
            residual_scale
        );
    } else {
        lokai_prompt_q4_q8_vector_tile4_dispatch<false, true>(
            q8, scales, payload, 0, residual, out, batch, rows, cols, alpha, 0.0f,
            residual_scale
        );
    }
}

// Grouped attention retains the qualified tile-4 geometry. Code 29 changes
// only FFN row ownership; attention source and output ordering remain exact.
extern "C" __global__ void lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32(
    const signed char* __restrict__ q8,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ payload0,
    const unsigned char* __restrict__ payload1,
    const unsigned char* __restrict__ payload2,
    const unsigned char* __restrict__ payload3,
    float* __restrict__ joined_out,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long projection_count,
    unsigned long long cols
) {
    if (!q8 || !scales || !payload0 || !payload1 || !payload2 || !joined_out ||
        projection_count < 2ULL || projection_count > 4ULL ||
        (projection_count == 4ULL && !payload3) || !cols || (cols & 255ULL) ||
        blockDim.x < 32U || (blockDim.x & 31U) || blockIdx.y != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned long long joined_row =
        (unsigned long long)blockIdx.x * (blockDim.x >> 5U) +
        (threadIdx.x >> 5U);
    unsigned long long prefix1 = rows0;
    unsigned long long prefix2 = prefix1 + rows1;
    unsigned long long prefix3 = prefix2 + rows2;
    unsigned long long total = prefix3 + rows3;
    if (joined_row >= total) return;

    const unsigned char* payload;
    unsigned long long local_row;
    unsigned long long projection_base;
    unsigned long long role_rows;
    if (joined_row < prefix1) {
        payload = payload0;
        local_row = joined_row;
        projection_base = 0ULL;
        role_rows = rows0;
    } else if (joined_row < prefix2) {
        payload = payload1;
        local_row = joined_row - prefix1;
        projection_base = rows0 * 4ULL;
        role_rows = rows1;
    } else if (joined_row < prefix3) {
        payload = payload2;
        local_row = joined_row - prefix2;
        projection_base = (rows0 + rows1) * 4ULL;
        role_rows = rows2;
    } else {
        payload = payload3;
        local_row = joined_row - prefix3;
        projection_base = (rows0 + rows1 + rows2) * 4ULL;
        role_rows = rows3;
    }

    unsigned int pair = lane >> 3U, position = (lane & 7U) << 2U;
    unsigned int group0 = pair << 1U, group1 = group0 + 1U;
    unsigned long long blocks = cols >> 8U;
    unsigned long long row_base = local_row * blocks * 144ULL;
    float acc[4] = {};
    for (unsigned long long block = 0ULL; block < blocks; ++block) {
        unsigned long long base = row_base + block * 144ULL;
        uint4 header = *(const uint4*)(payload + base);
        float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);
        float dm = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));
        unsigned int word = lokai_q4_q8_pb1_header_factors(header, pair);
        unsigned long long packed_offset = base + 16ULL + pair * 32ULL + position;
        unsigned int q = *(const unsigned int*)(payload + packed_offset);
        int lo = (int)(q & 0x0F0F0F0FU), hi = (int)((q >> 4U) & 0x0F0F0F0FU);
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            unsigned long long xb = (unsigned long long)tile * cols + (block << 8U);
            int x0 = *(const int*)(q8 + xb + group0 * 32ULL + position);
            int x1 = *(const int*)(q8 + xb + group1 * 32ULL + position);
            int sum0 = lokai_dp4a_s32(0x01010101, x0, 0);
            int sum1 = lokai_dp4a_s32(0x01010101, x1, 0);
            int dot0 = lokai_dp4a_s32(lo, x0, 0), dot1 = lokai_dp4a_s32(hi, x1, 0);
            unsigned long long sb = (unsigned long long)tile * (cols >> 5U) + block * 8ULL;
            float s0 = scales[sb + group0], s1 = scales[sb + group1];
            acc[tile] += s0 * (d * (float)(word & 63U) * (float)dot0 -
                dm * (float)((word >> 6U) & 63U) * (float)sum0);
            acc[tile] += s1 * (d * (float)((word >> 12U) & 63U) * (float)dot1 -
                dm * (float)((word >> 18U) & 63U) * (float)sum1);
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            acc[tile] += __shfl_down_sync(0xFFFFFFFFU, acc[tile], offset);
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            joined_out[projection_base + (unsigned long long)tile * role_rows + local_row] =
                acc[tile];
        }
    }
}

extern "C" __global__ void lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32(
    const signed char* x, const float* scales, const unsigned char* gate,
    const unsigned char* up, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols
) {
    if (batch == 4ULL) {
        lokai_prompt_q4_q8_row_parallel4_impl<true, false>(
            x, scales, gate, up, 0, out, batch, rows, cols, 1.0f, 0.0f, 0.0f
        );
    } else {
        lokai_prompt_q4_q8_vector_tile4_dispatch<true, false>(
            x, scales, gate, up, 0, out, batch, rows, cols, 1.0f, 0.0f, 0.0f
        );
    }
}
