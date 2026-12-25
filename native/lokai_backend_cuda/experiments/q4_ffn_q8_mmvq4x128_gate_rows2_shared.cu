// PB4 gate/up candidate: two independent 4x128 row reductions share each
// eight-block Q4_K weight tile while retaining the qualified PB1 arithmetic.

__device__ __forceinline__ void lokai_probe_q4_q8_mmvq4x128_gate_rows2_shared(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ gate_payload,
    const unsigned char* __restrict__ up_payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols
) {
    if (q8 == 0 || q8_scales == 0 || gate_payload == 0 || up_payload == 0 ||
        out == 0 || batch != 4ULL || rows == 0ULL || cols == 0ULL ||
        (cols & 255ULL) != 0ULL || blockDim.x != 256U || blockIdx.y >= 2U) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int cta_row = tid >> 7U;
    unsigned int local_tid = tid & 127U;
    unsigned int lane = local_tid & 31U;
    unsigned int warp = local_tid >> 5U;
    unsigned int block_slot = local_tid >> 4U;
    unsigned int sublane = local_tid & 15U;
    unsigned int pair = sublane >> 2U;
    unsigned int quartet = sublane & 3U;
    unsigned int position0 = quartet << 2U;
    unsigned int position1 = position0 + 16U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long row = (unsigned long long)blockIdx.x;
    unsigned long long batch_row =
        (unsigned long long)blockIdx.y * 2ULL + (unsigned long long)cta_row;
    unsigned long long activation_row_base = batch_row * cols;
    unsigned long long scale_row_base = batch_row * (cols >> 5U);
    unsigned long long output_row = batch_row * rows + row;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long row_base = row * blocks_per_row * 144ULL;
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    __shared__ __align__(16) unsigned char gate_stage[8U * 144U];
    __shared__ __align__(16) unsigned char up_stage[8U * 144U];

    for (unsigned long long block_base = 0ULL;
         block_base < blocks_per_row; block_base += 8ULL) {
        unsigned long long stage_blocks = blocks_per_row - block_base;
        stage_blocks = stage_blocks < 8ULL ? stage_blocks : 8ULL;
        unsigned int stage_bytes = (unsigned int)(stage_blocks * 144ULL);
        unsigned long long source_base = row_base + block_base * 144ULL;
        for (unsigned int offset = tid * 16U; offset < stage_bytes;
             offset += blockDim.x * 16U) {
            *(uint4*)(gate_stage + offset) =
                *(const uint4*)(gate_payload + source_base + (unsigned long long)offset);
            *(uint4*)(up_stage + offset) =
                *(const uint4*)(up_payload + source_base + (unsigned long long)offset);
        }
        __syncthreads();

        unsigned long long block = block_base + (unsigned long long)block_slot;
        if (row < rows && block < blocks_per_row) {
            unsigned long long base = (unsigned long long)block_slot * 144ULL;
            uint4 gate_header = *(const uint4*)(gate_stage + base);
            float gate_d = lokai_q4_q8_pb1_header_half((unsigned short)gate_header.x);
            float gate_dmin = lokai_q4_q8_pb1_header_half(
                (unsigned short)(gate_header.x >> 16U)
            );
            unsigned int gate_factors =
                lokai_q4_q8_pb1_header_factors(gate_header, pair);
            uint4 up_header = *(const uint4*)(up_stage + base);
            float up_d = lokai_q4_q8_pb1_header_half((unsigned short)up_header.x);
            float up_dmin = lokai_q4_q8_pb1_header_half(
                (unsigned short)(up_header.x >> 16U)
            );
            unsigned int up_factors = lokai_q4_q8_pb1_header_factors(up_header, pair);

            unsigned long long packed_base = base + 16ULL + pair * 32ULL;
            unsigned int gate_packed0 =
                *(const unsigned int*)(gate_stage + packed_base + position0);
            unsigned int gate_packed1 =
                *(const unsigned int*)(gate_stage + packed_base + position1);
            int gate_low0 = (int)(gate_packed0 & 0x0F0F0F0FU);
            int gate_low1 = (int)(gate_packed1 & 0x0F0F0F0FU);
            int gate_high0 = (int)((gate_packed0 >> 4U) & 0x0F0F0F0FU);
            int gate_high1 = (int)((gate_packed1 >> 4U) & 0x0F0F0F0FU);
            unsigned int up_packed0 =
                *(const unsigned int*)(up_stage + packed_base + position0);
            unsigned int up_packed1 =
                *(const unsigned int*)(up_stage + packed_base + position1);
            int up_low0 = (int)(up_packed0 & 0x0F0F0F0FU);
            int up_low1 = (int)(up_packed1 & 0x0F0F0F0FU);
            int up_high0 = (int)((up_packed0 >> 4U) & 0x0F0F0F0FU);
            int up_high1 = (int)((up_packed1 >> 4U) & 0x0F0F0F0FU);

            unsigned long long activation_base = block << 8U;
            unsigned long long activation_group0 =
                activation_row_base + activation_base + (unsigned long long)group0 * 32ULL;
            unsigned long long activation_group1 =
                activation_row_base + activation_base + (unsigned long long)group1 * 32ULL;
            int activation00 = *(const int*)(q8 + activation_group0 + position0);
            int activation01 = *(const int*)(q8 + activation_group0 + position1);
            int activation10 = *(const int*)(q8 + activation_group1 + position0);
            int activation11 = *(const int*)(q8 + activation_group1 + position1);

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
            float scale0 = q8_scales[scale_row_base + block * 8ULL + group0];
            float scale1 = q8_scales[scale_row_base + block * 8ULL + group1];
            gate_acc += scale0 *
                (gate_d * (float)(gate_factors & 63U) * (float)gate_dot0 -
                 gate_dmin * (float)((gate_factors >> 6U) & 63U) * (float)sum0);
            gate_acc += scale1 *
                (gate_d * (float)((gate_factors >> 12U) & 63U) * (float)gate_dot1 -
                 gate_dmin * (float)((gate_factors >> 18U) & 63U) * (float)sum1);
            up_acc += scale0 *
                (up_d * (float)(up_factors & 63U) * (float)up_dot0 -
                 up_dmin * (float)((up_factors >> 6U) & 63U) * (float)sum0);
            up_acc += scale1 *
                (up_d * (float)((up_factors >> 12U) & 63U) * (float)up_dot1 -
                 up_dmin * (float)((up_factors >> 18U) & 63U) * (float)sum1);
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_acc += __shfl_down_sync(0xFFFFFFFFU, gate_acc, offset);
        up_acc += __shfl_down_sync(0xFFFFFFFFU, up_acc, offset);
    }
    __shared__ float gate_partial[8];
    __shared__ float up_partial[8];
    unsigned int partial_base = cta_row << 2U;
    if (lane == 0U) {
        gate_partial[partial_base + warp] = gate_acc;
        up_partial[partial_base + warp] = up_acc;
    }
    __syncthreads();

    if (warp != 0U || row >= rows) {
        return;
    }
    gate_acc = lane < 4U ? gate_partial[partial_base + lane] : 0.0f;
    up_acc = lane < 4U ? up_partial[partial_base + lane] : 0.0f;
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_acc += __shfl_down_sync(0xFFFFFFFFU, gate_acc, offset);
        up_acc += __shfl_down_sync(0xFFFFFFFFU, up_acc, offset);
    }
    if (lane == 0U) {
        out[output_row] =
            (gate_acc * (1.0f / (1.0f + expf(-gate_acc)))) * up_acc;
    }
}

extern "C" __global__ void lokai_mlf_q4_k_gate_up_silu_q8_1_rows2_shared_f32(
    const signed char* q8, const float* q8_scales,
    const unsigned char* gate_payload, const unsigned char* up_payload,
    float* out, unsigned long long batch, unsigned long long rows,
    unsigned long long cols
) {
    lokai_probe_q4_q8_mmvq4x128_gate_rows2_shared(
        q8, q8_scales, gate_payload, up_payload, out, batch, rows, cols
    );
}
