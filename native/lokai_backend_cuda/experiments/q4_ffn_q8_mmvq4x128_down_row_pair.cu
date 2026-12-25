// PB1 Q4_K x Q8_1 down-projection experiment: 128 threads cooperate on
// two adjacent output rows. Both rows retain the qualified MMVQ accumulation
// order while sharing activation loads, scales, and activation sums.

__device__ __forceinline__ void lokai_probe_q4_q8_mmvq4x128_down_row_pair(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float residual_scale
) {
    if (q8 == 0 || q8_scales == 0 || payload == 0 || residual == 0 || out == 0 ||
        batch != 1ULL || rows == 0ULL || cols == 0ULL ||
        (cols & 255ULL) != 0ULL || blockDim.x != 128U || blockIdx.y != 0U) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5U;
    unsigned int block_slot = tid >> 4U;
    unsigned int sublane = tid & 15U;
    unsigned int pair = sublane >> 2U;
    unsigned int quartet = sublane & 3U;
    unsigned int position0 = quartet << 2U;
    unsigned int position1 = position0 + 16U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned long long row0 = (unsigned long long)blockIdx.x << 1U;
    if (row0 >= rows) {
        return;
    }
    unsigned long long row1 = row0 + 1ULL;
    bool have_row1 = row1 < rows;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long row_stride = blocks_per_row * 144ULL;
    unsigned long long row0_base = row0 * row_stride;
    unsigned long long row1_base = row1 * row_stride;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (unsigned long long block = (unsigned long long)block_slot;
         block < blocks_per_row; block += 8ULL) {
        unsigned long long base0 = row0_base + block * 144ULL;
        unsigned long long base1 = row1_base + block * 144ULL;
        uint4 header0 = *(const uint4*)(payload + base0);
        uint4 header1 = have_row1 ? *(const uint4*)(payload + base1) : header0;
        float d0 = lokai_q4_q8_pb1_header_half((unsigned short)header0.x);
        float dmin0 = lokai_q4_q8_pb1_header_half((unsigned short)(header0.x >> 16U));
        float d1 = lokai_q4_q8_pb1_header_half((unsigned short)header1.x);
        float dmin1 = lokai_q4_q8_pb1_header_half((unsigned short)(header1.x >> 16U));
        unsigned int factors0 = lokai_q4_q8_pb1_header_factors(header0, pair);
        unsigned int factors1 = lokai_q4_q8_pb1_header_factors(header1, pair);

        unsigned long long packed_delta = 16ULL + pair * 32ULL;
        unsigned int packed00 = *(const unsigned int*)(
            payload + base0 + packed_delta + position0
        );
        unsigned int packed01 = *(const unsigned int*)(
            payload + base0 + packed_delta + position1
        );
        unsigned int packed10 = have_row1
            ? *(const unsigned int*)(payload + base1 + packed_delta + position0)
            : packed00;
        unsigned int packed11 = have_row1
            ? *(const unsigned int*)(payload + base1 + packed_delta + position1)
            : packed01;
        int low00 = (int)(packed00 & 0x0F0F0F0FU);
        int low01 = (int)(packed01 & 0x0F0F0F0FU);
        int high00 = (int)((packed00 >> 4U) & 0x0F0F0F0FU);
        int high01 = (int)((packed01 >> 4U) & 0x0F0F0F0FU);
        int low10 = (int)(packed10 & 0x0F0F0F0FU);
        int low11 = (int)(packed11 & 0x0F0F0F0FU);
        int high10 = (int)((packed10 >> 4U) & 0x0F0F0F0FU);
        int high11 = (int)((packed11 >> 4U) & 0x0F0F0F0FU);

        unsigned long long activation_base = block << 8U;
        unsigned long long activation_group0 =
            activation_base + (unsigned long long)group0 * 32ULL;
        unsigned long long activation_group1 =
            activation_base + (unsigned long long)group1 * 32ULL;
        int activation00 = *(const int*)(q8 + activation_group0 + position0);
        int activation01 = *(const int*)(q8 + activation_group0 + position1);
        int activation10 = *(const int*)(q8 + activation_group1 + position0);
        int activation11 = *(const int*)(q8 + activation_group1 + position1);

        int sum0 = lokai_dp4a_s32(0x01010101, activation00, 0);
        sum0 = lokai_dp4a_s32(0x01010101, activation01, sum0);
        int sum1 = lokai_dp4a_s32(0x01010101, activation10, 0);
        sum1 = lokai_dp4a_s32(0x01010101, activation11, sum1);
        int dot00 = lokai_dp4a_s32(low00, activation00, 0);
        dot00 = lokai_dp4a_s32(low01, activation01, dot00);
        int dot01 = lokai_dp4a_s32(high00, activation10, 0);
        dot01 = lokai_dp4a_s32(high01, activation11, dot01);
        int dot10 = lokai_dp4a_s32(low10, activation00, 0);
        dot10 = lokai_dp4a_s32(low11, activation01, dot10);
        int dot11 = lokai_dp4a_s32(high10, activation10, 0);
        dot11 = lokai_dp4a_s32(high11, activation11, dot11);
        float scale0 = q8_scales[block * 8ULL + group0];
        float scale1 = q8_scales[block * 8ULL + group1];
        acc0 += scale0 *
            (d0 * (float)(factors0 & 63U) * (float)dot00 -
             dmin0 * (float)((factors0 >> 6U) & 63U) * (float)sum0);
        acc0 += scale1 *
            (d0 * (float)((factors0 >> 12U) & 63U) * (float)dot01 -
             dmin0 * (float)((factors0 >> 18U) & 63U) * (float)sum1);
        if (have_row1) {
            acc1 += scale0 *
                (d1 * (float)(factors1 & 63U) * (float)dot10 -
                 dmin1 * (float)((factors1 >> 6U) & 63U) * (float)sum0);
            acc1 += scale1 *
                (d1 * (float)((factors1 >> 12U) & 63U) * (float)dot11 -
                 dmin1 * (float)((factors1 >> 18U) & 63U) * (float)sum1);
        }
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc0 += __shfl_down_sync(0xFFFFFFFFU, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFU, acc1, offset);
    }
    __shared__ float partial0[4];
    __shared__ float partial1[4];
    if (lane == 0U) {
        partial0[warp] = acc0;
        partial1[warp] = acc1;
    }
    __syncthreads();

    if (warp != 0U) {
        return;
    }
    acc0 = lane < 4U ? partial0[lane] : 0.0f;
    acc1 = lane < 4U ? partial1[lane] : 0.0f;
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc0 += __shfl_down_sync(0xFFFFFFFFU, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFU, acc1, offset);
    }
    if (lane == 0U) {
        out[row0] = residual[row0] + residual_scale * (alpha * acc0);
        if (have_row1) {
            out[row1] = residual[row1] + residual_scale * (alpha * acc1);
        }
    }
}

extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32(
    const signed char* q8, const float* q8_scales, const unsigned char* payload,
    const float* residual, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha,
    float residual_scale
) {
    lokai_probe_q4_q8_mmvq4x128_down_row_pair(
        q8, q8_scales, payload, residual, out, batch, rows, cols, alpha,
        residual_scale
    );
}
