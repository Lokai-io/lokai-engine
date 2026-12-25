// PB1 grouped attention-input projection using the qualified MMVQ geometry:
// four warps cooperate on one joined output row while eight 16-thread lanes
// process independent Q4_K blocks per iteration.

extern "C" __global__ void lokai_probe_q4_k_q8_grouped_mmvq4x128_f32(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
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
    if (q8 == 0 || q8_scales == 0 || joined_out == 0 ||
        projection_count < 2ULL || projection_count > 4ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL ||
        blockDim.x != 128U || blockIdx.y != 0U) {
        return;
    }

    unsigned long long prefix1 = rows0;
    unsigned long long prefix2 = prefix1 + rows1;
    unsigned long long prefix3 = prefix2 + rows2;
    unsigned long long total = prefix3 + rows3;
    unsigned long long joined_row = (unsigned long long)blockIdx.x;
    if (joined_row >= total) {
        return;
    }

    const unsigned char* payload;
    unsigned long long local_row;
    if (joined_row < prefix1) {
        payload = payload0;
        local_row = joined_row;
    } else if (joined_row < prefix2) {
        payload = payload1;
        local_row = joined_row - prefix1;
    } else if (joined_row < prefix3) {
        payload = payload2;
        local_row = joined_row - prefix2;
    } else {
        payload = payload3;
        local_row = joined_row - prefix3;
    }
    if (payload == 0) {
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
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long row_base = local_row * blocks_per_row * 144ULL;
    float acc = 0.0f;

    for (unsigned long long block = (unsigned long long)block_slot;
         block < blocks_per_row; block += 8ULL) {
        unsigned long long base = row_base + block * 144ULL;
        uint4 header = *(const uint4*)(payload + base);
        float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);
        float dmin = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));
        unsigned int factors = lokai_q4_q8_pb1_header_factors(header, pair);

        unsigned long long packed_base = base + 16ULL + pair * 32ULL;
        unsigned int packed0 = *(const unsigned int*)(payload + packed_base + position0);
        unsigned int packed1 = *(const unsigned int*)(payload + packed_base + position1);
        int q4_low0 = (int)(packed0 & 0x0F0F0F0FU);
        int q4_low1 = (int)(packed1 & 0x0F0F0F0FU);
        int q4_high0 = (int)((packed0 >> 4U) & 0x0F0F0F0FU);
        int q4_high1 = (int)((packed1 >> 4U) & 0x0F0F0F0FU);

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
        int dot0 = lokai_dp4a_s32(q4_low0, activation00, 0);
        dot0 = lokai_dp4a_s32(q4_low1, activation01, dot0);
        int dot1 = lokai_dp4a_s32(q4_high0, activation10, 0);
        dot1 = lokai_dp4a_s32(q4_high1, activation11, dot1);
        float scale0 = q8_scales[block * 8ULL + group0];
        float scale1 = q8_scales[block * 8ULL + group1];
        acc += scale0 *
            (d * (float)(factors & 63U) * (float)dot0 -
             dmin * (float)((factors >> 6U) & 63U) * (float)sum0);
        acc += scale1 *
            (d * (float)((factors >> 12U) & 63U) * (float)dot1 -
             dmin * (float)((factors >> 18U) & 63U) * (float)sum1);
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    __shared__ float partial[4];
    if (lane == 0U) {
        partial[warp] = acc;
    }
    __syncthreads();

    if (warp != 0U) {
        return;
    }
    acc = lane < 4U ? partial[lane] : 0.0f;
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        joined_out[joined_row] = acc;
    }
}
