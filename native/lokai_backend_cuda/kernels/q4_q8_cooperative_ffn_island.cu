struct lokai_cooperative_grid_workspace {
    unsigned int size;
    unsigned int barrier;
};

__device__ __forceinline__ volatile unsigned int* lokai_cooperative_grid_barrier() {
    unsigned int high;
    unsigned int low;
    asm("mov.u32 %0, %%envreg1;" : "=r"(high));
    asm("mov.u32 %0, %%envreg2;" : "=r"(low));
    unsigned long long address =
        ((unsigned long long)high << 32U) | (unsigned long long)low;
    lokai_cooperative_grid_workspace* workspace =
        (lokai_cooperative_grid_workspace*)address;
    return workspace == 0 ? 0 : &workspace->barrier;
}

__device__ __forceinline__ void lokai_cooperative_grid_sync() {
    __syncthreads();
    if (threadIdx.x == 0U) {
        volatile unsigned int* barrier = lokai_cooperative_grid_barrier();
        if (barrier == 0) {
            asm volatile("trap;");
        }
        unsigned int expected = gridDim.x * gridDim.y * gridDim.z;
        unsigned int increment = blockIdx.x == 0U && blockIdx.y == 0U && blockIdx.z == 0U
            ? 0x80000000U - (expected - 1U)
            : 1U;
        unsigned int prior;
        asm volatile(
            "atom.add.release.gpu.u32 %0, [%1], %2;"
            : "=r"(prior)
            : "l"((unsigned int*)barrier), "r"(increment)
            : "memory"
        );
        unsigned int current;
        do {
            asm volatile(
                "ld.acquire.gpu.u32 %0, [%1];"
                : "=r"(current)
                : "l"((unsigned int*)barrier)
                : "memory"
            );
        } while (((prior ^ current) & 0x80000000U) == 0U);
    }
    __syncthreads();
}

// One cooperative launch owns the complete cached-token FFN lifecycle. The
// row dot products and Q8 quantizer preserve the accepted code26 operation
// order; grid barriers only replace host-visible launch boundaries.
template<bool Pair, bool Residual>
__device__ __forceinline__ void lokai_q4_q8_cooperative_ffn_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    const unsigned char* __restrict__ second_payload,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long row,
    unsigned long long rows,
    unsigned long long cols,
    float residual_scale
) {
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
    unsigned long long row_base = row * blocks_per_row * 144ULL;
    float acc = 0.0f;
    float second_acc = 0.0f;

    for (unsigned long long block = (unsigned long long)block_slot;
         block < blocks_per_row; block += 8ULL) {
        unsigned long long base = row_base + block * 144ULL;
        uint4 header = *(const uint4*)(payload + base);
        float d = lokai_q4_q8_pb1_header_half((unsigned short)header.x);
        float dmin = lokai_q4_q8_pb1_header_half((unsigned short)(header.x >> 16U));
        unsigned int factors = lokai_q4_q8_pb1_header_factors(header, pair);

        float second_d = 0.0f;
        float second_dmin = 0.0f;
        unsigned int second_factors = 0U;
        if (Pair) {
            uint4 second_header = *(const uint4*)(second_payload + base);
            second_d = lokai_q4_q8_pb1_header_half((unsigned short)second_header.x);
            second_dmin = lokai_q4_q8_pb1_header_half(
                (unsigned short)(second_header.x >> 16U)
            );
            second_factors = lokai_q4_q8_pb1_header_factors(second_header, pair);
        }

        unsigned long long packed_base = base + 16ULL + pair * 32ULL;
        unsigned int packed0 = *(const unsigned int*)(payload + packed_base + position0);
        unsigned int packed1 = *(const unsigned int*)(payload + packed_base + position1);
        int q4_low0 = (int)(packed0 & 0x0F0F0F0FU);
        int q4_low1 = (int)(packed1 & 0x0F0F0F0FU);
        int q4_high0 = (int)((packed0 >> 4U) & 0x0F0F0F0FU);
        int q4_high1 = (int)((packed1 >> 4U) & 0x0F0F0F0FU);

        unsigned int second_packed0 = Pair
            ? *(const unsigned int*)(second_payload + packed_base + position0)
            : 0U;
        unsigned int second_packed1 = Pair
            ? *(const unsigned int*)(second_payload + packed_base + position1)
            : 0U;
        int second_low0 = (int)(second_packed0 & 0x0F0F0F0FU);
        int second_low1 = (int)(second_packed1 & 0x0F0F0F0FU);
        int second_high0 = (int)((second_packed0 >> 4U) & 0x0F0F0F0FU);
        int second_high1 = (int)((second_packed1 >> 4U) & 0x0F0F0F0FU);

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

        if (Pair) {
            int second_dot0 = lokai_dp4a_s32(second_low0, activation00, 0);
            second_dot0 = lokai_dp4a_s32(second_low1, activation01, second_dot0);
            int second_dot1 = lokai_dp4a_s32(second_high0, activation10, 0);
            second_dot1 = lokai_dp4a_s32(second_high1, activation11, second_dot1);
            second_acc += scale0 *
                (second_d * (float)(second_factors & 63U) * (float)second_dot0 -
                 second_dmin * (float)((second_factors >> 6U) & 63U) * (float)sum0);
            second_acc += scale1 *
                (second_d * (float)((second_factors >> 12U) & 63U) *
                     (float)second_dot1 -
                 second_dmin * (float)((second_factors >> 18U) & 63U) *
                     (float)sum1);
        }
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
        if (Pair) {
            second_acc += __shfl_down_sync(0xFFFFFFFFU, second_acc, offset);
        }
    }
    __shared__ float partial[4];
    __shared__ float second_partial[4];
    if (lane == 0U) {
        partial[warp] = acc;
        if (Pair) {
            second_partial[warp] = second_acc;
        }
    }
    __syncthreads();
    if (warp == 0U) {
        acc = lane < 4U ? partial[lane] : 0.0f;
        second_acc = Pair && lane < 4U ? second_partial[lane] : 0.0f;
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
            if (Pair) {
                second_acc += __shfl_down_sync(0xFFFFFFFFU, second_acc, offset);
            }
        }
        if (lane == 0U) {
            float value = acc;
            if (Pair) {
                value = (value * (1.0f / (1.0f + expf(-value)))) * second_acc;
            }
            out[row] = Residual
                ? residual[row] + residual_scale * value
                : value;
        }
    }
    __syncthreads();
}

extern "C" __global__ void lokai_mlf_q4_k_q8_1_cooperative_ffn_island_f32(
    signed char* __restrict__ q8,
    float* __restrict__ q8_scales,
    const unsigned char* __restrict__ gate_payload,
    const unsigned char* __restrict__ up_payload,
    float* __restrict__ activated,
    const unsigned char* __restrict__ down_payload,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long hidden,
    unsigned long long intermediate,
    float residual_scale
) {
    if (q8 == 0 || q8_scales == 0 || gate_payload == 0 || up_payload == 0 ||
        activated == 0 || down_payload == 0 || residual == 0 || out == 0 ||
        hidden != 5120ULL || intermediate != 17408ULL || blockDim.x != 128U ||
        blockDim.y != 1U || blockDim.z != 1U || gridDim.y != 1U || gridDim.z != 1U) {
        return;
    }

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < intermediate; row += (unsigned long long)gridDim.x) {
        lokai_q4_q8_cooperative_ffn_row<true, false>(
            q8, q8_scales, gate_payload, up_payload, 0, activated,
            row, intermediate, hidden, 0.0f
        );
    }
    lokai_cooperative_grid_sync();

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long group_count = intermediate >> 5U;
    unsigned long long warp_count = (unsigned long long)gridDim.x * 4ULL;
    for (unsigned long long group = (unsigned long long)blockIdx.x * 4ULL + warp;
         group < group_count; group += warp_count) {
        unsigned long long index = group * 32ULL + (unsigned long long)lane;
        float value = activated[index];
        float maximum = fabsf(value);
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            maximum = fmaxf(maximum, __shfl_down_sync(0xFFFFFFFFU, maximum, offset));
        }
        maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
        float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
        int quantized = scale > 0.0f ? __float2int_rn(value / scale) : 0;
        quantized = max(-127, min(127, quantized));
        q8[index] = (signed char)quantized;
        if (lane == 0U) {
            q8_scales[group] = scale;
        }
    }
    lokai_cooperative_grid_sync();

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < hidden; row += (unsigned long long)gridDim.x) {
        lokai_q4_q8_cooperative_ffn_row<false, true>(
            q8, q8_scales, down_payload, 0, residual, out,
            row, hidden, intermediate, residual_scale
        );
    }
}
