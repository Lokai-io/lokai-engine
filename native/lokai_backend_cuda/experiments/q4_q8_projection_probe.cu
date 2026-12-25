// Admission probe for a Q4_K weight x Q8 activation PB1 projection path.
// This source is intentionally not part of the production function table.

__device__ __forceinline__ float lokai_probe_f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000U)) << 16;
    unsigned int exp = (unsigned int)((h >> 10) & 0x1FU);
    unsigned int mant = (unsigned int)(h & 0x03FFU);
    unsigned int out;
    if (exp == 0U) {
        if (mant == 0U) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFU;
            out = sign | ((unsigned int)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp - 15U + 127U) << 23) | (mant << 13);
    }
    return __uint_as_float(out);
}

__device__ __forceinline__ float lokai_probe_warp_sum(float value) {
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value += __shfl_down_sync(0xFFFFFFFFU, value, offset);
    }
    return value;
}

__device__ __forceinline__ float lokai_probe_warp_max(float value) {
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value = fmaxf(value, __shfl_down_sync(0xFFFFFFFFU, value, offset));
    }
    return value;
}

__device__ __forceinline__ int lokai_probe_dp4a(int left, int right, int accumulator) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(result)
        : "r"(left), "r"(right), "r"(accumulator));
    return result;
}

__device__ __forceinline__ int lokai_probe_iq4_nl_value(unsigned int index) {
    switch (index & 15U) {
        case 0U: return -127;
        case 1U: return -104;
        case 2U: return -83;
        case 3U: return -65;
        case 4U: return -49;
        case 5U: return -35;
        case 6U: return -22;
        case 7U: return -10;
        case 8U: return 1;
        case 9U: return 13;
        case 10U: return 25;
        case 11U: return 38;
        case 12U: return 53;
        case 13U: return 69;
        case 14U: return 89;
        default: return 113;
    }
}

__device__ __forceinline__ void lokai_probe_q4_factors(
    const unsigned char* __restrict__ scales,
    unsigned int group,
    unsigned int* scale,
    unsigned int* minimum
) {
    if (group < 4U) {
        *scale = (unsigned int)(scales[group] & 0x3FU);
        *minimum = (unsigned int)(scales[4U + group] & 0x3FU);
        return;
    }
    unsigned int index = group - 4U;
    unsigned int mixed = (unsigned int)scales[8U + index];
    *scale = (mixed & 0x0FU) | (((unsigned int)scales[index] >> 2U) & 0x30U);
    *minimum = (mixed >> 4U) |
        (((unsigned int)scales[4U + index] >> 2U) & 0x30U);
}

__device__ __forceinline__ float lokai_probe_q4_value_current(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int inblock,
    float d,
    float dmin
) {
    const unsigned char* scales = payload + base + 4ULL;
    const unsigned char* quants = payload + base + 16ULL;
    unsigned int group = inblock >> 5U;
    unsigned int lane = inblock & 31U;
    unsigned int scale;
    unsigned int minimum;
    if (group < 4U) {
        scale = (unsigned int)(scales[group] & 0x3FU);
        minimum = (unsigned int)(scales[4U + group] & 0x3FU);
    } else {
        unsigned int index = group - 4U;
        unsigned int mixed = (unsigned int)scales[8U + index];
        scale = (mixed & 0x0FU) | (((unsigned int)scales[index] >> 2U) & 0x30U);
        minimum = (mixed >> 4U) |
            (((unsigned int)scales[4U + index] >> 2U) & 0x30U);
    }
    unsigned char packed = quants[(group >> 1U) * 32U + lane];
    unsigned int quant = (group & 1U) == 0U
        ? (unsigned int)(packed & 0x0FU)
        : (unsigned int)(packed >> 4U);
    return d * (float)scale * (float)quant - dmin * (float)minimum;
}

extern "C" __global__ void lokai_probe_quantize_q8_1_f32(
    const float* __restrict__ x,
    signed char* __restrict__ q8,
    float* __restrict__ q8_scales,
    unsigned long long value_count
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long group =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long index = group * 32ULL + (unsigned long long)lane;
    if (index >= value_count) {
        return;
    }

    float value = x[index];
    float maximum = lokai_probe_warp_max(fabsf(value));
    maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
    float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
    int quantized = scale > 0.0f ? __float2int_rn(value / scale) : 0;
    quantized = max(-127, min(127, quantized));
    q8[index] = (signed char)quantized;
    if (lane == 0U) {
        q8_scales[group] = scale;
    }
}

extern "C" __global__ void lokai_probe_q2_0_f32_current_warp_row(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 63ULL) != 0ULL) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 6U;
    unsigned long long payload_row_base = row * blocks_per_row * 18ULL;
    float acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 18ULL;
        float d = lokai_probe_f16_to_f32(
            (unsigned short)payload[base] |
            ((unsigned short)payload[base + 1ULL] << 8U)
        );
        unsigned long long x_base = block << 6U;
        unsigned int packed0 = (unsigned int)payload[
            base + 2ULL + (unsigned long long)(lane >> 2U)
        ];
        unsigned int shift0 = (lane & 3U) << 1U;
        acc += x[x_base + (unsigned long long)lane] *
            ((float)((int)((packed0 >> shift0) & 0x03U) - 1) * d);
        unsigned int lane1 = lane + 32U;
        unsigned int packed1 = (unsigned int)payload[
            base + 2ULL + (unsigned long long)(lane1 >> 2U)
        ];
        unsigned int shift1 = (lane1 & 3U) << 1U;
        acc += x[x_base + (unsigned long long)lane1] *
            ((float)((int)((packed1 >> shift1) & 0x03U) - 1) * d);
    }
    acc = lokai_probe_warp_sum(acc);
    if (lane == 0U) {
        out[row] = acc;
    }
}

extern "C" __global__ void lokai_probe_q2_0_q8_1_dp4a_warp_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 127ULL) != 0ULL) {
        return;
    }

    unsigned int activation_group = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int weight_block_in_pair = activation_group >> 1U;
    unsigned long long blocks_per_row = cols >> 6U;
    unsigned long long payload_row_base = row * blocks_per_row * 18ULL;
    float acc = 0.0f;
    for (unsigned long long pair = 0ULL; pair < (blocks_per_row >> 1U); ++pair) {
        unsigned long long weight_block =
            (pair << 1U) + (unsigned long long)weight_block_in_pair;
        unsigned long long base = payload_row_base + weight_block * 18ULL;
        float d = segment == 0U
            ? lokai_probe_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8U)
            )
            : 0.0f;
        d = __shfl_sync(0xFFFFFFFFU, d, activation_group << 3U);

        unsigned int codes = (unsigned int)payload[
            base + 2ULL + (unsigned long long)(activation_group & 1U) * 8ULL + segment
        ];
        unsigned int packed_weights =
            (unsigned int)(unsigned char)(signed char)((int)(codes & 0x03U) - 1) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 2U) & 0x03U) - 1) << 8U) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 4U) & 0x03U) - 1) << 16U) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 6U) & 0x03U) - 1) << 24U);
        unsigned long long activation_group_index =
            pair * 4ULL + (unsigned long long)activation_group;
        unsigned long long activation_offset =
            activation_group_index * 32ULL + (unsigned long long)(segment << 2U);
        int packed_activation = *(const int*)(q8 + activation_offset);
        int dot = lokai_probe_dp4a((int)packed_weights, packed_activation, 0);
        acc += d * q8_scales[activation_group_index] * (float)dot;
    }
    acc = lokai_probe_warp_sum(acc);
    if (lane == 0U) {
        out[row] = acc;
    }
}

__device__ __forceinline__ int lokai_probe_q3_k_scale(
    unsigned int a0,
    unsigned int a1,
    unsigned int a2,
    unsigned int index
) {
    const unsigned int mask2 = 0x03030303U;
    const unsigned int mask4 = 0x0F0F0F0FU;
    unsigned int out0 = (a0 & mask4) | (((a2 >> 0U) & mask2) << 4U);
    unsigned int out1 = (a1 & mask4) | (((a2 >> 2U) & mask2) << 4U);
    unsigned int out2 = ((a0 >> 4U) & mask4) | (((a2 >> 4U) & mask2) << 4U);
    unsigned int out3 = ((a1 >> 4U) & mask4) | (((a2 >> 6U) & mask2) << 4U);
    unsigned int word = index < 4U ? out0 :
        (index < 8U ? out1 : (index < 12U ? out2 : out3));
    return (int)((signed char)((word >> ((index & 3U) << 3U)) & 0xFFU));
}

__device__ __forceinline__ unsigned int lokai_probe_load_u32_unaligned(
    const unsigned char* __restrict__ source
) {
    return (unsigned int)source[0] |
        ((unsigned int)source[1] << 8U) |
        ((unsigned int)source[2] << 16U) |
        ((unsigned int)source[3] << 24U);
}

extern "C" __global__ void lokai_probe_q3_k_f32_current_warp_row(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long weight_block = row * blocks_per_row;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = (weight_block + block) * 110ULL;
        float d = lokai_probe_f16_to_f32(
            (unsigned short)payload[base + 108ULL] |
            ((unsigned short)payload[base + 109ULL] << 8U)
        );
        unsigned int a0 = lokai_probe_load_u32_unaligned(payload + base + 96ULL);
        unsigned int a1 = lokai_probe_load_u32_unaligned(payload + base + 100ULL);
        unsigned int a2 = lokai_probe_load_u32_unaligned(payload + base + 104ULL);
        const unsigned char* hmask = payload + base;
        const unsigned char* quants = payload + base + 32ULL;
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
            unsigned int half = group >> 2U;
            unsigned int local_group = group & 3U;
            unsigned int scale_index =
                half * 8U + local_group * 2U + (lane >= 16U ? 1U : 0U);
            unsigned int low =
                ((unsigned int)quants[half * 32U + lane] >> (local_group << 1U)) & 0x03U;
            unsigned int mask = 1U << (half * 4U + local_group);
            int high = ((unsigned int)hmask[lane] & mask) != 0U ? 0 : 4;
            int scale = lokai_probe_q3_k_scale(a0, a1, a2, scale_index);
            unsigned long long column =
                block * 256ULL + (unsigned long long)group * 32ULL + lane;
            float weight = d * (float)(scale - 32) * (float)((int)low - high);
            sum += x[column] * weight;
        }
    }
    sum = lokai_probe_warp_sum(sum);
    if (lane == 0U) {
        out[row] = sum;
    }
}

extern "C" __global__ void lokai_probe_q3_k_f32_vector_headers_warp_row(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 110ULL;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 110ULL;
        float d = 0.0f;
        unsigned int a0 = 0U;
        unsigned int a1 = 0U;
        unsigned int a2 = 0U;
        if (lane == 0U) {
            d = lokai_probe_f16_to_f32(
                (unsigned short)payload[base + 108ULL] |
                ((unsigned short)payload[base + 109ULL] << 8U)
            );
            a0 = lokai_probe_load_u32_unaligned(payload + base + 96ULL);
            a1 = lokai_probe_load_u32_unaligned(payload + base + 100ULL);
            a2 = lokai_probe_load_u32_unaligned(payload + base + 104ULL);
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        a0 = __shfl_sync(0xFFFFFFFFU, a0, 0);
        a1 = __shfl_sync(0xFFFFFFFFU, a1, 0);
        a2 = __shfl_sync(0xFFFFFFFFU, a2, 0);
        unsigned int hmask = (unsigned int)payload[base + lane];
        unsigned int quant0 = (unsigned int)payload[base + 32ULL + lane];
        unsigned int quant1 = (unsigned int)payload[base + 64ULL + lane];
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
            unsigned int half = group >> 2U;
            unsigned int local_group = group & 3U;
            unsigned int scale_index =
                half * 8U + local_group * 2U + (lane >= 16U ? 1U : 0U);
            unsigned int quant = half == 0U ? quant0 : quant1;
            unsigned int low = (quant >> (local_group << 1U)) & 0x03U;
            unsigned int mask = 1U << (half * 4U + local_group);
            int high = (hmask & mask) != 0U ? 0 : 4;
            int scale = lokai_probe_q3_k_scale(a0, a1, a2, scale_index);
            unsigned long long column =
                block * 256ULL + (unsigned long long)group * 32ULL + lane;
            float weight = d * (float)(scale - 32) * (float)((int)low - high);
            sum += x[column] * weight;
        }
    }
    sum = lokai_probe_warp_sum(sum);
    if (lane == 0U) {
        out[row] = sum;
    }
}

extern "C" __global__ void lokai_probe_q3_k_q8_1_dp4a_warp_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 110ULL;
    float acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 110ULL;
        float d = 0.0f;
        int scale0 = 0;
        int scale1 = 0;
        if (segment == 0U) {
            d = lokai_probe_f16_to_f32(
                (unsigned short)payload[base + 108ULL] |
                ((unsigned short)payload[base + 109ULL] << 8U)
            );
        }
        if (segment == 0U || segment == 4U) {
            unsigned int a0 = lokai_probe_load_u32_unaligned(payload + base + 96ULL);
            unsigned int a1 = lokai_probe_load_u32_unaligned(payload + base + 100ULL);
            unsigned int a2 = lokai_probe_load_u32_unaligned(payload + base + 104ULL);
            unsigned int scale_index0 = pair * 4U + (segment >> 2U);
            scale0 = lokai_probe_q3_k_scale(a0, a1, a2, scale_index0) - 32;
            scale1 = lokai_probe_q3_k_scale(a0, a1, a2, scale_index0 + 2U) - 32;
        }
        unsigned int pair_source_lane = pair << 3U;
        unsigned int scale_source_lane = pair_source_lane + (segment >= 4U ? 4U : 0U);
        d = __shfl_sync(0xFFFFFFFFU, d, pair_source_lane);
        scale0 = __shfl_sync(0xFFFFFFFFU, scale0, scale_source_lane);
        scale1 = __shfl_sync(0xFFFFFFFFU, scale1, scale_source_lane);

        unsigned int half0 = group0 >> 2U;
        unsigned int local0 = group0 & 3U;
        unsigned int half1 = group1 >> 2U;
        unsigned int local1 = group1 & 3U;
        unsigned int qbytes0 = lokai_probe_load_u32_unaligned(
            payload + base + 32ULL + (unsigned long long)half0 * 32ULL + position
        );
        unsigned int qbytes1 = lokai_probe_load_u32_unaligned(
            payload + base + 32ULL + (unsigned long long)half1 * 32ULL + position
        );
        unsigned int hbytes = lokai_probe_load_u32_unaligned(payload + base + position);
        unsigned int mask0 = 1U << (half0 * 4U + local0);
        unsigned int mask1 = 1U << (half1 * 4U + local1);
        unsigned int packed0 = 0U;
        unsigned int packed1 = 0U;
#pragma unroll
        for (unsigned int index = 0U; index < 4U; ++index) {
            unsigned int shift = index << 3U;
            int low0 = (int)((qbytes0 >> (shift + (local0 << 1U))) & 0x03U);
            int low1 = (int)((qbytes1 >> (shift + (local1 << 1U))) & 0x03U);
            int high0 = ((hbytes >> shift) & mask0) != 0U ? 0 : 4;
            int high1 = ((hbytes >> shift) & mask1) != 0U ? 0 : 4;
            packed0 |= (unsigned int)(unsigned char)(signed char)(low0 - high0) << shift;
            packed1 |= (unsigned int)(unsigned char)(signed char)(low1 - high1) << shift;
        }

        unsigned long long activation_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + position
        );
        int dot0 = lokai_probe_dp4a((int)packed0, activation0, 0);
        int dot1 = lokai_probe_dp4a((int)packed1, activation1, 0);
        float activation_scale0 = q8_scales[block * 8ULL + (unsigned long long)group0];
        float activation_scale1 = q8_scales[block * 8ULL + (unsigned long long)group1];
        acc += activation_scale0 * d * (float)scale0 * (float)dot0;
        acc += activation_scale1 * d * (float)scale1 * (float)dot1;
    }
    acc = lokai_probe_warp_sum(acc);
    if (lane == 0U) {
        out[row] = acc;
    }
}

extern "C" __global__ void lokai_probe_iq4_xs_f32_current_warp_row(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long weight_block = row * blocks_per_row;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = (weight_block + block) * 136ULL;
        float d = lokai_probe_f16_to_f32(
            (unsigned short)payload[base] |
            ((unsigned short)payload[base + 1ULL] << 8U)
        );
        unsigned int scales_high =
            (unsigned int)payload[base + 2ULL] |
            ((unsigned int)payload[base + 3ULL] << 8U);
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
            unsigned int low =
                ((unsigned int)payload[base + 4ULL + (unsigned long long)(group >> 1U)] >>
                 (4U * (group & 1U))) & 0x0FU;
            unsigned int high = (scales_high >> (2U * group)) & 0x03U;
            float scale = d * (float)((int)(low | (high << 4U)) - 32);
            unsigned char packed = payload[
                base + 8ULL + (unsigned long long)(group * 16U + (lane & 15U))
            ];
            unsigned int quant_index = lane < 16U
                ? (unsigned int)(packed & 0x0FU)
                : (unsigned int)(packed >> 4U);
            unsigned long long column =
                block * 256ULL + (unsigned long long)(group * 32U + lane);
            float weight = scale * (float)lokai_probe_iq4_nl_value(quant_index);
            sum += x[column] * weight;
        }
    }
    sum = lokai_probe_warp_sum(sum);
    if (lane == 0U) {
        out[row] = sum;
    }
}

extern "C" __global__ void lokai_probe_iq4_xs_q8_1_dp4a_warp_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    unsigned int group = lane >> 2U;
    unsigned int segment = lane & 3U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 136ULL;
    float acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 136ULL;
        float scale = 0.0f;
        if (segment == 0U) {
            float d = lokai_probe_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8U)
            );
            unsigned int scales_high =
                (unsigned int)payload[base + 2ULL] |
                ((unsigned int)payload[base + 3ULL] << 8U);
            unsigned int low =
                ((unsigned int)payload[base + 4ULL + (unsigned long long)(group >> 1U)] >>
                 (4U * (group & 1U))) & 0x0FU;
            unsigned int high = (scales_high >> (2U * group)) & 0x03U;
            scale = d * (float)((int)(low | (high << 4U)) - 32);
        }
        scale = __shfl_sync(0xFFFFFFFFU, scale, group << 2U);

        unsigned int packed = *(const unsigned int*)(
            payload + base + 8ULL + (unsigned long long)group * 16ULL + position
        );
        unsigned int weights_low = 0U;
        unsigned int weights_high = 0U;
#pragma unroll
        for (unsigned int index = 0U; index < 4U; ++index) {
            unsigned int shift = index << 3U;
            unsigned int code = (packed >> shift) & 0xFFU;
            weights_low |=
                (unsigned int)(unsigned char)(signed char)lokai_probe_iq4_nl_value(code & 0x0FU) << shift;
            weights_high |=
                (unsigned int)(unsigned char)(signed char)lokai_probe_iq4_nl_value(code >> 4U) << shift;
        }
        unsigned long long activation_base =
            block * 256ULL + (unsigned long long)group * 32ULL + position;
        int activation_low = *(const int*)(q8 + activation_base);
        int activation_high = *(const int*)(q8 + activation_base + 16ULL);
        int dot = lokai_probe_dp4a((int)weights_low, activation_low, 0);
        dot = lokai_probe_dp4a((int)weights_high, activation_high, dot);
        float activation_scale = q8_scales[block * 8ULL + (unsigned long long)group];
        acc += activation_scale * scale * (float)dot;
    }
    acc = lokai_probe_warp_sum(acc);
    if (lane == 0U) {
        out[row] = acc;
    }
}

// Literal admission baseline matching the current product PB1 Q4_K kernel.
extern "C" __global__ void lokai_probe_q4_k_f32_current_warp_row(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long weight_block = row * blocks_per_row;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = (weight_block + block) * 144ULL;
        float d = lokai_probe_f16_to_f32(
            (unsigned short)payload[base] |
            ((unsigned short)payload[base + 1ULL] << 8U)
        );
        float dmin = lokai_probe_f16_to_f32(
            (unsigned short)payload[base + 2ULL] |
            ((unsigned short)payload[base + 3ULL] << 8U)
        );
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
            unsigned int inblock = group * 32U + lane;
            unsigned long long column = block * 256ULL + (unsigned long long)inblock;
            sum += x[column] *
                lokai_probe_q4_value_current(payload, base, inblock, d, dmin);
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        out[row] = sum;
    }
}

extern "C" __global__ void lokai_probe_q4_k_f32_warp_row(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        if (lane == 0U) {
            d = lokai_probe_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8U)
            );
            dmin = lokai_probe_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8U)
            );
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, 0);

        unsigned int scale_byte =
            lane < 12U ? (unsigned int)payload[base + 4ULL + lane] : 0U;
        unsigned long long x_block_base = block << 8U;
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned int group0 = pair << 1U;
            unsigned int group1 = group0 + 1U;
            unsigned int packed = (unsigned int)payload[
                base + 16ULL + (unsigned long long)pair * 32ULL + lane
            ];
            unsigned int scale0;
            unsigned int minimum0;
            unsigned int scale1;
            unsigned int minimum1;
            if (group0 < 4U) {
                scale0 = __shfl_sync(0xFFFFFFFFU, scale_byte, group0) & 0x3FU;
                minimum0 =
                    __shfl_sync(0xFFFFFFFFU, scale_byte, 4U + group0) & 0x3FU;
            } else {
                unsigned int index = group0 - 4U;
                unsigned int mixed =
                    __shfl_sync(0xFFFFFFFFU, scale_byte, 8U + index);
                scale0 = (mixed & 0x0FU) |
                    ((__shfl_sync(0xFFFFFFFFU, scale_byte, index) >> 2U) & 0x30U);
                minimum0 = (mixed >> 4U) |
                    ((__shfl_sync(0xFFFFFFFFU, scale_byte, 4U + index) >> 2U) & 0x30U);
            }
            if (group1 < 4U) {
                scale1 = __shfl_sync(0xFFFFFFFFU, scale_byte, group1) & 0x3FU;
                minimum1 =
                    __shfl_sync(0xFFFFFFFFU, scale_byte, 4U + group1) & 0x3FU;
            } else {
                unsigned int index = group1 - 4U;
                unsigned int mixed =
                    __shfl_sync(0xFFFFFFFFU, scale_byte, 8U + index);
                scale1 = (mixed & 0x0FU) |
                    ((__shfl_sync(0xFFFFFFFFU, scale_byte, index) >> 2U) & 0x30U);
                minimum1 = (mixed >> 4U) |
                    ((__shfl_sync(0xFFFFFFFFU, scale_byte, 4U + index) >> 2U) & 0x30U);
            }
            float weight0 = d * (float)scale0 * (float)(packed & 0x0FU) -
                dmin * (float)minimum0;
            float weight1 = d * (float)scale1 * (float)(packed >> 4U) -
                dmin * (float)minimum1;
            acc += x[x_block_base + (unsigned long long)group0 * 32ULL + lane] * weight0;
            acc += x[x_block_base + (unsigned long long)group1 * 32ULL + lane] * weight1;
        }
    }
    acc = lokai_probe_warp_sum(acc);
    if (lane == 0U) {
        out[row] = acc;
    }
}

extern "C" __global__ void lokai_probe_q4_k_q8_1_dp4a_warp_row(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= rows || cols == 0ULL || (cols & 255ULL) != 0ULL) {
        return;
    }

    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        unsigned int scale0 = 0U;
        unsigned int minimum0 = 0U;
        unsigned int scale1 = 0U;
        unsigned int minimum1 = 0U;
        if (segment == 0U) {
            d = lokai_probe_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8U)
            );
            dmin = lokai_probe_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8U)
            );
            lokai_probe_q4_factors(payload + base + 4ULL, group0, &scale0, &minimum0);
            lokai_probe_q4_factors(payload + base + 4ULL, group1, &scale1, &minimum1);
        }
        unsigned int source_lane = pair << 3U;
        d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, source_lane);
        scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
        minimum0 = __shfl_sync(0xFFFFFFFFU, minimum0, source_lane);
        scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);
        minimum1 = __shfl_sync(0xFFFFFFFFU, minimum1, source_lane);

        unsigned int packed_q4 = *(const unsigned int*)(
            payload + base + 16ULL + (unsigned long long)pair * 32ULL + position
        );
        int q4_low = (int)(packed_q4 & 0x0F0F0F0FU);
        int q4_high = (int)((packed_q4 >> 4U) & 0x0F0F0F0FU);
        unsigned long long activation_block_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group1 * 32ULL + position
        );
        int dot0 = lokai_probe_dp4a(q4_low, activation0, 0);
        int dot1 = lokai_probe_dp4a(q4_high, activation1, 0);
        int sum0 = lokai_probe_dp4a(0x01010101, activation0, 0);
        int sum1 = lokai_probe_dp4a(0x01010101, activation1, 0);
        float activation_scale0 = q8_scales[block * 8ULL + (unsigned long long)group0];
        float activation_scale1 = q8_scales[block * 8ULL + (unsigned long long)group1];
        acc += activation_scale0 *
            (d * (float)scale0 * (float)dot0 - dmin * (float)minimum0 * (float)sum0);
        acc += activation_scale1 *
            (d * (float)scale1 * (float)dot1 - dmin * (float)minimum1 * (float)sum1);
    }
    acc = lokai_probe_warp_sum(acc);
    if (lane == 0U) {
        out[row] = acc;
    }
}
