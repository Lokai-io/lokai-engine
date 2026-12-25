// Device-only Q4_K to F32 expansion for large prompt-matrix projections.
// The packed source remains authoritative; this transient dense view exists
// only long enough for the following cuBLAS projection on the same stream.

__device__ __forceinline__ float lokai_q4_dequant_f16_to_f32(unsigned short h) {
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

__device__ __forceinline__ float lokai_q4_dequant_value(
    const unsigned char* __restrict__ payload,
    unsigned long long block_base,
    unsigned int inblock
) {
    float d = lokai_q4_dequant_f16_to_f32(
        (unsigned short)payload[block_base] |
        ((unsigned short)payload[block_base + 1ULL] << 8U)
    );
    float dmin = lokai_q4_dequant_f16_to_f32(
        (unsigned short)payload[block_base + 2ULL] |
        ((unsigned short)payload[block_base + 3ULL] << 8U)
    );
    const unsigned char* scales = payload + block_base + 4ULL;
    const unsigned char* quants = payload + block_base + 16ULL;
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
        scale = (mixed & 0x0FU) |
            (((unsigned int)scales[index] >> 2U) & 0x30U);
        minimum = (mixed >> 4U) |
            (((unsigned int)scales[4U + index] >> 2U) & 0x30U);
    }
    unsigned char packed = quants[(group >> 1U) * 32U + lane];
    unsigned int quant = (group & 1U) == 0U
        ? (unsigned int)(packed & 0x0FU)
        : (unsigned int)(packed >> 4U);
    return d * (float)scale * (float)quant - dmin * (float)minimum;
}

__device__ __forceinline__ int lokai_k_dequant_iq4_nl_value(unsigned int index) {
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

__device__ __forceinline__ int lokai_k_dequant_q3_scale(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int index
) {
    const unsigned int mask2 = 0x03030303U;
    const unsigned int mask4 = 0x0f0f0f0fU;
    unsigned int a0 =
        (unsigned int)payload[base + 96ULL] |
        ((unsigned int)payload[base + 97ULL] << 8U) |
        ((unsigned int)payload[base + 98ULL] << 16U) |
        ((unsigned int)payload[base + 99ULL] << 24U);
    unsigned int a1 =
        (unsigned int)payload[base + 100ULL] |
        ((unsigned int)payload[base + 101ULL] << 8U) |
        ((unsigned int)payload[base + 102ULL] << 16U) |
        ((unsigned int)payload[base + 103ULL] << 24U);
    unsigned int a2 =
        (unsigned int)payload[base + 104ULL] |
        ((unsigned int)payload[base + 105ULL] << 8U) |
        ((unsigned int)payload[base + 106ULL] << 16U) |
        ((unsigned int)payload[base + 107ULL] << 24U);
    unsigned int out0 = (a0 & mask4) | (((a2 >> 0U) & mask2) << 4U);
    unsigned int out1 = (a1 & mask4) | (((a2 >> 2U) & mask2) << 4U);
    unsigned int out2 = ((a0 >> 4U) & mask4) | (((a2 >> 4U) & mask2) << 4U);
    unsigned int out3 = ((a1 >> 4U) & mask4) | (((a2 >> 6U) & mask2) << 4U);
    unsigned int word = index < 4U ? out0 : (index < 8U ? out1 : (index < 12U ? out2 : out3));
    unsigned int byte_shift = (index & 3U) << 3U;
    return (int)((signed char)((word >> byte_shift) & 0xFFU));
}

__device__ __forceinline__ float lokai_k_dequant_q6_value(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int inblock
) {
    const unsigned char* low = payload + base;
    const unsigned char* high = payload + base + 128ULL;
    const unsigned char* scales = payload + base + 192ULL;
    float d = lokai_q4_dequant_f16_to_f32(
        (unsigned short)payload[base + 208ULL] |
        ((unsigned short)payload[base + 209ULL] << 8U)
    );
    unsigned int group = inblock >> 5U;
    unsigned int lane = inblock & 31U;
    unsigned int chunk = group >> 2U;
    unsigned int pair = group & 3U;
    unsigned int low_shift = pair >= 2U ? 4U : 0U;
    unsigned int low_index = chunk * 64U + (pair & 1U) * 32U + lane;
    unsigned int high_index = chunk * 32U + lane;
    unsigned int low_value = ((unsigned int)low[low_index] >> low_shift) & 0x0FU;
    unsigned int high_value = ((unsigned int)high[high_index] >> (pair * 2U)) & 0x03U;
    int quant = (int)(low_value | (high_value << 4U)) - 32;
    int scale = (int)((signed char)scales[group * 2U + (lane >> 4U)]);
    return (float)quant * ((float)scale * d);
}

// format_id: 2 = Q2_0, 3 = Q3_K, 4 = Q4_K, 5 = Q5_K, 6 = Q6_K,
// 7 = IQ4_XS, 40 = Q4_0, 41 = IQ4_NL, 50 = Q5_0, 80 = Q8_0.
__device__ __forceinline__ float lokai_k_dequant_value(
    unsigned int format_id,
    const unsigned char* __restrict__ payload,
    unsigned long long block_id,
    unsigned int inblock
) {
    if (format_id == 2U) {
        unsigned long long base = block_id * 18ULL;
        float scale = lokai_q4_dequant_f16_to_f32(
            (unsigned short)payload[base] |
            ((unsigned short)payload[base + 1ULL] << 8U)
        );
        unsigned int packed = (unsigned int)payload[
            base + 2ULL + (unsigned long long)(inblock >> 2U)
        ];
        unsigned int quant = (packed >> ((inblock & 3U) << 1U)) & 0x03U;
        return (float)((int)quant - 1) * scale;
    }
    if (format_id == 80U) {
        unsigned long long base = block_id * 34ULL;
        float scale = lokai_q4_dequant_f16_to_f32(
            (unsigned short)payload[base] |
            ((unsigned short)payload[base + 1ULL] << 8U)
        );
        return (float)((signed char)payload[base + 2ULL + (unsigned long long)inblock]) * scale;
    }
    if (format_id == 40U || format_id == 41U || format_id == 50U) {
        unsigned long long base = block_id * (format_id == 50U ? 22ULL : 18ULL);
        float scale = lokai_q4_dequant_f16_to_f32(
            (unsigned short)payload[base] | ((unsigned short)payload[base + 1ULL] << 8U));
        unsigned int data_offset = format_id == 50U ? 6U : 2U;
        unsigned int packed = payload[base + data_offset + (inblock & 15U)];
        unsigned int quant = inblock < 16U ? (packed & 15U) : (packed >> 4U);
        if (format_id == 41U) {
            return (float)lokai_k_dequant_iq4_nl_value(quant) * scale;
        }
        if (format_id == 50U) {
            unsigned int high = (unsigned int)payload[base + 2ULL]
                | ((unsigned int)payload[base + 3ULL] << 8U)
                | ((unsigned int)payload[base + 4ULL] << 16U)
                | ((unsigned int)payload[base + 5ULL] << 24U);
            quant |= ((high >> inblock) & 1U) << 4U;
        }
        return (float)((int)quant - (format_id == 50U ? 16 : 8)) * scale;
    }
    if (format_id == 3U) {
        unsigned long long base = block_id * 110ULL;
        const unsigned char* hmask = payload + base;
        const unsigned char* quants = payload + base + 32ULL;
        float d = lokai_q4_dequant_f16_to_f32(
            (unsigned short)payload[base + 108ULL] |
            ((unsigned short)payload[base + 109ULL] << 8U)
        );
        unsigned int half = inblock >> 7U;
        unsigned int rem = inblock & 127U;
        unsigned int group = rem >> 5U;
        unsigned int within = rem & 31U;
        unsigned int scale_index = half * 8U + group * 2U + (within >= 16U ? 1U : 0U);
        unsigned int lane = within & 15U;
        unsigned int hindex = (within >= 16U ? 16U : 0U) + lane;
        unsigned int qindex = half * 32U + hindex;
        unsigned int low = ((unsigned int)quants[qindex] >> (group << 1U)) & 0x03U;
        unsigned int mask = 1U << (half * 4U + group);
        int high = ((unsigned int)hmask[hindex] & mask) != 0U ? 0 : 4;
        int scale = lokai_k_dequant_q3_scale(payload, base, scale_index);
        return d * (float)(scale - 32) * (float)((int)low - high);
    }
    if (format_id == 4U) {
        return lokai_q4_dequant_value(payload, block_id * 144ULL, inblock);
    }
    if (format_id == 5U) {
        unsigned long long base = block_id * 176ULL;
        float d = lokai_q4_dequant_f16_to_f32(
            (unsigned short)payload[base] | ((unsigned short)payload[base + 1ULL] << 8U)
        );
        float dmin = lokai_q4_dequant_f16_to_f32(
            (unsigned short)payload[base + 2ULL] |
            ((unsigned short)payload[base + 3ULL] << 8U)
        );
        const unsigned char* scales = payload + base + 4ULL;
        const unsigned char* high_bits = payload + base + 16ULL;
        const unsigned char* quants = payload + base + 48ULL;
        unsigned int group = inblock >> 5U;
        unsigned int lane = inblock & 31U;
        unsigned int low = (group & 1U) == 0U
            ? (unsigned int)(quants[(group >> 1U) * 32U + lane] & 0x0FU)
            : (unsigned int)(quants[(group >> 1U) * 32U + lane] >> 4U);
        unsigned int high = ((unsigned int)high_bits[lane] >> group) & 1U;
        unsigned int quant = low | (high << 4U);
        unsigned int scale_value;
        unsigned int minimum_value;
        if (group < 4U) {
            scale_value = (unsigned int)(scales[group] & 0x3FU);
            minimum_value = (unsigned int)(scales[4U + group] & 0x3FU);
        } else {
            unsigned int index = group - 4U;
            scale_value = ((unsigned int)scales[8U + index] & 0x0FU) |
                ((((unsigned int)scales[index] >> 6U) & 0x03U) << 4U);
            minimum_value = ((unsigned int)scales[8U + index] >> 4U) |
                ((((unsigned int)scales[4U + index] >> 6U) & 0x03U) << 4U);
        }
        return (float)quant * (d * (float)scale_value) - dmin * (float)minimum_value;
    }
    if (format_id == 6U) {
        return lokai_k_dequant_q6_value(payload, block_id * 210ULL, inblock);
    }
    unsigned long long base = block_id * 136ULL;
    float d = lokai_q4_dequant_f16_to_f32(
        (unsigned short)payload[base] | ((unsigned short)payload[base + 1ULL] << 8U)
    );
    unsigned int scales_high =
        (unsigned int)payload[base + 2ULL] | ((unsigned int)payload[base + 3ULL] << 8U);
    unsigned int group = inblock >> 5U;
    unsigned int lane = inblock & 31U;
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
    return scale * (float)lokai_k_dequant_iq4_nl_value(quant_index);
}

extern "C" __global__ void lokai_q4_k_dequant_rows_f32(
    const unsigned char* __restrict__ payload,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long total = rows * cols;
    if (!payload || !output || total == 0ULL) return;
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < total;
         index += stride) {
        output[index] = lokai_q4_dequant_value(
            payload,
            (index >> 8U) * 144ULL,
            (unsigned int)(index & 255ULL)
        );
    }
}

__device__ __forceinline__ unsigned short lokai_q4_f32_to_bf16_rne(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int magnitude = bits & 0x7FFFFFFFU;
    if (magnitude > 0x7F800000U) {
        return (unsigned short)((bits >> 16U) | 0x0040U);
    }
    unsigned int least_significant = (bits >> 16U) & 1U;
    return (unsigned short)((bits + 0x7FFFU + least_significant) >> 16U);
}

extern "C" __global__ void lokai_q4_k_dequant_rows_bf16(
    const unsigned char* __restrict__ payload,
    unsigned short* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long total = rows * cols;
    if (!payload || !output || total == 0ULL) return;
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < total;
         index += stride) {
        output[index] = lokai_q4_f32_to_bf16_rne(lokai_q4_dequant_value(
            payload,
            (index >> 8U) * 144ULL,
            (unsigned int)(index & 255ULL)
        ));
    }
}

extern "C" __global__ void lokai_k_dequant_rows_f32(
    const unsigned char* __restrict__ payload,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols,
    unsigned int format_id
) {
    unsigned long long total = rows * cols;
    if (!payload || !output || total == 0ULL ||
        format_id < 2U || (format_id > 7U && format_id != 40U && format_id != 41U && format_id != 50U && format_id != 80U)) return;
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < total;
         index += stride) {
        unsigned int block_shift = format_id == 2U ? 6U : (format_id >= 40U ? 5U : 8U);
        unsigned int block_mask = (1U << block_shift) - 1U;
        output[index] = lokai_k_dequant_value(
            format_id,
            payload,
            index >> block_shift,
            (unsigned int)index & block_mask
        );
    }
}

extern "C" __global__ void lokai_k_dequant_rows_bf16(
    const unsigned char* __restrict__ payload,
    unsigned short* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols,
    unsigned int format_id
) {
    unsigned long long total = rows * cols;
    if (!payload || !output || total == 0ULL ||
        format_id < 2U || (format_id > 7U && format_id != 40U && format_id != 41U && format_id != 50U && format_id != 80U)) return;
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < total;
         index += stride) {
        unsigned int block_shift = format_id == 2U ? 6U : (format_id >= 40U ? 5U : 8U);
        unsigned int block_mask = (1U << block_shift) - 1U;
        output[index] = lokai_q4_f32_to_bf16_rne(lokai_k_dequant_value(
            format_id,
            payload,
            index >> block_shift,
            (unsigned int)index & block_mask
        ));
    }
}

extern "C" __global__ void lokai_q4_f32_rows_to_bf16(
    const float* __restrict__ input,
    unsigned short* __restrict__ output,
    unsigned long long values
) {
    if (!input || !output || values == 0ULL) return;
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long index = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         index < values;
         index += stride) {
        output[index] = lokai_q4_f32_to_bf16_rne(input[index]);
    }
}
