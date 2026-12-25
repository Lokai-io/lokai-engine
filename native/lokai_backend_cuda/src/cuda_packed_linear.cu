// Format-explicit packed linear projections for the modular CUDA provider.
// Packed weights are decoded in registers and never materialized as dense matrices.

#include <cuda_fp16.h>
#include <mma.h>

struct __align__(16) LokaiQ81MmqBlock {
    half2 ds4[4];
    signed char qs[128];
};

static_assert(sizeof(LokaiQ81MmqBlock) == 144, "unexpected MMQ Q8_1 block size");

// Reference-topology canary: produce llama.cpp's Q8_1 MMQ activation layout,
// initialize the dense row map, and clear the additive MMQ destination.
extern "C" __global__ void lokai_cuda_mmq_single_matrix_metadata(
    int* ids, int* bounds, unsigned long long rows
) {
    const unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) ids[row] = (int)row;
    if (row == 0ULL) { bounds[0] = 0; bounds[1] = (int)rows; }
}

extern "C" __global__ void lokai_probe_q4_k_mmq_quantize_ds4_f32(
    const float* __restrict__ input,
    LokaiQ81MmqBlock* __restrict__ q8,
    int* __restrict__ ids,
    int* __restrict__ bounds,
    float* __restrict__ output,
    unsigned long long input_cols,
    unsigned long long padded_cols,
    unsigned long long batch,
    unsigned long long output_rows
) {
    const unsigned long long row = (unsigned long long)blockIdx.x;
    const unsigned long long i0 =
        ((unsigned long long)blockDim.x * (unsigned long long)blockIdx.y +
         (unsigned long long)threadIdx.x) * 4ULL;
    if (row >= batch || i0 >= padded_cols) return;
    if (blockIdx.y == 0U && threadIdx.x == 0U) {
        ids[row] = (int)row;
        if (row == 0ULL) {
            bounds[0] = 0;
            bounds[1] = (int)batch;
        }
    }
    for (unsigned long long column = i0; column < output_rows; column += padded_cols) {
        if (column + 3ULL < output_rows) {
            reinterpret_cast<float4*>(output + row * output_rows)[column >> 2U] =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (unsigned int lane = 0U; lane < 4U && column + lane < output_rows; ++lane) {
                output[row * output_rows + column + lane] = 0.0f;
            }
        }
    }
    float4 values = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 + 3ULL < input_cols) {
        values = reinterpret_cast<const float4*>(input + row * input_cols)[i0 >> 2U];
    }
    float maximum = fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                          fmaxf(fabsf(values.z), fabsf(values.w)));
    float sum = values.x + values.y + values.z + values.w;
#pragma unroll
    for (unsigned int offset = 4U; offset > 0U; offset >>= 1U) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, offset));
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
    }
    const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
    const float scale = inverse > 0.0f ? 1.0f / inverse : 0.0f;
    char4 quantized = make_char4(
        (signed char)roundf(values.x * inverse),
        (signed char)roundf(values.y * inverse),
        (signed char)roundf(values.z * inverse),
        (signed char)roundf(values.w * inverse)
    );
    const unsigned long long block_index = (i0 >> 7U) * batch + row;
    const unsigned int index = (unsigned int)(i0 & 127ULL);
    reinterpret_cast<char4*>(q8[block_index].qs)[index >> 2U] = quantized;
    if ((index & 31U) == 0U) {
        q8[block_index].ds4[index >> 5U] = __floats2half2_rn(scale, sum);
    }
}

__device__ __forceinline__ float lokai_packed_f16_to_f32(unsigned short h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ int lokai_packed_dp4a_s8(int left, int right, int accumulator) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(result)
        : "r"(left), "r"(right), "r"(accumulator));
    return result;
}

__device__ __forceinline__ int lokai_packed_iq4_nl_value(unsigned int index) {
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

// Byte-permute IQ4_NL lookup adapted from the MIT-licensed ggml MMVQ
// arithmetic used by Strata. It expands four packed nibbles per instruction
// group instead of issuing eight scalar switch lookups for every 32-bit word.
__device__ __align__(4) signed char lokai_packed_iq4_nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

struct LokaiIq4PackedLookup {
    int low;
    int high;
};

__device__ __forceinline__ LokaiIq4PackedLookup
lokai_packed_iq4_nl_lookup(unsigned int packed) {
    const unsigned int* table =
        reinterpret_cast<const unsigned int*>(lokai_packed_iq4_nl_values);
    unsigned int expanded[2];
    unsigned int selection = 0x32103210U | ((packed & 0x88888888U) >> 1U);
#pragma unroll
    for (unsigned int half = 0U; half < 2U; ++half) {
        unsigned int shift = 16U * half;
        unsigned int low = __byte_perm(table[0], table[1], packed >> shift);
        unsigned int high = __byte_perm(table[2], table[3], packed >> shift);
        expanded[half] = __byte_perm(low, high, selection >> shift);
    }
    LokaiIq4PackedLookup result;
    result.low = (int)__byte_perm(expanded[0], expanded[1], 0x6420U);
    result.high = (int)__byte_perm(expanded[0], expanded[1], 0x7531U);
    return result;
}

__device__ __forceinline__ float lokai_packed_warp_max(float value) {
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value = fmaxf(value, __shfl_down_sync(0xFFFFFFFFU, value, offset));
    }
    return value;
}

__device__ __forceinline__ int lokai_packed_dp4a(int left, int right, int accumulator) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(result)
        : "r"(left), "r"(right), "r"(accumulator));
    return result;
}

__device__ __forceinline__ int lokai_packed_q3_k_scale(
    unsigned int a0,
    unsigned int a1,
    unsigned int a2,
    unsigned int index
) {
    const unsigned int mask2 = 0x03030303U;
    const unsigned int mask4 = 0x0f0f0f0fU;
    unsigned int out0 = (a0 & mask4) | (((a2 >> 0) & mask2) << 4);
    unsigned int out1 = (a1 & mask4) | (((a2 >> 2) & mask2) << 4);
    unsigned int out2 = ((a0 >> 4) & mask4) | (((a2 >> 4) & mask2) << 4);
    unsigned int out3 = ((a1 >> 4) & mask4) | (((a2 >> 6) & mask2) << 4);
    unsigned int word = index < 4U ? out0 : (index < 8U ? out1 : (index < 12U ? out2 : out3));
    unsigned int byte_shift = (index & 3U) << 3;
    return (int)((signed char)((word >> byte_shift) & 0xFFU));
}

__device__ __forceinline__ int lokai_packed_q3_k_scale(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int index
) {
    unsigned int a0 =
        (unsigned int)payload[base + 96ULL] |
        ((unsigned int)payload[base + 97ULL] << 8) |
        ((unsigned int)payload[base + 98ULL] << 16) |
        ((unsigned int)payload[base + 99ULL] << 24);
    unsigned int a1 =
        (unsigned int)payload[base + 100ULL] |
        ((unsigned int)payload[base + 101ULL] << 8) |
        ((unsigned int)payload[base + 102ULL] << 16) |
        ((unsigned int)payload[base + 103ULL] << 24);
    unsigned int a2 =
        (unsigned int)payload[base + 104ULL] |
        ((unsigned int)payload[base + 105ULL] << 8) |
        ((unsigned int)payload[base + 106ULL] << 16) |
        ((unsigned int)payload[base + 107ULL] << 24);
    return lokai_packed_q3_k_scale(a0, a1, a2, index);
}

__device__ __forceinline__ float lokai_packed_q4_k_value(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int inblock,
    float d,
    float dmin
) {
    const unsigned char* scales = payload + base + 4ULL;
    const unsigned char* quants = payload + base + 16ULL;
    unsigned int group = inblock >> 5;
    unsigned int lane = inblock & 31U;
    unsigned int scale;
    unsigned int minimum;
    if (group < 4U) {
        scale = (unsigned int)(scales[group] & 0x3FU);
        minimum = (unsigned int)(scales[4U + group] & 0x3FU);
    } else {
        unsigned int index = group - 4U;
        unsigned int mixed = (unsigned int)scales[8U + index];
        scale = (mixed & 0x0FU) | (((unsigned int)scales[index] >> 2) & 0x30U);
        minimum = (mixed >> 4) | (((unsigned int)scales[4U + index] >> 2) & 0x30U);
    }
    unsigned char packed = quants[(group >> 1) * 32U + lane];
    unsigned int quant = (group & 1U) == 0U
        ? (unsigned int)(packed & 0x0FU)
        : (unsigned int)(packed >> 4);
    return d * (float)scale * (float)quant - dmin * (float)minimum;
}

__device__ __forceinline__ float lokai_packed_q4_k_value(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int inblock
) {
    float d = lokai_packed_f16_to_f32(
        (unsigned short)payload[base] | ((unsigned short)payload[base + 1ULL] << 8)
    );
    float dmin = lokai_packed_f16_to_f32(
        (unsigned short)payload[base + 2ULL] | ((unsigned short)payload[base + 3ULL] << 8)
    );
    return lokai_packed_q4_k_value(payload, base, inblock, d, dmin);
}

__device__ __forceinline__ float lokai_packed_q6_k_value(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int inblock
) {
    const unsigned char* low = payload + base;
    const unsigned char* high = payload + base + 128ULL;
    const unsigned char* scales = payload + base + 192ULL;
    float d = lokai_packed_f16_to_f32(
        (unsigned short)payload[base + 208ULL] |
        ((unsigned short)payload[base + 209ULL] << 8)
    );
    unsigned int group = inblock >> 5;
    unsigned int lane = inblock & 31U;
    unsigned int chunk = group >> 2;
    unsigned int pair = group & 3U;
    unsigned int low_shift = pair >= 2U ? 4U : 0U;
    unsigned int low_index = chunk * 64U + (pair & 1U) * 32U + lane;
    unsigned int high_index = chunk * 32U + lane;
    unsigned int low_value = ((unsigned int)low[low_index] >> low_shift) & 0x0FU;
    unsigned int high_value = ((unsigned int)high[high_index] >> (pair * 2U)) & 0x03U;
    int quant = (int)(low_value | (high_value << 4)) - 32;
    int scale = (int)((signed char)scales[group * 2U + (lane >> 4)]);
    return (float)quant * ((float)scale * d);
}

// format_id: 3 = Q3_K, 4 = Q4_K, 5 = Q5_K, 6 = Q6_K, 7 = IQ4_XS.
__device__ __forceinline__ float lokai_packed_k_value(
    unsigned int format_id,
    const unsigned char* __restrict__ payload,
    unsigned long long block_id,
    unsigned int inblock
) {
    if (format_id == 3U) {
        unsigned long long base = block_id * 110ULL;
        const unsigned char* hmask = payload + base;
        const unsigned char* quants = payload + base + 32ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)payload[base + 108ULL] |
            ((unsigned short)payload[base + 109ULL] << 8)
        );
        unsigned int half = inblock >> 7;
        unsigned int rem = inblock & 127U;
        unsigned int group = rem >> 5;
        unsigned int within = rem & 31U;
        unsigned int scale_index = half * 8U + group * 2U + (within >= 16U ? 1U : 0U);
        unsigned int lane = within & 15U;
        unsigned int hindex = (within >= 16U ? 16U : 0U) + lane;
        unsigned int qindex = half * 32U + hindex;
        unsigned int low = ((unsigned int)quants[qindex] >> (group << 1)) & 0x03U;
        unsigned int mask = 1U << (half * 4U + group);
        int high = ((unsigned int)hmask[hindex] & mask) != 0U ? 0 : 4;
        int scale = lokai_packed_q3_k_scale(payload, base, scale_index);
        return d * (float)(scale - 32) * (float)((int)low - high);
    }
    if (format_id == 4U) {
        return lokai_packed_q4_k_value(payload, block_id * 144ULL, inblock);
    }
    if (format_id == 5U) {
        unsigned long long base = block_id * 176ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)payload[base] | ((unsigned short)payload[base + 1ULL] << 8)
        );
        float dmin = lokai_packed_f16_to_f32(
            (unsigned short)payload[base + 2ULL] | ((unsigned short)payload[base + 3ULL] << 8)
        );
        const unsigned char* scales = payload + base + 4ULL;
        const unsigned char* high_bits = payload + base + 16ULL;
        const unsigned char* quants = payload + base + 48ULL;
        unsigned int group = inblock >> 5;
        unsigned int lane = inblock & 31U;
        unsigned int low = (group & 1U) == 0U
            ? (unsigned int)(quants[(group >> 1) * 32U + lane] & 0x0FU)
            : (unsigned int)(quants[(group >> 1) * 32U + lane] >> 4);
        unsigned int high = ((unsigned int)high_bits[lane] >> group) & 1U;
        unsigned int quant = low | (high << 4);
        unsigned int scale_value;
        unsigned int minimum_value;
        if (group < 4U) {
            scale_value = (unsigned int)(scales[group] & 0x3FU);
            minimum_value = (unsigned int)(scales[4U + group] & 0x3FU);
        } else {
            unsigned int index = group - 4U;
            scale_value = ((unsigned int)scales[8U + index] & 0x0FU) |
                ((((unsigned int)scales[index] >> 6) & 0x03U) << 4);
            minimum_value = ((unsigned int)scales[8U + index] >> 4) |
                ((((unsigned int)scales[4U + index] >> 6) & 0x03U) << 4);
        }
        return (float)quant * (d * (float)scale_value) - dmin * (float)minimum_value;
    }

    if (format_id == 6U) {
        return lokai_packed_q6_k_value(payload, block_id * 210ULL, inblock);
    }
    unsigned long long base = block_id * 136ULL;
    float d = lokai_packed_f16_to_f32(
        (unsigned short)payload[base] | ((unsigned short)payload[base + 1ULL] << 8)
    );
    unsigned int scales_high =
        (unsigned int)payload[base + 2ULL] | ((unsigned int)payload[base + 3ULL] << 8);
    unsigned int group = inblock >> 5;
    unsigned int lane = inblock & 31U;
    unsigned int low =
        ((unsigned int)payload[base + 4ULL + (unsigned long long)(group >> 1)] >>
         (4U * (group & 1U))) & 0x0FU;
    unsigned int high = (scales_high >> (2U * group)) & 0x03U;
    float scale = d * (float)((int)(low | (high << 4)) - 32);
    unsigned char packed = payload[
        base + 8ULL + (unsigned long long)(group * 16U + (lane & 15U))
    ];
    unsigned int quant_index = lane < 16U
        ? (unsigned int)(packed & 0x0FU)
        : (unsigned int)(packed >> 4);
    return scale * (float)lokai_packed_iq4_nl_value(quant_index);
}

extern "C" __global__ void lokai_cuda_packed_linear_q2_0_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 63ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (output_row >= output_rows || batch_row >= batch) {
        return;
    }

    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    unsigned long long input_row_base = batch_row * input_cols;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float scale = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[packed_base] |
            ((unsigned short)packed_weight[packed_base + 1ULL] << 8U)
        );
        unsigned long long input_base = input_row_base + (block << 6U);
        unsigned int packed0 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane >> 2U)
        ];
        unsigned int code0 = (packed0 >> ((lane & 3U) << 1U)) & 0x03U;
        sum += input[input_base + (unsigned long long)lane] *
            ((float)((int)code0 - 1) * scale);
        unsigned int lane1 = lane + 32U;
        unsigned int packed1 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane1 >> 2U)
        ];
        unsigned int code1 = (packed1 >> ((lane1 & 3U) << 1U)) & 0x03U;
        sum += input[input_base + (unsigned long long)lane1] *
            ((float)((int)code1 - 1) * scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        unsigned long long index = batch_row * output_rows + output_row;
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q2_0_rows16_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta
) {
    constexpr unsigned int rows_per_tile = 16U;
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 63ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_base =
        (unsigned long long)blockIdx.y * (unsigned long long)rows_per_tile;
    if (output_row >= output_rows || batch_base >= batch) {
        return;
    }

    unsigned int tile_rows = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - batch_base);
    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    float sums[rows_per_tile] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float scale = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[packed_base] |
            ((unsigned short)packed_weight[packed_base + 1ULL] << 8U)
        );
        unsigned int packed0 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane >> 2U)
        ];
        unsigned int code0 = (packed0 >> ((lane & 3U) << 1U)) & 0x03U;
        float weight0 = (float)((int)code0 - 1) * scale;
        unsigned int lane1 = lane + 32U;
        unsigned int packed1 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane1 >> 2U)
        ];
        unsigned int code1 = (packed1 >> ((lane1 & 3U) << 1U)) & 0x03U;
        float weight1 = (float)((int)code1 - 1) * scale;
        unsigned long long input_column_base = block << 6U;
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_rows) {
                unsigned long long input_base =
                    (batch_base + (unsigned long long)row) * input_cols +
                    input_column_base;
                sums[row] += input[input_base + (unsigned long long)lane] * weight0;
                sums[row] += input[input_base + (unsigned long long)lane1] * weight1;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_rows) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
            }
            if (lane == 0U) {
                unsigned long long index =
                    (batch_base + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_gate_up_silu_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const float* __restrict__ input,
    float* __restrict__ activated,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    if (gate_weight == 0 || up_weight == 0 || input == 0 || activated == 0 ||
        batch == 0ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 63ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (output_row >= output_rows || batch_row >= batch) return;

    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    unsigned long long input_row_base = batch_row * input_cols;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float gate_scale = lokai_packed_f16_to_f32(
            (unsigned short)gate_weight[packed_base] |
            ((unsigned short)gate_weight[packed_base + 1ULL] << 8U)
        );
        float up_scale = lokai_packed_f16_to_f32(
            (unsigned short)up_weight[packed_base] |
            ((unsigned short)up_weight[packed_base + 1ULL] << 8U)
        );
        unsigned long long input_base = input_row_base + (block << 6U);
        unsigned long long packed_index0 = packed_base + 2ULL + (unsigned long long)(lane >> 2U);
        unsigned int gate_packed0 = (unsigned int)gate_weight[packed_index0];
        unsigned int up_packed0 = (unsigned int)up_weight[packed_index0];
        unsigned int shift0 = (lane & 3U) << 1U;
        float input0 = input[input_base + (unsigned long long)lane];
        gate_sum += input0 *
            ((float)((int)((gate_packed0 >> shift0) & 0x03U) - 1) * gate_scale);
        up_sum += input0 *
            ((float)((int)((up_packed0 >> shift0) & 0x03U) - 1) * up_scale);

        unsigned int lane1 = lane + 32U;
        unsigned long long packed_index1 = packed_base + 2ULL + (unsigned long long)(lane1 >> 2U);
        unsigned int gate_packed1 = (unsigned int)gate_weight[packed_index1];
        unsigned int up_packed1 = (unsigned int)up_weight[packed_index1];
        unsigned int shift1 = (lane1 & 3U) << 1U;
        float input1 = input[input_base + (unsigned long long)lane1];
        gate_sum += input1 *
            ((float)((int)((gate_packed1 >> shift1) & 0x03U) - 1) * gate_scale);
        up_sum += input1 *
            ((float)((int)((up_packed1 >> shift1) & 0x03U) - 1) * up_scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_sum += __shfl_down_sync(0xFFFFFFFFU, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFFU, up_sum, offset);
    }
    if (lane == 0U) {
        unsigned long long index = batch_row * output_rows + output_row;
        activated[index] =
            (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_grouped_gate_up_silu_pb1_f32(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const float* __restrict__ input,
    float* __restrict__ activated,
    unsigned long long expert_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long expert = (unsigned long long)blockIdx.z;
    if (gate_weight_addresses == 0 || up_weight_addresses == 0 || input == 0 ||
        activated == 0 || expert >= expert_count || output_rows == 0ULL ||
        input_cols == 0ULL || (input_cols & 63ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    const unsigned char* gate_weight =
        (const unsigned char*)gate_weight_addresses[expert];
    const unsigned char* up_weight =
        (const unsigned char*)up_weight_addresses[expert];
    if (gate_weight == 0 || up_weight == 0) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float gate_scale = lokai_packed_f16_to_f32(
            (unsigned short)gate_weight[packed_base] |
            ((unsigned short)gate_weight[packed_base + 1ULL] << 8U)
        );
        float up_scale = lokai_packed_f16_to_f32(
            (unsigned short)up_weight[packed_base] |
            ((unsigned short)up_weight[packed_base + 1ULL] << 8U)
        );
        unsigned long long input_base = block << 6U;
        unsigned long long packed_index0 =
            packed_base + 2ULL + (unsigned long long)(lane >> 2U);
        unsigned int shift0 = (lane & 3U) << 1U;
        float input0 = input[input_base + (unsigned long long)lane];
        gate_sum += input0 *
            ((float)((int)(((unsigned int)gate_weight[packed_index0] >> shift0) & 0x03U) - 1) * gate_scale);
        up_sum += input0 *
            ((float)((int)(((unsigned int)up_weight[packed_index0] >> shift0) & 0x03U) - 1) * up_scale);

        unsigned int lane1 = lane + 32U;
        unsigned long long packed_index1 =
            packed_base + 2ULL + (unsigned long long)(lane1 >> 2U);
        unsigned int shift1 = (lane1 & 3U) << 1U;
        float input1 = input[input_base + (unsigned long long)lane1];
        gate_sum += input1 *
            ((float)((int)(((unsigned int)gate_weight[packed_index1] >> shift1) & 0x03U) - 1) * gate_scale);
        up_sum += input1 *
            ((float)((int)(((unsigned int)up_weight[packed_index1] >> shift1) & 0x03U) - 1) * up_scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_sum += __shfl_down_sync(0xFFFFFFFFU, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFFU, up_sum, offset);
    }
    if (lane == 0U) {
        unsigned long long index = expert * output_rows + output_row;
        activated[index] = (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_task_gate_up_silu_f32(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const unsigned long long* __restrict__ task_row_indices,
    const float* __restrict__ input_rows,
    float* __restrict__ activated,
    unsigned long long task_count,
    unsigned long long token_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long task = (unsigned long long)blockIdx.z;
    if (gate_weight_addresses == 0 || up_weight_addresses == 0 ||
        task_row_indices == 0 || input_rows == 0 || activated == 0 ||
        task >= task_count || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 63ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned long long token = task_row_indices[task];
    if (token >= token_count) return;
    const unsigned char* gate_weight =
        (const unsigned char*)gate_weight_addresses[task];
    const unsigned char* up_weight =
        (const unsigned char*)up_weight_addresses[task];
    if (gate_weight == 0 || up_weight == 0) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    unsigned long long token_input_base = token * input_cols;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float gate_scale = lokai_packed_f16_to_f32(
            (unsigned short)gate_weight[packed_base] |
            ((unsigned short)gate_weight[packed_base + 1ULL] << 8U)
        );
        float up_scale = lokai_packed_f16_to_f32(
            (unsigned short)up_weight[packed_base] |
            ((unsigned short)up_weight[packed_base + 1ULL] << 8U)
        );
        unsigned long long input_base = token_input_base + (block << 6U);
        unsigned long long packed_index0 =
            packed_base + 2ULL + (unsigned long long)(lane >> 2U);
        unsigned int shift0 = (lane & 3U) << 1U;
        float input0 = input_rows[input_base + (unsigned long long)lane];
        gate_sum += input0 *
            ((float)((int)(((unsigned int)gate_weight[packed_index0] >> shift0) & 0x03U) - 1) * gate_scale);
        up_sum += input0 *
            ((float)((int)(((unsigned int)up_weight[packed_index0] >> shift0) & 0x03U) - 1) * up_scale);

        unsigned int lane1 = lane + 32U;
        unsigned long long packed_index1 =
            packed_base + 2ULL + (unsigned long long)(lane1 >> 2U);
        unsigned int shift1 = (lane1 & 3U) << 1U;
        float input1 = input_rows[input_base + (unsigned long long)lane1];
        gate_sum += input1 *
            ((float)((int)(((unsigned int)gate_weight[packed_index1] >> shift1) & 0x03U) - 1) * gate_scale);
        up_sum += input1 *
            ((float)((int)(((unsigned int)up_weight[packed_index1] >> shift1) & 0x03U) - 1) * up_scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_sum += __shfl_down_sync(0xFFFFFFFFU, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFFU, up_sum, offset);
    }
    if (lane == 0U) {
        activated[task * output_rows + output_row] =
            (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_grouped_gate_up_silu_scale_broadcast_pb1_f32(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const float* __restrict__ input,
    float* __restrict__ activated,
    unsigned long long expert_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long expert = (unsigned long long)blockIdx.z;
    if (gate_weight_addresses == 0 || up_weight_addresses == 0 || input == 0 ||
        activated == 0 || expert >= expert_count || output_rows == 0ULL ||
        input_cols == 0ULL || (input_cols & 63ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    const unsigned char* gate_weight =
        (const unsigned char*)gate_weight_addresses[expert];
    const unsigned char* up_weight =
        (const unsigned char*)up_weight_addresses[expert];
    if (gate_weight == 0 || up_weight == 0) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float gate_scale = lane == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)gate_weight[packed_base] |
                ((unsigned short)gate_weight[packed_base + 1ULL] << 8U)
            )
            : 0.0f;
        float up_scale = lane == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)up_weight[packed_base] |
                ((unsigned short)up_weight[packed_base + 1ULL] << 8U)
            )
            : 0.0f;
        gate_scale = __shfl_sync(0xFFFFFFFFU, gate_scale, 0);
        up_scale = __shfl_sync(0xFFFFFFFFU, up_scale, 0);
        unsigned long long input_base = block << 6U;
        unsigned long long packed_index0 =
            packed_base + 2ULL + (unsigned long long)(lane >> 2U);
        unsigned int shift0 = (lane & 3U) << 1U;
        float input0 = input[input_base + (unsigned long long)lane];
        gate_sum += input0 *
            ((float)((int)(((unsigned int)gate_weight[packed_index0] >> shift0) & 0x03U) - 1) * gate_scale);
        up_sum += input0 *
            ((float)((int)(((unsigned int)up_weight[packed_index0] >> shift0) & 0x03U) - 1) * up_scale);

        unsigned int lane1 = lane + 32U;
        unsigned long long packed_index1 =
            packed_base + 2ULL + (unsigned long long)(lane1 >> 2U);
        unsigned int shift1 = (lane1 & 3U) << 1U;
        float input1 = input[input_base + (unsigned long long)lane1];
        gate_sum += input1 *
            ((float)((int)(((unsigned int)gate_weight[packed_index1] >> shift1) & 0x03U) - 1) * gate_scale);
        up_sum += input1 *
            ((float)((int)(((unsigned int)up_weight[packed_index1] >> shift1) & 0x03U) - 1) * up_scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_sum += __shfl_down_sync(0xFFFFFFFFU, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFFU, up_sum, offset);
    }
    if (lane == 0U) {
        unsigned long long index = expert * output_rows + output_row;
        activated[index] = (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_grouped_linear_pb1_f32(
    const unsigned long long* __restrict__ weight_addresses,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long expert = (unsigned long long)blockIdx.z;
    if (weight_addresses == 0 || input == 0 || output == 0 ||
        expert >= expert_count || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 63ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }
    const unsigned char* packed_weight =
        (const unsigned char*)weight_addresses[expert];
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;
    if (packed_weight == 0) {
        if (lane == 0U) output[expert * output_rows + output_row] = 0.0f;
        return;
    }

    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    unsigned long long input_row_base = expert * input_cols;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float scale = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[packed_base] |
            ((unsigned short)packed_weight[packed_base + 1ULL] << 8U)
        );
        unsigned long long input_base = input_row_base + (block << 6U);
        unsigned int packed0 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane >> 2U)
        ];
        unsigned int code0 = (packed0 >> ((lane & 3U) << 1U)) & 0x03U;
        sum += input[input_base + (unsigned long long)lane] *
            ((float)((int)code0 - 1) * scale);
        unsigned int lane1 = lane + 32U;
        unsigned int packed1 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane1 >> 2U)
        ];
        unsigned int code1 = (packed1 >> ((lane1 & 3U) << 1U)) & 0x03U;
        sum += input[input_base + (unsigned long long)lane1] *
            ((float)((int)code1 - 1) * scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        output[expert * output_rows + output_row] = sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_task_linear_f32(
    const unsigned long long* __restrict__ weight_addresses,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long task_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long task = (unsigned long long)blockIdx.z;
    if (weight_addresses == 0 || input == 0 || output == 0 ||
        task >= task_count || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 63ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }
    const unsigned char* packed_weight =
        (const unsigned char*)weight_addresses[task];
    if (packed_weight == 0) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    unsigned long long input_row_base = task * input_cols;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float scale = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[packed_base] |
            ((unsigned short)packed_weight[packed_base + 1ULL] << 8U)
        );
        unsigned long long input_base = input_row_base + (block << 6U);
        unsigned int packed0 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane >> 2U)
        ];
        unsigned int code0 = (packed0 >> ((lane & 3U) << 1U)) & 0x03U;
        sum += input[input_base + (unsigned long long)lane] *
            ((float)((int)code0 - 1) * scale);
        unsigned int lane1 = lane + 32U;
        unsigned int packed1 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane1 >> 2U)
        ];
        unsigned int code1 = (packed1 >> ((lane1 & 3U) << 1U)) & 0x03U;
        sum += input[input_base + (unsigned long long)lane1] *
            ((float)((int)code1 - 1) * scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        output[task * output_rows + output_row] = sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_grouped_linear_scale_broadcast_pb1_f32(
    const unsigned long long* __restrict__ weight_addresses,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long expert = (unsigned long long)blockIdx.z;
    if (weight_addresses == 0 || input == 0 || output == 0 ||
        expert >= expert_count || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 63ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }
    const unsigned char* packed_weight =
        (const unsigned char*)weight_addresses[expert];
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;
    if (packed_weight == 0) {
        if (lane == 0U) output[expert * output_rows + output_row] = 0.0f;
        return;
    }

    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
    unsigned long long input_row_base = expert * input_cols;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long packed_base = packed_row_base + block * 18ULL;
        float scale = lane == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[packed_base] |
                ((unsigned short)packed_weight[packed_base + 1ULL] << 8U)
            )
            : 0.0f;
        scale = __shfl_sync(0xFFFFFFFFU, scale, 0);
        unsigned long long input_base = input_row_base + (block << 6U);
        unsigned int packed0 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane >> 2U)
        ];
        unsigned int code0 = (packed0 >> ((lane & 3U) << 1U)) & 0x03U;
        sum += input[input_base + (unsigned long long)lane] *
            ((float)((int)code0 - 1) * scale);
        unsigned int lane1 = lane + 32U;
        unsigned int packed1 = (unsigned int)packed_weight[
            packed_base + 2ULL + (unsigned long long)(lane1 >> 2U)
        ];
        unsigned int code1 = (packed1 >> ((lane1 & 3U) << 1U)) & 0x03U;
        sum += input[input_base + (unsigned long long)lane1] *
            ((float)((int)code1 - 1) * scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        output[expert * output_rows + output_row] = sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_grouped_gate_up_silu_q8_1_pb1_f32(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    unsigned long long expert_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long expert = (unsigned long long)blockIdx.z;
    if (gate_weight_addresses == 0 || up_weight_addresses == 0 || q8 == 0 ||
        q8_scales == 0 || activated == 0 || expert >= expert_count ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 127ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    const unsigned char* gate_weight =
        (const unsigned char*)gate_weight_addresses[expert];
    const unsigned char* up_weight =
        (const unsigned char*)up_weight_addresses[expert];
    if (gate_weight == 0 || up_weight == 0) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned int activation_group = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int weight_block_in_pair = activation_group >> 1U;
    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long row_base = output_row * blocks_per_row * 18ULL;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long pair = 0ULL; pair < (blocks_per_row >> 1U); ++pair) {
        unsigned long long block =
            (pair << 1U) + (unsigned long long)weight_block_in_pair;
        unsigned long long base = row_base + block * 18ULL;
        float gate_scale = segment == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)gate_weight[base] |
                ((unsigned short)gate_weight[base + 1ULL] << 8U))
            : 0.0f;
        float up_scale = segment == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)up_weight[base] |
                ((unsigned short)up_weight[base + 1ULL] << 8U))
            : 0.0f;
        unsigned int source_lane = activation_group << 3U;
        gate_scale = __shfl_sync(0xFFFFFFFFU, gate_scale, source_lane);
        up_scale = __shfl_sync(0xFFFFFFFFU, up_scale, source_lane);

        unsigned long long packed_index =
            base + 2ULL + (unsigned long long)(activation_group & 1U) * 8ULL + segment;
        unsigned int gate_codes = (unsigned int)gate_weight[packed_index];
        unsigned int up_codes = (unsigned int)up_weight[packed_index];
#define LOKAI_Q2_PACK_SIGNED(CODES) \
        ((unsigned int)(unsigned char)(signed char)((int)((CODES) & 0x03U) - 1) | \
        ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 2U) & 0x03U) - 1) << 8U) | \
        ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 4U) & 0x03U) - 1) << 16U) | \
        ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 6U) & 0x03U) - 1) << 24U))
        unsigned int packed_gate = LOKAI_Q2_PACK_SIGNED(gate_codes);
        unsigned int packed_up = LOKAI_Q2_PACK_SIGNED(up_codes);
#undef LOKAI_Q2_PACK_SIGNED
        unsigned long long activation_group_index =
            pair * 4ULL + (unsigned long long)activation_group;
        unsigned long long activation_offset =
            activation_group_index * 32ULL + (unsigned long long)(segment << 2U);
        int packed_activation = *(const int*)(q8 + activation_offset);
        float activation_scale = q8_scales[activation_group_index];
        gate_sum += gate_scale * activation_scale *
            (float)lokai_packed_dp4a((int)packed_gate, packed_activation, 0);
        up_sum += up_scale * activation_scale *
            (float)lokai_packed_dp4a((int)packed_up, packed_activation, 0);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_sum += __shfl_down_sync(0xFFFFFFFFU, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFFU, up_sum, offset);
    }
    if (lane == 0U) {
        unsigned long long index = expert * output_rows + output_row;
        activated[index] = (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

__device__ __forceinline__ float lokai_cuda_q2_q8_half_dot(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned long long row_base,
    unsigned long long block,
    unsigned int half
) {
    unsigned long long base = row_base + block * 18ULL;
    float weight_scale = lokai_packed_f16_to_f32(
        (unsigned short)packed_weight[base] |
        ((unsigned short)packed_weight[base + 1ULL] << 8U));
    const unsigned char* codes =
        packed_weight + base + 2ULL + (unsigned long long)half * 8ULL;
    const int* activation = (const int*)(
        q8 + block * 64ULL + (unsigned long long)half * 32ULL);
    int dot = 0;
#pragma unroll
    for (unsigned int segment = 0U; segment < 8U; ++segment) {
        unsigned int code = (unsigned int)codes[segment];
        unsigned int packed =
            (unsigned int)(unsigned char)(signed char)((int)(code & 0x03U) - 1) |
            ((unsigned int)(unsigned char)(signed char)((int)((code >> 2U) & 0x03U) - 1) << 8U) |
            ((unsigned int)(unsigned char)(signed char)((int)((code >> 4U) & 0x03U) - 1) << 16U) |
            ((unsigned int)(unsigned char)(signed char)((int)((code >> 6U) & 0x03U) - 1) << 24U);
        dot = lokai_packed_dp4a((int)packed, activation[segment], dot);
    }
    return weight_scale * q8_scales[block * 2ULL + (unsigned long long)half] *
        (float)dot;
}

extern "C" __global__ void lokai_cuda_packed_q2_grouped_gate_up_silu_q8_mmvq_pb1_f32(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    unsigned long long expert_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    constexpr unsigned int rows_per_block = 2U;
    constexpr unsigned int warps_per_block = 4U;
    unsigned long long expert = (unsigned long long)blockIdx.z;
    if (gate_weight_addresses == 0 || up_weight_addresses == 0 || q8 == 0 ||
        q8_scales == 0 || activated == 0 || expert >= expert_count ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 63ULL) != 0ULL ||
        blockDim.x != warps_per_block * 32U) return;
    const unsigned char* gate_weight =
        (const unsigned char*)gate_weight_addresses[expert];
    const unsigned char* up_weight =
        (const unsigned char*)up_weight_addresses[expert];
    if (gate_weight == 0 || up_weight == 0) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5U;
    unsigned long long row0 =
        (unsigned long long)blockIdx.x * (unsigned long long)rows_per_block;
    if (row0 >= output_rows) return;
    unsigned long long blocks_per_row = input_cols >> 6U;
    float gate_sum[rows_per_block] = {0.0f, 0.0f};
    float up_sum[rows_per_block] = {0.0f, 0.0f};
    for (unsigned long long block = (unsigned long long)(tid >> 1U);
         block < blocks_per_row;
         block += (unsigned long long)(warps_per_block * 16U)) {
        unsigned int half = tid & 1U;
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_block; ++row) {
            unsigned long long output_row = row0 + (unsigned long long)row;
            if (output_row < output_rows) {
                unsigned long long row_base = output_row * blocks_per_row * 18ULL;
                gate_sum[row] += lokai_cuda_q2_q8_half_dot(
                    gate_weight, q8, q8_scales, row_base, block, half);
                up_sum[row] += lokai_cuda_q2_q8_half_dot(
                    up_weight, q8, q8_scales, row_base, block, half);
            }
        }
    }
    __shared__ float gate_partial[warps_per_block - 1U][rows_per_block][32];
    __shared__ float up_partial[warps_per_block - 1U][rows_per_block][32];
    if (warp > 0U) {
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_block; ++row) {
            gate_partial[warp - 1U][row][lane] = gate_sum[row];
            up_partial[warp - 1U][row][lane] = up_sum[row];
        }
    }
    __syncthreads();
    if (warp != 0U) return;
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_block; ++row) {
#pragma unroll
        for (unsigned int other = 0U; other < warps_per_block - 1U; ++other) {
            gate_sum[row] += gate_partial[other][row][lane];
            up_sum[row] += up_partial[other][row][lane];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            gate_sum[row] += __shfl_down_sync(0xFFFFFFFFU, gate_sum[row], offset);
            up_sum[row] += __shfl_down_sync(0xFFFFFFFFU, up_sum[row], offset);
        }
        unsigned long long output_row = row0 + (unsigned long long)row;
        if (lane == row && output_row < output_rows) {
            unsigned long long index = expert * output_rows + output_row;
            float gate_value = gate_sum[row];
            activated[index] =
                (gate_value / (1.0f + expf(-gate_value))) * up_sum[row];
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_task_gate_up_silu_q8_1_pb1_f32(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const unsigned long long* __restrict__ task_row_indices,
    const signed char* __restrict__ q8_rows,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    unsigned long long task_count,
    unsigned long long token_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long task = (unsigned long long)blockIdx.z;
    if (gate_weight_addresses == 0 || up_weight_addresses == 0 ||
        task_row_indices == 0 || q8_rows == 0 || q8_scales == 0 ||
        activated == 0 || task >= task_count || output_rows == 0ULL ||
        input_cols == 0ULL || (input_cols & 127ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned long long token = task_row_indices[task];
    if (token >= token_count) return;
    const unsigned char* gate_weight =
        (const unsigned char*)gate_weight_addresses[task];
    const unsigned char* up_weight =
        (const unsigned char*)up_weight_addresses[task];
    if (gate_weight == 0 || up_weight == 0) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned int activation_group = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int weight_block_in_pair = activation_group >> 1U;
    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long row_base = output_row * blocks_per_row * 18ULL;
    unsigned long long token_q8_base = token * input_cols;
    unsigned long long token_scale_base = token * (input_cols >> 5U);
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long pair = 0ULL; pair < (blocks_per_row >> 1U); ++pair) {
        unsigned long long block =
            (pair << 1U) + (unsigned long long)weight_block_in_pair;
        unsigned long long base = row_base + block * 18ULL;
        float gate_scale = segment == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)gate_weight[base] |
                ((unsigned short)gate_weight[base + 1ULL] << 8U))
            : 0.0f;
        float up_scale = segment == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)up_weight[base] |
                ((unsigned short)up_weight[base + 1ULL] << 8U))
            : 0.0f;
        unsigned int source_lane = activation_group << 3U;
        gate_scale = __shfl_sync(0xFFFFFFFFU, gate_scale, source_lane);
        up_scale = __shfl_sync(0xFFFFFFFFU, up_scale, source_lane);

        unsigned long long packed_index =
            base + 2ULL + (unsigned long long)(activation_group & 1U) * 8ULL + segment;
        unsigned int gate_codes = (unsigned int)gate_weight[packed_index];
        unsigned int up_codes = (unsigned int)up_weight[packed_index];
#define LOKAI_Q2_TASK_PACK_SIGNED(CODES) \
        ((unsigned int)(unsigned char)(signed char)((int)((CODES) & 0x03U) - 1) | \
        ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 2U) & 0x03U) - 1) << 8U) | \
        ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 4U) & 0x03U) - 1) << 16U) | \
        ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 6U) & 0x03U) - 1) << 24U))
        unsigned int packed_gate = LOKAI_Q2_TASK_PACK_SIGNED(gate_codes);
        unsigned int packed_up = LOKAI_Q2_TASK_PACK_SIGNED(up_codes);
#undef LOKAI_Q2_TASK_PACK_SIGNED
        unsigned long long activation_group_index =
            pair * 4ULL + (unsigned long long)activation_group;
        unsigned long long activation_offset =
            token_q8_base + activation_group_index * 32ULL +
            (unsigned long long)(segment << 2U);
        int packed_activation = *(const int*)(q8_rows + activation_offset);
        float activation_scale =
            q8_scales[token_scale_base + activation_group_index];
        gate_sum += gate_scale * activation_scale *
            (float)lokai_packed_dp4a((int)packed_gate, packed_activation, 0);
        up_sum += up_scale * activation_scale *
            (float)lokai_packed_dp4a((int)packed_up, packed_activation, 0);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_sum += __shfl_down_sync(0xFFFFFFFFU, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFFU, up_sum, offset);
    }
    if (lane == 0U) {
        activated[task * output_rows + output_row] =
            (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_expert_major_rows_gate_up_silu_q8_1_pb1_f32(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned long long* __restrict__ task_row_indices,
    const signed char* __restrict__ q8_rows,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    unsigned long long expert_count,
    unsigned long long task_count,
    unsigned long long token_count,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int interleaved_catalog
) {
    const unsigned int rows_per_tile = 4U;
    unsigned long long expert_slot = (unsigned long long)blockIdx.z;
    unsigned long long expert = active_expert_indices == 0
        ? expert_slot
        : active_expert_indices[expert_slot];
    if (gate_weight_addresses == 0 || up_weight_addresses == 0 ||
        expert_task_offsets == 0 || task_row_indices == 0 || q8_rows == 0 ||
        q8_scales == 0 || activated == 0 || expert >= expert_count ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 127ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned long long task_begin = expert_task_offsets[expert];
    unsigned long long task_end = expert_task_offsets[expert + 1ULL];
    if (task_begin >= task_end || task_end > task_count) return;
    const unsigned char* gate_weight = (const unsigned char*)gate_weight_addresses[
        interleaved_catalog != 0U ? expert * 3ULL : expert];
    const unsigned char* up_weight = (const unsigned char*)(interleaved_catalog != 0U
        ? gate_weight_addresses[expert * 3ULL + 1ULL]
        : up_weight_addresses[expert]);
    if (gate_weight == 0 || up_weight == 0) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;
    unsigned int activation_group = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int weight_block_in_pair = activation_group >> 1U;
    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long row_base = output_row * blocks_per_row * 18ULL;

    for (unsigned long long task_base = task_begin; task_base < task_end;
         task_base += rows_per_tile) {
        unsigned int tile_count = (unsigned int)min(
            (unsigned long long)rows_per_tile, task_end - task_base);
        unsigned long long tokens[rows_per_tile];
        float gate_sum[rows_per_tile] = {0.0f, 0.0f, 0.0f, 0.0f};
        float up_sum[rows_per_tile] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            tokens[row] = row < tile_count ? task_row_indices[task_base + row] : 0ULL;
            if (row < tile_count && tokens[row] >= token_count) return;
        }
        for (unsigned long long pair = 0ULL; pair < (blocks_per_row >> 1U); ++pair) {
            unsigned long long block =
                (pair << 1U) + (unsigned long long)weight_block_in_pair;
            unsigned long long base = row_base + block * 18ULL;
            float gate_scale = segment == 0U
                ? lokai_packed_f16_to_f32(
                    (unsigned short)gate_weight[base] |
                    ((unsigned short)gate_weight[base + 1ULL] << 8U))
                : 0.0f;
            float up_scale = segment == 0U
                ? lokai_packed_f16_to_f32(
                    (unsigned short)up_weight[base] |
                    ((unsigned short)up_weight[base + 1ULL] << 8U))
                : 0.0f;
            unsigned int source_lane = activation_group << 3U;
            gate_scale = __shfl_sync(0xFFFFFFFFU, gate_scale, source_lane);
            up_scale = __shfl_sync(0xFFFFFFFFU, up_scale, source_lane);
            unsigned long long packed_index =
                base + 2ULL + (unsigned long long)(activation_group & 1U) * 8ULL + segment;
            unsigned int gate_codes = (unsigned int)gate_weight[packed_index];
            unsigned int up_codes = (unsigned int)up_weight[packed_index];
#define LOKAI_Q2_EXPERT_ROWS_PACK_SIGNED(CODES) \
            ((unsigned int)(unsigned char)(signed char)((int)((CODES) & 0x03U) - 1) | \
            ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 2U) & 0x03U) - 1) << 8U) | \
            ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 4U) & 0x03U) - 1) << 16U) | \
            ((unsigned int)(unsigned char)(signed char)((int)(((CODES) >> 6U) & 0x03U) - 1) << 24U))
            unsigned int packed_gate = LOKAI_Q2_EXPERT_ROWS_PACK_SIGNED(gate_codes);
            unsigned int packed_up = LOKAI_Q2_EXPERT_ROWS_PACK_SIGNED(up_codes);
#undef LOKAI_Q2_EXPERT_ROWS_PACK_SIGNED
            unsigned long long activation_group_index =
                pair * 4ULL + (unsigned long long)activation_group;
#pragma unroll
            for (unsigned int row = 0U; row < rows_per_tile; ++row) {
                if (row < tile_count) {
                    unsigned long long token_q8_base = tokens[row] * input_cols;
                    unsigned long long token_scale_base = tokens[row] * (input_cols >> 5U);
                    unsigned long long activation_offset =
                        token_q8_base + activation_group_index * 32ULL +
                        (unsigned long long)(segment << 2U);
                    int packed_activation = *(const int*)(q8_rows + activation_offset);
                    float activation_scale =
                        q8_scales[token_scale_base + activation_group_index];
                    gate_sum[row] += gate_scale * activation_scale *
                        (float)lokai_packed_dp4a((int)packed_gate, packed_activation, 0);
                    up_sum[row] += up_scale * activation_scale *
                        (float)lokai_packed_dp4a((int)packed_up, packed_activation, 0);
                }
            }
        }
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
#pragma unroll
                for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                    gate_sum[row] += __shfl_down_sync(0xFFFFFFFFU, gate_sum[row], offset);
                    up_sum[row] += __shfl_down_sync(0xFFFFFFFFU, up_sum[row], offset);
                }
                if (lane == 0U) {
                    unsigned long long task = task_base + row;
                    activated[task * output_rows + output_row] =
                        (gate_sum[row] / (1.0f + expf(-gate_sum[row]))) * up_sum[row];
                }
            }
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_expert_major_rows_linear_q8_1_pb1_f32(
    const unsigned long long* __restrict__ weight_addresses,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const signed char* __restrict__ q8_rows,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long task_count,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int interleaved_catalog
) {
    const unsigned int rows_per_tile = 4U;
    unsigned long long expert_slot = (unsigned long long)blockIdx.z;
    unsigned long long expert = active_expert_indices == 0
        ? expert_slot
        : active_expert_indices[expert_slot];
    if (weight_addresses == 0 || expert_task_offsets == 0 || q8_rows == 0 ||
        q8_scales == 0 || output == 0 || expert >= expert_count ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 127ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned long long task_begin = expert_task_offsets[expert];
    unsigned long long task_end = expert_task_offsets[expert + 1ULL];
    if (task_begin >= task_end || task_end > task_count) return;
    const unsigned char* packed_weight = (const unsigned char*)weight_addresses[
        interleaved_catalog != 0U ? expert * 3ULL + 2ULL : expert];
    if (packed_weight == 0) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;
    unsigned int activation_group = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int weight_block_in_pair = activation_group >> 1U;
    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long row_base = output_row * blocks_per_row * 18ULL;

    for (unsigned long long task_base = task_begin; task_base < task_end;
         task_base += rows_per_tile) {
        unsigned int tile_count = (unsigned int)min(
            (unsigned long long)rows_per_tile, task_end - task_base);
        float sums[rows_per_tile] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned long long pair = 0ULL; pair < (blocks_per_row >> 1U); ++pair) {
            unsigned long long block =
                (pair << 1U) + (unsigned long long)weight_block_in_pair;
            unsigned long long base = row_base + block * 18ULL;
            float weight_scale = segment == 0U
                ? lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base] |
                    ((unsigned short)packed_weight[base + 1ULL] << 8U))
                : 0.0f;
            weight_scale = __shfl_sync(
                0xFFFFFFFFU, weight_scale, activation_group << 3U);
            unsigned int codes = (unsigned int)packed_weight[
                base + 2ULL + (unsigned long long)(activation_group & 1U) * 8ULL + segment
            ];
            unsigned int packed_weights =
                (unsigned int)(unsigned char)(signed char)((int)(codes & 0x03U) - 1) |
                ((unsigned int)(unsigned char)(signed char)((int)((codes >> 2U) & 0x03U) - 1) << 8U) |
                ((unsigned int)(unsigned char)(signed char)((int)((codes >> 4U) & 0x03U) - 1) << 16U) |
                ((unsigned int)(unsigned char)(signed char)((int)((codes >> 6U) & 0x03U) - 1) << 24U);
            unsigned long long activation_group_index =
                pair * 4ULL + (unsigned long long)activation_group;
#pragma unroll
            for (unsigned int row = 0U; row < rows_per_tile; ++row) {
                if (row < tile_count) {
                    unsigned long long task = task_base + row;
                    unsigned long long task_q8_base = task * input_cols;
                    unsigned long long task_scale_base = task * (input_cols >> 5U);
                    unsigned long long activation_offset =
                        task_q8_base + activation_group_index * 32ULL +
                        (unsigned long long)(segment << 2U);
                    int packed_activation = *(const int*)(q8_rows + activation_offset);
                    sums[row] += weight_scale *
                        q8_scales[task_scale_base + activation_group_index] *
                        (float)lokai_packed_dp4a((int)packed_weights, packed_activation, 0);
                }
            }
        }
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
#pragma unroll
                for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                    sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
                }
                if (lane == 0U) {
                    output[(task_base + row) * output_rows + output_row] = sums[row];
                }
            }
        }
    }
}

template <bool INDIRECT_ROWS>
__device__ __forceinline__ void lokai_cuda_q2_q8_wmma16_accumulate(
    const unsigned char* __restrict__ packed_weight,
    const unsigned long long* __restrict__ task_row_indices,
    const signed char* __restrict__ q8_rows,
    const float* __restrict__ q8_scales,
    unsigned long long task_base,
    unsigned long long task_end,
    unsigned long long token_count,
    unsigned long long output_row_base,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float (&result)[8]
) {
    __shared__ signed char weight_tile[16 * 16];
    __shared__ signed char activation_tile[16 * 16];
    __shared__ int product_tile[16 * 16];
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long blocks_per_weight_row = input_cols >> 6U;
    unsigned long long activation_scale_stride = input_cols >> 5U;
#pragma unroll
    for (unsigned int item = 0U; item < 8U; ++item) result[item] = 0.0f;

    for (unsigned long long group = 0ULL; group < (input_cols >> 5U); ++group) {
        nvcuda::wmma::fragment<
            nvcuda::wmma::accumulator, 16, 16, 16, int> accumulator;
        nvcuda::wmma::fill_fragment(accumulator, 0);
#pragma unroll
        for (unsigned int half = 0U; half < 2U; ++half) {
#pragma unroll
            for (unsigned int item = 0U; item < 8U; ++item) {
                unsigned int index = lane + item * 32U;
                unsigned int row = index >> 4U;
                unsigned int column = index & 15U;
                unsigned long long output_row = output_row_base + (unsigned long long)row;
                unsigned long long input_column =
                    group * 32ULL + (unsigned long long)half * 16ULL +
                    (unsigned long long)column;
                signed char weight_value = 0;
                if (output_row < output_rows) {
                    unsigned long long block = input_column >> 6U;
                    unsigned long long value_in_block = input_column & 63ULL;
                    unsigned long long block_base =
                        (output_row * blocks_per_weight_row + block) * 18ULL;
                    unsigned char codes = packed_weight[
                        block_base + 2ULL + (value_in_block >> 2U)];
                    weight_value = (signed char)(
                        (int)((codes >> ((value_in_block & 3ULL) << 1U)) & 3U) - 1);
                }
                weight_tile[index] = weight_value;

                unsigned long long task = task_base + (unsigned long long)row;
                signed char activation_value = 0;
                if (task < task_end) {
                    unsigned long long source_row = INDIRECT_ROWS
                        ? task_row_indices[task]
                        : task;
                    if (source_row < token_count) {
                        activation_value = q8_rows[
                            source_row * input_cols + group * 32ULL +
                            (unsigned long long)half * 16ULL +
                            (unsigned long long)column];
                    }
                }
                activation_tile[row * 16U + column] = activation_value;
            }
            __syncwarp();
            nvcuda::wmma::fragment<
                nvcuda::wmma::matrix_a, 16, 16, 16, signed char,
                nvcuda::wmma::row_major> weight_fragment;
            nvcuda::wmma::fragment<
                nvcuda::wmma::matrix_b, 16, 16, 16, signed char,
                nvcuda::wmma::col_major> activation_fragment;
            nvcuda::wmma::load_matrix_sync(weight_fragment, weight_tile, 16);
            nvcuda::wmma::load_matrix_sync(activation_fragment, activation_tile, 16);
            nvcuda::wmma::mma_sync(
                accumulator, weight_fragment, activation_fragment, accumulator);
            __syncwarp();
        }
        nvcuda::wmma::store_matrix_sync(
            product_tile, accumulator, 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (unsigned int item = 0U; item < 8U; ++item) {
            unsigned int index = lane + item * 32U;
            unsigned int output_in_tile = index >> 4U;
            unsigned int task_in_tile = index & 15U;
            unsigned long long output_row =
                output_row_base + (unsigned long long)output_in_tile;
            unsigned long long task = task_base + (unsigned long long)task_in_tile;
            if (output_row < output_rows && task < task_end) {
                unsigned long long source_row = INDIRECT_ROWS
                    ? task_row_indices[task]
                    : task;
                if (source_row < token_count) {
                    unsigned long long weight_block = group >> 1U;
                    unsigned long long weight_base =
                        (output_row * blocks_per_weight_row + weight_block) * 18ULL;
                    float weight_scale = lokai_packed_f16_to_f32(
                        (unsigned short)packed_weight[weight_base] |
                        ((unsigned short)packed_weight[weight_base + 1ULL] << 8U));
                    float activation_scale = q8_scales[
                        source_row * activation_scale_stride + group];
                    result[item] += (float)product_tile[index] *
                        weight_scale * activation_scale;
                }
            }
        }
        __syncwarp();
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_expert_major_rows_gate_up_silu_q8_wmma16_f32(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned long long* __restrict__ task_row_indices,
    const signed char* __restrict__ q8_rows,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    unsigned long long expert_count,
    unsigned long long task_count,
    unsigned long long token_count,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int interleaved_catalog
) {
    unsigned long long expert_slot = (unsigned long long)blockIdx.z;
    unsigned long long expert = active_expert_indices == 0
        ? expert_slot
        : active_expert_indices[expert_slot];
    if (threadIdx.x >= 32U || expert >= expert_count ||
        gate_weight_addresses == 0 || up_weight_addresses == 0 ||
        expert_task_offsets == 0 || task_row_indices == 0 || q8_rows == 0 ||
        q8_scales == 0 || activated == 0 || (input_cols & 63ULL) != 0ULL) return;
    unsigned long long task_begin = expert_task_offsets[expert];
    unsigned long long task_end = expert_task_offsets[expert + 1ULL];
    unsigned long long task_base = task_begin + (unsigned long long)blockIdx.y * 16ULL;
    unsigned long long output_row_base = (unsigned long long)blockIdx.x * 16ULL;
    if (task_base >= task_end || task_end > task_count || output_row_base >= output_rows) return;
    const unsigned char* gate_weight = (const unsigned char*)gate_weight_addresses[
        interleaved_catalog != 0U ? expert * 3ULL : expert];
    const unsigned char* up_weight = (const unsigned char*)(interleaved_catalog != 0U
        ? gate_weight_addresses[expert * 3ULL + 1ULL]
        : up_weight_addresses[expert]);
    if (gate_weight == 0 || up_weight == 0) return;
    float gate[8];
    float up[8];
    lokai_cuda_q2_q8_wmma16_accumulate<true>(
        gate_weight, task_row_indices, q8_rows, q8_scales, task_base, task_end,
        token_count, output_row_base, output_rows, input_cols, gate);
    lokai_cuda_q2_q8_wmma16_accumulate<true>(
        up_weight, task_row_indices, q8_rows, q8_scales, task_base, task_end,
        token_count, output_row_base, output_rows, input_cols, up);
    unsigned int lane = threadIdx.x & 31U;
#pragma unroll
    for (unsigned int item = 0U; item < 8U; ++item) {
        unsigned int index = lane + item * 32U;
        unsigned int output_in_tile = index >> 4U;
        unsigned int task_in_tile = index & 15U;
        unsigned long long output_row = output_row_base + output_in_tile;
        unsigned long long task = task_base + task_in_tile;
        if (output_row < output_rows && task < task_end) {
            float gate_value = gate[item];
            activated[task * output_rows + output_row] =
                (gate_value / (1.0f + expf(-gate_value))) * up[item];
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_expert_major_rows_linear_q8_wmma16_f32(
    const unsigned long long* __restrict__ weight_addresses,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const signed char* __restrict__ q8_rows,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long task_count,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int interleaved_catalog
) {
    unsigned long long expert_slot = (unsigned long long)blockIdx.z;
    unsigned long long expert = active_expert_indices == 0
        ? expert_slot
        : active_expert_indices[expert_slot];
    if (threadIdx.x >= 32U || expert >= expert_count || weight_addresses == 0 ||
        expert_task_offsets == 0 || q8_rows == 0 || q8_scales == 0 ||
        output == 0 || (input_cols & 63ULL) != 0ULL) return;
    unsigned long long task_begin = expert_task_offsets[expert];
    unsigned long long task_end = expert_task_offsets[expert + 1ULL];
    unsigned long long task_base = task_begin + (unsigned long long)blockIdx.y * 16ULL;
    unsigned long long output_row_base = (unsigned long long)blockIdx.x * 16ULL;
    if (task_base >= task_end || task_end > task_count || output_row_base >= output_rows) return;
    const unsigned char* packed_weight = (const unsigned char*)weight_addresses[
        interleaved_catalog != 0U ? expert * 3ULL + 2ULL : expert];
    if (packed_weight == 0) return;
    float result[8];
    lokai_cuda_q2_q8_wmma16_accumulate<false>(
        packed_weight, 0, q8_rows, q8_scales, task_base, task_end, task_count,
        output_row_base, output_rows, input_cols, result);
    unsigned int lane = threadIdx.x & 31U;
#pragma unroll
    for (unsigned int item = 0U; item < 8U; ++item) {
        unsigned int index = lane + item * 32U;
        unsigned int output_in_tile = index >> 4U;
        unsigned int task_in_tile = index & 15U;
        unsigned long long output_row = output_row_base + output_in_tile;
        unsigned long long task = task_base + task_in_tile;
        if (output_row < output_rows && task < task_end) {
            output[task * output_rows + output_row] = result[item];
        }
    }
}

// Qwen Flash Next prompt-MoE physical lane. Logical MLF tensors remain the
// source of truth; this lane derives a prompt-local blob that separates Q2_0
// codes from scales and interleaves gate/up rows for tensor-core execution.
// The staged MMA arithmetic is adapted from Strata's MIT-licensed prompt MoE
// kernel, with Lokai-owned grouping, residency, launch, and receipt control.
constexpr unsigned int LOKAI_Q2_NATIVE_AB = 80U;
constexpr unsigned int LOKAI_Q2_NATIVE_TILE_ROWS = 64U;
constexpr unsigned int LOKAI_Q2_NATIVE_THREADS = 512U;
constexpr unsigned int LOKAI_Q2_NATIVE_WROWS = 256U;
constexpr unsigned int LOKAI_Q2_NATIVE_STAGES = 4U;
constexpr unsigned int LOKAI_Q2_NATIVE_INPUT_COLS = 2560U;
constexpr unsigned int LOKAI_Q2_NATIVE_GU_BLOCKS = 40U;
constexpr unsigned int LOKAI_Q2_NATIVE_D_BLOCKS = 10U;
constexpr unsigned int LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES = 640U;
constexpr unsigned int LOKAI_Q2_NATIVE_D_CODE_ROW_BYTES = 160U;
constexpr unsigned long long LOKAI_Q2_NATIVE_GU_CODES_BYTES =
    1280ULL * (unsigned long long)LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES;
constexpr unsigned long long LOKAI_Q2_NATIVE_D_CODES_BYTES =
    2560ULL * (unsigned long long)LOKAI_Q2_NATIVE_D_CODE_ROW_BYTES;
constexpr unsigned long long LOKAI_Q2_NATIVE_GU_SCALES_OFFSET =
    LOKAI_Q2_NATIVE_GU_CODES_BYTES + LOKAI_Q2_NATIVE_D_CODES_BYTES;
constexpr unsigned long long LOKAI_Q2_NATIVE_D_SCALES_OFFSET =
    LOKAI_Q2_NATIVE_GU_SCALES_OFFSET + 1280ULL * 40ULL * 2ULL;
constexpr unsigned long long LOKAI_Q2_NATIVE_BLOB_BYTES =
    LOKAI_Q2_NATIVE_D_SCALES_OFFSET + 2560ULL * 10ULL * 2ULL;
constexpr unsigned int LOKAI_Q2_STANDARD_BLOCK_BYTES = 18U;
constexpr unsigned int LOKAI_Q2_STANDARD_GU_ROW_BYTES =
    LOKAI_Q2_NATIVE_GU_BLOCKS * LOKAI_Q2_STANDARD_BLOCK_BYTES;
constexpr unsigned int LOKAI_Q2_STANDARD_D_ROW_BYTES =
    LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_STANDARD_BLOCK_BYTES;
constexpr unsigned long long LOKAI_Q2_STANDARD_PROJECTION_BYTES =
    640ULL * (unsigned long long)LOKAI_Q2_STANDARD_GU_ROW_BYTES;
constexpr unsigned long long LOKAI_Q2_STANDARD_UP_OFFSET =
    LOKAI_Q2_STANDARD_PROJECTION_BYTES;
constexpr unsigned long long LOKAI_Q2_STANDARD_DOWN_OFFSET =
    2ULL * LOKAI_Q2_STANDARD_PROJECTION_BYTES;
constexpr int LOKAI_Q2_NATIVE_MAGIC = 0x4B400000;
constexpr float LOKAI_Q2_NATIVE_MAGIC_F = 12582912.0f;

__host__ __device__ __forceinline__ unsigned int lokai_q2_native_perm32(unsigned int k) {
    return 8U * (k & 3U) + 4U * (k >> 4U) + ((k & 15U) >> 2U);
}

extern "C" __global__ void lokai_cuda_q2_native_repack_experts_qwen4exp(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const unsigned long long* __restrict__ down_weight_addresses,
    const unsigned long long* __restrict__ active_expert_indices,
    unsigned char* __restrict__ native_blobs,
    unsigned long long expert_count,
    unsigned long long active_expert_count
) {
    const unsigned long long active_slot = (unsigned long long)blockIdx.y;
    const unsigned long long q2_block =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    constexpr unsigned long long blocks_per_projection =
        640ULL * (unsigned long long)LOKAI_Q2_NATIVE_GU_BLOCKS;
    constexpr unsigned long long total_blocks = 3ULL * blocks_per_projection;
    if (active_slot >= active_expert_count || q2_block >= total_blocks ||
        gate_weight_addresses == 0 || up_weight_addresses == 0 ||
        down_weight_addresses == 0 || active_expert_indices == 0 ||
        native_blobs == 0) return;
    const unsigned long long expert = active_expert_indices[active_slot];
    if (expert >= expert_count) return;

    const unsigned char* source = 0;
    unsigned long long source_block = q2_block;
    unsigned long long destination_row = 0ULL;
    unsigned long long block_in_row = 0ULL;
    unsigned long long code_offset = 0ULL;
    unsigned long long scale_offset = 0ULL;
    if (q2_block < blocks_per_projection) {
        source = (const unsigned char*)gate_weight_addresses[expert];
        const unsigned long long row = q2_block / LOKAI_Q2_NATIVE_GU_BLOCKS;
        block_in_row = q2_block % LOKAI_Q2_NATIVE_GU_BLOCKS;
        destination_row = row * 2ULL;
        code_offset = destination_row * LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES + block_in_row * 16ULL;
        scale_offset = LOKAI_Q2_NATIVE_GU_SCALES_OFFSET +
            (destination_row * LOKAI_Q2_NATIVE_GU_BLOCKS + block_in_row) * 2ULL;
    } else if (q2_block < 2ULL * blocks_per_projection) {
        source_block -= blocks_per_projection;
        source = (const unsigned char*)up_weight_addresses[expert];
        const unsigned long long row = source_block / LOKAI_Q2_NATIVE_GU_BLOCKS;
        block_in_row = source_block % LOKAI_Q2_NATIVE_GU_BLOCKS;
        destination_row = row * 2ULL + 1ULL;
        code_offset = destination_row * LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES + block_in_row * 16ULL;
        scale_offset = LOKAI_Q2_NATIVE_GU_SCALES_OFFSET +
            (destination_row * LOKAI_Q2_NATIVE_GU_BLOCKS + block_in_row) * 2ULL;
    } else {
        source_block -= 2ULL * blocks_per_projection;
        source = (const unsigned char*)down_weight_addresses[expert];
        destination_row = source_block / LOKAI_Q2_NATIVE_D_BLOCKS;
        block_in_row = source_block % LOKAI_Q2_NATIVE_D_BLOCKS;
        code_offset = LOKAI_Q2_NATIVE_GU_CODES_BYTES +
            destination_row * LOKAI_Q2_NATIVE_D_CODE_ROW_BYTES + block_in_row * 16ULL;
        scale_offset = LOKAI_Q2_NATIVE_D_SCALES_OFFSET +
            (destination_row * LOKAI_Q2_NATIVE_D_BLOCKS + block_in_row) * 2ULL;
    }
    if (source == 0) return;
    const unsigned char* source_block_bytes = source + source_block * 18ULL;
    unsigned char* blob = native_blobs + active_slot * LOKAI_Q2_NATIVE_BLOB_BYTES;
    blob[scale_offset] = source_block_bytes[0];
    blob[scale_offset + 1ULL] = source_block_bytes[1];
#pragma unroll
    for (unsigned int byte = 0U; byte < 16U; ++byte) {
        blob[code_offset + (unsigned long long)byte] = source_block_bytes[2U + byte];
    }
}

extern "C" __global__ void lokai_cuda_q2_native_quantize_rows_qwen4exp(
    const float* __restrict__ input,
    unsigned char* __restrict__ output,
    unsigned long long value_count
) {
    const unsigned long long warp =
        (unsigned long long)blockIdx.x * ((unsigned long long)blockDim.x >> 5U) +
        ((unsigned long long)threadIdx.x >> 5U);
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long block_count = value_count >> 6U;
    if (warp >= block_count || input == 0 || output == 0) return;
    const float value0 = input[warp * 64ULL + (unsigned long long)lane];
    const float value1 = input[warp * 64ULL + 32ULL + (unsigned long long)lane];
    float maximum0 = fabsf(value0);
    float maximum1 = fabsf(value1);
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        maximum0 = fmaxf(maximum0, __shfl_xor_sync(0xFFFFFFFFU, maximum0, offset));
        maximum1 = fmaxf(maximum1, __shfl_xor_sync(0xFFFFFFFFU, maximum1, offset));
    }
    const float scale0 = maximum0 > 0.0f ? maximum0 * (1.0f / 127.0f) : 0.0f;
    const float scale1 = maximum1 > 0.0f ? maximum1 * (1.0f / 127.0f) : 0.0f;
    const int q0 = max(-127, min(127,
        scale0 > 0.0f ? __float2int_rn(value0 / scale0) : 0));
    const int q1 = max(-127, min(127,
        scale1 > 0.0f ? __float2int_rn(value1 / scale1) : 0));
    int sum0 = q0;
    int sum1 = q1;
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum0 += __shfl_xor_sync(0xFFFFFFFFU, sum0, offset);
        sum1 += __shfl_xor_sync(0xFFFFFFFFU, sum1, offset);
    }
    unsigned char* block = output + warp * LOKAI_Q2_NATIVE_AB;
    block[lokai_q2_native_perm32(lane)] = (unsigned char)(signed char)q0;
    block[32U + lokai_q2_native_perm32(lane)] = (unsigned char)(signed char)q1;
    if (lane == 0U) {
        float* metadata = (float*)(block + 64U);
        metadata[0] = scale0;
        metadata[1] = -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum0);
        metadata[2] = scale1;
        metadata[3] = -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum1);
    }
}

extern "C" __global__ void lokai_cuda_q2_native_quantize_rows_linear_qwen4exp(
    const float* __restrict__ input,
    unsigned char* __restrict__ output,
    unsigned long long value_count
) {
    const unsigned long long warp =
        (unsigned long long)blockIdx.x * ((unsigned long long)blockDim.x >> 5U) +
        ((unsigned long long)threadIdx.x >> 5U);
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long block_count = value_count >> 6U;
    if (warp >= block_count || input == 0 || output == 0) return;
    const float value0 = input[warp * 64ULL + (unsigned long long)lane];
    const float value1 = input[warp * 64ULL + 32ULL + (unsigned long long)lane];
    float maximum0 = fabsf(value0);
    float maximum1 = fabsf(value1);
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        maximum0 = fmaxf(maximum0, __shfl_xor_sync(0xFFFFFFFFU, maximum0, offset));
        maximum1 = fmaxf(maximum1, __shfl_xor_sync(0xFFFFFFFFU, maximum1, offset));
    }
    const float scale0 = maximum0 > 0.0f ? maximum0 * (1.0f / 127.0f) : 0.0f;
    const float scale1 = maximum1 > 0.0f ? maximum1 * (1.0f / 127.0f) : 0.0f;
    const int q0 = max(-127, min(127,
        scale0 > 0.0f ? __float2int_rn(value0 / scale0) : 0));
    const int q1 = max(-127, min(127,
        scale1 > 0.0f ? __float2int_rn(value1 / scale1) : 0));
    int sum0 = q0;
    int sum1 = q1;
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum0 += __shfl_xor_sync(0xFFFFFFFFU, sum0, offset);
        sum1 += __shfl_xor_sync(0xFFFFFFFFU, sum1, offset);
    }
    unsigned char* block = output + warp * LOKAI_Q2_NATIVE_AB;
    block[lane] = (unsigned char)(signed char)q0;
    block[32U + lane] = (unsigned char)(signed char)q1;
    if (lane == 0U) {
        float* metadata = (float*)(block + 64U);
        metadata[0] = scale0;
        metadata[1] = -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum0);
        metadata[2] = scale1;
        metadata[3] = -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum1);
    }
}

__device__ __forceinline__ void lokai_q2_native_unsigned_code_pair(
    unsigned int codes,
    int* __restrict__ weights0,
    int* __restrict__ weights1
) {
    constexpr unsigned int lookup = 0x03020100U;
    const unsigned int even = __byte_perm(lookup, lookup, codes);
    const unsigned int odd = __byte_perm(lookup, lookup, codes >> 2U);
    *weights0 = (int)__byte_perm(even, odd, 0x5140U);
    *weights1 = (int)__byte_perm(even, odd, 0x7362U);
}

__device__ __forceinline__ float lokai_q2_native_linear_block_dot(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const unsigned char* __restrict__ activation,
    unsigned int block,
    float accumulator
) {
    const unsigned char* weight = codes + block * 16U;
    const signed char* input = (const signed char*)(activation + block * LOKAI_Q2_NATIVE_AB);
    const uint4 packed = *reinterpret_cast<const uint4*>(weight);
    int dot0 = 0;
    int dot1 = 0;
#pragma unroll
    for (unsigned int group = 0U; group < 4U; ++group) {
        const unsigned int shift = (group & 1U) * 16U;
        const unsigned int codes0 = group < 2U ? packed.x : packed.y;
        const unsigned int codes1 = group < 2U ? packed.z : packed.w;
        int weights00 = 0;
        int weights01 = 0;
        int weights10 = 0;
        int weights11 = 0;
        lokai_q2_native_unsigned_code_pair(
            (codes0 >> shift) & 0xFFFFU, &weights00, &weights01);
        lokai_q2_native_unsigned_code_pair(
            (codes1 >> shift) & 0xFFFFU, &weights10, &weights11);
        dot0 = lokai_packed_dp4a(
            weights00,
            *(const int*)(input + group * 8U),
            dot0);
        dot0 = lokai_packed_dp4a(
            weights01,
            *(const int*)(input + group * 8U + 4U),
            dot0);
        dot1 = lokai_packed_dp4a(
            weights10,
            *(const int*)(input + 32U + group * 8U),
            dot1);
        dot1 = lokai_packed_dp4a(
            weights11,
            *(const int*)(input + 32U + group * 8U + 4U),
            dot1);
    }
    const float* metadata = (const float*)(activation + block * LOKAI_Q2_NATIVE_AB + 64U);
    const float corrected0 = __int_as_float(LOKAI_Q2_NATIVE_MAGIC + dot0) + metadata[1];
    const float corrected1 = __int_as_float(LOKAI_Q2_NATIVE_MAGIC + dot1) + metadata[3];
    const float weight_scale = lokai_packed_f16_to_f32(scales[block]);
    return fmaf(
        weight_scale,
        fmaf(metadata[2], corrected1, metadata[0] * corrected0),
        accumulator);
}

// Raw Q2_0 row arithmetic follows the MIT-licensed ggml MMVQ mapping used by
// Basalt/Strata: each pair of packed Q2 bytes expands to signed {-1,0,1,2}
// lanes with byte permutes, then consumes the corresponding staged Q8 values
// through DP4A. Lokai retains its own routing, catalog, activation, and receipt
// contracts; this helper only changes the physical expert execution view.
__device__ __forceinline__ float lokai_q2_standard_linear_half_dot(
    const unsigned char* __restrict__ weight_block,
    const unsigned char* __restrict__ activation_block,
    unsigned int half
) {
    const float weight_scale = lokai_packed_f16_to_f32(
        (unsigned short)weight_block[0] |
        ((unsigned short)weight_block[1] << 8U));
    const unsigned char* codes = weight_block + 2U;
    const signed char* activation = (const signed char*)activation_block;
    const float* metadata = (const float*)(activation_block + 64U);
    const unsigned short* packed =
        (const unsigned short*)(codes + half * 8U);
    const signed char* input = activation + half * 32U;
    int dot = 0;
#pragma unroll
    for (unsigned int group = 0U; group < 4U; ++group) {
        const int q = (int)packed[group];
        const int even = (int)__byte_perm(
            0x020100FFU, 0x020100FFU, (unsigned int)q);
        const int odd = (int)__byte_perm(
            0x020100FFU, 0x020100FFU, (unsigned int)(q >> 2));
        const int weights0 = (int)__byte_perm(
            (unsigned int)even, (unsigned int)odd, 0x5140U);
        const int weights1 = (int)__byte_perm(
            (unsigned int)even, (unsigned int)odd, 0x7362U);
        dot = lokai_packed_dp4a(
            *(const int*)(input + group * 8U), weights0, dot);
        dot = lokai_packed_dp4a(
            *(const int*)(input + group * 8U + 4U), weights1, dot);
    }
    return weight_scale * metadata[half * 2U] * (float)dot;
}

__device__ __forceinline__ float lokai_q2_standard_linear_block_dot(
    const unsigned char* __restrict__ weight_block,
    const unsigned char* __restrict__ activation_block,
    float accumulator
) {
    accumulator += lokai_q2_standard_linear_half_dot(
        weight_block, activation_block, 0U);
    accumulator += lokai_q2_standard_linear_half_dot(
        weight_block, activation_block, 1U);
    return accumulator;
}

extern "C" __global__ void lokai_cuda_q2_standard_blob_selected_pb1_gate_up_warp_rows_qwen4exp(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ activations,
    float* __restrict__ hidden,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    __shared__ __align__(16) unsigned char staged_activations[
        LOKAI_Q2_NATIVE_GU_BLOCKS * LOKAI_Q2_NATIVE_AB];
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int row = blockIdx.x * 8U + warp;
    const unsigned long long slot = (unsigned long long)blockIdx.z;
    if (native_expert_catalog == 0 || selected_experts == 0 || activations == 0 ||
        hidden == 0 || slot >= top_k || row >= 640U) return;
    const unsigned long long expert = selected_experts[slot];
    if (expert >= expert_count) return;
    const unsigned char* blob =
        (const unsigned char*)native_expert_catalog[expert * 3ULL];
    if (blob == 0) return;
    for (unsigned int offset = threadIdx.x * 16U;
         offset < LOKAI_Q2_NATIVE_GU_BLOCKS * LOKAI_Q2_NATIVE_AB;
         offset += blockDim.x * 16U) {
        *(uint4*)(staged_activations + offset) =
            *(const uint4*)(activations + offset);
    }
    __syncthreads();
    const unsigned char* gate_row =
        blob + row * LOKAI_Q2_STANDARD_GU_ROW_BYTES;
    const unsigned char* up_row = blob + LOKAI_Q2_STANDARD_UP_OFFSET +
        row * LOKAI_Q2_STANDARD_GU_ROW_BYTES;
    float gate = 0.0f;
    float up = 0.0f;
    for (unsigned int half_block = lane;
         half_block < 2U * LOKAI_Q2_NATIVE_GU_BLOCKS;
         half_block += 32U) {
        const unsigned int block = half_block >> 1U;
        const unsigned int half = half_block & 1U;
        const unsigned int weight_offset = block * LOKAI_Q2_STANDARD_BLOCK_BYTES;
        const unsigned int activation_offset = block * LOKAI_Q2_NATIVE_AB;
        gate += lokai_q2_standard_linear_half_dot(
            gate_row + weight_offset,
            staged_activations + activation_offset,
            half);
        up += lokai_q2_standard_linear_half_dot(
            up_row + weight_offset,
            staged_activations + activation_offset,
            half);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate += __shfl_xor_sync(0xFFFFFFFFU, gate, offset);
        up += __shfl_xor_sync(0xFFFFFFFFU, up, offset);
    }
    if (lane == 0U) {
        hidden[slot * 640ULL + row] =
            (gate / (1.0f + expf(-gate))) * up;
    }
}

extern "C" __global__ void lokai_cuda_q2_standard_blob_selected_pb1_gate_up_linear_staged_qwen4exp(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    __shared__ __align__(16) unsigned char staged_activations[
        LOKAI_Q2_NATIVE_GU_BLOCKS * LOKAI_Q2_NATIVE_AB];
    __shared__ float hidden[32];
    const unsigned int subwarp = threadIdx.x >> 4U;
    const unsigned int lane = threadIdx.x & 15U;
    const unsigned int row = blockIdx.x * 32U + subwarp;
    const unsigned long long slot = (unsigned long long)blockIdx.z;
    if (native_expert_catalog == 0 || selected_experts == 0 || activations == 0 ||
        hidden_q8 == 0 || slot >= top_k || row >= 640U) return;
    const unsigned long long expert = selected_experts[slot];
    if (expert >= expert_count) return;
    const unsigned char* blob =
        (const unsigned char*)native_expert_catalog[expert * 3ULL];
    if (blob == 0) return;
    for (unsigned int offset = threadIdx.x * 16U;
         offset < LOKAI_Q2_NATIVE_GU_BLOCKS * LOKAI_Q2_NATIVE_AB;
         offset += blockDim.x * 16U) {
        *(uint4*)(staged_activations + offset) =
            *(const uint4*)(activations + offset);
    }
    __syncthreads();
    const unsigned char* gate_row =
        blob + row * LOKAI_Q2_STANDARD_GU_ROW_BYTES;
    const unsigned char* up_row = blob + LOKAI_Q2_STANDARD_UP_OFFSET +
        row * LOKAI_Q2_STANDARD_GU_ROW_BYTES;
    float gate = 0.0f;
    float up = 0.0f;
    for (unsigned int block = lane; block < LOKAI_Q2_NATIVE_GU_BLOCKS; block += 16U) {
        const unsigned int weight_offset = block * LOKAI_Q2_STANDARD_BLOCK_BYTES;
        const unsigned int activation_offset = block * LOKAI_Q2_NATIVE_AB;
        gate = lokai_q2_standard_linear_block_dot(
            gate_row + weight_offset,
            staged_activations + activation_offset,
            gate);
        up = lokai_q2_standard_linear_block_dot(
            up_row + weight_offset,
            staged_activations + activation_offset,
            up);
    }
#pragma unroll
    for (unsigned int offset = 8U; offset > 0U; offset >>= 1U) {
        gate += __shfl_xor_sync(0xFFFFFFFFU, gate, offset);
        up += __shfl_xor_sync(0xFFFFFFFFU, up, offset);
    }
    if (lane == 0U) hidden[subwarp] = (gate / (1.0f + expf(-gate))) * up;
    __syncthreads();
    if (threadIdx.x < 32U) {
        const float value = hidden[threadIdx.x];
        float maximum = fabsf(value);
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, offset));
        }
        const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
        const int quantized = __float2int_rn(value * inverse);
        int sum = quantized;
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
        }
        const unsigned int hidden_block = blockIdx.x >> 1U;
        const unsigned int hidden_half = blockIdx.x & 1U;
        unsigned char* output = hidden_q8 +
            slot * (LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB) +
            hidden_block * LOKAI_Q2_NATIVE_AB;
        output[hidden_half * 32U + threadIdx.x] =
            (unsigned char)(signed char)quantized;
        if (threadIdx.x == 0U) {
            float* metadata = (float*)(output + 64U);
            metadata[hidden_half * 2U] = maximum / 127.0f;
            metadata[hidden_half * 2U + 1U] =
                -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum);
        }
    }
}

extern "C" __global__ void lokai_cuda_q2_standard_blob_selected_pb1_down_linear_staged_qwen4exp(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    __shared__ __align__(16) unsigned char staged_hidden[
        LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB];
    const unsigned int subwarp = threadIdx.x >> 4U;
    const unsigned int lane = threadIdx.x & 15U;
    const unsigned int row = blockIdx.x * 16U + subwarp;
    const unsigned long long slot = (unsigned long long)blockIdx.z;
    if (native_expert_catalog == 0 || selected_experts == 0 || hidden_q8 == 0 ||
        output == 0 || slot >= top_k || row >= LOKAI_Q2_NATIVE_INPUT_COLS) return;
    const unsigned long long expert = selected_experts[slot];
    if (expert >= expert_count) return;
    const unsigned char* blob =
        (const unsigned char*)native_expert_catalog[expert * 3ULL];
    if (blob == 0) return;
    const unsigned char* source_hidden = hidden_q8 +
        slot * (LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB);
    for (unsigned int offset = threadIdx.x * 16U;
         offset < LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB;
         offset += blockDim.x * 16U) {
        *(uint4*)(staged_hidden + offset) = *(const uint4*)(source_hidden + offset);
    }
    __syncthreads();
    const unsigned char* down_row = blob + LOKAI_Q2_STANDARD_DOWN_OFFSET +
        row * LOKAI_Q2_STANDARD_D_ROW_BYTES;
    float sum = 0.0f;
    for (unsigned int block = lane; block < LOKAI_Q2_NATIVE_D_BLOCKS; block += 16U) {
        sum = lokai_q2_standard_linear_block_dot(
            down_row + block * LOKAI_Q2_STANDARD_BLOCK_BYTES,
            staged_hidden + block * LOKAI_Q2_NATIVE_AB,
            sum);
    }
#pragma unroll
    for (unsigned int offset = 8U; offset > 0U; offset >>= 1U) {
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        output[slot * LOKAI_Q2_NATIVE_INPUT_COLS + row] = sum;
    }
}

extern "C" __global__ void lokai_cuda_q2_native_blob_selected_pb1_gate_up_linear_qwen4exp(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    __shared__ float hidden[32];
    const unsigned int subwarp = threadIdx.x >> 4U;
    const unsigned int lane = threadIdx.x & 15U;
    const unsigned int row = blockIdx.x * 32U + subwarp;
    const unsigned long long slot = (unsigned long long)blockIdx.z;
    if (native_expert_catalog == 0 || selected_experts == 0 || activations == 0 ||
        hidden_q8 == 0 || slot >= top_k || row >= 640U) return;
    const unsigned long long expert = selected_experts[slot];
    if (expert >= expert_count) return;
    const unsigned char* blob =
        (const unsigned char*)native_expert_catalog[expert * 3ULL];
    if (blob == 0) return;
    const unsigned int gate_row = row * 2U;
    const unsigned int up_row = gate_row + 1U;
    const unsigned char* gate_codes =
        blob + gate_row * LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES;
    const unsigned char* up_codes =
        blob + up_row * LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES;
    const unsigned short* all_scales = (const unsigned short*)(
        blob + LOKAI_Q2_NATIVE_GU_SCALES_OFFSET);
    const unsigned short* gate_scales =
        all_scales + gate_row * LOKAI_Q2_NATIVE_GU_BLOCKS;
    const unsigned short* up_scales =
        all_scales + up_row * LOKAI_Q2_NATIVE_GU_BLOCKS;
    float gate = 0.0f;
    float up = 0.0f;
    for (unsigned int block = lane; block < LOKAI_Q2_NATIVE_GU_BLOCKS; block += 16U) {
        gate = lokai_q2_native_linear_block_dot(
            gate_codes, gate_scales, activations, block, gate);
        up = lokai_q2_native_linear_block_dot(
            up_codes, up_scales, activations, block, up);
    }
#pragma unroll
    for (unsigned int offset = 8U; offset > 0U; offset >>= 1U) {
        gate += __shfl_xor_sync(0xFFFFFFFFU, gate, offset);
        up += __shfl_xor_sync(0xFFFFFFFFU, up, offset);
    }
    if (lane == 0U) hidden[subwarp] = (gate / (1.0f + expf(-gate))) * up;
    __syncthreads();
    if (threadIdx.x < 32U) {
        const float value = hidden[threadIdx.x];
        float maximum = fabsf(value);
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, offset));
        }
        const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
        const int quantized = __float2int_rn(value * inverse);
        int sum = quantized;
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
        }
        const unsigned int hidden_block = blockIdx.x >> 1U;
        const unsigned int hidden_half = blockIdx.x & 1U;
        unsigned char* output = hidden_q8 +
            slot * (LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB) +
            hidden_block * LOKAI_Q2_NATIVE_AB;
        output[hidden_half * 32U + threadIdx.x] =
            (unsigned char)(signed char)quantized;
        if (threadIdx.x == 0U) {
            float* metadata = (float*)(output + 64U);
            metadata[hidden_half * 2U] = maximum / 127.0f;
            metadata[hidden_half * 2U + 1U] =
                -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum);
        }
    }
}

// The cache is owned by one execution stream (including its captured graphs).
// Plan before copying so selected experts cannot evict one another. Overflow
// within a set uses per-request scratch, never an incorrect cached expert.
// Metadata: epoch/hits/misses/fallbacks, followed by (expert key, last epoch).
extern "C" __global__ void lokai_cuda_selected_expert_cache_plan(
    const unsigned long long* catalog,
    const unsigned long long* selected,
    unsigned long long* staged_catalog,
    unsigned long long* metadata,
    unsigned long long* copy_plan,
    unsigned long long scratch_base,
    unsigned long long cache_base,
    unsigned long long cache_slots,
    unsigned long long resident_base,
    unsigned long long resident_bytes,
    unsigned long long blob_bytes,
    unsigned long long expert_count,
    unsigned long long top_k,
    unsigned long long layer_index
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned long long epoch = ++metadata[0];
    if (epoch == 0ULL) {
        for (unsigned long long i = 0; i < cache_slots * 2ULL; ++i) metadata[4ULL + i] = 0;
        epoch = metadata[0] = 1;
    }
    for (unsigned long long slot = 0; slot < top_k; ++slot) {
        copy_plan[slot * 2ULL] = 0;
        copy_plan[slot * 2ULL + 1ULL] = 0;
        copy_plan[top_k * 2ULL + slot * 2ULL] = 0;
        copy_plan[top_k * 2ULL + slot * 2ULL + 1ULL] = 0;
        const unsigned long long expert = selected[slot];
        if (expert >= expert_count) continue;
        const unsigned long long source = catalog[expert * 3ULL];
        unsigned long long destination = source;
        const bool resident = source >= resident_base &&
            source - resident_base <= resident_bytes &&
            blob_bytes <= resident_bytes - (source - resident_base);
        if (!resident && source != 0ULL) {
            const unsigned long long key = layer_index * expert_count + expert + 1ULL;
            const unsigned long long set =
                ((key * 11400714819323198485ULL) >> 32ULL) % (cache_slots / 4ULL);
            unsigned long long hit = cache_slots;
            unsigned long long victim = cache_slots;
            unsigned long long oldest = ~0ULL;
            for (unsigned long long way = 0; way < 4; ++way) {
                const unsigned long long index = set * 4ULL + way;
                const unsigned long long tag = metadata[4ULL + index * 2ULL];
                const unsigned long long stamp = metadata[5ULL + index * 2ULL];
                if (tag == key) hit = index;
                if (stamp != epoch && stamp < oldest) {
                    victim = index;
                    oldest = stamp;
                }
            }
            if (hit < cache_slots) {
                destination = cache_base + hit * blob_bytes;
                metadata[5ULL + hit * 2ULL] = epoch;
                ++metadata[1];
            } else {
                ++metadata[2];
                if (victim < cache_slots) {
                    destination = cache_base + victim * blob_bytes;
                    copy_plan[top_k * 2ULL + slot * 2ULL] = metadata[4ULL + victim * 2ULL];
                    copy_plan[top_k * 2ULL + slot * 2ULL + 1ULL] = metadata[5ULL + victim * 2ULL];
                    metadata[4ULL + victim * 2ULL] = key;
                    metadata[5ULL + victim * 2ULL] = epoch;
                } else {
                    destination = scratch_base + slot * blob_bytes;
                    ++metadata[3];
                }
                copy_plan[slot * 2ULL] = source;
                copy_plan[slot * 2ULL + 1ULL] = destination;
            }
        }
        staged_catalog[expert * 3ULL] = destination;
        staged_catalog[expert * 3ULL + 1ULL] = destination;
        staged_catalog[expert * 3ULL + 2ULL] = destination;
    }
}

// One lane per way avoids a serial scan of larger associative sets. Selection
// order and same-call eviction protection match the serial four-way oracle.
extern "C" __global__ void lokai_cuda_selected_expert_cache_plan_warp(
    const unsigned long long* catalog,
    const unsigned long long* selected,
    unsigned long long* staged_catalog,
    unsigned long long* metadata,
    unsigned long long* copy_plan,
    unsigned long long scratch_base,
    unsigned long long cache_base,
    unsigned long long cache_slots,
    unsigned long long resident_base,
    unsigned long long resident_bytes,
    unsigned long long blob_bytes,
    unsigned long long expert_count,
    unsigned long long top_k,
    unsigned long long layer_index,
    unsigned long long ways
) {
    if (blockIdx.x != 0 || blockDim.x != 32 || ways == 0 || ways > 32 ||
        cache_slots == 0 || cache_slots % ways != 0) return;
    const unsigned int lane = threadIdx.x;
    unsigned long long epoch = lane == 0 ? ++metadata[0] : 0;
    epoch = __shfl_sync(0xFFFFFFFFU, epoch, 0);
    if (epoch == 0) {
        for (unsigned long long i = lane; i < cache_slots * 2; i += 32)
            metadata[4 + i] = 0;
        __syncwarp();
        epoch = 1;
        if (lane == 0) metadata[0] = epoch;
    }
    for (unsigned long long slot = 0; slot < top_k; ++slot) {
        if (lane == 0) {
            copy_plan[slot * 2] = 0;
            copy_plan[slot * 2 + 1] = 0;
            copy_plan[top_k * 2 + slot * 2] = 0;
            copy_plan[top_k * 2 + slot * 2 + 1] = 0;
        }
        const unsigned long long expert = selected[slot];
        if (expert >= expert_count) continue;
        const unsigned long long source = catalog[expert * 3];
        unsigned long long destination = source;
        const bool resident = source >= resident_base &&
            source - resident_base <= resident_bytes &&
            blob_bytes <= resident_bytes - (source - resident_base);
        if (!resident && source != 0) {
            const unsigned long long key = layer_index * expert_count + expert + 1;
            const unsigned long long set =
                ((key * 11400714819323198485ULL) >> 32) % (cache_slots / ways);
            const unsigned long long index = set * ways + lane;
            const unsigned long long tag = lane < ways ? metadata[4 + index * 2] : 0;
            const unsigned long long stamp = lane < ways ? metadata[5 + index * 2] : ~0ULL;
            const unsigned int hits = __ballot_sync(0xFFFFFFFFU, lane < ways && tag == key);
            if (hits) {
                const unsigned long long hit = set * ways + (__ffs(hits) - 1);
                destination = cache_base + hit * blob_bytes;
                if (lane == 0) {
                    metadata[5 + hit * 2] = epoch;
                    ++metadata[1];
                }
            } else {
                const bool eligible = lane < ways && stamp != epoch;
                unsigned long long oldest = eligible ? stamp : ~0ULL;
#pragma unroll
                for (unsigned int offset = 16; offset > 0; offset >>= 1) {
                    const unsigned long long other = __shfl_xor_sync(0xFFFFFFFFU, oldest, offset);
                    oldest = oldest < other ? oldest : other;
                }
                const unsigned int victims = __ballot_sync(0xFFFFFFFFU,
                    eligible && stamp == oldest);
                const unsigned long long victim = set * ways + (__ffs(victims) - 1);
                destination = victims ? cache_base + victim * blob_bytes
                                      : scratch_base + slot * blob_bytes;
                unsigned long long previous_tag = 0, previous_stamp = 0;
                if (victims) {
                    previous_tag = __shfl_sync(0xFFFFFFFFU, tag, __ffs(victims) - 1);
                    previous_stamp = __shfl_sync(0xFFFFFFFFU, stamp, __ffs(victims) - 1);
                }
                if (lane == 0) {
                    ++metadata[2];
                    if (victims) {
                        copy_plan[top_k * 2 + slot * 2] = previous_tag;
                        copy_plan[top_k * 2 + slot * 2 + 1] = previous_stamp;
                        metadata[4 + victim * 2] = key;
                        metadata[5 + victim * 2] = epoch;
                    } else {
                        ++metadata[3];
                    }
                    copy_plan[slot * 2] = source;
                    copy_plan[slot * 2 + 1] = destination;
                }
            }
        }
        if (lane == 0) {
            staged_catalog[expert * 3] = destination;
            staged_catalog[expert * 3 + 1] = destination;
            staged_catalog[expert * 3 + 2] = destination;
        }
        __syncwarp();
    }
}

extern "C" __global__ void lokai_cuda_selected_expert_cache_copy(
    const unsigned long long* copy_plan,
    unsigned long long blob_bytes,
    unsigned long long top_k
) {
    const unsigned long long slot = blockIdx.z;
    if (slot >= top_k) return;
    const unsigned long long source = copy_plan[slot * 2ULL];
    if (source == 0ULL) return;
    const unsigned long long destination = copy_plan[slot * 2ULL + 1ULL];
    for (unsigned long long offset =
             ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 16ULL;
         offset < blob_bytes;
         offset += (unsigned long long)gridDim.x * blockDim.x * 16ULL) {
        *(uint4*)(destination + offset) = *(const uint4*)(source + offset);
    }
}

// Stage routed cold blobs contiguously once instead of letting every projection
// tile issue small PCIe reads. Resident blobs keep their original addresses.
// The following kernels on this stream consume only the selected catalog entries.
extern "C" __global__ void lokai_cuda_q2_native_selected_cold_stage_qwen4exp(
    const unsigned long long* __restrict__ catalog,
    const unsigned long long* __restrict__ selected,
    unsigned char* __restrict__ scratch,
    unsigned long long* __restrict__ staged_catalog,
    unsigned long long resident_base,
    unsigned long long resident_bytes,
    unsigned long long blob_bytes,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    const unsigned long long slot = blockIdx.z;
    if (slot >= top_k) return;
    const unsigned long long expert = selected[slot];
    if (expert >= expert_count) return;
    const unsigned long long source = catalog[expert * 3ULL];
    const bool resident = source >= resident_base &&
        source - resident_base <= resident_bytes &&
        blob_bytes <= resident_bytes - (source - resident_base);
    unsigned char* destination = scratch + slot * blob_bytes;
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        const unsigned long long pointer = (resident || source == 0ULL)
            ? source : (unsigned long long)destination;
        staged_catalog[expert * 3ULL] = pointer;
        staged_catalog[expert * 3ULL + 1ULL] = pointer;
        staged_catalog[expert * 3ULL + 2ULL] = pointer;
    }
    if (resident || source == 0ULL) return;
    for (unsigned long long offset =
             ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 16ULL;
         offset < blob_bytes;
         offset += (unsigned long long)gridDim.x * blockDim.x * 16ULL) {
        *(uint4*)(destination + offset) = *(const uint4*)(source + offset);
    }
}

extern "C" __global__ void lokai_cuda_q2_native_blob_selected_pb1_gate_up_linear_staged_qwen4exp(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    __shared__ __align__(16) unsigned char staged_activations[
        LOKAI_Q2_NATIVE_GU_BLOCKS * LOKAI_Q2_NATIVE_AB];
    __shared__ float hidden[64];
    const unsigned int subwarp = threadIdx.x >> 4U;
    const unsigned int lane = threadIdx.x & 15U;
    const unsigned int rows_per_block = blockDim.x >> 4U;
    const unsigned int row = blockIdx.x * rows_per_block + subwarp;
    const unsigned long long slot = (unsigned long long)blockIdx.z;
    if (native_expert_catalog == 0 || selected_experts == 0 || activations == 0 ||
        hidden_q8 == 0 || slot >= top_k || row >= 640U) return;
    const unsigned long long expert = selected_experts[slot];
    if (expert >= expert_count) return;
    const unsigned char* blob =
        (const unsigned char*)native_expert_catalog[expert * 3ULL];
    if (blob == 0) return;
    for (unsigned int offset = threadIdx.x * 16U;
         offset < LOKAI_Q2_NATIVE_GU_BLOCKS * LOKAI_Q2_NATIVE_AB;
         offset += blockDim.x * 16U) {
        *(uint4*)(staged_activations + offset) =
            *(const uint4*)(activations + offset);
    }
    __syncthreads();
    const unsigned int gate_row = row * 2U;
    const unsigned int up_row = gate_row + 1U;
    const unsigned char* gate_codes =
        blob + gate_row * LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES;
    const unsigned char* up_codes =
        blob + up_row * LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES;
    const unsigned short* all_scales = (const unsigned short*)(
        blob + LOKAI_Q2_NATIVE_GU_SCALES_OFFSET);
    const unsigned short* gate_scales =
        all_scales + gate_row * LOKAI_Q2_NATIVE_GU_BLOCKS;
    const unsigned short* up_scales =
        all_scales + up_row * LOKAI_Q2_NATIVE_GU_BLOCKS;
    float gate = 0.0f;
    float up = 0.0f;
    for (unsigned int block = lane; block < LOKAI_Q2_NATIVE_GU_BLOCKS; block += 16U) {
        gate = lokai_q2_native_linear_block_dot(
            gate_codes, gate_scales, staged_activations, block, gate);
        up = lokai_q2_native_linear_block_dot(
            up_codes, up_scales, staged_activations, block, up);
    }
#pragma unroll
    for (unsigned int offset = 8U; offset > 0U; offset >>= 1U) {
        gate += __shfl_xor_sync(0xFFFFFFFFU, gate, offset);
        up += __shfl_xor_sync(0xFFFFFFFFU, up, offset);
    }
    if (lane == 0U) hidden[subwarp] = (gate / (1.0f + expf(-gate))) * up;
    __syncthreads();
    if (threadIdx.x < rows_per_block) {
        const float value = hidden[threadIdx.x];
        float maximum = fabsf(value);
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, offset));
        }
        const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
        const int quantized = __float2int_rn(value * inverse);
        int sum = quantized;
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
        }
        const unsigned int output_row = blockIdx.x * rows_per_block + threadIdx.x;
        const unsigned int hidden_block = output_row >> 6U;
        const unsigned int hidden_half = (output_row >> 5U) & 1U;
        const unsigned int hidden_lane = threadIdx.x & 31U;
        unsigned char* output = hidden_q8 +
            slot * (LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB) +
            hidden_block * LOKAI_Q2_NATIVE_AB;
        output[hidden_half * 32U + hidden_lane] =
            (unsigned char)(signed char)quantized;
        if (hidden_lane == 0U) {
            float* metadata = (float*)(output + 64U);
            metadata[hidden_half * 2U] = maximum / 127.0f;
            metadata[hidden_half * 2U + 1U] =
                -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum);
        }
    }
}

extern "C" __global__ void lokai_cuda_q2_native_blob_selected_pb1_down_linear_qwen4exp(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    const unsigned int subwarp = threadIdx.x >> 4U;
    const unsigned int lane = threadIdx.x & 15U;
    const unsigned int row = blockIdx.x * 16U + subwarp;
    const unsigned long long slot = (unsigned long long)blockIdx.z;
    if (native_expert_catalog == 0 || selected_experts == 0 || hidden_q8 == 0 ||
        output == 0 || slot >= top_k || row >= LOKAI_Q2_NATIVE_INPUT_COLS) return;
    const unsigned long long expert = selected_experts[slot];
    if (expert >= expert_count) return;
    const unsigned char* blob =
        (const unsigned char*)native_expert_catalog[expert * 3ULL];
    if (blob == 0) {
        if (lane == 0U) {
            output[slot * LOKAI_Q2_NATIVE_INPUT_COLS + row] = 0.0f;
        }
        return;
    }
    const unsigned char* codes = blob + LOKAI_Q2_NATIVE_GU_CODES_BYTES +
        row * LOKAI_Q2_NATIVE_D_CODE_ROW_BYTES;
    const unsigned short* scales = (const unsigned short*)(
        blob + LOKAI_Q2_NATIVE_D_SCALES_OFFSET) + row * LOKAI_Q2_NATIVE_D_BLOCKS;
    const unsigned char* activation = hidden_q8 +
        slot * (LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB);
    float sum = 0.0f;
    for (unsigned int block = lane; block < LOKAI_Q2_NATIVE_D_BLOCKS; block += 16U) {
        sum = lokai_q2_native_linear_block_dot(
            codes, scales, activation, block, sum);
    }
#pragma unroll
    for (unsigned int offset = 8U; offset > 0U; offset >>= 1U) {
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        output[slot * LOKAI_Q2_NATIVE_INPUT_COLS + row] = sum;
    }
}

extern "C" __global__ void lokai_cuda_q2_native_blob_selected_pb1_down_linear_staged_qwen4exp(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    __shared__ __align__(16) unsigned char staged_hidden[
        LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB];
    const unsigned int subwarp = threadIdx.x >> 4U;
    const unsigned int lane = threadIdx.x & 15U;
    const unsigned int rows_per_block = blockDim.x >> 4U;
    const unsigned int row = blockIdx.x * rows_per_block + subwarp;
    const unsigned long long slot = (unsigned long long)blockIdx.z;
    if (native_expert_catalog == 0 || selected_experts == 0 || hidden_q8 == 0 ||
        output == 0 || slot >= top_k || row >= LOKAI_Q2_NATIVE_INPUT_COLS) return;
    const unsigned long long expert = selected_experts[slot];
    if (expert >= expert_count) return;
    const unsigned char* blob =
        (const unsigned char*)native_expert_catalog[expert * 3ULL];
    if (blob == 0) {
        if (lane == 0U) {
            output[slot * LOKAI_Q2_NATIVE_INPUT_COLS + row] = 0.0f;
        }
        return;
    }
    const unsigned char* source_hidden = hidden_q8 +
        slot * (LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB);
    for (unsigned int offset = threadIdx.x * 16U;
         offset < LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB;
         offset += blockDim.x * 16U) {
        *(uint4*)(staged_hidden + offset) = *(const uint4*)(source_hidden + offset);
    }
    __syncthreads();
    const unsigned char* codes = blob + LOKAI_Q2_NATIVE_GU_CODES_BYTES +
        row * LOKAI_Q2_NATIVE_D_CODE_ROW_BYTES;
    const unsigned short* scales = (const unsigned short*)(
        blob + LOKAI_Q2_NATIVE_D_SCALES_OFFSET) + row * LOKAI_Q2_NATIVE_D_BLOCKS;
    float sum = 0.0f;
    for (unsigned int block = lane; block < LOKAI_Q2_NATIVE_D_BLOCKS; block += 16U) {
        sum = lokai_q2_native_linear_block_dot(
            codes, scales, staged_hidden, block, sum);
    }
#pragma unroll
    for (unsigned int offset = 8U; offset > 0U; offset >>= 1U) {
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        output[slot * LOKAI_Q2_NATIVE_INPUT_COLS + row] = sum;
    }
}

extern "C" __global__ void lokai_cuda_q2_native_blob_selected_pb1_down_linear_sub8_qwen4exp(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    const unsigned int subwarp = threadIdx.x >> 3U;
    const unsigned int lane = threadIdx.x & 7U;
    const unsigned int row = blockIdx.x * 32U + subwarp;
    const unsigned long long slot = (unsigned long long)blockIdx.z;
    if (native_expert_catalog == 0 || selected_experts == 0 || hidden_q8 == 0 ||
        output == 0 || slot >= top_k || row >= LOKAI_Q2_NATIVE_INPUT_COLS) return;
    const unsigned long long expert = selected_experts[slot];
    if (expert >= expert_count) return;
    const unsigned char* blob =
        (const unsigned char*)native_expert_catalog[expert * 3ULL];
    if (blob == 0) return;
    const unsigned char* codes = blob + LOKAI_Q2_NATIVE_GU_CODES_BYTES +
        row * LOKAI_Q2_NATIVE_D_CODE_ROW_BYTES;
    const unsigned short* scales = (const unsigned short*)(
        blob + LOKAI_Q2_NATIVE_D_SCALES_OFFSET) + row * LOKAI_Q2_NATIVE_D_BLOCKS;
    const unsigned char* activation = hidden_q8 +
        slot * (LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB);
    float sum = lokai_q2_native_linear_block_dot(
        codes, scales, activation, lane, 0.0f);
    if (lane < 2U) {
        const float tail = lokai_q2_native_linear_block_dot(
            codes, scales, activation, lane + 8U, 0.0f);
        sum = __fadd_rn(sum, tail);
    }
#pragma unroll
    for (unsigned int offset = 4U; offset > 0U; offset >>= 1U) {
        sum = __fadd_rn(
            sum,
            __shfl_xor_sync(0xFFFFFFFFU, sum, offset, 8));
    }
    if (lane == 0U) {
        output[slot * LOKAI_Q2_NATIVE_INPUT_COLS + row] = sum;
    }
}

extern "C" __global__ void lokai_cuda_q2_native_import_q8_rows_qwen4exp(
    const signed char* __restrict__ q8_rows,
    const float* __restrict__ q8_scales,
    unsigned char* __restrict__ output,
    unsigned long long row_count,
    unsigned long long row_values
) {
    const unsigned long long warp =
        (unsigned long long)blockIdx.x * ((unsigned long long)blockDim.x >> 5U) +
        ((unsigned long long)threadIdx.x >> 5U);
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long blocks_per_row = row_values >> 6U;
    const unsigned long long block_count = row_count * blocks_per_row;
    if (warp >= block_count || q8_rows == 0 || q8_scales == 0 || output == 0 ||
        (row_values & 63ULL) != 0ULL) return;
    const unsigned long long row = warp / blocks_per_row;
    const unsigned long long block_in_row = warp % blocks_per_row;
    const unsigned long long value_base = row * row_values + block_in_row * 64ULL;
    const int q0 = (int)q8_rows[value_base + (unsigned long long)lane];
    const int q1 = (int)q8_rows[value_base + 32ULL + (unsigned long long)lane];
    int sum0 = q0;
    int sum1 = q1;
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum0 += __shfl_xor_sync(0xFFFFFFFFU, sum0, offset);
        sum1 += __shfl_xor_sync(0xFFFFFFFFU, sum1, offset);
    }
    unsigned char* destination = output + warp * LOKAI_Q2_NATIVE_AB;
    destination[lokai_q2_native_perm32(lane)] = (unsigned char)(signed char)q0;
    destination[32U + lokai_q2_native_perm32(lane)] = (unsigned char)(signed char)q1;
    if (lane == 0U) {
        const unsigned long long scale_base =
            row * (row_values >> 5U) + block_in_row * 2ULL;
        float* metadata = (float*)(destination + 64U);
        metadata[0] = q8_scales[scale_base];
        metadata[1] = -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum0);
        metadata[2] = q8_scales[scale_base + 1ULL];
        metadata[3] = -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum1);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void lokai_q2_native_cp16(void* destination, const void* source) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n" ::
        "r"((unsigned int)__cvta_generic_to_shared(destination)), "l"(source));
}

__device__ __forceinline__ void lokai_q2_native_cp4(void* destination, const void* source) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n" ::
        "r"((unsigned int)__cvta_generic_to_shared(destination)), "l"(source));
}

__device__ __forceinline__ void lokai_q2_native_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int Pending>
__device__ __forceinline__ void lokai_q2_native_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending));
}

__device__ __forceinline__ void lokai_q2_native_mma_s8(
    int (&result)[4],
    const unsigned int (&weight)[4],
    unsigned int activation0,
    unsigned int activation1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(result[0]), "=r"(result[1]), "=r"(result[2]), "=r"(result[3])
        : "r"(weight[0]), "r"(weight[1]), "r"(weight[2]), "r"(weight[3]),
          "r"(activation0), "r"(activation1), "r"(0));
}

#endif

__device__ __forceinline__ void lokai_q2_native_copy_canonical_codes(
    unsigned char* destination,
    const unsigned char* q2_block
) {
    const unsigned short* source = (const unsigned short*)(q2_block + 2U);
    unsigned short* output = (unsigned short*)destination;
#pragma unroll
    for (unsigned int item = 0U; item < 8U; ++item) output[item] = source[item];
}

template <bool GateUp, bool InterleavedCatalog = false>
__device__ __forceinline__ const unsigned char* lokai_q2_native_canonical_block(
    const unsigned long long* gate_weight_addresses,
    const unsigned long long* up_weight_addresses,
    const unsigned long long* down_weight_addresses,
    unsigned long long expert,
    unsigned int interleaved_row,
    unsigned int weight_block
) {
    const unsigned char* projection;
    unsigned int source_row;
    if (GateUp) {
        const bool up = (interleaved_row & 1U) != 0U;
        projection = InterleavedCatalog
            ? (const unsigned char*)gate_weight_addresses[expert * 3ULL + (up ? 1ULL : 0ULL)]
            : (const unsigned char*)(up
                ? up_weight_addresses[expert]
                : gate_weight_addresses[expert]);
        source_row = interleaved_row >> 1U;
    } else {
        projection = InterleavedCatalog
            ? (const unsigned char*)gate_weight_addresses[expert * 3ULL + 2ULL]
            : (const unsigned char*)down_weight_addresses[expert];
        source_row = interleaved_row;
    }
    return projection +
        ((unsigned long long)source_row * (GateUp
            ? LOKAI_Q2_NATIVE_GU_BLOCKS
            : LOKAI_Q2_NATIVE_D_BLOCKS) + weight_block) * 18ULL;
}

extern "C" __global__ void lokai_cuda_qwen4exp_device_group_reset(
    unsigned long long* __restrict__ counts,
    unsigned long long* __restrict__ offsets,
    unsigned long long* __restrict__ fill,
    unsigned long long* __restrict__ tiles,
    unsigned long long* __restrict__ missing_count,
    unsigned long long expert_count,
    unsigned long long maximum_tiles
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < expert_count) {
        counts[index] = 0ULL;
        fill[index] = 0ULL;
    }
    if (index <= expert_count) offsets[index] = 0ULL;
    if (index < maximum_tiles) {
        tiles[index * 2ULL] = ~0ULL;
        tiles[index * 2ULL + 1ULL] = 0ULL;
    }
    if (index == 0ULL) *missing_count = 0ULL;
}

extern "C" __global__ void lokai_cuda_qwen4exp_device_group_count(
    const long long* __restrict__ selected_experts,
    unsigned long long* __restrict__ counts,
    unsigned long long task_count,
    unsigned long long expert_count
) {
    __shared__ unsigned int histogram[1024];
    for (unsigned long long expert = threadIdx.x;
         expert < expert_count;
         expert += blockDim.x) {
        histogram[expert] = 0U;
    }
    __syncthreads();
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < task_count) {
        long long expert = selected_experts[index];
        if (expert >= 0LL && (unsigned long long)expert < expert_count) {
            atomicAdd(&histogram[(unsigned long long)expert], 1U);
        }
    }
    __syncthreads();
    for (unsigned long long expert = threadIdx.x;
         expert < expert_count;
         expert += blockDim.x) {
        const unsigned int local = histogram[expert];
        if (local != 0U) atomicAdd(&counts[expert], (unsigned long long)local);
    }
}

__device__ __forceinline__ unsigned long long lokai_qwen4exp_block_exclusive_sum(
    unsigned long long value,
    unsigned long long* total,
    unsigned long long* warp_sums
) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned int warp_count = (blockDim.x + 31U) >> 5U;
    unsigned long long inclusive = value;
#pragma unroll
    for (unsigned int offset = 1U; offset < 32U; offset <<= 1U) {
        const unsigned long long prior = __shfl_up_sync(0xFFFFFFFFU, inclusive, offset);
        if (lane >= offset) inclusive += prior;
    }
    if (lane == 31U) warp_sums[warp] = inclusive;
    __syncthreads();
    if (warp == 0U) {
        unsigned long long warp_inclusive = lane < warp_count ? warp_sums[lane] : 0ULL;
#pragma unroll
        for (unsigned int offset = 1U; offset < 32U; offset <<= 1U) {
            const unsigned long long prior =
                __shfl_up_sync(0xFFFFFFFFU, warp_inclusive, offset);
            if (lane >= offset) warp_inclusive += prior;
        }
        if (lane < warp_count) warp_sums[lane] = warp_inclusive;
    }
    __syncthreads();
    const unsigned long long exclusive = inclusive - value +
        (warp == 0U ? 0ULL : warp_sums[warp - 1U]);
    if (threadIdx.x == 0U) *total = warp_sums[warp_count - 1U];
    __syncthreads();
    return exclusive;
}

// Flash Next has one thread per expert. Both row and tile offsets remain on the
// device, but no longer serialize the layer through a 512-iteration scalar loop.
extern "C" __global__ void lokai_cuda_qwen4exp_device_group_scan(
    const unsigned long long* __restrict__ expert_catalog,
    const unsigned long long* __restrict__ counts,
    unsigned long long* __restrict__ offsets,
    unsigned long long* __restrict__ fill,
    unsigned long long* __restrict__ tiles,
    unsigned long long* __restrict__ missing_count,
    unsigned long long expert_count,
    unsigned long long maximum_tiles
) {
    if (blockIdx.x != 0U) return;
    __shared__ unsigned long long warp_sums[32];
    __shared__ unsigned long long row_total;
    __shared__ unsigned long long tile_total;
    const unsigned long long expert = threadIdx.x;
    const unsigned long long count = expert < expert_count ? counts[expert] : 0ULL;
    const unsigned long long tile_count =
        (count + LOKAI_Q2_NATIVE_TILE_ROWS - 1ULL) / LOKAI_Q2_NATIVE_TILE_ROWS;
    const unsigned long long row_offset =
        lokai_qwen4exp_block_exclusive_sum(count, &row_total, warp_sums);
    const unsigned long long tile_offset =
        lokai_qwen4exp_block_exclusive_sum(tile_count, &tile_total, warp_sums);
    if (expert < expert_count) {
        offsets[expert] = row_offset;
        fill[expert] = row_offset;
        if (count != 0ULL) {
            const unsigned long long pointer_base = expert * 3ULL;
            if (expert_catalog[pointer_base] == 0ULL ||
                expert_catalog[pointer_base + 1ULL] == 0ULL ||
                expert_catalog[pointer_base + 2ULL] == 0ULL) {
                atomicAdd(missing_count, 1ULL);
            }
            for (unsigned long long tile = 0ULL; tile < tile_count; ++tile) {
                const unsigned long long destination = tile_offset + tile;
                if (destination < maximum_tiles) {
                    tiles[destination * 2ULL] = expert;
                    tiles[destination * 2ULL + 1ULL] =
                        row_offset + tile * LOKAI_Q2_NATIVE_TILE_ROWS;
                }
            }
        }
    }
    if (threadIdx.x == 0U) {
        offsets[expert_count] = row_total;
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_device_group_place(
    const long long* __restrict__ selected_experts,
    unsigned long long* __restrict__ fill,
    unsigned long long* __restrict__ row_major_to_grouped,
    unsigned long long* __restrict__ grouped_source_rows,
    unsigned long long task_count,
    unsigned long long top_k,
    unsigned long long expert_count
) {
    const unsigned long long global_thread =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long expert = global_thread >> 5U;
    if (expert >= expert_count) return;

    // Atomic placement made each expert's row order depend on block scheduling.
    // Keep grouping on-device, but let one warp own each expert's segment so
    // identical row-major routes always produce identical grouped metadata.
    unsigned long long grouped = fill[expert];
    for (unsigned long long base = 0ULL; base < task_count; base += 32ULL) {
        const unsigned long long index = base + (unsigned long long)lane;
        const bool selected = index < task_count &&
            selected_experts[index] == (long long)expert;
        const unsigned int selected_mask = __ballot_sync(0xFFFFFFFFU, selected);
        const unsigned int lower_lanes = lane == 0U ? 0U : ((1U << lane) - 1U);
        if (selected) {
            const unsigned long long destination = grouped +
                (unsigned long long)__popc(selected_mask & lower_lanes);
            row_major_to_grouped[index] = destination;
            grouped_source_rows[destination] = index / top_k;
        }
        grouped += (unsigned long long)__popc(selected_mask);
    }
}

// Diagnostic control for the prior placement contract. This deliberately
// preserves the atomic row assignment so the deterministic warp-owned route
// can be checked against the last coherent native-Q2 execution without
// changing any downstream expert kernels or graph topology.
extern "C" __global__ void lokai_cuda_qwen4exp_device_group_place_atomic(
    const long long* __restrict__ selected_experts,
    unsigned long long* __restrict__ fill,
    unsigned long long* __restrict__ row_major_to_grouped,
    unsigned long long* __restrict__ grouped_source_rows,
    unsigned long long task_count,
    unsigned long long top_k,
    unsigned long long expert_count
) {
    const unsigned long long index =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= task_count) return;
    const long long selected = selected_experts[index];
    if (selected < 0LL || (unsigned long long)selected >= expert_count) return;
    const unsigned long long destination =
        atomicAdd(fill + (unsigned long long)selected, 1ULL);
    row_major_to_grouped[index] = destination;
    grouped_source_rows[destination] = index / top_k;
}

template <bool GateUp, bool DirectCanonical = false, bool DeviceGrouped = false,
          bool Persistent = false, bool NativeCatalog = false,
          bool PlanarNativeCatalog = false, bool DirectSelectedPb1 = false,
          bool SegmentedPb1 = false>
__device__ __forceinline__ void lokai_q2_native_expert_body(
    const unsigned char* __restrict__ native_blobs,
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const unsigned long long* __restrict__ down_weight_addresses,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned long long* __restrict__ task_row_indices,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    float* __restrict__ down_output,
    unsigned long long expert_count,
    unsigned long long active_expert_count,
    unsigned long long task_count,
    unsigned long long token_count,
    unsigned char* shared
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned int weight_blocks = GateUp
        ? LOKAI_Q2_NATIVE_GU_BLOCKS
        : LOKAI_Q2_NATIVE_D_BLOCKS;
    constexpr unsigned int feature_blocks = GateUp
        ? (SegmentedPb1 ? 10U : 5U)
        : 10U;
    constexpr unsigned int staged_weight_rows = SegmentedPb1
        ? 128U
        : LOKAI_Q2_NATIVE_WROWS;
    constexpr unsigned int staged_tile_rows = SegmentedPb1
        ? 8U
        : LOKAI_Q2_NATIVE_TILE_ROWS;
    constexpr unsigned int code_row_bytes = GateUp
        ? LOKAI_Q2_NATIVE_GU_CODE_ROW_BYTES
        : LOKAI_Q2_NATIVE_D_CODE_ROW_BYTES;
    constexpr unsigned long long codes_offset = GateUp
        ? 0ULL
        : LOKAI_Q2_NATIVE_GU_CODES_BYTES;
    constexpr unsigned long long scales_offset = GateUp
        ? LOKAI_Q2_NATIVE_GU_SCALES_OFFSET
        : LOKAI_Q2_NATIVE_D_SCALES_OFFSET;
    constexpr unsigned int activation_row_bytes = weight_blocks * LOKAI_Q2_NATIVE_AB;
    constexpr unsigned int stage_bytes =
        staged_weight_rows * 16U + staged_tile_rows * LOKAI_Q2_NATIVE_AB;
    const bool weights_missing = DirectCanonical
        ? (gate_weight_addresses == 0 || up_weight_addresses == 0 ||
            down_weight_addresses == 0)
        : native_blobs == 0;
    if (weights_missing || active_expert_indices == 0 || activations == 0 ||
        (!DirectSelectedPb1 && expert_task_offsets == 0) ||
        (GateUp && !DirectSelectedPb1 && task_row_indices == 0)) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31U;
    const unsigned int warp = tid >> 5U;
    const unsigned int weight_warp = SegmentedPb1 ? warp : (warp & 3U);
    const unsigned int tile_row_base = SegmentedPb1 ? 0U : 16U * (warp >> 2U);
    const unsigned int group = lane >> 2U;
    const unsigned int thread_in_group = lane & 3U;
    unsigned int row_a[4];
    unsigned int row_b[4];
#pragma unroll
    for (unsigned int item = 0U; item < 4U; ++item) {
        if (GateUp) {
            row_a[item] = 2U * (32U * weight_warp + 8U * item + group);
            row_b[item] = row_a[item] + 1U;
        } else {
            row_a[item] = 64U * weight_warp + 16U * item + group;
            row_b[item] = row_a[item] + 8U;
        }
    }
    unsigned short* weight_scales = (unsigned short*)shared;
    unsigned char* stages = shared + staged_weight_rows * weight_blocks * 2U;
    int* source_rows = (int*)(stages + LOKAI_Q2_NATIVE_STAGES * stage_bytes);
    const unsigned long long work_items = Persistent
        ? active_expert_count * (unsigned long long)feature_blocks
        : 1ULL;
    const unsigned long long work_stride = Persistent
        ? (unsigned long long)gridDim.x
        : 1ULL;
    for (unsigned long long work_item = Persistent ? (unsigned long long)blockIdx.x : 0ULL;
         work_item < work_items;
         work_item += work_stride) {
        const unsigned long long active_slot = Persistent
            ? work_item / (unsigned long long)feature_blocks
            : (unsigned long long)blockIdx.z;
        const unsigned int feature_block = Persistent
            ? (unsigned int)(work_item % (unsigned long long)feature_blocks)
            : blockIdx.x;
        if (active_slot >= active_expert_count || feature_block >= feature_blocks) continue;
        const unsigned long long expert = DeviceGrouped
            ? active_expert_indices[active_slot * 2ULL]
            : active_expert_indices[active_slot];
        if (expert >= expert_count) continue;
        const unsigned long long native_catalog_pointer = NativeCatalog
            ? ((const unsigned long long*)native_blobs)[
                PlanarNativeCatalog ? expert : expert * 3ULL]
            : 0ULL;
        if (NativeCatalog && native_catalog_pointer == 0ULL) continue;
        if (DirectCanonical && DeviceGrouped) {
            const unsigned long long pointer_base = expert * 3ULL;
            if (gate_weight_addresses[pointer_base] == 0ULL ||
                gate_weight_addresses[pointer_base + 1ULL] == 0ULL ||
                gate_weight_addresses[pointer_base + 2ULL] == 0ULL) continue;
        }
        const unsigned long long task_begin = DirectSelectedPb1
            ? active_slot
            : expert_task_offsets[expert];
        const unsigned long long task_end = DirectSelectedPb1
            ? active_slot + 1ULL
            : expert_task_offsets[expert + 1ULL];
        const unsigned long long row0 = DirectSelectedPb1
            ? active_slot
            : (DeviceGrouped
                ? active_expert_indices[active_slot * 2ULL + 1ULL]
                : task_begin + (unsigned long long)blockIdx.y * LOKAI_Q2_NATIVE_TILE_ROWS);
        if (row0 >= task_end || task_end > task_count) continue;
        const unsigned int row_count = (unsigned int)min(
            (unsigned long long)staged_tile_rows, task_end - row0);
        const unsigned char* blob = DirectCanonical
            ? 0
            : (NativeCatalog
                ? (const unsigned char*)native_catalog_pointer
                : native_blobs + active_slot * LOKAI_Q2_NATIVE_BLOB_BYTES);
        const unsigned int row_base = feature_block * staged_weight_rows;
        // A persistent block reuses the same shared staging region across work
        // items. Drain copies from the previous item before any thread writes
        // the next expert's scales, rows, or pipeline stages.
        lokai_q2_native_cp_wait<0U>();
        __syncthreads();
        if (tid < staged_tile_rows) {
            const unsigned long long grouped_row = row0 +
                (unsigned long long)min(tid, row_count - 1U);
            unsigned long long source_row = grouped_row;
            if (GateUp) {
                source_row = DirectSelectedPb1 ? 0ULL : task_row_indices[grouped_row];
                if (source_row >= token_count) source_row = 0ULL;
            }
            source_rows[tid] = (int)source_row;
        }
        if (DirectCanonical) {
            for (unsigned int item = tid; item < staged_weight_rows * weight_blocks;
                 item += SegmentedPb1 ? blockDim.x : LOKAI_Q2_NATIVE_THREADS) {
                const unsigned int row = item / weight_blocks;
                const unsigned int weight_block = item % weight_blocks;
                const unsigned char* source =
                    lokai_q2_native_canonical_block<GateUp, DeviceGrouped>(
                    gate_weight_addresses, up_weight_addresses, down_weight_addresses,
                    expert, row_base + row, weight_block);
                weight_scales[item] = *(const unsigned short*)source;
            }
        } else {
            for (unsigned int item = tid; item < staged_weight_rows * 5U;
                 item += SegmentedPb1 ? blockDim.x : LOKAI_Q2_NATIVE_THREADS) {
                const unsigned int row = item / 5U;
                const unsigned int quarter = item % 5U;
                if (GateUp) {
                    lokai_q2_native_cp16(
                        shared + row * 80U + quarter * 16U,
                        blob + scales_offset +
                            (unsigned long long)(row_base + row) * 80ULL + quarter * 16ULL);
                } else {
                    lokai_q2_native_cp4(
                        shared + row * 20U + quarter * 4U,
                        blob + scales_offset +
                            (unsigned long long)(row_base + row) * 20ULL + quarter * 4ULL);
                }
            }
        }
        __syncthreads();

    // Prime two stages. Each stage contains 256 weight rows and 64 activation rows.
#pragma unroll
    for (unsigned int preload = 0U; preload < LOKAI_Q2_NATIVE_STAGES - 1U; ++preload) {
        unsigned char* stage = stages + preload * stage_bytes;
        for (unsigned int staged_row = tid; staged_row < staged_weight_rows;
             staged_row += blockDim.x) {
            if (DirectCanonical) {
                lokai_q2_native_copy_canonical_codes(
                    stage + staged_row * 16U,
                    lokai_q2_native_canonical_block<GateUp, DeviceGrouped>(
                        gate_weight_addresses, up_weight_addresses, down_weight_addresses,
                        expert, row_base + staged_row, preload));
            } else {
                lokai_q2_native_cp16(
                    stage + staged_row * 16U,
                    blob + codes_offset +
                        (unsigned long long)(row_base + staged_row) * code_row_bytes +
                        preload * 16ULL);
            }
        }
        if (SegmentedPb1) {
            for (unsigned int activation_item = tid;
                 activation_item < staged_tile_rows * 5U;
                 activation_item += blockDim.x) {
                const unsigned int row = activation_item / 5U;
                const unsigned int quarter = activation_item % 5U;
                lokai_q2_native_cp16(
                    stage + staged_weight_rows * 16U +
                        row * LOKAI_Q2_NATIVE_AB + quarter * 16U,
                    activations + (unsigned long long)source_rows[row] * activation_row_bytes +
                        preload * LOKAI_Q2_NATIVE_AB + quarter * 16ULL);
            }
        } else {
            const int activation_item =
                (int)tid - (int)(LOKAI_Q2_NATIVE_THREADS - LOKAI_Q2_NATIVE_TILE_ROWS * 5U);
            if (activation_item >= 0) {
                const unsigned int row = (unsigned int)activation_item / 5U;
                const unsigned int quarter = (unsigned int)activation_item % 5U;
                lokai_q2_native_cp16(
                    stage + LOKAI_Q2_NATIVE_WROWS * 16U +
                        row * LOKAI_Q2_NATIVE_AB + quarter * 16U,
                    activations + (unsigned long long)source_rows[row] * activation_row_bytes +
                        preload * LOKAI_Q2_NATIVE_AB + quarter * 16ULL);
            }
        }
        lokai_q2_native_cp_commit();
    }

    const bool tile0_active = tile_row_base < row_count;
    float accumulators[4][2][4];
#pragma unroll
    for (unsigned int item = 0U; item < 4U; ++item) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 2U; ++tile) {
#pragma unroll
            for (unsigned int value = 0U; value < 4U; ++value) {
                accumulators[item][tile][value] = 0.0f;
            }
        }
    }
    for (unsigned int weight_block = 0U; weight_block < weight_blocks; ++weight_block) {
        // Keep two newer groups in flight while consuming the current stage.
        // Four physical stages make this ownership exact without draining the
        // async pipeline at every K block.
        lokai_q2_native_cp_wait<LOKAI_Q2_NATIVE_STAGES - 2U>();
        __syncthreads();
        const unsigned int next_block = weight_block + LOKAI_Q2_NATIVE_STAGES - 1U;
        if (next_block < weight_blocks) {
            unsigned char* next_stage = stages + (next_block % LOKAI_Q2_NATIVE_STAGES) * stage_bytes;
            for (unsigned int staged_row = tid; staged_row < staged_weight_rows;
                 staged_row += blockDim.x) {
                if (DirectCanonical) {
                    lokai_q2_native_copy_canonical_codes(
                        next_stage + staged_row * 16U,
                        lokai_q2_native_canonical_block<GateUp, DeviceGrouped>(
                            gate_weight_addresses, up_weight_addresses, down_weight_addresses,
                            expert, row_base + staged_row, next_block));
                } else {
                    lokai_q2_native_cp16(
                        next_stage + staged_row * 16U,
                        blob + codes_offset +
                            (unsigned long long)(row_base + staged_row) * code_row_bytes +
                            next_block * 16ULL);
                }
            }
            if (SegmentedPb1) {
                for (unsigned int activation_item = tid;
                     activation_item < staged_tile_rows * 5U;
                     activation_item += blockDim.x) {
                    const unsigned int row = activation_item / 5U;
                    const unsigned int quarter = activation_item % 5U;
                    lokai_q2_native_cp16(
                        next_stage + staged_weight_rows * 16U +
                            row * LOKAI_Q2_NATIVE_AB + quarter * 16U,
                        activations + (unsigned long long)source_rows[row] * activation_row_bytes +
                            next_block * LOKAI_Q2_NATIVE_AB + quarter * 16ULL);
                }
            } else {
                const int activation_item =
                    (int)tid - (int)(LOKAI_Q2_NATIVE_THREADS - LOKAI_Q2_NATIVE_TILE_ROWS * 5U);
                if (activation_item >= 0) {
                    const unsigned int row = (unsigned int)activation_item / 5U;
                    const unsigned int quarter = (unsigned int)activation_item % 5U;
                    lokai_q2_native_cp16(
                        next_stage + LOKAI_Q2_NATIVE_WROWS * 16U +
                            row * LOKAI_Q2_NATIVE_AB + quarter * 16U,
                        activations + (unsigned long long)source_rows[row] * activation_row_bytes +
                            next_block * LOKAI_Q2_NATIVE_AB + quarter * 16ULL);
                }
            }
        }
        // Empty tail groups are intentional: they keep the pending-group depth
        // at three so wait_group 2 still retires the stage consumed below.
        lokai_q2_native_cp_commit();
        if (!tile0_active) continue;
        const unsigned char* stage =
            stages + (weight_block % LOKAI_Q2_NATIVE_STAGES) * stage_bytes;
        const unsigned char* staged_activations = stage + staged_weight_rows * 16U;
        uint2 activation_codes[2][2];
        float4 activation_scales[2][2];
#pragma unroll
        for (unsigned int tile = 0U; tile < 2U; ++tile) {
            if (tile == 1U && tile_row_base + 8U >= row_count) break;
            const unsigned char* row = staged_activations +
                (tile_row_base + 8U * tile + group) * LOKAI_Q2_NATIVE_AB + 8U * thread_in_group;
            activation_codes[tile][0] = *(const uint2*)row;
            activation_codes[tile][1] = *(const uint2*)(row + 32U);
            activation_scales[tile][0] = *(const float4*)(
                staged_activations +
                (tile_row_base + 8U * tile + 2U * thread_in_group) * LOKAI_Q2_NATIVE_AB + 64U);
            activation_scales[tile][1] = *(const float4*)(
                staged_activations +
                (tile_row_base + 8U * tile + 2U * thread_in_group + 1U) *
                    LOKAI_Q2_NATIVE_AB + 64U);
        }
#pragma unroll
        for (unsigned int item = 0U; item < 4U; ++item) {
            const uint4 codes_a = *(const uint4*)(stage + row_a[item] * 16U);
            const uint4 codes_b = *(const uint4*)(stage + row_b[item] * 16U);
            const float scale_a = lokai_packed_f16_to_f32(
                weight_scales[row_a[item] * weight_blocks + weight_block]);
            const float scale_b = lokai_packed_f16_to_f32(
                weight_scales[row_b[item] * weight_blocks + weight_block]);
            const unsigned int shift = 2U * thread_in_group;
            const unsigned int mask = 0x03030303U;
            const unsigned int mma_a0[4] = {
                (codes_a.x >> shift) & mask,
                (codes_b.x >> shift) & mask,
                (codes_a.y >> shift) & mask,
                (codes_b.y >> shift) & mask};
            const unsigned int mma_a1[4] = {
                (codes_a.z >> shift) & mask,
                (codes_b.z >> shift) & mask,
                (codes_a.w >> shift) & mask,
                (codes_b.w >> shift) & mask};
#pragma unroll
            for (unsigned int tile = 0U; tile < 2U; ++tile) {
                if (tile == 1U && tile_row_base + 8U >= row_count) break;
                int dot0[4];
                int dot1[4];
                lokai_q2_native_mma_s8(
                    dot0, mma_a0, activation_codes[tile][0].x, activation_codes[tile][0].y);
                lokai_q2_native_mma_s8(
                    dot1, mma_a1, activation_codes[tile][1].x, activation_codes[tile][1].y);
#pragma unroll
                for (unsigned int value = 0U; value < 4U; ++value) {
                    const float4 correction = activation_scales[tile][value & 1U];
                    const float corrected0 =
                        __int_as_float(LOKAI_Q2_NATIVE_MAGIC + dot0[value]) + correction.y;
                    const float corrected1 =
                        __int_as_float(LOKAI_Q2_NATIVE_MAGIC + dot1[value]) + correction.w;
                    accumulators[item][tile][value] = fmaf(
                        value < 2U ? scale_a : scale_b,
                        fmaf(correction.z, corrected1, correction.x * corrected0),
                        accumulators[item][tile][value]);
                }
            }
        }
    }
    if (!tile0_active) continue;
    if (GateUp) {
        const unsigned int hidden_block =
            (SegmentedPb1 ? 2U : 4U) * feature_block + weight_warp;
#pragma unroll
        for (unsigned int tile = 0U; tile < 2U; ++tile) {
            if (tile == 1U && tile_row_base + 8U >= row_count) break;
#pragma unroll
            for (unsigned int column = 0U; column < 2U; ++column) {
                float hidden[4];
                float maximum = 0.0f;
#pragma unroll
                for (unsigned int item = 0U; item < 4U; ++item) {
                    const float gate = accumulators[item][tile][column];
                    const float up = accumulators[item][tile][2U + column];
                    const float denominator = 1.0f + expf(-gate);
                    hidden[item] = (gate / denominator) * up;
                    maximum = fmaxf(maximum, fabsf(hidden[item]));
                }
#pragma unroll
                for (unsigned int offset = 4U; offset < 32U; offset <<= 1U) {
                    maximum = fmaxf(
                        maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, offset));
                }
                const float scale = maximum > 0.0f
                    ? maximum * (1.0f / 127.0f)
                    : 0.0f;
                int quantized[4];
                int sum = 0;
#pragma unroll
                for (unsigned int item = 0U; item < 4U; ++item) {
                    quantized[item] = max(-127, min(127,
                        scale > 0.0f ? __float2int_rn(hidden[item] / scale) : 0));
                    sum += quantized[item];
                }
#pragma unroll
                for (unsigned int offset = 4U; offset < 32U; offset <<= 1U) {
                    sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
                }
                const unsigned int local_row =
                    tile_row_base + 8U * tile + 2U * thread_in_group + column;
                if (local_row < row_count) {
                    unsigned char* output = hidden_q8 +
                        (row0 + (unsigned long long)local_row) *
                            (LOKAI_Q2_NATIVE_D_BLOCKS * LOKAI_Q2_NATIVE_AB) +
                        (hidden_block >> 1U) * LOKAI_Q2_NATIVE_AB;
                    const unsigned int half = hidden_block & 1U;
#pragma unroll
                    for (unsigned int item = 0U; item < 4U; ++item) {
                        output[32U * half + lokai_q2_native_perm32(8U * item + group)] =
                            (unsigned char)(signed char)quantized[item];
                    }
                    if (group == 0U) {
                        float* metadata = (float*)(output + 64U + 8U * half);
                        metadata[0] = scale;
                        metadata[1] = -(LOKAI_Q2_NATIVE_MAGIC_F + (float)sum);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (unsigned int item = 0U; item < 4U; ++item) {
#pragma unroll
            for (unsigned int tile = 0U; tile < 2U; ++tile) {
                if (tile == 1U && tile_row_base + 8U >= row_count) break;
#pragma unroll
                for (unsigned int value = 0U; value < 4U; ++value) {
                    const unsigned int local_row =
                        tile_row_base + 8U * tile + 2U * thread_in_group + (value & 1U);
                    if (local_row < row_count) {
                        const unsigned int output_row = row_base +
                            (value < 2U ? row_a[item] : row_b[item]);
                        down_output[(row0 + (unsigned long long)local_row) *
                            LOKAI_Q2_NATIVE_INPUT_COLS + output_row] =
                            accumulators[item][tile][value];
                    }
                }
            }
        }
    }
    }
#endif
}

extern "C" __global__ void lokai_cuda_q2_native_gate_up_qwen4exp_sm80(
    const unsigned char* __restrict__ native_blobs,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned long long* __restrict__ task_row_indices,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long active_expert_count,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true>(
        native_blobs, 0, 0, 0, expert_task_offsets, active_expert_indices,
        task_row_indices, activations, hidden_q8, 0, expert_count,
        active_expert_count, task_count, token_count, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_down_qwen4exp_sm80(
    const unsigned char* __restrict__ native_blobs,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long active_expert_count,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<false>(
        native_blobs, 0, 0, 0, expert_task_offsets, active_expert_indices, 0,
        hidden_q8, 0, output, expert_count, active_expert_count, task_count,
        token_count, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_compact_gate_up_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned long long* __restrict__ task_row_indices,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long active_expert_count,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true, false, false, false, true, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0,
        expert_task_offsets, active_expert_indices, task_row_indices,
        activations, hidden_q8, 0, expert_count, active_expert_count,
        task_count, token_count, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_compact_down_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long active_expert_count,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<false, false, false, false, true, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0,
        expert_task_offsets, active_expert_indices, 0, hidden_q8, 0, output,
        expert_count, active_expert_count, task_count, token_count,
        lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_selected_pb1_gate_up_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true, false, false, false, true, false, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0, 0,
        selected_experts, 0, activations, hidden_q8, 0, expert_count, top_k,
        top_k, 1ULL, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_selected_pb1_gate_up_segmented_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true, false, false, false, true, false, true, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0, 0,
        selected_experts, 0, activations, hidden_q8, 0, expert_count, top_k,
        top_k, 1ULL, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_selected_pb1_down_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ selected_experts,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<false, false, false, false, true, false, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0, 0,
        selected_experts, 0, hidden_q8, 0, output, expert_count, top_k,
        top_k, 1ULL, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_direct_gate_up_qwen4exp_sm80(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const unsigned long long* __restrict__ down_weight_addresses,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned long long* __restrict__ task_row_indices,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long active_expert_count,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true, true>(
        0, gate_weight_addresses, up_weight_addresses, down_weight_addresses,
        expert_task_offsets, active_expert_indices, task_row_indices, activations,
        hidden_q8, 0, expert_count, active_expert_count, task_count, token_count,
        lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_direct_down_qwen4exp_sm80(
    const unsigned long long* __restrict__ gate_weight_addresses,
    const unsigned long long* __restrict__ up_weight_addresses,
    const unsigned long long* __restrict__ down_weight_addresses,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ active_expert_indices,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long active_expert_count,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<false, true>(
        0, gate_weight_addresses, up_weight_addresses, down_weight_addresses,
        expert_task_offsets, active_expert_indices, 0, hidden_q8, 0, output,
        expert_count, active_expert_count, task_count, token_count,
        lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_device_grouped_gate_up_qwen4exp_sm80(
    const unsigned long long* __restrict__ interleaved_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ expert_tiles,
    const unsigned long long* __restrict__ grouped_source_rows,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long maximum_tiles,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true, true, true>(
        0, interleaved_expert_catalog, interleaved_expert_catalog,
        interleaved_expert_catalog, expert_task_offsets, expert_tiles,
        grouped_source_rows, activations, hidden_q8, 0, expert_count,
        maximum_tiles, task_count, token_count, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_device_grouped_down_qwen4exp_sm80(
    const unsigned long long* __restrict__ interleaved_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ expert_tiles,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long maximum_tiles,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<false, true, true>(
        0, interleaved_expert_catalog, interleaved_expert_catalog,
        interleaved_expert_catalog, expert_task_offsets, expert_tiles, 0,
        hidden_q8, 0, output, expert_count, maximum_tiles, task_count,
        token_count, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_device_grouped_gate_up_persistent_qwen4exp_sm80(
    const unsigned long long* __restrict__ interleaved_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ expert_tiles,
    const unsigned long long* __restrict__ grouped_source_rows,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long maximum_tiles,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true, true, true, true>(
        0, interleaved_expert_catalog, interleaved_expert_catalog,
        interleaved_expert_catalog, expert_task_offsets, expert_tiles,
        grouped_source_rows, activations, hidden_q8, 0, expert_count,
        maximum_tiles, task_count, token_count, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_device_grouped_down_persistent_qwen4exp_sm80(
    const unsigned long long* __restrict__ interleaved_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ expert_tiles,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long maximum_tiles,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<false, true, true, true>(
        0, interleaved_expert_catalog, interleaved_expert_catalog,
        interleaved_expert_catalog, expert_task_offsets, expert_tiles, 0,
        hidden_q8, 0, output, expert_count, maximum_tiles, task_count,
        token_count, lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_device_grouped_gate_up_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ expert_tiles,
    const unsigned long long* __restrict__ grouped_source_rows,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long maximum_tiles,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true, false, true, false, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0,
        expert_task_offsets, expert_tiles, grouped_source_rows, activations,
        hidden_q8, 0, expert_count, maximum_tiles, task_count, token_count,
        lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_device_grouped_down_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ expert_tiles,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long maximum_tiles,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<false, false, true, false, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0,
        expert_task_offsets, expert_tiles, 0, hidden_q8, 0, output,
        expert_count, maximum_tiles, task_count, token_count,
        lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_device_grouped_gate_up_persistent_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ expert_tiles,
    const unsigned long long* __restrict__ grouped_source_rows,
    const unsigned char* __restrict__ activations,
    unsigned char* __restrict__ hidden_q8,
    unsigned long long expert_count,
    unsigned long long maximum_tiles,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<true, false, true, true, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0,
        expert_task_offsets, expert_tiles, grouped_source_rows, activations,
        hidden_q8, 0, expert_count, maximum_tiles, task_count, token_count,
        lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_q2_native_blob_device_grouped_down_persistent_qwen4exp_sm80(
    const unsigned long long* __restrict__ native_expert_catalog,
    const unsigned long long* __restrict__ expert_task_offsets,
    const unsigned long long* __restrict__ expert_tiles,
    const unsigned char* __restrict__ hidden_q8,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long maximum_tiles,
    unsigned long long task_count,
    unsigned long long token_count
) {
    extern __shared__ __align__(16) unsigned char lokai_q2_native_shared[];
    lokai_q2_native_expert_body<false, false, true, true, true>(
        (const unsigned char*)native_expert_catalog, 0, 0, 0,
        expert_task_offsets, expert_tiles, 0, hidden_q8, 0, output,
        expert_count, maximum_tiles, task_count, token_count,
        lokai_q2_native_shared);
}

extern "C" __global__ void lokai_cuda_packed_q2_grouped_linear_q8_1_pb1_f32(
    const unsigned long long* __restrict__ weight_addresses,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    unsigned long long expert = (unsigned long long)blockIdx.z;
    if (weight_addresses == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        expert >= expert_count || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 127ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) {
        return;
    }
    const unsigned char* packed_weight =
        (const unsigned char*)weight_addresses[expert];
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;
    if (packed_weight == 0) {
        if (lane == 0U) output[expert * output_rows + output_row] = 0.0f;
        return;
    }

    unsigned int activation_group = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int weight_block_in_pair = activation_group >> 1U;
    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long row_base = output_row * blocks_per_row * 18ULL;
    unsigned long long expert_group_base = expert * (input_cols >> 5U);
    float sum = 0.0f;
    for (unsigned long long pair = 0ULL; pair < (blocks_per_row >> 1U); ++pair) {
        unsigned long long block =
            (pair << 1U) + (unsigned long long)weight_block_in_pair;
        unsigned long long base = row_base + block * 18ULL;
        float weight_scale = segment == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8U))
            : 0.0f;
        weight_scale = __shfl_sync(
            0xFFFFFFFFU, weight_scale, activation_group << 3U);

        unsigned int codes = (unsigned int)packed_weight[
            base + 2ULL + (unsigned long long)(activation_group & 1U) * 8ULL + segment
        ];
        unsigned int packed_weights =
            (unsigned int)(unsigned char)(signed char)((int)(codes & 0x03U) - 1) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 2U) & 0x03U) - 1) << 8U) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 4U) & 0x03U) - 1) << 16U) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 6U) & 0x03U) - 1) << 24U);
        unsigned long long activation_group_index =
            expert_group_base + pair * 4ULL + (unsigned long long)activation_group;
        unsigned long long activation_offset =
            activation_group_index * 32ULL + (unsigned long long)(segment << 2U);
        int packed_activation = *(const int*)(q8 + activation_offset);
        sum += weight_scale * q8_scales[activation_group_index] *
            (float)lokai_packed_dp4a((int)packed_weights, packed_activation, 0);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        output[expert * output_rows + output_row] = sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_q2_grouped_linear_q8_mmvq_pb1_f32(
    const unsigned long long* __restrict__ weight_addresses,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    constexpr unsigned int rows_per_block = 4U;
    constexpr unsigned int warps_per_block = 4U;
    unsigned long long expert = (unsigned long long)blockIdx.z;
    if (weight_addresses == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        expert >= expert_count || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 63ULL) != 0ULL ||
        blockDim.x != warps_per_block * 32U) return;
    const unsigned char* packed_weight =
        (const unsigned char*)weight_addresses[expert];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5U;
    unsigned long long row0 =
        (unsigned long long)blockIdx.x * (unsigned long long)rows_per_block;
    if (row0 >= output_rows) return;
    if (packed_weight == 0) {
        if (tid < rows_per_block && row0 + (unsigned long long)tid < output_rows) {
            output[expert * output_rows + row0 + (unsigned long long)tid] = 0.0f;
        }
        return;
    }
    unsigned long long blocks_per_row = input_cols >> 6U;
    const signed char* expert_q8 = q8 + expert * input_cols;
    const float* expert_q8_scales =
        q8_scales + expert * (input_cols >> 5U);
    float sum[rows_per_block] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long block = (unsigned long long)(tid >> 1U);
         block < blocks_per_row;
         block += (unsigned long long)(warps_per_block * 16U)) {
        unsigned int half = tid & 1U;
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_block; ++row) {
            unsigned long long output_row = row0 + (unsigned long long)row;
            if (output_row < output_rows) {
                unsigned long long row_base = output_row * blocks_per_row * 18ULL;
                sum[row] += lokai_cuda_q2_q8_half_dot(
                    packed_weight,
                    expert_q8,
                    expert_q8_scales,
                    row_base,
                    block,
                    half);
            }
        }
    }
    __shared__ float partial[warps_per_block - 1U][rows_per_block][32];
    if (warp > 0U) {
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_block; ++row) {
            partial[warp - 1U][row][lane] = sum[row];
        }
    }
    __syncthreads();
    if (warp != 0U) return;
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_block; ++row) {
#pragma unroll
        for (unsigned int other = 0U; other < warps_per_block - 1U; ++other) {
            sum[row] += partial[other][row][lane];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum[row] += __shfl_down_sync(0xFFFFFFFFU, sum[row], offset);
        }
        unsigned long long output_row = row0 + (unsigned long long)row;
        if (lane == row && output_row < output_rows) {
            output[expert * output_rows + output_row] = sum[row];
        }
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_grouped_route_reduce_pb1_f32(
    const float* __restrict__ expert_outputs,
    const float* __restrict__ route_weights,
    float* __restrict__ routed_output,
    unsigned long long expert_count,
    unsigned long long output_rows
) {
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (expert_outputs == 0 || route_weights == 0 || routed_output == 0 ||
        expert_count == 0ULL || output_row >= output_rows) {
        return;
    }
    float sum = 0.0f;
    for (unsigned long long expert = 0ULL; expert < expert_count; ++expert) {
        float weighted = __fmul_rn(
            expert_outputs[expert * output_rows + output_row],
            route_weights[expert]
        );
        sum = __fadd_rn(sum, weighted);
    }
    routed_output[output_row] = sum;
}

// Exact PB1 routed reduction plus shared-expert finalization. This preserves
// the qualified expert-order reduction while avoiding an intermediate routed
// vector publication and a second graph node.
extern "C" __global__ void
lokai_cuda_qwen4exp_grouped_route_finalize_device_gate_pb1_f32(
    const float* __restrict__ expert_outputs,
    const float* __restrict__ route_weights,
    const float* __restrict__ shared,
    const float* __restrict__ shared_gate,
    float* __restrict__ output,
    unsigned long long expert_count,
    unsigned long long output_rows
) {
    if (expert_outputs == 0 || route_weights == 0 || shared == 0 ||
        shared_gate == 0 || output == 0 || expert_count == 0ULL ||
        output_rows == 0ULL) {
        return;
    }
    __shared__ float block_route_weights[32];
    __shared__ float block_shared_scale;
    if ((unsigned long long)threadIdx.x < expert_count && threadIdx.x < 32U) {
        block_route_weights[threadIdx.x] = route_weights[threadIdx.x];
    }
    if (threadIdx.x == 0U) {
        float gate = fminf(60.0f, fmaxf(-60.0f, shared_gate[0]));
        block_shared_scale = 1.0f / (1.0f + (float)exp((double)(-gate)));
    }
    __syncthreads();
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (output_row >= output_rows) {
        return;
    }
    float routed_sum = 0.0f;
    for (unsigned long long expert = 0ULL; expert < expert_count; ++expert) {
        float route_weight = expert_count <= 32ULL
            ? block_route_weights[expert]
            : route_weights[expert];
        float weighted = __fmul_rn(
            expert_outputs[expert * output_rows + output_row],
            route_weight
        );
        routed_sum = __fadd_rn(routed_sum, weighted);
    }
    output[output_row] = __fadd_rn(
        routed_sum,
        __fmul_rn(shared[output_row], block_shared_scale)
    );
}

extern "C" __global__ void lokai_cuda_qwen4exp_task_route_reduce_f32(
    const float* __restrict__ task_outputs,
    const float* __restrict__ row_major_route_weights,
    const unsigned long long* __restrict__ row_major_to_grouped,
    float* __restrict__ routed_output,
    unsigned long long token_count,
    unsigned long long top_k,
    unsigned long long output_rows
) {
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long token = (unsigned long long)blockIdx.y;
    if (task_outputs == 0 || row_major_route_weights == 0 ||
        row_major_to_grouped == 0 || routed_output == 0 ||
        token >= token_count || top_k == 0ULL || output_row >= output_rows) {
        return;
    }
    float sum = 0.0f;
    unsigned long long route_base = token * top_k;
    for (unsigned long long route = 0ULL; route < top_k; ++route) {
        unsigned long long row_major = route_base + route;
        unsigned long long grouped = row_major_to_grouped[row_major];
        float weighted = __fmul_rn(
            task_outputs[grouped * output_rows + output_row],
            row_major_route_weights[row_major]
        );
        sum = __fadd_rn(sum, weighted);
    }
    routed_output[token * output_rows + output_row] = sum;
}

extern "C" __global__ void lokai_cuda_packed_linear_k_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        (format_id < 3U || format_id > 7U) ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (output_row >= output_rows || batch_row >= batch) return;

    unsigned long long weight_row_base = output_row * input_cols;
    unsigned long long input_row_base = batch_row * input_cols;
    float sum = 0.0f;
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long linear = weight_row_base + column;
        unsigned long long block_id = linear >> 8U;
        unsigned int inblock = (unsigned int)(linear & 255ULL);
        sum += input[input_row_base + column] *
            lokai_packed_k_value(format_id, packed_weight, block_id, inblock);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        unsigned long long index = batch_row * output_rows + output_row;
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_k_rows4_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    const unsigned int rows_per_tile = 4U;
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        (format_id < 3U || format_id > 7U) ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_begin =
        (unsigned long long)blockIdx.y * (unsigned long long)rows_per_tile;
    if (output_row >= output_rows || batch_begin >= batch) return;
    unsigned int tile_count = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - batch_begin);

    unsigned long long weight_row_base = output_row * input_cols;
    float sums[rows_per_tile] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long linear = weight_row_base + column;
        unsigned long long block_id = linear >> 8U;
        unsigned int inblock = (unsigned int)(linear & 255ULL);
        float weight = lokai_packed_k_value(
            format_id, packed_weight, block_id, inblock);
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
                unsigned long long input_index =
                    (batch_begin + (unsigned long long)row) * input_cols + column;
                sums[row] += input[input_index] * weight;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_count) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
            }
            if (lane == 0U) {
                unsigned long long index =
                    (batch_begin + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_k_rows16_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    const unsigned int rows_per_tile = 16U;
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        (format_id < 3U || format_id > 7U) ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_begin =
        (unsigned long long)blockIdx.y * (unsigned long long)rows_per_tile;
    if (output_row >= output_rows || batch_begin >= batch) return;
    unsigned int tile_count = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - batch_begin);

    unsigned long long weight_row_base = output_row * input_cols;
    float sums[rows_per_tile] = {0.0f};
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long linear = weight_row_base + column;
        unsigned long long block_id = linear >> 8U;
        unsigned int inblock = (unsigned int)(linear & 255ULL);
        float weight = lokai_packed_k_value(
            format_id, packed_weight, block_id, inblock);
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
                unsigned long long input_index =
                    (batch_begin + (unsigned long long)row) * input_cols + column;
                sums[row] += input[input_index] * weight;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_count) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
            }
            if (lane == 0U) {
                unsigned long long index =
                    (batch_begin + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

template<unsigned int rows_per_tile, bool Full = false>
__device__ __forceinline__ void lokai_packed_q4_k_block_rows(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        format_id != 4U || blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_begin =
        (unsigned long long)blockIdx.y * (unsigned long long)rows_per_tile;
    if (output_row >= output_rows || batch_begin >= batch) return;
    unsigned int tile_count = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - batch_begin);

    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long weight_block_begin = output_row * blocks_per_row;
    float sums[rows_per_tile] = {0.0f};
    for (unsigned long long row_block = 0ULL; row_block < blocks_per_row; ++row_block) {
        unsigned long long base = (weight_block_begin + row_block) * 144ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base] |
            ((unsigned short)packed_weight[base + 1ULL] << 8)
        );
        float dmin = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base + 2ULL] |
            ((unsigned short)packed_weight[base + 3ULL] << 8)
        );
        const unsigned char* scales = packed_weight + base + 4ULL;
        const unsigned char* quants = packed_weight + base + 16ULL;
        unsigned long long column_base = row_block << 8U;
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned char packed = quants[pair * 32U + lane];
#pragma unroll
            for (unsigned int half = 0U; half < 2U; ++half) {
                unsigned int group = pair * 2U + half;
                unsigned int scale;
                unsigned int minimum;
                if (group < 4U) {
                    scale = (unsigned int)(scales[group] & 0x3FU);
                    minimum = (unsigned int)(scales[4U + group] & 0x3FU);
                } else {
                    unsigned int index = group - 4U;
                    unsigned int mixed = (unsigned int)scales[8U + index];
                    scale = (mixed & 0x0FU) |
                        (((unsigned int)scales[index] >> 2) & 0x30U);
                    minimum = (mixed >> 4) |
                        (((unsigned int)scales[4U + index] >> 2) & 0x30U);
                }
                unsigned int quant = half == 0U
                    ? (unsigned int)(packed & 0x0FU)
                    : (unsigned int)(packed >> 4);
                float weight = d * (float)scale * (float)quant -
                    dmin * (float)minimum;
                unsigned long long column =
                    column_base + (unsigned long long)group * 32ULL +
                    (unsigned long long)lane;
#pragma unroll
                for (unsigned int row = 0U; row < rows_per_tile; ++row) {
                    if (Full || row < tile_count) {
                        unsigned long long input_index =
                            (batch_begin + (unsigned long long)row) * input_cols + column;
                        sums[row] += input[input_index] * weight;
                    }
                }
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (Full || row < tile_count) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
            }
            if (lane == 0U) {
                unsigned long long index =
                    (batch_begin + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q4_k_block_rows16_f32(
    const unsigned char* packed_weight, const float* input, float* output,
    unsigned long long batch, unsigned long long output_rows,
    unsigned long long input_cols, float alpha, float beta, unsigned int format_id
) {
    lokai_packed_q4_k_block_rows<16>(packed_weight, input, output, batch,
        output_rows, input_cols, alpha, beta, format_id);
}

extern "C" __global__ void lokai_cuda_packed_linear_q4_k_block_rows8_f32(
    const unsigned char* packed_weight, const float* input, float* output,
    unsigned long long batch, unsigned long long output_rows,
    unsigned long long input_cols, float alpha, float beta, unsigned int format_id
) {
    lokai_packed_q4_k_block_rows<8>(packed_weight, input, output, batch,
        output_rows, input_cols, alpha, beta, format_id);
}

extern "C" __global__ void lokai_cuda_packed_linear_q4_k_full_rows16_f32(
    const unsigned char* packed_weight, const float* input, float* output,
    unsigned long long batch, unsigned long long output_rows,
    unsigned long long input_cols, float alpha, float beta, unsigned int format_id
) {
    if (((unsigned long long)blockIdx.y + 1ULL) * 16ULL <= batch) {
        lokai_packed_q4_k_block_rows<16, true>(packed_weight, input, output,
            batch, output_rows, input_cols, alpha, beta, format_id);
    } else {
        lokai_packed_q4_k_block_rows<16, false>(packed_weight, input, output,
            batch, output_rows, input_cols, alpha, beta, format_id);
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_k_rows32_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    const unsigned int rows_per_tile = 32U;
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        (format_id < 3U || format_id > 7U) ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_begin =
        (unsigned long long)blockIdx.y * (unsigned long long)rows_per_tile;
    if (output_row >= output_rows || batch_begin >= batch) return;
    unsigned int tile_count = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - batch_begin);

    unsigned long long weight_row_base = output_row * input_cols;
    float sums[rows_per_tile] = {0.0f};
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long linear = weight_row_base + column;
        unsigned long long block_id = linear >> 8U;
        unsigned int inblock = (unsigned int)(linear & 255ULL);
        float weight = lokai_packed_k_value(
            format_id, packed_weight, block_id, inblock);
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
                unsigned long long input_index =
                    (batch_begin + (unsigned long long)row) * input_cols + column;
                sums[row] += input[input_index] * weight;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_count) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
            }
            if (lane == 0U) {
                unsigned long long index =
                    (batch_begin + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q4_k_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        format_id != 4U || blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (output_row >= output_rows || batch_row >= batch) return;

    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long weight_block = output_row * blocks_per_row;
    unsigned long long input_row_base = batch_row * input_cols;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = (weight_block + block) * 144ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base] |
            ((unsigned short)packed_weight[base + 1ULL] << 8)
        );
        float dmin = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base + 2ULL] |
            ((unsigned short)packed_weight[base + 3ULL] << 8)
        );
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
            unsigned int inblock = group * 32U + lane;
            unsigned long long column = block * 256ULL + (unsigned long long)inblock;
            sum += input[input_row_base + column] *
                lokai_packed_q4_k_value(packed_weight, base, inblock, d, dmin);
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        unsigned long long index = batch_row * output_rows + output_row;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q3_k_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        format_id != 3U || blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (output_row >= output_rows || batch_row >= batch) return;

    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long weight_block = output_row * blocks_per_row;
    unsigned long long input_row_base = batch_row * input_cols;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = (weight_block + block) * 110ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base + 108ULL] |
            ((unsigned short)packed_weight[base + 109ULL] << 8)
        );
        unsigned int a0 =
            (unsigned int)packed_weight[base + 96ULL] |
            ((unsigned int)packed_weight[base + 97ULL] << 8) |
            ((unsigned int)packed_weight[base + 98ULL] << 16) |
            ((unsigned int)packed_weight[base + 99ULL] << 24);
        unsigned int a1 =
            (unsigned int)packed_weight[base + 100ULL] |
            ((unsigned int)packed_weight[base + 101ULL] << 8) |
            ((unsigned int)packed_weight[base + 102ULL] << 16) |
            ((unsigned int)packed_weight[base + 103ULL] << 24);
        unsigned int a2 =
            (unsigned int)packed_weight[base + 104ULL] |
            ((unsigned int)packed_weight[base + 105ULL] << 8) |
            ((unsigned int)packed_weight[base + 106ULL] << 16) |
            ((unsigned int)packed_weight[base + 107ULL] << 24);
        const unsigned char* hmask = packed_weight + base;
        const unsigned char* quants = packed_weight + base + 32ULL;
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
            unsigned int half = group >> 2U;
            unsigned int local_group = group & 3U;
            unsigned int scale_index =
                half * 8U + local_group * 2U + (lane >= 16U ? 1U : 0U);
            unsigned int hindex = lane;
            unsigned int qindex = half * 32U + hindex;
            unsigned int low =
                ((unsigned int)quants[qindex] >> (local_group << 1U)) & 0x03U;
            unsigned int mask = 1U << (half * 4U + local_group);
            int high = ((unsigned int)hmask[hindex] & mask) != 0U ? 0 : 4;
            int scale = lokai_packed_q3_k_scale(a0, a1, a2, scale_index);
            unsigned int inblock = group * 32U + lane;
            unsigned long long column = block * 256ULL + (unsigned long long)inblock;
            float weight = d * (float)(scale - 32) * (float)((int)low - high);
            sum += input[input_row_base + column] * weight;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        unsigned long long index = batch_row * output_rows + output_row;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_iq4_xs_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        format_id != 7U || blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (output_row >= output_rows || batch_row >= batch) return;

    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long weight_block = output_row * blocks_per_row;
    unsigned long long input_row_base = batch_row * input_cols;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = (weight_block + block) * 136ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base] |
            ((unsigned short)packed_weight[base + 1ULL] << 8)
        );
        unsigned int scales_high =
            (unsigned int)packed_weight[base + 2ULL] |
            ((unsigned int)packed_weight[base + 3ULL] << 8);
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
            unsigned int low =
                ((unsigned int)packed_weight[
                     base + 4ULL + (unsigned long long)(group >> 1U)
                 ] >>
                 (4U * (group & 1U))) &
                0x0FU;
            unsigned int high = (scales_high >> (2U * group)) & 0x03U;
            float scale = d * (float)((int)(low | (high << 4U)) - 32);
            unsigned int packed = (unsigned int)packed_weight[
                base + 8ULL + (unsigned long long)(group * 16U + (lane & 15U))
            ];
            unsigned int quant_index = lane < 16U
                ? packed & 0x0FU
                : packed >> 4U;
            unsigned long long column =
                block * 256ULL + (unsigned long long)(group * 32U + lane);
            float weight = scale * (float)lokai_packed_iq4_nl_value(quant_index);
            sum += input[input_row_base + column] * weight;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        unsigned long long index = batch_row * output_rows + output_row;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

template <bool GuardedFastDivide>
static __device__ __forceinline__ void lokai_quantize_q8_1_pb1(
    const float* __restrict__ input,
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
    if (index >= value_count) return;

    float value = input[index];
    float maximum = lokai_packed_warp_max(fabsf(value));
    maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
    // Preserve the qualified Q8 activation contract used by the exact shape
    // probe and the last coherent Flash-Next topology. Reciprocal
    // multiplication plus roundf changes bins at FP32 boundaries.
    float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
    int quantized = 0;
    if (scale > 0.0f) {
        if (GuardedFastDivide && scale >= 1.0e-30f && scale <= 1.0e30f) {
            const float estimate = __fdividef(value, scale);
            quantized = __float2int_rn(estimate);
            // Q8 quotients are bounded by 127. The 1e-3 margin exceeds the
            // approximate division error; ambiguous half bins use precise division.
            if (!(fabsf(estimate - (float)quantized) < 0.499f)) {
                quantized = __float2int_rn(__fdiv_rn(value, scale));
            }
        } else {
            quantized = __float2int_rn(__fdiv_rn(value, scale));
        }
    }
    quantized = max(-127, min(127, quantized));
    q8[index] = (signed char)quantized;
    if (lane == 0U) q8_scales[group] = scale;
}

extern "C" __global__ void lokai_cuda_packed_quantize_q8_1_pb1_f32(
    const float* input, signed char* q8, float* scales, unsigned long long count
) {
    lokai_quantize_q8_1_pb1<false>(input, q8, scales, count);
}

extern "C" __global__ void lokai_cuda_packed_quantize_q8_1_guarded_divide_f32(
    const float* input, signed char* q8, float* scales, unsigned long long count
) {
    lokai_quantize_q8_1_pb1<true>(input, q8, scales, count);
}

// Four eight-lane groups consume four Q8 blocks per warp iteration. Each lane
// contributes four signed products through DP4A; FP32 applies the independent
// weight and activation scales before the row sum is written.
template <bool Fixed2048 = false>
static __device__ __forceinline__ float lokai_q8_0_q8_1_pb1_row(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned long long row,
    unsigned long long input_cols
) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int block_group = lane >> 3U;
    const unsigned int group_lane = lane & 7U;
    const unsigned long long blocks_per_row = Fixed2048 ? 64ULL : input_cols >> 5U;
    const unsigned long long row_base = row * blocks_per_row * 34ULL;
    const bool aligned_weight = Fixed2048 || (reinterpret_cast<unsigned long long>(packed_weight) & 1ULL) == 0;
    float sum = 0.0f;
#pragma unroll (Fixed2048 ? 2 : 1)
    for (unsigned long long block_base = 0ULL; block_base < blocks_per_row;
         block_base += 4ULL) {
        const unsigned long long block = block_base + (unsigned long long)block_group;
        int dot = 0;
        float scaled_dot = 0.0f;
        if (block < blocks_per_row) {
            const unsigned long long weight_base = row_base + block * 34ULL;
            const unsigned long long value_offset = (unsigned long long)group_lane * 4ULL;
            const unsigned char* weight_values = packed_weight + weight_base + 2ULL + value_offset;
            // Q8_0's 34-byte stride keeps every block halfword-aligned, not word-aligned.
            const auto* halfwords = reinterpret_cast<const unsigned short*>(weight_values);
            const unsigned int weight4 = aligned_weight
                ? (unsigned int)halfwords[0] | ((unsigned int)halfwords[1] << 16U)
                : (unsigned int)weight_values[0] | ((unsigned int)weight_values[1] << 8U)
                    | ((unsigned int)weight_values[2] << 16U) | ((unsigned int)weight_values[3] << 24U);
            const int activation4 = *reinterpret_cast<const int*>(q8 + (block << 5U) + value_offset);
            dot = lokai_packed_dp4a_s8((int)weight4, activation4, 0);
        }
#pragma unroll
        for (unsigned int offset = 4U; offset > 0U; offset >>= 1U) {
            dot += __shfl_down_sync(0xFFFFFFFFU, dot, offset, 8);
        }
        if (group_lane == 0U && block < blocks_per_row) {
            const unsigned long long weight_base = row_base + block * 34ULL;
            const unsigned short scale_bits = aligned_weight
                ? *reinterpret_cast<const unsigned short*>(packed_weight + weight_base)
                : (unsigned short)packed_weight[weight_base]
                    | ((unsigned short)packed_weight[weight_base + 1ULL] << 8U);
            const float weight_scale = lokai_packed_f16_to_f32(scale_bits);
            scaled_dot = (float)dot * weight_scale * q8_scales[block];
        }
        // Only lanes 0, 8, 16, and 24 carry a scaled group sum.
#pragma unroll
        for (unsigned int offset = 16U; offset >= 8U; offset >>= 1U) {
            scaled_dot += __shfl_down_sync(0xFFFFFFFFU, scaled_dot, offset);
        }
        if (lane == 0U) sum += scaled_dot;
    }
    return sum;
}

// Four lanes reduce each exact 32-value integer dot. Two four-block sums are
// accumulated in the old order, while eight blocks share one warp iteration.
static __device__ __forceinline__ float lokai_q8_0_q8_1_blocks8_row(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned long long row,
    unsigned long long input_cols
) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int group = lane >> 2U;
    const unsigned int local = lane & 3U;
    const unsigned long long blocks = input_cols >> 5U;
    const unsigned long long row_base = row * blocks * 34ULL;
    const bool aligned = (reinterpret_cast<unsigned long long>(packed_weight) & 1ULL) == 0ULL;
    float sum = 0.0f;
    for (unsigned long long base = 0ULL; base < blocks; base += 8ULL) {
        const unsigned long long block = base + group;
        int dot = 0;
        if (block < blocks) {
            const unsigned char* w = packed_weight + row_base + block * 34ULL + 2ULL + local * 8U;
            const int* x = reinterpret_cast<const int*>(q8 + (block << 5U) + local * 8U);
            unsigned int a, b;
            if (aligned) {
                const unsigned short* h = reinterpret_cast<const unsigned short*>(w);
                a = (unsigned int)h[0] | ((unsigned int)h[1] << 16U);
                b = (unsigned int)h[2] | ((unsigned int)h[3] << 16U);
            } else {
                a = (unsigned int)w[0] | ((unsigned int)w[1] << 8U) |
                    ((unsigned int)w[2] << 16U) | ((unsigned int)w[3] << 24U);
                b = (unsigned int)w[4] | ((unsigned int)w[5] << 8U) |
                    ((unsigned int)w[6] << 16U) | ((unsigned int)w[7] << 24U);
            }
            dot = lokai_packed_dp4a_s8((int)a, x[0], 0);
            dot = lokai_packed_dp4a_s8((int)b, x[1], dot);
        }
#pragma unroll
        for (unsigned int offset = 2U; offset > 0U; offset >>= 1U)
            dot += __shfl_down_sync(0xFFFFFFFFU, dot, offset, 4);
        float scaled = 0.0f;
        if (local == 0U && block < blocks) {
            const unsigned char* p = packed_weight + row_base + block * 34ULL;
            const unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8U);
            scaled = (float)dot * lokai_packed_f16_to_f32(bits) * q8_scales[block];
        }
#pragma unroll
        for (unsigned int offset = 8U; offset >= 4U; offset >>= 1U)
            scaled += __shfl_down_sync(0xFFFFFFFFU, scaled, offset);
        const float second = __shfl_sync(0xFFFFFFFFU, scaled, 16);
        if (lane == 0U) {
            sum += scaled;
            if (base + 4ULL < blocks) sum += second;
        }
    }
    return sum;
}

// Keep each lane's scaled partial sum in registers. A single final reduction
// replaces five warp exchanges per K iteration; FP32 summation order differs.
static __device__ __forceinline__ float lokai_q8_0_q8_1_lane_accum_row(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned long long row,
    unsigned long long input_cols
) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int group = lane >> 3U;
    const unsigned int local = lane & 7U;
    const unsigned long long blocks = input_cols >> 5U;
    const unsigned long long row_base = row * blocks * 34ULL;
    const bool aligned = (reinterpret_cast<unsigned long long>(packed_weight) & 1ULL) == 0ULL;
    float sum = 0.0f;
    for (unsigned long long block = group; block < blocks; block += 4ULL) {
        const unsigned char* w = packed_weight + row_base + block * 34ULL;
        const unsigned char* codes = w + 2ULL + local * 4U;
        const unsigned short* halves = reinterpret_cast<const unsigned short*>(codes);
        const unsigned int weight4 = aligned
            ? (unsigned int)halves[0] | ((unsigned int)halves[1] << 16U)
            : (unsigned int)codes[0] | ((unsigned int)codes[1] << 8U)
                | ((unsigned int)codes[2] << 16U) | ((unsigned int)codes[3] << 24U);
        const int activation4 = *reinterpret_cast<const int*>(q8 + block * 32ULL + local * 4U);
        const int dot = lokai_packed_dp4a_s8((int)weight4, activation4, 0);
        const unsigned short bits = (unsigned short)w[0] | ((unsigned short)w[1] << 8U);
        sum += (float)dot * lokai_packed_f16_to_f32(bits) * q8_scales[block];
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U)
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    return sum;
}

template <bool Fixed2048, bool Blocks8 = false, bool LaneAccum = false>
static __device__ __forceinline__ void lokai_q8_0_projection_pb1(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch != 1ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 31ULL) != 0ULL || format_id != 80U ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }

    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned int warps_per_block = blockDim.x >> 5U;
    const unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= output_rows || blockIdx.y != 0U) return;
    const float sum = LaneAccum
        ? lokai_q8_0_q8_1_lane_accum_row(packed_weight, q8, q8_scales, row, input_cols)
        : Blocks8
        ? lokai_q8_0_q8_1_blocks8_row(packed_weight, q8, q8_scales, row, input_cols)
        : lokai_q8_0_q8_1_pb1_row<Fixed2048>(packed_weight, q8, q8_scales, row, input_cols);
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[row];
        output[row] = value;
    }
}

#define LOKAI_Q8_PB1_ROW_KERNEL(name, fixed, blocks8) \
extern "C" __global__ void name(const unsigned char* wt, const signed char* q8, const float* scales, \
    float* output, unsigned long long batch, unsigned long long rows, unsigned long long cols, \
    float alpha, float beta, unsigned int format) { \
    if (!fixed || (cols == 2048ULL && (reinterpret_cast<unsigned long long>(wt) & 1ULL) == 0ULL)) { \
        lokai_q8_0_projection_pb1<fixed, blocks8>(wt, q8, scales, output, batch, rows, cols, alpha, beta, format); \
    } \
}
LOKAI_Q8_PB1_ROW_KERNEL(lokai_cuda_packed_linear_q8_0_q8_1_pb1_f32, false, false)
LOKAI_Q8_PB1_ROW_KERNEL(lokai_cuda_packed_linear_q8_0_fixed2048_pb1_f32, true, false)
LOKAI_Q8_PB1_ROW_KERNEL(lokai_cuda_packed_linear_q8_0_blocks8_pb1_f32, false, true)
#undef LOKAI_Q8_PB1_ROW_KERNEL

// Each lane consumes one consecutive Q8_0 cell. Pairs occupy 17 words,
// so even cells start halfway into a word and odd cells need no shift.
// Keep the existing four-cell floating reduction order, not a warp sum.
extern "C" __global__ void lokai_cuda_packed_linear_q8_0_cell2048_pb1_f32(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ q8,
    const float* __restrict__ scales,
    float* __restrict__ output,
    unsigned long long batch, unsigned long long rows, unsigned long long cols,
    float alpha, float beta, unsigned int format
) {
    if (!packed || !q8 || !scales || !output || batch != 1ULL || cols != 2048ULL ||
        format != 80U || blockIdx.y || (blockDim.x & 31U) ||
        (reinterpret_cast<unsigned long long>(packed) & 3ULL)) return;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char* weights = packed + row * 2176ULL;
    const int* x = reinterpret_cast<const int*>(q8);
    float sum = 0.0f;
#pragma unroll
    for (unsigned tile = 0; tile < 64; tile += 32) {
        const unsigned b = tile + lane;
        const unsigned pos = b * 34 + 2;
        const unsigned* p = reinterpret_cast<const unsigned*>(weights) + (pos >> 2);
        unsigned words[9];
#pragma unroll
        for (unsigned j = 0; j < 8; j++) words[j] = p[j];
        // The last cell is aligned. Never cross the row, even on a masked shift.
        words[8] = p[8 - (b == 63U)];
        int dot = 0;
#pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            unsigned packed4 = __funnelshift_r(words[j], words[j+1], (pos & 2U) << 3);
            dot = lokai_packed_dp4a_s8((int)packed4, x[b * 8 + j], dot);
        }
        unsigned short bits = reinterpret_cast<const unsigned short*>(weights)[b * 17];
        float v = (float)dot * lokai_packed_f16_to_f32(bits) * scales[b];
        v += __shfl_down_sync(0xffffffffU, v, 2);
        v += __shfl_down_sync(0xffffffffU, v, 1);
#pragma unroll
        for (unsigned j = 0; j < 32; j += 4) sum += __shfl_sync(0xffffffffU, v, j);
    }
    if (lane == 0U) {
        float result = alpha * sum;
        if (beta != 0.0f) result += beta * output[row];
        output[row] = result;
    }
}

// A pair of lanes reads a 32-value cell. Combine integer dots before
// applying either scale, then retain the original sum over groups of four.
extern "C" __global__ void lokai_cuda_packed_linear_q8_0_cell2048_pair_pb1_f32(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ q8,
    const float* __restrict__ scales,
    float* __restrict__ output,
    unsigned long long batch, unsigned long long rows, unsigned long long cols,
    float alpha, float beta, unsigned int format
) {
    if (!packed || !q8 || !scales || !output || batch != 1ULL || cols != 2048ULL ||
        format != 80U || blockIdx.y || (blockDim.x & 31U) ||
        (reinterpret_cast<unsigned long long>(packed) & 3ULL)) return;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned char* weights = packed + row * 2176ULL;
    const int* x = reinterpret_cast<const int*>(q8);
    float sum = 0.0f;
#pragma unroll
    for (unsigned tile = 0; tile < 64; tile += 16) {
        const unsigned b = tile + (lane >> 1);
        const unsigned half_offset = (lane & 1U) * 4U;
        const unsigned pos = b * 34U + 2U;
        const unsigned* p = reinterpret_cast<const unsigned*>(weights) + (pos >> 2) + half_offset;
        unsigned words[5];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) words[j] = p[j];
        // Last half of the final (aligned) cell ends at the row boundary.
        words[4] = p[4 - (tile == 48U && lane == 31U)];
        int dot = 0;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned w = __funnelshift_r(words[j], words[j+1], (pos & 2U) << 3);
            dot = lokai_packed_dp4a_s8((int)w, x[b * 8U + half_offset + j], dot);
        }
        dot += __shfl_down_sync(0xffffffffU, dot, 1);
        const unsigned short bits = reinterpret_cast<const unsigned short*>(weights)[b * 17U];
        float v = (float)dot * lokai_packed_f16_to_f32(bits) * scales[b];
        v += __shfl_down_sync(0xffffffffU, v, 4);
        v += __shfl_down_sync(0xffffffffU, v, 2);
#pragma unroll
        for (unsigned j = 0; j < 32; j += 8) sum += __shfl_sync(0xffffffffU, v, j);
    }
    if (lane == 0U) {
        float result = alpha * sum;
        if (beta != 0.0f) result += beta * output[row];
        output[row] = result;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q8_0_lane_accum_pb1_f32(
    const unsigned char* wt, const signed char* q8, const float* scales,
    float* output, unsigned long long batch, unsigned long long rows, unsigned long long cols,
    float alpha, float beta, unsigned int format
) {
    lokai_q8_0_projection_pb1<false, false, true>(wt, q8, scales, output,
        batch, rows, cols, alpha, beta, format);
}

// A block owns one output row. Four-lane groups process independent Q8 blocks,
// keeping the K loop short and reducing partials only after packed dot work.
extern "C" __global__ void lokai_cuda_packed_linear_q8_cta_row_pb1_f32(
    const unsigned char* __restrict__ weight,
    const signed char* __restrict__ input,
    const float* __restrict__ scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha, float beta, unsigned int format
) {
    if (!weight || !input || !scales || !output || batch != 1ULL ||
        !cols || (cols & 31ULL) || format != 80U || blockDim.x != 128U) return;
    const unsigned long long row = blockIdx.x;
    if (row >= rows || blockIdx.y) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31U;
    const unsigned int local = tid & 3U;
    const unsigned long long blocks = cols >> 5U;
    float sum = 0.0f;
    for (unsigned long long block = tid >> 2U; block < blocks; block += 32ULL) {
        const unsigned char* p = weight + (row * blocks + block) * 34ULL;
        const float wscale = lokai_packed_f16_to_f32(
            (unsigned short)p[0] | ((unsigned short)p[1] << 8U));
        const unsigned char* codes = p + 2ULL + local * 8U;
        unsigned int w0, w1;
        if ((reinterpret_cast<unsigned long long>(codes) & 3ULL) == 0ULL) {
            w0 = *reinterpret_cast<const unsigned int*>(codes);
            w1 = *reinterpret_cast<const unsigned int*>(codes + 4U);
        } else if ((reinterpret_cast<unsigned long long>(codes) & 1ULL) == 0ULL) {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(codes);
            w0 = (unsigned int)h[0] | ((unsigned int)h[1] << 16U);
            w1 = (unsigned int)h[2] | ((unsigned int)h[3] << 16U);
        } else {
            w0 = (unsigned int)codes[0] | ((unsigned int)codes[1] << 8U)
                | ((unsigned int)codes[2] << 16U) | ((unsigned int)codes[3] << 24U);
            w1 = (unsigned int)codes[4] | ((unsigned int)codes[5] << 8U)
                | ((unsigned int)codes[6] << 16U) | ((unsigned int)codes[7] << 24U);
        }
        const int* x = reinterpret_cast<const int*>(input + block * 32ULL + local * 8U);
        int dot = lokai_packed_dp4a_s8((int)w0, x[0], 0);
        dot = lokai_packed_dp4a_s8((int)w1, x[1], dot);
        sum += (float)dot * wscale * scales[block];
    }
    __shared__ float partial[128];
    partial[tid] = sum;
    __syncthreads();
    if (tid < 32U) {
        sum = ((partial[lane] + partial[lane + 32U]) + partial[lane + 64U])
            + partial[lane + 96U];
#pragma unroll
        for (unsigned int shift = 16U; shift > 0U; shift >>= 1U)
            sum += __shfl_down_sync(0xffffffffU, sum, shift);
        if (lane == 0U) {
            float value = alpha * sum;
            if (beta != 0.0f) value += beta * output[row];
            output[row] = value;
        }
    }
}

// Prompt-batch Q8 GEMM tile for SM80-class integer dot products. Each block
// quantizes eight activation rows once per 32-column block, then reuses that
// shared tile across eight output rows instead of dequantizing every weight
// into a scalar FP32 multiply for every matrix element.
extern "C" __global__ void lokai_cuda_packed_linear_q8_0_q8_1_rows8_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    constexpr unsigned int tile_rows = 8U;
    __shared__ signed char activation_q8[tile_rows * 32U];
    __shared__ float activation_scales[tile_rows];

    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 31ULL) != 0ULL ||
        format_id != 80U || blockDim.x != 256U) {
        return;
    }

    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned long long output_row =
        (unsigned long long)blockIdx.x * tile_rows + (unsigned long long)warp;
    const unsigned long long batch_base =
        (unsigned long long)blockIdx.y * tile_rows;
    const unsigned int active_rows = (unsigned int)min(
        (unsigned long long)tile_rows, batch - batch_base);
    const unsigned long long blocks_per_row = input_cols >> 5U;
    float sums[tile_rows] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        const unsigned long long batch_row = batch_base + (unsigned long long)warp;
        float input_value = 0.0f;
        if (warp < active_rows) {
            input_value = input[
                batch_row * input_cols + (block << 5U) + (unsigned long long)lane];
        }
        float maximum = lokai_packed_warp_max(fabsf(input_value));
        maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
        const float input_scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
        int quantized = input_scale > 0.0f
            ? __float2int_rn(input_value / input_scale)
            : 0;
        quantized = max(-127, min(127, quantized));
        activation_q8[warp * 32U + lane] = (signed char)quantized;
        if (lane == 0U) activation_scales[warp] = input_scale;
        __syncthreads();

        if (output_row < output_rows) {
            const unsigned long long weight_base =
                (output_row * blocks_per_row + block) * 34ULL;
            const float weight_scale = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[weight_base] |
                ((unsigned short)packed_weight[weight_base + 1ULL] << 8U));
            int dots[tile_rows] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (lane < 8U) {
                const unsigned long long value_offset = (unsigned long long)lane * 4ULL;
                const unsigned char* weight_values =
                    packed_weight + weight_base + 2ULL + value_offset;
                const int weight4 = (int)(
                    (unsigned int)weight_values[0] |
                    ((unsigned int)weight_values[1] << 8U) |
                    ((unsigned int)weight_values[2] << 16U) |
                    ((unsigned int)weight_values[3] << 24U));
#pragma unroll
                for (unsigned int row = 0U; row < tile_rows; ++row) {
                    if (row < active_rows) {
                        const int activation4 = *reinterpret_cast<const int*>(
                            activation_q8 + row * 32U + lane * 4U);
                        dots[row] = lokai_packed_dp4a_s8(weight4, activation4, 0);
                    }
                }
            }
#pragma unroll
            for (unsigned int row = 0U; row < tile_rows; ++row) {
                if (row < active_rows) {
#pragma unroll
                    for (unsigned int offset = 4U; offset > 0U; offset >>= 1U) {
                        dots[row] += __shfl_down_sync(
                            0xFFFFFFFFU, dots[row], offset, 8);
                    }
                    if (lane == 0U) {
                        sums[row] += (float)dots[row] * weight_scale *
                            activation_scales[row];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (lane == 0U && output_row < output_rows) {
#pragma unroll
        for (unsigned int row = 0U; row < tile_rows; ++row) {
            if (row < active_rows) {
                const unsigned long long index =
                    (batch_base + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

// Prompt-batch Q8 tile consuming activations quantized once by
// lokai_cuda_packed_quantize_q8_1_pb1_f32. Four eight-lane subgroups process
// sixteen prompt rows across eight output rows without idle warp lanes.
extern "C" __global__ void lokai_cuda_packed_linear_q8_0_prequant_rows8_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    constexpr unsigned int output_tile_rows = 8U;
    constexpr unsigned int batch_tile_rows = 16U;
    constexpr unsigned int rows_per_group = 4U;
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch == 0ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 31ULL) != 0ULL || format_id != 80U ||
        blockDim.x != 256U) {
        return;
    }

    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned int row_group = lane >> 3U;
    const unsigned int group_lane = lane & 7U;
    const unsigned long long output_row =
        (unsigned long long)blockIdx.x * output_tile_rows + (unsigned long long)warp;
    const unsigned long long batch_base =
        (unsigned long long)blockIdx.y * batch_tile_rows;
    const unsigned long long blocks_per_row = input_cols >> 5U;
    float sums[rows_per_group] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (output_row < output_rows) {
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            const unsigned long long weight_base =
                (output_row * blocks_per_row + block) * 34ULL;
            const float weight_scale = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[weight_base] |
                ((unsigned short)packed_weight[weight_base + 1ULL] << 8U));
            const unsigned long long value_offset =
                (unsigned long long)group_lane * 4ULL;
            const unsigned char* weight_values =
                packed_weight + weight_base + 2ULL + value_offset;
            const int weight4 = (int)(
                (unsigned int)weight_values[0] |
                ((unsigned int)weight_values[1] << 8U) |
                ((unsigned int)weight_values[2] << 16U) |
                ((unsigned int)weight_values[3] << 24U));
            int dots[rows_per_group] = {0, 0, 0, 0};
#pragma unroll
            for (unsigned int row = 0U; row < rows_per_group; ++row) {
                const unsigned long long batch_row =
                    batch_base + (unsigned long long)row_group + (unsigned long long)row * 4ULL;
                if (batch_row < batch) {
                    const unsigned long long activation_offset =
                        batch_row * input_cols + (block << 5U) + value_offset;
                    const int activation4 = *reinterpret_cast<const int*>(q8 + activation_offset);
                    dots[row] = lokai_packed_dp4a_s8(weight4, activation4, 0);
                }
            }
#pragma unroll
            for (unsigned int offset = 4U; offset > 0U; offset >>= 1U) {
#pragma unroll
                for (unsigned int row = 0U; row < rows_per_group; ++row) {
                    dots[row] += __shfl_down_sync(0xFFFFFFFFU, dots[row], offset, 8);
                }
            }
            if (group_lane == 0U) {
#pragma unroll
                for (unsigned int row = 0U; row < rows_per_group; ++row) {
                    const unsigned long long batch_row = batch_base +
                        (unsigned long long)row_group + (unsigned long long)row * 4ULL;
                    if (batch_row < batch) {
                        sums[row] += (float)dots[row] * weight_scale *
                            q8_scales[batch_row * blocks_per_row + block];
                    }
                }
            }
        }
    }

    if (group_lane == 0U && output_row < output_rows) {
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_group; ++row) {
            const unsigned long long batch_row =
                batch_base + (unsigned long long)row_group + (unsigned long long)row * 4ULL;
            if (batch_row < batch) {
                const unsigned long long index = batch_row * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q2_0_q8_1_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch != 1ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 127ULL) != 0ULL || format_id != 2U ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows || blockIdx.y != 0U) return;

    unsigned int activation_group = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int weight_block_in_pair = activation_group >> 1U;
    unsigned long long blocks_per_row = input_cols >> 6U;
    unsigned long long row_base = output_row * blocks_per_row * 18ULL;
    float sum = 0.0f;
    for (unsigned long long pair = 0ULL; pair < (blocks_per_row >> 1U); ++pair) {
        unsigned long long block =
            (pair << 1U) + (unsigned long long)weight_block_in_pair;
        unsigned long long base = row_base + block * 18ULL;
        float weight_scale = segment == 0U
            ? lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8U))
            : 0.0f;
        weight_scale = __shfl_sync(
            0xFFFFFFFFU, weight_scale, activation_group << 3U);

        unsigned int codes = (unsigned int)packed_weight[
            base + 2ULL +
            (unsigned long long)(activation_group & 1U) * 8ULL + segment
        ];
        unsigned int packed_weights =
            (unsigned int)(unsigned char)(signed char)((int)(codes & 0x03U) - 1) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 2U) & 0x03U) - 1) << 8U) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 4U) & 0x03U) - 1) << 16U) |
            ((unsigned int)(unsigned char)(signed char)((int)((codes >> 6U) & 0x03U) - 1) << 24U);
        unsigned long long activation_group_index =
            pair * 4ULL + (unsigned long long)activation_group;
        unsigned long long activation_offset =
            activation_group_index * 32ULL +
            (unsigned long long)(segment << 2U);
        int packed_activation = *(const int*)(q8 + activation_offset);
        sum += weight_scale * q8_scales[activation_group_index] *
            (float)lokai_packed_dp4a(
                (int)packed_weights, packed_activation, 0);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[output_row];
        output[output_row] = value;
    }
}

extern "C" __global__ void lokai_cuda_silu_multiply_pb1_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    unsigned long long value_count
) {
    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (gate == 0 || up == 0 || index >= value_count) return;
    float value = gate[index];
    gate[index] = (value / (1.0f + expf(-value))) * up[index];
}

extern "C" __global__ void lokai_cuda_packed_linear_q3_k_q8_1_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch == 0ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || format_id != 3U ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= output_rows || batch_row >= batch) return;

    unsigned int group = lane >> 2U;
    unsigned int segment = lane & 3U;
    unsigned int position = segment << 2U;
    unsigned int half = group >> 2U;
    unsigned int local_group = group & 3U;
    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 110ULL;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 110ULL;
        float d = 0.0f;
        int scale0 = 0;
        int scale1 = 0;
        if (segment == 0U) {
            d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 108ULL] |
                ((unsigned short)packed_weight[base + 109ULL] << 8U)
            );
            unsigned int a0 =
                (unsigned int)packed_weight[base + 96ULL] |
                ((unsigned int)packed_weight[base + 97ULL] << 8U) |
                ((unsigned int)packed_weight[base + 98ULL] << 16U) |
                ((unsigned int)packed_weight[base + 99ULL] << 24U);
            unsigned int a1 =
                (unsigned int)packed_weight[base + 100ULL] |
                ((unsigned int)packed_weight[base + 101ULL] << 8U) |
                ((unsigned int)packed_weight[base + 102ULL] << 16U) |
                ((unsigned int)packed_weight[base + 103ULL] << 24U);
            unsigned int a2 =
                (unsigned int)packed_weight[base + 104ULL] |
                ((unsigned int)packed_weight[base + 105ULL] << 8U) |
                ((unsigned int)packed_weight[base + 106ULL] << 16U) |
                ((unsigned int)packed_weight[base + 107ULL] << 24U);
            unsigned int scale_index = half * 8U + local_group * 2U;
            scale0 = lokai_packed_q3_k_scale(a0, a1, a2, scale_index) - 32;
            scale1 = lokai_packed_q3_k_scale(a0, a1, a2, scale_index + 1U) - 32;
        }
        unsigned int source_lane = group << 2U;
        d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
        scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
        scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);

        const unsigned char* hmask = packed_weight + base;
        const unsigned char* quants = packed_weight + base + 32ULL;
        unsigned int mask = 1U << (half * 4U + local_group);
        unsigned int weights0 = 0U;
        unsigned int weights1 = 0U;
#pragma unroll
        for (unsigned int index = 0U; index < 4U; ++index) {
            unsigned int hindex0 = position + index;
            unsigned int hindex1 = hindex0 + 16U;
            unsigned int qindex0 = half * 32U + hindex0;
            unsigned int qindex1 = half * 32U + hindex1;
            int low0 = (int)(((unsigned int)quants[qindex0] >> (local_group << 1U)) & 0x03U);
            int low1 = (int)(((unsigned int)quants[qindex1] >> (local_group << 1U)) & 0x03U);
            int value0 = low0 - (((unsigned int)hmask[hindex0] & mask) != 0U ? 0 : 4);
            int value1 = low1 - (((unsigned int)hmask[hindex1] & mask) != 0U ? 0 : 4);
            unsigned int shift = index << 3U;
            weights0 |= (unsigned int)(unsigned char)(signed char)value0 << shift;
            weights1 |= (unsigned int)(unsigned char)(signed char)value1 << shift;
        }
        unsigned long long activation_base = batch_row * input_cols +
            block * 256ULL + (unsigned long long)group * 32ULL + position;
        int activation0 = *(const int*)(q8 + activation_base);
        int activation1 = *(const int*)(q8 + activation_base + 16ULL);
        int dot0 = lokai_packed_dp4a((int)weights0, activation0, 0);
        int dot1 = lokai_packed_dp4a((int)weights1, activation1, 0);
        float activation_scale = q8_scales[
            batch_row * (input_cols >> 5ULL) +
            block * 8ULL + (unsigned long long)group
        ];
        sum += activation_scale * d *
            ((float)scale0 * (float)dot0 + (float)scale1 * (float)dot1);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        unsigned long long index = batch_row * output_rows + row;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

__device__ __forceinline__ float lokai_cuda_packed_q4_k_q8_1_row_dot(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned long long row,
    unsigned long long input_cols
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        unsigned int scale0 = 0U;
        unsigned int minimum0 = 0U;
        unsigned int scale1 = 0U;
        unsigned int minimum1 = 0U;
        if (segment == 0U) {
            d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8U)
            );
            dmin = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 2ULL] |
                ((unsigned short)packed_weight[base + 3ULL] << 8U)
            );
            const unsigned char* scales = packed_weight + base + 4ULL;
            unsigned int groups[2] = {group0, group1};
            unsigned int* scale_targets[2] = {&scale0, &scale1};
            unsigned int* minimum_targets[2] = {&minimum0, &minimum1};
#pragma unroll
            for (unsigned int target = 0U; target < 2U; ++target) {
                unsigned int group = groups[target];
                if (group < 4U) {
                    *scale_targets[target] = (unsigned int)(scales[group] & 0x3FU);
                    *minimum_targets[target] = (unsigned int)(scales[4U + group] & 0x3FU);
                } else {
                    unsigned int index = group - 4U;
                    unsigned int mixed = (unsigned int)scales[8U + index];
                    *scale_targets[target] =
                        (mixed & 0x0FU) | (((unsigned int)scales[index] >> 2U) & 0x30U);
                    *minimum_targets[target] =
                        (mixed >> 4U) | (((unsigned int)scales[4U + index] >> 2U) & 0x30U);
                }
            }
        }
        unsigned int source_lane = pair << 3U;
        d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, source_lane);
        scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
        minimum0 = __shfl_sync(0xFFFFFFFFU, minimum0, source_lane);
        scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);
        minimum1 = __shfl_sync(0xFFFFFFFFU, minimum1, source_lane);

        unsigned int packed_q4 = *(const unsigned int*)(
            packed_weight + base + 16ULL + (unsigned long long)pair * 32ULL + position
        );
        int q4_low = (int)(packed_q4 & 0x0F0F0F0FU);
        int q4_high = (int)((packed_q4 >> 4U) & 0x0F0F0F0FU);
        unsigned long long activation_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + position
        );
        int dot0 = lokai_packed_dp4a(q4_low, activation0, 0);
        int dot1 = lokai_packed_dp4a(q4_high, activation1, 0);
        int activation_sum0 = lokai_packed_dp4a(0x01010101, activation0, 0);
        int activation_sum1 = lokai_packed_dp4a(0x01010101, activation1, 0);
        float activation_scale0 = q8_scales[block * 8ULL + (unsigned long long)group0];
        float activation_scale1 = q8_scales[block * 8ULL + (unsigned long long)group1];
        sum += activation_scale0 *
            (d * (float)scale0 * (float)dot0 -
             dmin * (float)minimum0 * (float)activation_sum0);
        sum += activation_scale1 *
            (d * (float)scale1 * (float)dot1 -
             dmin * (float)minimum1 * (float)activation_sum1);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    return sum;
}

__device__ __forceinline__ float
lokai_cuda_packed_q4_k_q8_1_accumulate_weight_block(
    const unsigned char* __restrict__ packed_weight,
    unsigned long long payload_row_base,
    unsigned long long block,
    unsigned int pair,
    unsigned int segment,
    unsigned int position,
    unsigned int group0,
    unsigned int group1,
    int activation0,
    int activation1,
    int activation_sum0,
    int activation_sum1,
    float activation_scale0,
    float activation_scale1,
    float accumulator
) {
    unsigned long long base = payload_row_base + block * 144ULL;
    float d = 0.0f;
    float dmin = 0.0f;
    unsigned int scale0 = 0U;
    unsigned int minimum0 = 0U;
    unsigned int scale1 = 0U;
    unsigned int minimum1 = 0U;
    if (segment == 0U) {
        d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base] |
            ((unsigned short)packed_weight[base + 1ULL] << 8U)
        );
        dmin = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base + 2ULL] |
            ((unsigned short)packed_weight[base + 3ULL] << 8U)
        );
        const unsigned char* scales = packed_weight + base + 4ULL;
        unsigned int groups[2] = {group0, group1};
        unsigned int* scale_targets[2] = {&scale0, &scale1};
        unsigned int* minimum_targets[2] = {&minimum0, &minimum1};
#pragma unroll
        for (unsigned int target = 0U; target < 2U; ++target) {
            unsigned int group = groups[target];
            if (group < 4U) {
                *scale_targets[target] = (unsigned int)(scales[group] & 0x3FU);
                *minimum_targets[target] =
                    (unsigned int)(scales[4U + group] & 0x3FU);
            } else {
                unsigned int index = group - 4U;
                unsigned int mixed = (unsigned int)scales[8U + index];
                *scale_targets[target] =
                    (mixed & 0x0FU) |
                    (((unsigned int)scales[index] >> 2U) & 0x30U);
                *minimum_targets[target] =
                    (mixed >> 4U) |
                    (((unsigned int)scales[4U + index] >> 2U) & 0x30U);
            }
        }
    }
    unsigned int source_lane = pair << 3U;
    d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
    dmin = __shfl_sync(0xFFFFFFFFU, dmin, source_lane);
    scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
    minimum0 = __shfl_sync(0xFFFFFFFFU, minimum0, source_lane);
    scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);
    minimum1 = __shfl_sync(0xFFFFFFFFU, minimum1, source_lane);

    unsigned int packed_q4 = *(const unsigned int*)(
        packed_weight + base + 16ULL + (unsigned long long)pair * 32ULL + position
    );
    int q4_low = (int)(packed_q4 & 0x0F0F0F0FU);
    int q4_high = (int)((packed_q4 >> 4U) & 0x0F0F0F0FU);
    int dot0 = lokai_packed_dp4a(q4_low, activation0, 0);
    int dot1 = lokai_packed_dp4a(q4_high, activation1, 0);
    accumulator += activation_scale0 *
        (d * (float)scale0 * (float)dot0 -
         dmin * (float)minimum0 * (float)activation_sum0);
    accumulator += activation_scale1 *
        (d * (float)scale1 * (float)dot1 -
         dmin * (float)minimum1 * (float)activation_sum1);
    return accumulator;
}

__device__ __forceinline__ void lokai_cuda_packed_q4_k_q8_1_row_dot_pair(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned long long row,
    unsigned long long input_cols,
    float* __restrict__ gate_output,
    float* __restrict__ up_output
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float gate = 0.0f;
    float up = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long activation_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + position
        );
        int activation_sum0 = lokai_packed_dp4a(0x01010101, activation0, 0);
        int activation_sum1 = lokai_packed_dp4a(0x01010101, activation1, 0);
        float activation_scale0 =
            q8_scales[block * 8ULL + (unsigned long long)group0];
        float activation_scale1 =
            q8_scales[block * 8ULL + (unsigned long long)group1];
        gate = lokai_cuda_packed_q4_k_q8_1_accumulate_weight_block(
            gate_weight, payload_row_base, block, pair, segment, position,
            group0, group1, activation0, activation1, activation_sum0,
            activation_sum1, activation_scale0, activation_scale1, gate);
        up = lokai_cuda_packed_q4_k_q8_1_accumulate_weight_block(
            up_weight, payload_row_base, block, pair, segment, position,
            group0, group1, activation0, activation1, activation_sum0,
            activation_sum1, activation_scale0, activation_scale1, up);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate += __shfl_down_sync(0xFFFFFFFFU, gate, offset);
        up += __shfl_down_sync(0xFFFFFFFFU, up, offset);
    }
    *gate_output = gate;
    *up_output = up;
}

extern "C" __global__ void lokai_cuda_packed_linear_q4_k_q8_1_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch == 0ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || format_id != 4U ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= output_rows || batch_row >= batch) return;

    float sum = lokai_cuda_packed_q4_k_q8_1_row_dot(
        packed_weight,
        q8 + batch_row * input_cols,
        q8_scales + batch_row * (input_cols >> 5ULL),
        row,
        input_cols);
    if (lane == 0U) {
        float value = alpha * sum;
        unsigned long long index = batch_row * output_rows + row;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

__device__ __forceinline__ void lokai_cuda_packed_q4_k_scale_min(
    const unsigned char* __restrict__ scales,
    unsigned int group,
    unsigned int* __restrict__ scale,
    unsigned int* __restrict__ minimum
);

// Four adjacent projection rows share each activation fragment while the
// block divides K. The reduction order differs from the exact one-warp route.
extern "C" __global__ void lokai_cuda_packed_linear_q4_k_q8_1_mmvq_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch != 1ULL || output_rows == 0ULL || input_cols == 0ULL || input_cols % 256ULL != 0ULL ||
        format_id != 4U || blockDim.x != 128U || blockDim.y != 1U ||
        blockDim.z != 1U || blockIdx.y != 0U) {
        return;
    }

    const unsigned long long blocks_per_row = input_cols / 256ULL;
    constexpr unsigned int rows_per_block = 4U;
    const unsigned long long row0 =
        (unsigned long long)blockIdx.x * rows_per_block;
    if (row0 >= output_rows) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int fragment = tid & 15U;
    const unsigned int word = fragment & 3U;
    const unsigned int group0 = (fragment >> 2U) << 1U;
    const unsigned int group1 = group0 + 1U;
    float sums[rows_per_block] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned long long block = tid >> 4U;
         block < blocks_per_row;
         block += 8U) {
        const unsigned long long activation_base =
            (unsigned long long)block * 256ULL;
        const unsigned long long activation_word = (unsigned long long)word * 4ULL;
        const int activation00 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + activation_word);
        const int activation01 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL +
            activation_word + 16ULL);
        const int activation10 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + activation_word);
        const int activation11 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL +
            activation_word + 16ULL);
        const int activation_sum0 = lokai_packed_dp4a(
            0x01010101, activation01,
            lokai_packed_dp4a(0x01010101, activation00, 0));
        const int activation_sum1 = lokai_packed_dp4a(
            0x01010101, activation11,
            lokai_packed_dp4a(0x01010101, activation10, 0));
        const float activation_scale0 =
            q8_scales[(unsigned long long)block * 8ULL + group0];
        const float activation_scale1 =
            q8_scales[(unsigned long long)block * 8ULL + group1];

#pragma unroll
        for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
            const unsigned long long row = row0 + row_offset;
            if (row >= output_rows) continue;
            const unsigned long long base =
                (row * blocks_per_row + (unsigned long long)block) * 144ULL;
            const float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8U));
            const float dmin = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 2ULL] |
                ((unsigned short)packed_weight[base + 3ULL] << 8U));
            const unsigned char* scales = packed_weight + base + 4ULL;
            unsigned int scale0;
            unsigned int minimum0;
            unsigned int scale1;
            unsigned int minimum1;
            lokai_cuda_packed_q4_k_scale_min(scales, group0, &scale0, &minimum0);
            lokai_cuda_packed_q4_k_scale_min(scales, group1, &scale1, &minimum1);
            const unsigned long long q4_word =
                base + 16ULL + (unsigned long long)group0 * 16ULL +
                (unsigned long long)word * 4ULL;
            const unsigned int packed0 =
                *(const unsigned int*)(packed_weight + q4_word);
            const unsigned int packed1 =
                *(const unsigned int*)(packed_weight + q4_word + 16ULL);
            const int dot0 = lokai_packed_dp4a(
                (int)((packed1 & 0x0F0F0F0FU)), activation01,
                lokai_packed_dp4a(
                    (int)(packed0 & 0x0F0F0F0FU), activation00, 0));
            const int dot1 = lokai_packed_dp4a(
                (int)((packed1 >> 4U) & 0x0F0F0F0FU), activation11,
                lokai_packed_dp4a(
                    (int)((packed0 >> 4U) & 0x0F0F0F0FU), activation10, 0));
            sums[row_offset] += activation_scale0 *
                (d * (float)scale0 * (float)dot0 -
                 dmin * (float)minimum0 * (float)activation_sum0);
            sums[row_offset] += activation_scale1 *
                (d * (float)scale1 * (float)dot1 -
                 dmin * (float)minimum1 * (float)activation_sum1);
        }
    }

    __shared__ float partial[3][rows_per_block][32];
    if (warp > 0U) {
#pragma unroll
        for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
            partial[warp - 1U][row_offset][lane] = sums[row_offset];
        }
    }
    __syncthreads();
    if (warp > 0U) return;

#pragma unroll
    for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 3U; ++source_warp) {
            sums[row_offset] += partial[source_warp][row_offset][lane];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sums[row_offset] +=
                __shfl_down_sync(0xFFFFFFFFU, sums[row_offset], offset);
        }
        if (lane == 0U && row0 + row_offset < output_rows) {
            const unsigned long long row = row0 + row_offset;
            float value = alpha * sums[row_offset];
            if (beta != 0.0f) value += beta * output[row];
            output[row] = value;
        }
    }
}

__device__ __forceinline__ float lokai_cuda_packed_q4_k_q8_1_parallel_k_lane_dot(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned long long row,
    unsigned long long input_cols,
    unsigned int block_start,
    unsigned int block_stride
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    float sum = 0.0f;
    for (unsigned long long block = (unsigned long long)block_start;
         block < blocks_per_row;
         block += (unsigned long long)block_stride) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        unsigned int scale0 = 0U;
        unsigned int minimum0 = 0U;
        unsigned int scale1 = 0U;
        unsigned int minimum1 = 0U;
        if (segment == 0U) {
            d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8U)
            );
            dmin = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 2ULL] |
                ((unsigned short)packed_weight[base + 3ULL] << 8U)
            );
            const unsigned char* scales = packed_weight + base + 4ULL;
            unsigned int groups[2] = {group0, group1};
            unsigned int* scale_targets[2] = {&scale0, &scale1};
            unsigned int* minimum_targets[2] = {&minimum0, &minimum1};
#pragma unroll
            for (unsigned int target = 0U; target < 2U; ++target) {
                unsigned int group = groups[target];
                if (group < 4U) {
                    *scale_targets[target] = (unsigned int)(scales[group] & 0x3FU);
                    *minimum_targets[target] = (unsigned int)(scales[4U + group] & 0x3FU);
                } else {
                    unsigned int index = group - 4U;
                    unsigned int mixed = (unsigned int)scales[8U + index];
                    *scale_targets[target] =
                        (mixed & 0x0FU) | (((unsigned int)scales[index] >> 2U) & 0x30U);
                    *minimum_targets[target] =
                        (mixed >> 4U) | (((unsigned int)scales[4U + index] >> 2U) & 0x30U);
                }
            }
        }
        unsigned int source_lane = pair << 3U;
        d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, source_lane);
        scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
        minimum0 = __shfl_sync(0xFFFFFFFFU, minimum0, source_lane);
        scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);
        minimum1 = __shfl_sync(0xFFFFFFFFU, minimum1, source_lane);

        unsigned int packed_q4 = *(const unsigned int*)(
            packed_weight + base + 16ULL + (unsigned long long)pair * 32ULL + position
        );
        int q4_low = (int)(packed_q4 & 0x0F0F0F0FU);
        int q4_high = (int)((packed_q4 >> 4U) & 0x0F0F0F0FU);
        unsigned long long activation_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + position
        );
        int dot0 = lokai_packed_dp4a(q4_low, activation0, 0);
        int dot1 = lokai_packed_dp4a(q4_high, activation1, 0);
        int activation_sum0 = lokai_packed_dp4a(0x01010101, activation0, 0);
        int activation_sum1 = lokai_packed_dp4a(0x01010101, activation1, 0);
        float activation_scale0 = q8_scales[block * 8ULL + (unsigned long long)group0];
        float activation_scale1 = q8_scales[block * 8ULL + (unsigned long long)group1];
        sum += activation_scale0 *
            (d * (float)scale0 * (float)dot0 -
             dmin * (float)minimum0 * (float)activation_sum0);
        sum += activation_scale1 *
            (d * (float)scale1 * (float)dot1 -
             dmin * (float)minimum1 * (float)activation_sum1);
    }
    return sum;
}

__device__ __forceinline__ void lokai_cuda_packed_q4_k_q8_1_block_terms(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned long long row,
    unsigned long long blocks_per_row,
    unsigned long long block,
    float* __restrict__ activation_scale0_out,
    float* __restrict__ inner0_out,
    float* __restrict__ activation_scale1_out,
    float* __restrict__ inner1_out
) {
    unsigned int lane = threadIdx.x & 31U;
    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long base = (row * blocks_per_row + block) * 144ULL;
    float d = 0.0f;
    float dmin = 0.0f;
    unsigned int scale0 = 0U;
    unsigned int minimum0 = 0U;
    unsigned int scale1 = 0U;
    unsigned int minimum1 = 0U;
    if (segment == 0U) {
        d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base] |
            ((unsigned short)packed_weight[base + 1ULL] << 8U)
        );
        dmin = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base + 2ULL] |
            ((unsigned short)packed_weight[base + 3ULL] << 8U)
        );
        const unsigned char* scales = packed_weight + base + 4ULL;
        unsigned int groups[2] = {group0, group1};
        unsigned int* scale_targets[2] = {&scale0, &scale1};
        unsigned int* minimum_targets[2] = {&minimum0, &minimum1};
#pragma unroll
        for (unsigned int target = 0U; target < 2U; ++target) {
            unsigned int group = groups[target];
            if (group < 4U) {
                *scale_targets[target] = (unsigned int)(scales[group] & 0x3FU);
                *minimum_targets[target] = (unsigned int)(scales[4U + group] & 0x3FU);
            } else {
                unsigned int index = group - 4U;
                unsigned int mixed = (unsigned int)scales[8U + index];
                *scale_targets[target] =
                    (mixed & 0x0FU) | (((unsigned int)scales[index] >> 2U) & 0x30U);
                *minimum_targets[target] =
                    (mixed >> 4U) | (((unsigned int)scales[4U + index] >> 2U) & 0x30U);
            }
        }
    }
    unsigned int source_lane = pair << 3U;
    d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
    dmin = __shfl_sync(0xFFFFFFFFU, dmin, source_lane);
    scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
    minimum0 = __shfl_sync(0xFFFFFFFFU, minimum0, source_lane);
    scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);
    minimum1 = __shfl_sync(0xFFFFFFFFU, minimum1, source_lane);

    unsigned int packed_q4 = *(const unsigned int*)(
        packed_weight + base + 16ULL + (unsigned long long)pair * 32ULL + position
    );
    int q4_low = (int)(packed_q4 & 0x0F0F0F0FU);
    int q4_high = (int)((packed_q4 >> 4U) & 0x0F0F0F0FU);
    unsigned long long activation_base = block << 8U;
    int activation0 = *(const int*)(
        q8 + activation_base + (unsigned long long)group0 * 32ULL + position
    );
    int activation1 = *(const int*)(
        q8 + activation_base + (unsigned long long)group1 * 32ULL + position
    );
    int dot0 = lokai_packed_dp4a(q4_low, activation0, 0);
    int dot1 = lokai_packed_dp4a(q4_high, activation1, 0);
    int activation_sum0 = lokai_packed_dp4a(0x01010101, activation0, 0);
    int activation_sum1 = lokai_packed_dp4a(0x01010101, activation1, 0);
    *activation_scale0_out = q8_scales[block * 8ULL + (unsigned long long)group0];
    *activation_scale1_out = q8_scales[block * 8ULL + (unsigned long long)group1];
    *inner0_out = d * (float)scale0 * (float)dot0 -
        dmin * (float)minimum0 * (float)activation_sum0;
    *inner1_out = d * (float)scale1 * (float)dot1 -
        dmin * (float)minimum1 * (float)activation_sum1;
}

extern "C" __global__ void lokai_cuda_packed_linear_q4_k_q8_1_parallel_k_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch != 1ULL || output_rows != 2560ULL || input_cols != 6144ULL ||
        alpha != 1.0f || beta != 0.0f || format_id != 4U ||
        blockDim.x != 128U || blockDim.y != 1U || blockDim.z != 1U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= output_rows || blockIdx.y != 0U || warp >= 4U) return;

    constexpr unsigned int blocks_per_row = 24U;
    __shared__ float terms[blocks_per_row][128];
    for (unsigned int block = warp; block < blocks_per_row; block += 4U) {
        float activation_scale0;
        float inner0;
        float activation_scale1;
        float inner1;
        lokai_cuda_packed_q4_k_q8_1_block_terms(
            packed_weight,
            q8,
            q8_scales,
            row,
            blocks_per_row,
            block,
            &activation_scale0,
            &inner0,
            &activation_scale1,
            &inner1
        );
        terms[block][lane * 4U] = activation_scale0;
        terms[block][lane * 4U + 1U] = inner0;
        terms[block][lane * 4U + 2U] = activation_scale1;
        terms[block][lane * 4U + 3U] = inner1;
    }
    __syncthreads();
    if (warp > 0U) return;
    float sum = 0.0f;
#pragma unroll 1
    for (unsigned int block = 0U; block < blocks_per_row; ++block) {
        sum += terms[block][lane * 4U] * terms[block][lane * 4U + 1U];
        sum += terms[block][lane * 4U + 2U] * terms[block][lane * 4U + 3U];
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) output[row] = sum;
}

// Four warps cover the ten Q4_K blocks of one native Flash Next linear-
// attention input row. Terms are replayed by warp zero in block order so this
// keeps the accepted one-warp accumulation and reduction order exactly.
extern "C" __global__ void
lokai_cuda_packed_flat_attention_q4_k_q8_cooperative_projection_group_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned int format0,
    unsigned int format1,
    unsigned int format2,
    unsigned int format3,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long input_cols,
    unsigned int q2_q8_enabled,
    unsigned int q3_q8_enabled,
    unsigned int q4_q8_enabled,
    unsigned int iq4_q8_enabled,
    unsigned int q3_warp_rows_enabled,
    unsigned long long batch
) {
    (void)input;
    (void)q2_q8_enabled;
    (void)q3_q8_enabled;
    (void)iq4_q8_enabled;
    (void)q3_warp_rows_enabled;
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        q8 == 0 || q8_scales == 0 || output == 0 ||
        format0 != 4U || format1 != 4U || format2 != 4U || format3 != 4U ||
        rows0 != 10240ULL || rows1 != 6144ULL || rows2 != 48ULL || rows3 != 48ULL ||
        input_cols != 2560ULL || batch == 0ULL || q4_q8_enabled == 0U ||
        blockDim.x != 128U || blockDim.y != 1U || blockDim.z != 1U ||
        (unsigned long long)blockIdx.y >= batch) {
        return;
    }

    constexpr unsigned int blocks_per_row = 10U;
    const unsigned long long boundary1 = rows0 + rows1;
    const unsigned long long boundary2 = boundary1 + rows2;
    const unsigned long long total_rows = boundary2 + rows3;
    const unsigned long long logical_row = (unsigned long long)blockIdx.x;
    if (logical_row >= total_rows) return;
    const unsigned long long batch_row = (unsigned long long)blockIdx.y;
    q8 += batch_row * input_cols;
    q8_scales += batch_row * (input_cols >> 5ULL);

    const unsigned char* packed_weight;
    unsigned long long output_row;
    unsigned long long output_base;
    unsigned long long projection_rows;
    if (logical_row < rows0) {
        packed_weight = weight0;
        output_row = logical_row;
        output_base = 0ULL;
        projection_rows = rows0;
    } else if (logical_row < boundary1) {
        packed_weight = weight1;
        output_row = logical_row - rows0;
        output_base = batch * rows0;
        projection_rows = rows1;
    } else if (logical_row < boundary2) {
        packed_weight = weight2;
        output_row = logical_row - boundary1;
        output_base = batch * boundary1;
        projection_rows = rows2;
    } else {
        packed_weight = weight3;
        output_row = logical_row - boundary2;
        output_base = batch * boundary2;
        projection_rows = rows3;
    }

    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    __shared__ float terms[blocks_per_row][128];
    for (unsigned int block = warp; block < blocks_per_row; block += 4U) {
        float activation_scale0;
        float inner0;
        float activation_scale1;
        float inner1;
        lokai_cuda_packed_q4_k_q8_1_block_terms(
            packed_weight,
            q8,
            q8_scales,
            output_row,
            blocks_per_row,
            block,
            &activation_scale0,
            &inner0,
            &activation_scale1,
            &inner1
        );
        terms[block][lane * 4U] = activation_scale0;
        terms[block][lane * 4U + 1U] = inner0;
        terms[block][lane * 4U + 2U] = activation_scale1;
        terms[block][lane * 4U + 3U] = inner1;
    }
    __syncthreads();
    if (warp > 0U) return;

    float sum = 0.0f;
#pragma unroll 1
    for (unsigned int block = 0U; block < blocks_per_row; ++block) {
        sum += terms[block][lane * 4U] * terms[block][lane * 4U + 1U];
        sum += terms[block][lane * 4U + 2U] * terms[block][lane * 4U + 3U];
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        output[output_base + batch_row * projection_rows + output_row] = sum;
    }
}

__device__ __forceinline__ void lokai_cuda_packed_q4_k_scale_min(
    const unsigned char* __restrict__ scales,
    unsigned int group,
    unsigned int* __restrict__ scale,
    unsigned int* __restrict__ minimum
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

// Row tiles share activation loads; each row retains the existing MMVQ order.
#define LOKAI_FLAT_Q4_PARAMS \
    const unsigned char* __restrict__ weight0, const unsigned char* __restrict__ weight1, \
    const unsigned char* __restrict__ weight2, const unsigned char* __restrict__ weight3, \
    const float* __restrict__ input, const signed char* __restrict__ q8, \
    const float* __restrict__ q8_scales, float* __restrict__ output, \
    unsigned int format0, unsigned int format1, unsigned int format2, unsigned int format3, \
    unsigned long long rows0, unsigned long long rows1, unsigned long long rows2, \
    unsigned long long rows3, unsigned long long input_cols, unsigned int q2_q8_enabled, \
    unsigned int q3_q8_enabled, unsigned int q4_q8_enabled, unsigned int iq4_q8_enabled, \
    unsigned int q3_warp_rows_enabled, unsigned long long batch, \
    const unsigned int* metadata0, const unsigned int* metadata1, \
    const unsigned int* metadata2, const unsigned int* metadata3
#define LOKAI_FLAT_Q4_FORWARD \
    weight0, weight1, weight2, weight3, input, q8, q8_scales, output, \
    format0, format1, format2, format3, rows0, rows1, rows2, rows3, input_cols, \
    q2_q8_enabled, q3_q8_enabled, q4_q8_enabled, iq4_q8_enabled, q3_warp_rows_enabled, \
    batch, metadata0, metadata1, metadata2, metadata3

template<unsigned int ROWS_PER_BLOCK>
__device__ __forceinline__ void lokai_flat_q4_mmvq_group(LOKAI_FLAT_Q4_PARAMS) {
    (void)input;
    (void)q2_q8_enabled;
    (void)q3_q8_enabled;
    (void)iq4_q8_enabled;
    (void)q3_warp_rows_enabled;
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        q8 == 0 || q8_scales == 0 || output == 0 ||
        format0 != 4U || format1 != 4U || format2 != 4U || format3 != 4U ||
        rows0 != 10240ULL || rows1 != 6144ULL || rows2 != 48ULL || rows3 != 48ULL ||
        input_cols != 2560ULL || batch == 0ULL || q4_q8_enabled == 0U ||
        blockDim.x != 128U || blockDim.y != 1U || blockDim.z != 1U ||
        (unsigned long long)blockIdx.y >= batch) {
        return;
    }

    constexpr unsigned int blocks_per_row = 10U;
    constexpr unsigned int rows_per_block = ROWS_PER_BLOCK;
    const unsigned long long boundary1 = rows0 + rows1;
    const unsigned long long boundary2 = boundary1 + rows2;
    const unsigned long long total_rows = boundary2 + rows3;
    const unsigned long long logical_row0 =
        (unsigned long long)blockIdx.x * rows_per_block;
    if (logical_row0 + rows_per_block > total_rows) return;
    const unsigned long long batch_row = (unsigned long long)blockIdx.y;
    q8 += batch_row * input_cols;
    q8_scales += batch_row * (input_cols >> 5ULL);

    const unsigned char* packed_weight;
    const unsigned int* prepared_metadata;
    unsigned long long output_row0;
    unsigned long long output_base;
    unsigned long long projection_rows;
    if (logical_row0 < rows0) {
        packed_weight = weight0;
        prepared_metadata = metadata0;
        output_row0 = logical_row0;
        output_base = 0ULL;
        projection_rows = rows0;
    } else if (logical_row0 < boundary1) {
        packed_weight = weight1;
        prepared_metadata = metadata1;
        output_row0 = logical_row0 - rows0;
        output_base = batch * rows0;
        projection_rows = rows1;
    } else if (logical_row0 < boundary2) {
        packed_weight = weight2;
        prepared_metadata = metadata2;
        output_row0 = logical_row0 - boundary1;
        output_base = batch * boundary1;
        projection_rows = rows2;
    } else {
        packed_weight = weight3;
        prepared_metadata = metadata3;
        output_row0 = logical_row0 - boundary2;
        output_base = batch * boundary2;
        projection_rows = rows3;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int fragment = tid & 15U;
    const unsigned int word = fragment & 3U;
    const unsigned int group0 = (fragment >> 2U) << 1U;
    const unsigned int group1 = group0 + 1U;
    float sums[rows_per_block] = {0.0f};

    for (unsigned int block = tid >> 4U;
         block < blocks_per_row;
         block += 8U) {
        const unsigned long long activation_base =
            (unsigned long long)block * 256ULL;
        const unsigned long long activation_word = (unsigned long long)word * 4ULL;
        const int activation00 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + activation_word);
        const int activation01 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL +
            activation_word + 16ULL);
        const int activation10 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + activation_word);
        const int activation11 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL +
            activation_word + 16ULL);
        const int activation_sum0 = lokai_packed_dp4a(
            0x01010101, activation01,
            lokai_packed_dp4a(0x01010101, activation00, 0));
        const int activation_sum1 = lokai_packed_dp4a(
            0x01010101, activation11,
            lokai_packed_dp4a(0x01010101, activation10, 0));
        const float activation_scale0 =
            q8_scales[(unsigned long long)block * 8ULL + group0];
        const float activation_scale1 =
            q8_scales[(unsigned long long)block * 8ULL + group1];

#pragma unroll
        for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
            const unsigned long long row = output_row0 + row_offset;
            const unsigned long long base =
                (row * blocks_per_row + (unsigned long long)block) * 144ULL;
            float d, dmin;
            unsigned int scale0;
            unsigned int minimum0;
            unsigned int scale1;
            unsigned int minimum1;
            if (prepared_metadata != 0) {
                const unsigned long long meta = (row * blocks_per_row + block) * 6ULL;
                d = __uint_as_float(prepared_metadata[meta]);
                dmin = __uint_as_float(prepared_metadata[meta + 1ULL]);
                const unsigned int sm = prepared_metadata[meta + 2ULL + group0 / 2U];
                scale0 = sm & 255U;
                minimum0 = (sm >> 8U) & 255U;
                scale1 = (sm >> 16U) & 255U;
                minimum1 = sm >> 24U;
            } else {
                d = lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base] |
                    ((unsigned short)packed_weight[base + 1ULL] << 8U));
                dmin = lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base + 2ULL] |
                    ((unsigned short)packed_weight[base + 3ULL] << 8U));
                const unsigned char* scales = packed_weight + base + 4ULL;
                lokai_cuda_packed_q4_k_scale_min(scales, group0, &scale0, &minimum0);
                lokai_cuda_packed_q4_k_scale_min(scales, group1, &scale1, &minimum1);
            }
            const unsigned long long q4_word =
                base + 16ULL + (unsigned long long)group0 * 16ULL +
                (unsigned long long)word * 4ULL;
            const unsigned int packed0 =
                *(const unsigned int*)(packed_weight + q4_word);
            const unsigned int packed1 =
                *(const unsigned int*)(packed_weight + q4_word + 16ULL);
            const int q4_low0 = (int)(packed0 & 0x0F0F0F0FU);
            const int q4_low1 = (int)(packed1 & 0x0F0F0F0FU);
            const int q4_high0 = (int)((packed0 >> 4U) & 0x0F0F0F0FU);
            const int q4_high1 = (int)((packed1 >> 4U) & 0x0F0F0F0FU);
            const int dot0 = lokai_packed_dp4a(
                q4_low1, activation01,
                lokai_packed_dp4a(q4_low0, activation00, 0));
            const int dot1 = lokai_packed_dp4a(
                q4_high1, activation11,
                lokai_packed_dp4a(q4_high0, activation10, 0));
            sums[row_offset] += activation_scale0 *
                (d * (float)scale0 * (float)dot0 -
                 dmin * (float)minimum0 * (float)activation_sum0);
            sums[row_offset] += activation_scale1 *
                (d * (float)scale1 * (float)dot1 -
                 dmin * (float)minimum1 * (float)activation_sum1);
        }
    }

    __shared__ float partial[3][rows_per_block][32];
    if (warp > 0U) {
#pragma unroll
        for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
            partial[warp - 1U][row_offset][lane] = sums[row_offset];
        }
    }
    __syncthreads();
    if (warp > 0U) return;

#pragma unroll
    for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 3U; ++source_warp) {
            sums[row_offset] += partial[source_warp][row_offset][lane];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sums[row_offset] +=
                __shfl_down_sync(0xFFFFFFFFU, sums[row_offset], offset);
        }
        if (lane == 0U) {
            output[
                output_base + batch_row * projection_rows +
                output_row0 + (unsigned long long)row_offset
            ] = sums[row_offset];
        }
    }
}

#define LOKAI_FLAT_Q4_KERNEL(NAME, ROWS) \
    extern "C" __global__ void NAME(LOKAI_FLAT_Q4_PARAMS) { \
        lokai_flat_q4_mmvq_group<ROWS>(LOKAI_FLAT_Q4_FORWARD); \
    }
LOKAI_FLAT_Q4_KERNEL(lokai_cuda_packed_flat_attention_q4_k_q8_mmvq_projection_group_pb1_f32, 4)
LOKAI_FLAT_Q4_KERNEL(lokai_cuda_packed_flat_attention_q4_k_q8_mmvq_tile1_pb1_f32, 1)
LOKAI_FLAT_Q4_KERNEL(lokai_cuda_packed_flat_attention_q4_k_q8_mmvq_tile2_pb1_f32, 2)
LOKAI_FLAT_Q4_KERNEL(lokai_cuda_packed_flat_attention_q4_k_q8_mmvq_tile8_pb1_f32, 8)
LOKAI_FLAT_Q4_KERNEL(lokai_cuda_packed_flat_attention_q4_k_q8_mmvq_tile16_pb1_f32, 16)
#undef LOKAI_FLAT_Q4_KERNEL
#undef LOKAI_FLAT_Q4_FORWARD
#undef LOKAI_FLAT_Q4_PARAMS

extern "C" __global__ void lokai_cuda_packed_q4_k_q8_1_gate_up_silu_pb1_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const unsigned char* __restrict__ output_gate_weight,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    float* __restrict__ output_gate,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int fuse_output_gate
) {
    if (gate_weight == 0 || up_weight == 0 || q8 == 0 || q8_scales == 0 ||
        activated == 0 || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || blockDim.x < 32U ||
        (blockDim.x & 31U) != 0U) return;
    if (fuse_output_gate != 0U &&
        (output_gate_weight == 0 || input == 0 || output_gate == 0)) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (blockIdx.y != 0U || row > output_rows ||
        (row == output_rows && fuse_output_gate == 0U)) return;

    if (row == output_rows) {
        float sum = 0.0f;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long block_id = column >> 8U;
            unsigned int inblock = (unsigned int)(column & 255ULL);
            sum += input[column] *
                lokai_packed_k_value(4U, output_gate_weight, block_id, inblock);
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) output_gate[0] = sum;
        return;
    }

    float gate = lokai_cuda_packed_q4_k_q8_1_row_dot(
        gate_weight, q8, q8_scales, row, input_cols);
    float up = lokai_cuda_packed_q4_k_q8_1_row_dot(
        up_weight, q8, q8_scales, row, input_cols);
    if (lane == 0U) {
        activated[row] = (gate / (1.0f + expf(-gate))) * up;
    }
}

extern "C" __global__ void
lokai_cuda_packed_q4_k_q8_1_gate_up_silu_cached_output_gate_pb1_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const unsigned char* __restrict__ output_gate_weight,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    float* __restrict__ output_gate,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int fuse_output_gate
) {
    if (gate_weight == 0 || up_weight == 0 || q8 == 0 || q8_scales == 0 ||
        activated == 0 || output_rows != 640ULL || input_cols != 2560ULL ||
        blockDim.x != 128U || blockIdx.y != 0U) return;
    if (fuse_output_gate != 0U &&
        (output_gate_weight == 0 || input == 0 || output_gate == 0)) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp;
    if (row > output_rows || (row == output_rows && fuse_output_gate == 0U)) return;

    if (row == output_rows) {
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned long long block = 0ULL; block < 10ULL; ++block) {
            unsigned long long base = block * 144ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)output_gate_weight[base] |
                ((unsigned short)output_gate_weight[base + 1ULL] << 8U)
            );
            float dmin = lokai_packed_f16_to_f32(
                (unsigned short)output_gate_weight[base + 2ULL] |
                ((unsigned short)output_gate_weight[base + 3ULL] << 8U)
            );
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int inblock = group * 32U + lane;
                unsigned long long column = block * 256ULL + inblock;
                sum += input[column] * lokai_packed_q4_k_value(
                    output_gate_weight, base, inblock, d, dmin);
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) output_gate[0] = sum;
        return;
    }

    float gate;
    float up;
    lokai_cuda_packed_q4_k_q8_1_row_dot_pair(
        gate_weight, up_weight, q8, q8_scales, row, input_cols, &gate, &up);
    if (lane == 0U) {
        activated[row] = (gate / (1.0f + expf(-gate))) * up;
    }
}

// Grid Y carries independent prompt rows while each row preserves the exact
// PB1 Q8 dot-product and warp-reduction order used by the decode kernel.
extern "C" __global__ void
lokai_cuda_packed_q4_k_q8_1_gate_up_silu_cached_output_gate_rows_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const unsigned char* __restrict__ output_gate_weight,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    float* __restrict__ output_gate,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int fuse_output_gate
) {
    if (gate_weight == 0 || up_weight == 0 || q8 == 0 || q8_scales == 0 ||
        activated == 0 || batch == 0ULL || output_rows != 640ULL ||
        input_cols != 2560ULL || blockDim.x != 128U || blockIdx.y >= batch) return;
    if (fuse_output_gate != 0U &&
        (output_gate_weight == 0 || input == 0 || output_gate == 0)) return;

    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    const float* input_row = input + batch_row * input_cols;
    const signed char* q8_row = q8 + batch_row * input_cols;
    const float* q8_scale_row = q8_scales + batch_row * (input_cols >> 5U);
    float* activated_row = activated + batch_row * output_rows;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp;
    if (row > output_rows || (row == output_rows && fuse_output_gate == 0U)) return;

    if (row == output_rows) {
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned long long block = 0ULL; block < 10ULL; ++block) {
            unsigned long long base = block * 144ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)output_gate_weight[base] |
                ((unsigned short)output_gate_weight[base + 1ULL] << 8U)
            );
            float dmin = lokai_packed_f16_to_f32(
                (unsigned short)output_gate_weight[base + 2ULL] |
                ((unsigned short)output_gate_weight[base + 3ULL] << 8U)
            );
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int inblock = group * 32U + lane;
                unsigned long long column = block * 256ULL + inblock;
                sum += input_row[column] * lokai_packed_q4_k_value(
                    output_gate_weight, base, inblock, d, dmin);
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) output_gate[batch_row] = sum;
        return;
    }

    float gate;
    float up;
    lokai_cuda_packed_q4_k_q8_1_row_dot_pair(
        gate_weight, up_weight, q8_row, q8_scale_row, row, input_cols, &gate, &up);
    if (lane == 0U) {
        activated_row[row] = (gate / (1.0f + expf(-gate))) * up;
    }
}

extern "C" __global__ void lokai_cuda_packed_q4_k_q8_1_gate_up_silu_parallel_pb1_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const unsigned char* __restrict__ output_gate_weight,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    float* __restrict__ output_gate,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int fuse_output_gate
) {
    if (gate_weight == 0 || up_weight == 0 || q8 == 0 || q8_scales == 0 ||
        activated == 0 || output_rows != 640ULL || input_cols != 2560ULL ||
        blockDim.x != 128U || blockIdx.y != 0U) return;
    if (fuse_output_gate != 0U &&
        (output_gate_weight == 0 || input == 0 || output_gate == 0)) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long pair_blocks = output_rows >> 1U;
    if ((unsigned long long)blockIdx.x > pair_blocks) return;

    if ((unsigned long long)blockIdx.x == pair_blocks) {
        if (fuse_output_gate == 0U || warp != 0U) return;
        float sum = 0.0f;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long block_id = column >> 8U;
            unsigned int inblock = (unsigned int)(column & 255ULL);
            sum += input[column] *
                lokai_packed_k_value(4U, output_gate_weight, block_id, inblock);
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) output_gate[0] = sum;
        return;
    }

    unsigned int row_in_block = warp >> 1U;
    unsigned int projection = warp & 1U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * 2ULL + (unsigned long long)row_in_block;
    float value = lokai_cuda_packed_q4_k_q8_1_row_dot(
        projection == 0U ? gate_weight : up_weight,
        q8,
        q8_scales,
        row,
        input_cols
    );
    __shared__ float gate_values[2];
    __shared__ float up_values[2];
    if (lane == 0U) {
        if (projection == 0U) gate_values[row_in_block] = value;
        else up_values[row_in_block] = value;
    }
    __syncthreads();
    if (projection == 0U && lane == 0U) {
        float gate = gate_values[row_in_block];
        activated[row] = (gate / (1.0f + expf(-gate))) * up_values[row_in_block];
    }
}

__device__ __forceinline__ float lokai_cuda_packed_q4_k_q8_fragment16_weight_dot(
    const unsigned char* __restrict__ packed_weight,
    unsigned long long row,
    unsigned int blocks_per_row,
    unsigned int block,
    unsigned int word,
    unsigned int group0,
    unsigned int group1,
    int activation00,
    int activation01,
    int activation10,
    int activation11,
    int activation_sum0,
    int activation_sum1,
    float activation_scale0,
    float activation_scale1
) {
    const unsigned long long base =
        (row * (unsigned long long)blocks_per_row + (unsigned long long)block) * 144ULL;
    const float d = lokai_packed_f16_to_f32(
        (unsigned short)packed_weight[base] |
        ((unsigned short)packed_weight[base + 1ULL] << 8U));
    const float dmin = lokai_packed_f16_to_f32(
        (unsigned short)packed_weight[base + 2ULL] |
        ((unsigned short)packed_weight[base + 3ULL] << 8U));
    const unsigned char* scales = packed_weight + base + 4ULL;
    unsigned int scale0;
    unsigned int minimum0;
    unsigned int scale1;
    unsigned int minimum1;
    lokai_cuda_packed_q4_k_scale_min(scales, group0, &scale0, &minimum0);
    lokai_cuda_packed_q4_k_scale_min(scales, group1, &scale1, &minimum1);
    const unsigned long long q4_word =
        base + 16ULL + (unsigned long long)group0 * 16ULL +
        (unsigned long long)word * 4ULL;
    const unsigned int packed0 = *(const unsigned int*)(packed_weight + q4_word);
    const unsigned int packed1 =
        *(const unsigned int*)(packed_weight + q4_word + 16ULL);
    const int q4_low0 = (int)(packed0 & 0x0F0F0F0FU);
    const int q4_low1 = (int)(packed1 & 0x0F0F0F0FU);
    const int q4_high0 = (int)((packed0 >> 4U) & 0x0F0F0F0FU);
    const int q4_high1 = (int)((packed1 >> 4U) & 0x0F0F0F0FU);
    const int dot0 = lokai_packed_dp4a(
        q4_low1, activation01,
        lokai_packed_dp4a(q4_low0, activation00, 0));
    const int dot1 = lokai_packed_dp4a(
        q4_high1, activation11,
        lokai_packed_dp4a(q4_high0, activation10, 0));
    return activation_scale0 *
            (d * (float)scale0 * (float)dot0 -
             dmin * (float)minimum0 * (float)activation_sum0) +
        activation_scale1 *
            (d * (float)scale1 * (float)dot1 -
             dmin * (float)minimum1 * (float)activation_sum1);
}

extern "C" __global__ void lokai_cuda_packed_q4_k_q8_1_gate_up_silu_mmvq_pb1_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const unsigned char* __restrict__ output_gate_weight,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ activated,
    float* __restrict__ output_gate,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int fuse_output_gate
) {
    if (gate_weight == 0 || up_weight == 0 || q8 == 0 || q8_scales == 0 ||
        activated == 0 || output_rows != 640ULL || input_cols != 2560ULL ||
        blockDim.x != 128U || blockIdx.y != 0U) return;
    if (fuse_output_gate != 0U &&
        (output_gate_weight == 0 || input == 0 || output_gate == 0)) return;

    constexpr unsigned int blocks_per_row = 10U;
    constexpr unsigned int rows_per_block = 4U;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int row_blocks = (unsigned int)(output_rows / rows_per_block);
    if (blockIdx.x > row_blocks) return;

    if (blockIdx.x == row_blocks) {
        if (fuse_output_gate == 0U || warp != 0U) return;
        float sum = 0.0f;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long block_id = column >> 8U;
            unsigned int inblock = (unsigned int)(column & 255ULL);
            sum += input[column] *
                lokai_packed_k_value(4U, output_gate_weight, block_id, inblock);
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) output_gate[0] = sum;
        return;
    }

    const unsigned int fragment = tid & 15U;
    const unsigned int word = fragment & 3U;
    const unsigned int group0 = (fragment >> 2U) << 1U;
    const unsigned int group1 = group0 + 1U;
    const unsigned long long row0 =
        (unsigned long long)blockIdx.x * rows_per_block;
    float gate_sums[rows_per_block] = {0.0f, 0.0f, 0.0f, 0.0f};
    float up_sums[rows_per_block] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int block = tid >> 4U;
         block < blocks_per_row;
         block += 8U) {
        const unsigned long long activation_base =
            (unsigned long long)block * 256ULL;
        const unsigned long long activation_word = (unsigned long long)word * 4ULL;
        const int activation00 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + activation_word);
        const int activation01 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL +
            activation_word + 16ULL);
        const int activation10 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + activation_word);
        const int activation11 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL +
            activation_word + 16ULL);
        const int activation_sum0 = lokai_packed_dp4a(
            0x01010101, activation01,
            lokai_packed_dp4a(0x01010101, activation00, 0));
        const int activation_sum1 = lokai_packed_dp4a(
            0x01010101, activation11,
            lokai_packed_dp4a(0x01010101, activation10, 0));
        const float activation_scale0 =
            q8_scales[(unsigned long long)block * 8ULL + group0];
        const float activation_scale1 =
            q8_scales[(unsigned long long)block * 8ULL + group1];

#pragma unroll
        for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
            const unsigned long long row = row0 + row_offset;
            gate_sums[row_offset] += lokai_cuda_packed_q4_k_q8_fragment16_weight_dot(
                gate_weight, row, blocks_per_row, block, word, group0, group1,
                activation00, activation01, activation10, activation11,
                activation_sum0, activation_sum1, activation_scale0, activation_scale1);
            up_sums[row_offset] += lokai_cuda_packed_q4_k_q8_fragment16_weight_dot(
                up_weight, row, blocks_per_row, block, word, group0, group1,
                activation00, activation01, activation10, activation11,
                activation_sum0, activation_sum1, activation_scale0, activation_scale1);
        }
    }

    __shared__ float gate_partial[3][rows_per_block][32];
    __shared__ float up_partial[3][rows_per_block][32];
    if (warp > 0U) {
#pragma unroll
        for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
            gate_partial[warp - 1U][row_offset][lane] = gate_sums[row_offset];
            up_partial[warp - 1U][row_offset][lane] = up_sums[row_offset];
        }
    }
    __syncthreads();
    if (warp > 0U) return;

#pragma unroll
    for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 3U; ++source_warp) {
            gate_sums[row_offset] += gate_partial[source_warp][row_offset][lane];
            up_sums[row_offset] += up_partial[source_warp][row_offset][lane];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            gate_sums[row_offset] +=
                __shfl_down_sync(0xFFFFFFFFU, gate_sums[row_offset], offset);
            up_sums[row_offset] +=
                __shfl_down_sync(0xFFFFFFFFU, up_sums[row_offset], offset);
        }
        if (lane == 0U) {
            float gate = gate_sums[row_offset];
            activated[row0 + row_offset] =
                (gate / (1.0f + expf(-gate))) * up_sums[row_offset];
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_q4_k_q8_1_full_projection_group_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    const unsigned char* __restrict__ weight4,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long rows4,
    unsigned long long input_cols
) {
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        weight4 == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        rows0 == 0ULL || rows1 == 0ULL || rows2 == 0ULL || rows3 == 0ULL ||
        rows4 == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long logical_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long boundary1 = rows0 + rows1;
    unsigned long long boundary2 = boundary1 + rows2;
    unsigned long long boundary3 = boundary2 + rows3;
    unsigned long long total_rows = boundary3 + rows4;
    if (logical_row >= total_rows || blockIdx.y != 0U) return;

    const unsigned char* packed_weight;
    unsigned long long output_row;
    if (logical_row < rows0) {
        packed_weight = weight0;
        output_row = logical_row;
    } else if (logical_row < boundary1) {
        packed_weight = weight1;
        output_row = logical_row - rows0;
    } else if (logical_row < boundary2) {
        packed_weight = weight2;
        output_row = logical_row - boundary1;
    } else if (logical_row < boundary3) {
        packed_weight = weight3;
        output_row = logical_row - boundary2;
    } else {
        packed_weight = weight4;
        output_row = logical_row - boundary3;
    }

    float sum = lokai_cuda_packed_q4_k_q8_1_row_dot(
        packed_weight, q8, q8_scales, output_row, input_cols);
    if (lane == 0U) output[logical_row] = sum;
}

// The dominant full-attention Q projection shares one activation vector across
// four rows. Smaller K/V/index/control projections retain exact row reduction.
extern "C" __global__ void lokai_cuda_packed_q4_k_q8_1_full_projection_group_mmvq_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    const unsigned char* __restrict__ weight4,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long rows4,
    unsigned long long input_cols
) {
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        weight4 == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        rows0 != 12288ULL || rows1 != 512ULL || rows2 != 512ULL ||
        rows3 != 512ULL || rows4 != 128ULL || input_cols != 2560ULL ||
        blockDim.x != 128U || blockDim.y != 1U || blockDim.z != 1U ||
        blockIdx.y != 0U) {
        return;
    }

    constexpr unsigned int blocks_per_row = 10U;
    constexpr unsigned int rows_per_block = 4U;
    const unsigned long long boundary1 = rows0 + rows1;
    const unsigned long long boundary2 = boundary1 + rows2;
    const unsigned long long boundary3 = boundary2 + rows3;
    const unsigned long long total_rows = boundary3 + rows4;
    const unsigned long long logical_row0 =
        (unsigned long long)blockIdx.x * rows_per_block;
    if (logical_row0 + rows_per_block > total_rows) return;

    const unsigned char* packed_weight;
    unsigned long long output_row0;
    if (logical_row0 < rows0) {
        packed_weight = weight0;
        output_row0 = logical_row0;
    } else if (logical_row0 < boundary1) {
        packed_weight = weight1;
        output_row0 = logical_row0 - rows0;
    } else if (logical_row0 < boundary2) {
        packed_weight = weight2;
        output_row0 = logical_row0 - boundary1;
    } else if (logical_row0 < boundary3) {
        packed_weight = weight3;
        output_row0 = logical_row0 - boundary2;
    } else {
        packed_weight = weight4;
        output_row0 = logical_row0 - boundary3;
    }

    if (logical_row0 >= rows0) {
        const unsigned int lane = threadIdx.x & 31U;
        const unsigned int warp = threadIdx.x >> 5U;
        const unsigned long long logical_row = logical_row0 + warp;
        const float sum = lokai_cuda_packed_q4_k_q8_1_row_dot(
            packed_weight,
            q8,
            q8_scales,
            output_row0 + warp,
            input_cols
        );
        if (lane == 0U) output[logical_row] = sum;
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int fragment = tid & 15U;
    const unsigned int word = fragment & 3U;
    const unsigned int group0 = (fragment >> 2U) << 1U;
    const unsigned int group1 = group0 + 1U;
    float sums[rows_per_block] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int block = tid >> 4U;
         block < blocks_per_row;
         block += 8U) {
        const unsigned long long activation_base =
            (unsigned long long)block * 256ULL;
        const unsigned long long activation_word = (unsigned long long)word * 4ULL;
        const int activation00 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + activation_word);
        const int activation01 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL +
            activation_word + 16ULL);
        const int activation10 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + activation_word);
        const int activation11 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL +
            activation_word + 16ULL);
        const int activation_sum0 = lokai_packed_dp4a(
            0x01010101, activation01,
            lokai_packed_dp4a(0x01010101, activation00, 0));
        const int activation_sum1 = lokai_packed_dp4a(
            0x01010101, activation11,
            lokai_packed_dp4a(0x01010101, activation10, 0));
        const float activation_scale0 =
            q8_scales[(unsigned long long)block * 8ULL + group0];
        const float activation_scale1 =
            q8_scales[(unsigned long long)block * 8ULL + group1];

#pragma unroll
        for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
            const unsigned long long row = output_row0 + row_offset;
            const unsigned long long base =
                (row * blocks_per_row + (unsigned long long)block) * 144ULL;
            const float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8U));
            const float dmin = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 2ULL] |
                ((unsigned short)packed_weight[base + 3ULL] << 8U));
            const unsigned char* scales = packed_weight + base + 4ULL;
            unsigned int scale0;
            unsigned int minimum0;
            unsigned int scale1;
            unsigned int minimum1;
            lokai_cuda_packed_q4_k_scale_min(scales, group0, &scale0, &minimum0);
            lokai_cuda_packed_q4_k_scale_min(scales, group1, &scale1, &minimum1);
            const unsigned long long q4_word =
                base + 16ULL + (unsigned long long)group0 * 16ULL +
                (unsigned long long)word * 4ULL;
            const unsigned int packed0 =
                *(const unsigned int*)(packed_weight + q4_word);
            const unsigned int packed1 =
                *(const unsigned int*)(packed_weight + q4_word + 16ULL);
            const int dot0 = lokai_packed_dp4a(
                (int)(packed1 & 0x0F0F0F0FU), activation01,
                lokai_packed_dp4a(
                    (int)(packed0 & 0x0F0F0F0FU), activation00, 0));
            const int dot1 = lokai_packed_dp4a(
                (int)((packed1 >> 4U) & 0x0F0F0F0FU), activation11,
                lokai_packed_dp4a(
                    (int)((packed0 >> 4U) & 0x0F0F0F0FU), activation10, 0));
            sums[row_offset] += activation_scale0 *
                (d * (float)scale0 * (float)dot0 -
                 dmin * (float)minimum0 * (float)activation_sum0);
            sums[row_offset] += activation_scale1 *
                (d * (float)scale1 * (float)dot1 -
                 dmin * (float)minimum1 * (float)activation_sum1);
        }
    }

    __shared__ float partial[3][rows_per_block][32];
    if (warp > 0U) {
#pragma unroll
        for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
            partial[warp - 1U][row_offset][lane] = sums[row_offset];
        }
    }
    __syncthreads();
    if (warp > 0U) return;

#pragma unroll
    for (unsigned int row_offset = 0U; row_offset < rows_per_block; ++row_offset) {
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 3U; ++source_warp) {
            sums[row_offset] += partial[source_warp][row_offset][lane];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sums[row_offset] +=
                __shfl_down_sync(0xFFFFFFFFU, sums[row_offset], offset);
        }
        if (lane == 0U) output[logical_row0 + row_offset] = sums[row_offset];
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q5_k_q8_1_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch != 1ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || format_id != 5U ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (row >= output_rows || blockIdx.y != 0U) return;

    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 176ULL;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 176ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        unsigned int scale0 = 0U;
        unsigned int minimum0 = 0U;
        unsigned int scale1 = 0U;
        unsigned int minimum1 = 0U;
        if (segment == 0U) {
            d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8U)
            );
            dmin = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 2ULL] |
                ((unsigned short)packed_weight[base + 3ULL] << 8U)
            );
            const unsigned char* scales = packed_weight + base + 4ULL;
            unsigned int groups[2] = {group0, group1};
            unsigned int* scale_targets[2] = {&scale0, &scale1};
            unsigned int* minimum_targets[2] = {&minimum0, &minimum1};
#pragma unroll
            for (unsigned int target = 0U; target < 2U; ++target) {
                unsigned int group = groups[target];
                if (group < 4U) {
                    *scale_targets[target] = (unsigned int)(scales[group] & 0x3FU);
                    *minimum_targets[target] = (unsigned int)(scales[4U + group] & 0x3FU);
                } else {
                    unsigned int index = group - 4U;
                    *scale_targets[target] =
                        ((unsigned int)scales[8U + index] & 0x0FU) |
                        ((((unsigned int)scales[index] >> 6U) & 0x03U) << 4U);
                    *minimum_targets[target] =
                        ((unsigned int)scales[8U + index] >> 4U) |
                        ((((unsigned int)scales[4U + index] >> 6U) & 0x03U) << 4U);
                }
            }
        }
        unsigned int source_lane = pair << 3U;
        d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, source_lane);
        scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
        minimum0 = __shfl_sync(0xFFFFFFFFU, minimum0, source_lane);
        scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);
        minimum1 = __shfl_sync(0xFFFFFFFFU, minimum1, source_lane);

        unsigned int packed_low = *(const unsigned int*)(
            packed_weight + base + 48ULL + (unsigned long long)pair * 32ULL + position
        );
        unsigned int packed_high = *(const unsigned int*)(
            packed_weight + base + 16ULL + position
        );
        int q5_low = (int)((packed_low & 0x0F0F0F0FU) |
            (((packed_high >> group0) & 0x01010101U) << 4U));
        int q5_high = (int)(((packed_low >> 4U) & 0x0F0F0F0FU) |
            (((packed_high >> group1) & 0x01010101U) << 4U));
        unsigned long long activation_base = block << 8U;
        int activation0 = *(const int*)(
            q8 + activation_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_base + (unsigned long long)group1 * 32ULL + position
        );
        int dot0 = lokai_packed_dp4a(q5_low, activation0, 0);
        int dot1 = lokai_packed_dp4a(q5_high, activation1, 0);
        int activation_sum0 = lokai_packed_dp4a(0x01010101, activation0, 0);
        int activation_sum1 = lokai_packed_dp4a(0x01010101, activation1, 0);
        float activation_scale0 = q8_scales[block * 8ULL + (unsigned long long)group0];
        float activation_scale1 = q8_scales[block * 8ULL + (unsigned long long)group1];
        sum += activation_scale0 *
            (d * (float)scale0 * (float)dot0 -
             dmin * (float)minimum0 * (float)activation_sum0);
        sum += activation_scale1 *
            (d * (float)scale1 * (float)dot1 -
             dmin * (float)minimum1 * (float)activation_sum1);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[row];
        output[row] = value;
    }
}

// Four warps collaborate on one Q5_K row instead of assigning one row to each
// warp. The work distribution and Q5_K/Q8_1 dot decomposition are adapted from
// Strata native_mmvq.cu (MIT, commit 3142b66b96e9c0e775e30f620b11b191a1427c2a).
__device__ __forceinline__ float lokai_q5_k_q8_collab_dot(
    const unsigned char* __restrict__ weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    unsigned int activation_block,
    unsigned int iqs
) {
    int low[2];
    int high[2];
    int activation[4];
    float activation_scale[2];
    const unsigned int local = (iqs >> 1U) & 3U;
    const unsigned int activation_offset = 2U * ((iqs >> 1U) >> 2U);
    const int* low_codes = (const int*)(
        weight + 48U + 16U * activation_offset + 4U * local);
    const int* high_codes = (const int*)(weight + 16U + 4U * local);
    low[0] = low_codes[0];
    low[1] = low_codes[4];
    high[0] = high_codes[0] >> activation_offset;
    high[1] = high_codes[4] >> activation_offset;

    const unsigned short* scales = (const unsigned short*)(weight + 4U);
    const unsigned int scale_pair = activation_offset >> 1U;
    const unsigned int lower_pair = scale_pair & 1U;
    const unsigned int scale0 = (unsigned int)scales[lower_pair];
    const unsigned int scale2 = (unsigned int)scales[lower_pair + 2U];
    const unsigned int scale4 = (unsigned int)scales[lower_pair + 4U];
    const unsigned int upper_mask =
        (unsigned int)(-(int)(scale_pair >= 2U));
    const unsigned short scale_minimum_pair0 = (unsigned short)(
        ((scale0 & 0x3F3FU) & ~upper_mask) |
        ((((scale4 >> 0U) & 0x0F0FU) | ((scale0 & 0xC0C0U) >> 2U)) &
         upper_mask));
    const unsigned short scale_minimum_pair1 = (unsigned short)(
        ((scale2 & 0x3F3FU) & ~upper_mask) |
        ((((scale4 >> 4U) & 0x0F0FU) | ((scale2 & 0xC0C0U) >> 2U)) &
         upper_mask));
    const unsigned int scale_minimums =
        (unsigned int)scale_minimum_pair0 |
        ((unsigned int)scale_minimum_pair1 << 16U);

#pragma unroll
    for (unsigned int index = 0U; index < 2U; ++index) {
        const unsigned int block = activation_block + activation_offset + index;
        activation_scale[index] = q8_scales[block];
        const int* activation_codes =
            (const int*)(q8 + block * 32U) + local;
        activation[2U * index] = activation_codes[0];
        activation[2U * index + 1U] = activation_codes[4];
    }

    float scaled_dot = 0.0f;
    float scaled_minimum = 0.0f;
#pragma unroll
    for (unsigned int index = 0U; index < 2U; ++index) {
        const int low0 = (low[0] >> (4U * index)) & 0x0F0F0F0F;
        const int low1 = (low[1] >> (4U * index)) & 0x0F0F0F0F;
        const int high0 = ((high[0] >> index) << 4U) & 0x10101010;
        const int high1 = ((high[1] >> index) << 4U) & 0x10101010;
        const int value0 = low0 | high0;
        const int value1 = low1 | high1;
        const int dot = lokai_packed_dp4a(
            value0,
            activation[2U * index],
            lokai_packed_dp4a(value1, activation[2U * index + 1U], 0));
        const int activation_sum = lokai_packed_dp4a(
            0x01010101,
            activation[2U * index],
            lokai_packed_dp4a(
                0x01010101, activation[2U * index + 1U], 0));
        const unsigned int projection_scale =
            (scale_minimums >> (8U * index)) & 0xFFU;
        const unsigned int projection_minimum =
            (scale_minimums >> (8U * (index + 2U))) & 0xFFU;
        scaled_dot += activation_scale[index] *
            ((float)dot * (float)projection_scale);
        scaled_minimum += activation_scale[index] *
            ((float)activation_sum * (float)projection_minimum);
    }
    const float d = lokai_packed_f16_to_f32(
        (unsigned short)weight[0] | ((unsigned short)weight[1] << 8U));
    const float dmin = lokai_packed_f16_to_f32(
        (unsigned short)weight[2] | ((unsigned short)weight[3] << 8U));
    return d * scaled_dot - dmin * scaled_minimum;
}

extern "C" __global__ void lokai_cuda_packed_linear_q5_k_q8_1_pb1_collab_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    __shared__ float partial[3][32];
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch != 1ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || format_id != 5U ||
        blockDim.x != 128U || blockIdx.y != 0U) return;
    const unsigned int row = blockIdx.x;
    if ((unsigned long long)row >= output_rows) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned int blocks_per_row = (unsigned int)(input_cols >> 8U);
    float sum = 0.0f;
    for (unsigned int block = threadIdx.x >> 4U;
         block < blocks_per_row;
         block += 8U) {
        const unsigned char* weight = packed_weight +
            ((unsigned long long)row * blocks_per_row + block) * 176ULL;
        sum += lokai_q5_k_q8_collab_dot(
            weight, q8, q8_scales, block * 8U, 2U * (threadIdx.x & 15U));
    }
    if (warp > 0U) partial[warp - 1U][lane] = sum;
    __syncthreads();
    if (warp > 0U) return;
#pragma unroll
    for (unsigned int source = 0U; source < 3U; ++source) {
        sum += partial[source][lane];
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[row];
        output[row] = value;
    }
}

// Keep one occupancy-sized wave resident and let each warp walk vocabulary rows.
// Each lane virtualizes the accepted four-warp decomposition in the same order,
// while the block shares the small Q8 activation instead of reloading it per row.
extern "C" __global__ void lokai_cuda_packed_linear_q5_k_q8_1_pb1_resident_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch != 1ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || format_id != 5U ||
        blockDim.x != 256U || blockIdx.y != 0U) return;

    signed char* shared_q8 = (signed char*)shared_bytes;
    float* shared_q8_scales = (float*)(shared_bytes + input_cols);
    for (unsigned long long index = threadIdx.x; index < input_cols; index += 256ULL) {
        shared_q8[index] = q8[index];
    }
    const unsigned long long scale_count = input_cols >> 5U;
    for (unsigned long long index = threadIdx.x; index < scale_count; index += 256ULL) {
        shared_q8_scales[index] = q8_scales[index];
    }
    __syncthreads();

    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned int blocks_per_row = (unsigned int)(input_cols >> 8U);
    const unsigned long long row_stride = (unsigned long long)gridDim.x * 8ULL;
    for (unsigned long long row = (unsigned long long)blockIdx.x * 8ULL + warp;
         row < output_rows;
         row += row_stride) {
        float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (unsigned int virtual_warp = 0U; virtual_warp < 4U; ++virtual_warp) {
            const unsigned int virtual_thread = lane + (virtual_warp << 5U);
            for (unsigned int block = virtual_thread >> 4U;
                 block < blocks_per_row;
                 block += 8U) {
                const unsigned char* weight = packed_weight +
                    (row * blocks_per_row + block) * 176ULL;
                partial[virtual_warp] += lokai_q5_k_q8_collab_dot(
                    weight,
                    shared_q8,
                    shared_q8_scales,
                    block * 8U,
                    2U * (virtual_thread & 15U));
            }
        }
        float sum = partial[0];
#pragma unroll
        for (unsigned int source = 1U; source < 4U; ++source) {
            sum += partial[source];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) {
            float value = alpha * sum;
            if (beta != 0.0f) value += beta * output[row];
            output[row] = value;
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_q5_k_q8_top4_segments_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    __shared__ float warp_best_vals[32];
    __shared__ unsigned long long warp_best_idxs[32];

    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || out_vals == 0 ||
        out_idxs == 0 || nonfinite_count == 0 || output_rows == 0ULL ||
        input_cols == 0ULL || (input_cols & 255ULL) != 0ULL || blockDim.x != 256U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long first_output_row =
        (unsigned long long)blockIdx.x * 256ULL +
        (unsigned long long)warp * 32ULL;
    float local_best_vals[4] = {
        -3.4028234663852886e38f,
        -3.4028234663852886e38f,
        -3.4028234663852886e38f,
        -3.4028234663852886e38f,
    };
    unsigned long long local_best_idxs[4] = {
        18446744073709551615ULL,
        18446744073709551615ULL,
        18446744073709551615ULL,
        18446744073709551615ULL,
    };
    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;

    for (unsigned int local_row = 0U; local_row < 32U; ++local_row) {
        unsigned long long output_row = first_output_row + (unsigned long long)local_row;
        float sum = 0.0f;
        if (output_row < output_rows) {
            unsigned long long payload_row_base = output_row * blocks_per_row * 176ULL;
            for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
                unsigned long long base = payload_row_base + block * 176ULL;
                float d = 0.0f;
                float dmin = 0.0f;
                unsigned int scale0 = 0U;
                unsigned int minimum0 = 0U;
                unsigned int scale1 = 0U;
                unsigned int minimum1 = 0U;
                if (segment == 0U) {
                    d = lokai_packed_f16_to_f32(
                        (unsigned short)packed_weight[base] |
                        ((unsigned short)packed_weight[base + 1ULL] << 8U)
                    );
                    dmin = lokai_packed_f16_to_f32(
                        (unsigned short)packed_weight[base + 2ULL] |
                        ((unsigned short)packed_weight[base + 3ULL] << 8U)
                    );
                    const unsigned char* scales = packed_weight + base + 4ULL;
                    unsigned int groups[2] = {group0, group1};
                    unsigned int* scale_targets[2] = {&scale0, &scale1};
                    unsigned int* minimum_targets[2] = {&minimum0, &minimum1};
#pragma unroll
                    for (unsigned int target = 0U; target < 2U; ++target) {
                        unsigned int group = groups[target];
                        if (group < 4U) {
                            *scale_targets[target] = (unsigned int)(scales[group] & 0x3FU);
                            *minimum_targets[target] =
                                (unsigned int)(scales[4U + group] & 0x3FU);
                        } else {
                            unsigned int index = group - 4U;
                            *scale_targets[target] =
                                ((unsigned int)scales[8U + index] & 0x0FU) |
                                ((((unsigned int)scales[index] >> 6U) & 0x03U) << 4U);
                            *minimum_targets[target] =
                                ((unsigned int)scales[8U + index] >> 4U) |
                                ((((unsigned int)scales[4U + index] >> 6U) & 0x03U) << 4U);
                        }
                    }
                }
                unsigned int source_lane = pair << 3U;
                d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
                dmin = __shfl_sync(0xFFFFFFFFU, dmin, source_lane);
                scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
                minimum0 = __shfl_sync(0xFFFFFFFFU, minimum0, source_lane);
                scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);
                minimum1 = __shfl_sync(0xFFFFFFFFU, minimum1, source_lane);

                unsigned int packed_low = *(const unsigned int*)(
                    packed_weight + base + 48ULL + (unsigned long long)pair * 32ULL + position
                );
                unsigned int packed_high = *(const unsigned int*)(
                    packed_weight + base + 16ULL + position
                );
                int q5_low = (int)((packed_low & 0x0F0F0F0FU) |
                    (((packed_high >> group0) & 0x01010101U) << 4U));
                int q5_high = (int)(((packed_low >> 4U) & 0x0F0F0F0FU) |
                    (((packed_high >> group1) & 0x01010101U) << 4U));
                unsigned long long activation_base = block << 8U;
                int activation0 = *(const int*)(
                    q8 + activation_base + (unsigned long long)group0 * 32ULL + position
                );
                int activation1 = *(const int*)(
                    q8 + activation_base + (unsigned long long)group1 * 32ULL + position
                );
                int dot0 = lokai_packed_dp4a(q5_low, activation0, 0);
                int dot1 = lokai_packed_dp4a(q5_high, activation1, 0);
                int activation_sum0 = lokai_packed_dp4a(0x01010101, activation0, 0);
                int activation_sum1 = lokai_packed_dp4a(0x01010101, activation1, 0);
                float activation_scale0 =
                    q8_scales[block * 8ULL + (unsigned long long)group0];
                float activation_scale1 =
                    q8_scales[block * 8ULL + (unsigned long long)group1];
                sum += activation_scale0 *
                    (d * (float)scale0 * (float)dot0 -
                     dmin * (float)minimum0 * (float)activation_sum0);
                sum += activation_scale1 *
                    (d * (float)scale1 * (float)dot1 -
                     dmin * (float)minimum1 * (float)activation_sum1);
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U && output_row < output_rows) {
            if (!isfinite(sum)) atomicAdd(nonfinite_count, 1ULL);
            unsigned int insertion = 4U;
#pragma unroll
            for (unsigned int rank = 0U; rank < 4U; ++rank) {
                if (sum > local_best_vals[rank] ||
                    (sum == local_best_vals[rank] && output_row < local_best_idxs[rank])) {
                    insertion = rank;
                    break;
                }
            }
            if (insertion < 4U) {
                for (unsigned int rank = 3U; rank > insertion; --rank) {
                    local_best_vals[rank] = local_best_vals[rank - 1U];
                    local_best_idxs[rank] = local_best_idxs[rank - 1U];
                }
                local_best_vals[insertion] = sum;
                local_best_idxs[insertion] = output_row;
            }
        }
    }

    if (lane == 0U) {
#pragma unroll
        for (unsigned int rank = 0U; rank < 4U; ++rank) {
            warp_best_vals[warp * 4U + rank] = local_best_vals[rank];
            warp_best_idxs[warp * 4U + rank] = local_best_idxs[rank];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float block_best_vals[4] = {
            -3.4028234663852886e38f,
            -3.4028234663852886e38f,
            -3.4028234663852886e38f,
            -3.4028234663852886e38f,
        };
        unsigned long long block_best_idxs[4] = {
            18446744073709551615ULL,
            18446744073709551615ULL,
            18446744073709551615ULL,
            18446744073709551615ULL,
        };
        for (unsigned int candidate = 0U; candidate < 32U; ++candidate) {
            float value = warp_best_vals[candidate];
            unsigned long long index = warp_best_idxs[candidate];
            unsigned int insertion = 4U;
#pragma unroll
            for (unsigned int rank = 0U; rank < 4U; ++rank) {
                if (value > block_best_vals[rank] ||
                    (value == block_best_vals[rank] && index < block_best_idxs[rank])) {
                    insertion = rank;
                    break;
                }
            }
            if (insertion < 4U) {
                for (unsigned int rank = 3U; rank > insertion; --rank) {
                    block_best_vals[rank] = block_best_vals[rank - 1U];
                    block_best_idxs[rank] = block_best_idxs[rank - 1U];
                }
                block_best_vals[insertion] = value;
                block_best_idxs[insertion] = index;
            }
        }
#pragma unroll
        for (unsigned int rank = 0U; rank < 4U; ++rank) {
            unsigned long long destination = (unsigned long long)blockIdx.x * 4ULL + rank;
            out_vals[destination] = block_best_vals[rank];
            out_idxs[destination] = (long long)block_best_idxs[rank];
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_iq4_xs_q8_1_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch == 0ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || format_id != 7U ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= output_rows || batch_row >= batch) return;

    unsigned int group = lane >> 2U;
    unsigned int segment = lane & 3U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 136ULL;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 136ULL;
        float scale = 0.0f;
        if (segment == 0U) {
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8U)
            );
            unsigned int scales_high =
                (unsigned int)packed_weight[base + 2ULL] |
                ((unsigned int)packed_weight[base + 3ULL] << 8U);
            unsigned int low =
                ((unsigned int)packed_weight[base + 4ULL + (unsigned long long)(group >> 1U)] >>
                 (4U * (group & 1U))) & 0x0FU;
            unsigned int high = (scales_high >> (2U * group)) & 0x03U;
            scale = d * (float)((int)(low | (high << 4U)) - 32);
        }
        scale = __shfl_sync(0xFFFFFFFFU, scale, group << 2U);

        unsigned int packed = *(const unsigned int*)(
            packed_weight + base + 8ULL + (unsigned long long)group * 16ULL + position
        );
        LokaiIq4PackedLookup weights = lokai_packed_iq4_nl_lookup(packed);
        unsigned long long activation_base = batch_row * input_cols +
            block * 256ULL + (unsigned long long)group * 32ULL + position;
        int activation_low = *(const int*)(q8 + activation_base);
        int activation_high = *(const int*)(q8 + activation_base + 16ULL);
        int dot = lokai_packed_dp4a(weights.low, activation_low, 0);
        dot = lokai_packed_dp4a(weights.high, activation_high, dot);
        float activation_scale = q8_scales[
            batch_row * (input_cols >> 5ULL) +
            block * 8ULL + (unsigned long long)group
        ];
        sum += activation_scale * scale * (float)dot;
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        unsigned long long index = batch_row * output_rows + row;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

// Cooperative large-K MMVQ geometry for IQ4_XS. Four warps divide one output
// row's input blocks, preserving enough row-level parallelism for long
// projections without taxing the short-K shapes that already run efficiently.
extern "C" __global__ void lokai_cuda_packed_linear_iq4_xs_q8_mmvq_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    constexpr unsigned int warps_per_block = 4U;
    constexpr unsigned int groups_per_quant_block = 8U;
    constexpr unsigned int blocks_per_iteration =
        warps_per_block * 32U / groups_per_quant_block;
    if (packed_weight == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        batch != 1ULL || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || format_id != 7U ||
        blockDim.x != warps_per_block * 32U || blockIdx.y != 0U) return;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int warp = tid >> 5U;
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= output_rows) return;

    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned int group = tid % groups_per_quant_block;
    float sum = 0.0f;
    for (unsigned long long block =
             (unsigned long long)(tid / groups_per_quant_block);
         block < blocks_per_row;
         block += (unsigned long long)blocks_per_iteration) {
        unsigned long long activation_base =
            block * 256ULL + (unsigned long long)group * 32ULL;
        float activation_scale =
            q8_scales[block * 8ULL + (unsigned long long)group];
        unsigned long long base = (row * blocks_per_row + block) * 136ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base] |
            ((unsigned short)packed_weight[base + 1ULL] << 8U)
        );
        unsigned int scales_high =
            (unsigned int)packed_weight[base + 2ULL] |
            ((unsigned int)packed_weight[base + 3ULL] << 8U);
        unsigned int low =
            ((unsigned int)packed_weight[
                base + 4ULL + (unsigned long long)(group >> 1U)] >>
             (4U * (group & 1U))) & 0x0FU;
        unsigned int high = (scales_high >> (2U * group)) & 0x03U;
        float weight_scale =
            d * (float)((int)(low | (high << 4U)) - 32);
        int dot = 0;
#pragma unroll
        for (unsigned int segment = 0U; segment < 4U; ++segment) {
            unsigned int position = segment << 2U;
            unsigned int packed = *(const unsigned int*)(
                packed_weight + base + 8ULL +
                (unsigned long long)group * 16ULL +
                (unsigned long long)position
            );
            LokaiIq4PackedLookup weights =
                lokai_packed_iq4_nl_lookup(packed);
            int activation_low = *(const int*)(
                q8 + activation_base + (unsigned long long)position
            );
            int activation_high = *(const int*)(
                q8 + activation_base + 16ULL + (unsigned long long)position
            );
            dot = lokai_packed_dp4a(weights.low, activation_low, dot);
            dot = lokai_packed_dp4a(weights.high, activation_high, dot);
        }
        sum += activation_scale * weight_scale * (float)dot;
    }

    __shared__ float partial[warps_per_block - 1U][32];
    if (warp > 0U) {
        partial[warp - 1U][lane] = sum;
    }
    __syncthreads();
    if (warp != 0U) return;
#pragma unroll
    for (unsigned int other = 0U; other < warps_per_block - 1U; ++other) {
        sum += partial[other][lane];
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[row];
        output[row] = value;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q5_k_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch != 1ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        format_id != 5U || blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows || blockIdx.y != 0U) return;

    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long weight_block = output_row * blocks_per_row;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = (weight_block + block) * 176ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base] |
            ((unsigned short)packed_weight[base + 1ULL] << 8)
        );
        float dmin = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base + 2ULL] |
            ((unsigned short)packed_weight[base + 3ULL] << 8)
        );
        const unsigned char* scales = packed_weight + base + 4ULL;
        const unsigned char* high_bits = packed_weight + base + 16ULL;
        const unsigned char* quants = packed_weight + base + 48ULL;
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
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
            unsigned long long column =
                block * 256ULL + (unsigned long long)(group * 32U + lane);
            float weight =
                (float)quant * (d * (float)scale_value) - dmin * (float)minimum_value;
            sum += input[column] * weight;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[output_row];
        output[output_row] = value;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_q6_k_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch != 1ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        format_id != 6U || blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows || blockIdx.y != 0U) return;

    unsigned long long blocks_per_row = input_cols >> 8U;
    unsigned long long weight_block = output_row * blocks_per_row;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = (weight_block + block) * 210ULL;
        const unsigned char* low = packed_weight + base;
        const unsigned char* high = packed_weight + base + 128ULL;
        const unsigned char* scales = packed_weight + base + 192ULL;
        float d = lokai_packed_f16_to_f32(
            (unsigned short)packed_weight[base + 208ULL] |
            ((unsigned short)packed_weight[base + 209ULL] << 8)
        );
#pragma unroll
        for (unsigned int group = 0U; group < 8U; ++group) {
            unsigned int chunk = group >> 2U;
            unsigned int pair = group & 3U;
            unsigned int low_shift = pair >= 2U ? 4U : 0U;
            unsigned int low_index = chunk * 64U + (pair & 1U) * 32U + lane;
            unsigned int high_index = chunk * 32U + lane;
            unsigned int low_value = ((unsigned int)low[low_index] >> low_shift) & 0x0FU;
            unsigned int high_value = ((unsigned int)high[high_index] >> (pair * 2U)) & 0x03U;
            int quant = (int)(low_value | (high_value << 4U)) - 32;
            int scale = (int)((signed char)scales[group * 2U + (lane >> 4U)]);
            unsigned long long column =
                block * 256ULL + (unsigned long long)(group * 32U + lane);
            float weight = (float)quant * ((float)scale * d);
            sum += input[column] * weight;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[output_row];
        output[output_row] = value;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_bf16_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (output_row >= output_rows || batch_row >= batch) return;

    unsigned long long weight_row_base = output_row * input_cols;
    unsigned long long input_row_base = batch_row * input_cols;
    float sum = 0.0f;
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long weight_index = weight_row_base + column;
        unsigned long long byte_index = weight_index << 1U;
        unsigned short raw =
            (unsigned short)packed_weight[byte_index] |
            ((unsigned short)packed_weight[byte_index + 1ULL] << 8);
        float weight = __uint_as_float(((unsigned int)raw) << 16);
        sum += input[input_row_base + column] * weight;
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        unsigned long long index = batch_row * output_rows + output_row;
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

__device__ __forceinline__ float lokai_bf16_dot8_accumulate(uint4 w, float4 a, float4 b, float sum) {
    sum = fmaf(__uint_as_float((w.x & 0xffffU) << 16), a.x, sum);
    sum = fmaf(__uint_as_float(w.x & 0xffff0000U), a.y, sum);
    sum = fmaf(__uint_as_float((w.y & 0xffffU) << 16), a.z, sum);
    sum = fmaf(__uint_as_float(w.y & 0xffff0000U), a.w, sum);
    sum = fmaf(__uint_as_float((w.z & 0xffffU) << 16), b.x, sum);
    sum = fmaf(__uint_as_float(w.z & 0xffff0000U), b.y, sum);
    sum = fmaf(__uint_as_float((w.w & 0xffffU) << 16), b.z, sum);
    return fmaf(__uint_as_float(w.w & 0xffff0000U), b.w, sum);
}

__device__ __forceinline__ float lokai_bf16_vector_pb1_row(
    const unsigned char* packed_weight, const float* input,
    unsigned long long row, unsigned long long input_cols
) {
    const unsigned int lane = threadIdx.x & 31U;
    const uint4* weight = reinterpret_cast<const uint4*>(packed_weight) + row * (input_cols / 8ULL);
    const float4* x = reinterpret_cast<const float4*>(input);
    float sum = 0.0f;
    for (unsigned long long chunk = lane; chunk < input_cols / 8ULL; chunk += 32ULL) {
        const uint4 w = __ldg(weight + chunk);
        const float4 a = __ldg(x + 2ULL * chunk);
        const float4 b = __ldg(x + 2ULL * chunk + 1ULL);
        sum = lokai_bf16_dot8_accumulate(w, a, b, sum);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xffffffffU, sum, offset);
    }
    return sum;
}

extern "C" __global__ void lokai_cuda_packed_linear_bf16_vector_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta
) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U);
    if (batch != 1ULL || row >= output_rows || input_cols % 8ULL != 0ULL) return;
    float sum = lokai_bf16_vector_pb1_row(packed_weight, input, row, input_cols);
    if (lane == 0U) {
        output[row] = alpha * sum + (beta != 0.0f ? beta * output[row] : 0.0f);
    }
}

struct LokaiBf16ProjectionGroup {
    unsigned long long weights[5];
    unsigned long long outputs[5];
    unsigned long long rows[5];
};

extern "C" __global__ void lokai_cuda_bf16_vector_projection_group_pb1(
    LokaiBf16ProjectionGroup group, const float* input,
    unsigned long long input_cols, unsigned int count
) {
    unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U);
    unsigned int matrix = 0;
    for (; matrix < count; ++matrix) {
        if (row < group.rows[matrix]) break;
        row -= group.rows[matrix];
    }
    if (matrix == count) return;
    const float sum = lokai_bf16_vector_pb1_row(
        reinterpret_cast<const unsigned char*>(group.weights[matrix]), input, row, input_cols);
    if ((threadIdx.x & 31U) == 0U) {
        reinterpret_cast<float*>(group.outputs[matrix])[row] = sum + 0.0f;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_bf16_rows4_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta
) {
    const unsigned int rows_per_tile = 4U;
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_begin =
        (unsigned long long)blockIdx.y * (unsigned long long)rows_per_tile;
    if (output_row >= output_rows || batch_begin >= batch) return;
    unsigned int tile_count = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - batch_begin);

    unsigned long long weight_row_base = output_row * input_cols;
    float sums[rows_per_tile] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long byte_index = (weight_row_base + column) << 1U;
        unsigned short raw =
            (unsigned short)packed_weight[byte_index] |
            ((unsigned short)packed_weight[byte_index + 1ULL] << 8);
        float weight = __uint_as_float(((unsigned int)raw) << 16);
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
                unsigned long long input_index =
                    (batch_begin + (unsigned long long)row) * input_cols + column;
                sums[row] += input[input_index] * weight;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_count) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
            }
            if (lane == 0U) {
                unsigned long long index =
                    (batch_begin + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_bf16_rows16_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta
) {
    const unsigned int rows_per_tile = 16U;
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_begin =
        (unsigned long long)blockIdx.y * (unsigned long long)rows_per_tile;
    if (output_row >= output_rows || batch_begin >= batch) return;
    unsigned int tile_count = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - batch_begin);

    unsigned long long weight_row_base = output_row * input_cols;
    float sums[rows_per_tile] = {0.0f};
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long byte_index = (weight_row_base + column) << 1U;
        unsigned short raw =
            (unsigned short)packed_weight[byte_index] |
            ((unsigned short)packed_weight[byte_index + 1ULL] << 8U);
        float weight = __uint_as_float(((unsigned int)raw) << 16U);
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
                unsigned long long input_index =
                    (batch_begin + (unsigned long long)row) * input_cols + column;
                sums[row] += input[input_index] * weight;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_count) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
            }
            if (lane == 0U) {
                unsigned long long index =
                    (batch_begin + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

// Pack the four disjoint Flash-Next linear-attention input projections into a
// single launch domain. Every warp retains the accepted per-format PB1 dot
// order; only the grid and launch boundary are shared.
extern "C" __global__ void lokai_cuda_packed_flat_attention_projection_group_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned int format0,
    unsigned int format1,
    unsigned int format2,
    unsigned int format3,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long input_cols,
    unsigned int q2_q8_enabled,
    unsigned int q3_q8_enabled,
    unsigned int q4_q8_enabled,
    unsigned int iq4_q8_enabled
) {
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        input == 0 || output == 0 || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long logical_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long boundary1 = rows0 + rows1;
    unsigned long long boundary2 = boundary1 + rows2;
    unsigned long long total_rows = boundary2 + rows3;
    if (logical_row >= total_rows || blockIdx.y != 0U) return;

    const unsigned char* packed_weight;
    unsigned int format_id;
    unsigned long long output_row;
    if (logical_row < rows0) {
        packed_weight = weight0;
        format_id = format0;
        output_row = logical_row;
    } else if (logical_row < boundary1) {
        packed_weight = weight1;
        format_id = format1;
        output_row = logical_row - rows0;
    } else if (logical_row < boundary2) {
        packed_weight = weight2;
        format_id = format2;
        output_row = logical_row - boundary1;
    } else {
        packed_weight = weight3;
        format_id = format3;
        output_row = logical_row - boundary2;
    }

    float sum = 0.0f;
    if (format_id == 2U && q2_q8_enabled != 0U) {
        if (q8 == 0 || q8_scales == 0 || (input_cols & 127ULL) != 0ULL) return;
        unsigned int activation_group = lane >> 3U;
        unsigned int segment = lane & 7U;
        unsigned int weight_block_in_pair = activation_group >> 1U;
        unsigned long long blocks_per_row = input_cols >> 6U;
        unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
        for (unsigned long long pair = 0ULL; pair < (blocks_per_row >> 1U); ++pair) {
            unsigned long long block =
                (pair << 1U) + (unsigned long long)weight_block_in_pair;
            unsigned long long packed_base = packed_row_base + block * 18ULL;
            float weight_scale = segment == 0U
                ? lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[packed_base] |
                    ((unsigned short)packed_weight[packed_base + 1ULL] << 8U))
                : 0.0f;
            weight_scale = __shfl_sync(
                0xFFFFFFFFU, weight_scale, activation_group << 3U);

            unsigned int codes = (unsigned int)packed_weight[
                packed_base + 2ULL +
                (unsigned long long)(activation_group & 1U) * 8ULL + segment
            ];
            unsigned int packed_weights =
                (unsigned int)(unsigned char)(signed char)((int)(codes & 0x03U) - 1) |
                ((unsigned int)(unsigned char)(signed char)((int)((codes >> 2U) & 0x03U) - 1) << 8U) |
                ((unsigned int)(unsigned char)(signed char)((int)((codes >> 4U) & 0x03U) - 1) << 16U) |
                ((unsigned int)(unsigned char)(signed char)((int)((codes >> 6U) & 0x03U) - 1) << 24U);
            unsigned long long activation_group_index =
                pair * 4ULL + (unsigned long long)activation_group;
            unsigned long long activation_offset =
                activation_group_index * 32ULL +
                (unsigned long long)(segment << 2U);
            int packed_activation = *(const int*)(q8 + activation_offset);
            sum += weight_scale * q8_scales[activation_group_index] *
                (float)lokai_packed_dp4a(
                    (int)packed_weights, packed_activation, 0);
        }
    } else if (format_id == 2U) {
        if ((input_cols & 63ULL) != 0ULL) return;
        unsigned long long blocks_per_row = input_cols >> 6U;
        unsigned long long packed_row_base = output_row * blocks_per_row * 18ULL;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long packed_base = packed_row_base + block * 18ULL;
            float scale = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[packed_base] |
                ((unsigned short)packed_weight[packed_base + 1ULL] << 8U)
            );
            unsigned long long input_base = block << 6U;
            unsigned int packed0 = (unsigned int)packed_weight[
                packed_base + 2ULL + (unsigned long long)(lane >> 2U)
            ];
            unsigned int code0 = (packed0 >> ((lane & 3U) << 1U)) & 0x03U;
            sum += input[input_base + (unsigned long long)lane] *
                ((float)((int)code0 - 1) * scale);
            unsigned int lane1 = lane + 32U;
            unsigned int packed1 = (unsigned int)packed_weight[
                packed_base + 2ULL + (unsigned long long)(lane1 >> 2U)
            ];
            unsigned int code1 = (packed1 >> ((lane1 & 3U) << 1U)) & 0x03U;
            sum += input[input_base + (unsigned long long)lane1] *
                ((float)((int)code1 - 1) * scale);
        }
    } else if (format_id == 3U && q3_q8_enabled != 0U) {
        if (q8 == 0 || q8_scales == 0 || (input_cols & 255ULL) != 0ULL) return;
        unsigned int group = lane >> 2U;
        unsigned int segment = lane & 3U;
        unsigned int position = segment << 2U;
        unsigned int half = group >> 2U;
        unsigned int local_group = group & 3U;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long payload_row_base = output_row * blocks_per_row * 110ULL;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = payload_row_base + block * 110ULL;
            float d = 0.0f;
            int scale0 = 0;
            int scale1 = 0;
            if (segment == 0U) {
                d = lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base + 108ULL] |
                    ((unsigned short)packed_weight[base + 109ULL] << 8U)
                );
                unsigned int a0 =
                    (unsigned int)packed_weight[base + 96ULL] |
                    ((unsigned int)packed_weight[base + 97ULL] << 8U) |
                    ((unsigned int)packed_weight[base + 98ULL] << 16U) |
                    ((unsigned int)packed_weight[base + 99ULL] << 24U);
                unsigned int a1 =
                    (unsigned int)packed_weight[base + 100ULL] |
                    ((unsigned int)packed_weight[base + 101ULL] << 8U) |
                    ((unsigned int)packed_weight[base + 102ULL] << 16U) |
                    ((unsigned int)packed_weight[base + 103ULL] << 24U);
                unsigned int a2 =
                    (unsigned int)packed_weight[base + 104ULL] |
                    ((unsigned int)packed_weight[base + 105ULL] << 8U) |
                    ((unsigned int)packed_weight[base + 106ULL] << 16U) |
                    ((unsigned int)packed_weight[base + 107ULL] << 24U);
                unsigned int scale_index = half * 8U + local_group * 2U;
                scale0 = lokai_packed_q3_k_scale(a0, a1, a2, scale_index) - 32;
                scale1 = lokai_packed_q3_k_scale(a0, a1, a2, scale_index + 1U) - 32;
            }
            unsigned int source_lane = group << 2U;
            d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
            scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
            scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);

            const unsigned char* hmask = packed_weight + base;
            const unsigned char* quants = packed_weight + base + 32ULL;
            unsigned int mask = 1U << (half * 4U + local_group);
            unsigned int weights0 = 0U;
            unsigned int weights1 = 0U;
#pragma unroll
            for (unsigned int index = 0U; index < 4U; ++index) {
                unsigned int hindex0 = position + index;
                unsigned int hindex1 = hindex0 + 16U;
                unsigned int qindex0 = half * 32U + hindex0;
                unsigned int qindex1 = half * 32U + hindex1;
                int low0 = (int)(((unsigned int)quants[qindex0] >>
                    (local_group << 1U)) & 0x03U);
                int low1 = (int)(((unsigned int)quants[qindex1] >>
                    (local_group << 1U)) & 0x03U);
                int value0 = low0 -
                    (((unsigned int)hmask[hindex0] & mask) != 0U ? 0 : 4);
                int value1 = low1 -
                    (((unsigned int)hmask[hindex1] & mask) != 0U ? 0 : 4);
                unsigned int shift = index << 3U;
                weights0 |= (unsigned int)(unsigned char)(signed char)value0 << shift;
                weights1 |= (unsigned int)(unsigned char)(signed char)value1 << shift;
            }
            unsigned long long activation_base =
                block * 256ULL + (unsigned long long)group * 32ULL + position;
            int activation0 = *(const int*)(q8 + activation_base);
            int activation1 = *(const int*)(q8 + activation_base + 16ULL);
            int dot0 = lokai_packed_dp4a((int)weights0, activation0, 0);
            int dot1 = lokai_packed_dp4a((int)weights1, activation1, 0);
            float activation_scale =
                q8_scales[block * 8ULL + (unsigned long long)group];
            sum += activation_scale * d *
                ((float)scale0 * (float)dot0 + (float)scale1 * (float)dot1);
        }
    } else if (format_id == 3U) {
        if ((input_cols & 255ULL) != 0ULL) return;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long weight_block = output_row * blocks_per_row;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = (weight_block + block) * 110ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 108ULL] |
                ((unsigned short)packed_weight[base + 109ULL] << 8)
            );
            unsigned int a0 =
                (unsigned int)packed_weight[base + 96ULL] |
                ((unsigned int)packed_weight[base + 97ULL] << 8) |
                ((unsigned int)packed_weight[base + 98ULL] << 16) |
                ((unsigned int)packed_weight[base + 99ULL] << 24);
            unsigned int a1 =
                (unsigned int)packed_weight[base + 100ULL] |
                ((unsigned int)packed_weight[base + 101ULL] << 8) |
                ((unsigned int)packed_weight[base + 102ULL] << 16) |
                ((unsigned int)packed_weight[base + 103ULL] << 24);
            unsigned int a2 =
                (unsigned int)packed_weight[base + 104ULL] |
                ((unsigned int)packed_weight[base + 105ULL] << 8) |
                ((unsigned int)packed_weight[base + 106ULL] << 16) |
                ((unsigned int)packed_weight[base + 107ULL] << 24);
            const unsigned char* hmask = packed_weight + base;
            const unsigned char* quants = packed_weight + base + 32ULL;
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int half = group >> 2U;
                unsigned int local_group = group & 3U;
                unsigned int scale_index =
                    half * 8U + local_group * 2U + (lane >= 16U ? 1U : 0U);
                unsigned int hindex = lane;
                unsigned int qindex = half * 32U + hindex;
                unsigned int low =
                    ((unsigned int)quants[qindex] >> (local_group << 1U)) & 0x03U;
                unsigned int mask = 1U << (half * 4U + local_group);
                int high = ((unsigned int)hmask[hindex] & mask) != 0U ? 0 : 4;
                int scale = lokai_packed_q3_k_scale(a0, a1, a2, scale_index);
                unsigned int inblock = group * 32U + lane;
                unsigned long long column =
                    block * 256ULL + (unsigned long long)inblock;
                float weight = d * (float)(scale - 32) * (float)((int)low - high);
                sum += input[column] * weight;
            }
        }
    } else if (format_id == 4U && q4_q8_enabled != 0U) {
        if (q8 == 0 || q8_scales == 0 || (input_cols & 255ULL) != 0ULL) return;
        unsigned int pair = lane >> 3U;
            unsigned int segment = lane & 7U;
            unsigned int group0 = pair << 1U;
            unsigned int group1 = group0 + 1U;
            unsigned int position = segment << 2U;
            unsigned long long blocks_per_row = input_cols >> 8U;
            unsigned long long payload_row_base =
                output_row * blocks_per_row * 144ULL;
            for (unsigned long long block = 0ULL;
                 block < blocks_per_row;
                 ++block) {
                unsigned long long base = payload_row_base + block * 144ULL;
                float d = 0.0f;
                float dmin = 0.0f;
                unsigned int scale0 = 0U;
                unsigned int minimum0 = 0U;
                unsigned int scale1 = 0U;
                unsigned int minimum1 = 0U;
                if (segment == 0U) {
                    d = lokai_packed_f16_to_f32(
                        (unsigned short)packed_weight[base] |
                        ((unsigned short)packed_weight[base + 1ULL] << 8U)
                    );
                    dmin = lokai_packed_f16_to_f32(
                        (unsigned short)packed_weight[base + 2ULL] |
                        ((unsigned short)packed_weight[base + 3ULL] << 8U)
                    );
                    const unsigned char* scales = packed_weight + base + 4ULL;
                    unsigned int groups[2] = {group0, group1};
                    unsigned int* scale_targets[2] = {&scale0, &scale1};
                    unsigned int* minimum_targets[2] = {&minimum0, &minimum1};
#pragma unroll
                    for (unsigned int target = 0U; target < 2U; ++target) {
                        unsigned int target_group = groups[target];
                        if (target_group < 4U) {
                            *scale_targets[target] =
                                (unsigned int)(scales[target_group] & 0x3FU);
                            *minimum_targets[target] =
                                (unsigned int)(scales[4U + target_group] & 0x3FU);
                        } else {
                            unsigned int index = target_group - 4U;
                            unsigned int mixed = (unsigned int)scales[8U + index];
                            *scale_targets[target] =
                                (mixed & 0x0FU) |
                                (((unsigned int)scales[index] >> 2U) & 0x30U);
                            *minimum_targets[target] =
                                (mixed >> 4U) |
                                (((unsigned int)scales[4U + index] >> 2U) & 0x30U);
                        }
                    }
                }
                unsigned int source_lane = pair << 3U;
                d = __shfl_sync(0xFFFFFFFFU, d, source_lane);
                dmin = __shfl_sync(0xFFFFFFFFU, dmin, source_lane);
                scale0 = __shfl_sync(0xFFFFFFFFU, scale0, source_lane);
                minimum0 = __shfl_sync(0xFFFFFFFFU, minimum0, source_lane);
                scale1 = __shfl_sync(0xFFFFFFFFU, scale1, source_lane);
                minimum1 = __shfl_sync(0xFFFFFFFFU, minimum1, source_lane);

                unsigned int packed_q4 = *(const unsigned int*)(
                    packed_weight + base + 16ULL +
                    (unsigned long long)pair * 32ULL + position
                );
                int q4_low = (int)(packed_q4 & 0x0F0F0F0FU);
                int q4_high = (int)((packed_q4 >> 4U) & 0x0F0F0F0FU);
                unsigned long long activation_base = block << 8U;
                int activation0 = *(const int*)(
                    q8 + activation_base +
                    (unsigned long long)group0 * 32ULL + position
                );
                int activation1 = *(const int*)(
                    q8 + activation_base +
                    (unsigned long long)group1 * 32ULL + position
                );
                int dot0 = lokai_packed_dp4a(q4_low, activation0, 0);
                int dot1 = lokai_packed_dp4a(q4_high, activation1, 0);
                int activation_sum0 =
                    lokai_packed_dp4a(0x01010101, activation0, 0);
                int activation_sum1 =
                    lokai_packed_dp4a(0x01010101, activation1, 0);
                float activation_scale0 =
                    q8_scales[block * 8ULL + (unsigned long long)group0];
                float activation_scale1 =
                    q8_scales[block * 8ULL + (unsigned long long)group1];
                sum += activation_scale0 *
                    (d * (float)scale0 * (float)dot0 -
                     dmin * (float)minimum0 * (float)activation_sum0);
                sum += activation_scale1 *
                    (d * (float)scale1 * (float)dot1 -
                     dmin * (float)minimum1 * (float)activation_sum1);
            }
    } else if (format_id == 4U) {
        if ((input_cols & 255ULL) != 0ULL) return;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long weight_block = output_row * blocks_per_row;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = (weight_block + block) * 144ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8)
            );
            float dmin = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 2ULL] |
                ((unsigned short)packed_weight[base + 3ULL] << 8)
            );
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int inblock = group * 32U + lane;
                unsigned long long column =
                    block * 256ULL + (unsigned long long)inblock;
                sum += input[column] *
                    lokai_packed_q4_k_value(packed_weight, base, inblock, d, dmin);
            }
        }
    } else if (format_id == 7U && iq4_q8_enabled != 0U) {
        if (q8 == 0 || q8_scales == 0 || (input_cols & 255ULL) != 0ULL) return;
        unsigned int group = lane >> 2U;
        unsigned int segment = lane & 3U;
        unsigned int position = segment << 2U;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long payload_row_base = output_row * blocks_per_row * 136ULL;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = payload_row_base + block * 136ULL;
            float scale = 0.0f;
            if (segment == 0U) {
                float d = lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base] |
                    ((unsigned short)packed_weight[base + 1ULL] << 8U)
                );
                unsigned int scales_high =
                    (unsigned int)packed_weight[base + 2ULL] |
                    ((unsigned int)packed_weight[base + 3ULL] << 8U);
                unsigned int low =
                    ((unsigned int)packed_weight[base + 4ULL +
                     (unsigned long long)(group >> 1U)] >>
                     (4U * (group & 1U))) & 0x0FU;
                unsigned int high = (scales_high >> (2U * group)) & 0x03U;
                scale = d * (float)((int)(low | (high << 4U)) - 32);
            }
            scale = __shfl_sync(0xFFFFFFFFU, scale, group << 2U);

            unsigned int packed = *(const unsigned int*)(
                packed_weight + base + 8ULL +
                (unsigned long long)group * 16ULL + position
            );
            LokaiIq4PackedLookup weights = lokai_packed_iq4_nl_lookup(packed);
            unsigned long long activation_base =
                block * 256ULL + (unsigned long long)group * 32ULL + position;
            int activation_low = *(const int*)(q8 + activation_base);
            int activation_high = *(const int*)(q8 + activation_base + 16ULL);
            int dot = lokai_packed_dp4a(weights.low, activation_low, 0);
            dot = lokai_packed_dp4a(weights.high, activation_high, dot);
            float activation_scale =
                q8_scales[block * 8ULL + (unsigned long long)group];
            sum += activation_scale * scale * (float)dot;
        }
    } else if (format_id == 7U) {
        if ((input_cols & 255ULL) != 0ULL) return;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long weight_block = output_row * blocks_per_row;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = (weight_block + block) * 136ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base] |
                ((unsigned short)packed_weight[base + 1ULL] << 8)
            );
            unsigned int scales_high =
                (unsigned int)packed_weight[base + 2ULL] |
                ((unsigned int)packed_weight[base + 3ULL] << 8);
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int low =
                    ((unsigned int)packed_weight[
                        base + 4ULL + (unsigned long long)(group >> 1U)
                    ] >> (4U * (group & 1U))) & 0x0FU;
                unsigned int high = (scales_high >> (2U * group)) & 0x03U;
                float scale = d * (float)((int)(low | (high << 4U)) - 32);
                unsigned char packed = packed_weight[
                    base + 8ULL + (unsigned long long)(group * 16U + (lane & 15U))
                ];
                unsigned int quant_index = lane < 16U
                    ? (unsigned int)(packed & 0x0FU)
                    : (unsigned int)(packed >> 4U);
                unsigned long long column =
                    block * 256ULL + (unsigned long long)(group * 32U + lane);
                float weight =
                    scale * (float)lokai_packed_iq4_nl_value(quant_index);
                sum += input[column] * weight;
            }
        }
    } else if (format_id == 30U) {
        unsigned long long weight_row_base = output_row * input_cols;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long byte_index = (weight_row_base + column) << 1U;
            unsigned short raw =
                (unsigned short)packed_weight[byte_index] |
                ((unsigned short)packed_weight[byte_index + 1ULL] << 8);
            float weight = __uint_as_float(((unsigned int)raw) << 16);
            sum += input[column] * weight;
        }
    } else {
        return;
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) output[logical_row] = sum;
}

// Specialize the dominant Flash-Next Q3_K/Q3_K projection pair so the driver
// does not reserve registers for every packed format carried by the generic
// grouped kernel. The Q3_K and BF16 accumulation orders remain unchanged.
extern "C" __global__ void lokai_cuda_packed_flat_attention_q3_q3_projection_group_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned int format0,
    unsigned int format1,
    unsigned int format2,
    unsigned int format3,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long input_cols,
    unsigned int q2_q8_enabled,
    unsigned int q3_q8_enabled,
    unsigned int q4_q8_enabled,
    unsigned int iq4_q8_enabled
) {
    (void)q8;
    (void)q8_scales;
    (void)format0;
    (void)format1;
    (void)format2;
    (void)format3;
    (void)q2_q8_enabled;
    (void)q3_q8_enabled;
    (void)q4_q8_enabled;
    (void)iq4_q8_enabled;
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        input == 0 || output == 0 || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long logical_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long boundary1 = rows0 + rows1;
    unsigned long long boundary2 = boundary1 + rows2;
    unsigned long long total_rows = boundary2 + rows3;
    if (logical_row >= total_rows || blockIdx.y != 0U) return;

    const unsigned char* packed_weight;
    unsigned long long output_row;
    bool q3_row = logical_row < boundary1;
    if (logical_row < rows0) {
        packed_weight = weight0;
        output_row = logical_row;
    } else if (q3_row) {
        packed_weight = weight1;
        output_row = logical_row - rows0;
    } else if (logical_row < boundary2) {
        packed_weight = weight2;
        output_row = logical_row - boundary1;
    } else {
        packed_weight = weight3;
        output_row = logical_row - boundary2;
    }

    float sum = 0.0f;
    if (q3_row) {
        if ((input_cols & 255ULL) != 0ULL) return;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long weight_block = output_row * blocks_per_row;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = (weight_block + block) * 110ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 108ULL] |
                ((unsigned short)packed_weight[base + 109ULL] << 8)
            );
            unsigned int a0 =
                (unsigned int)packed_weight[base + 96ULL] |
                ((unsigned int)packed_weight[base + 97ULL] << 8) |
                ((unsigned int)packed_weight[base + 98ULL] << 16) |
                ((unsigned int)packed_weight[base + 99ULL] << 24);
            unsigned int a1 =
                (unsigned int)packed_weight[base + 100ULL] |
                ((unsigned int)packed_weight[base + 101ULL] << 8) |
                ((unsigned int)packed_weight[base + 102ULL] << 16) |
                ((unsigned int)packed_weight[base + 103ULL] << 24);
            unsigned int a2 =
                (unsigned int)packed_weight[base + 104ULL] |
                ((unsigned int)packed_weight[base + 105ULL] << 8) |
                ((unsigned int)packed_weight[base + 106ULL] << 16) |
                ((unsigned int)packed_weight[base + 107ULL] << 24);
            const unsigned char* hmask = packed_weight + base;
            const unsigned char* quants = packed_weight + base + 32ULL;
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int half = group >> 2U;
                unsigned int local_group = group & 3U;
                unsigned int scale_index =
                    half * 8U + local_group * 2U + (lane >= 16U ? 1U : 0U);
                unsigned int hindex = lane;
                unsigned int qindex = half * 32U + hindex;
                unsigned int low =
                    ((unsigned int)quants[qindex] >> (local_group << 1U)) & 0x03U;
                unsigned int mask = 1U << (half * 4U + local_group);
                int high = ((unsigned int)hmask[hindex] & mask) != 0U ? 0 : 4;
                int scale = lokai_packed_q3_k_scale(a0, a1, a2, scale_index);
                unsigned int inblock = group * 32U + lane;
                unsigned long long column =
                    block * 256ULL + (unsigned long long)inblock;
                float weight = d * (float)(scale - 32) * (float)((int)low - high);
                sum += input[column] * weight;
            }
        }
    } else {
        unsigned long long weight_row_base = output_row * input_cols;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long byte_index = (weight_row_base + column) << 1U;
            unsigned short raw =
                (unsigned short)packed_weight[byte_index] |
                ((unsigned short)packed_weight[byte_index + 1ULL] << 8);
            float weight = __uint_as_float(((unsigned int)raw) << 16);
            sum += input[column] * weight;
        }
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) output[logical_row] = sum;
}

// Adapt the cooperative Q3_K/Q8_1 MMVQ decomposition used by the MIT-licensed
// ggml/Basalt lineage to Lokai's separate Q8 code and F32 scale buffers. Four
// warps share each Q3 output row; the two narrow BF16 projections retain their
// established F32 accumulation path in the same grouped launch.
extern "C" __global__ void lokai_cuda_packed_flat_attention_q3_q3_cooperative_q8_projection_group_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned int format0,
    unsigned int format1,
    unsigned int format2,
    unsigned int format3,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long input_cols,
    unsigned int q2_q8_enabled,
    unsigned int q3_q8_enabled,
    unsigned int q4_q8_enabled,
    unsigned int iq4_q8_enabled,
    unsigned int q3_warp_rows_enabled
) {
    (void)format0;
    (void)format1;
    (void)format2;
    (void)format3;
    (void)q2_q8_enabled;
    (void)q4_q8_enabled;
    (void)iq4_q8_enabled;
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        q8 == 0 || q8_scales == 0 || output == 0 || q3_q8_enabled == 0U ||
        input_cols == 0ULL || (input_cols & 255ULL) != 0ULL ||
        blockDim.x != 128U || blockIdx.y != 0U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int tid = threadIdx.x;
    unsigned int q8_mask = q3_q8_enabled & 3U;
    unsigned long long q8_rows0 = (q8_mask & 1U) != 0U ? rows0 : 0ULL;
    unsigned long long q8_rows1 = (q8_mask & 2U) != 0U ? rows1 : 0ULL;
    unsigned long long q8_rows = q8_rows0 + q8_rows1;
    unsigned long long q8_grid = q3_warp_rows_enabled != 0U
        ? (q8_rows + 3ULL) >> 2U
        : q8_rows;

    // Each warp owns one row while its half-warps cover adjacent Q3 blocks.
    // Four section accumulators expose independent load/dot chains and remove
    // the shared-memory reduction required by the four-warps-per-row path.
    if (q3_warp_rows_enabled != 0U &&
        (unsigned long long)blockIdx.x < q8_grid) {
        unsigned long long q8_row =
            (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp;
        if (q8_row >= q8_rows) return;

        const unsigned char* packed_weight = q8_row < q8_rows0 ? weight0 : weight1;
        unsigned long long output_row =
            q8_row < q8_rows0 ? q8_row : q8_row - q8_rows0;
        unsigned long long logical_row =
            q8_row < q8_rows0 ? output_row : rows0 + output_row;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned int iqs = lane & 15U;
        unsigned int block_sub = lane >> 4U;
        float accumulators[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (unsigned long long block_group = 0ULL;
             block_group < blocks_per_row;
             block_group += 8ULL) {
#pragma unroll
            for (unsigned int section = 0U; section < 4U; ++section) {
                unsigned long long block =
                    block_group + 2ULL * (unsigned long long)section +
                    (unsigned long long)block_sub;
                if (block >= blocks_per_row) continue;

                unsigned long long base =
                    (output_row * blocks_per_row + block) * 110ULL;
                unsigned int quant_offset = iqs << 2U;
                const unsigned short* quant_pair =
                    (const unsigned short*)(packed_weight + base + 32ULL + quant_offset);
                int vl = (int)((unsigned int)quant_pair[0] |
                    ((unsigned int)quant_pair[1] << 16U));
                unsigned int mask_offset = (iqs & 7U) << 2U;
                const unsigned short* mask_pair =
                    (const unsigned short*)(packed_weight + base + mask_offset);
                int vh = ~((int)((unsigned int)mask_pair[0] |
                    ((unsigned int)mask_pair[1] << 16U)));
                unsigned int q8_offset = 4U * (iqs >> 3U);
                vh >>= q8_offset;
                unsigned int scale_offset =
                    iqs - (iqs & 7U) + ((iqs & 7U) >> 2U);
                unsigned int a0 =
                    (unsigned int)packed_weight[base + 96ULL] |
                    ((unsigned int)packed_weight[base + 97ULL] << 8U) |
                    ((unsigned int)packed_weight[base + 98ULL] << 16U) |
                    ((unsigned int)packed_weight[base + 99ULL] << 24U);
                unsigned int a1 =
                    (unsigned int)packed_weight[base + 100ULL] |
                    ((unsigned int)packed_weight[base + 101ULL] << 8U) |
                    ((unsigned int)packed_weight[base + 102ULL] << 16U) |
                    ((unsigned int)packed_weight[base + 103ULL] << 24U);
                unsigned int a2 =
                    (unsigned int)packed_weight[base + 104ULL] |
                    ((unsigned int)packed_weight[base + 105ULL] << 8U) |
                    ((unsigned int)packed_weight[base + 106ULL] << 16U) |
                    ((unsigned int)packed_weight[base + 107ULL] << 24U);
                float d = lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base + 108ULL] |
                    ((unsigned short)packed_weight[base + 109ULL] << 8U)
                );

                float block_sum = 0.0f;
#pragma unroll
                for (unsigned int index = 0U; index < 4U; ++index) {
                    unsigned int scale_index = scale_offset + 2U * index;
                    int scale =
                        lokai_packed_q3_k_scale(a0, a1, a2, scale_index) - 32;
                    int low = (vl >> (2U * index)) & 0x03030303;
                    int high = ((vh >> index) << 2U) & 0x04040404;
                    int packed_q3 = __vsubss4(low, high);
                    unsigned long long activation_group =
                        block * 8ULL + (unsigned long long)(q8_offset + index);
                    unsigned int activation_position = (iqs & 7U) << 2U;
                    int packed_q8 = *(const int*)(
                        q8 + activation_group * 32ULL +
                        (unsigned long long)activation_position
                    );
                    block_sum += q8_scales[activation_group] *
                        (float)(lokai_packed_dp4a(packed_q3, packed_q8, 0) * scale);
                }
                accumulators[section] += d * block_sum;
            }
        }

        float sum = accumulators[0];
        sum += accumulators[1];
        sum += accumulators[2];
        sum += accumulators[3];
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) output[logical_row] = sum;
        return;
    }

    if (q3_warp_rows_enabled == 0U &&
        (unsigned long long)blockIdx.x < q8_rows) {
        unsigned long long q8_row = (unsigned long long)blockIdx.x;
        const unsigned char* packed_weight = q8_row < q8_rows0 ? weight0 : weight1;
        unsigned long long output_row =
            q8_row < q8_rows0 ? q8_row : q8_row - q8_rows0;
        unsigned long long logical_row =
            q8_row < q8_rows0 ? output_row : rows0 + output_row;
        unsigned long long blocks_per_row = input_cols >> 8U;
        float sum = 0.0f;

        for (unsigned long long block = (unsigned long long)(tid >> 4U);
             block < blocks_per_row;
             block += 8ULL) {
            unsigned int iqs = tid & 15U;
            unsigned long long base =
                (output_row * blocks_per_row + block) * 110ULL;
            unsigned int quant_offset = iqs << 2U;
            const unsigned short* quant_pair =
                (const unsigned short*)(packed_weight + base + 32ULL + quant_offset);
            int vl = (int)((unsigned int)quant_pair[0] |
                ((unsigned int)quant_pair[1] << 16U));
            unsigned int mask_offset = (iqs & 7U) << 2U;
            const unsigned short* mask_pair =
                (const unsigned short*)(packed_weight + base + mask_offset);
            int vh = ~((int)((unsigned int)mask_pair[0] |
                ((unsigned int)mask_pair[1] << 16U)));
            unsigned int q8_offset = 4U * (iqs >> 3U);
            vh >>= q8_offset;
            unsigned int scale_offset =
                iqs - (iqs & 7U) + ((iqs & 7U) >> 2U);
            unsigned int a0 =
                (unsigned int)packed_weight[base + 96ULL] |
                ((unsigned int)packed_weight[base + 97ULL] << 8U) |
                ((unsigned int)packed_weight[base + 98ULL] << 16U) |
                ((unsigned int)packed_weight[base + 99ULL] << 24U);
            unsigned int a1 =
                (unsigned int)packed_weight[base + 100ULL] |
                ((unsigned int)packed_weight[base + 101ULL] << 8U) |
                ((unsigned int)packed_weight[base + 102ULL] << 16U) |
                ((unsigned int)packed_weight[base + 103ULL] << 24U);
            unsigned int a2 =
                (unsigned int)packed_weight[base + 104ULL] |
                ((unsigned int)packed_weight[base + 105ULL] << 8U) |
                ((unsigned int)packed_weight[base + 106ULL] << 16U) |
                ((unsigned int)packed_weight[base + 107ULL] << 24U);
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 108ULL] |
                ((unsigned short)packed_weight[base + 109ULL] << 8U)
            );

            float block_sum = 0.0f;
#pragma unroll
            for (unsigned int index = 0U; index < 4U; ++index) {
                unsigned int scale_index = scale_offset + 2U * index;
                int scale = lokai_packed_q3_k_scale(a0, a1, a2, scale_index) - 32;
                int low = (vl >> (2U * index)) & 0x03030303;
                int high = ((vh >> index) << 2U) & 0x04040404;
                int packed_q3 = __vsubss4(low, high);
                unsigned long long activation_group =
                    block * 8ULL + (unsigned long long)(q8_offset + index);
                unsigned int activation_position = (iqs & 7U) << 2U;
                int packed_q8 = *(const int*)(
                    q8 + activation_group * 32ULL +
                    (unsigned long long)activation_position
                );
                block_sum += q8_scales[activation_group] *
                    (float)(lokai_packed_dp4a(packed_q3, packed_q8, 0) * scale);
            }
            sum += d * block_sum;
        }

        __shared__ float partial[3][32];
        if (warp > 0U) partial[warp - 1U][lane] = sum;
        __syncthreads();
        if (warp != 0U) return;
#pragma unroll
        for (unsigned int other = 0U; other < 3U; ++other) {
            sum += partial[other][lane];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) output[logical_row] = sum;
        return;
    }

    unsigned long long f32_rows =
        ((q8_mask & 1U) == 0U ? rows0 : 0ULL) +
        ((q8_mask & 2U) == 0U ? rows1 : 0ULL) + rows2 + rows3;
    unsigned long long f32_block = (unsigned long long)blockIdx.x - q8_grid;
    unsigned long long f32_row = f32_block * 4ULL + (unsigned long long)warp;
    if (f32_row >= f32_rows) return;

    unsigned long long remaining = f32_row;
    const unsigned char* packed_weight = 0;
    unsigned long long output_row = 0ULL;
    unsigned long long logical_row = 0ULL;
    if ((q8_mask & 1U) == 0U) {
        if (remaining < rows0) {
            packed_weight = weight0;
            output_row = remaining;
            logical_row = remaining;
        } else {
            remaining -= rows0;
        }
    }
    if (packed_weight == 0 && (q8_mask & 2U) == 0U) {
        if (remaining < rows1) {
            packed_weight = weight1;
            output_row = remaining;
            logical_row = rows0 + remaining;
        } else {
            remaining -= rows1;
        }
    }
    if (packed_weight == 0) {
        if (remaining < rows2) {
            packed_weight = weight2;
            output_row = remaining;
            logical_row = rows0 + rows1 + remaining;
        } else {
            remaining -= rows2;
            if (remaining >= rows3) return;
            packed_weight = weight3;
            output_row = remaining;
            logical_row = rows0 + rows1 + rows2 + remaining;
        }
    }

    float sum = 0.0f;
    if (logical_row < rows0 + rows1) {
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long weight_block = output_row * blocks_per_row;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = (weight_block + block) * 110ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 108ULL] |
                ((unsigned short)packed_weight[base + 109ULL] << 8U)
            );
            unsigned int a0 =
                (unsigned int)packed_weight[base + 96ULL] |
                ((unsigned int)packed_weight[base + 97ULL] << 8U) |
                ((unsigned int)packed_weight[base + 98ULL] << 16U) |
                ((unsigned int)packed_weight[base + 99ULL] << 24U);
            unsigned int a1 =
                (unsigned int)packed_weight[base + 100ULL] |
                ((unsigned int)packed_weight[base + 101ULL] << 8U) |
                ((unsigned int)packed_weight[base + 102ULL] << 16U) |
                ((unsigned int)packed_weight[base + 103ULL] << 24U);
            unsigned int a2 =
                (unsigned int)packed_weight[base + 104ULL] |
                ((unsigned int)packed_weight[base + 105ULL] << 8U) |
                ((unsigned int)packed_weight[base + 106ULL] << 16U) |
                ((unsigned int)packed_weight[base + 107ULL] << 24U);
            const unsigned char* hmask = packed_weight + base;
            const unsigned char* quants = packed_weight + base + 32ULL;
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int half = group >> 2U;
                unsigned int local_group = group & 3U;
                unsigned int scale_index =
                    half * 8U + local_group * 2U + (lane >= 16U ? 1U : 0U);
                unsigned int low =
                    ((unsigned int)quants[half * 32U + lane] >>
                     (local_group << 1U)) & 0x03U;
                unsigned int mask = 1U << (half * 4U + local_group);
                int high = ((unsigned int)hmask[lane] & mask) != 0U ? 0 : 4;
                int scale = lokai_packed_q3_k_scale(a0, a1, a2, scale_index);
                unsigned long long column =
                    block * 256ULL + (unsigned long long)(group * 32U + lane);
                float weight = d * (float)(scale - 32) * (float)((int)low - high);
                sum += input[column] * weight;
            }
        }
    } else {
        unsigned long long weight_row_base = output_row * input_cols;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long byte_index = (weight_row_base + column) << 1U;
            unsigned short raw =
                (unsigned short)packed_weight[byte_index] |
                ((unsigned short)packed_weight[byte_index + 1ULL] << 8U);
            float weight = __uint_as_float(((unsigned int)raw) << 16U);
            sum += input[column] * weight;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) output[logical_row] = sum;
}

// Specialize the next-most-common Flash-Next pair. The first projection keeps
// the accepted IQ4_XS/Q8 DP4A path while the second keeps exact Q3_K/F32 order.
extern "C" __global__ void lokai_cuda_packed_flat_attention_iq4_q3_projection_group_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned int format0,
    unsigned int format1,
    unsigned int format2,
    unsigned int format3,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long input_cols,
    unsigned int q2_q8_enabled,
    unsigned int q3_q8_enabled,
    unsigned int q4_q8_enabled,
    unsigned int iq4_q8_enabled
) {
    (void)format0;
    (void)format1;
    (void)format2;
    (void)format3;
    (void)q2_q8_enabled;
    (void)q3_q8_enabled;
    (void)q4_q8_enabled;
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        input == 0 || output == 0 || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long logical_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long boundary1 = rows0 + rows1;
    unsigned long long boundary2 = boundary1 + rows2;
    unsigned long long total_rows = boundary2 + rows3;
    if (logical_row >= total_rows || blockIdx.y != 0U) return;

    const unsigned char* packed_weight;
    unsigned long long output_row;
    if (logical_row < rows0) {
        packed_weight = weight0;
        output_row = logical_row;
    } else if (logical_row < boundary1) {
        packed_weight = weight1;
        output_row = logical_row - rows0;
    } else if (logical_row < boundary2) {
        packed_weight = weight2;
        output_row = logical_row - boundary1;
    } else {
        packed_weight = weight3;
        output_row = logical_row - boundary2;
    }

    float sum = 0.0f;
    if (logical_row < rows0) {
        if (q8 == 0 || q8_scales == 0 || iq4_q8_enabled == 0U ||
            (input_cols & 255ULL) != 0ULL) {
            return;
        }
        unsigned int group = lane >> 2U;
        unsigned int segment = lane & 3U;
        unsigned int position = segment << 2U;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long payload_row_base = output_row * blocks_per_row * 136ULL;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = payload_row_base + block * 136ULL;
            float scale = 0.0f;
            if (segment == 0U) {
                float d = lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base] |
                    ((unsigned short)packed_weight[base + 1ULL] << 8U)
                );
                unsigned int scales_high =
                    (unsigned int)packed_weight[base + 2ULL] |
                    ((unsigned int)packed_weight[base + 3ULL] << 8U);
                unsigned int low =
                    ((unsigned int)packed_weight[
                        base + 4ULL + (unsigned long long)(group >> 1U)
                    ] >> (4U * (group & 1U))) & 0x0FU;
                unsigned int high = (scales_high >> (2U * group)) & 0x03U;
                scale = d * (float)((int)(low | (high << 4U)) - 32);
            }
            scale = __shfl_sync(0xFFFFFFFFU, scale, group << 2U);

            unsigned int packed = *(const unsigned int*)(
                packed_weight + base + 8ULL +
                (unsigned long long)group * 16ULL + position
            );
            LokaiIq4PackedLookup weights = lokai_packed_iq4_nl_lookup(packed);
            unsigned long long activation_base =
                block * 256ULL + (unsigned long long)group * 32ULL + position;
            int activation_low = *(const int*)(q8 + activation_base);
            int activation_high = *(const int*)(q8 + activation_base + 16ULL);
            int dot = lokai_packed_dp4a(weights.low, activation_low, 0);
            dot = lokai_packed_dp4a(weights.high, activation_high, dot);
            float activation_scale =
                q8_scales[block * 8ULL + (unsigned long long)group];
            sum += activation_scale * scale * (float)dot;
        }
    } else if (logical_row < boundary1) {
        if ((input_cols & 255ULL) != 0ULL) return;
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long weight_block = output_row * blocks_per_row;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = (weight_block + block) * 110ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 108ULL] |
                ((unsigned short)packed_weight[base + 109ULL] << 8)
            );
            unsigned int a0 =
                (unsigned int)packed_weight[base + 96ULL] |
                ((unsigned int)packed_weight[base + 97ULL] << 8) |
                ((unsigned int)packed_weight[base + 98ULL] << 16) |
                ((unsigned int)packed_weight[base + 99ULL] << 24);
            unsigned int a1 =
                (unsigned int)packed_weight[base + 100ULL] |
                ((unsigned int)packed_weight[base + 101ULL] << 8) |
                ((unsigned int)packed_weight[base + 102ULL] << 16) |
                ((unsigned int)packed_weight[base + 103ULL] << 24);
            unsigned int a2 =
                (unsigned int)packed_weight[base + 104ULL] |
                ((unsigned int)packed_weight[base + 105ULL] << 8) |
                ((unsigned int)packed_weight[base + 106ULL] << 16) |
                ((unsigned int)packed_weight[base + 107ULL] << 24);
            const unsigned char* hmask = packed_weight + base;
            const unsigned char* quants = packed_weight + base + 32ULL;
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int half = group >> 2U;
                unsigned int local_group = group & 3U;
                unsigned int scale_index =
                    half * 8U + local_group * 2U + (lane >= 16U ? 1U : 0U);
                unsigned int hindex = lane;
                unsigned int qindex = half * 32U + hindex;
                unsigned int low =
                    ((unsigned int)quants[qindex] >> (local_group << 1U)) & 0x03U;
                unsigned int mask = 1U << (half * 4U + local_group);
                int high = ((unsigned int)hmask[hindex] & mask) != 0U ? 0 : 4;
                int scale = lokai_packed_q3_k_scale(a0, a1, a2, scale_index);
                unsigned int inblock = group * 32U + lane;
                unsigned long long column =
                    block * 256ULL + (unsigned long long)inblock;
                float weight = d * (float)(scale - 32) * (float)((int)low - high);
                sum += input[column] * weight;
            }
        }
    } else {
        unsigned long long weight_row_base = output_row * input_cols;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long byte_index = (weight_row_base + column) << 1U;
            unsigned short raw =
                (unsigned short)packed_weight[byte_index] |
                ((unsigned short)packed_weight[byte_index + 1ULL] << 8);
            float weight = __uint_as_float(((unsigned int)raw) << 16);
            sum += input[column] * weight;
        }
    }

#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) output[logical_row] = sum;
}


// Cooperatively execute the IQ4_XS first projection with Q8_1 activations while
// retaining the exact Q3_K/F32 and narrow BF16 paths. The four-warp IQ4 work
// schedule follows the MIT-licensed ggml/Basalt MMVQ lineage, adapted to
// Lokai's separate activation-code and F32-scale buffers. Warp 0 preserves
// the canonical block-order accumulation after cooperative unpack and dots.
extern "C" __global__ void lokai_cuda_packed_flat_attention_iq4_q3_cooperative_q8_projection_group_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const unsigned char* __restrict__ weight2,
    const unsigned char* __restrict__ weight3,
    const float* __restrict__ input,
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    float* __restrict__ output,
    unsigned int format0,
    unsigned int format1,
    unsigned int format2,
    unsigned int format3,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long rows2,
    unsigned long long rows3,
    unsigned long long input_cols,
    unsigned int q2_q8_enabled,
    unsigned int q3_q8_enabled,
    unsigned int q4_q8_enabled,
    unsigned int iq4_q8_enabled
) {
    (void)format0;
    (void)format1;
    (void)format2;
    (void)format3;
    (void)q2_q8_enabled;
    (void)q3_q8_enabled;
    (void)q4_q8_enabled;
    if (weight0 == 0 || weight1 == 0 || weight2 == 0 || weight3 == 0 ||
        input == 0 || q8 == 0 || q8_scales == 0 || output == 0 ||
        iq4_q8_enabled == 0U || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || blockDim.x != 128U ||
        blockIdx.y != 0U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    if ((unsigned long long)blockIdx.x < rows0) {
        unsigned long long output_row = (unsigned long long)blockIdx.x;
        unsigned long long blocks_per_row = input_cols >> 8U;
        if (blocks_per_row != 10ULL) return;
        __shared__ float block_scale[10][32];
        __shared__ int block_dot[10][32];
        for (unsigned long long block = (unsigned long long)warp;
             block < blocks_per_row;
             block += 4ULL) {
            unsigned long long base =
                (output_row * blocks_per_row + block) * 136ULL;
            unsigned int group = lane >> 2U;
            unsigned int segment = lane & 3U;
            unsigned int position = segment << 2U;
            float scale = 0.0f;
            if (segment == 0U) {
                float d = lokai_packed_f16_to_f32(
                    (unsigned short)weight0[base] |
                    ((unsigned short)weight0[base + 1ULL] << 8U)
                );
                unsigned int scales_high =
                    (unsigned int)weight0[base + 2ULL] |
                    ((unsigned int)weight0[base + 3ULL] << 8U);
                unsigned int low =
                    ((unsigned int)weight0[
                        base + 4ULL + (unsigned long long)(group >> 1U)
                    ] >> (4U * (group & 1U))) & 0x0FU;
                unsigned int high = (scales_high >> (2U * group)) & 0x03U;
                scale = d * (float)((int)(low | (high << 4U)) - 32);
            }
            scale = __shfl_sync(0xFFFFFFFFU, scale, group << 2U);

            unsigned int packed = *(const unsigned int*)(
                weight0 + base + 8ULL +
                (unsigned long long)group * 16ULL + position
            );
            LokaiIq4PackedLookup weights = lokai_packed_iq4_nl_lookup(packed);
            unsigned long long activation_base =
                block * 256ULL +
                (unsigned long long)group * 32ULL + position;
            int activation_low = *(const int*)(q8 + activation_base);
            int activation_high = *(const int*)(q8 + activation_base + 16ULL);
            int dot = lokai_packed_dp4a(weights.low, activation_low, 0);
            dot = lokai_packed_dp4a(weights.high, activation_high, dot);
            float activation_scale =
                q8_scales[block * 8ULL + (unsigned long long)group];
            block_scale[block][lane] = activation_scale * scale;
            block_dot[block][lane] = dot;
        }

        __syncthreads();
        if (warp != 0U) return;
        float sum = 0.0f;
#pragma unroll
        for (unsigned int block = 0U; block < 10U; ++block) {
            sum += block_scale[block][lane] * (float)block_dot[block][lane];
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) output[output_row] = sum;
        return;
    }

    unsigned long long remaining_rows = rows1 + rows2 + rows3;
    unsigned long long remaining_block = (unsigned long long)blockIdx.x - rows0;
    unsigned long long remaining_row =
        remaining_block * 4ULL + (unsigned long long)warp;
    if (remaining_row >= remaining_rows) return;
    const unsigned char* packed_weight;
    unsigned long long output_row;
    unsigned long long logical_row = rows0 + remaining_row;
    bool q3_row = remaining_row < rows1;
    if (q3_row) {
        packed_weight = weight1;
        output_row = remaining_row;
    } else if (remaining_row < rows1 + rows2) {
        packed_weight = weight2;
        output_row = remaining_row - rows1;
    } else {
        packed_weight = weight3;
        output_row = remaining_row - rows1 - rows2;
    }

    float sum = 0.0f;
    if (q3_row) {
        unsigned long long blocks_per_row = input_cols >> 8U;
        unsigned long long weight_block = output_row * blocks_per_row;
        for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
            unsigned long long base = (weight_block + block) * 110ULL;
            float d = lokai_packed_f16_to_f32(
                (unsigned short)packed_weight[base + 108ULL] |
                ((unsigned short)packed_weight[base + 109ULL] << 8U)
            );
            unsigned int a0 =
                (unsigned int)packed_weight[base + 96ULL] |
                ((unsigned int)packed_weight[base + 97ULL] << 8U) |
                ((unsigned int)packed_weight[base + 98ULL] << 16U) |
                ((unsigned int)packed_weight[base + 99ULL] << 24U);
            unsigned int a1 =
                (unsigned int)packed_weight[base + 100ULL] |
                ((unsigned int)packed_weight[base + 101ULL] << 8U) |
                ((unsigned int)packed_weight[base + 102ULL] << 16U) |
                ((unsigned int)packed_weight[base + 103ULL] << 24U);
            unsigned int a2 =
                (unsigned int)packed_weight[base + 104ULL] |
                ((unsigned int)packed_weight[base + 105ULL] << 8U) |
                ((unsigned int)packed_weight[base + 106ULL] << 16U) |
                ((unsigned int)packed_weight[base + 107ULL] << 24U);
            const unsigned char* hmask = packed_weight + base;
            const unsigned char* quants = packed_weight + base + 32ULL;
#pragma unroll
            for (unsigned int group = 0U; group < 8U; ++group) {
                unsigned int half = group >> 2U;
                unsigned int local_group = group & 3U;
                unsigned int scale_index =
                    half * 8U + local_group * 2U + (lane >= 16U ? 1U : 0U);
                unsigned int low =
                    ((unsigned int)quants[half * 32U + lane] >>
                     (local_group << 1U)) & 0x03U;
                unsigned int mask = 1U << (half * 4U + local_group);
                int high = ((unsigned int)hmask[lane] & mask) != 0U ? 0 : 4;
                int scale = lokai_packed_q3_k_scale(a0, a1, a2, scale_index);
                unsigned long long column =
                    block * 256ULL + (unsigned long long)(group * 32U + lane);
                float weight = d * (float)(scale - 32) * (float)((int)low - high);
                sum += input[column] * weight;
            }
        }
    } else {
        unsigned long long weight_row_base = output_row * input_cols;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long byte_index = (weight_row_base + column) << 1U;
            unsigned short raw =
                (unsigned short)packed_weight[byte_index] |
                ((unsigned short)packed_weight[byte_index + 1ULL] << 8U);
            float weight = __uint_as_float(((unsigned int)raw) << 16U);
            sum += input[column] * weight;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) output[logical_row] = sum;
}

// The beta and alpha projections share the same input and each owns 48 BF16
// rows. Pack them into one launch that can execute beside the two large packed
// projections without changing either BF16 row's accumulation order.
extern "C" __global__ void lokai_cuda_packed_bf16_projection_pair_pb1_f32(
    const unsigned char* __restrict__ weight0,
    const unsigned char* __restrict__ weight1,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long rows0,
    unsigned long long rows1,
    unsigned long long input_cols
) {
    if (weight0 == 0 || weight1 == 0 || input == 0 || output == 0 ||
        rows0 == 0ULL || rows1 == 0ULL || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long logical_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (logical_row >= rows0 + rows1 || blockIdx.y != 0U) return;

    const unsigned char* packed_weight = logical_row < rows0 ? weight0 : weight1;
    unsigned long long output_row =
        logical_row < rows0 ? logical_row : logical_row - rows0;
    unsigned long long weight_row_base = output_row * input_cols;
    float sum = 0.0f;
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long byte_index = (weight_row_base + column) << 1U;
        unsigned short raw =
            (unsigned short)packed_weight[byte_index] |
            ((unsigned short)packed_weight[byte_index + 1ULL] << 8);
        float weight = __uint_as_float(((unsigned int)raw) << 16);
        sum += input[column] * weight;
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) output[logical_row] = sum;
}

extern "C" __global__ void lokai_cuda_packed_bf16_top1_segments_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    __shared__ float warp_best_vals[8];
    __shared__ unsigned long long warp_best_idxs[8];

    if (packed_weight == 0 || input == 0 || out_vals == 0 || out_idxs == 0 ||
        nonfinite_count == 0 || output_rows == 0ULL || input_cols == 0ULL ||
        blockDim.x != 256U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long first_output_row =
        (unsigned long long)blockIdx.x * 256ULL +
        (unsigned long long)warp * 32ULL;
    float warp_best = -3.4028234663852886e38f;
    unsigned long long warp_best_i = 18446744073709551615ULL;

    for (unsigned int local_row = 0U; local_row < 32U; ++local_row) {
        unsigned long long output_row = first_output_row + (unsigned long long)local_row;
        float sum = 0.0f;
        if (output_row < output_rows) {
            unsigned long long weight_row_base = output_row * input_cols;
            for (unsigned long long column = (unsigned long long)lane;
                 column < input_cols;
                 column += 32ULL) {
                unsigned long long weight_index = weight_row_base + column;
                unsigned long long byte_index = weight_index << 1U;
                unsigned short raw =
                    (unsigned short)packed_weight[byte_index] |
                    ((unsigned short)packed_weight[byte_index + 1ULL] << 8);
                float weight = __uint_as_float(((unsigned int)raw) << 16);
                sum += input[column] * weight;
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U && output_row < output_rows) {
            if (!isfinite(sum)) atomicAdd(nonfinite_count, 1ULL);
            if (sum > warp_best || (sum == warp_best && output_row < warp_best_i)) {
                warp_best = sum;
                warp_best_i = output_row;
            }
        }
    }
    if (lane == 0U) {
        warp_best_vals[warp] = warp_best;
        warp_best_idxs[warp] = warp_best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float block_best = warp_best_vals[0];
        unsigned long long block_best_i = warp_best_idxs[0];
        for (unsigned int candidate = 1U; candidate < 8U; ++candidate) {
            float value = warp_best_vals[candidate];
            unsigned long long index = warp_best_idxs[candidate];
            if (value > block_best || (value == block_best && index < block_best_i)) {
                block_best = value;
                block_best_i = index;
            }
        }
        out_vals[blockIdx.x] = block_best;
        out_idxs[blockIdx.x] = (long long)block_best_i;
    }
}

extern "C" __global__ void lokai_cuda_packed_bf16_router_topk_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned long long top_k
) {
    const unsigned int max_top_k = 16U;
    const unsigned int warp_count = 8U;
    __shared__ float warp_best_vals[warp_count * max_top_k];
    __shared__ unsigned long long warp_best_idxs[warp_count * max_top_k];
    __shared__ unsigned int warp_nonfinite[warp_count];

    if (packed_weight == 0 || input == 0 || out_vals == 0 || out_idxs == 0 ||
        nonfinite_count == 0 || output_rows == 0ULL || output_rows > 512ULL ||
        input_cols == 0ULL || top_k == 0ULL || top_k > (unsigned long long)max_top_k ||
        blockDim.x != 256U || blockIdx.x != 0U || blockIdx.y != 0U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int k_eff = (unsigned int)top_k;
    unsigned long long rows_per_warp = (output_rows + 7ULL) >> 3U;
    unsigned long long row_begin = (unsigned long long)warp * rows_per_warp;
    unsigned long long row_end = min(output_rows, row_begin + rows_per_warp);
    float local_best_vals[max_top_k];
    unsigned long long local_best_idxs[max_top_k];
    unsigned int local_nonfinite = 0U;
#pragma unroll
    for (unsigned int rank = 0U; rank < max_top_k; ++rank) {
        local_best_vals[rank] = -3.4028234663852886e38f;
        local_best_idxs[rank] = 18446744073709551615ULL;
    }

    for (unsigned long long output_row = row_begin; output_row < row_end; ++output_row) {
        unsigned long long weight_row_base = output_row * input_cols;
        float sum = 0.0f;
        for (unsigned long long column = (unsigned long long)lane;
             column < input_cols;
             column += 32ULL) {
            unsigned long long byte_index = (weight_row_base + column) << 1U;
            unsigned short raw =
                (unsigned short)packed_weight[byte_index] |
                ((unsigned short)packed_weight[byte_index + 1ULL] << 8U);
            float weight = __uint_as_float(((unsigned int)raw) << 16U);
            sum += input[column] * weight;
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U) {
            if (!isfinite(sum)) ++local_nonfinite;
            unsigned int insertion = k_eff;
            for (unsigned int rank = 0U; rank < k_eff; ++rank) {
                if (sum > local_best_vals[rank] ||
                    (sum == local_best_vals[rank] && output_row < local_best_idxs[rank])) {
                    insertion = rank;
                    break;
                }
            }
            if (insertion < k_eff) {
                for (unsigned int rank = k_eff - 1U; rank > insertion; --rank) {
                    local_best_vals[rank] = local_best_vals[rank - 1U];
                    local_best_idxs[rank] = local_best_idxs[rank - 1U];
                }
                local_best_vals[insertion] = sum;
                local_best_idxs[insertion] = output_row;
            }
        }
    }

    if (lane == 0U) {
        unsigned int base = warp * max_top_k;
        for (unsigned int rank = 0U; rank < k_eff; ++rank) {
            warp_best_vals[base + rank] = local_best_vals[rank];
            warp_best_idxs[base + rank] = local_best_idxs[rank];
        }
        warp_nonfinite[warp] = local_nonfinite;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float global_best_vals[max_top_k];
        unsigned long long global_best_idxs[max_top_k];
#pragma unroll
        for (unsigned int rank = 0U; rank < max_top_k; ++rank) {
            global_best_vals[rank] = -3.4028234663852886e38f;
            global_best_idxs[rank] = 18446744073709551615ULL;
        }
        unsigned long long total_nonfinite = 0ULL;
        for (unsigned int source_warp = 0U; source_warp < warp_count; ++source_warp) {
            total_nonfinite += (unsigned long long)warp_nonfinite[source_warp];
            unsigned int base = source_warp * max_top_k;
            for (unsigned int candidate_rank = 0U; candidate_rank < k_eff; ++candidate_rank) {
                float candidate = warp_best_vals[base + candidate_rank];
                unsigned long long candidate_i = warp_best_idxs[base + candidate_rank];
                if (candidate_i == 18446744073709551615ULL) continue;
                unsigned int insertion = k_eff;
                for (unsigned int rank = 0U; rank < k_eff; ++rank) {
                    if (candidate > global_best_vals[rank] ||
                        (candidate == global_best_vals[rank] &&
                         candidate_i < global_best_idxs[rank])) {
                        insertion = rank;
                        break;
                    }
                }
                if (insertion < k_eff) {
                    for (unsigned int rank = k_eff - 1U; rank > insertion; --rank) {
                        global_best_vals[rank] = global_best_vals[rank - 1U];
                        global_best_idxs[rank] = global_best_idxs[rank - 1U];
                    }
                    global_best_vals[insertion] = candidate;
                    global_best_idxs[insertion] = candidate_i;
                }
            }
        }
        *nonfinite_count = total_nonfinite;

        float maximum = global_best_vals[0];
        float probability_sum = 0.0f;
        for (unsigned int rank = 0U; rank < k_eff; ++rank) {
            float probability = (float)exp((double)(global_best_vals[rank] - maximum));
            global_best_vals[rank] = probability;
            probability_sum = __fadd_rn(probability_sum, probability);
        }
        if (!isfinite(probability_sum) || probability_sum <= 0.0f) {
            out_vals[0] = 0.0f / 0.0f;
            return;
        }
        for (unsigned int rank = 0U; rank < k_eff; ++rank) {
            out_vals[rank] = __fdiv_rn(global_best_vals[rank], probability_sum);
            out_idxs[rank] = (long long)global_best_idxs[rank];
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_q5_k_top1_segments_pb1_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long output_rows,
    unsigned long long input_cols
) {
    __shared__ float warp_best_vals[8];
    __shared__ unsigned long long warp_best_idxs[8];

    if (packed_weight == 0 || input == 0 || out_vals == 0 || out_idxs == 0 ||
        nonfinite_count == 0 || output_rows == 0ULL || input_cols == 0ULL ||
        (input_cols & 255ULL) != 0ULL || blockDim.x != 256U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long first_output_row =
        (unsigned long long)blockIdx.x * 256ULL +
        (unsigned long long)warp * 32ULL;
    float warp_best = -3.4028234663852886e38f;
    unsigned long long warp_best_i = 18446744073709551615ULL;

    for (unsigned int local_row = 0U; local_row < 32U; ++local_row) {
        unsigned long long output_row = first_output_row + (unsigned long long)local_row;
        float sum = 0.0f;
        if (output_row < output_rows) {
            unsigned long long blocks_per_row = input_cols >> 8U;
            unsigned long long weight_block = output_row * blocks_per_row;
            for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
                unsigned long long base = (weight_block + block) * 176ULL;
                float d = lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base] |
                    ((unsigned short)packed_weight[base + 1ULL] << 8)
                );
                float dmin = lokai_packed_f16_to_f32(
                    (unsigned short)packed_weight[base + 2ULL] |
                    ((unsigned short)packed_weight[base + 3ULL] << 8)
                );
                const unsigned char* scales = packed_weight + base + 4ULL;
                const unsigned char* high_bits = packed_weight + base + 16ULL;
                const unsigned char* quants = packed_weight + base + 48ULL;
#pragma unroll
                for (unsigned int group = 0U; group < 8U; ++group) {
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
                    unsigned long long column =
                        block * 256ULL + (unsigned long long)(group * 32U + lane);
                    float weight =
                        (float)quant * (d * (float)scale_value) - dmin * (float)minimum_value;
                    sum += input[column] * weight;
                }
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane == 0U && output_row < output_rows) {
            if (!isfinite(sum)) atomicAdd(nonfinite_count, 1ULL);
            if (sum > warp_best || (sum == warp_best && output_row < warp_best_i)) {
                warp_best = sum;
                warp_best_i = output_row;
            }
        }
    }
    if (lane == 0U) {
        warp_best_vals[warp] = warp_best;
        warp_best_idxs[warp] = warp_best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float block_best = warp_best_vals[0];
        unsigned long long block_best_i = warp_best_idxs[0];
        for (unsigned int candidate = 1U; candidate < 8U; ++candidate) {
            float value = warp_best_vals[candidate];
            unsigned long long index = warp_best_idxs[candidate];
            if (value > block_best || (value == block_best && index < block_best_i)) {
                block_best = value;
                block_best_i = index;
            }
        }
        out_vals[blockIdx.x] = block_best;
        out_idxs[blockIdx.x] = (long long)block_best_i;
    }
}

// format_id: 40 = Q4_0, 41 = IQ4_NL, 50 = Q5_0, 80 = Q8_0.
__device__ __forceinline__ float lokai_packed_classic_value(
    unsigned int format_id,
    const unsigned char* __restrict__ payload,
    unsigned long long block_id,
    unsigned int lane
) {
    unsigned long long block_bytes = format_id == 50U ? 22ULL : (format_id == 80U ? 34ULL : 18ULL);
    unsigned long long base = block_id * block_bytes;
    float scale = lokai_packed_f16_to_f32(
        (unsigned short)payload[base] | ((unsigned short)payload[base + 1ULL] << 8)
    );
    if (format_id == 80U) {
        return (float)((signed char)payload[base + 2ULL + (unsigned long long)lane]) * scale;
    }
    if (format_id == 50U) {
        unsigned int low = lane < 16U
            ? (unsigned int)(payload[base + 6ULL + (unsigned long long)lane] & 0x0FU)
            : (unsigned int)(payload[base + 6ULL + (unsigned long long)(lane - 16U)] >> 4);
        unsigned int high =
            ((unsigned int)payload[base + 2ULL + (unsigned long long)(lane >> 3)] >>
             (lane & 7U)) & 1U;
        return (float)((int)(low | (high << 4)) - 16) * scale;
    }
    unsigned char packed = payload[base + 2ULL + (unsigned long long)(lane & 15U)];
    unsigned int quant_index = lane < 16U
        ? (unsigned int)(packed & 0x0FU)
        : (unsigned int)(packed >> 4);
    if (format_id == 41U) {
        return scale * (float)lokai_packed_iq4_nl_value(quant_index);
    }
    return (float)((int)quant_index - 8) * scale;
}

extern "C" __global__ void lokai_cuda_packed_linear_classic_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 31ULL) != 0ULL ||
        (format_id != 40U && format_id != 41U && format_id != 50U && format_id != 80U) ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (output_row >= output_rows || batch_row >= batch) return;

    unsigned long long blocks_per_row = input_cols >> 5U;
    unsigned long long row_block_base = output_row * blocks_per_row;
    unsigned long long input_row_base = batch_row * input_cols;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        sum += input[input_row_base + (block << 5U) + (unsigned long long)lane] *
            lokai_packed_classic_value(format_id, packed_weight, row_block_base + block, lane);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0U) {
        unsigned long long index = batch_row * output_rows + output_row;
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[index];
        output[index] = value;
    }
}

// Decode-only execution view: int8 codes are contiguous, followed by the
// original fp16 scale bits. The canonical interleaved Q8 tensor is unchanged.
extern "C" __global__ void lokai_cuda_packed_linear_q8_split_scale_pb1_f32(
    const unsigned char* __restrict__ split_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (!split_weight || !input || !output || batch != 1ULL ||
        !output_rows || !input_cols || (input_cols & 31ULL) != 0ULL ||
        format_id != 80U || blockDim.x < 32U || (blockDim.x & 31U) != 0U) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U) + warp;
    if (row >= output_rows || blockIdx.y != 0U) return;
    const unsigned long long blocks = input_cols >> 5U;
    const unsigned char* codes = split_weight + row * input_cols;
    const unsigned char* scales = split_weight + output_rows * input_cols + row * blocks * 2ULL;
    float sum = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks; ++block) {
        const unsigned char* p = scales + block * 2ULL;
        const unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8U);
        const float scale = lokai_packed_f16_to_f32(bits);
        const signed char code = (signed char)codes[(block << 5U) + lane];
        sum += input[(block << 5U) + lane] * ((float)code * scale);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U)
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[row];
        output[row] = value;
    }
}

// Four consecutive blocks are interleaved by lane. Each register load
// supplies four original codes; scale and accumulation order are unchanged.
extern "C" __global__ void lokai_cuda_packed_linear_q8_stripes_pb1_f32(
    const unsigned char* __restrict__ view,
    const float* __restrict__ x,
    float* __restrict__ result,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long input_cols,
    float alpha, float beta, unsigned int format_id
) {
    if (!view || !x || !result || batch != 1ULL || !rows || !input_cols ||
        (input_cols & 255ULL) || format_id != 80U || blockIdx.y ||
        (blockDim.x & 31U) || (reinterpret_cast<unsigned long long>(view) & 3ULL)) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U)
        + (threadIdx.x >> 5U);
    if (row >= rows) return;
    const unsigned long long blocks = input_cols >> 5U;
    const unsigned char* codes = view + row * input_cols;
    const auto* scales = reinterpret_cast<const unsigned short*>(view + rows * input_cols)
        + row * blocks;
    float total = 0.0f;
#pragma unroll 2
    for (unsigned long long b = 0; b < blocks; b += 8) {
        const auto* words = reinterpret_cast<const unsigned int*>(codes + b * 32ULL);
        const unsigned int raw[2] = {words[lane], words[32 + lane]};
        float values[8];
#pragma unroll
        for (unsigned int i = 0; i < 8; ++i) {
            const signed char code = (signed char)(raw[i >> 2U] >> ((i & 3U) * 8U));
            values[i] = (float)code * lokai_packed_f16_to_f32(scales[b + i]);
        }
#pragma unroll
        for (unsigned int i = 0; i < 8; ++i)
            total += x[(b + i) * 32ULL + lane] * values[i];
    }
#pragma unroll
    for (unsigned int d = 16; d; d >>= 1U)
        total += __shfl_down_sync(0xffffffffU, total, d);
    if (lane == 0U) {
        float value = alpha * total;
        if (beta != 0.0f) value += beta * result[row];
        result[row] = value;
    }
}

// Issue several independent block loads before their ordered accumulation.
// This is still Q8 weights times the original F32 activation, not Q8 activations.
extern "C" __global__ void lokai_cuda_packed_linear_q8_f32_pipeline_pb1(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (packed_weight == 0 || input == 0 || output == 0 || batch != 1ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 31ULL) != 0ULL ||
        format_id != 80U || blockDim.x < 32U || (blockDim.x & 31U) != 0U) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U)
        + (threadIdx.x >> 5U);
    if (row >= output_rows || blockIdx.y != 0U) return;
    const unsigned long long blocks = input_cols >> 5U;
    const unsigned char* row_weight = packed_weight + row * blocks * 34ULL;
    float sum = 0.0f;
    unsigned long long block = 0ULL;
    for (; block + 4ULL <= blocks; block += 4ULL) {
        float weights[4], values[4];
#pragma unroll
        for (unsigned int j = 0U; j < 4U; ++j) {
            const unsigned char* p = row_weight + (block + j) * 34ULL;
            const unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8U);
            weights[j] = (float)((signed char)p[2U + lane]) * lokai_packed_f16_to_f32(bits);
            values[j] = input[((block + j) << 5U) + lane];
        }
#pragma unroll
        for (unsigned int j = 0U; j < 4U; ++j) sum += values[j] * weights[j];
    }
    for (; block < blocks; ++block) {
        const unsigned char* p = row_weight + block * 34ULL;
        const unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8U);
        float weight = (float)((signed char)p[2U + lane]) * lokai_packed_f16_to_f32(bits);
        sum += input[(block << 5U) + lane] * weight;
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U)
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[row];
        output[row] = value;
    }
}

// Four values share one scale conversion and one vector activation load.
// Activations remain F32; only the reduction order differs from classic GEMV.
extern "C" __global__ void lokai_cuda_packed_linear_q8_f32_vector_pb1(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    if (!packed_weight || !input || !output || batch != 1ULL || !output_rows ||
        !input_cols || (input_cols & 127ULL) || format_id != 80U ||
        blockDim.x < 32U || (blockDim.x & 31U) ||
        (reinterpret_cast<unsigned long long>(input) & 15ULL)) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U)
        + (threadIdx.x >> 5U);
    if (row >= output_rows || blockIdx.y != 0U) return;
    const unsigned long long blocks = input_cols >> 5U;
    const unsigned char* row_weight = packed_weight + row * blocks * 34ULL;
    const unsigned int group = lane >> 3U;
    const unsigned int local = lane & 7U;
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
    for (unsigned long long block = group; block < blocks; block += 4ULL) {
        const unsigned char* p = row_weight + block * 34ULL;
        const unsigned short scale_bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8U);
        const float scale = lokai_packed_f16_to_f32(scale_bits);
        const unsigned char* codes = p + 2ULL + local * 4U;
        unsigned int packed;
        if ((reinterpret_cast<unsigned long long>(codes) & 3ULL) == 0ULL) {
            packed = *reinterpret_cast<const unsigned int*>(codes);
        } else if ((reinterpret_cast<unsigned long long>(codes) & 1ULL) == 0ULL) {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(codes);
            packed = (unsigned int)h[0] | ((unsigned int)h[1] << 16U);
        } else {
            packed = (unsigned int)codes[0] | ((unsigned int)codes[1] << 8U)
                | ((unsigned int)codes[2] << 16U) | ((unsigned int)codes[3] << 24U);
        }
        const float4 x = *reinterpret_cast<const float4*>(input + block * 32ULL + local * 4U);
        a += x.x * (scale * (float)(signed char)(packed));
        b += x.y * (scale * (float)(signed char)(packed >> 8U));
        c += x.z * (scale * (float)(signed char)(packed >> 16U));
        d += x.w * (scale * (float)(signed char)(packed >> 24U));
    }
    float sum = ((a + b) + c) + d;
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U)
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[row];
        output[row] = value;
    }
}

extern "C" __global__ void lokai_cuda_packed_linear_classic_rows16_f32(
    const unsigned char* __restrict__ packed_weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    float alpha,
    float beta,
    unsigned int format_id
) {
    constexpr unsigned int rows_per_tile = 16U;
    if (packed_weight == 0 || input == 0 || output == 0 || batch == 0ULL ||
        output_rows == 0ULL || input_cols == 0ULL || (input_cols & 31ULL) != 0ULL ||
        (format_id != 40U && format_id != 41U && format_id != 50U && format_id != 80U) ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_base =
        (unsigned long long)blockIdx.y * (unsigned long long)rows_per_tile;
    if (output_row >= output_rows || batch_base >= batch) return;

    unsigned int tile_rows = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - batch_base);
    unsigned long long blocks_per_row = input_cols >> 5U;
    unsigned long long row_block_base = output_row * blocks_per_row;
    float sums[rows_per_tile] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        float weight = lokai_packed_classic_value(
            format_id, packed_weight, row_block_base + block, lane);
        unsigned long long input_column_base = block << 5U;
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_rows) {
                unsigned long long input_base =
                    (batch_base + (unsigned long long)row) * input_cols +
                    input_column_base;
                sums[row] += input[input_base + (unsigned long long)lane] * weight;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_rows) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                sums[row] += __shfl_down_sync(0xFFFFFFFFU, sums[row], offset);
            }
            if (lane == 0U) {
                unsigned long long index =
                    (batch_base + (unsigned long long)row) * output_rows + output_row;
                float value = alpha * sums[row];
                if (beta != 0.0f) value += beta * output[index];
                output[index] = value;
            }
        }
    }
}

// Internal format IDs match the explicit Rust dispatch table:
// 2 = Q2_0, 3..7 = K/IQ4_XS, 30 = BF16, 40/41/50/80 = classic quants.
__device__ __forceinline__ float lokai_packed_any_value(
    unsigned int format_id,
    const unsigned char* __restrict__ payload,
    unsigned long long linear
) {
    if (format_id == 2U) {
        unsigned long long block_id = linear >> 6U;
        unsigned int inblock = (unsigned int)(linear & 63ULL);
        unsigned long long base = block_id * 18ULL;
        float scale = lokai_packed_f16_to_f32(
            (unsigned short)payload[base] |
            ((unsigned short)payload[base + 1ULL] << 8U)
        );
        unsigned int packed = (unsigned int)payload[
            base + 2ULL + (unsigned long long)(inblock >> 2U)
        ];
        unsigned int code = (packed >> ((inblock & 3U) << 1U)) & 0x03U;
        return (float)((int)code - 1) * scale;
    }
    if (format_id >= 3U && format_id <= 7U) {
        return lokai_packed_k_value(
            format_id,
            payload,
            linear >> 8U,
            (unsigned int)(linear & 255ULL)
        );
    }
    if (format_id == 30U) {
        unsigned long long byte_index = linear << 1U;
        unsigned short raw =
            (unsigned short)payload[byte_index] |
            ((unsigned short)payload[byte_index + 1ULL] << 8U);
        return __uint_as_float(((unsigned int)raw) << 16U);
    }
    return lokai_packed_classic_value(
        format_id,
        payload,
        linear >> 5U,
        (unsigned int)(linear & 31ULL)
    );
}

extern "C" __global__ void lokai_cuda_packed_mixed_gate_up_silu_pb1_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const float* __restrict__ input,
    float* __restrict__ activated,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int gate_format_id,
    unsigned int up_format_id
) {
    if (gate_weight == 0 || up_weight == 0 || input == 0 || activated == 0 ||
        output_rows == 0ULL || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned long long weight_row_base = output_row * input_cols;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long linear = weight_row_base + column;
        float input_value = input[column];
        gate_sum += input_value *
            lokai_packed_any_value(gate_format_id, gate_weight, linear);
        up_sum += input_value *
            lokai_packed_any_value(up_format_id, up_weight, linear);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_sum += __shfl_down_sync(0xFFFFFFFFU, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFFU, up_sum, offset);
    }
    if (lane == 0U) {
        activated[output_row] =
            (gate_sum / (1.0f + expf(-gate_sum))) * up_sum;
    }
}

extern "C" __global__ void lokai_cuda_packed_bf16_gate_up_silu_vector_pb1_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const float* __restrict__ input,
    float* __restrict__ activated,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int gate_format_id,
    unsigned int up_format_id
) {
    (void)gate_format_id;
    (void)up_format_id;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x >> 5U) + (threadIdx.x >> 5U);
    if (row >= output_rows || input_cols == 0ULL || (input_cols & 7ULL) != 0ULL) return;
    const uint4* g = reinterpret_cast<const uint4*>(gate_weight) + row * (input_cols / 8ULL);
    const uint4* u = reinterpret_cast<const uint4*>(up_weight) + row * (input_cols / 8ULL);
    const float4* x = reinterpret_cast<const float4*>(input);
    float gate = 0.0f, up = 0.0f;
    for (unsigned long long chunk = lane; chunk < input_cols / 8ULL; chunk += 32ULL) {
        const float4 a = __ldg(x + 2ULL * chunk);
        const float4 b = __ldg(x + 2ULL * chunk + 1ULL);
        gate = lokai_bf16_dot8_accumulate(__ldg(g + chunk), a, b, gate);
        up = lokai_bf16_dot8_accumulate(__ldg(u + chunk), a, b, up);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate += __shfl_down_sync(0xffffffffU, gate, offset);
        up += __shfl_down_sync(0xffffffffU, up, offset);
    }
    if (lane == 0U) activated[row] = (gate / (1.0f + expf(-gate))) * up;
}

extern "C" __global__ void lokai_cuda_packed_mixed_gate_up_silu_rows_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const float* __restrict__ input,
    float* __restrict__ activated,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int gate_format_id,
    unsigned int up_format_id
) {
    const unsigned int rows_per_tile = 4U;
    unsigned long long row_base =
        (unsigned long long)blockIdx.z * (unsigned long long)rows_per_tile;
    if (gate_weight == 0 || up_weight == 0 || input == 0 || activated == 0 ||
        row_base >= batch || output_rows == 0ULL || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned long long weight_row_base = output_row * input_cols;
    unsigned int tile_count = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - row_base);
    float gate_sum[rows_per_tile] = {0.0f};
    float up_sum[rows_per_tile] = {0.0f};
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long linear = weight_row_base + column;
        float gate_value = lokai_packed_any_value(gate_format_id, gate_weight, linear);
        float up_value = lokai_packed_any_value(up_format_id, up_weight, linear);
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
                float input_value = input[(row_base + row) * input_cols + column];
                gate_sum[row] += input_value * gate_value;
                up_sum[row] += input_value * up_value;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_count) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                gate_sum[row] += __shfl_down_sync(0xFFFFFFFFU, gate_sum[row], offset);
                up_sum[row] += __shfl_down_sync(0xFFFFFFFFU, up_sum[row], offset);
            }
            if (lane == 0U) {
                activated[(row_base + row) * output_rows + output_row] =
                    (gate_sum[row] / (1.0f + expf(-gate_sum[row]))) * up_sum[row];
            }
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_mixed_gate_up_silu_rows16_f32(
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    const float* __restrict__ input,
    float* __restrict__ activated,
    unsigned long long batch,
    unsigned long long output_rows,
    unsigned long long input_cols,
    unsigned int gate_format_id,
    unsigned int up_format_id
) {
    const unsigned int rows_per_tile = 16U;
    unsigned long long row_base =
        (unsigned long long)blockIdx.z * (unsigned long long)rows_per_tile;
    if (gate_weight == 0 || up_weight == 0 || input == 0 || activated == 0 ||
        row_base >= batch || output_rows == 0ULL || input_cols == 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    if (output_row >= output_rows) return;

    unsigned long long weight_row_base = output_row * input_cols;
    unsigned int tile_count = (unsigned int)min(
        (unsigned long long)rows_per_tile, batch - row_base);
    float gate_sum[rows_per_tile] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    float up_sum[rows_per_tile] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    for (unsigned long long column = (unsigned long long)lane;
         column < input_cols;
         column += 32ULL) {
        unsigned long long linear = weight_row_base + column;
        float gate_value = lokai_packed_any_value(gate_format_id, gate_weight, linear);
        float up_value = lokai_packed_any_value(up_format_id, up_weight, linear);
#pragma unroll
        for (unsigned int row = 0U; row < rows_per_tile; ++row) {
            if (row < tile_count) {
                float input_value = input[(row_base + row) * input_cols + column];
                gate_sum[row] += input_value * gate_value;
                up_sum[row] += input_value * up_value;
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0U; row < rows_per_tile; ++row) {
        if (row < tile_count) {
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                gate_sum[row] += __shfl_down_sync(0xFFFFFFFFU, gate_sum[row], offset);
                up_sum[row] += __shfl_down_sync(0xFFFFFFFFU, up_sum[row], offset);
            }
            if (lane == 0U) {
                activated[(row_base + row) * output_rows + output_row] =
                    (gate_sum[row] / (1.0f + expf(-gate_sum[row]))) * up_sum[row];
            }
        }
    }
}

// PB1 hyper-connection entry kernels intentionally preserve the row-local
// F32 accumulation order used by the architecture reference path.
extern "C" __global__ void lokai_cuda_qwen4exp_grouped_rms_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    unsigned long long group_size,
    unsigned int group_count,
    float epsilon
) {
    if (input == 0 || weight == 0 || output == 0 || group_size == 0ULL ||
        group_count == 0U || blockIdx.x >= group_count || blockDim.x != 256U) {
        return;
    }
    __shared__ float partial[256];
    unsigned long long base = (unsigned long long)blockIdx.x * group_size;
    float square_sum = 0.0f;
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < group_size;
         index += (unsigned long long)blockDim.x) {
        float value = input[base + index];
        square_sum += value * value;
    }
    partial[threadIdx.x] = square_sum;
    __syncthreads();
    for (unsigned int stride = 128U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float inverse_rms = 1.0f / sqrtf(partial[0] / (float)group_size + epsilon);
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < group_size;
         index += (unsigned long long)blockDim.x) {
        output[base + index] =
            input[base + index] * inverse_rms * weight[base + index];
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_grouped_rms_rows_f32(
    const float* input,
    const float* __restrict__ weight,
    float* output,
    unsigned long long batch,
    unsigned long long group_size,
    unsigned int group_count,
    float epsilon
) {
    unsigned long long group_index = (unsigned long long)blockIdx.x;
    unsigned long long total_groups = batch * (unsigned long long)group_count;
    if (input == 0 || weight == 0 || output == 0 || batch == 0ULL ||
        group_size == 0ULL || group_count == 0U ||
        group_index >= total_groups || blockDim.x != 256U) {
        return;
    }
    __shared__ float partial[256];
    unsigned int group = (unsigned int)(group_index % (unsigned long long)group_count);
    unsigned long long input_base = group_index * group_size;
    unsigned long long weight_base = (unsigned long long)group * group_size;
    float square_sum = 0.0f;
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < group_size;
         index += (unsigned long long)blockDim.x) {
        float value = input[input_base + index];
        square_sum += value * value;
    }
    partial[threadIdx.x] = square_sum;
    __syncthreads();
    for (unsigned int stride = 128U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float inverse_rms = 1.0f / sqrtf(partial[0] / (float)group_size + epsilon);
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < group_size;
         index += (unsigned long long)blockDim.x) {
        output[input_base + index] =
            input[input_base + index] * inverse_rms * weight[weight_base + index];
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_gate_value_rows_f32(
    const float* key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    float* gated_value,
    unsigned long long batch,
    unsigned long long hidden_size,
    unsigned int group_count
) {
    unsigned long long group_index = (unsigned long long)blockIdx.x;
    unsigned long long total_groups = batch * (unsigned long long)group_count;
    if (key_normed == 0 || query_normed == 0 || value == 0 || gated_value == 0 ||
        batch == 0ULL || hidden_size == 0ULL || group_count == 0U ||
        group_index >= total_groups || blockDim.x != 1U || threadIdx.x != 0U) {
        return;
    }
    unsigned long long token = group_index / (unsigned long long)group_count;
    unsigned long long stream_base = group_index * hidden_size;
    float dot = 0.0f;
    for (unsigned long long index = 0ULL; index < hidden_size; ++index) {
        dot += key_normed[stream_base + index] * query_normed[stream_base + index];
    }
    float raw_gate = dot / sqrtf((float)hidden_size);
    float signed_root = sqrtf(fmaxf(fabsf(raw_gate), 1.0e-6f));
    signed_root = copysignf(signed_root, raw_gate);
    float probability = 1.0f / (1.0f + expf(-signed_root));
    unsigned long long value_base = token * hidden_size;
    for (unsigned long long index = 0ULL; index < hidden_size; ++index) {
        gated_value[stream_base + index] = value[value_base + index] * probability;
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_gate_dot_rows_f32(
    const float* __restrict__ key_normed,
    const float* __restrict__ query_normed,
    float* __restrict__ gate_dot,
    unsigned long long batch,
    unsigned long long hidden_size,
    unsigned int group_count
) {
    unsigned long long group_index = (unsigned long long)blockIdx.x;
    unsigned long long total_groups = batch * (unsigned long long)group_count;
    if (key_normed == 0 || query_normed == 0 || gate_dot == 0 || batch == 0ULL ||
        hidden_size == 0ULL || group_count == 0U || group_index >= total_groups ||
        blockDim.x != 1U || threadIdx.x != 0U) {
        return;
    }
    unsigned long long stream_base = group_index * hidden_size;
    float dot = 0.0f;
    for (unsigned long long index = 0ULL; index < hidden_size; ++index) {
        dot += key_normed[stream_base + index] * query_normed[stream_base + index];
    }
    gate_dot[group_index] = dot;
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_apply_gate_rows_f32(
    const float* __restrict__ value,
    const float* __restrict__ gate_probability,
    float* __restrict__ gated_value,
    unsigned long long batch,
    unsigned long long hidden_size,
    unsigned int group_count
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long values = batch * (unsigned long long)group_count * hidden_size;
    if (value == 0 || gate_probability == 0 || gated_value == 0 || batch == 0ULL ||
        hidden_size == 0ULL || group_count == 0U || index >= values) {
        return;
    }
    unsigned long long group_index = index / hidden_size;
    unsigned long long channel = index - group_index * hidden_size;
    unsigned long long token = group_index / (unsigned long long)group_count;
    gated_value[index] =
        value[token * hidden_size + channel] * gate_probability[group_index];
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_gate_value_parallel_rows_f32(
    const float* key_normed,
    const float* __restrict__ query_normed,
    const float* __restrict__ value,
    float* gated_value,
    unsigned long long batch,
    unsigned long long hidden_size,
    unsigned int group_count
) {
    unsigned long long group_index = (unsigned long long)blockIdx.x;
    unsigned long long total_groups = batch * (unsigned long long)group_count;
    if (key_normed == 0 || query_normed == 0 || value == 0 || gated_value == 0 ||
        batch == 0ULL || hidden_size == 0ULL || group_count == 0U ||
        group_index >= total_groups || blockDim.x != 256U) {
        return;
    }
    __shared__ float partial[256];
    __shared__ float probability;
    unsigned long long token = group_index / (unsigned long long)group_count;
    unsigned long long stream_base = group_index * hidden_size;
    float dot = 0.0f;
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < hidden_size;
         index += (unsigned long long)blockDim.x) {
        dot += key_normed[stream_base + index] * query_normed[stream_base + index];
    }
    partial[threadIdx.x] = dot;
    __syncthreads();
    for (unsigned int stride = 128U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        float raw_gate = partial[0] / sqrtf((float)hidden_size);
        float signed_root = sqrtf(fmaxf(fabsf(raw_gate), 1.0e-6f));
        signed_root = copysignf(signed_root, raw_gate);
        probability = 1.0f / (1.0f + expf(-signed_root));
    }
    __syncthreads();
    unsigned long long value_base = token * hidden_size;
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < hidden_size;
         index += (unsigned long long)blockDim.x) {
        gated_value[stream_base + index] = value[value_base + index] * probability;
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_grouped_rms_serial_rows_f32(
    const float* input,
    const float* __restrict__ weight,
    float* output,
    unsigned long long batch,
    unsigned long long group_size,
    unsigned int group_count,
    float epsilon
) {
    unsigned long long group_index = (unsigned long long)blockIdx.x;
    unsigned long long total_groups = batch * (unsigned long long)group_count;
    if (input == 0 || weight == 0 || output == 0 || batch == 0ULL ||
        group_size == 0ULL || group_count == 0U || group_index >= total_groups ||
        blockDim.x != 1U || threadIdx.x != 0U) {
        return;
    }
    unsigned int group = (unsigned int)(group_index % (unsigned long long)group_count);
    unsigned long long input_base = group_index * group_size;
    unsigned long long weight_base = (unsigned long long)group * group_size;
    float square_sum = 0.0f;
    for (unsigned long long index = 0ULL; index < group_size; ++index) {
        float value = input[input_base + index];
        square_sum += value * value;
    }
    float inverse_rms = 1.0f / sqrtf(square_sum / (float)group_size + epsilon);
    for (unsigned long long index = 0ULL; index < group_size; ++index) {
        output[input_base + index] =
            input[input_base + index] * inverse_rms * weight[weight_base + index];
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_rms_square_sum_rows_f32(
    const float* __restrict__ input,
    float* __restrict__ square_sum,
    unsigned long long batch,
    unsigned long long group_size,
    unsigned int group_count
) {
    unsigned long long group_index = (unsigned long long)blockIdx.x;
    unsigned long long total_groups = batch * (unsigned long long)group_count;
    if (input == 0 || square_sum == 0 || batch == 0ULL || group_size == 0ULL ||
        group_count == 0U || group_index >= total_groups || blockDim.x != 1U ||
        threadIdx.x != 0U) {
        return;
    }
    unsigned long long input_base = group_index * group_size;
    float sum = 0.0f;
    for (unsigned long long index = 0ULL; index < group_size; ++index) {
        float value = input[input_base + index];
        sum += value * value;
    }
    square_sum[group_index] = sum;
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_rms_finalize_rows_f32(
    float* __restrict__ square_sum,
    unsigned long long group_values,
    unsigned long long group_size,
    float epsilon
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (square_sum == 0 || group_values == 0ULL || group_size == 0ULL ||
        index >= group_values) {
        return;
    }
    square_sum[index] =
        1.0f / sqrtf(square_sum[index] / (float)group_size + epsilon);
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_rms_apply_rows_f32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ inverse_rms,
    float* __restrict__ output,
    unsigned long long batch,
    unsigned long long group_size,
    unsigned int group_count
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long width = group_size * (unsigned long long)group_count;
    unsigned long long values = batch * width;
    if (input == 0 || weight == 0 || inverse_rms == 0 || output == 0 || batch == 0ULL ||
        group_size == 0ULL || group_count == 0U || index >= values) {
        return;
    }
    unsigned long long within_width = index % width;
    unsigned long long group = within_width / group_size;
    unsigned long long weight_index = group * group_size + within_width % group_size;
    unsigned long long group_index = index / group_size;
    output[index] = input[index] * inverse_rms[group_index] * weight[weight_index];
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_conv_add_rows_f32(
    float* __restrict__ hidden_state,
    const float* __restrict__ gated_value,
    float* __restrict__ normalized,
    const float* __restrict__ history,
    const __half* __restrict__ conv_weight,
    unsigned long long batch,
    unsigned long long width,
    unsigned int kernel_size,
    unsigned int dilation,
    unsigned int history_tokens
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long values = batch * width;
    if (hidden_state == 0 || gated_value == 0 || normalized == 0 || history == 0 ||
        conv_weight == 0 || batch == 0ULL || width == 0ULL || kernel_size == 0U ||
        dilation == 0U || index >= values) {
        return;
    }
    unsigned long long token = index / width;
    unsigned long long channel = index - token * width;
    float sum = 0.0f;
    for (unsigned int kernel = 0U; kernel < kernel_size; ++kernel) {
        unsigned int distance = (kernel_size - 1U - kernel) * dilation;
        float source;
        if (token >= (unsigned long long)distance) {
            source = normalized[(token - (unsigned long long)distance) * width + channel];
        } else {
            unsigned long long history_row =
                (unsigned long long)history_tokens + token - (unsigned long long)distance;
            source = history[history_row * width + channel];
        }
        float weight = __half2float(conv_weight[channel * (unsigned long long)kernel_size + kernel]);
        sum += source * weight;
    }
    float conv = sum / (1.0f + expf(-sum));
    hidden_state[index] += gated_value[index] + conv;
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_conv_sum_rows_f32(
    const float* __restrict__ normalized,
    const float* __restrict__ history,
    const __half* __restrict__ conv_weight,
    float* __restrict__ conv_sum,
    unsigned long long batch,
    unsigned long long width,
    unsigned int kernel_size,
    unsigned int dilation,
    unsigned int history_tokens
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long values = batch * width;
    if (normalized == 0 || history == 0 || conv_weight == 0 || conv_sum == 0 ||
        batch == 0ULL || width == 0ULL || kernel_size == 0U || dilation == 0U ||
        index >= values) {
        return;
    }
    unsigned long long token = index / width;
    unsigned long long channel = index - token * width;
    float sum = 0.0f;
    for (unsigned int kernel = 0U; kernel < kernel_size; ++kernel) {
        unsigned int distance = (kernel_size - 1U - kernel) * dilation;
        float source;
        if (token >= (unsigned long long)distance) {
            source = normalized[(token - (unsigned long long)distance) * width + channel];
        } else {
            unsigned long long history_row =
                (unsigned long long)history_tokens + token - (unsigned long long)distance;
            source = history[history_row * width + channel];
        }
        float weight = __half2float(conv_weight[channel * (unsigned long long)kernel_size + kernel]);
        sum += source * weight;
    }
    conv_sum[index] = sum;
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_silu_in_place_f32(
    float* __restrict__ values,
    unsigned long long value_count
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (values == 0 || index >= value_count) {
        return;
    }
    float value = values[index];
    values[index] = value / (1.0f + expf(-value));
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_add_gated_conv_rows_f32(
    float* __restrict__ hidden_state,
    const float* __restrict__ gated_value,
    const float* __restrict__ conv,
    unsigned long long values
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (hidden_state == 0 || gated_value == 0 || conv == 0 || index >= values) {
        return;
    }
    hidden_state[index] += gated_value[index] + conv[index];
}

extern "C" __global__ void lokai_cuda_qwen4exp_ple_update_history_f32(
    float* __restrict__ normalized,
    const float* __restrict__ history,
    float* __restrict__ next_history,
    unsigned long long batch,
    unsigned long long width,
    unsigned int history_tokens
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long values = (unsigned long long)history_tokens * width;
    if (normalized == 0 || history == 0 || next_history == 0 || batch == 0ULL ||
        width == 0ULL || history_tokens == 0U || index >= values) {
        return;
    }
    unsigned long long row = index / width;
    unsigned long long channel = index - row * width;
    if (batch >= (unsigned long long)history_tokens) {
        unsigned long long source_row = batch - (unsigned long long)history_tokens + row;
        next_history[index] = normalized[source_row * width + channel];
        return;
    }
    unsigned long long retained = (unsigned long long)history_tokens - batch;
    if (row < retained) {
        next_history[index] = history[(row + batch) * width + channel];
    } else {
        next_history[index] = normalized[(row - retained) * width + channel];
    }
}

// Qwen3.8 Flash Next PB1 decode fusion. The first kernel keeps the four-stream
// normalized residual on chip while computing the low-rank down projection and
// the injection projection. The vectorized reduction is validated against the
// exact primitive path at the generated-token contract before admission.
__device__ __forceinline__ float lokai_qwen4exp_fused_warp_sum(float value) {
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        value += __shfl_down_sync(0xFFFFFFFFU, value, offset);
    }
    return value;
}

__device__ __forceinline__ float lokai_qwen4exp_fused_bf16_dot8(
    const unsigned char* __restrict__ weight,
    unsigned long long element,
    const float* __restrict__ input
) {
    uint4 packed = *reinterpret_cast<const uint4*>(weight + (element << 1U));
    float4 x0 = *reinterpret_cast<const float4*>(input);
    float4 x1 = *reinterpret_cast<const float4*>(input + 4);
    float sum = 0.0f;
    sum = fmaf(__uint_as_float(packed.x << 16), x0.x, sum);
    sum = fmaf(__uint_as_float(packed.x & 0xFFFF0000U), x0.y, sum);
    sum = fmaf(__uint_as_float(packed.y << 16), x0.z, sum);
    sum = fmaf(__uint_as_float(packed.y & 0xFFFF0000U), x0.w, sum);
    sum = fmaf(__uint_as_float(packed.z << 16), x1.x, sum);
    sum = fmaf(__uint_as_float(packed.z & 0xFFFF0000U), x1.y, sum);
    sum = fmaf(__uint_as_float(packed.w << 16), x1.z, sum);
    sum = fmaf(__uint_as_float(packed.w & 0xFFFF0000U), x1.w, sum);
    return sum;
}

extern "C" __global__ void lokai_cuda_qwen4exp_bf16_quantize_q8_rows_f32(
    const unsigned char* __restrict__ source,
    signed char* __restrict__ quantized,
    float* __restrict__ scales,
    unsigned long long rows,
    unsigned long long columns
) {
    if (source == 0 || quantized == 0 || scales == 0 || rows == 0ULL ||
        columns == 0ULL || (columns & 31ULL) != 0ULL || blockIdx.x >= rows) {
        return;
    }
    unsigned long long groups = columns >> 5ULL;
    unsigned long long row = (unsigned long long)blockIdx.x;
    for (unsigned long long group = (unsigned long long)threadIdx.x;
         group < groups;
         group += (unsigned long long)blockDim.x) {
        unsigned long long base = row * columns + group * 32ULL;
        float values[32];
        float maximum = 0.0f;
#pragma unroll
        for (unsigned int index = 0U; index < 32U; ++index) {
            unsigned short bits = *reinterpret_cast<const unsigned short*>(
                source + ((base + (unsigned long long)index) << 1ULL)
            );
            float value = __uint_as_float((unsigned int)bits << 16U);
            values[index] = value;
            maximum = fmaxf(maximum, fabsf(value));
        }
        float scale = maximum > 0.0f ? maximum / 127.0f : 0.0f;
        float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
        scales[row * groups + group] = scale;
#pragma unroll
        for (unsigned int index = 0U; index < 32U; ++index) {
            int value = __float2int_rn(values[index] * inverse);
            value = max(-127, min(127, value));
            quantized[base + (unsigned long long)index] = (signed char)value;
        }
    }
}

__device__ __forceinline__ float lokai_qwen4exp_q8_dot32(
    const signed char* __restrict__ weight,
    const float* __restrict__ input
) {
    float sum = 0.0f;
#pragma unroll
    for (unsigned int index = 0U; index < 32U; index += 4U) {
        int packed = *reinterpret_cast<const int*>(weight + index);
        int q0 = (int)(signed char)(packed & 0xFF);
        int q1 = (int)(signed char)((packed >> 8) & 0xFF);
        int q2 = (int)(signed char)((packed >> 16) & 0xFF);
        int q3 = (int)(signed char)((packed >> 24) & 0xFF);
        float4 values = *reinterpret_cast<const float4*>(input + index);
        sum = fmaf((float)q0, values.x, sum);
        sum = fmaf((float)q1, values.y, sum);
        sum = fmaf((float)q2, values.z, sum);
        sum = fmaf((float)q3, values.w, sum);
    }
    return sum;
}

__device__ __forceinline__ int lokai_qwen4exp_q8_dp4a_dot32(
    const signed char* __restrict__ weight,
    const signed char* __restrict__ input
) {
    int4 weight0 = *reinterpret_cast<const int4*>(weight);
    int4 weight1 = *reinterpret_cast<const int4*>(weight + 16U);
    int4 input0 = *reinterpret_cast<const int4*>(input);
    int4 input1 = *reinterpret_cast<const int4*>(input + 16U);
    int sum = 0;
    sum = lokai_packed_dp4a(weight0.x, input0.x, sum);
    sum = lokai_packed_dp4a(weight0.y, input0.y, sum);
    sum = lokai_packed_dp4a(weight0.z, input0.z, sum);
    sum = lokai_packed_dp4a(weight0.w, input0.w, sum);
    sum = lokai_packed_dp4a(weight1.x, input1.x, sum);
    sum = lokai_packed_dp4a(weight1.y, input1.y, sum);
    sum = lokai_packed_dp4a(weight1.z, input1.z, sum);
    sum = lokai_packed_dp4a(weight1.w, input1.w, sum);
    return sum;
}

// Exact PB1 hyperconnection execution island. The legacy fused down kernel
// recomputes the same RMS-normalized streams in every projection block. Split
// the streams across independent blocks and materialize each one once, then let
// the fixed down/inject and up/mix kernels consume the stable device buffer.
// Logical MLF tensor identities and the BF16 arithmetic contract do not change.
extern "C" __global__ void lokai_cuda_qwen4exp_hyper_normalize_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ previous_injection,
    const float* __restrict__ previous_branch,
    float* __restrict__ materialized_input,
    const float* __restrict__ norm,
    float* __restrict__ normalized,
    signed char* __restrict__ normalized_q8,
    float* __restrict__ normalized_q8_scales,
    unsigned long long hidden_size,
    unsigned int hc_count,
    float epsilon
) {
    bool fold_previous = previous_injection != 0 && previous_branch != 0 &&
        materialized_input != 0;
    bool partial_previous = previous_injection != 0 || previous_branch != 0 ||
        materialized_input != 0;
    bool quantize = normalized_q8 != 0 && normalized_q8_scales != 0;
    bool partial_quantize = normalized_q8 != 0 || normalized_q8_scales != 0;
    if (input == 0 || (partial_previous && !fold_previous) || norm == 0 ||
        normalized == 0 || (partial_quantize && !quantize) ||
        (quantize && ((hidden_size != 2560ULL && hidden_size != 2048ULL) || hc_count != 4U)) ||
        hidden_size == 0ULL || hc_count == 0U ||
        hc_count > 4U || epsilon <= 0.0f || blockDim.x != 256U ||
        blockIdx.x >= hc_count) {
        return;
    }
    if (quantize && blockIdx.x == 0U && threadIdx.x < 10U) {
        unsigned long long width = hidden_size * (unsigned long long)hc_count;
        unsigned int* counters = reinterpret_cast<unsigned int*>(
            normalized_q8 + width + 320ULL
        );
        counters[threadIdx.x] = 0U;
    }
    __shared__ float partial[8];
    __shared__ float inverse_rms;
    unsigned int stream = blockIdx.x;
    unsigned long long stream_base = (unsigned long long)stream * hidden_size;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    float square_sum = 0.0f;
    // Preserve the original one-block kernel's global index-to-thread mapping.
    // hidden_size is not a multiple of the 1,024-value stride, so restarting
    // each stream at feature zero would change RMS reduction order.
    unsigned long long index = (unsigned long long)threadIdx.x * 4ULL;
    if (index < stream_base) {
        index += ((stream_base - index + 1023ULL) / 1024ULL) * 1024ULL;
    }
    unsigned long long stream_end = stream_base + hidden_size;
    for (; index < stream_end; index += 1024ULL) {
        unsigned long long feature = index - stream_base;
        float4 values = *reinterpret_cast<const float4*>(input + index);
        if (fold_previous) {
            float4 branch = *reinterpret_cast<const float4*>(previous_branch + feature);
            float scale = previous_injection[stream];
            values = make_float4(
                __fadd_rn(values.x, __fmul_rn(scale, branch.x)),
                __fadd_rn(values.y, __fmul_rn(scale, branch.y)),
                __fadd_rn(values.z, __fmul_rn(scale, branch.z)),
                __fadd_rn(values.w, __fmul_rn(scale, branch.w))
            );
            *reinterpret_cast<float4*>(materialized_input + index) = values;
        }
        square_sum +=
            values.x * values.x + values.y * values.y +
            values.z * values.z + values.w * values.w;
        float4 weights = *reinterpret_cast<const float4*>(norm + index);
        *reinterpret_cast<float4*>(normalized + index) = make_float4(
            values.x * weights.x,
            values.y * weights.y,
            values.z * weights.z,
            values.w * weights.w
        );
    }
    float value = lokai_qwen4exp_fused_warp_sum(square_sum);
    if (lane == 0U) partial[warp] = value;
    __syncthreads();
    if (threadIdx.x == 0U) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 8U; ++source_warp) {
            sum += partial[source_warp];
        }
        inverse_rms = 1.0f / sqrtf(sum / (float)hidden_size + epsilon);
    }
    __syncthreads();
    if (quantize) {
        unsigned long long groups = hidden_size >> 5ULL;
        for (unsigned long long group = (unsigned long long)warp;
             group < groups;
             group += 8ULL) {
            unsigned long long feature = group * 32ULL + (unsigned long long)lane;
            unsigned long long output_index = stream_base + feature;
            float normalized_value = normalized[output_index] * inverse_rms;
            normalized[output_index] = normalized_value;
            float maximum = lokai_packed_warp_max(fabsf(normalized_value));
            maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
            float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
            int quantized = scale > 0.0f ? __float2int_rn(normalized_value / scale) : 0;
            quantized = max(-127, min(127, quantized));
            normalized_q8[output_index] = (signed char)quantized;
            if (lane == 0U) {
                normalized_q8_scales[(unsigned long long)stream * groups + group] = scale;
            }
        }
    } else {
        for (unsigned long long feature = (unsigned long long)threadIdx.x;
             feature < hidden_size;
             feature += 256ULL) {
            normalized[stream_base + feature] *= inverse_rms;
        }
    }
}

__device__ __forceinline__ void lokai_qwen4exp_publish_hyper_normalized_q8_float4(
    float4 weighted,
    unsigned long long index,
    float inverse_rms,
    float* __restrict__ normalized,
    signed char* __restrict__ normalized_q8,
    float* __restrict__ normalized_q8_scales
) {
    float4 normalized_values = make_float4(
        weighted.x * inverse_rms,
        weighted.y * inverse_rms,
        weighted.z * inverse_rms,
        weighted.w * inverse_rms
    );
    *reinterpret_cast<float4*>(normalized + index) = normalized_values;

    float maximum = fmaxf(
        fmaxf(fabsf(normalized_values.x), fabsf(normalized_values.y)),
        fmaxf(fabsf(normalized_values.z), fabsf(normalized_values.w))
    );
#pragma unroll
    for (unsigned int offset = 4U; offset > 0U; offset >>= 1U) {
        maximum = fmaxf(
            maximum,
            __shfl_down_sync(0xFFFFFFFFU, maximum, offset, 8)
        );
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int subgroup_leader = lane & ~7U;
    maximum = __shfl_sync(0xFFFFFFFFU, maximum, subgroup_leader);
    float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
    int q0 = scale > 0.0f ? __float2int_rn(normalized_values.x / scale) : 0;
    int q1 = scale > 0.0f ? __float2int_rn(normalized_values.y / scale) : 0;
    int q2 = scale > 0.0f ? __float2int_rn(normalized_values.z / scale) : 0;
    int q3 = scale > 0.0f ? __float2int_rn(normalized_values.w / scale) : 0;
    normalized_q8[index] = (signed char)max(-127, min(127, q0));
    normalized_q8[index + 1ULL] = (signed char)max(-127, min(127, q1));
    normalized_q8[index + 2ULL] = (signed char)max(-127, min(127, q2));
    normalized_q8[index + 3ULL] = (signed char)max(-127, min(127, q3));
    if ((lane & 7U) == 0U) {
        normalized_q8_scales[index >> 5ULL] = scale;
    }
}

// Q8 materialized-normalization specialization for the fixed Flash Next PB1
// shape. It preserves the qualified RMS pass and short register lifetime, then
// vectorizes four Q8 groups per warp during final publication. The baseline
// kernel handles one group per warp; this specialization retains its index
// mapping, reduction order, and per-group Q8 scale contract.
extern "C" __global__ void lokai_cuda_qwen4exp_hyper_normalize_q8_vector_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ previous_injection,
    const float* __restrict__ previous_branch,
    float* __restrict__ materialized_input,
    const float* __restrict__ norm,
    float* __restrict__ normalized,
    signed char* __restrict__ normalized_q8,
    float* __restrict__ normalized_q8_scales,
    unsigned long long hidden_size,
    unsigned int hc_count,
    float epsilon
) {
    bool fold_previous = previous_injection != 0 && previous_branch != 0 &&
        materialized_input != 0;
    bool partial_previous = previous_injection != 0 || previous_branch != 0 ||
        materialized_input != 0;
    if (input == 0 || (partial_previous && !fold_previous) || norm == 0 ||
        normalized == 0 || normalized_q8 == 0 || normalized_q8_scales == 0 ||
        (hidden_size != 2560ULL && hidden_size != 2048ULL) || hc_count != 4U || epsilon <= 0.0f ||
        blockDim.x != 256U || blockIdx.x >= hc_count) {
        return;
    }
    if (blockIdx.x == 0U && threadIdx.x < 10U) {
        unsigned long long width = hidden_size * (unsigned long long)hc_count;
        unsigned int* counters = reinterpret_cast<unsigned int*>(
            normalized_q8 + width + 320ULL
        );
        counters[threadIdx.x] = 0U;
    }

    __shared__ float partial[8];
    __shared__ float inverse_rms;
    unsigned int stream = blockIdx.x;
    unsigned long long stream_base = (unsigned long long)stream * hidden_size;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long first_index = (unsigned long long)threadIdx.x * 4ULL;
    if (first_index < stream_base) {
        first_index +=
            ((stream_base - first_index + 1023ULL) / 1024ULL) * 1024ULL;
    }

    unsigned long long stream_end = stream_base + hidden_size;
    float square_sum = 0.0f;
    for (unsigned long long index = first_index;
         index < stream_end;
         index += 1024ULL) {
        unsigned long long feature = index - stream_base;
        float4 values = *reinterpret_cast<const float4*>(input + index);
        if (fold_previous) {
            float4 branch = *reinterpret_cast<const float4*>(previous_branch + feature);
            float scale = previous_injection[stream];
            values = make_float4(
                __fadd_rn(values.x, __fmul_rn(scale, branch.x)),
                __fadd_rn(values.y, __fmul_rn(scale, branch.y)),
                __fadd_rn(values.z, __fmul_rn(scale, branch.z)),
                __fadd_rn(values.w, __fmul_rn(scale, branch.w))
            );
            *reinterpret_cast<float4*>(materialized_input + index) = values;
        }
        square_sum +=
            values.x * values.x + values.y * values.y +
            values.z * values.z + values.w * values.w;
        float4 weights = *reinterpret_cast<const float4*>(norm + index);
        *reinterpret_cast<float4*>(normalized + index) = make_float4(
            values.x * weights.x,
            values.y * weights.y,
            values.z * weights.z,
            values.w * weights.w
        );
    }

    float value = lokai_qwen4exp_fused_warp_sum(square_sum);
    if (lane == 0U) partial[warp] = value;
    __syncthreads();
    if (threadIdx.x == 0U) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 8U; ++source_warp) {
            sum += partial[source_warp];
        }
        inverse_rms = 1.0f / sqrtf(sum / (float)hidden_size + epsilon);
    }
    __syncthreads();

    for (unsigned long long index = first_index;
         index < stream_end;
         index += 1024ULL) {
        float4 weighted = *reinterpret_cast<const float4*>(normalized + index);
        lokai_qwen4exp_publish_hyper_normalized_q8_float4(
            weighted,
            index,
            inverse_rms,
            normalized,
            normalized_q8,
            normalized_q8_scales
        );
    }
}

__device__ __forceinline__ void lokai_qwen4exp_cp_async16(
    void* shared_destination,
    const void* global_source
) {
#if __CUDA_ARCH__ >= 800
    const unsigned int shared_address =
        (unsigned int)__cvta_generic_to_shared(shared_destination);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(shared_address), "l"(global_source)
        : "memory"
    );
#else
    *reinterpret_cast<float4*>(shared_destination) =
        *reinterpret_cast<const float4*>(global_source);
#endif
}

__device__ __forceinline__ void lokai_qwen4exp_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void lokai_qwen4exp_cp_async_wait1() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void lokai_qwen4exp_cp_async_wait0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float lokai_qwen4exp_fused_bf16_dot8v(
    uint4 packed,
    float4 x0,
    float4 x1
) {
    float sum = 0.0f;
    sum = fmaf(__uint_as_float(packed.x << 16), x0.x, sum);
    sum = fmaf(__uint_as_float(packed.x & 0xFFFF0000U), x0.y, sum);
    sum = fmaf(__uint_as_float(packed.y << 16), x0.z, sum);
    sum = fmaf(__uint_as_float(packed.y & 0xFFFF0000U), x0.w, sum);
    sum = fmaf(__uint_as_float(packed.z << 16), x1.x, sum);
    sum = fmaf(__uint_as_float(packed.z & 0xFFFF0000U), x1.y, sum);
    sum = fmaf(__uint_as_float(packed.w << 16), x1.z, sum);
    sum = fmaf(__uint_as_float(packed.w & 0xFFFF0000U), x1.w, sum);
    return sum;
}

__device__ __forceinline__ void lokai_qwen4exp_hyper_down_inject_normalized_stage(
    const float* __restrict__ normalized,
    const unsigned char* __restrict__ down_weight,
    const unsigned char* __restrict__ inject_weight,
    float* __restrict__ activated,
    float* __restrict__ injection,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank
) {
    if (normalized == 0 || down_weight == 0 || inject_weight == 0 ||
        activated == 0 || injection == 0 || hidden_size == 0ULL ||
        hc_count == 0U || hc_count > 4U || low_rank == 0ULL ||
        (blockDim.x != 256U && blockDim.x != 128U)) {
        return;
    }
    unsigned long long width = hidden_size * (unsigned long long)hc_count;
    const unsigned int rows_per_block = blockDim.x >> 5U;
    unsigned int down_blocks = (unsigned int)((low_rank + rows_per_block - 1U) / rows_per_block);
    if (blockIdx.x > down_blocks) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;

    // Flash Next PB1 exact path. The accepted accumulation sequence advances
    // by one 1,280-value tile and five lane-strided dot8 chunks per tile.
    // Stage each activation tile once per block while prefetching the next
    // weight tile; logical tensor identity remains outside this physical view.
    if (hidden_size == 2560ULL && hc_count == 4U && low_rank == 320ULL) {
        constexpr unsigned int tile_values = 1280U;
        constexpr unsigned int tile_float4 = tile_values / 4U;
        constexpr unsigned int tile_dot8 = tile_values / 8U;
        constexpr unsigned int dot8_per_lane = tile_dot8 / 32U;
        constexpr unsigned int tile_count = 8U;
        __shared__ __align__(16) float4 staged[2U * tile_float4];

        bool inject_block = blockIdx.x == down_blocks;
        unsigned int output_row = inject_block
            ? warp
            : blockIdx.x * rows_per_block + warp;
        bool active = inject_block
            ? warp < hc_count
            : (unsigned long long)output_row < low_rank;
        const unsigned char* weight = inject_block ? inject_weight : down_weight;
        const uint4* weight_row = reinterpret_cast<const uint4*>(
            weight + (unsigned long long)(active ? output_row : 0U) * width * 2ULL
        );

        uint4 current[dot8_per_lane];
        uint4 next[dot8_per_lane];
        if (active) {
#pragma unroll
            for (unsigned int item = 0U; item < dot8_per_lane; ++item) {
                current[item] = __ldg(weight_row + lane + 32U * item);
            }
        }

        for (unsigned int source = threadIdx.x;
             source < tile_float4;
             source += blockDim.x) {
            unsigned int destination =
                (source & 1U) * tile_dot8 + (source >> 1U);
            lokai_qwen4exp_cp_async16(
                staged + destination,
                reinterpret_cast<const float4*>(normalized) + source
            );
        }
        lokai_qwen4exp_cp_async_commit();
        for (unsigned int source = threadIdx.x;
             source < tile_float4;
             source += blockDim.x) {
            unsigned int destination = tile_float4 +
                (source & 1U) * tile_dot8 + (source >> 1U);
            lokai_qwen4exp_cp_async16(
                staged + destination,
                reinterpret_cast<const float4*>(normalized) + tile_float4 + source
            );
        }
        lokai_qwen4exp_cp_async_commit();

        float sum = 0.0f;
#pragma unroll
        for (unsigned int tile = 0U; tile < tile_count; ++tile) {
            if (active && tile + 1U < tile_count) {
#pragma unroll
                for (unsigned int item = 0U; item < dot8_per_lane; ++item) {
                    next[item] = __ldg(
                        weight_row + (tile + 1U) * tile_dot8 + lane + 32U * item
                    );
                }
            }
            if (tile + 1U < tile_count) {
                lokai_qwen4exp_cp_async_wait1();
            } else {
                lokai_qwen4exp_cp_async_wait0();
            }
            __syncthreads();
            const float4* tile_data = staged + (tile & 1U) * tile_float4;
            if (active) {
#pragma unroll
                for (unsigned int item = 0U; item < dot8_per_lane; ++item) {
                    unsigned int index = lane + 32U * item;
                    sum += lokai_qwen4exp_fused_bf16_dot8v(
                        current[item],
                        tile_data[index],
                        tile_data[tile_dot8 + index]
                    );
                }
            }
            __syncthreads();
            if (tile + 2U < tile_count) {
                unsigned int source_tile = tile + 2U;
                float4* destination_tile = staged + (tile & 1U) * tile_float4;
                for (unsigned int source = threadIdx.x;
                     source < tile_float4;
                     source += blockDim.x) {
                    unsigned int destination =
                        (source & 1U) * tile_dot8 + (source >> 1U);
                    lokai_qwen4exp_cp_async16(
                        destination_tile + destination,
                        reinterpret_cast<const float4*>(normalized) +
                            source_tile * tile_float4 + source
                    );
                }
            }
            lokai_qwen4exp_cp_async_commit();
            if (active && tile + 1U < tile_count) {
#pragma unroll
                for (unsigned int item = 0U; item < dot8_per_lane; ++item) {
                    current[item] = next[item];
                }
            }
        }
        if (!active) return;
        sum = lokai_qwen4exp_fused_warp_sum(sum);
        if (lane == 0U) {
            float value = sum / (float)hc_count;
            if (inject_block) {
                injection[output_row] = 2.0f / (1.0f + expf(-value));
            } else {
                activated[output_row] = value / (1.0f + expf(-value));
            }
        }
        return;
    }

    const unsigned char* weight = down_weight;
    unsigned long long output_row =
        (unsigned long long)blockIdx.x * rows_per_block + (unsigned long long)warp;
    bool inject_block = blockIdx.x == down_blocks;
    if (inject_block) {
        if (warp >= hc_count) return;
        weight = inject_weight;
        output_row = (unsigned long long)warp;
    } else if (output_row >= low_rank) {
        return;
    }
    unsigned long long weight_row_base = output_row * width;
    float sum = 0.0f;
    for (unsigned long long chunk = (unsigned long long)lane;
         chunk < width / 8ULL;
         chunk += 32ULL) {
        unsigned long long column = chunk * 8ULL;
        sum += lokai_qwen4exp_fused_bf16_dot8(
            weight,
            weight_row_base + column,
            normalized + column
        );
    }
    sum = lokai_qwen4exp_fused_warp_sum(sum);
    if (lane == 0U) {
        float value = sum / (float)hc_count;
        if (inject_block) {
            injection[output_row] = 2.0f / (1.0f + expf(-value));
        } else {
            activated[output_row] = value / (1.0f + expf(-value));
        }
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_down_inject_normalized_pb1_f32(
    const float* normalized, const unsigned char* down_weight,
    const unsigned char* inject_weight, float* activated, float* injection,
    unsigned long long hidden_size, unsigned int hc_count, unsigned long long low_rank
) {
    lokai_qwen4exp_hyper_down_inject_normalized_stage(normalized, down_weight,
        inject_weight, activated, injection, hidden_size, hc_count, low_rank);
}

__device__ __forceinline__ void lokai_qwen4exp_hyper_up_mix_normalized_stage(
    const float* __restrict__ normalized,
    const unsigned char* __restrict__ up_weight,
    const float* __restrict__ activated,
    float* __restrict__ mixed,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank
) {
    if (normalized == 0 || up_weight == 0 || activated == 0 || mixed == 0 ||
        hidden_size == 0ULL || hc_count == 0U || hc_count > 4U ||
        low_rank == 0ULL || low_rank > 320ULL || (low_rank & 7ULL) != 0ULL || blockDim.x != 256U) {
        return;
    }
    __shared__ __align__(16) float low_rank_values[320];
    __shared__ float gates[128];
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long feature_base = (unsigned long long)blockIdx.x * 32ULL;
    unsigned int gate_rows = hc_count * 32U;
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < low_rank;
         index += 256ULL) {
        low_rank_values[index] = activated[index];
    }
    __syncthreads();
    for (unsigned int local_row = warp; local_row < gate_rows; local_row += 8U) {
        unsigned int stream = local_row >> 5U;
        unsigned int feature_offset = local_row & 31U;
        unsigned long long feature = feature_base + (unsigned long long)feature_offset;
        float sum = 0.0f;
        if (feature < hidden_size) {
            unsigned long long output_row =
                (unsigned long long)stream * hidden_size + feature;
            unsigned long long weight_row_base = output_row * low_rank;
            for (unsigned long long column = (unsigned long long)lane * 8ULL;
                 column < low_rank; column += 256ULL) {
                sum += lokai_qwen4exp_fused_bf16_dot8(
                    up_weight,
                    weight_row_base + column,
                    low_rank_values + column
                );
            }
            sum = lokai_qwen4exp_fused_warp_sum(sum);
        }
        if (lane == 0U) gates[local_row] = 1.0f / (1.0f + expf(-sum));
    }
    __syncthreads();
    if (threadIdx.x < 32U) {
        unsigned long long feature =
            feature_base + (unsigned long long)threadIdx.x;
        if (feature < hidden_size) {
            float sum = 0.0f;
            for (unsigned int stream = 0U; stream < hc_count; ++stream) {
                unsigned long long offset =
                    (unsigned long long)stream * hidden_size + feature;
                sum += gates[stream * 32U + threadIdx.x] * normalized[offset];
            }
            mixed[feature] = sum / (float)hc_count;
        }
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_up_mix_normalized_pb1_f32(
    const float* normalized, const unsigned char* up_weight, const float* activated,
    float* mixed, unsigned long long hidden_size, unsigned int hc_count,
    unsigned long long low_rank
) {
    lokai_qwen4exp_hyper_up_mix_normalized_stage(normalized, up_weight, activated,
        mixed, hidden_size, hc_count, low_rank);
}

// Q8 execution weights paired with the materialized normalization island. The
// older fused Q8 kernels recompute normalization in every projection block;
// these consumers read the single stable normalized buffer instead.
extern "C" __global__ void lokai_cuda_qwen4exp_hyper_down_inject_normalized_q8_pb1_f32(
    const signed char* __restrict__ normalized_q8,
    const float* __restrict__ normalized_q8_scales,
    const signed char* __restrict__ down_weight,
    const float* __restrict__ down_scales,
    const signed char* __restrict__ inject_weight,
    const float* __restrict__ inject_scales,
    float* __restrict__ activated,
    float* __restrict__ injection,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank
) {
    if (normalized_q8 == 0 || normalized_q8_scales == 0 ||
        down_weight == 0 || down_scales == 0 ||
        inject_weight == 0 || inject_scales == 0 || activated == 0 ||
        injection == 0 || hidden_size == 0ULL || hc_count == 0U ||
        hc_count > 4U || (low_rank != 320ULL && low_rank != 256ULL) || blockDim.x != 256U) {
        return;
    }
    unsigned long long width = hidden_size * (unsigned long long)hc_count;
    if ((width & 31ULL) != 0ULL) return;
    unsigned long long groups = width >> 5ULL;
    signed char* activated_q8 = const_cast<signed char*>(normalized_q8) + width;
    float* activated_q8_scales =
        const_cast<float*>(normalized_q8_scales) + groups;
    unsigned int* activated_q8_counters = reinterpret_cast<unsigned int*>(
        activated_q8 + 320ULL
    );
    __shared__ unsigned int publish_q8_group;
    unsigned int down_blocks = (unsigned int)((low_rank + 7ULL) / 8ULL);
    if (blockIdx.x > down_blocks) return;

    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    bool inject_block = blockIdx.x == down_blocks;
    unsigned long long output_row = inject_block
        ? (unsigned long long)warp
        : (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)warp;
    if ((inject_block && warp >= hc_count) ||
        (!inject_block && output_row >= low_rank)) {
        return;
    }
    const signed char* weight = inject_block ? inject_weight : down_weight;
    const float* scales = inject_block ? inject_scales : down_scales;
    unsigned long long weight_row_base = output_row * width;
    unsigned long long scale_row_base = output_row * groups;
    float sum = 0.0f;
    for (unsigned long long group = (unsigned long long)lane;
         group < groups;
         group += 32ULL) {
        unsigned long long column = group << 5ULL;
        sum = fmaf(
            scales[scale_row_base + group] * normalized_q8_scales[group],
            (float)lokai_qwen4exp_q8_dp4a_dot32(
                weight + weight_row_base + column,
                normalized_q8 + column
            ),
            sum
        );
    }
    sum = lokai_qwen4exp_fused_warp_sum(sum);
    if (lane == 0U) {
        float value = sum / (float)hc_count;
        if (inject_block) {
            injection[output_row] = 2.0f / (1.0f + expf(-value));
        } else {
            activated[output_row] = value / (1.0f + expf(-value));
        }
    }
    if (!inject_block) {
        if (lane == 0U) __threadfence();
        __syncthreads();
        if (threadIdx.x == 0U) {
            unsigned int group = blockIdx.x >> 2U;
            publish_q8_group =
                (atomicAdd(activated_q8_counters + group, 1U) & 3U) == 3U ? 1U : 0U;
        }
        __syncthreads();
        if (publish_q8_group != 0U && threadIdx.x < 32U) {
            unsigned long long group = (unsigned long long)(blockIdx.x >> 2U);
            unsigned long long index = group * 32ULL + (unsigned long long)threadIdx.x;
            float activated_value = activated[index];
            float maximum = lokai_packed_warp_max(fabsf(activated_value));
            maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
            float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
            int quantized = scale > 0.0f ? __float2int_rn(activated_value / scale) : 0;
            quantized = max(-127, min(127, quantized));
            activated_q8[index] = (signed char)quantized;
            if (threadIdx.x == 0U) activated_q8_scales[group] = scale;
        }
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_up_mix_normalized_q8_pb1_f32(
    const float* __restrict__ normalized,
    const signed char* __restrict__ activated_q8,
    const float* __restrict__ activated_q8_scales,
    const signed char* __restrict__ up_weight,
    const float* __restrict__ up_scales,
    float* __restrict__ mixed,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank
) {
    if (normalized == 0 || activated_q8 == 0 ||
        activated_q8_scales == 0 || up_weight == 0 || up_scales == 0 ||
        mixed == 0 || hidden_size == 0ULL ||
        hc_count == 0U || hc_count > 4U || low_rank == 0ULL ||
        low_rank > 320ULL || (low_rank & 31ULL) != 0ULL ||
        blockDim.x != 256U) {
        return;
    }
    __shared__ float gates[128];
    unsigned int sublane = threadIdx.x & 7U;
    unsigned int subgroup = threadIdx.x >> 3U;
    unsigned long long feature_base = (unsigned long long)blockIdx.x * 32ULL;
    unsigned int gate_rows = hc_count * 32U;
    unsigned long long groups = low_rank >> 5ULL;
    for (unsigned int local_row = subgroup; local_row < gate_rows; local_row += 32U) {
        unsigned int stream = local_row >> 5U;
        unsigned int feature_offset = local_row & 31U;
        unsigned long long feature = feature_base + (unsigned long long)feature_offset;
        float sum = 0.0f;
        if (feature < hidden_size && (unsigned long long)sublane < groups) {
            unsigned long long output_row =
                (unsigned long long)stream * hidden_size + feature;
            unsigned long long column = (unsigned long long)sublane << 5ULL;
            sum = up_scales[output_row * groups + (unsigned long long)sublane] *
                activated_q8_scales[(unsigned long long)sublane] *
                (float)lokai_qwen4exp_q8_dp4a_dot32(
                    up_weight + output_row * low_rank + column,
                    activated_q8 + column
                );
            unsigned long long second_group = 8ULL + (unsigned long long)sublane;
            if (second_group < groups) {
                column = second_group << 5ULL;
                sum +=
                    up_scales[output_row * groups + second_group] *
                    activated_q8_scales[second_group] *
                    (float)lokai_qwen4exp_q8_dp4a_dot32(
                        up_weight + output_row * low_rank + column,
                        activated_q8 + column
                    );
            }
        }
#pragma unroll
        for (unsigned int offset = 4U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset, 8);
        }
        if (sublane == 0U) gates[local_row] = 1.0f / (1.0f + expf(-sum));
    }
    __syncthreads();
    if (threadIdx.x < 32U) {
        unsigned long long feature =
            feature_base + (unsigned long long)threadIdx.x;
        if (feature < hidden_size) {
            float sum = 0.0f;
            for (unsigned int stream = 0U; stream < hc_count; ++stream) {
                unsigned long long offset =
                    (unsigned long long)stream * hidden_size + feature;
                sum += gates[stream * 32U + threadIdx.x] * normalized[offset];
            }
            mixed[feature] = sum / (float)hc_count;
        }
    }
}

struct lokai_qwen4exp_cooperative_grid_workspace {
    unsigned int size;
    unsigned int barrier;
};

__device__ __forceinline__ volatile unsigned int*
lokai_qwen4exp_cooperative_grid_barrier() {
    unsigned int high;
    unsigned int low;
    asm("mov.u32 %0, %%envreg1;" : "=r"(high));
    asm("mov.u32 %0, %%envreg2;" : "=r"(low));
    unsigned long long address =
        ((unsigned long long)high << 32U) | (unsigned long long)low;
    lokai_qwen4exp_cooperative_grid_workspace* workspace =
        reinterpret_cast<lokai_qwen4exp_cooperative_grid_workspace*>(address);
    return workspace == 0 ? 0 : &workspace->barrier;
}

__device__ __forceinline__ void lokai_qwen4exp_cooperative_grid_sync() {
    __syncthreads();
    if (threadIdx.x == 0U) {
        volatile unsigned int* barrier =
            lokai_qwen4exp_cooperative_grid_barrier();
        if (barrier == 0) asm volatile("trap;");
        unsigned int expected = gridDim.x * gridDim.y * gridDim.z;
        unsigned int increment =
            blockIdx.x == 0U && blockIdx.y == 0U && blockIdx.z == 0U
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

// Exact-shape Flash Next PB1 island. The accepted normalized input remains a
// separate kernel, while one cooperative launch replaces the down/inject,
// activated-Q8 publication, and up/mix launch boundary. Logical MLF tensor
// identities and every row-local arithmetic sequence remain unchanged.
extern "C" __global__ void
lokai_cuda_qwen4exp_hyper_down_up_cooperative_q8_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ previous_injection,
    const float* __restrict__ previous_branch,
    float* __restrict__ materialized_input,
    const float* __restrict__ norm,
    float* __restrict__ normalized,
    signed char* __restrict__ normalized_q8,
    float* __restrict__ normalized_q8_scales,
    const signed char* __restrict__ down_weight,
    const float* __restrict__ down_scales,
    const signed char* __restrict__ inject_weight,
    const float* __restrict__ inject_scales,
    float* __restrict__ activated,
    float* __restrict__ injection,
    const signed char* __restrict__ up_weight,
    const float* __restrict__ up_scales,
    float* __restrict__ mixed,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank,
    float epsilon,
    unsigned int inline_normalize,
    unsigned int group_quantize,
    unsigned int spread_down
) {
    bool fold_previous = previous_injection != 0 && previous_branch != 0 &&
        materialized_input != 0;
    bool partial_previous = previous_injection != 0 || previous_branch != 0 ||
        materialized_input != 0;
    if (normalized == 0 || normalized_q8 == 0 ||
        normalized_q8_scales == 0 || down_weight == 0 ||
        down_scales == 0 || inject_weight == 0 || inject_scales == 0 ||
        activated == 0 || injection == 0 || up_weight == 0 ||
        up_scales == 0 || mixed == 0 ||
        !((hidden_size == 2560ULL && low_rank == 320ULL) ||
          (hidden_size == 2048ULL && low_rank == 256ULL)) ||
        hc_count != 4U || blockDim.x != 256U ||
        blockDim.y != 1U || blockDim.z != 1U || gridDim.x != hidden_size / 32ULL ||
        gridDim.y != 1U || gridDim.z != 1U || inline_normalize > 1U ||
        group_quantize > 1U || (group_quantize != 0U && inline_normalize == 0U) ||
        spread_down > 1U ||
        (inline_normalize != 0U &&
         (input == 0 || norm == 0 || epsilon <= 0.0f ||
          (partial_previous && !fold_previous)))) {
        return;
    }

    unsigned long long width = hidden_size * (unsigned long long)hc_count;
    if (inline_normalize != 0U) {
        if (blockIdx.x < hc_count) {
            if (blockIdx.x == 0U && threadIdx.x < 10U) {
                unsigned int* counters = reinterpret_cast<unsigned int*>(
                    normalized_q8 + width + 320ULL
                );
                counters[threadIdx.x] = 0U;
            }

            __shared__ float partial[8];
            __shared__ float inverse_rms;
            unsigned int stream = blockIdx.x;
            unsigned long long stream_base =
                (unsigned long long)stream * hidden_size;
            unsigned int lane = threadIdx.x & 31U;
            unsigned int warp = threadIdx.x >> 5U;
            unsigned long long first_index =
                (unsigned long long)threadIdx.x * 4ULL;
            if (first_index < stream_base) {
                first_index +=
                    ((stream_base - first_index + 1023ULL) / 1024ULL) * 1024ULL;
            }

            unsigned long long stream_end = stream_base + hidden_size;
            float square_sum = 0.0f;
            for (unsigned long long index = first_index;
                 index < stream_end;
                 index += 1024ULL) {
                unsigned long long feature = index - stream_base;
                float4 values = *reinterpret_cast<const float4*>(input + index);
                if (fold_previous) {
                    float4 branch =
                        *reinterpret_cast<const float4*>(previous_branch + feature);
                    float scale = previous_injection[stream];
                    values = make_float4(
                        __fadd_rn(values.x, __fmul_rn(scale, branch.x)),
                        __fadd_rn(values.y, __fmul_rn(scale, branch.y)),
                        __fadd_rn(values.z, __fmul_rn(scale, branch.z)),
                        __fadd_rn(values.w, __fmul_rn(scale, branch.w))
                    );
                    *reinterpret_cast<float4*>(materialized_input + index) = values;
                }
                square_sum +=
                    values.x * values.x + values.y * values.y +
                    values.z * values.z + values.w * values.w;
                float4 weights = *reinterpret_cast<const float4*>(norm + index);
                *reinterpret_cast<float4*>(normalized + index) = make_float4(
                    values.x * weights.x,
                    values.y * weights.y,
                    values.z * weights.z,
                    values.w * weights.w
                );
            }

            float value = lokai_qwen4exp_fused_warp_sum(square_sum);
            if (lane == 0U) partial[warp] = value;
            __syncthreads();
            if (threadIdx.x == 0U) {
                float sum = 0.0f;
#pragma unroll
                for (unsigned int source_warp = 0U;
                     source_warp < 8U;
                     ++source_warp) {
                    sum += partial[source_warp];
                }
                inverse_rms =
                    1.0f / sqrtf(sum / (float)hidden_size + epsilon);
            }
            __syncthreads();

            for (unsigned long long index = first_index;
                 index < stream_end;
                 index += 1024ULL) {
                float4 weighted =
                    *reinterpret_cast<const float4*>(normalized + index);
                lokai_qwen4exp_publish_hyper_normalized_q8_float4(
                    weighted,
                    index,
                    inverse_rms,
                    normalized,
                    normalized_q8,
                    normalized_q8_scales
                );
            }
        }
        lokai_qwen4exp_cooperative_grid_sync();
    }

    unsigned long long groups = width >> 5ULL;
    signed char* activated_q8 = normalized_q8 + width;
    float* activated_q8_scales = normalized_q8_scales + groups;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int down_rows_per_block = spread_down != 0U ? 4U : 8U;
    unsigned int down_blocks =
        (unsigned int)(low_rank / (unsigned long long)down_rows_per_block);
    __shared__ unsigned int publish_q8_group;

    if (blockIdx.x < down_blocks || (spread_down == 0U && blockIdx.x == down_blocks)) {
        bool inject_block = spread_down != 0U
            ? blockIdx.x == 0U && warp >= down_rows_per_block &&
                warp < down_rows_per_block + hc_count
            : blockIdx.x == down_blocks;
        unsigned long long output_row = inject_block
            ? (unsigned long long)(spread_down != 0U
                ? warp - down_rows_per_block
                : warp)
            : (unsigned long long)blockIdx.x *
                    (unsigned long long)down_rows_per_block +
                (unsigned long long)warp;
        bool active = inject_block
            ? (spread_down != 0U || warp < hc_count)
            : warp < down_rows_per_block && output_row < low_rank;
        const signed char* weight = inject_block ? inject_weight : down_weight;
        const float* scales = inject_block ? inject_scales : down_scales;
        unsigned long long weight_row_base = output_row * width;
        unsigned long long scale_row_base = output_row * groups;
        float sum = 0.0f;
        if (active) {
            for (unsigned long long group = (unsigned long long)lane;
                 group < groups;
                 group += 32ULL) {
                unsigned long long column = group << 5ULL;
                sum = fmaf(
                    scales[scale_row_base + group] *
                        normalized_q8_scales[group],
                    (float)lokai_qwen4exp_q8_dp4a_dot32(
                        weight + weight_row_base + column,
                        normalized_q8 + column
                    ),
                    sum
                );
            }
        }
        sum = lokai_qwen4exp_fused_warp_sum(sum);
        if (active && lane == 0U) {
            float value = sum / (float)hc_count;
            if (inject_block) {
                injection[output_row] = 2.0f / (1.0f + expf(-value));
            } else {
                activated[output_row] = value / (1.0f + expf(-value));
            }
        }
    }
    if (group_quantize != 0U) {
        if (blockIdx.x < down_blocks) {
            if (lane == 0U) __threadfence();
            __syncthreads();
            if (threadIdx.x == 0U) {
                unsigned int* counters = reinterpret_cast<unsigned int*>(
                    normalized_q8 + width + 320ULL
                );
                unsigned int blocks_per_group = 32U / down_rows_per_block;
                unsigned int group = blockIdx.x / blocks_per_group;
                unsigned int prior = atomicAdd(counters + group, 1U);
                publish_q8_group =
                    prior % blocks_per_group == blocks_per_group - 1U ? 1U : 0U;
            }
            __syncthreads();
            if (publish_q8_group != 0U && threadIdx.x < 32U) {
                unsigned long long group =
                    (unsigned long long)(blockIdx.x / (32U / down_rows_per_block));
                unsigned long long index =
                    (group << 5ULL) + (unsigned long long)threadIdx.x;
                float activated_value = activated[index];
                float maximum = lokai_packed_warp_max(fabsf(activated_value));
                maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
                float scale =
                    maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
                int quantized =
                    scale > 0.0f ? __float2int_rn(activated_value / scale) : 0;
                quantized = max(-127, min(127, quantized));
                activated_q8[index] = (signed char)quantized;
                if (threadIdx.x == 0U) activated_q8_scales[group] = scale;
            }
        }
        lokai_qwen4exp_cooperative_grid_sync();
    } else {
        lokai_qwen4exp_cooperative_grid_sync();
        unsigned long long global_warp =
            (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)warp;
        unsigned long long warp_count = (unsigned long long)gridDim.x * 8ULL;
        for (unsigned long long group = global_warp;
             group < (low_rank >> 5ULL);
             group += warp_count) {
            unsigned long long index = (group << 5ULL) + (unsigned long long)lane;
            float activated_value = activated[index];
            float maximum = lokai_packed_warp_max(fabsf(activated_value));
            maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
            float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
            int quantized =
                scale > 0.0f ? __float2int_rn(activated_value / scale) : 0;
            quantized = max(-127, min(127, quantized));
            activated_q8[index] = (signed char)quantized;
            if (lane == 0U) activated_q8_scales[group] = scale;
        }
        lokai_qwen4exp_cooperative_grid_sync();
    }

    __shared__ float gates[128];
    unsigned int sublane = threadIdx.x & 7U;
    unsigned int subgroup = threadIdx.x >> 3U;
    unsigned long long feature_base = (unsigned long long)blockIdx.x * 32ULL;
    unsigned int gate_rows = hc_count * 32U;
    unsigned long long low_rank_groups = low_rank >> 5ULL;
    for (unsigned int local_row = subgroup;
         local_row < gate_rows;
         local_row += 32U) {
        unsigned int stream = local_row >> 5U;
        unsigned int feature_offset = local_row & 31U;
        unsigned long long feature =
            feature_base + (unsigned long long)feature_offset;
        float sum = 0.0f;
        if (feature < hidden_size &&
            (unsigned long long)sublane < low_rank_groups) {
            unsigned long long output_row =
                (unsigned long long)stream * hidden_size + feature;
            unsigned long long column = (unsigned long long)sublane << 5ULL;
            sum = up_scales[output_row * low_rank_groups +
                            (unsigned long long)sublane] *
                activated_q8_scales[(unsigned long long)sublane] *
                (float)lokai_qwen4exp_q8_dp4a_dot32(
                    up_weight + output_row * low_rank + column,
                    activated_q8 + column
                );
            unsigned long long second_group =
                8ULL + (unsigned long long)sublane;
            if (second_group < low_rank_groups) {
                column = second_group << 5ULL;
                sum += up_scales[output_row * low_rank_groups + second_group] *
                    activated_q8_scales[second_group] *
                    (float)lokai_qwen4exp_q8_dp4a_dot32(
                        up_weight + output_row * low_rank + column,
                        activated_q8 + column
                    );
            }
        }
#pragma unroll
        for (unsigned int offset = 4U; offset > 0U; offset >>= 1U) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset, 8);
        }
        if (sublane == 0U) gates[local_row] = 1.0f / (1.0f + expf(-sum));
    }
    __syncthreads();
    if (threadIdx.x < 32U) {
        unsigned long long feature =
            feature_base + (unsigned long long)threadIdx.x;
        float sum = 0.0f;
        for (unsigned int stream = 0U; stream < hc_count; ++stream) {
            unsigned long long offset =
                (unsigned long long)stream * hidden_size + feature;
            sum += gates[stream * 32U + threadIdx.x] * normalized[offset];
        }
        mixed[feature] = sum / (float)hc_count;
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_fused_hyper_down_inject_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ previous_injection,
    const float* __restrict__ previous_branch,
    float* __restrict__ materialized_input,
    const float* __restrict__ norm,
    const unsigned char* __restrict__ down_weight,
    const unsigned char* __restrict__ inject_weight,
    float* __restrict__ activated,
    float* __restrict__ injection,
    float* __restrict__ inverse_rms_output,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank,
    float epsilon
) {
    bool fold_previous = previous_injection != 0 && previous_branch != 0 &&
        materialized_input != 0;
    bool partial_previous = previous_injection != 0 || previous_branch != 0 ||
        materialized_input != 0;
    if (input == 0 || (partial_previous && !fold_previous) || norm == 0 ||
        down_weight == 0 || inject_weight == 0 ||
        activated == 0 || injection == 0 || inverse_rms_output == 0 ||
        hidden_size == 0ULL || hc_count == 0U || low_rank == 0ULL ||
        epsilon <= 0.0f || blockDim.x != 256U) {
        return;
    }
    unsigned long long width = hidden_size * (unsigned long long)hc_count;
    unsigned int down_blocks = (unsigned int)((low_rank + 7ULL) / 8ULL);
    if (blockIdx.x > down_blocks) return;

    extern __shared__ __align__(16) float shared[];
    float* normalized = shared;
    float* partial = normalized + width;
    float* inverse_rms = partial + 32ULL;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    float square_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long index = (unsigned long long)threadIdx.x * 4ULL;
         index < width;
         index += 1024ULL) {
        unsigned int stream = (unsigned int)(index / hidden_size);
        unsigned long long feature =
            index - (unsigned long long)stream * hidden_size;
        float4 values = *reinterpret_cast<const float4*>(input + index);
        if (fold_previous) {
            float4 branch = *reinterpret_cast<const float4*>(previous_branch + feature);
            float scale = previous_injection[stream];
            values = make_float4(
                __fadd_rn(values.x, __fmul_rn(scale, branch.x)),
                __fadd_rn(values.y, __fmul_rn(scale, branch.y)),
                __fadd_rn(values.z, __fmul_rn(scale, branch.z)),
                __fadd_rn(values.w, __fmul_rn(scale, branch.w))
            );
            if (blockIdx.x == 0U) {
                *reinterpret_cast<float4*>(materialized_input + index) = values;
            }
        }
        float4 weights = *reinterpret_cast<const float4*>(norm + index);
        square_sum[stream] +=
            values.x * values.x + values.y * values.y +
            values.z * values.z + values.w * values.w;
        *reinterpret_cast<float4*>(normalized + index) = make_float4(
            values.x * weights.x,
            values.y * weights.y,
            values.z * weights.z,
            values.w * weights.w
        );
    }
#pragma unroll
    for (unsigned int stream = 0U; stream < 4U; ++stream) {
        float value = lokai_qwen4exp_fused_warp_sum(square_sum[stream]);
        if (lane == 0U) partial[warp * 4U + stream] = value;
    }
    __syncthreads();
    if (threadIdx.x < hc_count) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 8U; ++source_warp) {
            sum += partial[source_warp * 4U + threadIdx.x];
        }
        float value = 1.0f / sqrtf(sum / (float)hidden_size + epsilon);
        inverse_rms[threadIdx.x] = value;
        if (blockIdx.x == 0U) inverse_rms_output[threadIdx.x] = value;
    }
    __syncthreads();
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < width;
         index += 256ULL) {
        normalized[index] *= inverse_rms[index / hidden_size];
    }
    __syncthreads();

    if (blockIdx.x < down_blocks) {
        unsigned long long output_row =
            (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)warp;
        if (output_row >= low_rank) return;
        unsigned long long weight_row_base = output_row * width;
        float sum = 0.0f;
        for (unsigned long long chunk = (unsigned long long)lane;
             chunk < width / 8ULL;
             chunk += 32ULL) {
            unsigned long long column = chunk * 8ULL;
            sum += lokai_qwen4exp_fused_bf16_dot8(
                down_weight,
                weight_row_base + column,
                normalized + column
            );
        }
        sum = lokai_qwen4exp_fused_warp_sum(sum);
        if (lane == 0U) {
            float value = sum / (float)hc_count;
            activated[output_row] = value / (1.0f + expf(-value));
        }
        return;
    }

    if (warp >= hc_count) return;
    unsigned long long weight_row_base = (unsigned long long)warp * width;
    float sum = 0.0f;
    for (unsigned long long chunk = (unsigned long long)lane;
         chunk < width / 8ULL;
         chunk += 32ULL) {
        unsigned long long column = chunk * 8ULL;
        sum += lokai_qwen4exp_fused_bf16_dot8(
            inject_weight,
            weight_row_base + column,
            normalized + column
        );
    }
    sum = lokai_qwen4exp_fused_warp_sum(sum);
    if (lane == 0U) {
        injection[warp] =
            2.0f / (1.0f + expf(-(sum / (float)hc_count)));
    }
}

// Terminal PB1 specialization. Unlike the recurrent hyper boundary, the final
// mixer has no injection projection, so keeping that projection in the launch
// would waste both bandwidth and a model weight residency slot.
extern "C" __global__ void lokai_cuda_qwen4exp_fused_terminal_down_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ norm,
    const unsigned char* __restrict__ down_weight,
    float* __restrict__ activated,
    float* __restrict__ inverse_rms_output,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank,
    float epsilon
) {
    if (input == 0 || norm == 0 || down_weight == 0 || activated == 0 ||
        inverse_rms_output == 0 || hidden_size == 0ULL || hc_count == 0U ||
        hc_count > 4U || hidden_size % 8ULL != 0ULL || low_rank == 0ULL ||
        low_rank > 320ULL || low_rank % 8ULL != 0ULL || epsilon <= 0.0f ||
        blockDim.x != 256U) {
        return;
    }
    unsigned long long width = hidden_size * (unsigned long long)hc_count;
    unsigned int down_blocks = (unsigned int)((low_rank + 7ULL) / 8ULL);
    if (blockIdx.x >= down_blocks) return;

    extern __shared__ __align__(16) float shared[];
    float* normalized = shared;
    float* partial = normalized + width;
    float* inverse_rms = partial + 32ULL;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    float square_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long index = (unsigned long long)threadIdx.x * 4ULL;
         index < width;
         index += 1024ULL) {
        unsigned int stream = (unsigned int)(index / hidden_size);
        float4 values = *reinterpret_cast<const float4*>(input + index);
        float4 weights = *reinterpret_cast<const float4*>(norm + index);
        square_sum[stream] +=
            values.x * values.x + values.y * values.y +
            values.z * values.z + values.w * values.w;
        *reinterpret_cast<float4*>(normalized + index) = make_float4(
            values.x * weights.x,
            values.y * weights.y,
            values.z * weights.z,
            values.w * weights.w
        );
    }
#pragma unroll
    for (unsigned int stream = 0U; stream < 4U; ++stream) {
        float value = lokai_qwen4exp_fused_warp_sum(square_sum[stream]);
        if (lane == 0U) partial[warp * 4U + stream] = value;
    }
    __syncthreads();
    if (threadIdx.x < hc_count) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 8U; ++source_warp) {
            sum += partial[source_warp * 4U + threadIdx.x];
        }
        float value = 1.0f / sqrtf(sum / (float)hidden_size + epsilon);
        inverse_rms[threadIdx.x] = value;
        if (blockIdx.x == 0U) inverse_rms_output[threadIdx.x] = value;
    }
    __syncthreads();
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < width;
         index += 256ULL) {
        normalized[index] *= inverse_rms[index / hidden_size];
    }
    __syncthreads();

    unsigned long long output_row =
        (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)warp;
    if (output_row >= low_rank) return;
    unsigned long long weight_row_base = output_row * width;
    float sum = 0.0f;
    for (unsigned long long chunk = (unsigned long long)lane;
         chunk < width / 8ULL;
         chunk += 32ULL) {
        unsigned long long column = chunk * 8ULL;
        sum += lokai_qwen4exp_fused_bf16_dot8(
            down_weight,
            weight_row_base + column,
            normalized + column
        );
    }
    sum = lokai_qwen4exp_fused_warp_sum(sum);
    if (lane == 0U) {
        float value = sum / (float)hc_count;
        activated[output_row] = value / (1.0f + expf(-value));
    }
}

// The second PB1 kernel computes 32 output features per block. Eight warps
// cover all four stream gates and then mix the normalized streams directly,
// avoiding the 10,240-value input_mix materialization.
extern "C" __global__ void lokai_cuda_qwen4exp_fused_hyper_up_mix_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ previous_injection,
    const float* __restrict__ previous_branch,
    const float* __restrict__ norm,
    const unsigned char* __restrict__ up_weight,
    const float* __restrict__ activated,
    const float* __restrict__ inverse_rms,
    float* __restrict__ mixed,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank
) {
    bool fold_previous = previous_injection != 0 && previous_branch != 0;
    bool partial_previous = previous_injection != 0 || previous_branch != 0;
    if (input == 0 || partial_previous != fold_previous || norm == 0 ||
        up_weight == 0 || activated == 0 ||
        inverse_rms == 0 || mixed == 0 || hidden_size == 0ULL ||
        hc_count == 0U || hc_count > 4U || hidden_size % 8ULL != 0ULL ||
        low_rank == 0ULL || low_rank > 320ULL || low_rank % 8ULL != 0ULL ||
        blockDim.x != 256U) {
        return;
    }
    __shared__ __align__(16) float low_rank_values[320];
    __shared__ float gates[128];
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long feature_base = (unsigned long long)blockIdx.x * 32ULL;
    unsigned int gate_rows = hc_count * 32U;
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < low_rank;
         index += 256ULL) {
        low_rank_values[index] = activated[index];
    }
    __syncthreads();
    for (unsigned int local_row = warp; local_row < gate_rows; local_row += 8U) {
        unsigned int stream = local_row >> 5U;
        unsigned int feature_offset = local_row & 31U;
        unsigned long long feature = feature_base + (unsigned long long)feature_offset;
        float sum = 0.0f;
        if (feature < hidden_size) {
            unsigned long long output_row =
                (unsigned long long)stream * hidden_size + feature;
            unsigned long long weight_row_base = output_row * low_rank;
            for (unsigned long long column = (unsigned long long)lane * 8ULL;
                 column < low_rank;
                 column += 256ULL) {
                sum += lokai_qwen4exp_fused_bf16_dot8(
                    up_weight,
                    weight_row_base + column,
                    low_rank_values + column
                );
            }
            sum = lokai_qwen4exp_fused_warp_sum(sum);
        }
        if (lane == 0U) {
            gates[local_row] = 1.0f / (1.0f + expf(-sum));
        }
    }
    __syncthreads();

    if (threadIdx.x < 32U) {
        unsigned int feature_offset = threadIdx.x;
        unsigned long long feature = feature_base + (unsigned long long)feature_offset;
        if (feature < hidden_size) {
            float sum = 0.0f;
            for (unsigned int stream = 0U; stream < hc_count; ++stream) {
                unsigned long long offset =
                    (unsigned long long)stream * hidden_size + feature;
                float value = input[offset];
                if (fold_previous) {
                    value = __fadd_rn(
                        value,
                        __fmul_rn(previous_injection[stream], previous_branch[feature])
                    );
                }
                float normalized = value * inverse_rms[stream] * norm[offset];
                sum += gates[stream * 32U + feature_offset] * normalized;
            }
            mixed[feature] = sum / (float)hc_count;
        }
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_fused_hyper_down_inject_q8_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ previous_injection,
    const float* __restrict__ previous_branch,
    float* __restrict__ materialized_input,
    const float* __restrict__ norm,
    const signed char* __restrict__ down_weight,
    const float* __restrict__ down_scales,
    const signed char* __restrict__ inject_weight,
    const float* __restrict__ inject_scales,
    float* __restrict__ activated,
    float* __restrict__ injection,
    float* __restrict__ inverse_rms_output,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank,
    float epsilon
) {
    bool fold_previous = previous_injection != 0 && previous_branch != 0 &&
        materialized_input != 0;
    bool partial_previous = previous_injection != 0 || previous_branch != 0 ||
        materialized_input != 0;
    if (input == 0 || (partial_previous && !fold_previous) || norm == 0 ||
        down_weight == 0 || down_scales == 0 || inject_weight == 0 ||
        inject_scales == 0 || activated == 0 || injection == 0 ||
        inverse_rms_output == 0 || hidden_size == 0ULL || hc_count == 0U ||
        hc_count > 4U || low_rank == 0ULL || epsilon <= 0.0f ||
        blockDim.x != 256U) {
        return;
    }
    unsigned long long width = hidden_size * (unsigned long long)hc_count;
    if ((width & 31ULL) != 0ULL) return;
    unsigned long long groups = width >> 5ULL;
    unsigned int down_blocks = (unsigned int)((low_rank + 7ULL) / 8ULL);
    if (blockIdx.x > down_blocks) return;

    extern __shared__ __align__(16) float shared[];
    float* normalized = shared;
    float* partial = normalized + width;
    float* inverse_rms = partial + 32ULL;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    float square_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long index = (unsigned long long)threadIdx.x * 4ULL;
         index < width;
         index += 1024ULL) {
        unsigned int stream = (unsigned int)(index / hidden_size);
        unsigned long long feature =
            index - (unsigned long long)stream * hidden_size;
        float4 values = *reinterpret_cast<const float4*>(input + index);
        if (fold_previous) {
            float4 branch = *reinterpret_cast<const float4*>(previous_branch + feature);
            float scale = previous_injection[stream];
            values = make_float4(
                __fadd_rn(values.x, __fmul_rn(scale, branch.x)),
                __fadd_rn(values.y, __fmul_rn(scale, branch.y)),
                __fadd_rn(values.z, __fmul_rn(scale, branch.z)),
                __fadd_rn(values.w, __fmul_rn(scale, branch.w))
            );
            if (blockIdx.x == 0U) {
                *reinterpret_cast<float4*>(materialized_input + index) = values;
            }
        }
        float4 weights = *reinterpret_cast<const float4*>(norm + index);
        square_sum[stream] +=
            values.x * values.x + values.y * values.y +
            values.z * values.z + values.w * values.w;
        *reinterpret_cast<float4*>(normalized + index) = make_float4(
            values.x * weights.x,
            values.y * weights.y,
            values.z * weights.z,
            values.w * weights.w
        );
    }
#pragma unroll
    for (unsigned int stream = 0U; stream < 4U; ++stream) {
        float value = lokai_qwen4exp_fused_warp_sum(square_sum[stream]);
        if (lane == 0U) partial[warp * 4U + stream] = value;
    }
    __syncthreads();
    if (threadIdx.x < hc_count) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned int source_warp = 0U; source_warp < 8U; ++source_warp) {
            sum += partial[source_warp * 4U + threadIdx.x];
        }
        float value = 1.0f / sqrtf(sum / (float)hidden_size + epsilon);
        inverse_rms[threadIdx.x] = value;
        if (blockIdx.x == 0U) inverse_rms_output[threadIdx.x] = value;
    }
    __syncthreads();
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < width;
         index += 256ULL) {
        normalized[index] *= inverse_rms[index / hidden_size];
    }
    __syncthreads();

    bool inject_block = blockIdx.x == down_blocks;
    unsigned long long output_row = inject_block
        ? (unsigned long long)warp
        : (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)warp;
    if ((inject_block && warp >= hc_count) || (!inject_block && output_row >= low_rank)) {
        return;
    }
    const signed char* weight = inject_block ? inject_weight : down_weight;
    const float* scales = inject_block ? inject_scales : down_scales;
    unsigned long long weight_row_base = output_row * width;
    unsigned long long scale_row_base = output_row * groups;
    float sum = 0.0f;
    for (unsigned long long group = (unsigned long long)lane;
         group < groups;
         group += 32ULL) {
        unsigned long long column = group * 32ULL;
        sum = fmaf(
            scales[scale_row_base + group],
            lokai_qwen4exp_q8_dot32(
                weight + weight_row_base + column,
                normalized + column
            ),
            sum
        );
    }
    sum = lokai_qwen4exp_fused_warp_sum(sum);
    if (lane == 0U) {
        float value = sum / (float)hc_count;
        if (inject_block) {
            injection[output_row] = 2.0f / (1.0f + expf(-value));
        } else {
            activated[output_row] = value / (1.0f + expf(-value));
        }
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_fused_hyper_up_mix_q8_pb1_f32(
    const float* __restrict__ input,
    const float* __restrict__ previous_injection,
    const float* __restrict__ previous_branch,
    const float* __restrict__ norm,
    const signed char* __restrict__ up_weight,
    const float* __restrict__ up_scales,
    const float* __restrict__ activated,
    const float* __restrict__ inverse_rms,
    float* __restrict__ mixed,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned long long low_rank
) {
    bool fold_previous = previous_injection != 0 && previous_branch != 0;
    bool partial_previous = previous_injection != 0 || previous_branch != 0;
    if (input == 0 || partial_previous != fold_previous || norm == 0 ||
        up_weight == 0 || up_scales == 0 || activated == 0 ||
        inverse_rms == 0 || mixed == 0 || hidden_size == 0ULL ||
        hc_count == 0U || hc_count > 4U || low_rank == 0ULL ||
        low_rank > 320ULL || (low_rank & 31ULL) != 0ULL ||
        blockDim.x != 256U) {
        return;
    }
    __shared__ __align__(16) float low_rank_values[320];
    __shared__ float gates[128];
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned long long feature_base = (unsigned long long)blockIdx.x * 32ULL;
    unsigned int gate_rows = hc_count * 32U;
    unsigned long long groups = low_rank >> 5ULL;
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < low_rank;
         index += 256ULL) {
        low_rank_values[index] = activated[index];
    }
    __syncthreads();
    for (unsigned int local_row = warp; local_row < gate_rows; local_row += 8U) {
        unsigned int stream = local_row >> 5U;
        unsigned int feature_offset = local_row & 31U;
        unsigned long long feature = feature_base + (unsigned long long)feature_offset;
        float sum = 0.0f;
        if (feature < hidden_size && (unsigned long long)lane < groups) {
            unsigned long long output_row =
                (unsigned long long)stream * hidden_size + feature;
            unsigned long long column = (unsigned long long)lane * 32ULL;
            sum = up_scales[output_row * groups + (unsigned long long)lane] *
                lokai_qwen4exp_q8_dot32(
                    up_weight + output_row * low_rank + column,
                    low_rank_values + column
                );
        }
        sum = lokai_qwen4exp_fused_warp_sum(sum);
        if (lane == 0U) gates[local_row] = 1.0f / (1.0f + expf(-sum));
    }
    __syncthreads();
    if (threadIdx.x < 32U) {
        unsigned long long feature =
            feature_base + (unsigned long long)threadIdx.x;
        if (feature < hidden_size) {
            float sum = 0.0f;
            for (unsigned int stream = 0U; stream < hc_count; ++stream) {
                unsigned long long offset =
                    (unsigned long long)stream * hidden_size + feature;
                float value = input[offset];
                if (fold_previous) {
                    value = __fadd_rn(
                        value,
                        __fmul_rn(previous_injection[stream], previous_branch[feature])
                    );
                }
                float normalized = value * inverse_rms[stream] * norm[offset];
                sum += gates[stream * 32U + threadIdx.x] * normalized;
            }
            mixed[feature] = sum / (float)hc_count;
        }
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_down_act_pb1_f32(
    float* __restrict__ values,
    unsigned long long count,
    float hc_scale
) {
    if (values == 0 || count == 0ULL || hc_scale <= 0.0f) return;
    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (index >= count) return;
    float value = values[index] / hc_scale;
    values[index] = value / (1.0f + expf(-value));
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_finish_pb1_f32(
    const float* __restrict__ normalized,
    const float* __restrict__ input_mix,
    float* __restrict__ mixed,
    float* __restrict__ injection,
    unsigned long long hidden_size,
    unsigned int hc_count
) {
    if (normalized == 0 || input_mix == 0 || mixed == 0 || injection == 0 ||
        hidden_size == 0ULL || hc_count == 0U) {
        return;
    }
    unsigned long long feature =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (feature < hidden_size) {
        float sum = 0.0f;
        for (unsigned int stream = 0U; stream < hc_count; ++stream) {
            unsigned long long offset =
                (unsigned long long)stream * hidden_size + feature;
            float weight = 1.0f / (1.0f + expf(-input_mix[offset]));
            sum += weight * normalized[offset];
        }
        mixed[feature] = sum / (float)hc_count;
    }
    if (feature < (unsigned long long)hc_count) {
        float value = injection[feature];
        injection[feature] =
            2.0f / (1.0f + expf(-value / (float)hc_count));
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_finish_rows_f32(
    const float* __restrict__ normalized,
    const float* __restrict__ input_mix,
    float* __restrict__ mixed,
    float* __restrict__ injection,
    unsigned long long batch,
    unsigned long long hidden_size,
    unsigned int hc_count
) {
    if (normalized == 0 || input_mix == 0 || mixed == 0 || injection == 0 ||
        batch == 0ULL || hidden_size == 0ULL || hc_count == 0U) {
        return;
    }
    unsigned long long linear =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long mixed_values = batch * hidden_size;
    if (linear < mixed_values) {
        unsigned long long token = linear / hidden_size;
        unsigned long long feature = linear - token * hidden_size;
        unsigned long long token_base =
            token * hidden_size * (unsigned long long)hc_count;
        float sum = 0.0f;
        for (unsigned int stream = 0U; stream < hc_count; ++stream) {
            unsigned long long offset =
                token_base + (unsigned long long)stream * hidden_size + feature;
            float weight = 1.0f / (1.0f + expf(-input_mix[offset]));
            sum += weight * normalized[offset];
        }
        mixed[linear] = sum / (float)hc_count;
    }
    unsigned long long injection_values = batch * (unsigned long long)hc_count;
    if (linear < injection_values) {
        float value = injection[linear];
        injection[linear] =
            2.0f / (1.0f + expf(-value / (float)hc_count));
    }
}

// Diagnostic only: retain a per-row bit fingerprint across tile boundaries.
// No synchronizations or host copies are submitted by ordinary prompts.
extern "C" __global__ void lokai_cuda_prompt_row_diagnostic(
    const unsigned int *state, unsigned long long *fingerprints,
    unsigned long long width, unsigned long long rows
) {
    const unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned long long bits = 0xcbf29ce484222325ULL;
    for (unsigned long long i = 0; i != width; ++i) {
        bits = (bits ^ state[row * width + i]) * 0x100000001b3ULL;
    }
    fingerprints[row] = bits;
}

extern "C" __global__ void lokai_cuda_prompt_bf16_entry(
    const unsigned short *input, float *output, unsigned long long width,
    unsigned int channels, unsigned long long count
) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned long long offset = i + (i / width) * width * (channels - 1);
    const float x = __uint_as_float((unsigned int)input[i] << 16);
    for (unsigned int j = 0; j < channels; ++j) output[offset + j * width] = x;
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_scatter_pb1_f32(
    const float* __restrict__ residual,
    const float* __restrict__ injection,
    const float* __restrict__ branch,
    float* __restrict__ output,
    unsigned long long hidden_size,
    unsigned int hc_count
) {
    if (residual == 0 || injection == 0 || branch == 0 || output == 0 ||
        hidden_size == 0ULL || hc_count == 0U) {
        return;
    }
    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long count = hidden_size * (unsigned long long)hc_count;
    if (index >= count) return;
    unsigned int stream = (unsigned int)(index / hidden_size);
    unsigned long long feature = index - (unsigned long long)stream * hidden_size;
    output[index] = __fadd_rn(
        residual[index],
        __fmul_rn(injection[stream], branch[feature])
    );
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_scatter_contiguous_rows_f32(
    const float* __restrict__ residuals,
    const float* __restrict__ injections,
    const float* __restrict__ branches,
    float* __restrict__ outputs,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned int row_count
) {
    unsigned int row = blockIdx.y;
    if (residuals == 0 || injections == 0 || branches == 0 || outputs == 0 ||
        hidden_size == 0ULL || hc_count == 0U || row >= row_count) {
        return;
    }
    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long width = hidden_size * (unsigned long long)hc_count;
    if (index >= width) return;
    unsigned int stream = (unsigned int)(index / hidden_size);
    unsigned long long feature = index - (unsigned long long)stream * hidden_size;
    unsigned long long row_width = (unsigned long long)row * width;
    unsigned long long row_hidden = (unsigned long long)row * hidden_size;
    unsigned long long row_injection = (unsigned long long)row * (unsigned long long)hc_count;
    outputs[row_width + index] = __fadd_rn(
        residuals[row_width + index],
        __fmul_rn(injections[row_injection + stream], branches[row_hidden + feature])
    );
}

extern "C" __global__ void lokai_cuda_qwen4exp_hyper_scatter_rows_pb1_f32(
    const unsigned long long* __restrict__ residual_addresses,
    const unsigned long long* __restrict__ injection_addresses,
    const float* __restrict__ branches,
    const unsigned long long* __restrict__ output_addresses,
    unsigned long long hidden_size,
    unsigned int hc_count,
    unsigned int row_count
) {
    unsigned int row = blockIdx.y;
    if (residual_addresses == 0 || injection_addresses == 0 || branches == 0 ||
        output_addresses == 0 || hidden_size == 0ULL || hc_count == 0U ||
        row >= row_count) {
        return;
    }
    const float* residual = reinterpret_cast<const float*>(residual_addresses[row]);
    const float* injection = reinterpret_cast<const float*>(injection_addresses[row]);
    float* output = reinterpret_cast<float*>(output_addresses[row]);
    if (residual == 0 || injection == 0 || output == 0) return;

    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long count = hidden_size * (unsigned long long)hc_count;
    if (index >= count) return;
    unsigned int stream = (unsigned int)(index / hidden_size);
    unsigned long long feature = index - (unsigned long long)stream * hidden_size;
    const float* branch = branches + (unsigned long long)row * hidden_size;
    output[index] = __fadd_rn(
        residual[index],
        __fmul_rn(injection[stream], branch[feature])
    );
}

extern "C" __global__ void lokai_cuda_qwen4exp_complete_moe_finalize_pb1_f32(
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    float shared_scale,
    float* __restrict__ output,
    unsigned long long count
) {
    if (routed == 0 || shared == 0 || output == 0 || count == 0ULL ||
        !isfinite(shared_scale)) {
        return;
    }
    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (index >= count) return;
    output[index] = __fadd_rn(
        routed[index],
        __fmul_rn(shared[index], shared_scale)
    );
}

extern "C" __global__ void lokai_cuda_qwen4exp_complete_moe_finalize_rows_f32(
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ shared_scales,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long hidden_size
) {
    if (routed == 0 || shared == 0 || shared_scales == 0 || output == 0 ||
        rows == 0ULL || hidden_size == 0ULL) {
        return;
    }
    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long count = rows * hidden_size;
    if (index >= count) return;
    unsigned long long row = index / hidden_size;
    output[index] = __fadd_rn(
        routed[index],
        __fmul_rn(shared[index], shared_scales[row])
    );
}

extern "C" __global__ void lokai_cuda_qwen4exp_shared_gate_sigmoid_rows_f32(
    float* shared_gate,
    unsigned long long rows
) {
    if (shared_gate == 0 || rows == 0ULL) return;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (row >= rows) return;
    float value = shared_gate[row];
    if (!isfinite(value)) {
        shared_gate[row] = value;
        return;
    }
    float gate = fminf(60.0f, fmaxf(-60.0f, value));
    shared_gate[row] = 1.0f / (1.0f + (float)exp((double)(-gate)));
}

extern "C" __global__ void lokai_cuda_qwen4exp_complete_moe_finalize_device_gate_pb1_f32(
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ shared_gate,
    float* __restrict__ output,
    unsigned long long count
) {
    if (routed == 0 || shared == 0 || shared_gate == 0 || output == 0 || count == 0ULL) {
        return;
    }
    float gate = fminf(60.0f, fmaxf(-60.0f, shared_gate[0]));
    float shared_scale = 1.0f / (1.0f + (float)exp((double)(-gate)));
    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (index >= count) return;
    output[index] = __fadd_rn(
        routed[index],
        __fmul_rn(shared[index], shared_scale)
    );
}

extern "C" __global__ void lokai_cuda_qwen4exp_add_routed_contribution_pb1_f32(
    float* __restrict__ routed,
    const float* __restrict__ contribution,
    unsigned long long count
) {
    if (routed == 0 || contribution == 0 || count == 0ULL) return;
    unsigned long long index =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    if (index >= count) return;
    routed[index] = __fadd_rn(routed[index], contribution[index]);
}

extern "C" __global__ void lokai_cuda_packed_zero_u64(
    unsigned long long* __restrict__ value
) {
    if (threadIdx.x == 0U && blockIdx.x == 0U && value != 0) {
        *value = 0ULL;
    }
}

// One stream owns lookup, cold staging, and consumption of the selected table.
extern "C" __global__ void lokai_cuda_gather_mapped_experts(
    const long long* selected, const unsigned long long* resident,
    const unsigned long long* mapped, unsigned long long* nonfinite,
    unsigned long long* pointers, uint4* stage, unsigned long long tile_vectors,
    unsigned int experts, unsigned int routes
) {
    unsigned int route = blockIdx.x;
    unsigned int part = blockIdx.y;
    long long id = selected[route];
    if (id < 0 || (unsigned long long)id >= experts) {
        if (threadIdx.x == 0 && blockIdx.z == 0) {
            pointers[part * routes + route] = 0ULL;
            atomicOr(nonfinite, 1ULL);
        }
        return;
    }
    unsigned int entry = (unsigned int)id * 3 + part;
    unsigned long long address = resident ? resident[entry] : 0ULL;
    if (address == 0ULL) {
        address = mapped[entry];
        if (stage != 0) {
            uint4* dst = stage + (route * 3 + part) * tile_vectors;
            const uint4* src = reinterpret_cast<const uint4*>(address);
            for (unsigned long long i = blockIdx.z * blockDim.x + threadIdx.x;
                 i < tile_vectors; i += blockDim.x * gridDim.z) {
                dst[i] = src[i];
            }
            address = reinterpret_cast<unsigned long long>(dst);
        }
    }
    if (threadIdx.x == 0 && blockIdx.z == 0) {
        pointers[part * routes + route] = address;
    }
}

extern "C" __global__ void lokai_cuda_gather_pinned_q4_experts(
    const long long* selected, const unsigned long long* resident,
    unsigned long long* nonfinite, unsigned long long* pointers,
    unsigned int experts, unsigned int routes
) {
    const unsigned int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route >= routes) return;
    const long long id = selected[route];
    unsigned long long gate = 0, up = 0, down = 0;
    if (id >= 0 && static_cast<unsigned long long>(id) < experts) {
        gate = resident[id * 3];
        up = resident[id * 3 + 1];
        down = resident[id * 3 + 2];
    }
    if (!gate || !up || !down) {
        atomicOr(nonfinite, 1ULL);
        gate = up = down = 0;
    }
    pointers[route] = gate;
    pointers[routes + route] = up;
    pointers[2 * routes + route] = down;
}

// Slots are keyed by immutable source layer/expert, not by prompt rank. The
// existing expert copy kernel consumes the plan on the same execution stream.
extern "C" __global__ void lokai_cuda_plan_mapped_expert_cache(
    const long long* selected, const unsigned long long* resident,
    const unsigned long long* mapped, unsigned long long* nonfinite,
    unsigned long long* pointers, unsigned long long* copy_plan,
    unsigned long long* metadata, unsigned long long cache_base,
    unsigned long long scratch, unsigned long long tuple_bytes,
    unsigned long long sets, unsigned long long layer, unsigned long long ways,
    unsigned int experts, unsigned int routes
) {
    if (threadIdx.x != 0) return;
    const unsigned long long epoch = ++metadata[0];
    unsigned long long* slots = metadata + 5;
    for (unsigned int route = 0; route < routes; ++route) {
        copy_plan[route * 2] = copy_plan[route * 2 + 1] = 0;
        long long id = selected[route];
        unsigned long long address = 0;
        unsigned long long up = 0;
        unsigned long long down = 0;
        if (id < 0 || (unsigned long long)id >= experts) {
            *nonfinite |= 1ULL;
        } else if ((address = resident[id * 3]) != 0) {
            ++metadata[1];
            up = resident[id * 3 + 1];
            down = resident[id * 3 + 2];
        } else {
            const unsigned long long key = layer * experts + (unsigned long long)id + 1;
            const unsigned long long set = ((key * 11400714819323198485ULL) >> 32) % sets;
            unsigned long long hit = ~0ULL, victim = ~0ULL, oldest = ~0ULL;
            for (unsigned long long way = 0; way < ways; ++way) {
                const unsigned long long index = set * ways + way;
                const auto stamp = slots[2 * index + 1];
                if (slots[2 * index] == key) hit = index;
                if (stamp != epoch && stamp < oldest) { oldest = stamp; victim = index; }
            }
            if (hit != ~0ULL) {
                address = cache_base + hit * tuple_bytes;
                slots[2 * hit + 1] = epoch;
                ++metadata[2];
            } else {
                ++metadata[3];
                if (victim != ~0ULL) {
                    address = cache_base + victim * tuple_bytes;
                    slots[2 * victim] = key;
                    slots[2 * victim + 1] = epoch;
                } else {
                    // Do not evict a tuple already selected for this layer call.
                    address = scratch + route * tuple_bytes;
                    ++metadata[4];
                }
                copy_plan[2 * route] = mapped[id * 3];
                copy_plan[2 * route + 1] = address;
            }
            up = address + tuple_bytes / 3;
            down = up + tuple_bytes / 3;
        }
        pointers[route] = address;
        pointers[routes + route] = up;
        pointers[2 * routes + route] = down;
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_gather_expert_catalog(
    const long long* __restrict__ selected_experts,
    const unsigned long long* __restrict__ catalog,
    const unsigned long long* __restrict__ router_nonfinite_count,
    unsigned long long* __restrict__ selected_pointers,
    unsigned long long* __restrict__ miss_count,
    unsigned long long* __restrict__ completion_doorbell,
    unsigned long long completion_generation,
    unsigned long long layer_index,
    unsigned long long layer_count,
    unsigned long long expert_count,
    unsigned long long top_k
) {
    unsigned long long route = (unsigned long long)threadIdx.x;
    if (selected_experts == 0 || catalog == 0 || router_nonfinite_count == 0 ||
        selected_pointers == 0 || miss_count == 0 || layer_index >= layer_count ||
        expert_count == 0ULL || top_k == 0ULL || top_k > 1024ULL) {
        if (route == 0ULL && miss_count != 0) {
            atomicAdd(miss_count, 1ULL);
            if (completion_doorbell != 0) {
                __threadfence_system();
                *completion_doorbell = completion_generation;
                __threadfence_system();
            }
        }
        return;
    }
    __shared__ unsigned long long block_misses;
    if (route == 0ULL) {
        block_misses = *router_nonfinite_count != 0ULL ? 1ULL : 0ULL;
    }
    __syncthreads();

    if (route < top_k) {
        long long selected = selected_experts[route];
        if (selected < 0LL || (unsigned long long)selected >= expert_count) {
            selected_pointers[route] = 0ULL;
            selected_pointers[top_k + route] = 0ULL;
            selected_pointers[top_k * 2ULL + route] = 0ULL;
            atomicAdd(&block_misses, 1ULL);
        } else {
            unsigned long long entry =
                (layer_index * expert_count + (unsigned long long)selected) * 3ULL;
            unsigned long long gate = catalog[entry];
            unsigned long long up = catalog[entry + 1ULL];
            unsigned long long down = catalog[entry + 2ULL];
            selected_pointers[route] = gate;
            selected_pointers[top_k + route] = up;
            selected_pointers[top_k * 2ULL + route] = down;
            if (gate == 0ULL || up == 0ULL || down == 0ULL) {
                atomicAdd(&block_misses, 1ULL);
            }
        }
    }
    __syncthreads();
    if (route == 0ULL) {
        if (block_misses != 0ULL) atomicAdd(miss_count, block_misses);
        if (completion_doorbell != 0) {
            __threadfence_system();
            *completion_doorbell = completion_generation;
            __threadfence_system();
        }
    }
}

extern "C" __global__ void lokai_cuda_qwen4exp_publish_cpu_miss_slot(
    const long long* __restrict__ selected_experts,
    const float* __restrict__ selected_weights,
    const unsigned long long* __restrict__ selected_pointers,
    const float* __restrict__ hidden_input,
    unsigned long long* __restrict__ ready_generation,
    unsigned long long* __restrict__ route_ids,
    float* __restrict__ route_weights,
    unsigned long long* __restrict__ miss_mask,
    unsigned long long* __restrict__ host_selected_pointers,
    float* __restrict__ host_hidden,
    unsigned long long generation,
    unsigned long long top_k,
    unsigned long long hidden_values
) {
    unsigned long long lane = (unsigned long long)threadIdx.x;
    if (selected_experts == 0 || selected_weights == 0 || selected_pointers == 0 ||
        hidden_input == 0 || ready_generation == 0 || route_ids == 0 ||
        route_weights == 0 || miss_mask == 0 || host_selected_pointers == 0 ||
        host_hidden == 0) return;
    for (unsigned long long index = lane; index < top_k; index += blockDim.x) {
        long long expert = selected_experts[index];
        ((volatile unsigned long long*)route_ids)[index] =
            expert < 0LL ? ~0ULL : (unsigned long long)expert;
        ((volatile float*)route_weights)[index] = selected_weights[index];
        ((volatile unsigned long long*)miss_mask)[index] =
            selected_pointers[index] == 0ULL ||
            selected_pointers[top_k + index] == 0ULL ||
            selected_pointers[top_k * 2ULL + index] == 0ULL;
        ((volatile unsigned long long*)host_selected_pointers)[index] =
            selected_pointers[index];
        ((volatile unsigned long long*)host_selected_pointers)[top_k + index] =
            selected_pointers[top_k + index];
        ((volatile unsigned long long*)host_selected_pointers)[top_k * 2ULL + index] =
            selected_pointers[top_k * 2ULL + index];
    }
    for (unsigned long long index = lane; index < hidden_values; index += blockDim.x) {
        ((volatile float*)host_hidden)[index] = hidden_input[index];
    }
    __threadfence_system();
    __syncthreads();
    if (lane == 0ULL) {
        *((volatile unsigned long long*)ready_generation) = generation;
        __threadfence_system();
    }
}

__device__ __forceinline__ unsigned long long lokai_cuda_load_acquire_system_u64(
    const unsigned long long* address
) {
    unsigned long long value;
    asm volatile(
        "ld.acquire.sys.global.u64 %0, [%1];"
        : "=l"(value)
        : "l"(address)
        : "memory"
    );
    return value;
}

__device__ __forceinline__ unsigned long long lokai_cuda_load_cache_volatile_u64(
    const unsigned long long* address
) {
    unsigned long long value;
    asm volatile(
        "ld.global.cv.u64 %0, [%1];"
        : "=l"(value)
        : "l"(address)
        : "memory"
    );
    return value;
}

__device__ __forceinline__ float lokai_cuda_load_cache_volatile_f32(
    const float* address
) {
    float value;
    asm volatile(
        "ld.global.cv.f32 %0, [%1];"
        : "=f"(value)
        : "l"(address)
        : "memory"
    );
    return value;
}

extern "C" __global__ void lokai_cuda_qwen4exp_wait_mapped_expert_slot(
    unsigned long long* __restrict__ selected_pointers,
    const unsigned long long* __restrict__ host_selected_pointers,
    const unsigned long long* __restrict__ host_staging,
    unsigned long long* __restrict__ device_staging,
    const unsigned long long* __restrict__ done_generation,
    const unsigned long long* __restrict__ status,
    unsigned long long generation,
    unsigned long long pointer_values,
    unsigned long long staging_qwords,
    unsigned long long copy_staging_to_device
) {
    if (selected_pointers == 0 || host_selected_pointers == 0 ||
        host_staging == 0 || device_staging == 0 || done_generation == 0 ||
        status == 0 || pointer_values == 0ULL || staging_qwords == 0ULL) return;
    unsigned long long route_count = pointer_values / 3ULL;
    unsigned long long route = (unsigned long long)blockIdx.x;
    if (route_count == 0ULL || route >= route_count) return;
    if (threadIdx.x == 0U) {
        while (lokai_cuda_load_acquire_system_u64(done_generation) != generation) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(64U);
#endif
        }
        __threadfence_system();
    }
    __syncthreads();
    unsigned long long failed = lokai_cuda_load_cache_volatile_u64(status);
    unsigned long long expert_stride_qwords = route_count == 0ULL
        ? 0ULL
        : staging_qwords / route_count;
    if (copy_staging_to_device != 0ULL && selected_pointers[route] == 0ULL) {
        unsigned long long route_begin = route * expert_stride_qwords;
        unsigned long long route_end = route + 1ULL == route_count
            ? staging_qwords
            : route_begin + expert_stride_qwords;
        for (unsigned long long index = route_begin + (unsigned long long)threadIdx.x;
             index < route_end;
             index += (unsigned long long)blockDim.x) {
            device_staging[index] = failed == 0ULL
                ? lokai_cuda_load_cache_volatile_u64(host_staging + index)
                : 0ULL;
        }
    }
    __syncthreads();
    if (threadIdx.x < 3U) {
        unsigned long long index = route + (unsigned long long)threadIdx.x * route_count;
        selected_pointers[index] = failed == 0ULL
            ? lokai_cuda_load_cache_volatile_u64(host_selected_pointers + index)
            : 0ULL;
    }
    __threadfence();
}

extern "C" __global__ void lokai_cuda_qwen4exp_wait_add_cpu_miss_slot(
    float* __restrict__ routed,
    const float* __restrict__ contribution,
    const unsigned long long* __restrict__ done_generation,
    const unsigned long long* __restrict__ status,
    unsigned long long generation,
    unsigned long long count
) {
    if (routed == 0 || contribution == 0 || done_generation == 0 || status == 0 || count == 0ULL) {
        return;
    }
    if (threadIdx.x == 0U) {
        while (lokai_cuda_load_acquire_system_u64(done_generation) != generation) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(64U);
#endif
        }
    }
    __syncthreads();
    __threadfence_system();
    if (lokai_cuda_load_cache_volatile_u64(status) != 0ULL) {
        if (threadIdx.x == 0U) routed[0] = __int_as_float(0x7fffffff);
        return;
    }
    for (unsigned long long index = (unsigned long long)threadIdx.x;
         index < count; index += blockDim.x) {
        routed[index] = __fadd_rn(
            routed[index],
            lokai_cuda_load_cache_volatile_f32(contribution + index)
        );
    }
}

extern "C" __global__ void lokai_cuda_packed_rowmajor_topk_inplace_f32(
    float* __restrict__ values,
    const long long* __restrict__ source_idxs,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long rows,
    unsigned long long input_cols,
    unsigned long long segment_cols,
    unsigned long long k_eff,
    int check_nonfinite
) {
    __shared__ float best_vals[256];
    __shared__ unsigned long long best_idxs[256];
    __shared__ unsigned long long best_positions[256];

    unsigned long long segments_per_row = (input_cols + segment_cols - 1ULL) / segment_cols;
    unsigned long long block = (unsigned long long)blockIdx.x;
    unsigned long long row = block / segments_per_row;
    unsigned long long segment = block - row * segments_per_row;
    if (values == 0 || out_vals == 0 || out_idxs == 0 || nonfinite_count == 0 ||
        row >= rows || input_cols == 0ULL || segment_cols == 0ULL ||
        k_eff == 0ULL || k_eff > 256ULL || blockDim.x != 256U) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned long long row_base = row * input_cols;
    unsigned long long segment_start = segment * segment_cols;
    unsigned long long segment_end = segment_start + segment_cols;
    if (segment_end > input_cols) segment_end = input_cols;
    for (unsigned long long rank = 0ULL; rank < k_eff; ++rank) {
        float best = -3.4028234663852886e38f;
        unsigned long long best_i = 18446744073709551615ULL;
        unsigned long long best_pos = 18446744073709551615ULL;
        for (unsigned long long col = segment_start + (unsigned long long)tid;
             col < segment_end;
             col += (unsigned long long)blockDim.x) {
            float candidate = values[row_base + col];
            unsigned long long source_i = source_idxs == 0
                ? col
                : (unsigned long long)source_idxs[row_base + col];
            if (rank == 0ULL && check_nonfinite != 0 && !isfinite(candidate)) {
                atomicAdd(nonfinite_count, 1ULL);
            }
            if (candidate > best || (candidate == best && source_i < best_i)) {
                best = candidate;
                best_i = source_i;
                best_pos = col;
            }
        }

        best_vals[tid] = best;
        best_idxs[tid] = best_i;
        best_positions[tid] = best_pos;
        __syncthreads();
        for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1U) {
            if (tid < stride) {
                float other = best_vals[tid + stride];
                unsigned long long other_i = best_idxs[tid + stride];
                if (other > best_vals[tid] ||
                    (other == best_vals[tid] && other_i < best_idxs[tid])) {
                    best_vals[tid] = other;
                    best_idxs[tid] = other_i;
                    best_positions[tid] = best_positions[tid + stride];
                }
            }
            __syncthreads();
        }
        if (tid == 0U) {
            unsigned long long destination = block * k_eff + rank;
            out_vals[destination] = best_vals[0];
            out_idxs[destination] = (long long)best_idxs[0];
            if (best_positions[0] != 18446744073709551615ULL) {
                values[row_base + best_positions[0]] = -3.4028234663852886e38f;
            }
        }
        __syncthreads();
    }
}

// One native 256-expert decision per CTA. Only the selected logits enter the
// normalization, in the same rank order as the generic selector.
extern "C" __global__ void lokai_cuda_packed_router_256_top8_normalized_pb1_f32(
    const float* __restrict__ logits,
    float* __restrict__ values,
    long long* __restrict__ indices,
    unsigned long long* __restrict__ nonfinite_count
) {
    __shared__ float warp_values[8];
    __shared__ unsigned int warp_ids[8];
    __shared__ unsigned int invalid[8];
    __shared__ unsigned int winner;
    const unsigned int id = threadIdx.x;
    const unsigned int lane = id & 31U;
    const unsigned int warp = id >> 5U;
    float score = logits[id];
    const unsigned int bad = __popc(__ballot_sync(0xffffffffU, !isfinite(score)));
    if (lane == 0U) invalid[warp] = bad;
    // The host rejects nonfinite rows; use finite sentinels inside reduction.
    if (!isfinite(score)) score = -3.4028234663852886e38f;
    float ordered_scores[8];
    #pragma unroll
    for (unsigned int rank = 0; rank < 8U; ++rank) {
        float best = score;
        unsigned int best_id = id;
        #pragma unroll
        for (unsigned int stride = 16U; stride; stride >>= 1U) {
            const float other = __shfl_xor_sync(0xffffffffU, best, stride);
            const unsigned int other_id = __shfl_xor_sync(0xffffffffU, best_id, stride);
            if (other > best || (other == best && other_id < best_id)) {
                best = other;
                best_id = other_id;
            }
        }
        if (lane == 0U) {
            warp_values[warp] = best;
            warp_ids[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0U) {
            best = lane < 8U ? warp_values[lane] : -3.4028234663852886e38f;
            best_id = lane < 8U ? warp_ids[lane] : 0xffffffffU;
            #pragma unroll
            for (unsigned int stride = 4U; stride; stride >>= 1U) {
                const float other = __shfl_xor_sync(0xffffffffU, best, stride);
                const unsigned int other_id = __shfl_xor_sync(0xffffffffU, best_id, stride);
                if (other > best || (other == best && other_id < best_id)) {
                    best = other;
                    best_id = other_id;
                }
            }
            if (lane == 0U) {
                ordered_scores[rank] = best;
                indices[rank] = (long long)best_id;
                winner = best_id;
            }
        }
        __syncthreads();
        if (id == winner) score = -__int_as_float(0x7f800000);
        __syncthreads();
    }
    if (id == 0U) {
        unsigned long long count = 0ULL;
        #pragma unroll
        for (unsigned int i = 0; i < 8U; ++i) count += invalid[i];
        *nonfinite_count = count;
        const float maximum = ordered_scores[0];
        float sum = 0.0f;
        #pragma unroll
        for (unsigned int rank = 0; rank < 8U; ++rank) {
            ordered_scores[rank] = (float)exp((double)(ordered_scores[rank] - maximum));
            sum = __fadd_rn(sum, ordered_scores[rank]);
        }
        #pragma unroll
        for (unsigned int rank = 0; rank < 8U; ++rank)
            values[rank] = __fdiv_rn(ordered_scores[rank], sum);
    }
}

// Fixed-shape Qwen Flash-Next router selection adapted from Strata's
// MIT-licensed native_router.cu at commit 3142b66b96e9c0e775e30f620b11b191a1427c2a.
// Lokai keeps its existing raw-logit selection and serial top-10 normalization
// order so this replaces two generic kernels without changing their contract.
extern "C" __global__ void lokai_cuda_packed_router_512_top10_normalized_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long rows,
    int check_nonfinite
) {
    if (logits == 0 || out_vals == 0 || out_idxs == 0 || nonfinite_count == 0 ||
        (unsigned long long)blockIdx.x >= rows || blockDim.x != 32U) {
        return;
    }

    const unsigned int lane = threadIdx.x;
    const unsigned long long row = (unsigned long long)blockIdx.x;
    const unsigned long long input_base = row * 512ULL;
    const unsigned long long output_base = row * 10ULL;
    float values[16];
    unsigned int nonfinite = 0U;
#pragma unroll
    for (unsigned int index = 0U; index < 16U; ++index) {
        float value = logits[input_base + (unsigned long long)lane +
                             (unsigned long long)index * 32ULL];
        values[index] = value;
        nonfinite += (unsigned int)!isfinite(value);
    }
    if (check_nonfinite != 0) {
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            nonfinite += __shfl_down_sync(0xFFFFFFFFU, nonfinite, offset);
        }
        if (lane == 0U && nonfinite != 0U) {
            atomicAdd(nonfinite_count, (unsigned long long)nonfinite);
        }
    }

    __shared__ float selected_values[10];
    __shared__ long long selected_indices[10];
#pragma unroll
    for (unsigned int rank = 0U; rank < 10U; ++rank) {
        float best = values[0];
        unsigned int expert = lane;
#pragma unroll
        for (unsigned int index = 1U; index < 16U; ++index) {
            float candidate = values[index];
            unsigned int candidate_expert = lane + index * 32U;
            if (candidate > best ||
                (candidate == best && candidate_expert < expert)) {
                best = candidate;
                expert = candidate_expert;
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            float other = __shfl_xor_sync(0xFFFFFFFFU, best, offset, 32);
            unsigned int other_expert =
                __shfl_xor_sync(0xFFFFFFFFU, expert, offset, 32);
            if (other > best || (other == best && other_expert < expert)) {
                best = other;
                expert = other_expert;
            }
        }
        if ((expert & 31U) == lane) {
            values[expert >> 5U] = -3.4028234663852886e38f;
        }
        if (lane == 0U) {
            selected_values[rank] = best;
            selected_indices[rank] = (long long)expert;
        }
        __syncwarp();
    }

    if (lane == 0U) {
        float maximum = selected_values[0];
#pragma unroll
        for (unsigned int index = 1U; index < 10U; ++index) {
            maximum = fmaxf(maximum, selected_values[index]);
        }
        float sum = 0.0f;
#pragma unroll
        for (unsigned int index = 0U; index < 10U; ++index) {
            float probability =
                (float)exp((double)(selected_values[index] - maximum));
            selected_values[index] = probability;
            sum = __fadd_rn(sum, probability);
        }
        if (!isfinite(sum) || sum <= 0.0f) {
            out_vals[output_base] = 0.0f / 0.0f;
            return;
        }
#pragma unroll
        for (unsigned int index = 0U; index < 10U; ++index) {
            out_vals[output_base + (unsigned long long)index] =
                __fdiv_rn(selected_values[index], sum);
            out_idxs[output_base + (unsigned long long)index] =
                selected_indices[index];
        }
    }
}

extern "C" __global__ void lokai_cuda_packed_router_512_top10_warp_softmax_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long rows,
    int check_nonfinite
) {
    if (logits == 0 || out_vals == 0 || out_idxs == 0 || nonfinite_count == 0 ||
        (unsigned long long)blockIdx.x >= rows || blockDim.x != 32U) {
        return;
    }

    const unsigned int lane = threadIdx.x;
    const unsigned long long row = (unsigned long long)blockIdx.x;
    const unsigned long long input_base = row * 512ULL;
    const unsigned long long output_base = row * 10ULL;
    float values[16];
    unsigned int nonfinite = 0U;
    float maximum = -3.4028234663852886e38f;
#pragma unroll
    for (unsigned int index = 0U; index < 16U; ++index) {
        float value = logits[input_base + (unsigned long long)lane +
                             (unsigned long long)index * 32ULL];
        values[index] = value;
        maximum = fmaxf(maximum, value);
        nonfinite += (unsigned int)!isfinite(value);
    }
    if (check_nonfinite != 0) {
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            nonfinite += __shfl_xor_sync(0xFFFFFFFFU, nonfinite, offset, 32);
        }
        if (lane == 0U && nonfinite != 0U) {
            atomicAdd(nonfinite_count, (unsigned long long)nonfinite);
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        maximum = fmaxf(
            maximum,
            __shfl_xor_sync(0xFFFFFFFFU, maximum, offset, 32)
        );
    }

    float sum = 0.0f;
#pragma unroll
    for (unsigned int index = 0U; index < 16U; ++index) {
        values[index] = expf(values[index] - maximum);
        sum += values[index];
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset, 32);
    }
    float reciprocal = __fdividef(1.0f, sum);
#pragma unroll
    for (unsigned int index = 0U; index < 16U; ++index) {
        values[index] *= reciprocal;
        if (isnan(values[index])) values[index] = -3.4028234663852886e38f;
    }

    float selected = 0.0f;
    float selected_sum = 0.0f;
#pragma unroll
    for (unsigned int rank = 0U; rank < 10U; ++rank) {
        float best = values[0];
        unsigned int expert = lane;
#pragma unroll
        for (unsigned int index = 1U; index < 16U; ++index) {
            float candidate = values[index];
            unsigned int candidate_expert = lane + index * 32U;
            if (candidate > best ||
                (candidate == best && candidate_expert < expert)) {
                best = candidate;
                expert = candidate_expert;
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            float other = __shfl_xor_sync(0xFFFFFFFFU, best, offset, 32);
            unsigned int other_expert =
                __shfl_xor_sync(0xFFFFFFFFU, expert, offset, 32);
            if (other > best || (other == best && other_expert < expert)) {
                best = other;
                expert = other_expert;
            }
        }
        if ((expert & 31U) == lane) {
            values[expert >> 5U] = -3.4028234663852886e38f;
            out_idxs[output_base + (unsigned long long)rank] = (long long)expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        selected_sum +=
            __shfl_xor_sync(0xFFFFFFFFU, selected_sum, offset, 32);
    }
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 10U) {
        out_vals[output_base + (unsigned long long)lane] =
            __fdividef(selected, selected_sum);
    }
}

extern "C" __global__ void lokai_cuda_packed_router_512_top10_warp_softmax_zero_fused_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long rows,
    int check_nonfinite
) {
    if (logits == 0 || out_vals == 0 || out_idxs == 0 || nonfinite_count == 0 ||
        (unsigned long long)blockIdx.x >= rows || blockDim.x != 32U) {
        return;
    }

    const unsigned int lane = threadIdx.x;
    if (lane == 0U) nonfinite_count[0] = 0ULL;
    __syncwarp();
    const unsigned long long row = (unsigned long long)blockIdx.x;
    const unsigned long long input_base = row * 512ULL;
    const unsigned long long output_base = row * 10ULL;
    float values[16];
    unsigned int nonfinite = 0U;
    float maximum = -3.4028234663852886e38f;
#pragma unroll
    for (unsigned int index = 0U; index < 16U; ++index) {
        float value = logits[input_base + (unsigned long long)lane +
                             (unsigned long long)index * 32ULL];
        values[index] = value;
        maximum = fmaxf(maximum, value);
        nonfinite += (unsigned int)!isfinite(value);
    }
    if (check_nonfinite != 0) {
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            nonfinite += __shfl_xor_sync(0xFFFFFFFFU, nonfinite, offset, 32);
        }
        if (lane == 0U && nonfinite != 0U) {
            atomicAdd(nonfinite_count, (unsigned long long)nonfinite);
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        maximum = fmaxf(
            maximum,
            __shfl_xor_sync(0xFFFFFFFFU, maximum, offset, 32)
        );
    }

    float sum = 0.0f;
#pragma unroll
    for (unsigned int index = 0U; index < 16U; ++index) {
        values[index] = expf(values[index] - maximum);
        sum += values[index];
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset, 32);
    }
    float reciprocal = __fdividef(1.0f, sum);
#pragma unroll
    for (unsigned int index = 0U; index < 16U; ++index) {
        values[index] *= reciprocal;
        if (isnan(values[index])) values[index] = -3.4028234663852886e38f;
    }

    float selected = 0.0f;
    float selected_sum = 0.0f;
#pragma unroll
    for (unsigned int rank = 0U; rank < 10U; ++rank) {
        float best = values[0];
        unsigned int expert = lane;
#pragma unroll
        for (unsigned int index = 1U; index < 16U; ++index) {
            float candidate = values[index];
            unsigned int candidate_expert = lane + index * 32U;
            if (candidate > best ||
                (candidate == best && candidate_expert < expert)) {
                best = candidate;
                expert = candidate_expert;
            }
        }
#pragma unroll
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            float other = __shfl_xor_sync(0xFFFFFFFFU, best, offset, 32);
            unsigned int other_expert =
                __shfl_xor_sync(0xFFFFFFFFU, expert, offset, 32);
            if (other > best || (other == best && other_expert < expert)) {
                best = other;
                expert = other_expert;
            }
        }
        if ((expert & 31U) == lane) {
            values[expert >> 5U] = -3.4028234663852886e38f;
            out_idxs[output_base + (unsigned long long)rank] = (long long)expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        selected_sum +=
            __shfl_xor_sync(0xFFFFFFFFU, selected_sum, offset, 32);
    }
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 10U) {
        out_vals[output_base + (unsigned long long)lane] =
            __fdividef(selected, selected_sum);
    }
}

extern "C" __global__ void lokai_cuda_packed_normalize_selected_topk_f32(
    float* __restrict__ values,
    unsigned long long rows,
    unsigned long long top_k
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (values == 0 || row >= rows || top_k == 0ULL || top_k > 256ULL || threadIdx.x != 0U) {
        return;
    }

    unsigned long long base = row * top_k;
    float maximum = values[base];
    for (unsigned long long index = 1ULL; index < top_k; ++index) {
        maximum = fmaxf(maximum, values[base + index]);
    }
    float sum = 0.0f;
    for (unsigned long long index = 0ULL; index < top_k; ++index) {
        float probability = (float)exp((double)(values[base + index] - maximum));
        values[base + index] = probability;
        sum = __fadd_rn(sum, probability);
    }
    if (!isfinite(sum) || sum <= 0.0f) {
        values[base] = 0.0f / 0.0f;
        return;
    }
    for (unsigned long long index = 0ULL; index < top_k; ++index) {
        values[base + index] = __fdiv_rn(values[base + index], sum);
    }
}
