// Standalone Q4_K/Q6_K projection module. Keep each row's accumulation and
// reduction order aligned with the historical embedded CUDA source.
// Runtime receipts bind the exact source bytes before this module may pass parity.

__device__ __forceinline__ float lokai_f16_to_f32(unsigned short h) {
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

__device__ __forceinline__ void lokai_write_axpby(
    float* __restrict__ out,
    unsigned long long idx,
    float alpha,
    float value,
    float beta
);
__device__ __forceinline__ int lokai_dp4a_s32(
    int left,
    int right,
    int accumulator
);
__device__ __forceinline__ void lokai_mlf_q4_k_group_factors(
    const unsigned char* __restrict__ scales,
    unsigned int group,
    unsigned int* scale,
    unsigned int* minimum
);

extern "C" __global__ void lokai_mlf_q8_1_quantize_f32(
    const float* __restrict__ x,
    signed char* __restrict__ q8,
    float* __restrict__ q8_scales,
    unsigned long long batch,
    unsigned long long cols
) {
    if (x == 0 || q8 == 0 || q8_scales == 0 || batch == 0ULL || cols == 0ULL ||
        (cols & 31ULL) != 0ULL || blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long group =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long groups_per_row = cols >> 5U;
    unsigned long long group_count = batch * groups_per_row;
    if (group >= group_count) {
        return;
    }
    unsigned long long index = group * 32ULL + (unsigned long long)lane;
    float value = x[index];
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

extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_f32(
    const signed char* __restrict__ q8,
    const float* __restrict__ q8_scales,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta
) {
    if (q8 == 0 || q8_scales == 0 || payload == 0 || out == 0 || batch == 0ULL ||
        rows == 0ULL || cols == 0ULL || (cols & 255ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= rows || batch_row >= batch) {
        return;
    }

    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    unsigned long long activation_row_base = batch_row * cols;
    unsigned long long activation_scale_row_base = batch_row * (cols >> 5U);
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
            d = lokai_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8U)
            );
            dmin = lokai_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8U)
            );
            lokai_mlf_q4_k_group_factors(
                payload + base + 4ULL, group0, &scale0, &minimum0
            );
            lokai_mlf_q4_k_group_factors(
                payload + base + 4ULL, group1, &scale1, &minimum1
            );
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
        unsigned long long activation_block_base =
            activation_row_base + (block << 8U);
        int activation0 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group1 * 32ULL + position
        );
        int dot0 = lokai_dp4a_s32(q4_low, activation0, 0);
        int dot1 = lokai_dp4a_s32(q4_high, activation1, 0);
        int sum0 = lokai_dp4a_s32(0x01010101, activation0, 0);
        int sum1 = lokai_dp4a_s32(0x01010101, activation1, 0);
        float activation_scale0 = q8_scales[
            activation_scale_row_base + block * 8ULL + (unsigned long long)group0
        ];
        float activation_scale1 = q8_scales[
            activation_scale_row_base + block * 8ULL + (unsigned long long)group1
        ];
        acc += activation_scale0 *
            (d * (float)scale0 * (float)dot0 - dmin * (float)minimum0 * (float)sum0);
        acc += activation_scale1 *
            (d * (float)scale1 * (float)dot1 - dmin * (float)minimum1 * (float)sum1);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        lokai_write_axpby(out, batch_row * rows + row, alpha, acc, beta);
    }
}

// PB1 Q4 down projection with the external residual committed by the same
// warp that publishes the projection. The dot-product and reduction order are
// intentionally identical to the qualified projection above.
extern "C" __global__ void lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32(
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
        batch == 0ULL || rows == 0ULL || cols == 0ULL || (cols & 255ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= rows || batch_row >= batch) {
        return;
    }

    unsigned int pair = lane >> 3U;
    unsigned int segment = lane & 7U;
    unsigned int group0 = pair << 1U;
    unsigned int group1 = group0 + 1U;
    unsigned int position = segment << 2U;
    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    unsigned long long activation_row_base = batch_row * cols;
    unsigned long long activation_scale_row_base = batch_row * (cols >> 5U);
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
            d = lokai_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8U)
            );
            dmin = lokai_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8U)
            );
            lokai_mlf_q4_k_group_factors(
                payload + base + 4ULL, group0, &scale0, &minimum0
            );
            lokai_mlf_q4_k_group_factors(
                payload + base + 4ULL, group1, &scale1, &minimum1
            );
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
        unsigned long long activation_block_base = activation_row_base + (block << 8U);
        int activation0 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group0 * 32ULL + position
        );
        int activation1 = *(const int*)(
            q8 + activation_block_base + (unsigned long long)group1 * 32ULL + position
        );
        int dot0 = lokai_dp4a_s32(q4_low, activation0, 0);
        int dot1 = lokai_dp4a_s32(q4_high, activation1, 0);
        int sum0 = lokai_dp4a_s32(0x01010101, activation0, 0);
        int sum1 = lokai_dp4a_s32(0x01010101, activation1, 0);
        float activation_scale0 = q8_scales[
            activation_scale_row_base + block * 8ULL + (unsigned long long)group0
        ];
        float activation_scale1 = q8_scales[
            activation_scale_row_base + block * 8ULL + (unsigned long long)group1
        ];
        acc += activation_scale0 *
            (d * (float)scale0 * (float)dot0 - dmin * (float)minimum0 * (float)sum0);
        acc += activation_scale1 *
            (d * (float)scale1 * (float)dot1 - dmin * (float)minimum1 * (float)sum1);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        unsigned long long index = batch_row * rows + row;
        float projected = alpha * acc;
        out[index] = residual[index] + residual_scale * projected;
    }
}

__device__ __forceinline__ void lokai_write_axpby(
    float* __restrict__ out,
    unsigned long long idx,
    float alpha,
    float value,
    float beta
) {
    float result = alpha * value;
    if (beta != 0.0f) {
        result += beta * out[idx];
    }
    out[idx] = result;
}

__device__ __forceinline__ int lokai_dp4a_s32(
    int left,
    int right,
    int accumulator
) {
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(result)
        : "r"(left), "r"(right), "r"(accumulator));
    return result;
}

__device__ __forceinline__ void lokai_mlf_q4_k_group_factors(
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

__device__ __forceinline__ float lokai_mlf_q4_k_value(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int inblock
) {
    float d = lokai_f16_to_f32((unsigned short)payload[base] | ((unsigned short)payload[base + 1ULL] << 8));
    float dmin = lokai_f16_to_f32((unsigned short)payload[base + 2ULL] | ((unsigned short)payload[base + 3ULL] << 8));
    const unsigned char* scales = payload + base + 4ULL;
    const unsigned char* qs = payload + base + 16ULL;
    unsigned int group = inblock >> 5;
    unsigned int lane = inblock & 31U;
    unsigned int sc;
    unsigned int mn;
    if (group < 4U) {
        sc = (unsigned int)(scales[group] & 0x3FU);
        mn = (unsigned int)(scales[4U + group] & 0x3FU);
    } else {
        unsigned int i = group - 4U;
        unsigned int md = (unsigned int)scales[8U + i];
        sc = (md & 0x0FU) | (((unsigned int)scales[i] >> 2) & 0x30U);
        mn = (md >> 4) | (((unsigned int)scales[4U + i] >> 2) & 0x30U);
    }
    unsigned char qbyte = qs[(group >> 1) * 32U + lane];
    unsigned int q = ((group & 1U) == 0U) ? (unsigned int)(qbyte & 0x0FU) : (unsigned int)(qbyte >> 4);
    return d * (float)sc * (float)q - dmin * (float)mn;
}

__device__ __forceinline__ float lokai_mlf_q6_k_value(
    const unsigned char* __restrict__ payload,
    unsigned long long base,
    unsigned int inblock
) {
    const unsigned char* ql = payload + base;
    const unsigned char* qh = payload + base + 128ULL;
    const unsigned char* scales = payload + base + 192ULL;
    float d = lokai_f16_to_f32((unsigned short)payload[base + 208ULL] | ((unsigned short)payload[base + 209ULL] << 8));
    unsigned int group = inblock >> 5;
    unsigned int lane = inblock & 31U;
    unsigned int chunk = group >> 2;
    unsigned int pair = group & 3U;
    unsigned int ql_shift = (pair >= 2U) ? 4U : 0U;
    unsigned int ql_idx = chunk * 64U + (pair & 1U) * 32U + lane;
    unsigned int qh_idx = chunk * 32U + lane;
    unsigned int ql_val = ((unsigned int)ql[ql_idx] >> ql_shift) & 0x0FU;
    unsigned int qh_val = ((unsigned int)qh[qh_idx] >> (pair * 2U)) & 0x03U;
    int q = (int)(ql_val | (qh_val << 4)) - 32;
    int scale_i = (int)((signed char)scales[group * 2U + (lane >> 4)]);
    return (float)q * ((float)scale_i * d);
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta
) {
    extern __shared__ float scratch[];
    unsigned long long out_col = (unsigned long long)blockIdx.x;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (out_col >= rows || batch_row >= batch || cols == 0ULL) {
        return;
    }
    float acc = 0.0f;
    unsigned long long weight_row_base = out_col * cols;
    unsigned long long x_row_base = batch_row * cols;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < cols; k += (unsigned long long)blockDim.x) {
        unsigned long long linear = weight_row_base + k;
        unsigned long long block_id = linear >> 8;
        unsigned int inblock = (unsigned int)(linear & 255ULL);
        float w = lokai_mlf_q4_k_value(payload, block_id * 144ULL, inblock);
        acc += x[x_row_base + k] * w;
    }
    scratch[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        unsigned long long idx = batch_row * rows + out_col;
        lokai_write_axpby(out, idx, alpha, scratch[0], beta);
    }
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_multi_warp_row_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta
) {
    extern __shared__ float warp_sums[];
    if (x == 0 || payload == 0 || out == 0 || batch == 0ULL || rows == 0ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL || blockDim.x < 64U ||
        blockDim.x > 256U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    const unsigned int warps_per_row = blockDim.x >> 5;
    unsigned long long row = (unsigned long long)blockIdx.x;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= rows || batch_row >= batch) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    unsigned long long x_row_base = batch_row * cols;
    float acc = 0.0f;
    for (
        unsigned long long block = (unsigned long long)warp;
        block < blocks_per_row;
        block += (unsigned long long)warps_per_row
    ) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        if (lane == 0U) {
            d = lokai_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8)
            );
            dmin = lokai_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8)
            );
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, 0);

        unsigned int scale_byte =
            lane < 12U ? (unsigned int)payload[base + 4ULL + lane] : 0U;
        unsigned long long x_block_base = x_row_base + (block << 8);
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned int group0 = pair << 1;
            unsigned int group1 = group0 + 1U;
            unsigned int qbyte = (unsigned int)payload[
                base + 16ULL + (unsigned long long)pair * 32ULL + lane
            ];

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
            acc += x[x_block_base + (unsigned long long)group0 * 32ULL + lane] * w0;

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
            acc += x[x_block_base + (unsigned long long)group1 * 32ULL + lane] * w1;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        warp_sums[warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float total = 0.0f;
#pragma unroll
        for (unsigned int i = 0U; i < warps_per_row; ++i) {
            total += warp_sums[i];
        }
        lokai_write_axpby(out, batch_row * rows + row, alpha, total, beta);
    }
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_warp_row_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta
) {
    if (x == 0 || payload == 0 || out == 0 || batch == 0ULL || rows == 0ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= rows || batch_row >= batch) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    unsigned long long x_row_base = batch_row * cols;
    float acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        if (lane == 0U) {
            d = lokai_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8)
            );
            dmin = lokai_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8)
            );
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, 0);

        unsigned int scale_byte = lane < 12U ? (unsigned int)payload[base + 4ULL + lane] : 0U;
        unsigned long long x_block_base = x_row_base + (block << 8);
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned int group0 = pair << 1;
            unsigned int group1 = group0 + 1U;
            unsigned int qbyte = (unsigned int)payload[
                base + 16ULL + (unsigned long long)pair * 32ULL + lane
            ];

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
            acc += x[x_block_base + (unsigned long long)group0 * 32ULL + lane] * w0;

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
            acc += x[x_block_base + (unsigned long long)group1 * 32ULL + lane] * w1;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        lokai_write_axpby(out, batch_row * rows + row, alpha, acc, beta);
    }
}

extern "C" __global__ void lokai_mlf_q4_k_gate_up_silu_direct_warp_row_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ gate_payload,
    const unsigned char* __restrict__ up_payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols
) {
    if (x == 0 || gate_payload == 0 || up_payload == 0 || out == 0 || batch == 0ULL ||
        rows == 0ULL || cols == 0ULL || (cols & 255ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (row >= rows || batch_row >= batch) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8U;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    unsigned long long x_row_base = batch_row * cols;
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float gate_d = 0.0f;
        float gate_dmin = 0.0f;
        float up_d = 0.0f;
        float up_dmin = 0.0f;
        if (lane == 0U) {
            gate_d = lokai_f16_to_f32(
                (unsigned short)gate_payload[base] |
                ((unsigned short)gate_payload[base + 1ULL] << 8U)
            );
            gate_dmin = lokai_f16_to_f32(
                (unsigned short)gate_payload[base + 2ULL] |
                ((unsigned short)gate_payload[base + 3ULL] << 8U)
            );
            up_d = lokai_f16_to_f32(
                (unsigned short)up_payload[base] |
                ((unsigned short)up_payload[base + 1ULL] << 8U)
            );
            up_dmin = lokai_f16_to_f32(
                (unsigned short)up_payload[base + 2ULL] |
                ((unsigned short)up_payload[base + 3ULL] << 8U)
            );
        }
        gate_d = __shfl_sync(0xFFFFFFFFU, gate_d, 0);
        gate_dmin = __shfl_sync(0xFFFFFFFFU, gate_dmin, 0);
        up_d = __shfl_sync(0xFFFFFFFFU, up_d, 0);
        up_dmin = __shfl_sync(0xFFFFFFFFU, up_dmin, 0);

        unsigned int gate_scale_byte =
            lane < 12U ? (unsigned int)gate_payload[base + 4ULL + lane] : 0U;
        unsigned int up_scale_byte =
            lane < 12U ? (unsigned int)up_payload[base + 4ULL + lane] : 0U;
        unsigned long long x_block_base = x_row_base + (block << 8U);
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned int group0 = pair << 1U;
            unsigned int group1 = group0 + 1U;
            unsigned int gate_qbyte = (unsigned int)gate_payload[
                base + 16ULL + (unsigned long long)pair * 32ULL + lane
            ];
            unsigned int up_qbyte = (unsigned int)up_payload[
                base + 16ULL + (unsigned long long)pair * 32ULL + lane
            ];
            float x0 = x[x_block_base + (unsigned long long)group0 * 32ULL + lane];
            float x1 = x[x_block_base + (unsigned long long)group1 * 32ULL + lane];

            unsigned int gate_sc0;
            unsigned int gate_mn0;
            unsigned int up_sc0;
            unsigned int up_mn0;
            if (group0 < 4U) {
                gate_sc0 = __shfl_sync(0xFFFFFFFFU, gate_scale_byte, group0) & 0x3FU;
                gate_mn0 = __shfl_sync(0xFFFFFFFFU, gate_scale_byte, 4U + group0) & 0x3FU;
                up_sc0 = __shfl_sync(0xFFFFFFFFU, up_scale_byte, group0) & 0x3FU;
                up_mn0 = __shfl_sync(0xFFFFFFFFU, up_scale_byte, 4U + group0) & 0x3FU;
            } else {
                unsigned int i = group0 - 4U;
                unsigned int gate_md = __shfl_sync(0xFFFFFFFFU, gate_scale_byte, 8U + i);
                unsigned int up_md = __shfl_sync(0xFFFFFFFFU, up_scale_byte, 8U + i);
                gate_sc0 = (gate_md & 0x0FU) |
                    ((__shfl_sync(0xFFFFFFFFU, gate_scale_byte, i) >> 2U) & 0x30U);
                gate_mn0 = (gate_md >> 4U) |
                    ((__shfl_sync(0xFFFFFFFFU, gate_scale_byte, 4U + i) >> 2U) & 0x30U);
                up_sc0 = (up_md & 0x0FU) |
                    ((__shfl_sync(0xFFFFFFFFU, up_scale_byte, i) >> 2U) & 0x30U);
                up_mn0 = (up_md >> 4U) |
                    ((__shfl_sync(0xFFFFFFFFU, up_scale_byte, 4U + i) >> 2U) & 0x30U);
            }
            float gate_w0 = gate_d * (float)gate_sc0 * (float)(gate_qbyte & 0x0FU) -
                gate_dmin * (float)gate_mn0;
            float up_w0 = up_d * (float)up_sc0 * (float)(up_qbyte & 0x0FU) -
                up_dmin * (float)up_mn0;
            gate_acc += x0 * gate_w0;
            up_acc += x0 * up_w0;

            unsigned int gate_sc1;
            unsigned int gate_mn1;
            unsigned int up_sc1;
            unsigned int up_mn1;
            if (group1 < 4U) {
                gate_sc1 = __shfl_sync(0xFFFFFFFFU, gate_scale_byte, group1) & 0x3FU;
                gate_mn1 = __shfl_sync(0xFFFFFFFFU, gate_scale_byte, 4U + group1) & 0x3FU;
                up_sc1 = __shfl_sync(0xFFFFFFFFU, up_scale_byte, group1) & 0x3FU;
                up_mn1 = __shfl_sync(0xFFFFFFFFU, up_scale_byte, 4U + group1) & 0x3FU;
            } else {
                unsigned int i = group1 - 4U;
                unsigned int gate_md = __shfl_sync(0xFFFFFFFFU, gate_scale_byte, 8U + i);
                unsigned int up_md = __shfl_sync(0xFFFFFFFFU, up_scale_byte, 8U + i);
                gate_sc1 = (gate_md & 0x0FU) |
                    ((__shfl_sync(0xFFFFFFFFU, gate_scale_byte, i) >> 2U) & 0x30U);
                gate_mn1 = (gate_md >> 4U) |
                    ((__shfl_sync(0xFFFFFFFFU, gate_scale_byte, 4U + i) >> 2U) & 0x30U);
                up_sc1 = (up_md & 0x0FU) |
                    ((__shfl_sync(0xFFFFFFFFU, up_scale_byte, i) >> 2U) & 0x30U);
                up_mn1 = (up_md >> 4U) |
                    ((__shfl_sync(0xFFFFFFFFU, up_scale_byte, 4U + i) >> 2U) & 0x30U);
            }
            float gate_w1 = gate_d * (float)gate_sc1 * (float)(gate_qbyte >> 4U) -
                gate_dmin * (float)gate_mn1;
            float up_w1 = up_d * (float)up_sc1 * (float)(up_qbyte >> 4U) -
                up_dmin * (float)up_mn1;
            gate_acc += x1 * gate_w1;
            up_acc += x1 * up_w1;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        gate_acc += __shfl_down_sync(0xFFFFFFFFU, gate_acc, offset);
        up_acc += __shfl_down_sync(0xFFFFFFFFU, up_acc, offset);
    }
    if (lane == 0U) {
        float sigmoid = 1.0f / (1.0f + expf(-gate_acc));
        out[batch_row * rows + row] = (gate_acc * sigmoid) * up_acc;
    }
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_grouped_flat_warp_row_fixed4_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload0,
    const unsigned char* __restrict__ payload1,
    const unsigned char* __restrict__ payload2,
    const unsigned char* __restrict__ payload3,
    unsigned long long output_offset0,
    unsigned long long output_offset1,
    unsigned long long output_offset2,
    unsigned long long output_offset3,
    unsigned long long output_rows0,
    unsigned long long output_rows1,
    unsigned long long output_rows2,
    unsigned long long output_rows3,
    float* __restrict__ out,
    unsigned long long spec_count,
    unsigned long long batch,
    unsigned long long max_rows,
    unsigned long long cols,
    float alpha,
    float beta
) {
    if (x == 0 || out == 0 || batch != 1ULL || max_rows == 0ULL || cols == 0ULL ||
        spec_count < 2ULL || spec_count > 4ULL || (cols & 255ULL) != 0ULL ||
        blockDim.x < 32U || (blockDim.x & 31U) != 0U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long joined_row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long prefix1 = output_rows0;
    unsigned long long prefix2 = prefix1 + (spec_count > 1ULL ? output_rows1 : 0ULL);
    unsigned long long prefix3 = prefix2 + (spec_count > 2ULL ? output_rows2 : 0ULL);
    unsigned long long total = prefix3 + (spec_count > 3ULL ? output_rows3 : 0ULL);
    if (joined_row >= total || total != max_rows) {
        return;
    }

    const unsigned char* payload;
    unsigned long long output_offset;
    unsigned long long row;
    if (joined_row < prefix1) {
        payload = payload0;
        output_offset = output_offset0;
        row = joined_row;
    } else if (joined_row < prefix2) {
        payload = payload1;
        output_offset = output_offset1;
        row = joined_row - prefix1;
    } else if (joined_row < prefix3) {
        payload = payload2;
        output_offset = output_offset2;
        row = joined_row - prefix2;
    } else {
        payload = payload3;
        output_offset = output_offset3;
        row = joined_row - prefix3;
    }
    if (payload == 0) {
        return;
    }

    unsigned long long blocks_per_row = cols >> 8;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    unsigned long long x_row_base = 0ULL;
    float acc = 0.0f;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        if (lane == 0U) {
            d = lokai_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8)
            );
            dmin = lokai_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8)
            );
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, 0);

        unsigned int scale_byte =
            lane < 12U ? (unsigned int)payload[base + 4ULL + lane] : 0U;
        unsigned long long x_block_base = x_row_base + (block << 8);
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned int group0 = pair << 1;
            unsigned int group1 = group0 + 1U;
            unsigned int qbyte = (unsigned int)payload[
                base + 16ULL + (unsigned long long)pair * 32ULL + lane
            ];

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
            acc += x[x_block_base + (unsigned long long)group0 * 32ULL + lane] * w0;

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
            acc += x[x_block_base + (unsigned long long)group1 * 32ULL + lane] * w1;
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0U) {
        unsigned long long out_index = output_offset + row;
        lokai_write_axpby(out, out_index, alpha, acc, beta);
    }
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_batch_warp_tile8_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta,
    unsigned int batch_tile
) {
    if (x == 0 || payload == 0 || out == 0 || batch == 0ULL || rows == 0ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL || (blockDim.x & 31U) != 0U ||
        batch_tile < 5U || batch_tile > 8U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_base =
        (unsigned long long)blockIdx.y * (unsigned long long)batch_tile;
    if (row >= rows || batch_base >= batch) {
        return;
    }

    unsigned int active_tiles = (unsigned int)(batch - batch_base);
    if (active_tiles > batch_tile) {
        active_tiles = batch_tile;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    unsigned long long blocks_per_row = cols >> 8;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        if (lane == 0U) {
            d = lokai_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8)
            );
            dmin = lokai_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8)
            );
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
                base + 16ULL + (unsigned long long)pair * 32ULL + lane
            ];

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
            for (unsigned int tile = 0U; tile < 8U; ++tile) {
                if (tile < active_tiles) {
                    unsigned long long x_base =
                        (batch_base + (unsigned long long)tile) * cols + x_block_offset;
                    acc[tile] += x[x_base + (unsigned long long)group0 * 32ULL + lane] * w0;
                    acc[tile] += x[x_base + (unsigned long long)group1 * 32ULL + lane] * w1;
                }
            }
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 8U; ++tile) {
            acc[tile] += __shfl_down_sync(0xFFFFFFFFU, acc[tile], offset);
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 8U; ++tile) {
            if (tile < active_tiles) {
                lokai_write_axpby(
                    out,
                    (batch_base + (unsigned long long)tile) * rows + row,
                    alpha,
                    acc[tile],
                    beta
                );
            }
        }
    }
}

// Strict candidate for physical Q4 waves of two through four rows. Keeping a
// distinct symbol prevents the tile-eight kernel's accumulator footprint from
// defining the smaller remainder path before the candidate is promoted.
extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_batch_warp_tile4_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta,
    unsigned int batch_tile
) {
    if (x == 0 || payload == 0 || out == 0 || batch == 0ULL || rows == 0ULL ||
        cols == 0ULL || (cols & 255ULL) != 0ULL || (blockDim.x & 31U) != 0U ||
        batch_tile < 2U || batch_tile > 4U) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int warps_per_block = blockDim.x >> 5;
    unsigned long long row =
        (unsigned long long)blockIdx.x * (unsigned long long)warps_per_block +
        (unsigned long long)warp;
    unsigned long long batch_base =
        (unsigned long long)blockIdx.y * (unsigned long long)batch_tile;
    if (row >= rows || batch_base >= batch) {
        return;
    }

    unsigned int active_tiles = (unsigned int)(batch - batch_base);
    if (active_tiles > batch_tile) {
        active_tiles = batch_tile;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    unsigned long long blocks_per_row = cols >> 8;
    unsigned long long payload_row_base = row * blocks_per_row * 144ULL;
    for (unsigned long long block = 0ULL; block < blocks_per_row; ++block) {
        unsigned long long base = payload_row_base + block * 144ULL;
        float d = 0.0f;
        float dmin = 0.0f;
        if (lane == 0U) {
            d = lokai_f16_to_f32(
                (unsigned short)payload[base] |
                ((unsigned short)payload[base + 1ULL] << 8)
            );
            dmin = lokai_f16_to_f32(
                (unsigned short)payload[base + 2ULL] |
                ((unsigned short)payload[base + 3ULL] << 8)
            );
        }
        d = __shfl_sync(0xFFFFFFFFU, d, 0);
        dmin = __shfl_sync(0xFFFFFFFFU, dmin, 0);

        unsigned int scale_byte =
            lane < 12U ? (unsigned int)payload[base + 4ULL + lane] : 0U;
        unsigned long long x_block_offset = block << 8;
#pragma unroll
        for (unsigned int pair = 0U; pair < 4U; ++pair) {
            unsigned int group0 = pair << 1;
            unsigned int group1 = group0 + 1U;
            unsigned int qbyte = (unsigned int)payload[
                base + 16ULL + (unsigned long long)pair * 32ULL + lane
            ];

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
            float w0 = d * (float)sc0 * (float)(qbyte & 0x0FU) -
                dmin * (float)mn0;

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
            float w1 = d * (float)sc1 * (float)(qbyte >> 4) -
                dmin * (float)mn1;

#pragma unroll
            for (unsigned int tile = 0U; tile < 4U; ++tile) {
                if (tile < active_tiles) {
                    unsigned long long x_base =
                        (batch_base + (unsigned long long)tile) * cols + x_block_offset;
                    acc[tile] +=
                        x[x_base + (unsigned long long)group0 * 32ULL + lane] * w0;
                    acc[tile] +=
                        x[x_base + (unsigned long long)group1 * 32ULL + lane] * w1;
                }
            }
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            acc[tile] += __shfl_down_sync(0xFFFFFFFFU, acc[tile], offset);
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 4U; ++tile) {
            if (tile < active_tiles) {
                lokai_write_axpby(
                    out,
                    (batch_base + (unsigned long long)tile) * rows + row,
                    alpha,
                    acc[tile],
                    beta
                );
            }
        }
    }
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_batch_tile_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta,
    unsigned int batch_tile
) {
    extern __shared__ float scratch[];
    if (batch_tile < 2U || batch_tile > 4U) {
        return;
    }
    unsigned long long out_col = (unsigned long long)blockIdx.x;
    unsigned long long batch_base = (unsigned long long)blockIdx.y * (unsigned long long)batch_tile;
    if (out_col >= rows || batch_base >= batch || cols == 0ULL) {
        return;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    unsigned long long weight_row_base = out_col * cols;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < cols; k += (unsigned long long)blockDim.x) {
        unsigned long long linear = weight_row_base + k;
        unsigned long long block_id = linear >> 8;
        unsigned int inblock = (unsigned int)(linear & 255ULL);
        float w = lokai_mlf_q4_k_value(payload, block_id * 144ULL, inblock);
        acc0 += x[batch_base * cols + k] * w;
        if (batch_tile > 1U && batch_base + 1ULL < batch) {
            acc1 += x[(batch_base + 1ULL) * cols + k] * w;
        }
        if (batch_tile > 2U && batch_base + 2ULL < batch) {
            acc2 += x[(batch_base + 2ULL) * cols + k] * w;
        }
        if (batch_tile > 3U && batch_base + 3ULL < batch) {
            acc3 += x[(batch_base + 3ULL) * cols + k] * w;
        }
    }
    unsigned int tid = threadIdx.x;
    scratch[tid] = acc0;
    scratch[blockDim.x + tid] = acc1;
    scratch[(blockDim.x << 1) + tid] = acc2;
    scratch[3U * blockDim.x + tid] = acc3;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
            scratch[blockDim.x + tid] += scratch[blockDim.x + tid + stride];
            scratch[(blockDim.x << 1) + tid] += scratch[(blockDim.x << 1) + tid + stride];
            scratch[3U * blockDim.x + tid] += scratch[3U * blockDim.x + tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0U) {
        lokai_write_axpby(out, batch_base * rows + out_col, alpha, scratch[0], beta);
        if (batch_tile > 1U && batch_base + 1ULL < batch) {
            lokai_write_axpby(out, (batch_base + 1ULL) * rows + out_col, alpha, scratch[blockDim.x], beta);
        }
        if (batch_tile > 2U && batch_base + 2ULL < batch) {
            lokai_write_axpby(out, (batch_base + 2ULL) * rows + out_col, alpha, scratch[blockDim.x << 1], beta);
        }
        if (batch_tile > 3U && batch_base + 3ULL < batch) {
            lokai_write_axpby(out, (batch_base + 3ULL) * rows + out_col, alpha, scratch[3U * blockDim.x], beta);
        }
    }
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_batch_tile8_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta,
    unsigned int batch_tile
) {
    extern __shared__ float scratch[];
    if (batch_tile < 5U || batch_tile > 8U) {
        return;
    }
    unsigned long long out_col = (unsigned long long)blockIdx.x;
    unsigned long long batch_base = (unsigned long long)blockIdx.y * (unsigned long long)batch_tile;
    if (out_col >= rows || batch_base >= batch || cols == 0ULL) {
        return;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    unsigned long long weight_row_base = out_col * cols;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < cols; k += (unsigned long long)blockDim.x) {
        unsigned long long linear = weight_row_base + k;
        unsigned long long block_id = linear >> 8;
        unsigned int inblock = (unsigned int)(linear & 255ULL);
        float w = lokai_mlf_q4_k_value(payload, block_id * 144ULL, inblock);
#pragma unroll
        for (unsigned int tile = 0U; tile < 8U; ++tile) {
            if (tile < batch_tile && batch_base + (unsigned long long)tile < batch) {
                acc[tile] += x[(batch_base + (unsigned long long)tile) * cols + k] * w;
            }
        }
    }
    unsigned int tid = threadIdx.x;
#pragma unroll
    for (unsigned int tile = 0U; tile < 8U; ++tile) {
        scratch[tile * blockDim.x + tid] = acc[tile];
    }
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
        if (tid < stride) {
#pragma unroll
            for (unsigned int tile = 0U; tile < 8U; ++tile) {
                scratch[tile * blockDim.x + tid] += scratch[tile * blockDim.x + tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0U) {
#pragma unroll
        for (unsigned int tile = 0U; tile < 8U; ++tile) {
            if (tile < batch_tile && batch_base + (unsigned long long)tile < batch) {
                lokai_write_axpby(
                    out,
                    (batch_base + (unsigned long long)tile) * rows + out_col,
                    alpha,
                    scratch[tile * blockDim.x],
                    beta
                );
            }
        }
    }
}

extern "C" __global__ void lokai_mlf_q6_k_flat_row_linear_direct_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta
) {
    extern __shared__ float scratch[];
    unsigned long long out_col = (unsigned long long)blockIdx.x;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (out_col >= rows || batch_row >= batch || cols == 0ULL) {
        return;
    }
    float acc = 0.0f;
    unsigned long long weight_row_base = out_col * cols;
    unsigned long long x_row_base = batch_row * cols;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < cols; k += (unsigned long long)blockDim.x) {
        unsigned long long linear = weight_row_base + k;
        unsigned long long block_id = linear >> 8;
        unsigned int inblock = (unsigned int)(linear & 255ULL);
        float w = lokai_mlf_q6_k_value(payload, block_id * 210ULL, inblock);
        acc += x[x_row_base + k] * w;
    }
    scratch[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        unsigned long long idx = batch_row * rows + out_col;
        lokai_write_axpby(out, idx, alpha, scratch[0], beta);
    }
}

extern "C" __global__ void lokai_mlf_q4_k_flat_linear_direct_tile_rows_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta,
    unsigned int tile_rows
) {
    extern __shared__ float scratch[];
    if (tile_rows == 0U || tile_rows > 4U) {
        return;
    }
    unsigned long long out_base = (unsigned long long)blockIdx.x * (unsigned long long)tile_rows;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (out_base >= rows || batch_row >= batch || cols == 0ULL) {
        return;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    unsigned long long x_row_base = batch_row * cols;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < cols; k += (unsigned long long)blockDim.x) {
        float xv = x[x_row_base + k];
        unsigned long long row0 = out_base;
        if (row0 < rows) {
            unsigned long long linear = row0 * cols + k;
            acc0 += xv * lokai_mlf_q4_k_value(payload, (linear >> 8) * 144ULL, (unsigned int)(linear & 255ULL));
        }
        unsigned long long row1 = out_base + 1ULL;
        if (tile_rows > 1U && row1 < rows) {
            unsigned long long linear = row1 * cols + k;
            acc1 += xv * lokai_mlf_q4_k_value(payload, (linear >> 8) * 144ULL, (unsigned int)(linear & 255ULL));
        }
        unsigned long long row2 = out_base + 2ULL;
        if (tile_rows > 2U && row2 < rows) {
            unsigned long long linear = row2 * cols + k;
            acc2 += xv * lokai_mlf_q4_k_value(payload, (linear >> 8) * 144ULL, (unsigned int)(linear & 255ULL));
        }
        unsigned long long row3 = out_base + 3ULL;
        if (tile_rows > 3U && row3 < rows) {
            unsigned long long linear = row3 * cols + k;
            acc3 += xv * lokai_mlf_q4_k_value(payload, (linear >> 8) * 144ULL, (unsigned int)(linear & 255ULL));
        }
    }
    unsigned int tid = threadIdx.x;
    scratch[tid] = acc0;
    if (tile_rows > 1U) scratch[blockDim.x + tid] = acc1;
    if (tile_rows > 2U) scratch[(blockDim.x << 1) + tid] = acc2;
    if (tile_rows > 3U) scratch[3U * blockDim.x + tid] = acc3;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
            if (tile_rows > 1U) scratch[blockDim.x + tid] += scratch[blockDim.x + tid + stride];
            if (tile_rows > 2U) scratch[(blockDim.x << 1) + tid] += scratch[(blockDim.x << 1) + tid + stride];
            if (tile_rows > 3U) scratch[3U * blockDim.x + tid] += scratch[3U * blockDim.x + tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0U) {
        unsigned long long row0 = out_base;
        if (row0 < rows) lokai_write_axpby(out, batch_row * rows + row0, alpha, scratch[0], beta);
        unsigned long long row1 = out_base + 1ULL;
        if (tile_rows > 1U && row1 < rows) lokai_write_axpby(out, batch_row * rows + row1, alpha, scratch[blockDim.x], beta);
        unsigned long long row2 = out_base + 2ULL;
        if (tile_rows > 2U && row2 < rows) lokai_write_axpby(out, batch_row * rows + row2, alpha, scratch[blockDim.x << 1], beta);
        unsigned long long row3 = out_base + 3ULL;
        if (tile_rows > 3U && row3 < rows) lokai_write_axpby(out, batch_row * rows + row3, alpha, scratch[3U * blockDim.x], beta);
    }
}

extern "C" __global__ void lokai_mlf_q6_k_flat_row_linear_direct_tile_rows_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ payload,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long rows,
    unsigned long long cols,
    float alpha,
    float beta,
    unsigned int tile_rows
) {
    extern __shared__ float scratch[];
    if (tile_rows == 0U || tile_rows > 4U) {
        return;
    }
    unsigned long long out_base = (unsigned long long)blockIdx.x * (unsigned long long)tile_rows;
    unsigned long long batch_row = (unsigned long long)blockIdx.y;
    if (out_base >= rows || batch_row >= batch || cols == 0ULL) {
        return;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    unsigned long long x_row_base = batch_row * cols;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < cols; k += (unsigned long long)blockDim.x) {
        float xv = x[x_row_base + k];
        unsigned long long row0 = out_base;
        if (row0 < rows) {
            unsigned long long linear = row0 * cols + k;
            acc0 += xv * lokai_mlf_q6_k_value(payload, (linear >> 8) * 210ULL, (unsigned int)(linear & 255ULL));
        }
        unsigned long long row1 = out_base + 1ULL;
        if (tile_rows > 1U && row1 < rows) {
            unsigned long long linear = row1 * cols + k;
            acc1 += xv * lokai_mlf_q6_k_value(payload, (linear >> 8) * 210ULL, (unsigned int)(linear & 255ULL));
        }
        unsigned long long row2 = out_base + 2ULL;
        if (tile_rows > 2U && row2 < rows) {
            unsigned long long linear = row2 * cols + k;
            acc2 += xv * lokai_mlf_q6_k_value(payload, (linear >> 8) * 210ULL, (unsigned int)(linear & 255ULL));
        }
        unsigned long long row3 = out_base + 3ULL;
        if (tile_rows > 3U && row3 < rows) {
            unsigned long long linear = row3 * cols + k;
            acc3 += xv * lokai_mlf_q6_k_value(payload, (linear >> 8) * 210ULL, (unsigned int)(linear & 255ULL));
        }
    }
    unsigned int tid = threadIdx.x;
    scratch[tid] = acc0;
    if (tile_rows > 1U) scratch[blockDim.x + tid] = acc1;
    if (tile_rows > 2U) scratch[(blockDim.x << 1) + tid] = acc2;
    if (tile_rows > 3U) scratch[3U * blockDim.x + tid] = acc3;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
            if (tile_rows > 1U) scratch[blockDim.x + tid] += scratch[blockDim.x + tid + stride];
            if (tile_rows > 2U) scratch[(blockDim.x << 1) + tid] += scratch[(blockDim.x << 1) + tid + stride];
            if (tile_rows > 3U) scratch[3U * blockDim.x + tid] += scratch[3U * blockDim.x + tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0U) {
        unsigned long long row0 = out_base;
        if (row0 < rows) lokai_write_axpby(out, batch_row * rows + row0, alpha, scratch[0], beta);
        unsigned long long row1 = out_base + 1ULL;
        if (tile_rows > 1U && row1 < rows) lokai_write_axpby(out, batch_row * rows + row1, alpha, scratch[blockDim.x], beta);
        unsigned long long row2 = out_base + 2ULL;
        if (tile_rows > 2U && row2 < rows) lokai_write_axpby(out, batch_row * rows + row2, alpha, scratch[blockDim.x << 1], beta);
        unsigned long long row3 = out_base + 3ULL;
        if (tile_rows > 3U && row3 < rows) lokai_write_axpby(out, batch_row * rows + row3, alpha, scratch[3U * blockDim.x], beta);
    }
}
