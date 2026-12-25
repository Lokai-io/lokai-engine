// Q8 activation preparation with exact packed eight-value subtotals.
// Values and scales preserve the standard row-major Q8 layout for every batch.
// Each trailing u32 stores the two signed four-value sums consumed by one MMVQ lane.

extern "C" __global__ void lokai_probe_q8_1_quantize_f32_compact_partial_sums(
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

    int partial = quantized;
    partial += __shfl_down_sync(0xFFFFFFFFU, partial, 2U);
    partial += __shfl_down_sync(0xFFFFFFFFU, partial, 1U);
    int upper = __shfl_sync(0xFFFFFFFFU, partial, (lane & 15U) + 16U);
    if (lane < 16U && (lane & 3U) == 0U) {
        unsigned int low_bits = (unsigned int)(unsigned short)(short)partial;
        unsigned int high_bits = (unsigned int)(unsigned short)(short)upper;
        unsigned int* packed_sums =
            (unsigned int*)(q8_scales + group_count);
        packed_sums[group * 4ULL + (unsigned long long)(lane >> 2U)] =
            low_bits | (high_bits << 16U);
    }
}
