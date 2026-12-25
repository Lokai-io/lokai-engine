// Source-native shared-down geometry. Keep the generic kernel's lane assignment,
// twenty-term accumulation and warp reduction; specialize only its format and
// dimensions so address arithmetic and decoding branches can be folded away.
extern "C" __global__ void lokai_cuda_packed_q4_0_640_pb1_f32(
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
        output_rows != 2560ULL || input_cols != 640ULL || format_id != 40U ||
        blockDim.x != 128U || blockDim.y != 1U || blockDim.z != 1U ||
        blockIdx.y != 0U || blockIdx.z != 0U) return;
    unsigned int lane = threadIdx.x & 31U;
    unsigned int row = blockIdx.x * 4U + (threadIdx.x >> 5U);
    if (row >= 2560U) return;
    float sum = 0.0f;
#pragma unroll
    for (unsigned int block = 0U; block < 20U; ++block) {
        sum += input[block * 32U + lane] * lokai_packed_classic_value(
            40U, packed_weight, (unsigned long long)row * 20ULL + block, lane);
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

// Two independent 16-lane rows per warp. The two accumulators correspond to
// lanes i and i+16 of the original warp, joined at its first reduction step.
extern "C" __global__ void lokai_cuda_packed_q4_0_640_subwarp_pb1_f32(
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
        output_rows != 2560ULL || input_cols != 640ULL || format_id != 40U ||
        blockDim.x != 128U || blockDim.y != 1U || blockDim.z != 1U ||
        blockIdx.y != 0U || blockIdx.z != 0U) return;
    __shared__ float values[640];
    for (unsigned int i = threadIdx.x; i < 640U; i += 128U) values[i] = input[i];
    __syncthreads();
    const unsigned int lane = threadIdx.x & 15U;
    const unsigned int row = blockIdx.x * 8U + (threadIdx.x >> 4U);
    if (row >= 2560U) return;
    float low = 0.0f, high = 0.0f;
#pragma unroll
    for (unsigned int block = 0; block < 20U; ++block) {
        const unsigned long long base = ((unsigned long long)row * 20ULL + block) * 18ULL;
        const float scale = lokai_packed_f16_to_f32(*(const unsigned short*)(packed_weight + base));
        const unsigned int code = packed_weight[base + 2ULL + lane];
        const float wlow = (float)((int)(code & 15U) - 8) * scale;
        const float whigh = (float)((int)(code >> 4U) - 8) * scale;
        low += values[block * 32U + lane] * wlow;
        high += values[block * 32U + lane + 16U] * whigh;
    }
    float sum = low + high;
#pragma unroll
    for (unsigned int offset = 8U; offset > 0U; offset >>= 1U) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset, 16);
    }
    if (lane == 0U) {
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * output[row];
        output[row] = value;
    }
}
