// Adjacent rows reuse activation loads/sums, retaining each original row's
// block accumulation and warp reduction. No new activation quantization.
extern "C" __global__ void lokai_cuda_packed_q4_k_q8_paired_output_pb1_f32(
    const unsigned char* packed_weight, const signed char* q8,
    const float* q8_scales, float* output, unsigned long long batch,
    unsigned long long output_rows, unsigned long long input_cols,
    float alpha, float beta, unsigned int format_id
) {
    if (!packed_weight || !q8 || !q8_scales || !output || batch != 1ULL ||
        output_rows != 2560ULL || input_cols != 6144ULL || format_id != 4U ||
        blockDim.x != 128U || blockDim.y != 1U || blockDim.z != 1U ||
        blockIdx.y != 0U || blockIdx.z != 0U) return;
    const unsigned int row = blockIdx.x * 8U + (threadIdx.x >> 5U) * 2U;
    if (row + 1U >= 2560U) return;
    float first, second;
    lokai_cuda_packed_q4_k_q8_1_row_dot_pair(packed_weight,
        packed_weight + 24ULL * 144ULL, q8, q8_scales, row, 6144ULL,
        &first, &second);
    if ((threadIdx.x & 31U) == 0U) {
        float a = alpha * first, b = alpha * second;
        if (beta != 0.0f) { a += beta * output[row]; b += beta * output[row + 1U]; }
        output[row] = a;
        output[row + 1U] = b;
    }
}
