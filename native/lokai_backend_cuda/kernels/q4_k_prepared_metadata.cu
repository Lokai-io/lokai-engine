extern "C" __global__ void lokai_cuda_q4_k_prepared_metadata_output_pb1_f32(
    const unsigned char* packed_weight, const unsigned int* metadata,
    const signed char* q8, const float* q8_scales, float* output
) {
    if (blockDim.x != 128U || blockIdx.y || blockIdx.z) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int row = blockIdx.x * 4U + (threadIdx.x >> 5U);
    if (row >= 2560U) return;
    const unsigned int pair = lane >> 3U, position = (lane & 7U) * 4U;
    const unsigned int group0 = pair * 2U, group1 = group0 + 1U;
    float sum = 0.0f;
    for (unsigned int block = 0; block < 24U; ++block) {
        const unsigned int meta = (row * 24U + block) * 6U;
        const float d = __uint_as_float(metadata[meta]);
        const float dmin = __uint_as_float(metadata[meta + 1U]);
        const unsigned int sm = metadata[meta + 2U + pair];
        const unsigned int scale0 = sm & 255U, minimum0 = (sm >> 8U) & 255U;
        const unsigned int scale1 = (sm >> 16U) & 255U, minimum1 = sm >> 24U;
        const unsigned long long base = ((unsigned long long)row * 24ULL + block) * 144ULL;
        const unsigned int codes = *(const unsigned int*)(packed_weight + base + 16ULL + pair * 32U + position);
        const int activation0 = *(const int*)(q8 + block * 256U + group0 * 32U + position);
        const int activation1 = *(const int*)(q8 + block * 256U + group1 * 32U + position);
        const int dot0 = lokai_packed_dp4a((int)(codes & 0x0f0f0f0fU), activation0, 0);
        const int dot1 = lokai_packed_dp4a((int)((codes >> 4U) & 0x0f0f0f0fU), activation1, 0);
        const int activation_sum0 = lokai_packed_dp4a(0x01010101, activation0, 0);
        const int activation_sum1 = lokai_packed_dp4a(0x01010101, activation1, 0);
        const float activation_scale0 = q8_scales[block * 8U + group0];
        const float activation_scale1 = q8_scales[block * 8U + group1];
        sum += activation_scale0 * (d * (float)scale0 * (float)dot0 - dmin * (float)minimum0 * (float)activation_sum0);
        sum += activation_scale1 * (d * (float)scale1 * (float)dot1 - dmin * (float)minimum1 * (float)activation_sum1);
    }
#pragma unroll
    for (unsigned int offset = 16U; offset; offset >>= 1U) sum += __shfl_down_sync(0xffffffffU, sum, offset);
    if (lane == 0U) output[row] = sum;
}
