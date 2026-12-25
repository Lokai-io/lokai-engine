extern "C" __global__ void lokai_validate_device_f32(
    const float* values, unsigned long long count, unsigned int* block_flags) {
    unsigned int bad = 0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (unsigned long long)gridDim.x * blockDim.x) {
        bad |= !isfinite(values[i]);
    }
    const unsigned int warp_bad = __any_sync(0xffffffffU, bad != 0);
    __shared__ unsigned int flags[8];
    if ((threadIdx.x & 31U) == 0U) flags[threadIdx.x >> 5U] = warp_bad;
    __syncthreads();
    if (threadIdx.x == 0U) {
        unsigned int result = 0;
        for (unsigned int w = 0; w < 8U; ++w) result |= flags[w];
        block_flags[blockIdx.x] = result;
    }
}
