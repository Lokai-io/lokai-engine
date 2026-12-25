// Integer conversion fixes the rounding contract independently of NVRTC math mode.
extern "C" __global__ void lokai_kv_pack_bf16(
    const unsigned int* source, unsigned short* target, unsigned long long count) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned int bits = source[i];
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        target[i] = (unsigned short)((bits >> 16) | 0x0040U);
    } else {
        target[i] = (unsigned short)((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    }
}

extern "C" __global__ void lokai_kv_unpack_bf16(
    const unsigned short* source, unsigned int* target, unsigned long long count) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) target[i] = (unsigned int)source[i] << 16;
}
