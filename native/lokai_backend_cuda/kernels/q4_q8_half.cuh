__device__ __forceinline__ float lokai_probe_q8_half_hw(unsigned short bits) {
    if ((bits & 0x7C00U) == 0x7C00U) return lokai_f16_to_f32(bits);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}
