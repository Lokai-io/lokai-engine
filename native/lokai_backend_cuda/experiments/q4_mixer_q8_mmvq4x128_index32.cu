// Mixer wrapper paired exclusively with the guarded 32-bit MMVQ body.
// The exported symbol stays stable while the internal helper remains isolated
// from other experimental source-pack variants.

extern "C" __global__ void lokai_probe_q4_k_q8_mmvq4x128_row_f32(
    const signed char* q8, const float* q8_scales,
    const unsigned char* payload, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha, float beta
) {
    lokai_probe_q4_q8_mmvq4x128_index32_row<false, false>(
        q8, q8_scales, payload, 0, 0, out, batch, rows, cols, alpha, beta, 0.0f
    );
}
