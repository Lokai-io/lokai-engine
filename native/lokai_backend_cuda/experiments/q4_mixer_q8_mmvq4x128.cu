// Mixer-only wrapper for the qualified 128-thread MMVQ body. Keeping a
// distinct symbol prevents the 248k-row output head from inheriting the
// one-output-row-per-block launch geometry used by model-body projections.

extern "C" __global__ void lokai_probe_q4_k_q8_mmvq4x128_row_f32(
    const signed char* q8, const float* q8_scales,
    const unsigned char* payload, float* out, unsigned long long batch,
    unsigned long long rows, unsigned long long cols, float alpha, float beta
) {
    lokai_probe_q4_q8_mmvq4x128_row<false, false>(
        q8, q8_scales, payload, 0, 0, out, batch, rows, cols, alpha, beta, 0.0f
    );
}
