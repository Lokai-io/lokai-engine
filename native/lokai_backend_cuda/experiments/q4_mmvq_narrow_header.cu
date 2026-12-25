// Q4_K scale/min extraction from the three 16-bit words needed by one pair.
// This retains the exact packed factors while avoiding a 16-byte header load
// in every lane of the MMVQ body.

__device__ __forceinline__ unsigned int lokai_q4_q8_mmvq_narrow_factors(
    const unsigned char* __restrict__ packed_scales,
    unsigned int pair
) {
    const unsigned short* words = (const unsigned short*)packed_scales;
    unsigned int pair_in_half = pair & 1U;
    unsigned int s0 = words[pair_in_half];
    unsigned int s2 = words[pair_in_half + 2U];
    unsigned int s4 = words[pair_in_half + 4U];
    unsigned int high_mask = 0U - (pair >> 1U);
    unsigned int low_mask = ~high_mask;

    unsigned int low_scale0 = s0 & 63U;
    unsigned int low_scale1 = (s0 >> 8U) & 63U;
    unsigned int low_minimum0 = s2 & 63U;
    unsigned int low_minimum1 = (s2 >> 8U) & 63U;
    unsigned int high_scale0 = (s4 & 15U) | ((s0 >> 2U) & 48U);
    unsigned int high_scale1 = ((s4 >> 8U) & 15U) | ((s0 >> 10U) & 48U);
    unsigned int high_minimum0 = ((s4 >> 4U) & 15U) | ((s2 >> 2U) & 48U);
    unsigned int high_minimum1 =
        ((s4 >> 12U) & 15U) | ((s2 >> 10U) & 48U);

    unsigned int scale0 = (low_scale0 & low_mask) | (high_scale0 & high_mask);
    unsigned int scale1 = (low_scale1 & low_mask) | (high_scale1 & high_mask);
    unsigned int minimum0 =
        (low_minimum0 & low_mask) | (high_minimum0 & high_mask);
    unsigned int minimum1 =
        (low_minimum1 & low_mask) | (high_minimum1 & high_mask);
    return scale0 | (minimum0 << 6U) | (scale1 << 12U) | (minimum1 << 18U);
}
