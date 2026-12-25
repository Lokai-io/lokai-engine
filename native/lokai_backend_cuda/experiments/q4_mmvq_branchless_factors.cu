// Q4_K scale/min extraction without the recurrent half-warp branch used by the
// reference packed-header helper. Both layouts are evaluated and a full-width
// mask selects the exact result for the lane's pair.

__device__ __forceinline__ unsigned int lokai_q4_q8_pb1_header_factors_branchless(
    uint4 header,
    unsigned int pair
) {
    unsigned int shift = (pair & 1U) << 4U;
    unsigned int scales = header.y >> shift;
    unsigned int minimums = header.z >> shift;
    unsigned int mixed = header.w >> shift;

    unsigned int low_scale0 = scales & 63U;
    unsigned int low_scale1 = (scales >> 8U) & 63U;
    unsigned int low_minimum0 = minimums & 63U;
    unsigned int low_minimum1 = (minimums >> 8U) & 63U;

    unsigned int high_scale0 = (mixed & 15U) | ((scales >> 2U) & 48U);
    unsigned int high_scale1 = ((mixed >> 8U) & 15U) | ((scales >> 10U) & 48U);
    unsigned int high_minimum0 = ((mixed >> 4U) & 15U) | ((minimums >> 2U) & 48U);
    unsigned int high_minimum1 =
        ((mixed >> 12U) & 15U) | ((minimums >> 10U) & 48U);

    unsigned int high_mask = 0U - (pair >> 1U);
    unsigned int low_mask = ~high_mask;
    unsigned int scale0 = (low_scale0 & low_mask) | (high_scale0 & high_mask);
    unsigned int scale1 = (low_scale1 & low_mask) | (high_scale1 & high_mask);
    unsigned int minimum0 =
        (low_minimum0 & low_mask) | (high_minimum0 & high_mask);
    unsigned int minimum1 =
        (low_minimum1 & low_mask) | (high_minimum1 & high_mask);
    return scale0 | (minimum0 << 6U) | (scale1 << 12U) | (minimum1 << 18U);
}
