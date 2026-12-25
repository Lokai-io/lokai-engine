// The same BF16/F32 device stages as the separate-launch path, including its
// shared-memory tiling and reduction order. Only the inter-stage launch is
// replaced by a cooperative device barrier.
extern "C" __global__ void lokai_cuda_qwen4exp_hyper_down_up_cooperative_bf16_pb1_f32(
    const float* __restrict__ normalized,
    const unsigned char* __restrict__ down_weight,
    const unsigned char* __restrict__ inject_weight,
    float* __restrict__ activated,
    float* __restrict__ injection,
    const unsigned char* __restrict__ up_weight,
    float* __restrict__ mixed
) {
    if (normalized == 0 || down_weight == 0 || inject_weight == 0 ||
        activated == 0 || injection == 0 || up_weight == 0 || mixed == 0 ||
        blockDim.x != 256U || blockDim.y != 1U || blockDim.z != 1U ||
        gridDim.x != 80U || gridDim.y != 1U || gridDim.z != 1U) return;

    // Blocks without down rows return from the device helper, not this kernel:
    // all 80 blocks must reach the cooperative barrier.
    lokai_qwen4exp_hyper_down_inject_normalized_stage(normalized, down_weight,
        inject_weight, activated, injection, 2560ULL, 4U, 320ULL);
    lokai_qwen4exp_cooperative_grid_sync();
    lokai_qwen4exp_hyper_up_mix_normalized_stage(normalized, up_weight, activated,
        mixed, 2560ULL, 4U, 320ULL);
}
