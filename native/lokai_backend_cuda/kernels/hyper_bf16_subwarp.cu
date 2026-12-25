template<unsigned int FEATURES>
__device__ __forceinline__ void lokai_hyper_up_subwarp16(
    const float* __restrict__ normalized, const unsigned char* __restrict__ weight,
    const float* __restrict__ activated, float* __restrict__ mixed,
    unsigned long long hidden, unsigned int hc, unsigned long long rank
) {
    if (!((hidden == 2560ULL && rank == 320ULL) || (hidden == 2048ULL && rank == 256ULL))
        || hc != 4U || blockDim.x != 256U) return;
    __shared__ __align__(16) float low[320];
    __shared__ float gates[FEATURES * 4U];
    for (unsigned int i = threadIdx.x; i < rank; i += 256U) low[i] = activated[i];
    __syncthreads();
    const unsigned int lane = threadIdx.x & 15U;
    const unsigned int subwarp = threadIdx.x >> 4U;
    const unsigned int base = blockIdx.x * FEATURES;
    for (unsigned int row = subwarp; row < FEATURES * 4U; row += 16U) {
        const unsigned int stream = row / FEATURES;
        const unsigned int feature = base + row % FEATURES;
        const unsigned int offset = (stream * (unsigned int)hidden + feature) * (unsigned int)rank;
        // Fold precisely the original offset-16 reduction first. In particular
        // the extra 64 columns belong to the low lane before the fold.
        float sum = lokai_qwen4exp_fused_bf16_dot8(weight, offset + lane * 8U, low + lane * 8U);
        if (rank == 320ULL && lane < 8U) sum += lokai_qwen4exp_fused_bf16_dot8(weight,
            offset + 256U + lane * 8U, low + 256U + lane * 8U);
        const float high = lokai_qwen4exp_fused_bf16_dot8(weight,
            offset + 128U + lane * 8U, low + 128U + lane * 8U);
        sum = __fadd_rn(sum, high);
#pragma unroll
        for (unsigned int shift = 8U; shift; shift >>= 1U)
            sum += __shfl_down_sync(0xffffffffU, sum, shift, 16);
        if (lane == 0U) gates[row] = 1.0f / (1.0f + expf(-sum));
    }
    __syncthreads();
    if (threadIdx.x < FEATURES) {
        const unsigned int feature = base + threadIdx.x;
        float sum = 0.0f;
#pragma unroll
        for (unsigned int stream = 0; stream < 4U; ++stream)
            sum += gates[stream * FEATURES + threadIdx.x] * normalized[stream * hidden + feature];
        mixed[feature] = sum / 4.0f;
    }
}

#define LOKAI_HYPER_UP_WRAPPER(N) \
extern "C" __global__ void lokai_hyper_up_subwarp16_tile##N( \
    const float* normalized, const unsigned char* weight, const float* activated, float* mixed, \
    unsigned long long hidden, unsigned int hc, unsigned long long rank) { \
    lokai_hyper_up_subwarp16<N>(normalized, weight, activated, mixed, hidden, hc, rank); \
}
LOKAI_HYPER_UP_WRAPPER(8)
LOKAI_HYPER_UP_WRAPPER(16)
LOKAI_HYPER_UP_WRAPPER(32)
#undef LOKAI_HYPER_UP_WRAPPER

// Independent warp rows: use the read-only input cache instead of software
// double-buffering and sixteen cross-warp barriers per down projection.
extern "C" __global__ void lokai_hyper_down_inject_direct_bf16(
    const float* __restrict__ normalized, const unsigned char* __restrict__ down,
    const unsigned char* __restrict__ inject, float* __restrict__ activated,
    float* __restrict__ injection, unsigned long long hidden, unsigned int hc,
    unsigned long long rank
) {
    if (!((hidden == 2560ULL && rank == 320ULL) || (hidden == 2048ULL && rank == 256ULL)) || hc != 4U ||
        (blockDim.x != 128U && blockDim.x != 256U)) return;
    const unsigned int width = (unsigned int)hidden * hc;
    const unsigned int warps = blockDim.x >> 5U;
    const unsigned int blocks = (unsigned int)rank / warps;
    const unsigned int warp = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const bool is_inject = blockIdx.x == blocks;
    const unsigned int row = is_inject ? warp : blockIdx.x * warps + warp;
    if (blockIdx.x > blocks || (is_inject && warp >= 4U)) return;
    const unsigned char* weight = is_inject ? inject : down;
    float sum = 0.0f;
#pragma unroll 4
    for (unsigned int chunk = 0; chunk < width / 256U; ++chunk) {
        const unsigned int col = lane * 8U + chunk * 256U;
        sum += lokai_qwen4exp_fused_bf16_dot8(weight, row * width + col, normalized + col);
    }
    sum = lokai_qwen4exp_fused_warp_sum(sum);
    if (lane == 0U) {
        const float value = sum / 4.0f;
        if (is_inject) injection[row] = 2.0f / (1.0f + expf(-value));
        else activated[row] = value / (1.0f + expf(-value));
    }
}

// Split a single output row across the block. The warp that finishes
// folds the dot8 results in the original lane order, not a new reduction tree.
template<unsigned int CHUNKS, unsigned int WARPS>
__device__ __forceinline__ void lokai_hyper_down_split(
    const float* __restrict__ normalized, const unsigned char* __restrict__ down,
    const unsigned char* __restrict__ inject, float* __restrict__ activated,
    float* __restrict__ injection, unsigned long long hidden, unsigned int hc,
    unsigned long long rank
) {
    __shared__ float dots[CHUNKS][32];
    const unsigned int warp = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const bool is_inject = blockIdx.x >= rank;
    const unsigned int row = is_inject ? blockIdx.x - (unsigned int)rank : blockIdx.x;
    const unsigned char* weight = is_inject ? inject : down;
    const unsigned int base = row * CHUNKS * 256U;
#pragma unroll
    for (unsigned int i = 0; i < CHUNKS / WARPS; ++i) {
        const unsigned int chunk = i * WARPS + warp;
        const unsigned int col = chunk * 256U + lane * 8U;
        dots[chunk][lane] = lokai_qwen4exp_fused_bf16_dot8(weight, base + col, normalized + col);
    }
    __syncthreads();
    if (warp != 0U) return;
    float sum = 0.0f;
#pragma unroll
    for (unsigned int i = 0; i < CHUNKS; ++i) sum += dots[i][lane];
    sum = lokai_qwen4exp_fused_warp_sum(sum);
    if (lane == 0U) {
        const float value = sum / 4.0f;
        if (is_inject) injection[row] = 2.0f / (1.0f + expf(-value));
        else activated[row] = value / (1.0f + expf(-value));
    }
}

extern "C" __global__ void lokai_hyper_down_inject_split_bf16(
    const float* __restrict__ normalized, const unsigned char* __restrict__ down,
    const unsigned char* __restrict__ inject, float* __restrict__ activated,
    float* __restrict__ injection, unsigned long long hidden, unsigned int hc,
    unsigned long long rank
) {
    if (hc != 4U || blockIdx.x >= rank + hc ||
        (blockDim.x != 128U && blockDim.x != 256U)) return;
    if (hidden == 2048ULL && rank == 256ULL) {
        if (blockDim.x == 128U) lokai_hyper_down_split<32, 4>(normalized, down, inject, activated, injection, hidden, hc, rank);
        else lokai_hyper_down_split<32, 8>(normalized, down, inject, activated, injection, hidden, hc, rank);
    } else if (hidden == 2560ULL && rank == 320ULL) {
        if (blockDim.x == 128U) lokai_hyper_down_split<40, 4>(normalized, down, inject, activated, injection, hidden, hc, rank);
        else lokai_hyper_down_split<40, 8>(normalized, down, inject, activated, injection, hidden, hc, rank);
    }
}
