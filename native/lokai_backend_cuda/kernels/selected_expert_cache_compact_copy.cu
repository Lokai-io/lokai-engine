// Compact the device copy plan, not model routes. Every planned byte is copied.
template <bool wide>
__device__ __forceinline__ void lokai_cuda_compact_copy_queue(
    const unsigned long long* copy_plan,
    unsigned long long blob_bytes,
    unsigned long long top_k,
    unsigned long long* jobs,
    unsigned int& count
) {
    if (threadIdx.x < 32U) {
        const unsigned int lane = threadIdx.x;
        unsigned int accumulated = 0U;
        for (unsigned long long base = 0; base < top_k; base += 32ULL) {
            const unsigned long long route = base + lane;
            const unsigned long long source = route < top_k ? copy_plan[route * 2ULL] : 0ULL;
            const unsigned int active = __ballot_sync(0xFFFFFFFFU, source != 0ULL);
            if (source != 0ULL) {
                const unsigned int rank = accumulated + __popc(active & ((1U << lane) - 1U));
                jobs[rank * 2U] = source;
                jobs[rank * 2U + 1U] = copy_plan[route * 2ULL + 1ULL];
            }
            accumulated += __popc(active);
        }
        if (lane == 0U) count = accumulated;
    }
    __syncthreads();
    const unsigned long long initial =
        ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 16ULL;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x * 16ULL;
    for (unsigned int job = 0; job < count; ++job) {
        const unsigned long long source = jobs[job * 2U];
        const unsigned long long destination = jobs[job * 2U + 1U];
        unsigned long long offset = initial;
        if (wide) {
            // Issue independent loads before consuming any of the results.
            for (; offset + 3ULL * stride < blob_bytes; offset += 4ULL * stride) {
                const uint4 a = *(const uint4*)(source + offset);
                const uint4 b = *(const uint4*)(source + offset + stride);
                const uint4 c = *(const uint4*)(source + offset + 2ULL * stride);
                const uint4 d = *(const uint4*)(source + offset + 3ULL * stride);
                *(uint4*)(destination + offset) = a;
                *(uint4*)(destination + offset + stride) = b;
                *(uint4*)(destination + offset + 2ULL * stride) = c;
                *(uint4*)(destination + offset + 3ULL * stride) = d;
            }
        }
        for (; offset < blob_bytes; offset += stride) {
            *(uint4*)(destination + offset) = *(const uint4*)(source + offset);
        }
    }
}

extern "C" __global__ void lokai_cuda_selected_expert_cache_compact_copy(
    const unsigned long long* copy_plan, unsigned long long blob_bytes, unsigned long long top_k
) {
    extern __shared__ unsigned long long jobs[];
    __shared__ unsigned int count;
    lokai_cuda_compact_copy_queue<false>(copy_plan, blob_bytes, top_k, jobs, count);
}

extern "C" __global__ void lokai_cuda_selected_expert_cache_compact_copy_wide(
    const unsigned long long* copy_plan, unsigned long long blob_bytes, unsigned long long top_k
) {
    extern __shared__ unsigned long long jobs[];
    __shared__ unsigned int count;
    lokai_cuda_compact_copy_queue<true>(copy_plan, blob_bytes, top_k, jobs, count);
}
