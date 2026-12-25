// File payloads are copied by one native CPU dispatcher into a bounded pinned
// shuttle. These graph nodes exchange only control words, never file atomics.
extern "C" __global__ void lokai_file_stage_publish(
    const unsigned long long* plan, unsigned long long* slot,
    unsigned long long top_k, unsigned long long layer
) {
    if (threadIdx.x != 0) return;
    volatile unsigned long long* s = slot;
    unsigned long long count = 0;
    for (unsigned long long i = 0; i < top_k; ++i) {
        s[8 + i] = plan[i * 2];
        count += plan[i * 2] != 0;
    }
    s[3] = count;
    s[4] = layer;
    if (count == 0) return;
    s[2] = 0;
    __threadfence_system();
    s[0] = s[0] + 1;
    __threadfence_system();
}

extern "C" __global__ void lokai_file_stage_resolve(
    unsigned long long* plan, const unsigned long long* slot,
    unsigned char* shuttle, unsigned long long top_k,
    unsigned long long blob_bytes
) {
    if (lokai_cuda_load_cache_volatile_u64(slot + 3) == 0) return;
    __shared__ unsigned int failed;
    if (threadIdx.x == 0) {
        const unsigned long long generation = lokai_cuda_load_cache_volatile_u64(slot);
        unsigned long long start;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        failed = 0;
        while (lokai_cuda_load_acquire_system_u64(slot + 1) != generation) {
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - start > 30000000000ULL) { failed = 2; break; }
            __nanosleep(64U);
        }
        if (!failed) failed = lokai_cuda_load_cache_volatile_u64(slot + 2) != 0;
    }
    __syncthreads();
    // On timeout the CPU may still own the shuttle; do not race its writes.
    if (failed == 2) { asm volatile("trap;"); return; }
    // A vanished dispatcher must fail coherently, not leave a stale cache hit.
    // Zero packed scales contain half NaNs; the ordinary finite-output checks
    // then reject the computation. No invalid source pointer is dereferenced.
    if (failed) {
        for (unsigned long long i = threadIdx.x; i < top_k * blob_bytes / 2; i += blockDim.x)
            ((unsigned short*)shuttle)[i] = 0x7fffU;
        __threadfence_system();
        __syncthreads();
    }
    for (unsigned long long i = threadIdx.x; i < top_k; i += blockDim.x)
        if (plan[i * 2] != 0) plan[i * 2] = (unsigned long long)(shuttle + i * blob_bytes);
}
