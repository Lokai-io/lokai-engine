// A device-side handoff after cache planning, before remaining cold copies.
// CPU selections are still computed; their rows join the ordinary route reduce.
extern "C" __global__ void lokai_native_cpu_miss_publish(
    const unsigned long long* selected,
    unsigned long long* staged_catalog,
    unsigned long long* copy_plan,
    unsigned long long* cache_metadata,
    const float* hidden,
    unsigned char* slot,
    const unsigned long long* split_counts,
    unsigned long long cache_base,
    unsigned long long cache_slots,
    unsigned long long blob_bytes,
    unsigned long long top_k,
    unsigned long long hidden_values,
    unsigned long long ids_offset,
    unsigned long long mask_offset,
    unsigned long long input_offset
) {
    volatile unsigned long long* header = (volatile unsigned long long*)slot;
    volatile unsigned long long* ids = (volatile unsigned long long*)(slot + ids_offset);
    volatile unsigned long long* mask = (volatile unsigned long long*)(slot + mask_offset);
    __shared__ unsigned long long count;
    if (threadIdx.x == 0) {
        unsigned long long misses = 0;
        for (unsigned long long i = 0; i < top_k; ++i) {
            mask[i] = 0;
            misses += copy_plan[i * 2] != 0;
        }
        count = split_counts[misses];
        header[3] = count;
        header[7] = misses;
        if (count != 0) {
            header[2] = 0;
            unsigned long long remaining = count;
            for (unsigned long long j = top_k; j > 0 && remaining; --j) {
                const unsigned long long i = j - 1;
                if (copy_plan[i * 2] == 0) continue;
                const unsigned long long destination = copy_plan[i * 2 + 1];
                // A planned but unfilled adaptive slot must not become a hit.
                if (destination >= cache_base && (destination - cache_base) / blob_bytes < cache_slots) {
                    const unsigned long long cache_slot = (destination - cache_base) / blob_bytes;
                    cache_metadata[4 + cache_slot * 2] = copy_plan[top_k * 2 + i * 2];
                    cache_metadata[5 + cache_slot * 2] = copy_plan[top_k * 2 + i * 2 + 1];
                }
                const unsigned long long expert = selected[i];
                ids[i] = expert;
                mask[i] = 1;
                copy_plan[i * 2] = 0;
                staged_catalog[expert * 3] = 0;
                staged_catalog[expert * 3 + 1] = 0;
                staged_catalog[expert * 3 + 2] = 0;
                --remaining;
            }
        }
    }
    __syncthreads();
    if (count == 0) return;
    volatile float* input = (volatile float*)(slot + input_offset);
    for (unsigned long long i = threadIdx.x; i < hidden_values; i += blockDim.x) input[i] = hidden[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        header[0] = header[0] + 1;
        __threadfence_system();
    }
}

extern "C" __global__ void lokai_native_cpu_miss_merge(
    float* task_output,
    const unsigned char* slot,
    unsigned long long top_k,
    unsigned long long hidden_values,
    unsigned long long mask_offset,
    unsigned long long output_offset
) {
    const unsigned long long* header = (const unsigned long long*)slot;
    if (lokai_cuda_load_cache_volatile_u64(header + 3) == 0) return;
    __shared__ unsigned long long failed;
    if (threadIdx.x == 0) {
        const unsigned long long generation = lokai_cuda_load_cache_volatile_u64(header);
        unsigned long long start;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        failed = 0;
        while (lokai_cuda_load_acquire_system_u64(header + 1) != generation) {
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            // Failure containment only, not a token/work budget. Never hang an
            // owned graph indefinitely when its CPU worker has disappeared.
            if (now - start > 30000000000ULL) { failed = 1; break; }
            __nanosleep(64U);
        }
        if (!failed) failed = lokai_cuda_load_cache_volatile_u64(header + 2);
    }
    __syncthreads();
    const unsigned long long* mask = (const unsigned long long*)(slot + mask_offset);
    const float* output = (const float*)(slot + output_offset);
    for (unsigned long long i = threadIdx.x; i < top_k * hidden_values; i += blockDim.x) {
        if (lokai_cuda_load_cache_volatile_u64(mask + i / hidden_values)) {
            task_output[i] = failed ? __int_as_float(0x7fffffff) : lokai_cuda_load_cache_volatile_f32(output + i);
        }
    }
}
