#ifndef LOKAI_IMAGE_POSITION
#define LOKAI_IMAGE_POSITION(p, d) ((float)(p))
#endif

// Qwen3.8 Flash Next sparse indexed attention decode kernels.
//
// This first native vertical keeps F32 K/V storage for exact boundary
// qualification. The long-context product path will replace that storage with
// paged FP16/Q8 caches without changing the selection contract implemented
// here.

#include <cuda_bf16.h>
#include <mma.h>

extern "C" __global__ void lokai_qwen4exp_qsa_write_step(
    const unsigned long long* __restrict__ position_device,
    unsigned long long position_host,
    unsigned long long block_size,
    unsigned long long token_budget,
    unsigned int* __restrict__ step
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    unsigned long long position = position_device != nullptr
        ? *position_device
        : position_host;
    unsigned long long n_kv = position + 1ULL;
    unsigned long long selection_capacity = token_budget + block_size - 1ULL;
    step[0] = (unsigned int)position;
    step[1] = (unsigned int)n_kv;
    step[2] = (unsigned int)(n_kv / block_size);
    step[3] = (unsigned int)(n_kv < selection_capacity ? n_kv : selection_capacity);
}

extern "C" __global__ void lokai_qwen4exp_qsa_append_index_key_f32(
    const float* __restrict__ index_key,
    float* __restrict__ index_key_cache,
    const unsigned int* __restrict__ step,
    unsigned long long rows,
    unsigned long long index_dim,
    unsigned long long ring_mask
) {
    unsigned long long values = rows * index_dim;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         i < values;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned long long row = i / index_dim;
        const unsigned long long slot = ((unsigned long long)step[0] + row) & ring_mask;
        index_key_cache[slot * index_dim + i % index_dim] = index_key[i];
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_prepare_query_gate_pb1_f32(
    const float* __restrict__ packed_query_gate,
    const float* __restrict__ query_norm,
    const unsigned int* __restrict__ step,
    float* __restrict__ query_rotated,
    float* __restrict__ gate,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    unsigned long long head = blockIdx.x;
    if (head >= heads || threadIdx.x >= head_dim) return;
    __shared__ float values[256];
    __shared__ float squares[256];
    unsigned long long dim = threadIdx.x;
    unsigned long long packed_base = head * head_dim * 2ULL;
    float value = packed_query_gate[packed_base + dim];
    values[dim] = value;
    squares[dim] = value * value;
    gate[head * head_dim + dim] = packed_query_gate[packed_base + head_dim + dim];
    __syncthreads();
    for (unsigned int stride = (unsigned int)head_dim >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) squares[threadIdx.x] += squares[threadIdx.x + stride];
        __syncthreads();
    }
    float normalized = values[dim] * rsqrtf(squares[0] / (float)head_dim + epsilon)
        * query_norm[dim];
    if (dim < rope_dim) {
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long pair = dim < half ? dim : dim - half;
        float exponent = (float)(2ULL * pair) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(step[0], pair) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        unsigned long long other_dim = dim < half ? dim + half : dim - half;
        float other = values[other_dim]
            * rsqrtf(squares[0] / (float)head_dim + epsilon)
            * query_norm[other_dim];
        normalized = dim < half
            ? normalized * cosine - other * sine
            : normalized * cosine + other * sine;
    }
    query_rotated[head * head_dim + dim] = normalized;
}

extern "C" __global__ void lokai_qwen4exp_qsa_prepare_index_query_pb1_f32(
    const float* __restrict__ index_query,
    const float* __restrict__ index_query_norm,
    const unsigned int* __restrict__ step,
    float* __restrict__ index_query_rotated,
    unsigned long long index_heads,
    unsigned long long index_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    unsigned long long head = blockIdx.x;
    if (head >= index_heads || threadIdx.x >= index_dim) return;
    __shared__ float values[128];
    __shared__ float squares[128];
    unsigned long long dim = threadIdx.x;
    unsigned long long base = head * index_dim;
    float value = index_query[base + dim];
    values[dim] = value;
    squares[dim] = value * value;
    __syncthreads();
    for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) squares[threadIdx.x] += squares[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(squares[0] / (float)index_dim + epsilon);
    float normalized = values[dim] * inverse * index_query_norm[dim];
    if (dim < rope_dim) {
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long pair = dim < half ? dim : dim - half;
        float exponent = (float)(2ULL * pair) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(step[0], pair) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        unsigned long long other_dim = dim < half ? dim + half : dim - half;
        float other = values[other_dim] * inverse * index_query_norm[other_dim];
        normalized = dim < half
            ? normalized * cosine - other * sine
            : normalized * cosine + other * sine;
    }
    index_query_rotated[base + dim] = normalized;
}

extern "C" __global__ void lokai_qwen4exp_qsa_block_scores_f32(
    const float* __restrict__ index_query_rotated,
    const float* __restrict__ index_key_cache,
    const float* __restrict__ index_key_norm,
    const unsigned int* __restrict__ step,
    float* __restrict__ scores,
    unsigned long long index_heads,
    unsigned long long index_dim,
    unsigned long long rope_dim,
    unsigned long long block_size,
    float rope_theta,
    float epsilon
) {
    unsigned long long block = blockIdx.x;
    unsigned long long complete_blocks = step[2];
    if (block >= complete_blocks || threadIdx.x >= index_dim) return;
    __shared__ float pooled[128];
    __shared__ float reduction[128];
    __shared__ float accumulated;
    unsigned long long dim = threadIdx.x;
    unsigned long long token_start = block * block_size;
    float value = 0.0f;
    for (unsigned long long row = 0; row < block_size; ++row) {
        value += index_key_cache[(token_start + row) * index_dim + dim] / (float)block_size;
    }
    pooled[dim] = value;
    reduction[dim] = value * value;
    if (threadIdx.x == 0) accumulated = 0.0f;
    __syncthreads();
    for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)index_dim + epsilon);
    // Every warp must consume the norm before the dot product reuses reduction.
    __syncthreads();
    float rotated = pooled[dim] * inverse * index_key_norm[dim];
    if (dim < rope_dim) {
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long pair = dim < half ? dim : dim - half;
        float exponent = (float)(2ULL * pair) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(token_start, pair) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        unsigned long long other_dim = dim < half ? dim + half : dim - half;
        float other = pooled[other_dim] * inverse * index_key_norm[other_dim];
        rotated = dim < half
            ? rotated * cosine - other * sine
            : rotated * cosine + other * sine;
    }
    for (unsigned long long head = 0; head < index_heads; ++head) {
        reduction[dim] = index_query_rotated[head * index_dim + dim] * rotated;
        __syncthreads();
        for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
            if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) accumulated += fmaxf(reduction[0], 0.0f);
        __syncthreads();
    }
    if (threadIdx.x == 0) scores[block] = accumulated / sqrtf((float)index_dim);
}

// A completed index block is immutable. Materialize its normalized and
// RoPE-rotated key once so later decode steps only perform query-dependent
// scoring instead of rebuilding every block representation.
extern "C" __global__ void lokai_qwen4exp_qsa_build_block_keys_f32(
    const float* __restrict__ index_key_cache,
    const float* __restrict__ index_key_norm,
    float* __restrict__ block_key_cache,
    unsigned long long block_start,
    unsigned long long block_count,
    unsigned long long index_dim,
    unsigned long long rope_dim,
    unsigned long long block_size,
    float rope_theta,
    float epsilon,
    unsigned long long ring_mask
) {
    unsigned long long local_block = blockIdx.x;
    if (local_block >= block_count || threadIdx.x >= index_dim) return;
    unsigned long long block = block_start + local_block;
    unsigned long long dim = threadIdx.x;
    unsigned long long token_start = block * block_size;
    __shared__ float pooled[128];
    __shared__ float reduction[128];
    float value = 0.0F;
    for (unsigned long long row = 0; row < block_size; ++row) {
        value += index_key_cache[((token_start + row) & ring_mask) * index_dim + dim]
            / (float)block_size;
    }
    pooled[dim] = value;
    reduction[dim] = value * value;
    __syncthreads();
    for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)index_dim + epsilon);
    float rotated = pooled[dim] * inverse * index_key_norm[dim];
    if (dim < rope_dim) {
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long pair = dim < half ? dim : dim - half;
        float exponent = (float)(2ULL * pair) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(token_start, pair) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        unsigned long long other_dim = dim < half ? dim + half : dim - half;
        float other = pooled[other_dim] * inverse * index_key_norm[other_dim];
        rotated = dim < half
            ? rotated * cosine - other * sine
            : rotated * cosine + other * sine;
    }
    block_key_cache[block * index_dim + dim] = rotated;
}

extern "C" __global__ void lokai_qwen4exp_qsa_cached_block_scores_f32(
    const float* __restrict__ index_query_rotated,
    const float* __restrict__ block_key_cache,
    const unsigned int* __restrict__ step,
    float* __restrict__ scores,
    unsigned long long index_heads,
    unsigned long long index_dim
) {
    unsigned long long block = blockIdx.x;
    unsigned long long complete_blocks = step[2];
    if (block >= complete_blocks || threadIdx.x >= index_dim) return;
    unsigned long long dim = threadIdx.x;
    float rotated = block_key_cache[block * index_dim + dim];
    __shared__ float reduction[128];
    __shared__ float accumulated;
    if (threadIdx.x == 0) accumulated = 0.0F;
    __syncthreads();
    for (unsigned long long head = 0; head < index_heads; ++head) {
        reduction[dim] = index_query_rotated[head * index_dim + dim] * rotated;
        __syncthreads();
        for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
            if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) accumulated += fmaxf(reduction[0], 0.0F);
        __syncthreads();
    }
    if (threadIdx.x == 0) scores[block] = accumulated / sqrtf((float)index_dim);
}

static __device__ __forceinline__ bool lokai_qsa_better(
    float left_score,
    unsigned int left_block,
    float right_score,
    unsigned int right_block
) {
    return left_score > right_score
        || (left_score == right_score && left_block < right_block);
}

static __device__ __forceinline__ bool lokai_qsa_worse(
    float left_score,
    unsigned int left_block,
    float right_score,
    unsigned int right_block
) {
    return left_score < right_score
        || (left_score == right_score && left_block > right_block);
}

extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_f32(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ step,
    float* __restrict__ selected_scores,
    unsigned int* __restrict__ selected_blocks,
    unsigned int* __restrict__ selected_ids,
    unsigned int* __restrict__ selected_count,
    unsigned long long block_size,
    unsigned long long block_top_k
) {
    if (blockIdx.x != 0 || threadIdx.x >= block_top_k) return;
    unsigned int complete_blocks = step[2];
    unsigned int keep = complete_blocks < block_top_k
        ? complete_blocks
        : (unsigned int)block_top_k;
    if (threadIdx.x == 0) {
        unsigned int count = 0;
        for (unsigned int block = 0; block < complete_blocks; ++block) {
            float score = scores[block];
            if (count < keep) {
                unsigned int cursor = count++;
                selected_scores[cursor] = score;
                selected_blocks[cursor] = block;
                while (cursor > 0) {
                    unsigned int parent = (cursor - 1U) >> 1U;
                    if (!lokai_qsa_worse(
                        selected_scores[cursor],
                        selected_blocks[cursor],
                        selected_scores[parent],
                        selected_blocks[parent]
                    )) break;
                    float swap_score = selected_scores[parent];
                    unsigned int swap_block = selected_blocks[parent];
                    selected_scores[parent] = selected_scores[cursor];
                    selected_blocks[parent] = selected_blocks[cursor];
                    selected_scores[cursor] = swap_score;
                    selected_blocks[cursor] = swap_block;
                    cursor = parent;
                }
            } else if (keep > 0 && lokai_qsa_better(
                score,
                block,
                selected_scores[0],
                selected_blocks[0]
            )) {
                selected_scores[0] = score;
                selected_blocks[0] = block;
                unsigned int cursor = 0;
                while (true) {
                    unsigned int left = cursor * 2U + 1U;
                    if (left >= keep) break;
                    unsigned int right = left + 1U;
                    unsigned int worse_child = left;
                    if (right < keep && lokai_qsa_worse(
                        selected_scores[right],
                        selected_blocks[right],
                        selected_scores[left],
                        selected_blocks[left]
                    )) worse_child = right;
                    if (!lokai_qsa_worse(
                        selected_scores[worse_child],
                        selected_blocks[worse_child],
                        selected_scores[cursor],
                        selected_blocks[cursor]
                    )) break;
                    float swap_score = selected_scores[cursor];
                    unsigned int swap_block = selected_blocks[cursor];
                    selected_scores[cursor] = selected_scores[worse_child];
                    selected_blocks[cursor] = selected_blocks[worse_child];
                    selected_scores[worse_child] = swap_score;
                    selected_blocks[worse_child] = swap_block;
                    cursor = worse_child;
                }
            }
        }
    }
    __syncthreads();

    unsigned int lane = threadIdx.x;
    if (lane >= keep) selected_blocks[lane] = 0xffffffffU;
    __syncthreads();
    for (unsigned int width = 2U; width <= block_top_k; width <<= 1U) {
        for (unsigned int stride = width >> 1U; stride > 0U; stride >>= 1U) {
            unsigned int other = lane ^ stride;
            if (other > lane) {
                unsigned int left = selected_blocks[lane];
                unsigned int right = selected_blocks[other];
                bool ascending = (lane & width) == 0U;
                if ((ascending && left > right) || (!ascending && left < right)) {
                    selected_blocks[lane] = right;
                    selected_blocks[other] = left;
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        unsigned int output = 0;
        for (unsigned int i = 0; i < keep; ++i) {
            unsigned int start = selected_blocks[i] * (unsigned int)block_size;
            for (unsigned int offset = 0; offset < block_size; ++offset) {
                selected_ids[output++] = start + offset;
            }
        }
        unsigned int tail_start = complete_blocks * (unsigned int)block_size;
        for (unsigned int token = tail_start; token < step[1]; ++token) {
            selected_ids[output++] = token;
        }
        *selected_count = output;
    }
}

static __device__ __forceinline__ unsigned long long lokai_qsa_rank_key(
    float score,
    unsigned int block
) {
    // Preserve numeric float ordering and use inverse block id for the
    // existing score-descending, block-id-ascending tie contract.
    unsigned int bits = score == 0.0f ? 0U : __float_as_uint(score);
    unsigned int ordered = (bits & 0x80000000U) != 0U
        ? ~bits
        : (bits ^ 0x80000000U);
    return ((unsigned long long)ordered << 32ULL)
        | (unsigned long long)(~block);
}

template <int SplitPhase>
static __device__ __forceinline__ unsigned int lokai_qsa_candidate_id(
    unsigned int slot, unsigned int first, const unsigned int* candidates
) {
    if (SplitPhase == 2) return candidates[slot];
    return first + slot;
}

// Stop once the remaining prefix contains exactly the required rank population;
// lower key bits then cannot change membership.
template <bool WideRadix = false, int SplitPhase = 0, bool Compact = false>
static __device__ __forceinline__ void lokai_qsa_select_blocks_parallel(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ step,
    float* __restrict__ selected_scores,
    unsigned int* __restrict__ selected_blocks,
    unsigned int* __restrict__ selected_ids,
    unsigned int* __restrict__ selected_count,
    unsigned long long block_size,
    unsigned long long block_top_k,
    unsigned int* parts = nullptr,
    unsigned int partition_count = 0U
) {
    if (blockDim.x > 1024U || block_top_k > blockDim.x) return;
    unsigned int lane = threadIdx.x;
    const unsigned int logical_blocks = step[2];
    unsigned int first = 0U, complete_blocks = logical_blocks;
    if (SplitPhase == 1) {
        const unsigned int span = logical_blocks / gridDim.x
            + (unsigned int)(logical_blocks % gridDim.x != 0U);
        const unsigned long long offset = (unsigned long long)blockIdx.x * span;
        first = offset < logical_blocks ? (unsigned int)offset : logical_blocks;
        complete_blocks = min(span, logical_blocks - first);
    }
    const unsigned int eligible_count = complete_blocks;
    if (SplitPhase == 2) complete_blocks = partition_count * (unsigned int)block_top_k;
    unsigned int keep = eligible_count < block_top_k
        ? eligible_count
        : (unsigned int)block_top_k;
    if (keep == 0U) {
        if (SplitPhase == 1) {
            if (lane < block_top_k) parts[blockIdx.x * block_top_k + lane] = 0xffffffffU;
            return;
        }
        if (lane == 0U) {
            unsigned int output = 0U;
            for (unsigned int token = 0U; token < step[1]; ++token) {
                selected_ids[output++] = token;
            }
            *selected_count = output;
        }
        return;
    }

    __shared__ unsigned int reduction[32];
    __shared__ unsigned int selected[1024];
    __shared__ unsigned long long prefix;
    __shared__ unsigned long long prefix_mask;
    __shared__ unsigned int remaining;
    __shared__ unsigned int candidates;
    __shared__ unsigned int found;
    if (lane == 0U) {
        prefix = 0ULL;
        prefix_mask = 0ULL;
        remaining = keep;
        candidates = complete_blocks;
        found = 0U;
    }
    __syncthreads();

#if __CUDA_ARCH__ >= 700
    if (WideRadix) {
        __shared__ unsigned int warp_bins[32][16];
        __shared__ unsigned int totals[16];
        __shared__ unsigned long long compact_keys[Compact ? 1024 : 1];
        __shared__ unsigned int compact_count;
        const unsigned int warp = lane >> 5U;
        const unsigned int warp_lane = lane & 31U;
        const unsigned int warps = blockDim.x >> 5U;
        bool compacted = false;
        // Each pass resolves four rank bits. Vote within a warp before touching
        // the histogram so a large group of equal scores only updates one bin.
        for (int shift = 60; shift >= 0 && candidates != remaining; shift -= 4) {
            if (warp_lane < 16U) warp_bins[warp][warp_lane] = 0U;
            if (Compact && !compacted && lane == 0U) compact_count = 0U;
            __syncthreads();
            // The prefix population is exact. Pack it once, then resolve the
            // remaining digits in shared memory instead of rereading scores.
            if (Compact && !compacted && candidates <= 1024U) {
                for (unsigned int slot = lane; slot < complete_blocks; slot += blockDim.x) {
                    const unsigned int id = lokai_qsa_candidate_id<SplitPhase>(slot, first, parts);
                    const unsigned long long key = id == 0xffffffffU ? 0ULL
                        : lokai_qsa_rank_key(scores[id], id);
                    if ((key & prefix_mask) == prefix) {
                        compact_keys[atomicAdd(&compact_count, 1U)] = key;
                    }
                }
                __syncthreads();
                compacted = true;
            }
            const unsigned int span = Compact && compacted ? compact_count : complete_blocks;
            for (unsigned int base = 0U; base < span; base += blockDim.x) {
                const unsigned int slot = base + lane;
                unsigned long long key = 0ULL;
                if (slot < span) {
                    if (Compact && compacted) {
                        key = compact_keys[slot];
                    } else {
                        const unsigned int id = lokai_qsa_candidate_id<SplitPhase>(slot, first, parts);
                        if (id != 0xffffffffU) key = lokai_qsa_rank_key(scores[id], id);
                    }
                }
                const bool eligible = slot < span && (key & prefix_mask) == prefix;
                const unsigned int active = __ballot_sync(0xffffffffU, eligible);
                if (eligible) {
                    const unsigned int digit = (key >> shift) & 15U;
                    const unsigned int peers = __match_any_sync(active, digit);
                    if (warp_lane == (unsigned int)(__ffs(peers) - 1))
                        atomicAdd(&warp_bins[warp][digit], __popc(peers));
                }
            }
            __syncthreads();
            if (lane < 16U) {
                unsigned int total = 0U;
                for (unsigned int w = 0U; w < warps; ++w) total += warp_bins[w][lane];
                totals[lane] = total;
            }
            __syncthreads();
            if (lane == 0U) {
                unsigned int rank = remaining;
                for (int digit = 15; digit >= 0; --digit) {
                    const unsigned int count = totals[digit];
                    if (count >= rank) {
                        prefix |= (unsigned long long)digit << shift;
                        candidates = count;
                        remaining = rank;
                        break;
                    }
                    rank -= count;
                }
                prefix_mask |= 15ULL << shift;
            }
            __syncthreads();
        }
    } else
#endif
    {
    for (int bit = 63; bit >= 0 && candidates != remaining; --bit) {
        unsigned long long bit_mask = 1ULL << (unsigned int)bit;
        unsigned int local = 0U;
        for (unsigned int block = lane; block < complete_blocks; block += blockDim.x) {
            const unsigned int id = lokai_qsa_candidate_id<SplitPhase>(block, first, parts);
            unsigned long long key = id != 0xffffffffU ? lokai_qsa_rank_key(scores[id], id) : 0ULL;
            local += (key & prefix_mask) == prefix && (key & bit_mask) != 0ULL;
        }
        const unsigned int warp_lane = lane & 31U;
        const unsigned int warp = lane >> 5U;
        const unsigned int mask = __activemask();
        for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
            unsigned int other = __shfl_down_sync(mask, local, offset);
            if (warp_lane + offset < blockDim.x && warp_lane + offset < 32U)
                local += other;
        }
        if (warp_lane == 0U) reduction[warp] = local;
        __syncthreads();
        if (warp == 0U) {
            local = lane < (blockDim.x + 31U) / 32U ? reduction[lane] : 0U;
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                unsigned int other = __shfl_down_sync(mask, local, offset);
                if (lane + offset < blockDim.x && lane + offset < 32U) local += other;
            }
        }
        if (lane == 0U) {
            if (local >= remaining) {
                prefix |= bit_mask;
                candidates = local;
            } else {
                remaining -= local;
                candidates -= local;
            }
            prefix_mask |= bit_mask;
        }
        __syncthreads();
    }
    }

    for (unsigned int block = lane; block < complete_blocks; block += blockDim.x) {
        const unsigned int id = lokai_qsa_candidate_id<SplitPhase>(block, first, parts);
        if (id == 0xffffffffU) continue;
        unsigned long long key = lokai_qsa_rank_key(scores[id], id);
        if (key >= prefix) {
            unsigned int slot = atomicAdd(&found, 1U);
            if (slot < keep) selected[slot] = id;
        }
    }
    __syncthreads();

    if (SplitPhase == 1) {
        if (lane < block_top_k) {
            parts[blockIdx.x * block_top_k + lane] = lane < keep ? selected[lane] : 0xffffffffU;
        }
        return;
    }
    if (lane < block_top_k) {
        if (lane >= keep) selected[lane] = 0xffffffffU;
    }
    __syncthreads();
    for (unsigned int width = 2U; width <= block_top_k; width <<= 1U) {
        for (unsigned int stride = width >> 1U; stride > 0U; stride >>= 1U) {
            if (lane < block_top_k) {
                unsigned int other = lane ^ stride;
                if (other > lane) {
                    unsigned int left = selected[lane];
                    unsigned int right = selected[other];
                    bool ascending = (lane & width) == 0U;
                    if ((ascending && left > right) || (!ascending && left < right)) {
                        selected[lane] = right;
                        selected[other] = left;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (lane < block_top_k) {
        unsigned int block = selected[lane];
        selected_blocks[lane] = block;
        selected_scores[lane] = lane < keep ? scores[block] : -3.402823466e+38F;
    }
    const unsigned int full = keep * (unsigned int)block_size;
    const unsigned int tail_start = logical_blocks * (unsigned int)block_size;
    const unsigned int count = full + step[1] - tail_start;
    for (unsigned int output = lane; output < count; output += blockDim.x) {
        selected_ids[output] = output < full
            ? selected[output / block_size] * (unsigned int)block_size + output % block_size
            : tail_start + output - full;
    }
    if (lane == 0U) *selected_count = count;
}

extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_radix_f32(
    const float* scores, const unsigned int* step, float* selected_scores,
    unsigned int* selected_blocks, unsigned int* selected_ids,
    unsigned int* selected_count, unsigned long long block_size,
    unsigned long long block_top_k
) {
    if (blockIdx.x != 0U) return;
    lokai_qsa_select_blocks_parallel(scores, step, selected_scores,
        selected_blocks, selected_ids, selected_count, block_size, block_top_k);
}

extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_wide_radix_f32(
    const float* scores, const unsigned int* step, float* selected_scores,
    unsigned int* selected_blocks, unsigned int* selected_ids,
    unsigned int* selected_count, unsigned long long block_size,
    unsigned long long block_top_k
) {
    if (blockIdx.x != 0U || (blockDim.x & 31U) != 0U) return;
    lokai_qsa_select_blocks_parallel<true>(scores, step, selected_scores,
        selected_blocks, selected_ids, selected_count, block_size, block_top_k);
}

// A global top-k cannot contain a block that ranks below k in its own partition.
extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_partition_f32(
    const float* scores, const unsigned int* step, unsigned int* parts,
    unsigned long long block_top_k
) {
    lokai_qsa_select_blocks_parallel<true, 1>(scores, step, nullptr, nullptr,
        nullptr, nullptr, 0ULL, block_top_k, parts);
}

extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_merge_f32(
    const float* scores, const unsigned int* step, float* selected_scores,
    unsigned int* selected_blocks, unsigned int* selected_ids, unsigned int* selected_count,
    unsigned long long block_size, unsigned long long block_top_k,
    unsigned int* parts, unsigned int partition_count
) {
    lokai_qsa_select_blocks_parallel<true, 2>(scores, step, selected_scores,
        selected_blocks, selected_ids, selected_count, block_size, block_top_k,
        parts, partition_count);
}

extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_merge_compact_f32(
    const float* scores, const unsigned int* step, float* selected_scores,
    unsigned int* selected_blocks, unsigned int* selected_ids, unsigned int* selected_count,
    unsigned long long block_size, unsigned long long block_top_k,
    unsigned int* parts, unsigned int partition_count
) {
    lokai_qsa_select_blocks_parallel<true, 2, true>(scores, step, selected_scores,
        selected_blocks, selected_ids, selected_count, block_size, block_top_k,
        parts, partition_count);
}

// The partition shortlist fits in a single CTA's registers on SM70+.
// Cache the rank keys once: touching the indirect score for every radix digit
// makes the final (single-block) merge latency-bound on long histories.
extern "C" __global__ __launch_bounds__(512) void lokai_qwen4exp_qsa_select_blocks_merge_register_f32(
    const float* __restrict__ scores, const unsigned int* __restrict__ step,
    float* __restrict__ selected_scores, unsigned int* __restrict__ selected_blocks,
    unsigned int* __restrict__ selected_ids, unsigned int* __restrict__ selected_count,
    unsigned long long block_size, unsigned long long block_top_k,
    const unsigned int* __restrict__ parts, unsigned int partition_count
) {
    if (block_top_k != 512ULL || blockDim.x != 512U || partition_count > 32U) return;
    const unsigned int lane = threadIdx.x;
    const unsigned int logical = step[2];
    const unsigned int keep = min(logical, 512U);
    const unsigned int warp = lane >> 5;
    const unsigned int rank = lane & 31U;
    unsigned long long keys[32];
    #pragma unroll
    for (unsigned int row = 0; row < 32; ++row) {
        unsigned int id = row < partition_count ? parts[row * 512U + lane] : 0xffffffffU;
        keys[row] = id == 0xffffffffU ? 0ULL : lokai_qsa_rank_key(scores[id], id);
    }

    __shared__ unsigned int bins[16][256];
    __shared__ unsigned int warps[8];
    __shared__ unsigned int cutoff;
    __shared__ unsigned int needed;
    __shared__ unsigned int population;
    __shared__ unsigned int found;
    __shared__ unsigned int sorted[2][512];
    unsigned long long prefix = 0ULL;
    unsigned long long mask = 0ULL;
    unsigned int remaining = keep;
    if (lane == 0U) found = 0U;
    #pragma unroll 1
    for (int shift = 56; shift >= 0 && logical > keep; shift -= 8) {
        #pragma unroll
        for (int row = 0; row < 16; row += 2) {
            bins[row + (lane >> 8)][lane & 255U] = 0U;
        }
        __syncthreads();
        #pragma unroll
        for (int row = 0; row < 32; ++row) {
            unsigned long long key = keys[row];
            if (key && (key & mask) == prefix)
                atomicAdd(&bins[warp][(key >> shift) & 255ULL], 1U);
        }
        __syncthreads();
        // Exclusive scan from the highest byte down. One digit straddles
        // the requested rank; stop as soon as that entire bin is selected.
        unsigned int total = 0U;
        unsigned int inclusive = 0U;
        if (lane < 256U) {
            #pragma unroll
            for (int row = 0; row < 16; ++row) total += bins[row][255U - lane];
            inclusive = total;
            #pragma unroll
            for (int stride = 1; stride < 32; stride <<= 1) {
                unsigned int v = __shfl_up_sync(0xffffffffU, inclusive, stride);
                if (rank >= stride) inclusive += v;
            }
            if (rank == 31U) warps[warp] = inclusive;
        }
        __syncthreads();
        if (lane < 256U) {
            #pragma unroll
            for (unsigned int row = 0; row < 7; ++row)
                if (row < warp) inclusive += warps[row];
            if (inclusive >= remaining && inclusive - total < remaining) {
                cutoff = 255U - lane;
                needed = remaining - (inclusive - total);
                population = total;
            }
        }
        __syncthreads();
        prefix |= (unsigned long long)cutoff << shift;
        remaining = needed;
        if (remaining == population) break;
        mask |= 255ULL << shift;
    }

    __syncthreads();
    #pragma unroll
    for (int row = 0; row < 32; ++row) {
        unsigned long long key = keys[row];
        if (key && key >= prefix) {
            unsigned int slot = atomicAdd(&found, 1U);
            if (slot < keep) sorted[0][slot] = ~(unsigned int)key;
        }
    }
    __syncthreads();
    unsigned int id = lane < keep ? sorted[0][lane] : 0xffffffffU;
    int buffer = 1;
    #pragma unroll
    for (unsigned int width = 2; width <= 512; width <<= 1) {
        #pragma unroll
        for (unsigned int stride = width >> 1; stride; stride >>= 1) {
            unsigned int other;
            if (stride >= 32) {
                sorted[buffer][lane] = id;
                __syncthreads();
                other = sorted[buffer][lane ^ stride];
                buffer ^= 1;
            } else {
                other = __shfl_xor_sync(0xffffffffU, id, stride);
            }
            bool low = ((lane & width) == 0) == ((lane & stride) == 0);
            id = low ? min(id, other) : max(id, other);
        }
    }
    selected_blocks[lane] = id;
    selected_scores[lane] = lane < keep ? scores[id] : -3.402823466e+38F;
    const unsigned int size = (unsigned int)block_size;
    const unsigned int tail = logical * size;
    if (lane < keep) {
        for (unsigned int offset = 0U; offset < size; ++offset)
            selected_ids[lane * size + offset] = id * size + offset;
    }
    for (unsigned int i = lane; i < step[1] - tail; i += 512U)
        selected_ids[keep * size + i] = tail + i;
    if (lane == 0) *selected_count = keep * size + step[1] - tail;
}

extern "C" __global__ void lokai_qwen4exp_qsa_sparse_logits_f32(
    const float* __restrict__ query_rotated,
    const float* __restrict__ key_cache,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_count,
    float* __restrict__ logits,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long selection_capacity
) {
    unsigned long long head = blockIdx.x;
    if (head >= heads) return;
    unsigned int count = *selected_count;
    unsigned long long groups = heads / kv_heads;
    unsigned long long kv_head = head / groups;
    float scale = rsqrtf((float)head_dim);
    for (unsigned int selected = threadIdx.x; selected < count; selected += blockDim.x) {
        unsigned int token = selected_ids[selected];
        unsigned long long key_base = ((unsigned long long)token * kv_heads + kv_head) * head_dim;
        unsigned long long query_base = head * head_dim;
        float score = 0.0f;
        for (unsigned long long dim = 0; dim < head_dim; ++dim) {
            score += query_rotated[query_base + dim] * key_cache[key_base + dim];
        }
        logits[head * selection_capacity + selected] = score * scale;
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_sparse_output_gated_f32(
    const float* __restrict__ logits,
    const float* __restrict__ value_cache,
    const float* __restrict__ gate,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_count,
    float* __restrict__ output,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long selection_capacity
) {
    unsigned long long head = blockIdx.x;
    if (head >= heads || threadIdx.x >= head_dim) return;
    __shared__ float reduction[256];
    unsigned int count = *selected_count;
    float local_maximum = -3.402823466e+38F;
    for (unsigned int selected = threadIdx.x; selected < count; selected += blockDim.x) {
        local_maximum = fmaxf(local_maximum, logits[head * selection_capacity + selected]);
    }
    reduction[threadIdx.x] = local_maximum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) reduction[threadIdx.x] = fmaxf(
            reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        __syncthreads();
    }
    float maximum = reduction[0];
    // The next reduction must not overwrite a maximum another warp still needs.
    __syncthreads();
    float local_sum = 0.0f;
    for (unsigned int selected = threadIdx.x; selected < count; selected += blockDim.x) {
        local_sum += expf(logits[head * selection_capacity + selected] - maximum);
    }
    reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    float denominator = reduction[0];
    unsigned long long groups = heads / kv_heads;
    unsigned long long kv_head = head / groups;
    unsigned long long dim = threadIdx.x;
    float value = 0.0f;
    for (unsigned int selected = 0; selected < count; ++selected) {
        unsigned int token = selected_ids[selected];
        unsigned long long value_base = ((unsigned long long)token * kv_heads + kv_head) * head_dim;
        float probability = expf(logits[head * selection_capacity + selected] - maximum)
            / denominator;
        value += probability * value_cache[value_base + dim];
    }
    float gate_value = fminf(fmaxf(gate[head * head_dim + dim], -60.0f), 60.0f);
    output[head * head_dim + dim] = value / (1.0f + expf(-gate_value));
}

extern "C" __global__ void lokai_qwen4exp_qsa_write_steps_rows(
    unsigned long long position_host,
    unsigned long long rows,
    unsigned long long block_size,
    unsigned long long token_budget,
    unsigned int* __restrict__ steps
) {
    unsigned long long row = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned long long position = position_host + row;
    unsigned long long n_kv = position + 1ULL;
    unsigned long long selection_capacity = token_budget + block_size - 1ULL;
    unsigned int* step = steps + row * 4ULL;
    step[0] = (unsigned int)position;
    step[1] = (unsigned int)n_kv;
    step[2] = (unsigned int)(n_kv / block_size);
    step[3] = (unsigned int)(n_kv < selection_capacity ? n_kv : selection_capacity);
}

extern "C" __global__ void lokai_qwen4exp_qsa_append_index_key_rows_f32(
    const float* __restrict__ index_key,
    float* __restrict__ index_key_cache,
    unsigned long long position_host,
    unsigned long long rows,
    unsigned long long index_dim,
    unsigned long long ring_mask
) {
    unsigned long long values = rows * index_dim;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         i < values;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long row = i / index_dim;
        unsigned long long dim = i - row * index_dim;
        index_key_cache[((position_host + row) & ring_mask) * index_dim + dim] = index_key[i];
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_prepare_query_gate_rows_f32(
    const float* __restrict__ packed_query_gate,
    const float* __restrict__ query_norm,
    const unsigned int* __restrict__ steps,
    float* __restrict__ query_rotated,
    float* __restrict__ gate,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    unsigned long long row_head = blockIdx.x;
    unsigned long long row = row_head / heads;
    unsigned long long head = row_head - row * heads;
    if (row >= rows || threadIdx.x >= head_dim) return;
    __shared__ float values[256];
    __shared__ float squares[256];
    unsigned long long dim = threadIdx.x;
    unsigned long long query_base = row_head * head_dim;
    unsigned long long packed_base = query_base * 2ULL;
    float value = packed_query_gate[packed_base + dim];
    values[dim] = value;
    squares[dim] = value * value;
    gate[query_base + dim] = packed_query_gate[packed_base + head_dim + dim];
    __syncthreads();
    for (unsigned int stride = (unsigned int)head_dim >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) squares[threadIdx.x] += squares[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(squares[0] / (float)head_dim + epsilon);
    float normalized = values[dim] * inverse * query_norm[dim];
    if (dim < rope_dim) {
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long pair = dim < half ? dim : dim - half;
        float exponent = (float)(2ULL * pair) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(steps[row * 4ULL], pair) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        unsigned long long other_dim = dim < half ? dim + half : dim - half;
        float other = values[other_dim] * inverse * query_norm[other_dim];
        normalized = dim < half
            ? normalized * cosine - other * sine
            : normalized * cosine + other * sine;
    }
    query_rotated[query_base + dim] = normalized;
}

extern "C" __global__ void lokai_qwen4exp_qsa_prepare_index_query_rows_f32(
    const float* __restrict__ index_query,
    const float* __restrict__ index_query_norm,
    const unsigned int* __restrict__ steps,
    float* __restrict__ index_query_rotated,
    unsigned long long rows,
    unsigned long long index_heads,
    unsigned long long index_dim,
    unsigned long long rope_dim,
    float rope_theta,
    float epsilon
) {
    unsigned long long row_head = blockIdx.x;
    unsigned long long row = row_head / index_heads;
    if (row >= rows || threadIdx.x >= index_dim) return;
    __shared__ float values[128];
    __shared__ float squares[128];
    unsigned long long dim = threadIdx.x;
    unsigned long long base = row_head * index_dim;
    float value = index_query[base + dim];
    values[dim] = value;
    squares[dim] = value * value;
    __syncthreads();
    for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) squares[threadIdx.x] += squares[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(squares[0] / (float)index_dim + epsilon);
    float normalized = values[dim] * inverse * index_query_norm[dim];
    if (dim < rope_dim) {
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long pair = dim < half ? dim : dim - half;
        float exponent = (float)(2ULL * pair) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(steps[row * 4ULL], pair) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        unsigned long long other_dim = dim < half ? dim + half : dim - half;
        float other = values[other_dim] * inverse * index_query_norm[other_dim];
        normalized = dim < half
            ? normalized * cosine - other * sine
            : normalized * cosine + other * sine;
    }
    index_query_rotated[base + dim] = normalized;
}

extern "C" __global__ void lokai_qwen4exp_qsa_block_scores_rows_f32(
    const float* __restrict__ index_query_rotated,
    const float* __restrict__ index_key_cache,
    const float* __restrict__ index_key_norm,
    const unsigned int* __restrict__ steps,
    float* __restrict__ scores,
    unsigned long long rows,
    unsigned long long max_blocks,
    unsigned long long score_blocks,
    unsigned long long index_heads,
    unsigned long long index_dim,
    unsigned long long rope_dim,
    unsigned long long block_size,
    float rope_theta,
    float epsilon
) {
    unsigned long long row_block = blockIdx.x;
    unsigned long long row = row_block / score_blocks;
    unsigned long long block = row_block - row * score_blocks;
    if (row >= rows || block >= steps[row * 4ULL + 2ULL] || threadIdx.x >= index_dim) return;
    __shared__ float pooled[128];
    __shared__ float reduction[128];
    __shared__ float accumulated;
    unsigned long long dim = threadIdx.x;
    unsigned long long token_start = block * block_size;
    float value = 0.0f;
    for (unsigned long long key_row = 0; key_row < block_size; ++key_row) {
        value += index_key_cache[(token_start + key_row) * index_dim + dim] / (float)block_size;
    }
    pooled[dim] = value;
    reduction[dim] = value * value;
    if (threadIdx.x == 0) accumulated = 0.0f;
    __syncthreads();
    for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)index_dim + epsilon);
    // Match PB1: all norm readers must finish before shared scratch is reused.
    __syncthreads();
    float rotated = pooled[dim] * inverse * index_key_norm[dim];
    if (dim < rope_dim) {
        unsigned long long half = rope_dim / 2ULL;
        unsigned long long pair = dim < half ? dim : dim - half;
        float exponent = (float)(2ULL * pair) / (float)rope_dim;
        float angle = LOKAI_IMAGE_POSITION(token_start, pair) / powf(rope_theta, exponent);
        float cosine = cosf(angle);
        float sine = sinf(angle);
        unsigned long long other_dim = dim < half ? dim + half : dim - half;
        float other = pooled[other_dim] * inverse * index_key_norm[other_dim];
        rotated = dim < half
            ? rotated * cosine - other * sine
            : rotated * cosine + other * sine;
    }
    unsigned long long query_row_base = row * index_heads * index_dim;
    for (unsigned long long head = 0; head < index_heads; ++head) {
        reduction[dim] = index_query_rotated[query_row_base + head * index_dim + dim] * rotated;
        __syncthreads();
        for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
            if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) accumulated += fmaxf(reduction[0], 0.0f);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scores[row * max_blocks + block] = accumulated / sqrtf((float)index_dim);
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_cached_block_scores_rows_f32(
    const float* __restrict__ index_query_rotated,
    const float* __restrict__ block_key_cache,
    const unsigned int* __restrict__ steps,
    float* __restrict__ scores,
    unsigned long long rows,
    unsigned long long max_blocks,
    unsigned long long score_blocks,
    unsigned long long index_heads,
    unsigned long long index_dim
) {
    unsigned long long row_block = blockIdx.x;
    unsigned long long row = row_block / score_blocks;
    unsigned long long block = row_block - row * score_blocks;
    if (row >= rows || block >= steps[row * 4ULL + 2ULL] || threadIdx.x >= index_dim) return;
    unsigned long long dim = threadIdx.x;
    float rotated = block_key_cache[block * index_dim + dim];
    __shared__ float reduction[128];
    __shared__ float accumulated;
    if (threadIdx.x == 0) accumulated = 0.0F;
    __syncthreads();
    unsigned long long query_row_base = row * index_heads * index_dim;
    for (unsigned long long head = 0; head < index_heads; ++head) {
        reduction[dim] = index_query_rotated[query_row_base + head * index_dim + dim] * rotated;
        __syncthreads();
        for (unsigned int stride = (unsigned int)index_dim >> 1U; stride > 0U; stride >>= 1U) {
            if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) accumulated += fmaxf(reduction[0], 0.0F);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scores[row * max_blocks + block] = accumulated / sqrtf((float)index_dim);
    }
}

// One warp per score. Fold dimensions 64 and 32 before warp shuffles so the
// arithmetic tree exactly matches cached_block_scores_rows_f32 above.
__device__ __forceinline__ void lokai_qsa_cached_block_score_warp(
    const float* __restrict__ index_query_rotated,
    const float* __restrict__ block_key_cache,
    const unsigned int* __restrict__ steps,
    float* __restrict__ scores,
    unsigned long long rows,
    unsigned long long max_blocks,
    unsigned long long score_blocks,
    unsigned long long index_heads,
    unsigned long long index_dim, unsigned long long row, unsigned long long block
) {
    const unsigned int lane = threadIdx.x & 31U;
    if (index_dim != 128ULL || blockDim.x != 128U || score_blocks == 0ULL) return;
    if (row >= rows || block >= steps[row * 4ULL + 2ULL]) return;
    const float* key = block_key_cache + block * 128ULL + lane;
    const float k0 = key[0], k1 = key[32], k2 = key[64], k3 = key[96];
    float accumulated = 0.0F;
    for (unsigned long long head = 0; head < index_heads; ++head) {
        const float* query = index_query_rotated + (row * index_heads + head) * 128ULL + lane;
        const float a = __fadd_rn(__fmul_rn(query[0], k0), __fmul_rn(query[64], k2));
        const float b = __fadd_rn(__fmul_rn(query[32], k1), __fmul_rn(query[96], k3));
        float value = __fadd_rn(a, b);
        for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
            const float other = __shfl_down_sync(0xffffffffU, value, stride);
            if (lane < stride) value = __fadd_rn(value, other);
        }
        if (lane == 0U) accumulated = __fadd_rn(accumulated, fmaxf(value, 0.0F));
    }
    if (lane == 0U) scores[row * max_blocks + block] = accumulated / sqrtf((float)index_dim);
}

extern "C" __global__ void lokai_qwen4exp_qsa_cached_block_scores_rows_warp_f32(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    if (score_blocks == 0ULL) return;
    unsigned long long index = (unsigned long long)blockIdx.x * 4ULL + (threadIdx.x >> 5U);
    lokai_qsa_cached_block_score_warp(query, keys, steps, scores, rows, max_blocks,
        score_blocks, heads, dim, index / score_blocks, index % score_blocks);
}

// Four adjacent queries reuse each key block; eight consecutive blocks reuse
// those queries within a CTA. Dot products and their reduction tree are unchanged.
extern "C" __global__ void lokai_qwen4exp_qsa_cached_block_scores_rows_tiled_f32(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    if (rows == 0ULL || score_blocks == 0ULL) return;
    unsigned long long query_tiles = (rows + 3ULL) / 4ULL;
    unsigned long long row = (blockIdx.x % query_tiles) * 4ULL + (threadIdx.x >> 5U);
    unsigned long long start = (blockIdx.x / query_tiles) * 8ULL;
    if (row >= rows || dim != 128ULL || blockDim.x != 128U) return;
    unsigned long long complete = steps[row * 4ULL + 2ULL];
    if (start >= complete) return;
    unsigned int lane = threadIdx.x & 31U;
    float k0[8], k1[8], k2[8], k3[8], accumulated[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        unsigned long long block = start + b;
        bool active = block < complete && block < score_blocks;
        const float* key = keys + block * 128ULL + lane;
        k0[b] = active ? key[0] : 0.0F;
        k1[b] = active ? key[32] : 0.0F;
        k2[b] = active ? key[64] : 0.0F;
        k3[b] = active ? key[96] : 0.0F;
        accumulated[b] = 0.0F;
    }
    for (unsigned long long head = 0; head < heads; ++head) {
        const float* q = query + (row * heads + head) * 128ULL + lane;
        const float q0 = q[0], q1 = q[32], q2 = q[64], q3 = q[96];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (start + b >= complete || start + b >= score_blocks) continue;
            const float a = __fadd_rn(__fmul_rn(q0, k0[b]), __fmul_rn(q2, k2[b]));
            const float c = __fadd_rn(__fmul_rn(q1, k1[b]), __fmul_rn(q3, k3[b]));
            float value = __fadd_rn(a, c);
            for (unsigned int stride = 16U; stride > 0U; stride >>= 1U) {
                const float other = __shfl_down_sync(0xffffffffU, value, stride);
                if (lane < stride) value = __fadd_rn(value, other);
            }
            if (lane == 0U) accumulated[b] = __fadd_rn(accumulated[b], fmaxf(value, 0.0F));
        }
    }
    if (lane == 0U) {
        #pragma unroll
        for (int b = 0; b < 8; ++b)
            if (start + b < complete && start + b < score_blocks)
                scores[row * max_blocks + start + b] = accumulated[b] / sqrtf((float)dim);
    }
}

// Four index heads per query form the 16 rows of a tensor-core tile. Split
// operands into TF32 high/residual parts and retain the three leading products;
// this is explicitly a different numerical path, not the exact F32 oracle.
template <bool Prepacked, unsigned int QueryGroups = 1>
static __device__ __forceinline__ void lokai_qsa_block_scores_tf32x3(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim,
    const float2* packed_query, const float2* packed_keys
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (rows == 0ULL || score_blocks == 0ULL || heads != 4ULL || dim != 128ULL || blockDim.x != 128U) return;
    constexpr unsigned int queries_per_tile = 4U * QueryGroups;
    const unsigned long long query_tiles = (rows + queries_per_tile - 1ULL) / queries_per_tile;
    const unsigned long long query_base = (blockIdx.x % query_tiles) * queries_per_tile;
    const unsigned long long block_base = (blockIdx.x / query_tiles) * 64ULL;
    // Positions are increasing within a prompt tile. A CTA entirely past the
    // last query's causal prefix would only compute scores nobody can read.
    const unsigned long long last_query = min(query_base + queries_per_tile - 1ULL, rows - 1ULL);
    if (block_base >= steps[last_query * 4ULL + 2ULL]) return;
    const unsigned int warp = threadIdx.x >> 5U;
    __shared__ __align__(32) float q_hi[QueryGroups * 16 * 16], q_lo[QueryGroups * 16 * 16];
    __shared__ __align__(32) float k_hi[64 * 16], k_lo[64 * 16];
    __shared__ __align__(32) float products[QueryGroups * 4 * 16 * 16];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 8, float> acc[QueryGroups];
    #pragma unroll
    for (unsigned int group = 0; group < QueryGroups; ++group)
        nvcuda::wmma::fill_fragment(acc[group], 0.0F);
    for (unsigned int k_base = 0; k_base < 128U; k_base += 16U) {
        for (unsigned int i = threadIdx.x; i < QueryGroups * 16U * 16U; i += 128U) {
            const unsigned long long row_head = query_base * 4ULL + i / 16U;
            const auto offset = row_head * 128ULL + k_base + i % 16U;
            if (Prepacked) {
                const float2 pair = row_head < rows * 4ULL ? packed_query[offset] : make_float2(0.0F, 0.0F);
                q_hi[i] = pair.x;
                q_lo[i] = pair.y;
            } else {
                const float value = row_head < rows * 4ULL ? query[offset] : 0.0F;
                const float high = nvcuda::wmma::__float_to_tf32(value);
                q_hi[i] = high;
                q_lo[i] = nvcuda::wmma::__float_to_tf32(__fsub_rn(value, high));
            }
        }
        for (unsigned int i = threadIdx.x; i < 64U * 16U; i += 128U) {
            const unsigned long long block = block_base + i / 16U;
            const auto offset = block * 128ULL + k_base + i % 16U;
            if (Prepacked) {
                const float2 pair = block < score_blocks ? packed_keys[offset] : make_float2(0.0F, 0.0F);
                k_hi[i] = pair.x;
                k_lo[i] = pair.y;
            } else {
                const float value = block < score_blocks ? keys[offset] : 0.0F;
                const float high = nvcuda::wmma::__float_to_tf32(value);
                k_hi[i] = high;
                k_lo[i] = nvcuda::wmma::__float_to_tf32(__fsub_rn(value, high));
            }
        }
        __syncthreads();
        for (unsigned int k = 0; k < 16U; k += 8U) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 8,
                nvcuda::wmma::precision::tf32, nvcuda::wmma::row_major> ah, al;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 8,
                nvcuda::wmma::precision::tf32, nvcuda::wmma::col_major> bh, bl;
            nvcuda::wmma::load_matrix_sync(bh, k_hi + warp * 16U * 16U + k, 16);
            nvcuda::wmma::load_matrix_sync(bl, k_lo + warp * 16U * 16U + k, 16);
            #pragma unroll
            for (unsigned int group = 0; group < QueryGroups; ++group) {
                nvcuda::wmma::load_matrix_sync(ah, q_hi + group * 256U + k, 16);
                nvcuda::wmma::load_matrix_sync(al, q_lo + group * 256U + k, 16);
                nvcuda::wmma::mma_sync(acc[group], al, bh, acc[group]);
                nvcuda::wmma::mma_sync(acc[group], ah, bl, acc[group]);
                nvcuda::wmma::mma_sync(acc[group], ah, bh, acc[group]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned int group = 0; group < QueryGroups; ++group)
        nvcuda::wmma::store_matrix_sync(products + group * 1024U + warp * 256U,
            acc[group], 16, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < queries_per_tile * 64U; i += 128U) {
        const unsigned long long row = query_base + i / 64U;
        const unsigned long long block = block_base + i % 64U;
        if (row >= rows || block >= score_blocks || block >= steps[row * 4ULL + 2ULL]) continue;
        const unsigned int column = i % 16U;
        const unsigned int tile = (i % 64U) / 16U;
        const unsigned int group_base = (i / 256U) * 1024U;
        float value = 0.0F;
        #pragma unroll
        for (unsigned int head = 0; head < 4U; ++head)
            value = __fadd_rn(value, fmaxf(products[group_base + tile * 256U
                + (((i / 64U) % 4U) * 4U + head) * 16U + column], 0.0F));
        scores[row * max_blocks + block] = value / sqrtf(128.0F);
    }
#endif
}

extern "C" __global__ void lokai_qwen4exp_qsa_cached_block_scores_rows_tf32x3(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    lokai_qsa_block_scores_tf32x3<false>(query, keys, steps, scores, rows, max_blocks,
        score_blocks, heads, dim, nullptr, nullptr);
}

extern "C" __global__ void lokai_qwen4exp_qsa_cached_block_scores_rows_tf32x3_wide(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    lokai_qsa_block_scores_tf32x3<false, 2>(query, keys, steps, scores, rows, max_blocks,
        score_blocks, heads, dim, nullptr, nullptr);
}

// Each warp reuses four query heads per row across 16 or 32 pooled keys.
// Keep the same TF32 residual, high-low, high-high accumulation order as WMMA.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void lokai_qsa_score_mma(
    float (&d)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]
) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ void lokai_qsa_split_tf32(
    float value, unsigned int& hi, unsigned int& lo
) {
    const float h = nvcuda::wmma::__float_to_tf32(value);
    hi = __float_as_uint(h);
    lo = __float_as_uint(nvcuda::wmma::__float_to_tf32(__fsub_rn(value, h)));
}
#endif

template <unsigned int Groups, unsigned int KeyGroups = 2>
static __device__ __forceinline__ void lokai_qsa_score_registers(
    const float* __restrict__ query, const float* __restrict__ keys,
    const unsigned int* __restrict__ steps, float* __restrict__ scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (!rows || !score_blocks || heads != 4 || dim != 128 || blockDim.x != 128) return;
    constexpr unsigned int tile_rows = 4U * Groups;
    const unsigned int tiles = (unsigned int)((rows + tile_rows - 1) / tile_rows);
    const unsigned int start = (blockIdx.x % tiles) * tile_rows;
    constexpr unsigned int warp_keys = KeyGroups * 8U;
    const unsigned int key0 = ((blockIdx.x / tiles) * 4U + (threadIdx.x >> 5)) * warp_keys;
    const unsigned int last = (unsigned int)min(rows - 1, (unsigned long long)start + tile_rows - 1);
    if (key0 >= steps[last * 4U + 2]) return;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int g = lane >> 2U, col = lane & 3U;
    float accum[Groups][KeyGroups][4] = {};
    #pragma unroll 2
    for (unsigned int k = 0; k < 128; k += 8) {
        unsigned int bh[KeyGroups][2], bl[KeyGroups][2];
        #pragma unroll
        for (unsigned int j = 0; j < KeyGroups; ++j) {
            const unsigned int b = key0 + 8U * j + g;
            #pragma unroll
            for (unsigned int e = 0; e < 2; ++e) {
                const float v = b < score_blocks ? keys[b * 128ULL + k + col + e * 4] : 0.0f;
                lokai_qsa_split_tf32(v, bh[j][e], bl[j][e]);
            }
        }
        #pragma unroll
        for (unsigned int t = 0; t < Groups; ++t) {
            unsigned int ah[4], al[4];
            #pragma unroll
            for (unsigned int e = 0; e < 4; ++e) {
                const unsigned int h = start * 4U + t * 16U + g + (e & 1U) * 8U;
                const float v = h < rows * 4 ? query[h * 128ULL + k + col + (e >> 1) * 4] : 0.0f;
                lokai_qsa_split_tf32(v, ah[e], al[e]);
            }
            #pragma unroll
            for (unsigned int j = 0; j < KeyGroups; ++j) {
                lokai_qsa_score_mma(accum[t][j], al, bh[j]);
                lokai_qsa_score_mma(accum[t][j], ah, bl[j]);
                lokai_qsa_score_mma(accum[t][j], ah, bh[j]);
            }
        }
    }
    // Four adjacent groups are the four heads of one row. Add in model order,
    // not a tree reduction, to keep rank ties and subsequent routing stable.
    #pragma unroll
    for (unsigned int t = 0; t < Groups; ++t) {
        #pragma unroll
        for (unsigned int j = 0; j < KeyGroups; ++j) {
            #pragma unroll
            for (unsigned int e = 0; e < 4; ++e) {
                const float v = fmaxf(accum[t][j][e], 0.0f);
                const float v1 = __shfl_down_sync(0xffffffffU, v, 4);
                const float v2 = __shfl_down_sync(0xffffffffU, v, 8);
                const float v3 = __shfl_down_sync(0xffffffffU, v, 12);
                const unsigned int row = start + t * 4U + (g >> 2U) + (e >> 1) * 2U;
                const unsigned int b = key0 + j * 8U + col * 2U + (e & 1U);
                if ((g & 3U) == 0 && row < rows && b < score_blocks && b < steps[row * 4U + 2]) {
                    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(v, v1), v2), v3);
                    scores[row * max_blocks + b] = sum / sqrtf(128.0f);
                }
            }
        }
    }
#endif
}

extern "C" __global__ void lokai_qwen4exp_qsa_scores_register8(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    lokai_qsa_score_registers<2>(query, keys, steps, scores, rows, max_blocks, score_blocks, heads, dim);
}

extern "C" __global__ void lokai_qwen4exp_qsa_scores_register16(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    lokai_qsa_score_registers<4>(query, keys, steps, scores, rows, max_blocks, score_blocks, heads, dim);
}

extern "C" __global__ void lokai_qwen4exp_qsa_scores_register8x32(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    lokai_qsa_score_registers<2, 4>(query, keys, steps, scores, rows, max_blocks, score_blocks, heads, dim);
}

extern "C" __global__ void lokai_qwen4exp_qsa_scores_register16x32(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    lokai_qsa_score_registers<4, 4>(query, keys, steps, scores, rows, max_blocks, score_blocks, heads, dim);
}

extern "C" __global__ void lokai_qwen4exp_qsa_prepare_tf32x3_operands(
    const float* query, const float* keys, float2* packed,
    unsigned long long query_values, unsigned long long key_values
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < query_values + key_values; i += (unsigned long long)blockDim.x * gridDim.x) {
        const float value = i < query_values ? query[i] : keys[i - query_values];
        const float high = nvcuda::wmma::__float_to_tf32(value);
        packed[i] = make_float2(high, nvcuda::wmma::__float_to_tf32(__fsub_rn(value, high)));
    }
#endif
}

extern "C" __global__ void lokai_qwen4exp_qsa_cached_block_scores_rows_prepacked_tf32x3(
    const float2* query, const float2* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
    lokai_qsa_block_scores_tf32x3<true>(nullptr, nullptr, steps, scores, rows, max_blocks,
        score_blocks, heads, dim, query, keys);
}

// The three-product BF16 split halves the number of MMA instructions relative
// to k8 TF32x3. The residual terms preserve more of the source query/key than
// a single BF16 product; the low-low product is still deliberately omitted.
extern "C" __global__ void lokai_qwen4exp_qsa_cached_block_scores_rows_bf16x3(
    const float* query, const float* keys, const unsigned int* steps, float* scores,
    unsigned long long rows, unsigned long long max_blocks, unsigned long long score_blocks,
    unsigned long long heads, unsigned long long dim
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (!rows || !score_blocks || heads != 4ULL || dim != 128ULL || blockDim.x != 128U) return;
    const unsigned long long query_tiles = (rows + 3ULL) / 4ULL;
    const unsigned long long query_base = (blockIdx.x % query_tiles) * 4ULL;
    const unsigned long long block_base = (blockIdx.x / query_tiles) * 64ULL;
    const unsigned long long last_query = min(query_base + 3ULL, rows - 1ULL);
    const unsigned long long causal_blocks = min(score_blocks, (unsigned long long)steps[last_query * 4ULL + 2ULL]);
    if (block_base >= causal_blocks) return;
    const unsigned int warp = threadIdx.x >> 5U;
    __shared__ __align__(32) __nv_bfloat16 q_hi[16 * 16], q_lo[16 * 16];
    __shared__ __align__(32) __nv_bfloat16 k_hi[64 * 16], k_lo[64 * 16];
    __shared__ __align__(32) float products[4 * 16 * 16];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
    nvcuda::wmma::fill_fragment(acc, 0.0F);
    for (unsigned int k = 0; k < 128U; k += 16U) {
        for (unsigned int i = threadIdx.x; i < 16U * 16U; i += 128U) {
            const unsigned long long row_head = query_base * 4ULL + i / 16U;
            const float value = row_head < rows * 4ULL ? query[row_head * 128ULL + k + i % 16U] : 0.0F;
            const __nv_bfloat16 high = __float2bfloat16_rn(value);
            q_hi[i] = high;
            q_lo[i] = __float2bfloat16_rn(__fsub_rn(value, __bfloat162float(high)));
        }
        for (unsigned int i = threadIdx.x; i < 64U * 16U; i += 128U) {
            const unsigned long long block = block_base + i / 16U;
            const float value = block < causal_blocks ? keys[block * 128ULL + k + i % 16U] : 0.0F;
            const __nv_bfloat16 high = __float2bfloat16_rn(value);
            k_hi[i] = high;
            k_lo[i] = __float2bfloat16_rn(__fsub_rn(value, __bfloat162float(high)));
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> ah, al;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> bh, bl;
        nvcuda::wmma::load_matrix_sync(ah, q_hi, 16);
        nvcuda::wmma::load_matrix_sync(al, q_lo, 16);
        nvcuda::wmma::load_matrix_sync(bh, k_hi + warp * 256U, 16);
        nvcuda::wmma::load_matrix_sync(bl, k_lo + warp * 256U, 16);
        nvcuda::wmma::mma_sync(acc, al, bh, acc);
        nvcuda::wmma::mma_sync(acc, ah, bl, acc);
        nvcuda::wmma::mma_sync(acc, ah, bh, acc);
        __syncthreads();
    }
    nvcuda::wmma::store_matrix_sync(products + warp * 256U, acc, 16, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < 4U * 64U; i += 128U) {
        const unsigned long long row = query_base + i / 64U;
        const unsigned long long block = block_base + i % 64U;
        if (row >= rows || block >= score_blocks || block >= steps[row * 4ULL + 2ULL]) continue;
        const unsigned int column = i % 16U;
        const unsigned int warp_tile = (i % 64U) / 16U;
        float value = 0.0F;
        #pragma unroll
        for (unsigned int head = 0; head < 4U; ++head)
            value = __fadd_rn(value, fmaxf(products[warp_tile * 256U + ((i / 64U) * 4U + head) * 16U + column], 0.0F));
        scores[row * max_blocks + block] = value / sqrtf(128.0F);
    }
#endif
}

// Retained as an independent device oracle, not the production prompt route.
extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_rows_serial_f32(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ steps,
    float* __restrict__ selected_scores,
    unsigned int* __restrict__ selected_blocks,
    unsigned int* __restrict__ selected_ids,
    unsigned int* __restrict__ selected_count,
    unsigned long long rows,
    unsigned long long max_blocks,
    unsigned long long selection_capacity,
    unsigned long long block_size,
    unsigned long long block_top_k
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows || threadIdx.x >= block_top_k) return;
    const unsigned int* step = steps + row * 4ULL;
    const float* row_scores = scores + row * max_blocks;
    float* row_selected_scores = selected_scores + row * block_top_k;
    unsigned int* row_selected_blocks = selected_blocks + row * block_top_k;
    unsigned int* row_selected_ids = selected_ids + row * selection_capacity;
    unsigned int complete_blocks = step[2];
    unsigned int keep = complete_blocks < block_top_k
        ? complete_blocks
        : (unsigned int)block_top_k;
    if (threadIdx.x == 0) {
        unsigned int count = 0;
        for (unsigned int block = 0; block < complete_blocks; ++block) {
            float score = row_scores[block];
            if (count < keep) {
                unsigned int cursor = count++;
                row_selected_scores[cursor] = score;
                row_selected_blocks[cursor] = block;
                while (cursor > 0) {
                    unsigned int parent = (cursor - 1U) >> 1U;
                    if (!lokai_qsa_worse(
                        row_selected_scores[cursor],
                        row_selected_blocks[cursor],
                        row_selected_scores[parent],
                        row_selected_blocks[parent]
                    )) break;
                    float swap_score = row_selected_scores[parent];
                    unsigned int swap_block = row_selected_blocks[parent];
                    row_selected_scores[parent] = row_selected_scores[cursor];
                    row_selected_blocks[parent] = row_selected_blocks[cursor];
                    row_selected_scores[cursor] = swap_score;
                    row_selected_blocks[cursor] = swap_block;
                    cursor = parent;
                }
            } else if (keep > 0 && lokai_qsa_better(
                score,
                block,
                row_selected_scores[0],
                row_selected_blocks[0]
            )) {
                row_selected_scores[0] = score;
                row_selected_blocks[0] = block;
                unsigned int cursor = 0;
                while (true) {
                    unsigned int left = cursor * 2U + 1U;
                    if (left >= keep) break;
                    unsigned int right = left + 1U;
                    unsigned int worse_child = left;
                    if (right < keep && lokai_qsa_worse(
                        row_selected_scores[right],
                        row_selected_blocks[right],
                        row_selected_scores[left],
                        row_selected_blocks[left]
                    )) worse_child = right;
                    if (!lokai_qsa_worse(
                        row_selected_scores[worse_child],
                        row_selected_blocks[worse_child],
                        row_selected_scores[cursor],
                        row_selected_blocks[cursor]
                    )) break;
                    float swap_score = row_selected_scores[cursor];
                    unsigned int swap_block = row_selected_blocks[cursor];
                    row_selected_scores[cursor] = row_selected_scores[worse_child];
                    row_selected_blocks[cursor] = row_selected_blocks[worse_child];
                    row_selected_scores[worse_child] = swap_score;
                    row_selected_blocks[worse_child] = swap_block;
                    cursor = worse_child;
                }
            }
        }
    }
    __syncthreads();

    unsigned int lane = threadIdx.x;
    if (lane >= keep) row_selected_blocks[lane] = 0xffffffffU;
    __syncthreads();
    for (unsigned int width = 2U; width <= block_top_k; width <<= 1U) {
        for (unsigned int stride = width >> 1U; stride > 0U; stride >>= 1U) {
            unsigned int other = lane ^ stride;
            if (other > lane) {
                unsigned int left = row_selected_blocks[lane];
                unsigned int right = row_selected_blocks[other];
                bool ascending = (lane & width) == 0U;
                if ((ascending && left > right) || (!ascending && left < right)) {
                    row_selected_blocks[lane] = right;
                    row_selected_blocks[other] = left;
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        unsigned int output = 0;
        for (unsigned int i = 0; i < keep; ++i) {
            unsigned int start = row_selected_blocks[i] * (unsigned int)block_size;
            for (unsigned int offset = 0; offset < block_size; ++offset) {
                row_selected_ids[output++] = start + offset;
            }
        }
        unsigned int tail_start = complete_blocks * (unsigned int)block_size;
        for (unsigned int token = tail_start; token < step[1]; ++token) {
            row_selected_ids[output++] = token;
        }
        selected_count[row] = output;
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_rows_f32(
    const float* scores, const unsigned int* steps, float* selected_scores,
    unsigned int* selected_blocks, unsigned int* selected_ids,
    unsigned int* selected_count, unsigned long long rows,
    unsigned long long max_blocks, unsigned long long selection_capacity,
    unsigned long long block_size, unsigned long long block_top_k
) {
    const unsigned long long row = blockIdx.x;
    if (row >= rows) return;
    lokai_qsa_select_blocks_parallel(scores + row * max_blocks, steps + row * 4ULL,
        selected_scores + row * block_top_k, selected_blocks + row * block_top_k,
        selected_ids + row * selection_capacity, selected_count + row,
        block_size, block_top_k);
}

extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_rows_wide_radix_f32(
    const float* scores, const unsigned int* steps, float* selected_scores,
    unsigned int* selected_blocks, unsigned int* selected_ids,
    unsigned int* selected_count, unsigned long long rows,
    unsigned long long max_blocks, unsigned long long selection_capacity,
    unsigned long long block_size, unsigned long long block_top_k
) {
    const unsigned long long row = blockIdx.x;
    if (row >= rows || (blockDim.x & 31U) != 0U) return;
    lokai_qsa_select_blocks_parallel<true>(scores + row * max_blocks, steps + row * 4ULL,
        selected_scores + row * block_top_k, selected_blocks + row * block_top_k,
        selected_ids + row * selection_capacity, selected_count + row,
        block_size, block_top_k);
}

extern "C" __global__ void lokai_qwen4exp_qsa_select_blocks_rows_compact_radix_f32(
    const float* scores, const unsigned int* steps, float* selected_scores,
    unsigned int* selected_blocks, unsigned int* selected_ids,
    unsigned int* selected_count, unsigned long long rows,
    unsigned long long max_blocks, unsigned long long selection_capacity,
    unsigned long long block_size, unsigned long long block_top_k
) {
    const unsigned long long row = blockIdx.x;
    if (row >= rows || (blockDim.x & 31U) != 0U) return;
    lokai_qsa_select_blocks_parallel<true, 0, true>(scores + row * max_blocks, steps + row * 4ULL,
        selected_scores + row * block_top_k, selected_blocks + row * block_top_k,
        selected_ids + row * selection_capacity, selected_count + row, block_size, block_top_k);
}

extern "C" __global__ void lokai_qwen4exp_qsa_sparse_logits_rows_f32(
    const float* __restrict__ query_rotated,
    const float* __restrict__ key_cache,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_count,
    float* __restrict__ logits,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long selection_capacity
) {
    unsigned long long row_head = blockIdx.x;
    unsigned long long row = row_head / heads;
    unsigned long long head = row_head - row * heads;
    if (row >= rows) return;
    unsigned int count = selected_count[row];
    const unsigned int* row_selected_ids = selected_ids + row * selection_capacity;
    unsigned long long groups = heads / kv_heads;
    unsigned long long kv_head = head / groups;
    float scale = rsqrtf((float)head_dim);
    unsigned long long query_base = row_head * head_dim;
    unsigned long long logits_base = row_head * selection_capacity;
    for (unsigned int selected = threadIdx.x; selected < count; selected += blockDim.x) {
        unsigned int token = row_selected_ids[selected];
        unsigned long long key_base = ((unsigned long long)token * kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (unsigned long long dim = 0; dim < head_dim; ++dim) {
            score += query_rotated[query_base + dim] * key_cache[key_base + dim];
        }
        logits[logits_base + selected] = score * scale;
    }
}

extern "C" __global__ void lokai_qwen4exp_qsa_sparse_output_rows_gated_f32(
    float* __restrict__ logits,
    const float* __restrict__ value_cache,
    const float* __restrict__ gate,
    const unsigned int* __restrict__ selected_ids,
    const unsigned int* __restrict__ selected_count,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long selection_capacity
) {
    unsigned long long row_head = blockIdx.x;
    unsigned long long row = row_head / heads;
    unsigned long long head = row_head - row * heads;
    if (row >= rows || threadIdx.x >= head_dim) return;
    __shared__ float reduction[256];
    unsigned int count = selected_count[row];
    const unsigned int* row_selected_ids = selected_ids + row * selection_capacity;
    unsigned long long logits_base = row_head * selection_capacity;
    float local_maximum = -3.402823466e+38F;
    for (unsigned int selected = threadIdx.x; selected < count; selected += blockDim.x) {
        local_maximum = fmaxf(local_maximum, logits[logits_base + selected]);
    }
    reduction[threadIdx.x] = local_maximum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) reduction[threadIdx.x] = fmaxf(
            reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        __syncthreads();
    }
    float maximum = reduction[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (unsigned int selected = threadIdx.x; selected < count; selected += blockDim.x) {
        local_sum += expf(logits[logits_base + selected] - maximum);
    }
    reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    float denominator = reduction[0];
    // Every output dimension uses the same softmax probability. Materialize it
    // once in the logits workspace instead of evaluating expf once per
    // dimension (256 times for the qualified Qwen3.8 shape).
    for (unsigned int selected = threadIdx.x; selected < count; selected += blockDim.x) {
        logits[logits_base + selected] =
            expf(logits[logits_base + selected] - maximum) / denominator;
    }
    __syncthreads();
    unsigned long long groups = heads / kv_heads;
    unsigned long long kv_head = head / groups;
    unsigned long long dim = threadIdx.x;
    float value = 0.0f;
    for (unsigned int selected = 0; selected < count; ++selected) {
        unsigned int token = row_selected_ids[selected];
        unsigned long long value_base = ((unsigned long long)token * kv_heads + kv_head) * head_dim;
        value += logits[logits_base + selected] * value_cache[value_base + dim];
    }
    unsigned long long output_base = row_head * head_dim;
    float gate_value = fminf(fmaxf(gate[output_base + dim], -60.0f), 60.0f);
    output[output_base + dim] = value / (1.0f + expf(-gate_value));
}
