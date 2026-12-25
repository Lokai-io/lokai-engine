// Exact Q4 token-boundary helpers. The Q4 decoder is supplied by the
// projection source compiled immediately before this file.

extern "C" __global__ void lokai_q4_token_embedding_f32(
    const unsigned char* __restrict__ payload,
    unsigned long long token_id,
    float* __restrict__ out,
    unsigned long long vocab,
    unsigned long long hidden
) {
    if (payload == 0 || out == 0 || token_id >= vocab || hidden == 0ULL) {
        return;
    }
    for (unsigned long long col = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         col < hidden;
         col += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long linear = token_id * hidden + col;
        out[col] = lokai_mlf_q4_k_value(
            payload,
            (linear >> 8) * 144ULL,
            (unsigned int)(linear & 255ULL)
        );
    }
}

// Publish one row from a row-major BF16 embedding table into the F32 hidden
// stream without a host conversion or materialization boundary.
extern "C" __global__ void lokai_bf16_token_embedding_f32(
    const unsigned short* __restrict__ payload,
    unsigned long long token_id,
    float* __restrict__ out,
    unsigned long long vocab,
    unsigned long long hidden
) {
    if (payload == 0 || out == 0 || token_id >= vocab || hidden == 0ULL) {
        return;
    }
    for (unsigned long long col = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         col < hidden;
         col += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long linear = token_id * hidden + col;
        unsigned int bits = ((unsigned int)payload[linear]) << 16;
        out[col] = __uint_as_float(bits);
    }
}

extern "C" __global__ void lokai_q4_token_io_zero_u64(
    unsigned long long* __restrict__ value
) {
    if (threadIdx.x == 0U && blockIdx.x == 0U && value != 0) {
        *value = 0ULL;
    }
}

extern "C" __global__ void lokai_q4_output_head_rowmajor_topk_inplace_f32(
    float* __restrict__ values,
    const long long* __restrict__ source_idxs,
    float* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long* __restrict__ nonfinite_count,
    unsigned long long rows,
    unsigned long long input_cols,
    unsigned long long segment_cols,
    unsigned long long k_eff,
    int check_nonfinite
) {
    __shared__ float best_vals[256];
    __shared__ unsigned long long best_idxs[256];
    __shared__ unsigned long long best_positions[256];

    unsigned long long segments_per_row = (input_cols + segment_cols - 1ULL) / segment_cols;
    unsigned long long block = (unsigned long long)blockIdx.x;
    unsigned long long row = block / segments_per_row;
    unsigned long long segment = block - row * segments_per_row;
    if (values == 0 || out_vals == 0 || out_idxs == 0 || nonfinite_count == 0 ||
        row >= rows || input_cols == 0ULL || segment_cols == 0ULL ||
        k_eff == 0ULL || k_eff > 256ULL || blockDim.x != 256U) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned long long row_base = row * input_cols;
    unsigned long long segment_start = segment * segment_cols;
    unsigned long long segment_end = segment_start + segment_cols;
    if (segment_end > input_cols) {
        segment_end = input_cols;
    }
    for (unsigned long long rank = 0ULL; rank < k_eff; ++rank) {
        float best = -3.4028234663852886e38f;
        unsigned long long best_i = 18446744073709551615ULL;
        unsigned long long best_pos = 18446744073709551615ULL;
        for (unsigned long long col = segment_start + (unsigned long long)tid;
             col < segment_end;
             col += (unsigned long long)blockDim.x) {
            float value = values[row_base + col];
            unsigned long long source_i = source_idxs == 0
                ? col
                : (unsigned long long)source_idxs[row_base + col];
            if (rank == 0ULL && check_nonfinite != 0 && !isfinite(value)) {
                atomicAdd(nonfinite_count, 1ULL);
            }
            if (value > best || (value == best && source_i < best_i)) {
                best = value;
                best_i = source_i;
                best_pos = col;
            }
        }

        best_vals[tid] = best;
        best_idxs[tid] = best_i;
        best_positions[tid] = best_pos;
        __syncthreads();

        for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1) {
            if (tid < stride) {
                float other = best_vals[tid + stride];
                unsigned long long other_i = best_idxs[tid + stride];
                float current = best_vals[tid];
                unsigned long long current_i = best_idxs[tid];
                if (other > current || (other == current && other_i < current_i)) {
                    best_vals[tid] = other;
                    best_idxs[tid] = other_i;
                    best_positions[tid] = best_positions[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0U) {
            unsigned long long destination = block * k_eff + rank;
            out_vals[destination] = best_vals[0];
            out_idxs[destination] = (long long)best_idxs[0];
            if (best_positions[0] != 18446744073709551615ULL) {
                values[row_base + best_positions[0]] = -3.4028234663852886e38f;
            }
        }
        __syncthreads();
    }
}
