__device__ __forceinline__ float lokai_norm_scaled_at(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    unsigned long long row_base,
    unsigned long long scale_row,
    unsigned long long col,
    unsigned long long x_s1,
    unsigned long long scale_s0,
    unsigned long long scale_s1,
    float inv,
    int use_scale
) {
    float v = x[row_base + col * x_s1] * inv;
    if (use_scale != 0 && scale != 0) {
        v *= scale[scale_row * scale_s0 + col * scale_s1];
    }
    return v;
}

extern "C" __global__ void lokai_flux_qk_rmsnorm_rope_pair_scope2_f32(
    const float* __restrict__ q0,
    const float* __restrict__ q0_scale,
    float* __restrict__ q0_out,
    const float* __restrict__ k0,
    const float* __restrict__ k0_scale,
    float* __restrict__ k0_out,
    const float* __restrict__ cos0,
    const float* __restrict__ sin0,
    const float* __restrict__ q1,
    const float* __restrict__ q1_scale,
    float* __restrict__ q1_out,
    const float* __restrict__ k1,
    const float* __restrict__ k1_scale,
    float* __restrict__ k1_out,
    const float* __restrict__ cos1,
    const float* __restrict__ sin1,
    unsigned long long q0_rows,
    unsigned long long k0_rows,
    unsigned long long q1_rows,
    unsigned long long k1_rows,
    unsigned long long cols,
    unsigned long long q0_s0,
    unsigned long long q0_s1,
    unsigned long long k0_s0,
    unsigned long long k0_s1,
    unsigned long long q1_s0,
    unsigned long long q1_s1,
    unsigned long long k1_s0,
    unsigned long long k1_s1,
    unsigned long long q0_scale_rows,
    unsigned long long q0_scale_s0,
    unsigned long long q0_scale_s1,
    unsigned long long k0_scale_rows,
    unsigned long long k0_scale_s0,
    unsigned long long k0_scale_s1,
    unsigned long long q1_scale_rows,
    unsigned long long q1_scale_s0,
    unsigned long long q1_scale_s1,
    unsigned long long k1_scale_rows,
    unsigned long long k1_scale_s0,
    unsigned long long k1_scale_s1,
    unsigned long long q0_rows_per_batch,
    unsigned long long k0_rows_per_batch,
    unsigned long long q1_rows_per_batch,
    unsigned long long k1_rows_per_batch,
    unsigned long long trig0_rows,
    unsigned long long trig1_rows,
    unsigned long long cos0_s0,
    unsigned long long cos0_s1,
    unsigned long long sin0_s0,
    unsigned long long sin0_s1,
    unsigned long long cos1_s0,
    unsigned long long cos1_s1,
    unsigned long long sin1_s0,
    unsigned long long sin1_s1,
    unsigned long long rope_offset,
    unsigned long long rot_dim,
    float eps,
    int split_mode,
    int use_q0_scale,
    int use_k0_scale,
    int use_q1_scale,
    int use_k1_scale
) {
    if (cols == 0 || rot_dim < 2) {
        return;
    }
    __shared__ float sum_buf[256];
    unsigned long long q0_end = q0_rows;
    unsigned long long k0_end = q0_end + k0_rows;
    unsigned long long q1_end = k0_end + q1_rows;
    unsigned long long total_rows = q1_end + k1_rows;
    for (unsigned long long global_row = blockIdx.x; global_row < total_rows; global_row += gridDim.x) {
        bool is_q = true;
        bool scope1 = false;
        unsigned long long local_row = global_row;
        if (global_row < q0_end) {
            local_row = global_row;
        } else if (global_row < k0_end) {
            is_q = false;
            local_row = global_row - q0_end;
        } else if (global_row < q1_end) {
            scope1 = true;
            local_row = global_row - k0_end;
        } else {
            is_q = false;
            scope1 = true;
            local_row = global_row - q1_end;
        }

        const float* x = 0;
        const float* scale = 0;
        float* out = 0;
        const float* cos_t = scope1 ? cos1 : cos0;
        const float* sin_t = scope1 ? sin1 : sin0;
        unsigned long long x_s0 = 0ULL;
        unsigned long long x_s1 = 0ULL;
        unsigned long long scale_rows = 0ULL;
        unsigned long long scale_s0 = 0ULL;
        unsigned long long scale_s1 = 0ULL;
        unsigned long long rows_per_batch = 0ULL;
        unsigned long long trig_rows = scope1 ? trig1_rows : trig0_rows;
        unsigned long long cos_s0 = scope1 ? cos1_s0 : cos0_s0;
        unsigned long long cos_s1 = scope1 ? cos1_s1 : cos0_s1;
        unsigned long long sin_s0 = scope1 ? sin1_s0 : sin0_s0;
        unsigned long long sin_s1 = scope1 ? sin1_s1 : sin0_s1;
        int use_scale = 0;
        if (!scope1 && is_q) {
            x = q0; scale = q0_scale; out = q0_out;
            x_s0 = q0_s0; x_s1 = q0_s1;
            scale_rows = q0_scale_rows; scale_s0 = q0_scale_s0; scale_s1 = q0_scale_s1;
            rows_per_batch = q0_rows_per_batch; use_scale = use_q0_scale;
        } else if (!scope1 && !is_q) {
            x = k0; scale = k0_scale; out = k0_out;
            x_s0 = k0_s0; x_s1 = k0_s1;
            scale_rows = k0_scale_rows; scale_s0 = k0_scale_s0; scale_s1 = k0_scale_s1;
            rows_per_batch = k0_rows_per_batch; use_scale = use_k0_scale;
        } else if (scope1 && is_q) {
            x = q1; scale = q1_scale; out = q1_out;
            x_s0 = q1_s0; x_s1 = q1_s1;
            scale_rows = q1_scale_rows; scale_s0 = q1_scale_s0; scale_s1 = q1_scale_s1;
            rows_per_batch = q1_rows_per_batch; use_scale = use_q1_scale;
        } else {
            x = k1; scale = k1_scale; out = k1_out;
            x_s0 = k1_s0; x_s1 = k1_s1;
            scale_rows = k1_scale_rows; scale_s0 = k1_scale_s0; scale_s1 = k1_scale_s1;
            rows_per_batch = k1_rows_per_batch; use_scale = use_k1_scale;
        }

        float sum = 0.0f;
        unsigned long long x_row = local_row * x_s0;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float v = x[x_row + col * x_s1];
            sum += v * v;
        }
        sum_buf[threadIdx.x] = sum;
        __syncthreads();
        for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
            }
            __syncthreads();
        }
        float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
        unsigned long long scale_row = (scale_rows == 1ULL) ? 0ULL : local_row;
        unsigned long long trig_row = 0ULL;
        if (trig_rows > 1ULL && rows_per_batch > 0ULL) {
            trig_row = local_row / rows_per_batch;
            if (trig_row >= trig_rows) {
                trig_row = trig_rows - 1ULL;
            }
        }
        unsigned long long half = rot_dim >> 1;
        unsigned long long rot_end = rope_offset + rot_dim;
        unsigned long long out_row = local_row * cols;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float out_v;
            if (col >= rope_offset && col < rot_end) {
                unsigned long long local_col = col - rope_offset;
                unsigned long long pair_idx;
                unsigned long long c0;
                unsigned long long c1;
                bool first_slot;
                if (split_mode != 0) {
                    if (local_col < half) {
                        pair_idx = local_col; c0 = col; c1 = col + half; first_slot = true;
                    } else {
                        pair_idx = local_col - half; c0 = col - half; c1 = col; first_slot = false;
                    }
                } else {
                    pair_idx = local_col >> 1;
                    c0 = rope_offset + pair_idx * 2ULL;
                    c1 = c0 + 1ULL;
                    first_slot = ((local_col & 1ULL) == 0ULL);
                }
                float xv0 = lokai_norm_scaled_at(
                    x, scale, x_row, scale_row, c0, x_s1, scale_s0, scale_s1, inv, use_scale
                );
                float xv1 = lokai_norm_scaled_at(
                    x, scale, x_row, scale_row, c1, x_s1, scale_s0, scale_s1, inv, use_scale
                );
                float c = cos_t[trig_row * cos_s0 + pair_idx * cos_s1];
                float s = sin_t[trig_row * sin_s0 + pair_idx * sin_s1];
                out_v = first_slot ? (xv0 * c - xv1 * s) : (xv0 * s + xv1 * c);
            } else {
                out_v = lokai_norm_scaled_at(
                    x, scale, x_row, scale_row, col, x_s1, scale_s0, scale_s1, inv, use_scale
                );
            }
            out[out_row + col] = out_v;
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_flux_resident_f32_row_copy2(
    float* __restrict__ target,
    const float* __restrict__ source0,
    const float* __restrict__ source1,
    unsigned long long row_count0,
    unsigned long long row_count1,
    unsigned long long cols,
    unsigned long long target_start_row0,
    unsigned long long target_start_row1,
    unsigned long long source_start_row0,
    unsigned long long source_start_row1,
    unsigned long long target_cols,
    unsigned long long source_cols0,
    unsigned long long source_cols1
) {
    unsigned long long first_total = row_count0 * cols;
    unsigned long long total = first_total + row_count1 * cols;
    if (total == 0ULL || cols == 0ULL || target_cols < cols || source_cols0 < cols || source_cols1 < cols) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        if (idx < first_total) {
            unsigned long long row = idx / cols;
            unsigned long long col = idx - row * cols;
            target[(target_start_row0 + row) * target_cols + col] =
                source0[(source_start_row0 + row) * source_cols0 + col];
        } else {
            unsigned long long shifted = idx - first_total;
            unsigned long long row = shifted / cols;
            unsigned long long col = shifted - row * cols;
            target[(target_start_row1 + row) * target_cols + col] =
                source1[(source_start_row1 + row) * source_cols1 + col];
        }
    }
}

__device__ __forceinline__ float lokai_round_tf32_f32(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int exp = bits & 0x7F800000u;
    if (exp == 0x7F800000u) {
        return x;
    }
    unsigned int lsb = (bits >> 13) & 1u;
    bits += 0x00000FFFu + lsb;
    bits &= 0xFFFFE000u;
    return __uint_as_float(bits);
}

extern "C" __global__ void lokai_flux_attn_direct_batch_workspace_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_workspace,
    const float* __restrict__ v_workspace,
    float* __restrict__ out,
    unsigned long long batch_size,
    unsigned long long head_count,
    unsigned long long head_count_kv,
    unsigned long long head_dim,
    unsigned long long value_length,
    unsigned long long visible_len,
    unsigned long long group_size,
    unsigned long long q_s0,
    unsigned long long q_s1,
    unsigned long long q_s2,
    unsigned long long k_s0,
    unsigned long long k_s1,
    unsigned long long k_s2,
    unsigned long long k_s3,
    unsigned long long v_s0,
    unsigned long long v_s1,
    unsigned long long v_s2,
    unsigned long long v_s3,
    unsigned long long out_s0,
    unsigned long long out_s1,
    unsigned long long out_s2,
    float scale,
    float attn_cap,
    unsigned long long tf32_dot
) {
    unsigned long long bh = blockIdx.x;
    if (batch_size == 0ULL || head_count == 0ULL || head_count_kv == 0ULL ||
        head_dim == 0ULL || value_length == 0ULL || visible_len == 0ULL ||
        group_size == 0ULL || bh >= batch_size * head_count) {
        return;
    }
    unsigned long long row = bh / head_count;
    unsigned long long head = bh - row * head_count;
    unsigned long long kv_head = head / group_size;
    if (row >= batch_size || head >= head_count || kv_head >= head_count_kv) {
        return;
    }

    extern __shared__ float scores[];
    __shared__ float reduce[256];
    unsigned int tid = threadIdx.x;
    unsigned int block_threads = blockDim.x;
    float local_max = -3.402823466e+38F;
    for (unsigned long long t = tid; t < visible_len; t += block_threads) {
        float dot = 0.0F;
        for (unsigned long long d = 0ULL; d < head_dim; ++d) {
            float qv = q[row * q_s0 + head * q_s1 + d * q_s2];
            float kv = k_workspace[row * k_s0 + t * k_s1 + kv_head * k_s2 + d * k_s3];
            if (tf32_dot != 0ULL) {
                qv = lokai_round_tf32_f32(qv);
                kv = lokai_round_tf32_f32(kv);
            }
            dot += qv * kv;
        }
        float score = dot * scale;
        if (attn_cap > 0.0F) {
            score = tanhf(score / attn_cap) * attn_cap;
        }
        scores[t] = score;
        local_max = score > local_max ? score : local_max;
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (unsigned int offset = block_threads >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            float other = reduce[tid + offset];
            reduce[tid] = other > reduce[tid] ? other : reduce[tid];
        }
        __syncthreads();
    }
    float max_score = reduce[0];
    __syncthreads();
    float local_sum = 0.0F;
    for (unsigned long long t = tid; t < visible_len; t += block_threads) {
        float w = expf(scores[t] - max_score);
        scores[t] = w;
        local_sum += w;
    }
    reduce[tid] = local_sum;
    __syncthreads();
    for (unsigned int offset = block_threads >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            reduce[tid] += reduce[tid + offset];
        }
        __syncthreads();
    }
    float denom = reduce[0];
    if (denom <= 0.0F) {
        denom = 1.0F;
    }
    for (unsigned long long t = tid; t < visible_len; t += block_threads) {
        scores[t] = scores[t] / denom;
    }
    __syncthreads();
    for (unsigned long long col = tid; col < value_length; col += block_threads) {
        float acc = 0.0F;
        for (unsigned long long t = 0ULL; t < visible_len; ++t) {
            float vv = v_workspace[row * v_s0 + t * v_s1 + kv_head * v_s2 + col * v_s3];
            acc += scores[t] * vv;
        }
        out[row * out_s0 + head * out_s1 + col * out_s2] = acc;
    }
}
