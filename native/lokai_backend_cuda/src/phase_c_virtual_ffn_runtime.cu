extern "C" __global__ void lokai_phase_c_virtual_ffn_mid_mask_f32(
    const float* __restrict__ mid,
    float* __restrict__ out,
    const unsigned long long* __restrict__ row_offsets,
    const unsigned long long* __restrict__ starts,
    const unsigned long long* __restrict__ ends,
    unsigned long long rows,
    unsigned long long mid_cols
) {
    unsigned long long total = rows * mid_cols;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / mid_cols;
        unsigned long long col = linear - row * mid_cols;
        unsigned long long r0 = row_offsets[row];
        unsigned long long r1 = row_offsets[row + 1ULL];
        bool keep = false;
        for (unsigned long long r = r0; r < r1; ++r) {
            if (col >= starts[r] && col < ends[r]) {
                keep = true;
                break;
            }
        }
        out[linear] = keep ? mid[linear] : 0.0F;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_fused_down_subtract_dropped_f32(
    const float* __restrict__ mid,
    const float* __restrict__ dense,
    const float* __restrict__ down_w,
    float* __restrict__ out,
    const unsigned long long* __restrict__ row_offsets,
    const unsigned long long* __restrict__ starts,
    const unsigned long long* __restrict__ ends,
    unsigned long long rows,
    unsigned long long mid_cols,
    unsigned long long down_rows
) {
    unsigned long long total = rows * down_rows;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long out_col = linear - row * down_rows;
        unsigned long long r0 = row_offsets[row];
        unsigned long long r1 = row_offsets[row + 1ULL];
        unsigned long long cursor = 0ULL;
        float contribution = 0.0F;
        unsigned long long mid_base = row * mid_cols;
        unsigned long long w_base = out_col * mid_cols;
        for (unsigned long long r = r0; r < r1; ++r) {
            unsigned long long start = starts[r];
            unsigned long long end = ends[r];
            if (start > mid_cols) {
                start = mid_cols;
            }
            if (end > mid_cols) {
                end = mid_cols;
            }
            if (start > cursor) {
                for (unsigned long long mid_col = cursor; mid_col < start; ++mid_col) {
                    contribution += mid[mid_base + mid_col] * down_w[w_base + mid_col];
                }
            }
            if (end > cursor) {
                cursor = end;
            }
        }
        if (cursor < mid_cols) {
            for (unsigned long long mid_col = cursor; mid_col < mid_cols; ++mid_col) {
                contribution += mid[mid_base + mid_col] * down_w[w_base + mid_col];
            }
        }
        out[linear] = dense[linear] - contribution;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_fused_down_selected_f32(
    const float* __restrict__ mid,
    const float* __restrict__ down_w,
    float* __restrict__ out,
    const unsigned long long* __restrict__ row_offsets,
    const unsigned long long* __restrict__ starts,
    const unsigned long long* __restrict__ ends,
    unsigned long long rows,
    unsigned long long mid_cols,
    unsigned long long down_rows
) {
    unsigned long long total = rows * down_rows;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long out_col = linear - row * down_rows;
        unsigned long long r0 = row_offsets[row];
        unsigned long long r1 = row_offsets[row + 1ULL];
        float contribution = 0.0F;
        unsigned long long mid_base = row * mid_cols;
        unsigned long long w_base = out_col * mid_cols;
        for (unsigned long long r = r0; r < r1; ++r) {
            unsigned long long start = starts[r];
            unsigned long long end = ends[r];
            if (start > mid_cols) {
                start = mid_cols;
            }
            if (end > mid_cols) {
                end = mid_cols;
            }
            for (unsigned long long mid_col = start; mid_col < end; ++mid_col) {
                contribution += mid[mid_base + mid_col] * down_w[w_base + mid_col];
            }
        }
        out[linear] = contribution;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_fused_down_selected_uniform_warp_f32(
    const float* __restrict__ mid,
    const float* __restrict__ down_w,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long mid_cols,
    unsigned long long down_rows,
    unsigned long long start,
    unsigned long long end
) {
    if (rows == 0ULL || down_rows == 0ULL || mid_cols == 0ULL || end <= start) {
        return;
    }
    if (start > mid_cols) {
        start = mid_cols;
    }
    if (end > mid_cols) {
        end = mid_cols;
    }
    if (end <= start) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp_in_block = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    if (warps_per_block == 0U) {
        return;
    }
    unsigned long long total = rows * down_rows;
    unsigned long long warp_global =
        blockIdx.x * (unsigned long long)warps_per_block + (unsigned long long)warp_in_block;
    unsigned long long warp_stride = gridDim.x * (unsigned long long)warps_per_block;
    for (unsigned long long linear = warp_global; linear < total; linear += warp_stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long out_col = linear - row * down_rows;
        unsigned long long mid_base = row * mid_cols;
        unsigned long long w_base = out_col * mid_cols;
        float sum = 0.0F;
        for (unsigned long long mid_col = start + (unsigned long long)lane;
             mid_col < end;
             mid_col += 32ULL) {
            sum += mid[mid_base + mid_col] * down_w[w_base + mid_col];
        }
        unsigned int mask = 0xffffffffU;
        sum += __shfl_down_sync(mask, sum, 16);
        sum += __shfl_down_sync(mask, sum, 8);
        sum += __shfl_down_sync(mask, sum, 4);
        sum += __shfl_down_sync(mask, sum, 2);
        sum += __shfl_down_sync(mask, sum, 1);
        if (lane == 0U) {
            out[linear] = sum;
        }
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_fused_down_selected_ranges_warp_f32(
    const float* __restrict__ mid,
    const float* __restrict__ down_w,
    float* __restrict__ out,
    const unsigned long long* __restrict__ row_offsets,
    const unsigned long long* __restrict__ starts,
    const unsigned long long* __restrict__ ends,
    unsigned long long rows,
    unsigned long long mid_cols,
    unsigned long long down_rows
) {
    if (rows == 0ULL || down_rows == 0ULL || mid_cols == 0ULL) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp_in_block = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    if (warps_per_block == 0U) {
        return;
    }
    unsigned long long total = rows * down_rows;
    unsigned long long warp_global =
        blockIdx.x * (unsigned long long)warps_per_block + (unsigned long long)warp_in_block;
    unsigned long long warp_stride = gridDim.x * (unsigned long long)warps_per_block;
    for (unsigned long long linear = warp_global; linear < total; linear += warp_stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long out_col = linear - row * down_rows;
        unsigned long long r0 = row_offsets[row];
        unsigned long long r1 = row_offsets[row + 1ULL];
        unsigned long long mid_base = row * mid_cols;
        unsigned long long w_base = out_col * mid_cols;
        float sum = 0.0F;
        for (unsigned long long r = r0; r < r1; ++r) {
            unsigned long long start = starts[r];
            unsigned long long end = ends[r];
            if (start > mid_cols) {
                start = mid_cols;
            }
            if (end > mid_cols) {
                end = mid_cols;
            }
            for (unsigned long long mid_col = start + (unsigned long long)lane;
                 mid_col < end;
                 mid_col += 32ULL) {
                sum += mid[mid_base + mid_col] * down_w[w_base + mid_col];
            }
        }
        unsigned int mask = 0xffffffffU;
        sum += __shfl_down_sync(mask, sum, 16);
        sum += __shfl_down_sync(mask, sum, 8);
        sum += __shfl_down_sync(mask, sum, 4);
        sum += __shfl_down_sync(mask, sum, 2);
        sum += __shfl_down_sync(mask, sum, 1);
        if (lane == 0U) {
            out[linear] = sum;
        }
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_pack_mid_selected_cols_f32(
    const float* __restrict__ mid,
    const unsigned long long* __restrict__ selected_cols,
    float* __restrict__ packed,
    unsigned long long rows,
    unsigned long long mid_cols,
    unsigned long long selected_cols_len
) {
    unsigned long long total = rows * selected_cols_len;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / selected_cols_len;
        unsigned long long k = linear - row * selected_cols_len;
        unsigned long long src_col = selected_cols[k];
        packed[linear] = (src_col < mid_cols) ? mid[row * mid_cols + src_col] : 0.0F;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_pack_down_selected_cols_f32(
    const float* __restrict__ down_w,
    const unsigned long long* __restrict__ selected_cols,
    float* __restrict__ packed,
    unsigned long long down_rows,
    unsigned long long mid_cols,
    unsigned long long selected_cols_len
) {
    unsigned long long total = down_rows * selected_cols_len;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / selected_cols_len;
        unsigned long long k = linear - row * selected_cols_len;
        unsigned long long src_col = selected_cols[k];
        packed[linear] = (src_col < mid_cols) ? down_w[row * mid_cols + src_col] : 0.0F;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_pack_rows_selected_f32(
    const float* __restrict__ src_w,
    const unsigned long long* __restrict__ selected_rows,
    float* __restrict__ packed,
    unsigned long long src_rows,
    unsigned long long cols,
    unsigned long long selected_rows_len
) {
    unsigned long long total = selected_rows_len * cols;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long k = linear / cols;
        unsigned long long col = linear - k * cols;
        unsigned long long src_row = selected_rows[k];
        packed[linear] = (src_row < src_rows) ? src_w[src_row * cols + col] : 0.0F;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_compact_act_mul_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ packed_mid,
    unsigned long long total,
    int act_code
) {
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        float g = gate[linear];
        float act;
        if (act_code == 1) {
            const float c = 0.044715f;
            const float s = 0.7978845608028654f;
            float u = s * (g + c * g * g * g);
            act = 0.5f * g * (1.0f + tanhf(u));
        } else {
            float sig = 1.0f / (1.0f + expf(-g));
            act = g * sig;
        }
        packed_mid[linear] = act * up[linear];
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_selected_gate_up_compact_mid_f32(
    const float* __restrict__ x,
    const float* __restrict__ gate_w,
    const float* __restrict__ up_w,
    const unsigned long long* __restrict__ selected_cols,
    float* __restrict__ packed_mid,
    unsigned long long rows,
    unsigned long long hidden,
    unsigned long long mid_cols,
    unsigned long long selected_cols_len,
    int act_code
) {
    unsigned long long total = rows * selected_cols_len;
    if (total == 0ULL || hidden == 0ULL || mid_cols == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / selected_cols_len;
        unsigned long long k = linear - row * selected_cols_len;
        unsigned long long mid_col = selected_cols[k];
        if (mid_col >= mid_cols) {
            packed_mid[linear] = 0.0F;
            continue;
        }
        unsigned long long x_base = row * hidden;
        unsigned long long w_base = mid_col * hidden;
        float gate_acc = 0.0F;
        float up_acc = 0.0F;
        for (unsigned long long h = 0ULL; h < hidden; ++h) {
            float xv = x[x_base + h];
            gate_acc += gate_w[w_base + h] * xv;
            up_acc += up_w[w_base + h] * xv;
        }
        float act;
        if (act_code == 1) {
            const float c = 0.044715f;
            const float s = 0.7978845608028654f;
            float u = s * (gate_acc + c * gate_acc * gate_acc * gate_acc);
            act = 0.5f * gate_acc * (1.0f + tanhf(u));
        } else {
            float sig = 1.0f / (1.0f + expf(-gate_acc));
            act = gate_acc * sig;
        }
        packed_mid[linear] = act * up_acc;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_selected_gate_up_compact_mid_block_reduce_f32(
    const float* __restrict__ x,
    const float* __restrict__ gate_w,
    const float* __restrict__ up_w,
    const unsigned long long* __restrict__ selected_cols,
    float* __restrict__ packed_mid,
    unsigned long long rows,
    unsigned long long hidden,
    unsigned long long mid_cols,
    unsigned long long selected_cols_len,
    int act_code
) {
    unsigned long long total = rows * selected_cols_len;
    if (total == 0ULL || hidden == 0ULL || mid_cols == 0ULL) {
        return;
    }
    unsigned long long linear = blockIdx.x;
    if (linear >= total) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned long long row = linear / selected_cols_len;
    unsigned long long k = linear - row * selected_cols_len;
    unsigned long long mid_col = selected_cols[k];
    if (mid_col >= mid_cols) {
        if (tid == 0U) {
            packed_mid[linear] = 0.0F;
        }
        return;
    }
    unsigned long long x_base = row * hidden;
    unsigned long long w_base = mid_col * hidden;
    float gate_acc = 0.0F;
    float up_acc = 0.0F;
    for (unsigned long long h = tid; h < hidden; h += (unsigned long long)blockDim.x) {
        float xv = x[x_base + h];
        gate_acc += gate_w[w_base + h] * xv;
        up_acc += up_w[w_base + h] * xv;
    }
    extern __shared__ float lokai_phase_c_pre_dense_reduce_smem[];
    float* gate_s = lokai_phase_c_pre_dense_reduce_smem;
    float* up_s = lokai_phase_c_pre_dense_reduce_smem + blockDim.x;
    gate_s[tid] = gate_acc;
    up_s[tid] = up_acc;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1; offset > 0U; offset >>= 1) {
        if (tid < offset) {
            gate_s[tid] += gate_s[tid + offset];
            up_s[tid] += up_s[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0U) {
        float gate_total = gate_s[0];
        float up_total = up_s[0];
        float act;
        if (act_code == 1) {
            const float c = 0.044715f;
            const float s = 0.7978845608028654f;
            float u = s * (gate_total + c * gate_total * gate_total * gate_total);
            act = 0.5f * gate_total * (1.0f + tanhf(u));
        } else {
            float sig = 1.0f / (1.0f + expf(-gate_total));
            act = gate_total * sig;
        }
        packed_mid[linear] = act * up_total;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_packed_down_direct_mid_f32(
    const float* __restrict__ mid,
    const unsigned long long* __restrict__ selected_cols,
    const float* __restrict__ packed_down,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long mid_cols,
    unsigned long long down_rows,
    unsigned long long selected_cols_len
) {
    if (rows == 0ULL || down_rows == 0ULL || mid_cols == 0ULL || selected_cols_len == 0ULL) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp_in_block = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    if (warps_per_block == 0U) {
        return;
    }
    unsigned long long total = rows * down_rows;
    unsigned long long warp_global =
        blockIdx.x * (unsigned long long)warps_per_block + (unsigned long long)warp_in_block;
    unsigned long long warp_stride = gridDim.x * (unsigned long long)warps_per_block;
    for (unsigned long long linear = warp_global; linear < total; linear += warp_stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long out_col = linear - row * down_rows;
        unsigned long long mid_base = row * mid_cols;
        unsigned long long packed_down_base = out_col * selected_cols_len;
        float sum = 0.0F;
        for (unsigned long long k = (unsigned long long)lane;
             k < selected_cols_len;
             k += 32ULL) {
            unsigned long long src_col = selected_cols[k];
            float mid_value = (src_col < mid_cols) ? mid[mid_base + src_col] : 0.0F;
            sum += mid_value * packed_down[packed_down_base + k];
        }
        unsigned int mask = 0xffffffffU;
        sum += __shfl_down_sync(mask, sum, 16);
        sum += __shfl_down_sync(mask, sum, 8);
        sum += __shfl_down_sync(mask, sum, 4);
        sum += __shfl_down_sync(mask, sum, 2);
        sum += __shfl_down_sync(mask, sum, 1);
        if (lane == 0U) {
            out[linear] = sum;
        }
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_packed_down_direct_mid_indexed_f32(
    const float* __restrict__ mid,
    const unsigned long long* __restrict__ row_indices,
    const unsigned long long* __restrict__ selected_cols,
    const float* __restrict__ packed_down,
    float* __restrict__ out,
    unsigned long long group_rows,
    unsigned long long mid_cols,
    unsigned long long down_rows,
    unsigned long long selected_cols_len
) {
    if (group_rows == 0ULL || down_rows == 0ULL || mid_cols == 0ULL || selected_cols_len == 0ULL) {
        return;
    }
    unsigned int lane = threadIdx.x & 31U;
    unsigned int warp_in_block = threadIdx.x >> 5U;
    unsigned int warps_per_block = blockDim.x >> 5U;
    if (warps_per_block == 0U) {
        return;
    }
    unsigned long long total = group_rows * down_rows;
    unsigned long long warp_global =
        blockIdx.x * (unsigned long long)warps_per_block + (unsigned long long)warp_in_block;
    unsigned long long warp_stride = gridDim.x * (unsigned long long)warps_per_block;
    for (unsigned long long linear = warp_global; linear < total; linear += warp_stride) {
        unsigned long long group_row = linear / down_rows;
        unsigned long long out_col = linear - group_row * down_rows;
        unsigned long long source_row = row_indices[group_row];
        unsigned long long mid_base = source_row * mid_cols;
        unsigned long long packed_down_base = out_col * selected_cols_len;
        float sum = 0.0F;
        for (unsigned long long k = (unsigned long long)lane;
             k < selected_cols_len;
             k += 32ULL) {
            unsigned long long src_col = selected_cols[k];
            float mid_value = (src_col < mid_cols) ? mid[mid_base + src_col] : 0.0F;
            sum += mid_value * packed_down[packed_down_base + k];
        }
        unsigned int mask = 0xffffffffU;
        sum += __shfl_down_sync(mask, sum, 16);
        sum += __shfl_down_sync(mask, sum, 8);
        sum += __shfl_down_sync(mask, sum, 4);
        sum += __shfl_down_sync(mask, sum, 2);
        sum += __shfl_down_sync(mask, sum, 1);
        if (lane == 0U) {
            out[source_row * down_rows + out_col] = sum;
        }
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_copy_dense_f32(
    const float* __restrict__ dense,
    float* __restrict__ out,
    unsigned long long total
) {
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        out[linear] = dense[linear];
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_add_residual_f32(
    const float* __restrict__ dense,
    const float* __restrict__ candidate,
    float* __restrict__ out,
    unsigned long long total
) {
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        float residual = dense[linear] - candidate[linear];
        out[linear] = candidate[linear] + residual;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_add_residual_f64accum_f32(
    const float* __restrict__ dense,
    const float* __restrict__ candidate,
    float* __restrict__ out,
    unsigned long long total
) {
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        double dense_v = (double)dense[linear];
        double candidate_v = (double)candidate[linear];
        double residual = dense_v - candidate_v;
        out[linear] = (float)(candidate_v + residual);
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_compute_residual_f32(
    const float* __restrict__ dense,
    const float* __restrict__ candidate,
    float* __restrict__ residual,
    unsigned long long total
) {
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        residual[linear] = dense[linear] - candidate[linear];
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_add_external_residual_f64accum_f32(
    const float* __restrict__ candidate,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long total
) {
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        double candidate_v = (double)candidate[linear];
        double residual_v = (double)residual[linear];
        out[linear] = (float)(candidate_v + residual_v);
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_add_external_residual_indexed_f64accum_f32(
    const float* __restrict__ candidate,
    const float* __restrict__ residual_packed,
    const unsigned long long* __restrict__ sidecar_row_indices,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long down_rows
) {
    unsigned long long total = rows * down_rows;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long col = linear - row * down_rows;
        unsigned long long packed_row = sidecar_row_indices[row];
        unsigned long long packed_linear = packed_row * down_rows + col;
        double candidate_v = (double)candidate[linear];
        double residual_v = (double)residual_packed[packed_linear];
        out[linear] = (float)(candidate_v + residual_v);
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_compute_residual_hilo_f32(
    const float* __restrict__ dense,
    const float* __restrict__ candidate,
    float* __restrict__ residual_hi,
    float* __restrict__ residual_lo,
    unsigned long long total
) {
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        double dense_v = (double)dense[linear];
        double candidate_v = (double)candidate[linear];
        double residual = dense_v - candidate_v;
        float hi = (float)residual;
        float lo = (float)(residual - (double)hi);
        residual_hi[linear] = hi;
        residual_lo[linear] = lo;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_add_external_residual_hilo_f64accum_f32(
    const float* __restrict__ candidate,
    const float* __restrict__ residual_hi,
    const float* __restrict__ residual_lo,
    float* __restrict__ out,
    unsigned long long total
) {
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        double candidate_v = (double)candidate[linear];
        double residual_v = (double)residual_hi[linear] + (double)residual_lo[linear];
        out[linear] = (float)(candidate_v + residual_v);
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_exact_repair_add_external_residual_hilo_indexed_f64accum_f32(
    const float* __restrict__ candidate,
    const float* __restrict__ residual_hi_packed,
    const float* __restrict__ residual_lo_packed,
    const unsigned long long* __restrict__ sidecar_row_indices,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long down_rows
) {
    unsigned long long total = rows * down_rows;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long col = linear - row * down_rows;
        unsigned long long packed_row = sidecar_row_indices[row];
        unsigned long long packed_linear = packed_row * down_rows + col;
        double candidate_v = (double)candidate[linear];
        double residual_v = (double)residual_hi_packed[packed_linear]
            + (double)residual_lo_packed[packed_linear];
        out[linear] = (float)(candidate_v + residual_v);
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_fused_down_hilo_repair_f64accum_f32(
    const float* __restrict__ mid,
    const float* __restrict__ dense,
    const float* __restrict__ down_w,
    const float* __restrict__ residual_hi,
    const float* __restrict__ residual_lo,
    float* __restrict__ out,
    const unsigned long long* __restrict__ row_offsets,
    const unsigned long long* __restrict__ starts,
    const unsigned long long* __restrict__ ends,
    unsigned long long rows,
    unsigned long long mid_cols,
    unsigned long long down_rows
) {
    unsigned long long total = rows * down_rows;
    if (total == 0ULL) {
        return;
    }
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long out_col = linear - row * down_rows;
        unsigned long long r0 = row_offsets[row];
        unsigned long long r1 = row_offsets[row + 1ULL];
        unsigned long long cursor = 0ULL;
        float contribution = 0.0F;
        unsigned long long mid_base = row * mid_cols;
        unsigned long long w_base = out_col * mid_cols;
        for (unsigned long long r = r0; r < r1; ++r) {
            unsigned long long start = starts[r];
            unsigned long long end = ends[r];
            if (start > mid_cols) {
                start = mid_cols;
            }
            if (end > mid_cols) {
                end = mid_cols;
            }
            if (start > cursor) {
                for (unsigned long long mid_col = cursor; mid_col < start; ++mid_col) {
                    contribution += mid[mid_base + mid_col] * down_w[w_base + mid_col];
                }
            }
            if (end > cursor) {
                cursor = end;
            }
        }
        if (cursor < mid_cols) {
            for (unsigned long long mid_col = cursor; mid_col < mid_cols; ++mid_col) {
                contribution += mid[mid_base + mid_col] * down_w[w_base + mid_col];
            }
        }
        float candidate = dense[linear] - contribution;
        double repaired = (double)candidate + (double)residual_hi[linear] + (double)residual_lo[linear];
        out[linear] = (float)repaired;
    }
}

extern "C" __global__ void lokai_phase_c_virtual_ffn_fused_down_hilo_repair_indexed_f64accum_f32(
    const float* __restrict__ mid,
    const float* __restrict__ dense,
    const float* __restrict__ down_w,
    const float* __restrict__ residual_hi_packed,
    const float* __restrict__ residual_lo_packed,
    float* __restrict__ out,
    const unsigned long long* __restrict__ row_offsets,
    const unsigned long long* __restrict__ starts,
    const unsigned long long* __restrict__ ends,
    const unsigned long long* __restrict__ sidecar_row_indices,
    unsigned long long rows,
    unsigned long long mid_cols,
    unsigned long long down_rows
) {
    unsigned long long total = rows * down_rows;
    if (total == 0ULL) {
        return;
    }
    (void)dense;
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        unsigned long long row = linear / down_rows;
        unsigned long long out_col = linear - row * down_rows;
        unsigned long long r0 = row_offsets[row];
        unsigned long long r1 = row_offsets[row + 1ULL];
        float contribution = 0.0F;
        unsigned long long mid_base = row * mid_cols;
        unsigned long long w_base = out_col * mid_cols;
        for (unsigned long long r = r0; r < r1; ++r) {
            unsigned long long start = starts[r];
            unsigned long long end = ends[r];
            if (start > mid_cols) {
                start = mid_cols;
            }
            if (end > mid_cols) {
                end = mid_cols;
            }
            for (unsigned long long mid_col = start; mid_col < end; ++mid_col) {
                contribution += mid[mid_base + mid_col] * down_w[w_base + mid_col];
            }
        }
        unsigned long long packed_row = sidecar_row_indices[row];
        unsigned long long packed_linear = packed_row * down_rows + out_col;
        double repaired = (double)contribution
            + (double)residual_hi_packed[packed_linear]
            + (double)residual_lo_packed[packed_linear];
        out[linear] = (float)repaired;
    }
}
