extern "C" __global__ void lokai_qk_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long scale_rows,
    unsigned long long scale_s0,
    unsigned long long scale_s1,
    float eps,
    int use_scale
) {
    if (cols == 0) return;
    __shared__ float sum_buf[256];
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        float sum = 0.0f;
        unsigned long long x_row = row * x_s0;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = x[x_row + col * x_s1];
            sum += value * value;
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
        unsigned long long out_row = row * cols;
        unsigned long long scale_row = scale_rows == 1ULL ? 0ULL : row;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = x[x_row + col * x_s1] * inv;
            if (use_scale != 0 && scale != 0) {
                value *= scale[scale_row * scale_s0 + col * scale_s1];
            }
            out[out_row + col] = value;
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_qk_rmsnorm_q8_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ out,
    signed char* __restrict__ q8,
    float* __restrict__ q8_scales,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long scale_rows,
    unsigned long long scale_s0,
    unsigned long long scale_s1,
    float eps,
    int use_scale
) {
    if (cols == 0 || (cols & 31ULL) != 0ULL) return;
    __shared__ float sum_buf[256];
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        float sum = 0.0f;
        unsigned long long x_row = row * x_s0;
        if (threadIdx.x < 256U) {
            for (unsigned long long col = threadIdx.x; col < cols; col += 256ULL) {
                float value = x[x_row + col * x_s1];
                sum += value * value;
            }
            sum_buf[threadIdx.x] = sum;
        }
        __syncthreads();
        for (unsigned int stride = 128U; stride > 0U; stride >>= 1U) {
            if (threadIdx.x < stride) {
                sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
            }
            __syncthreads();
        }
        float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
        unsigned long long out_row = row * cols;
        unsigned long long scale_row = scale_rows == 1ULL ? 0ULL : row;
        unsigned int lane = threadIdx.x & 31U;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = x[x_row + col * x_s1] * inv;
            if (use_scale != 0 && scale != 0) {
                value *= scale[scale_row * scale_s0 + col * scale_s1];
            }
            out[out_row + col] = value;

            float maximum = fabsf(value);
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                maximum = fmaxf(
                    maximum,
                    __shfl_down_sync(0xFFFFFFFFU, maximum, offset)
                );
            }
            maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
            float q8_scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
            int quantized = q8_scale > 0.0f ? __float2int_rn(value / q8_scale) : 0;
            quantized = max(-127, min(127, quantized));
            q8[out_row + col] = (signed char)quantized;
            if (lane == 0U) {
                q8_scales[(out_row + col) >> 5U] = q8_scale;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_qk_rmsnorm_host_order_f64_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long scale_rows,
    unsigned long long scale_s0,
    unsigned long long scale_s1,
    float eps,
    int use_scale
) {
    if (cols == 0) return;
    __shared__ double row_inv;
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long x_row = row * x_s0;
        if (threadIdx.x == 0) {
            double sum = 0.0;
            for (unsigned long long col = 0; col < cols; ++col) {
                double value = (double)x[x_row + col * x_s1];
                sum += value * value;
            }
            row_inv = 1.0 / sqrt(sum / (double)cols + (double)eps);
        }
        __syncthreads();
        unsigned long long out_row = row * cols;
        unsigned long long scale_row = scale_rows == 1ULL ? 0ULL : row;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            double value = (double)x[x_row + col * x_s1] * row_inv;
            if (use_scale != 0 && scale != 0) {
                value *= (double)scale[scale_row * scale_s0 + col * scale_s1];
            }
            out[out_row + col] = (float)value;
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_residual_rmsnorm_pair_inplace_residual_f32(
    const float* __restrict__ x,
    float* residual_and_x_attn,
    const float* __restrict__ scale,
    float* __restrict__ norm_out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long residual_s0,
    unsigned long long residual_s1,
    unsigned long long scale_rows,
    unsigned long long scale_s0,
    unsigned long long scale_s1,
    float residual_scale,
    float eps,
    int use_scale
) {
    if (cols == 0) return;
    __shared__ float sum_buf[256];
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        float sum = 0.0f;
        unsigned long long x_row = row * x_s0;
        unsigned long long residual_row = row * residual_s0;
        unsigned long long out_row = row * cols;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            unsigned long long residual_idx = residual_row + col * residual_s1;
            float value = x[x_row + col * x_s1]
                + residual_scale * residual_and_x_attn[residual_idx];
            residual_and_x_attn[residual_idx] = value;
            sum += value * value;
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
        unsigned long long scale_row = scale_rows == 1ULL ? 0ULL : row;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = residual_and_x_attn[residual_row + col * residual_s1] * inv;
            if (use_scale != 0 && scale != 0) {
                value *= scale[scale_row * scale_s0 + col * scale_s1];
            }
            norm_out[out_row + col] = value;
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_residual_rmsnorm_pair_q8_inplace_residual_f32(
    const float* __restrict__ x,
    float* residual_and_x_attn,
    const float* __restrict__ scale,
    float* __restrict__ norm_out,
    signed char* __restrict__ q8,
    float* __restrict__ q8_scales,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long residual_s0,
    unsigned long long residual_s1,
    unsigned long long scale_rows,
    unsigned long long scale_s0,
    unsigned long long scale_s1,
    float residual_scale,
    float eps,
    int use_scale
) {
    if (cols == 0 || (cols & 31ULL) != 0ULL) return;
    __shared__ float sum_buf[256];
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        float sum = 0.0f;
        unsigned long long x_row = row * x_s0;
        unsigned long long residual_row = row * residual_s0;
        unsigned long long out_row = row * cols;
        if (threadIdx.x < 256U) {
            // Preserve the established 256-lane residual and reduction order exactly.
            for (unsigned long long col = threadIdx.x; col < cols; col += 256ULL) {
                unsigned long long residual_idx = residual_row + col * residual_s1;
                float value = x[x_row + col * x_s1]
                    + residual_scale * residual_and_x_attn[residual_idx];
                residual_and_x_attn[residual_idx] = value;
                sum += value * value;
            }
            sum_buf[threadIdx.x] = sum;
        }
        __syncthreads();
        for (unsigned int stride = 128U; stride > 0U; stride >>= 1U) {
            if (threadIdx.x < stride) {
                sum_buf[threadIdx.x] += sum_buf[threadIdx.x + stride];
            }
            __syncthreads();
        }
        float inv = rsqrtf(sum_buf[0] / (float)cols + eps);
        unsigned long long scale_row = scale_rows == 1ULL ? 0ULL : row;
        unsigned int lane = threadIdx.x & 31U;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            float value = residual_and_x_attn[residual_row + col * residual_s1] * inv;
            if (use_scale != 0 && scale != 0) {
                value *= scale[scale_row * scale_s0 + col * scale_s1];
            }
            norm_out[out_row + col] = value;

            float maximum = fabsf(value);
#pragma unroll
            for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
                maximum = fmaxf(
                    maximum,
                    __shfl_down_sync(0xFFFFFFFFU, maximum, offset)
                );
            }
            maximum = __shfl_sync(0xFFFFFFFFU, maximum, 0);
            float q8_scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
            int quantized = q8_scale > 0.0f ? __float2int_rn(value / q8_scale) : 0;
            quantized = max(-127, min(127, quantized));
            q8[out_row + col] = (signed char)quantized;
            if (lane == 0U) {
                q8_scales[(out_row + col) >> 5U] = q8_scale;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_resident_f32_add_scaled(
    const float* __restrict__ lhs,
    const float* __restrict__ rhs,
    float* __restrict__ out,
    unsigned long long total,
    float scale
) {
    unsigned long long stride = gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long linear = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         linear < total;
         linear += stride) {
        out[linear] = lhs[linear] + scale * rhs[linear];
    }
}

// LLVM-libc AOR expf parity path used by the trusted Qwen3.6 FFN route.
__device__ __constant__ unsigned long long lokai_ffn_expf_table[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL,
    0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL,
    0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL,
    0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL,
    0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL,
    0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL,
    0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL,
    0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL,
    0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL
};

__device__ __forceinline__ double lokai_ffn_double_from_bits(unsigned long long bits) {
    union {
        unsigned long long bits;
        double value;
    } converted;
    converted.bits = bits;
    return converted.value;
}

__device__ __forceinline__ float lokai_ffn_host_parity_expf(float x) {
    if (x != x) return x + x;
    if (x < -103.97208404541015625f) return 0.0f;
    if (x > 88.72283935546875f) return __int_as_float(0x7f800000);
    double z = 46.166241308446828 * (double)x;
    long long k = __double2ll_rn(z);
    double r = z - (double)k;
    unsigned long long ki = (unsigned long long)k;
    unsigned long long t = lokai_ffn_expf_table[ki & 31ULL];
    t += ki << 47;
    double s = lokai_ffn_double_from_bits(t);
    double p = fma(1.6938359250920212e-06, r, 0.00023459809789509004);
    double r2 = r * r;
    double y = fma(0.021660849396613134, r, 1.0);
    y = fma(p, r2, y);
    return (float)(y * s);
}

extern "C" __global__ void lokai_ffn_silu_mul_host_parity_f32(
    const float* gate,
    const float* __restrict__ up,
    float* out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long gate_s0,
    unsigned long long gate_s1,
    unsigned long long up_s0,
    unsigned long long up_s1,
    unsigned long long out_s0,
    unsigned long long out_s1
) {
    for (unsigned long long row = blockIdx.y; row < rows; row += gridDim.y) {
        unsigned long long gate_row = row * gate_s0;
        unsigned long long up_row = row * up_s0;
        unsigned long long out_row = row * out_s0;
        unsigned long long col_stride = gridDim.x * (unsigned long long)blockDim.x;
        for (unsigned long long col = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
             col < cols;
             col += col_stride) {
            float g = gate[gate_row + col * gate_s1];
            float denom = __fadd_rn(1.0f, lokai_ffn_host_parity_expf(-g));
            float activated = __fdiv_rn(g, denom);
            out[out_row + col * out_s1] = __fmul_rn(activated, up[up_row + col * up_s1]);
        }
    }
}

__device__ __forceinline__ unsigned short lokai_f32_to_bf16_rne(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int absolute = bits & 0x7fffffffU;
    unsigned int rounded = absolute > 0x7f800000U
        ? ((bits >> 16) | 0x0040U)
        : ((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    return (unsigned short)rounded;
}

extern "C" __global__ void lokai_mtp_prefc_norm_concat_host_parity_bf16(
    const float* __restrict__ embedding,
    const float* __restrict__ hidden,
    const float* __restrict__ embedding_scale,
    const float* __restrict__ hidden_scale,
    unsigned short* __restrict__ output_bf16,
    unsigned long long rows,
    unsigned long long cols,
    float epsilon
) {
    if (cols == 0) return;
    __shared__ double embedding_inverse;
    __shared__ double hidden_inverse;
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long row_base = row * cols;
        if (threadIdx.x == 0) {
            double embedding_square_sum = 0.0;
            double hidden_square_sum = 0.0;
            for (unsigned long long col = 0; col < cols; ++col) {
                double embedding_value = (double)embedding[row_base + col];
                double hidden_value = (double)hidden[row_base + col];
                embedding_square_sum += embedding_value * embedding_value;
                hidden_square_sum += hidden_value * hidden_value;
            }
            embedding_inverse = 1.0 / sqrt(
                embedding_square_sum / (double)cols + (double)epsilon
            );
            hidden_inverse = 1.0 / sqrt(
                hidden_square_sum / (double)cols + (double)epsilon
            );
        }
        __syncthreads();
        unsigned long long output_base = row * cols * 2ULL;
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            double embedding_value = (double)embedding[row_base + col]
                * embedding_inverse
                * (1.0 + (double)embedding_scale[col]);
            double hidden_value = (double)hidden[row_base + col]
                * hidden_inverse
                * (1.0 + (double)hidden_scale[col]);
            output_bf16[output_base + col] =
                lokai_f32_to_bf16_rne((float)embedding_value);
            output_bf16[output_base + cols + col] =
                lokai_f32_to_bf16_rne((float)hidden_value);
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_mtp_rmsnorm_host_parity_bf16(
    const float* __restrict__ input,
    const float* __restrict__ scale,
    unsigned short* __restrict__ output_bf16,
    unsigned long long rows,
    unsigned long long cols,
    float epsilon
) {
    if (cols == 0) return;
    __shared__ double row_inverse;
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long row_base = row * cols;
        if (threadIdx.x == 0) {
            double square_sum = 0.0;
            for (unsigned long long col = 0; col < cols; ++col) {
                double value = (double)input[row_base + col];
                square_sum += value * value;
            }
            row_inverse = 1.0 / sqrt(
                square_sum / (double)cols + (double)epsilon
            );
        }
        __syncthreads();
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            double value = (double)input[row_base + col]
                * row_inverse
                * (1.0 + (double)scale[col]);
            output_bf16[row_base + col] =
                lokai_f32_to_bf16_rne((float)value);
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_mtp_residual_rmsnorm_host_parity_bf16(
    const float* __restrict__ left,
    const float* __restrict__ right,
    const float* __restrict__ scale,
    float* __restrict__ residual,
    unsigned short* __restrict__ output_bf16,
    unsigned long long rows,
    unsigned long long cols,
    float epsilon
) {
    if (cols == 0) return;
    __shared__ double row_inverse;
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long row_base = row * cols;
        if (threadIdx.x == 0) {
            double square_sum = 0.0;
            for (unsigned long long col = 0; col < cols; ++col) {
                float value = __fadd_rn(left[row_base + col], right[row_base + col]);
                residual[row_base + col] = value;
                double exact_value = (double)value;
                square_sum += exact_value * exact_value;
            }
            row_inverse = 1.0 / sqrt(
                square_sum / (double)cols + (double)epsilon
            );
        }
        __syncthreads();
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            double value = (double)residual[row_base + col]
                * row_inverse
                * (1.0 + (double)scale[col]);
            output_bf16[row_base + col] =
                lokai_f32_to_bf16_rne((float)value);
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_mtp_residual_rmsnorm_host_parity_f32(
    const float* __restrict__ left,
    const float* __restrict__ right,
    const float* __restrict__ scale,
    float* __restrict__ residual,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols,
    float epsilon
) {
    if (cols == 0) return;
    __shared__ double row_inverse;
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long row_base = row * cols;
        if (threadIdx.x == 0) {
            double square_sum = 0.0;
            for (unsigned long long col = 0; col < cols; ++col) {
                float value = __fadd_rn(left[row_base + col], right[row_base + col]);
                residual[row_base + col] = value;
                double exact_value = (double)value;
                square_sum += exact_value * exact_value;
            }
            row_inverse = 1.0 / sqrt(
                square_sum / (double)cols + (double)epsilon
            );
        }
        __syncthreads();
        for (unsigned long long col = threadIdx.x; col < cols; col += blockDim.x) {
            double value = (double)residual[row_base + col]
                * row_inverse
                * (1.0 + (double)scale[col]);
            output[row_base + col] = (float)value;
        }
        __syncthreads();
    }
}

extern "C" __global__ void lokai_ffn_silu_mul_host_parity_bf16(
    const float* gate,
    const float* __restrict__ up,
    unsigned short* out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long gate_s0,
    unsigned long long gate_s1,
    unsigned long long up_s0,
    unsigned long long up_s1,
    unsigned long long out_s0,
    unsigned long long out_s1
) {
    for (unsigned long long row = blockIdx.y; row < rows; row += gridDim.y) {
        unsigned long long gate_row = row * gate_s0;
        unsigned long long up_row = row * up_s0;
        unsigned long long out_row = row * out_s0;
        unsigned long long col_stride = gridDim.x * (unsigned long long)blockDim.x;
        for (unsigned long long col = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
             col < cols;
             col += col_stride) {
            float g = gate[gate_row + col * gate_s1];
            float denom = __fadd_rn(1.0f, lokai_ffn_host_parity_expf(-g));
            float activated = __fmul_rn(__fdiv_rn(g, denom), up[up_row + col * up_s1]);
            out[out_row + col * out_s1] = lokai_f32_to_bf16_rne(activated);
        }
    }
}

extern "C" __global__ void lokai_mtp_append_kv_rows_host_rotary_f32(
    const float* projected_k,
    const float* projected_v,
    const float* k_norm_weight,
    const float* rotary_cos,
    const float* rotary_sin,
    float* k_cache,
    float* v_cache,
    unsigned long long rows,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    unsigned long long prior_rows,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    if (threadIdx.x != 0U || row >= rows || head >= kv_heads ||
        head_dim != 256ULL || rope_dim != 64ULL) {
        return;
    }
    unsigned long long projected_base = (row * kv_heads + head) * head_dim;
    unsigned long long cache_base = ((prior_rows + row) * kv_heads + head) * head_dim;
    double square_sum = 0.0;
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        double value = (double)projected_k[projected_base + dim];
        square_sum += value * value;
    }
    double inverse = 1.0 / sqrt(square_sum / (double)head_dim + (double)eps);
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        k_cache[cache_base + dim] = (float)(
            (double)projected_k[projected_base + dim] * inverse *
            (1.0 + (double)k_norm_weight[dim])
        );
        v_cache[cache_base + dim] = projected_v[projected_base + dim];
    }
    unsigned long long half = rope_dim / 2ULL;
    unsigned long long rotary_base = row * half;
    for (unsigned long long dim = 0ULL; dim < half; ++dim) {
        float cosine = rotary_cos[rotary_base + dim];
        float sine = rotary_sin[rotary_base + dim];
        float left = k_cache[cache_base + dim];
        float right = k_cache[cache_base + dim + half];
        k_cache[cache_base + dim] = __fsub_rn(
            __fmul_rn(left, cosine),
            __fmul_rn(right, sine)
        );
        k_cache[cache_base + dim + half] = __fadd_rn(
            __fmul_rn(right, cosine),
            __fmul_rn(left, sine)
        );
    }
}

extern "C" __global__ void lokai_mtp_attention_rows_host_parity_bf16(
    const float* projected_q,
    const float* q_norm_weight,
    const float* rotary_cos,
    const float* rotary_sin,
    const float* k_cache,
    const float* v_cache,
    unsigned short* output_bf16,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long kv_heads,
    unsigned long long head_dim,
    unsigned long long rope_dim,
    unsigned long long prior_rows,
    float eps
) {
    unsigned long long head = blockIdx.x;
    unsigned long long row = blockIdx.y;
    if (threadIdx.x != 0U || row >= rows || head >= heads ||
        heads != 24ULL || kv_heads != 4ULL || head_dim != 256ULL ||
        rope_dim != 64ULL) {
        return;
    }
    float query[256];
    float weights[256];
    unsigned long long q_base = (row * heads + head) * 2ULL * head_dim;
    double square_sum = 0.0;
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        double value = (double)projected_q[q_base + dim];
        square_sum += value * value;
    }
    double inverse = 1.0 / sqrt(square_sum / (double)head_dim + (double)eps);
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        query[dim] = (float)(
            (double)projected_q[q_base + dim] * inverse *
            (1.0 + (double)q_norm_weight[dim])
        );
    }
    unsigned long long half = rope_dim / 2ULL;
    unsigned long long rotary_base = row * half;
    for (unsigned long long dim = 0ULL; dim < half; ++dim) {
        float cosine = rotary_cos[rotary_base + dim];
        float sine = rotary_sin[rotary_base + dim];
        float left = query[dim];
        float right = query[dim + half];
        query[dim] = __fsub_rn(
            __fmul_rn(left, cosine),
            __fmul_rn(right, sine)
        );
        query[dim + half] = __fadd_rn(
            __fmul_rn(right, cosine),
            __fmul_rn(left, sine)
        );
    }

    unsigned long long repeats = heads / kv_heads;
    unsigned long long kv_head = head / repeats;
    unsigned long long prefix_rows = prior_rows + row + 1ULL;
    float scale = 1.0f / sqrtf((float)head_dim);
    float maximum = -3.402823466e+38f;
    for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
        unsigned long long k_base = (source * kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
            score = __fadd_rn(score, __fmul_rn(query[dim], k_cache[k_base + dim]));
        }
        score = __fmul_rn(score, scale);
        weights[source] = score;
        if (score > maximum) maximum = score;
    }
    float denominator = 0.0f;
    for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
        float weight = lokai_ffn_host_parity_expf(weights[source] - maximum);
        weights[source] = weight;
        denominator = __fadd_rn(denominator, weight);
    }
    for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
        weights[source] = __fdiv_rn(weights[source], denominator);
    }

    unsigned long long output_base = (row * heads + head) * head_dim;
    for (unsigned long long dim = 0ULL; dim < head_dim; ++dim) {
        float attended = 0.0f;
        for (unsigned long long source = 0ULL; source < prefix_rows; ++source) {
            unsigned long long v_base = (source * kv_heads + kv_head) * head_dim;
            attended = __fadd_rn(
                attended,
                __fmul_rn(weights[source], v_cache[v_base + dim])
            );
        }
        float gate = projected_q[q_base + head_dim + dim];
        gate = fminf(60.0f, fmaxf(-60.0f, gate));
        float sigmoid = __fdiv_rn(
            1.0f,
            __fadd_rn(1.0f, lokai_ffn_host_parity_expf(-gate))
        );
        output_bf16[output_base + dim] =
            lokai_f32_to_bf16_rne(__fmul_rn(attended, sigmoid));
    }
}
