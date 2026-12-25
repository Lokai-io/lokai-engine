__device__ __forceinline__ float lokai_bf16_to_f32(unsigned short value) {
    return __uint_as_float(((unsigned int)value) << 16);
}

__device__ __forceinline__ unsigned short lokai_f32_to_bf16_rne(float value) {
    unsigned int bits = __float_as_uint(value);
    unsigned int rounding_bias = 0x7fffU + ((bits >> 16) & 1U);
    return (unsigned short)((bits + rounding_bias) >> 16);
}

extern "C" __global__ void lokai_tensor_f32_to_bf16(
    const float* __restrict__ input,
    unsigned short* __restrict__ output,
    unsigned long long values
) {
    unsigned long long index =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < values) {
        output[index] = lokai_f32_to_bf16_rne(input[index]);
    }
}

extern "C" __global__ void lokai_tensor_bias_add_f32(
    const float* __restrict__ input,
    const unsigned short* __restrict__ bias,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long index =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long values = rows * cols;
    if (index < values) {
        output[index] = input[index] + lokai_bf16_to_f32(bias[index % cols]);
    }
}

extern "C" __global__ void lokai_tensor_bias_residual_f32(
    const float* __restrict__ update,
    const float* __restrict__ residual,
    const unsigned short* __restrict__ bias,
    float* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long index =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long values = rows * cols;
    if (index < values) {
        float projected = update[index] + lokai_bf16_to_f32(bias[index % cols]);
        output[index] = projected + residual[index];
    }
}

extern "C" __global__ void lokai_tensor_layer_norm_affine_f32_to_bf16(
    const float* __restrict__ input,
    const unsigned short* __restrict__ scale,
    const unsigned short* __restrict__ shift,
    unsigned short* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols,
    float eps
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    extern __shared__ float reduction[];
    unsigned int tid = threadIdx.x;
    unsigned long long base = row * cols;
    float local_sum = 0.0F;
    for (unsigned long long col = tid; col < cols; col += blockDim.x) {
        local_sum += input[base + col];
    }
    reduction[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }
    float mean = reduction[0] / (float)cols;

    float local_variance = 0.0F;
    for (unsigned long long col = tid; col < cols; col += blockDim.x) {
        float centered = input[base + col] - mean;
        local_variance = fmaf(centered, centered, local_variance);
    }
    reduction[tid] = local_variance;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }
    float inverse = rsqrtf(reduction[0] / (float)cols + eps);
    for (unsigned long long col = tid; col < cols; col += blockDim.x) {
        float normalized = (input[base + col] - mean) * inverse;
        float affine = normalized * lokai_bf16_to_f32(scale[col]) +
            lokai_bf16_to_f32(shift[col]);
        output[base + col] = lokai_f32_to_bf16_rne(affine);
    }
}

extern "C" __global__ void lokai_tensor_layer_norm_affine_f32_to_bf16_serial_moments(
    const float* __restrict__ input,
    const unsigned short* __restrict__ scale,
    const unsigned short* __restrict__ shift,
    unsigned short* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols,
    float eps
) {
    unsigned long long row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    extern __shared__ float moments[];
    unsigned int tid = threadIdx.x;
    unsigned long long base = row * cols;
    if (tid == 0U) {
        float sum = 0.0F;
        for (unsigned long long col = 0; col < cols; ++col) {
            sum += input[base + col];
        }
        float mean = sum / (float)cols;
        float variance = 0.0F;
        for (unsigned long long col = 0; col < cols; ++col) {
            float centered = input[base + col] - mean;
            variance = fmaf(centered, centered, variance);
        }
        moments[0] = mean;
        moments[1] = rsqrtf(variance / (float)cols + eps);
    }
    __syncthreads();
    float mean = moments[0];
    float inverse = moments[1];
    for (unsigned long long col = tid; col < cols; col += blockDim.x) {
        float normalized = (input[base + col] - mean) * inverse;
        float affine = normalized * lokai_bf16_to_f32(scale[col]) +
            lokai_bf16_to_f32(shift[col]);
        output[base + col] = lokai_f32_to_bf16_rne(affine);
    }
}

extern "C" __global__ void lokai_tensor_bias_gelu_f32_to_bf16(
    const float* __restrict__ input,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ output,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long index =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long values = rows * cols;
    if (index < values) {
        constexpr float gelu_cubic = 0.044715F;
        constexpr float gelu_scale = 0.7978846F;
        float value = input[index] + lokai_bf16_to_f32(bias[index % cols]);
        float cubic = value * value * value;
        float activated = 0.5F * value *
            (1.0F + tanhf(gelu_scale * (value + gelu_cubic * cubic)));
        output[index] = lokai_f32_to_bf16_rne(activated);
    }
}
