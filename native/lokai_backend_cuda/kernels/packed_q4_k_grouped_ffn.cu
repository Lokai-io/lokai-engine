// Pointer-table dispatch keeps selected Q4_K experts in the shared MoE pipeline.
// Pack each pair's scale and minimum fields into two registers before the
// warp broadcast. Keep each lane's FP32 operations and reduction order intact.
__device__ __forceinline__ float lokai_q4_grouped_accumulate_header(
    const unsigned char* weight, unsigned int pair, unsigned int segment,
    int activation0, int activation1, int activation_sum0, int activation_sum1,
    float activation_scale0, float activation_scale1, float sum
) {
    unsigned int halves = 0U, parameters = 0U;
    if (segment == 0U) {
        const uint4 header = *reinterpret_cast<const uint4*>(weight);
        halves = header.x;
        const unsigned int shift = (pair & 1U) * 16U;
        const unsigned int scales = header.y >> shift;
        const unsigned int minima = header.z >> shift;
        const unsigned int mixed = header.w >> shift;
        const unsigned int s = pair < 2U ? (scales & 0x3f3fU)
            : ((mixed & 0x0f0fU) | ((scales >> 2U) & 0x3030U));
        const unsigned int m = pair < 2U ? (minima & 0x3f3fU)
            : (((mixed >> 4U) & 0x0f0fU) | ((minima >> 2U) & 0x3030U));
        parameters = s | (m << 16U);
    }
    halves = __shfl_sync(0xffffffffU, halves, 0);
    parameters = __shfl_sync(0xffffffffU, parameters, pair * 8U);
    const float d = lokai_packed_f16_to_f32((unsigned short)halves);
    const float dmin = lokai_packed_f16_to_f32((unsigned short)(halves >> 16U));
    const unsigned int packed = *reinterpret_cast<const unsigned int*>(weight + 16U + pair * 32U + segment * 4U);
    const int dot0 = lokai_packed_dp4a((int)(packed & 0x0f0f0f0fU), activation0, 0);
    const int dot1 = lokai_packed_dp4a((int)((packed >> 4U) & 0x0f0f0f0fU), activation1, 0);
    sum += activation_scale0 *
        (d * (float)(parameters & 63U) * (float)dot0 -
         dmin * (float)((parameters >> 16U) & 63U) * (float)activation_sum0);
    sum += activation_scale1 *
        (d * (float)((parameters >> 8U) & 63U) * (float)dot1 -
         dmin * (float)(parameters >> 24U) * (float)activation_sum1);
    return sum;
}

template <bool Pair>
__device__ __forceinline__ void lokai_q4_grouped_header_row(
    const unsigned char* first, const unsigned char* second,
    const signed char* q8, const float* scales, unsigned long long row,
    unsigned long long cols, float* first_result, float* second_result
) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int pair = lane >> 3U;
    const unsigned int segment = lane & 7U;
    const unsigned long long blocks = cols / 256ULL;
    const unsigned long long row_base = row * blocks * 144ULL;
    float first_sum = 0.0f, second_sum = 0.0f;
    for (unsigned long long block = 0; block < blocks; ++block) {
        const unsigned long long start = block * 256ULL + pair * 64U + segment * 4U;
        const int a0 = *reinterpret_cast<const int*>(q8 + start);
        const int a1 = *reinterpret_cast<const int*>(q8 + start + 32U);
        const int s0 = lokai_packed_dp4a(0x01010101, a0, 0);
        const int s1 = lokai_packed_dp4a(0x01010101, a1, 0);
        const float d0 = scales[block * 8ULL + pair * 2U];
        const float d1 = scales[block * 8ULL + pair * 2U + 1U];
        const unsigned long long offset = row_base + block * 144ULL;
        first_sum = lokai_q4_grouped_accumulate_header(first + offset, pair, segment,
            a0, a1, s0, s1, d0, d1, first_sum);
        if (Pair) {
            second_sum = lokai_q4_grouped_accumulate_header(second + offset, pair, segment,
                a0, a1, s0, s1, d0, d1, second_sum);
        }
    }
#pragma unroll
    for (unsigned int offset = 16U; offset > 0U; offset >>= 1U) {
        first_sum += __shfl_down_sync(0xffffffffU, first_sum, offset);
        if (Pair) second_sum += __shfl_down_sync(0xffffffffU, second_sum, offset);
    }
    *first_result = first_sum;
    if (Pair) *second_result = second_sum;
}

template <bool Header>
__device__ __forceinline__ void lokai_q4_grouped_gate_up(
    const unsigned long long* gate_addresses,
    const unsigned long long* up_addresses,
    const signed char* q8,
    const float* scales,
    float* activated,
    unsigned long long experts,
    unsigned long long rows,
    unsigned long long cols
) {
    const unsigned long long expert = blockIdx.z;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x / 32U)
        + threadIdx.x / 32U;
    if (!gate_addresses || !up_addresses || !q8 || !scales || !activated
        || expert >= experts || row >= rows || !cols || (cols & 255ULL)) return;
    const auto* gate = (const unsigned char*)gate_addresses[expert];
    const auto* up = (const unsigned char*)up_addresses[expert];
    if (!gate || !up) {
        if (!lane) activated[expert * rows + row] = 0.0f;
        return;
    }
    float g, u;
    if (Header != 0 && ((gate_addresses[expert] | up_addresses[expert]) & 15ULL) == 0) {
        lokai_q4_grouped_header_row<true>(gate, up, q8, scales, row, cols, &g, &u);
    } else {
        lokai_cuda_packed_q4_k_q8_1_row_dot_pair(gate, up, q8, scales, row, cols, &g, &u);
    }
    if (!lane) activated[expert * rows + row] = (g / (1.0f + expf(-g))) * u;
}

#define LOKAI_Q4_GROUPED_GATE(name, header) \
extern "C" __global__ void name(const unsigned long long* gate, const unsigned long long* up, \
    const signed char* q8, const float* scales, float* activated, unsigned long long experts, \
    unsigned long long rows, unsigned long long cols) { \
    lokai_q4_grouped_gate_up<header>(gate, up, q8, scales, activated, experts, rows, cols); \
}
LOKAI_Q4_GROUPED_GATE(lokai_cuda_packed_q4_k_grouped_gate_up_silu_q8_pb1_f32, false)
LOKAI_Q4_GROUPED_GATE(lokai_cuda_packed_q4_k_grouped_gate_up_header_q8_pb1_f32, true)
#undef LOKAI_Q4_GROUPED_GATE

template <bool Header>
__device__ __forceinline__ void lokai_q4_grouped_linear(
    const unsigned long long* addresses,
    const signed char* q8,
    const float* scales,
    float* output,
    unsigned long long experts,
    unsigned long long rows,
    unsigned long long cols
) {
    const unsigned long long expert = blockIdx.z;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x / 32U)
        + threadIdx.x / 32U;
    if (!addresses || !q8 || !scales || !output || expert >= experts || row >= rows
        || !cols || (cols & 255ULL)) return;
    const auto* weight = (const unsigned char*)addresses[expert];
    if (!weight) {
        if (!lane) output[expert * rows + row] = 0.0f;
        return;
    }
    const signed char* input = q8 + expert * cols;
    const float* input_scales = scales + expert * (cols / 32ULL);
    float value;
    if (Header != 0 && (addresses[expert] & 15ULL) == 0) {
        lokai_q4_grouped_header_row<false>(weight, nullptr, input, input_scales,
            row, cols, &value, nullptr);
    } else {
        value = lokai_cuda_packed_q4_k_q8_1_row_dot(weight, input, input_scales, row, cols);
    }
    if (!lane) output[expert * rows + row] = value;
}

#define LOKAI_Q4_GROUPED_LINEAR(name, header) \
extern "C" __global__ void name(const unsigned long long* weight, const signed char* q8, \
    const float* scales, float* output, unsigned long long experts, \
    unsigned long long rows, unsigned long long cols) { \
    lokai_q4_grouped_linear<header>(weight, q8, scales, output, experts, rows, cols); \
}
LOKAI_Q4_GROUPED_LINEAR(lokai_cuda_packed_q4_k_grouped_linear_q8_pb1_f32, false)
LOKAI_Q4_GROUPED_LINEAR(lokai_cuda_packed_q4_k_grouped_linear_header_q8_pb1_f32, true)
#undef LOKAI_Q4_GROUPED_LINEAR

// Each CTA produces one complete Q8 group using the same Q4 dot and Q8
// rounding as the two kernels it replaces. The down projection consumes it directly.
extern "C" __global__ void lokai_cuda_packed_q4_k_grouped_gate_up_to_q8_pb1(
    const unsigned long long* gate_addresses,
    const unsigned long long* up_addresses,
    const signed char* input_q8,
    const float* input_scales,
    signed char* output_q8,
    float* output_scales,
    unsigned long long rows,
    unsigned long long cols
) {
    constexpr unsigned int warps = 8;
    __shared__ float activated[32];
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    const auto* gate = (const unsigned char*)gate_addresses[blockIdx.z];
    const auto* up = (const unsigned char*)up_addresses[blockIdx.z];
    const unsigned long long row_base = (unsigned long long)blockIdx.x * 32ULL;
#pragma unroll
    for (unsigned int row = warp; row < 32; row += warps) {
        float value = 0.0f;
        if (gate && up) {
            float g, u;
            lokai_cuda_packed_q4_k_q8_1_row_dot_pair(gate, up, input_q8, input_scales,
                row_base + row, cols, &g, &u);
            if (!lane) value = (g / (1.0f + expf(-g))) * u;
        }
        if (!lane) activated[row] = value;
    }
    __syncthreads();
    if (warp == 0) {
        const float value = activated[lane];
        const float maximum = __shfl_sync(0xFFFFFFFFU, lokai_packed_warp_max(fabsf(value)), 0);
        const float scale = maximum > 0.0f ? maximum * (1.0f / 127.0f) : 0.0f;
        const int quantized = scale > 0.0f ? __float2int_rn(value / scale) : 0;
        const unsigned long long base = (unsigned long long)blockIdx.z * rows + row_base;
        output_q8[base + lane] = (signed char)max(-127, min(127, quantized));
        if (!lane) output_scales[base / 32ULL] = scale;
    }
}

extern "C" __global__ void lokai_cuda_packed_q4_k_task_gate_up_silu_q8_f32(
    const unsigned long long* gate_addresses,
    const unsigned long long* up_addresses,
    const unsigned long long* task_rows,
    const signed char* q8,
    const float* scales,
    float* activated,
    unsigned long long tasks,
    unsigned long long tokens,
    unsigned long long rows,
    unsigned long long cols
) {
    const unsigned long long task = blockIdx.z;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned long long row = (unsigned long long)blockIdx.x * (blockDim.x / 32U)
        + threadIdx.x / 32U;
    if (!gate_addresses || !up_addresses || !task_rows || !q8 || !scales || !activated
        || task >= tasks || row >= rows || !cols || (cols & 255ULL)) return;
    const auto* gate = (const unsigned char*)gate_addresses[task];
    const auto* up = (const unsigned char*)up_addresses[task];
    const unsigned long long token = task_rows[task];
    if (!gate || !up || token >= tokens) {
        if (!lane) activated[task * rows + row] = 0.0f;
        return;
    }
    float g, u;
    lokai_cuda_packed_q4_k_q8_1_row_dot_pair(gate, up, q8 + token * cols,
        scales + token * (cols / 32ULL), row, cols, &g, &u);
    if (!lane) activated[task * rows + row] = (g / (1.0f + expf(-g))) * u;
}
