// Lokai-owned ABI around the MIT ggml Q2_0/Q4_K MMQ kernels. The surrounding
// runtime, model representation, residency, routing, and receipts remain Lokai.
#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#if defined(LOKAI_Q2_MMQ_TAB)
#include "moe_mmq_tab.hpp"
#endif

#include "lokai_q4_k_mmq_abi.h"

#include <cstdint>
#include <mutex>

namespace {
std::mutex g_context_mutex;
ggml_backend_cuda_context* g_contexts[GGML_CUDA_MAX_DEVICES] = {};

bool pointer_group_format(int ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

__global__ void swiglu_interleaved_rows(
    const float* __restrict__ gate_up,
    float* __restrict__ output,
    long long rows,
    long long width
) {
    const long long column =
        (long long)blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long row = blockIdx.y;
    if (row >= rows || column >= width) {
        return;
    }
    const long long source = row * width * 2LL;
    const float gate = gate_up[source + column];
    const float up = gate_up[source + width + column];
    output[row * width + column] = (gate / (1.0f + expf(-gate))) * up;
}

__global__ void swiglu_split_values(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ output,
    long long values
) {
    const long long index =
        (long long)blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (index >= values) {
        return;
    }
    const float gate_value = gate[index];
    output[index] = (gate_value / (1.0f + expf(-gate_value))) * up[index];
}

ggml_backend_cuda_context* context_for(int device) {
    std::lock_guard<std::mutex> lock(g_context_mutex);
    if (g_contexts[device] == nullptr) {
        g_contexts[device] = new ggml_backend_cuda_context(device);
    }
    return g_contexts[device];
}
}  // namespace

int lokai_q4_k_mmq_abi() {
    return LOKAI_Q4_K_MMQ_ABI_VERSION * 100000 + (int)sizeof(mmq_args);
}

int lokai_q4_k_mmq_init(int device) {
    cudaError_t status = cudaSetDevice(device);
    if (status == cudaSuccess) {
        status = cudaFree(nullptr);
    }
    return (int)status;
}

int lokai_q4_k_mmq_run(
    int device,
    int ggml_type,
    const void* mmq_args_value,
    void* stream_value
) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
        (ggml_type != GGML_TYPE_Q2_0 && ggml_type != GGML_TYPE_Q4_K) ||
        mmq_args_value == nullptr) {
        return -1;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        return (int)cudaGetLastError();
    }
    ggml_backend_cuda_context& context = *context_for(device);
    const mmq_args& arguments = *(const mmq_args*)mmq_args_value;
    switch (ggml_type) {
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0>(
                context,
                arguments,
                (cudaStream_t)stream_value
            );
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(
                context,
                arguments,
                (cudaStream_t)stream_value
            );
            break;
        default:
            return -1;
    }
    return (int)cudaGetLastError();
}

int lokai_q_mmq_pointer_group_supports(int ggml_type) {
#if defined(LOKAI_Q2_MMQ_TAB)
    return pointer_group_format(ggml_type);
#else
    (void)ggml_type;
    return 0;
#endif
}

int lokai_q_mmq_run_tab(
    int device,
    int ggml_type,
    const void* mmq_args_value,
    const unsigned long long* weight_device_addresses,
    int weight_address_count,
    void* stream_value
) {
#if defined(LOKAI_Q2_MMQ_TAB)
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
        !lokai_q_mmq_pointer_group_supports(ggml_type) || mmq_args_value == nullptr ||
        weight_device_addresses == nullptr || weight_address_count <= 0 ||
        weight_address_count > 16) {
        return -1;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        return (int)cudaGetLastError();
    }
    strata::prefill::mmq::mmq_x_tab table{};
    for (int index = 0; index < 16; ++index) {
        const int source = index < weight_address_count ? index : 0;
        table.p[index] = reinterpret_cast<const char*>(
            static_cast<uintptr_t>(weight_device_addresses[source])
        );
    }
    ggml_backend_cuda_context& context = *context_for(device);
    const mmq_args& arguments = *(const mmq_args*)mmq_args_value;
    bool launched;
#define LOKAI_MMQ_TAB_CASE(type) \
    case type: \
        launched = strata::prefill::mmq::mul_mat_q_tab_case<type>( \
            context, arguments, table, (cudaStream_t)stream_value); \
        break
    switch (ggml_type) {
        LOKAI_MMQ_TAB_CASE(GGML_TYPE_Q2_0);
        LOKAI_MMQ_TAB_CASE(GGML_TYPE_Q4_K);
        LOKAI_MMQ_TAB_CASE(GGML_TYPE_IQ4_XS);
        LOKAI_MMQ_TAB_CASE(GGML_TYPE_IQ4_NL);
        LOKAI_MMQ_TAB_CASE(GGML_TYPE_Q8_0);
        default: return -1;
    }
#undef LOKAI_MMQ_TAB_CASE
    if (!launched) {
        return -2;
    }
    return (int)cudaGetLastError();
#else
    (void)device;
    (void)ggml_type;
    (void)mmq_args_value;
    (void)weight_device_addresses;
    (void)weight_address_count;
    (void)stream_value;
    return -3;
#endif
}

int lokai_q_mmq_quantize(
    int device,
    int ggml_type,
    const float* input,
    const int* source_rows,
    void* q8,
    long long input_cols,
    long long input_stride,
    long long rows,
    void* stream_value
) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
        !pointer_group_format(ggml_type) ||
        input == nullptr || q8 == nullptr || input_cols <= 0 ||
        input_stride < input_cols || rows <= 0) {
        return -1;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        return (int)cudaGetLastError();
    }
    const long long padded_cols = ((input_cols + 511LL) / 512LL) * 512LL;
    quantize_mmq_q8_1_cuda(
        input,
        source_rows,
        q8,
        (enum ggml_type)ggml_type,
        input_cols,
        input_stride,
        rows * input_stride,
        rows * input_stride,
        padded_cols,
        rows,
        1,
        1,
        (cudaStream_t)stream_value
    );
    return (int)cudaGetLastError();
}

#if defined(LOKAI_MMQ_SCATTER)
int lokai_q_mmq_quantize_scatter(
    int device, int ggml_type, const float* input, const int* grouped_slots, void* q8,
    long long input_cols, long long input_stride, long long tokens, int top_k, void* stream
) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !pointer_group_format(ggml_type) ||
        !input || !grouped_slots || !q8 || input_cols <= 0 || input_cols % 4 != 0 ||
        input_stride < input_cols || tokens <= 0 || top_k <= 0 ||
        tokens > INT32_MAX / top_k || input_cols > INT64_MAX - 511) {
        return -1;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        return (int)cudaGetLastError();
    }
    const long long padded = ((input_cols + 511LL) / 512LL) * 512LL;
    quantize_scatter_mmq_q8_1_cuda(input, grouped_slots, q8, (enum ggml_type)ggml_type,
        input_cols, input_stride, padded, tokens, tokens * top_k, top_k, (cudaStream_t)stream);
    return (int)cudaGetLastError();
}
#endif

int lokai_q_mmq_swiglu(
    int device,
    const float* gate_up,
    float* output,
    long long rows,
    long long width,
    void* stream_value
) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
        gate_up == nullptr || output == nullptr || rows <= 0 || width <= 0) {
        return -1;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        return (int)cudaGetLastError();
    }
    constexpr unsigned int threads = 256;
    const unsigned long long blocks_x =
        ((unsigned long long)width + threads - 1ULL) / threads;
    if (blocks_x == 0 || blocks_x > 0xffffffffULL ||
        (unsigned long long)rows > 0xffffffffULL) {
        return -1;
    }
    swiglu_interleaved_rows<<<
        dim3((unsigned int)blocks_x, (unsigned int)rows, 1),
        threads,
        0,
        (cudaStream_t)stream_value
    >>>(gate_up, output, rows, width);
    return (int)cudaGetLastError();
}

int lokai_q_mmq_swiglu_split(
    int device,
    const float* gate,
    const float* up,
    float* output,
    long long values,
    void* stream_value
) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
        gate == nullptr || up == nullptr || output == nullptr || values <= 0) {
        return -1;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        return (int)cudaGetLastError();
    }
    constexpr unsigned int threads = 256;
    const unsigned long long blocks =
        ((unsigned long long)values + threads - 1ULL) / threads;
    if (blocks == 0 || blocks > 0xffffffffULL) {
        return -1;
    }
    swiglu_split_values<<<
        (unsigned int)blocks,
        threads,
        0,
        (cudaStream_t)stream_value
    >>>(gate, up, output, values);
    return (int)cudaGetLastError();
}
