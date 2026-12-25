#pragma once

#define LOKAI_Q4_K_MMQ_ABI_VERSION 1

#if defined(_WIN32)
#define LOKAI_Q4_K_MMQ_EXPORT extern "C" __declspec(dllexport)
#else
#define LOKAI_Q4_K_MMQ_EXPORT extern "C" __attribute__((visibility("default")))
#endif

LOKAI_Q4_K_MMQ_EXPORT int lokai_q4_k_mmq_abi();
LOKAI_Q4_K_MMQ_EXPORT int lokai_q4_k_mmq_init(int device);
LOKAI_Q4_K_MMQ_EXPORT int lokai_q4_k_mmq_run(
    int device,
    int ggml_type,
    const void* mmq_args,
    void* stream
);
LOKAI_Q4_K_MMQ_EXPORT int lokai_q_mmq_pointer_group_supports(int ggml_type);
LOKAI_Q4_K_MMQ_EXPORT int lokai_q_mmq_run_tab(
    int device,
    int ggml_type,
    const void* mmq_args,
    const unsigned long long* weight_device_addresses,
    int weight_address_count,
    void* stream
);
LOKAI_Q4_K_MMQ_EXPORT int lokai_q_mmq_quantize(
    int device,
    int ggml_type,
    const float* input,
    const int* source_rows,
    void* q8,
    long long input_cols,
    long long input_stride,
    long long rows,
    void* stream
);
LOKAI_Q4_K_MMQ_EXPORT int lokai_q_mmq_swiglu(
    int device,
    const float* gate_up,
    float* output,
    long long rows,
    long long width,
    void* stream
);
LOKAI_Q4_K_MMQ_EXPORT int lokai_q_mmq_quantize_scatter(
    int device, int ggml_type, const float* input, const int* grouped_slots, void* q8,
    long long input_cols, long long input_stride, long long tokens, int top_k, void* stream
);
LOKAI_Q4_K_MMQ_EXPORT int lokai_q_mmq_swiglu_split(
    int device,
    const float* gate,
    const float* up,
    float* output,
    long long values,
    void* stream
);
