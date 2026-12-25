#define _POSIX_C_SOURCE 200809L

#include "lokai_runtime_abi.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#error "This public CUDA Driver API example currently targets Unix-like hosts."
#endif

#define LOKAI_EXPORT __attribute__((visibility("default")))

typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;

#define CUDA_SUCCESS 0

typedef CUresult (*CuInitFn)(unsigned int);
typedef CUresult (*CuDeviceGetFn)(CUdevice *, int);
typedef CUresult (*CuCtxCreateFn)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*CuCtxSetCurrentFn)(CUcontext);
typedef CUresult (*CuCtxDestroyFn)(CUcontext);
typedef CUresult (*CuModuleLoadDataFn)(CUmodule *, const void *);
typedef CUresult (*CuModuleUnloadFn)(CUmodule);
typedef CUresult (*CuModuleGetFunctionFn)(CUfunction *, CUmodule, const char *);
typedef CUresult (*CuMemAllocFn)(CUdeviceptr *, size_t);
typedef CUresult (*CuMemFreeFn)(CUdeviceptr);
typedef CUresult (*CuMemcpyHtoDFn)(CUdeviceptr, const void *, size_t);
typedef CUresult (*CuMemcpyDtoHFn)(void *, CUdeviceptr, size_t);
typedef CUresult (*CuLaunchKernelFn)(
    CUfunction,
    unsigned int,
    unsigned int,
    unsigned int,
    unsigned int,
    unsigned int,
    unsigned int,
    unsigned int,
    void *,
    void **,
    void **);
typedef CUresult (*CuCtxSynchronizeFn)(void);

typedef struct CudaApi {
    void *library;
    CuInitFn init;
    CuDeviceGetFn device_get;
    CuCtxCreateFn context_create;
    CuCtxSetCurrentFn context_set_current;
    CuCtxDestroyFn context_destroy;
    CuModuleLoadDataFn module_load_data;
    CuModuleUnloadFn module_unload;
    CuModuleGetFunctionFn module_get_function;
    CuMemAllocFn memory_allocate;
    CuMemFreeFn memory_free;
    CuMemcpyHtoDFn copy_host_to_device;
    CuMemcpyDtoHFn copy_device_to_host;
    CuLaunchKernelFn launch_kernel;
    CuCtxSynchronizeFn context_synchronize;
} CudaApi;

typedef struct CudaLinearContext {
    CudaApi api;
    CUcontext context;
    CUmodule module;
    CUfunction function;
    CUdeviceptr device_weights;
    CUdeviceptr device_input;
    CUdeviceptr device_output;
    size_t weight_capacity;
    size_t input_capacity;
    size_t output_capacity;
    uint64_t invocation_count;
    char receipt[512];
} CudaLinearContext;

static const uint8_t MODULE_ID[] = "community.example.cuda.f32_linear.v1";
static const uint8_t PRIMITIVE_ID[] = "lokai.f32.linear.v1";
static const uint8_t BACKEND_ID[] = "cuda";
static const uint8_t F32_ID[] = "f32";
static const uint8_t WEIGHT_ROLE[] = "weight";
static const uint8_t INPUT_ROLE[] = "input";
static const uint8_t OUTPUT_ROLE[] = "output";
static const uint8_t MANIFEST[] =
    "{\"schema\":\"lokai.primitive_module_abi.v1\",\"abi_version\":1,"
    "\"module_id\":\"community.example.cuda.f32_linear.v1\","
    "\"purpose\":\"independent_public_cuda_driver_api_example\","
    "\"primitives\":[{\"primitive_id\":\"lokai.f32.linear.v1\","
    "\"backend\":\"cuda\",\"memory_domain\":\"host\",\"storage_format\":\"f32\","
    "\"device_execution\":\"module_private_cuda_context\"}],"
    "\"qualification\":{\"trust_claimed\":false,\"promotion_claimed\":false,"
    "\"device_buffer_interop_claimed\":false,\"protected_scheduler_included\":false}}";

static const char CUDA_LINEAR_PTX[] =
    ".version 6.0\n"
    ".target sm_52\n"
    ".address_size 64\n"
    ".visible .entry lokai_f32_matvec(\n"
    "    .param .u64 weights_ptr,\n"
    "    .param .u64 input_ptr,\n"
    "    .param .u64 output_ptr,\n"
    "    .param .u32 rows,\n"
    "    .param .u32 columns\n"
    ") {\n"
    "    .reg .pred %p<3>;\n"
    "    .reg .b32 %r<10>;\n"
    "    .reg .b64 %rd<10>;\n"
    "    .reg .f32 %f<4>;\n"
    "    ld.param.u64 %rd1, [weights_ptr];\n"
    "    ld.param.u64 %rd2, [input_ptr];\n"
    "    ld.param.u64 %rd3, [output_ptr];\n"
    "    ld.param.u32 %r5, [rows];\n"
    "    ld.param.u32 %r6, [columns];\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.s32 %r4, %r1, %r2, %r3;\n"
    "    setp.ge.u32 %p1, %r4, %r5;\n"
    "    @%p1 bra DONE;\n"
    "    mov.f32 %f1, 0f00000000;\n"
    "    mov.u32 %r7, 0;\n"
    "LOOP:\n"
    "    setp.ge.u32 %p2, %r7, %r6;\n"
    "    @%p2 bra STORE;\n"
    "    mad.lo.s32 %r8, %r4, %r6, %r7;\n"
    "    mul.wide.u32 %rd4, %r8, 4;\n"
    "    add.s64 %rd5, %rd1, %rd4;\n"
    "    mul.wide.u32 %rd6, %r7, 4;\n"
    "    add.s64 %rd7, %rd2, %rd6;\n"
    "    ld.global.f32 %f2, [%rd5];\n"
    "    ld.global.f32 %f3, [%rd7];\n"
    "    fma.rn.f32 %f1, %f2, %f3, %f1;\n"
    "    add.u32 %r7, %r7, 1;\n"
    "    bra LOOP;\n"
    "STORE:\n"
    "    mul.wide.u32 %rd8, %r4, 4;\n"
    "    add.s64 %rd9, %rd3, %rd8;\n"
    "    st.global.f32 [%rd9], %f1;\n"
    "DONE:\n"
    "    ret;\n"
    "}\n";

static int bytes_equal(LokaiBytesV1 value, const uint8_t *expected, size_t expected_len) {
    return value.ptr != NULL && value.len == expected_len &&
           memcmp(value.ptr, expected, expected_len) == 0;
}

static int valid_header(LokaiAbiHeaderV1 header, size_t expected_size) {
    return header.abi_version == LOKAI_RUNTIME_ABI_VERSION_V1 &&
           header.struct_size >= expected_size;
}

static uint64_t monotonic_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        return 0;
    }
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

static void *required_symbol(void *library, const char *name) {
    dlerror();
    void *symbol = dlsym(library, name);
    return dlerror() == NULL ? symbol : NULL;
}

static int load_cuda_api(CudaApi *api) {
    memset(api, 0, sizeof(*api));
    api->library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (api->library == NULL) {
        return 0;
    }
#define LOAD_CUDA(member, type, symbol)                                      \
    do {                                                                      \
        api->member = (type)required_symbol(api->library, symbol);             \
        if (api->member == NULL) {                                            \
            dlclose(api->library);                                            \
            memset(api, 0, sizeof(*api));                                     \
            return 0;                                                         \
        }                                                                     \
    } while (0)
    LOAD_CUDA(init, CuInitFn, "cuInit");
    LOAD_CUDA(device_get, CuDeviceGetFn, "cuDeviceGet");
    LOAD_CUDA(context_create, CuCtxCreateFn, "cuCtxCreate_v2");
    LOAD_CUDA(context_set_current, CuCtxSetCurrentFn, "cuCtxSetCurrent");
    LOAD_CUDA(context_destroy, CuCtxDestroyFn, "cuCtxDestroy_v2");
    LOAD_CUDA(module_load_data, CuModuleLoadDataFn, "cuModuleLoadData");
    LOAD_CUDA(module_unload, CuModuleUnloadFn, "cuModuleUnload");
    LOAD_CUDA(module_get_function, CuModuleGetFunctionFn, "cuModuleGetFunction");
    LOAD_CUDA(memory_allocate, CuMemAllocFn, "cuMemAlloc_v2");
    LOAD_CUDA(memory_free, CuMemFreeFn, "cuMemFree_v2");
    LOAD_CUDA(copy_host_to_device, CuMemcpyHtoDFn, "cuMemcpyHtoD_v2");
    LOAD_CUDA(copy_device_to_host, CuMemcpyDtoHFn, "cuMemcpyDtoH_v2");
    LOAD_CUDA(launch_kernel, CuLaunchKernelFn, "cuLaunchKernel");
    LOAD_CUDA(context_synchronize, CuCtxSynchronizeFn, "cuCtxSynchronize");
#undef LOAD_CUDA
    return 1;
}

static void release_device_buffers(CudaLinearContext *context) {
    if (context->context != NULL) {
        context->api.context_set_current(context->context);
    }
    if (context->device_weights != 0) {
        context->api.memory_free(context->device_weights);
    }
    if (context->device_input != 0) {
        context->api.memory_free(context->device_input);
    }
    if (context->device_output != 0) {
        context->api.memory_free(context->device_output);
    }
    context->device_weights = 0;
    context->device_input = 0;
    context->device_output = 0;
    context->weight_capacity = 0;
    context->input_capacity = 0;
    context->output_capacity = 0;
}

static int ensure_device_buffer(
    CudaLinearContext *context,
    CUdeviceptr *buffer,
    size_t *capacity,
    size_t required) {
    if (*capacity >= required && *buffer != 0) {
        return 1;
    }
    if (*buffer != 0 && context->api.memory_free(*buffer) != CUDA_SUCCESS) {
        return 0;
    }
    *buffer = 0;
    *capacity = 0;
    if (context->api.memory_allocate(buffer, required) != CUDA_SUCCESS) {
        return 0;
    }
    *capacity = required;
    return 1;
}

static int valid_view(
    const LokaiPrimitiveTensorViewV1 *view,
    const uint8_t *role,
    size_t role_len,
    uint32_t access) {
    return view != NULL && valid_header(view->header, sizeof(*view)) &&
           bytes_equal(view->role, role, role_len) &&
           bytes_equal(view->storage_format, F32_ID, sizeof(F32_ID) - 1) &&
           view->data != NULL && view->memory_domain == LOKAI_PRIMITIVE_MEMORY_HOST &&
           view->access_flags == access && view->device_ordinal == 0 &&
           view->element_count > 0 &&
           view->byte_len == view->element_count * sizeof(float);
}

static void destroy_cuda_context(CudaLinearContext *context) {
    if (context == NULL) {
        return;
    }
    release_device_buffers(context);
    if (context->module != NULL) {
        context->api.module_unload(context->module);
    }
    if (context->context != NULL) {
        context->api.context_destroy(context->context);
    }
    if (context->api.library != NULL) {
        dlclose(context->api.library);
    }
    free(context);
}

static int32_t create_context(
    const LokaiSessionOpenV1 *request,
    LokaiPrimitiveContextHandleV1 *context_out) {
    if (request == NULL || context_out == NULL ||
        !valid_header(request->header, sizeof(*request)) ||
        !bytes_equal(request->backend_id, BACKEND_ID, sizeof(BACKEND_ID) - 1) ||
        request->sealed_phase_a_contract.ptr == NULL ||
        request->sealed_phase_a_contract.len == 0) {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    CudaLinearContext *context = (CudaLinearContext *)calloc(1, sizeof(*context));
    if (context == NULL || !load_cuda_api(&context->api)) {
        free(context);
        return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
    }
    CUdevice device = 0;
    if (context->api.init(0) != CUDA_SUCCESS ||
        context->api.device_get(&device, 0) != CUDA_SUCCESS ||
        context->api.context_create(&context->context, 0, device) != CUDA_SUCCESS ||
        context->api.module_load_data(&context->module, CUDA_LINEAR_PTX) != CUDA_SUCCESS ||
        context->api.module_get_function(
            &context->function, context->module, "lokai_f32_matvec") != CUDA_SUCCESS) {
        destroy_cuda_context(context);
        return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
    }
    *context_out = context;
    return LOKAI_RUNTIME_STATUS_OK;
}

static int32_t execute_primitive(
    LokaiPrimitiveContextHandleV1 opaque_context,
    const LokaiPrimitiveExecuteRequestV1 *request,
    LokaiPrimitiveExecutionResultV1 *result_out) {
    if (opaque_context == NULL || request == NULL || result_out == NULL ||
        !valid_header(request->header, sizeof(*request)) ||
        !bytes_equal(request->primitive_id, PRIMITIVE_ID, sizeof(PRIMITIVE_ID) - 1) ||
        !bytes_equal(request->backend_id, BACKEND_ID, sizeof(BACKEND_ID) - 1) ||
        request->input_count != 2 || request->output_count != 1 ||
        request->inputs == NULL || request->outputs == NULL) {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    const LokaiPrimitiveTensorViewV1 *weight = &request->inputs[0];
    const LokaiPrimitiveTensorViewV1 *input = &request->inputs[1];
    LokaiPrimitiveTensorViewV1 *output = &request->outputs[0];
    if (!valid_view(weight, WEIGHT_ROLE, sizeof(WEIGHT_ROLE) - 1, LOKAI_PRIMITIVE_ACCESS_READ) ||
        !valid_view(input, INPUT_ROLE, sizeof(INPUT_ROLE) - 1, LOKAI_PRIMITIVE_ACCESS_READ) ||
        !valid_view(output, OUTPUT_ROLE, sizeof(OUTPUT_ROLE) - 1, LOKAI_PRIMITIVE_ACCESS_WRITE) ||
        weight->rank != 2 || input->rank != 1 || output->rank != 1 ||
        weight->dims[1] != input->dims[0] || weight->dims[0] != output->dims[0] ||
        weight->dims[0] > UINT32_MAX || weight->dims[1] > UINT32_MAX ||
        weight->strides_bytes[1] != sizeof(float) ||
        weight->strides_bytes[0] != weight->dims[1] * sizeof(float) ||
        input->strides_bytes[0] != sizeof(float) ||
        output->strides_bytes[0] != sizeof(float)) {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }

    CudaLinearContext *context = (CudaLinearContext *)opaque_context;
    const size_t weight_bytes = (size_t)weight->byte_len;
    const size_t input_bytes = (size_t)input->byte_len;
    const size_t output_bytes = (size_t)output->byte_len;
    const uint32_t rows = (uint32_t)weight->dims[0];
    const uint32_t columns = (uint32_t)weight->dims[1];
    const uint64_t started = monotonic_ns();
    if (context->api.context_set_current(context->context) != CUDA_SUCCESS ||
        !ensure_device_buffer(
            context, &context->device_weights, &context->weight_capacity, weight_bytes) ||
        !ensure_device_buffer(
            context, &context->device_input, &context->input_capacity, input_bytes) ||
        !ensure_device_buffer(
            context, &context->device_output, &context->output_capacity, output_bytes) ||
        context->api.copy_host_to_device(
            context->device_weights, weight->data, weight_bytes) != CUDA_SUCCESS ||
        context->api.copy_host_to_device(
            context->device_input, input->data, input_bytes) != CUDA_SUCCESS) {
        return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
    }

    void *parameters[] = {
        &context->device_weights,
        &context->device_input,
        &context->device_output,
        (void *)&rows,
        (void *)&columns,
    };
    const unsigned int threads = 256;
    const unsigned int blocks = (rows + threads - 1) / threads;
    if (context->api.launch_kernel(
            context->function,
            blocks,
            1,
            1,
            threads,
            1,
            1,
            0,
            NULL,
            parameters,
            NULL) != CUDA_SUCCESS ||
        context->api.context_synchronize() != CUDA_SUCCESS ||
        context->api.copy_device_to_host(
            output->data, context->device_output, output_bytes) != CUDA_SUCCESS) {
        return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
    }

    context->invocation_count += 1;
    const uint64_t elapsed = monotonic_ns() - started;
    const int receipt_len = snprintf(
        context->receipt,
        sizeof(context->receipt),
        "{\"schema\":\"lokai.primitive_execution_receipt.v1\","
        "\"status\":\"completed\",\"implementation\":\"public_cuda_driver_api_example\","
        "\"primitive_id\":\"lokai.f32.linear.v1\",\"backend\":\"cuda\","
        "\"memory_domain\":\"host\",\"device_execution\":\"cuda_driver\","
        "\"rows\":%u,\"columns\":%u,\"invocation\":%llu,\"module_elapsed_ns\":%llu}",
        rows,
        columns,
        (unsigned long long)context->invocation_count,
        (unsigned long long)elapsed);
    if (receipt_len <= 0 || (size_t)receipt_len >= sizeof(context->receipt)) {
        return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
    }
    memset(result_out, 0, sizeof(*result_out));
    result_out->header.abi_version = LOKAI_RUNTIME_ABI_VERSION_V1;
    result_out->header.struct_size = sizeof(*result_out);
    result_out->status = LOKAI_RUNTIME_STATUS_OK;
    result_out->receipt.ptr = (const uint8_t *)context->receipt;
    result_out->receipt.len = (uint64_t)receipt_len;
    result_out->module_elapsed_ns = elapsed;
    return LOKAI_RUNTIME_STATUS_OK;
}

static void release_result(
    LokaiPrimitiveContextHandleV1 context,
    LokaiPrimitiveExecutionResultV1 *result) {
    (void)context;
    if (result != NULL) {
        memset(result, 0, sizeof(*result));
        result->header.abi_version = LOKAI_RUNTIME_ABI_VERSION_V1;
        result->header.struct_size = sizeof(*result);
        result->status = LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
    }
}

static void destroy_context(LokaiPrimitiveContextHandleV1 context) {
    destroy_cuda_context((CudaLinearContext *)context);
}

static int32_t query_manifest(LokaiBytesV1 *manifest_out) {
    if (manifest_out == NULL) {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    manifest_out->ptr = MANIFEST;
    manifest_out->len = sizeof(MANIFEST) - 1;
    return LOKAI_RUNTIME_STATUS_OK;
}

static const LokaiPrimitiveModuleV1 MODULE = {
    {LOKAI_RUNTIME_ABI_VERSION_V1, sizeof(LokaiPrimitiveModuleV1)},
    LOKAI_MODULE_KIND_BACKEND_PROVIDER | LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER |
        LOKAI_MODULE_TRUST_REQUIRES_SANDBOX,
    {MODULE_ID, sizeof(MODULE_ID) - 1},
    {0x16, 0x9d, 0x62, 0x51, 0x73, 0x9a, 0xc4, 0x20,
     0x87, 0x22, 0x11, 0x3f, 0x65, 0x09, 0xa7, 0x44,
     0x31, 0x52, 0x88, 0xe9, 0x6c, 0x2f, 0xd0, 0x1a,
     0x7d, 0xb3, 0x4c, 0x95, 0x08, 0xe1, 0x27, 0x6b},
    create_context,
    execute_primitive,
    release_result,
    destroy_context,
    query_manifest,
    {0}};

LOKAI_EXPORT const LokaiPrimitiveModuleV1 *lokai_primitive_module_v1(
    uint32_t host_abi_version) {
    return host_abi_version == LOKAI_RUNTIME_ABI_VERSION_V1 ? &MODULE : NULL;
}
