#include "lokai_runtime_abi.h"

#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define LOKAI_EXPORT __declspec(dllexport)
#else
#define LOKAI_EXPORT __attribute__((visibility("default")))
#endif

static const uint8_t MODULE_ID[] = "community.example.c.f32_linear.v1";
static const uint8_t PRIMITIVE_ID[] = "lokai.f32.linear.v1";
static const uint8_t BACKEND_ID[] = "cpu";
static const uint8_t F32_ID[] = "f32";
static const uint8_t WEIGHT_ROLE[] = "weight";
static const uint8_t INPUT_ROLE[] = "input";
static const uint8_t OUTPUT_ROLE[] = "output";
static const uint8_t MANIFEST[] =
    "{\"schema\":\"lokai.primitive_module_abi.v1\",\"abi_version\":1,"
    "\"module_id\":\"community.example.c.f32_linear.v1\","
    "\"purpose\":\"independent_c_abi_conformance_only\","
    "\"primitives\":[{\"primitive_id\":\"lokai.f32.linear.v1\","
    "\"backend\":\"cpu\",\"memory_domain\":\"host\",\"storage_format\":\"f32\"}],"
    "\"qualification\":{\"trust_claimed\":false,\"promotion_claimed\":false,"
    "\"performance_claimed\":false,\"cuda_device_buffers\":false,"
    "\"vulkan_buffers\":false}}";
static const uint8_t RECEIPT[] =
    "{\"schema\":\"lokai.primitive_execution_receipt.v1\",\"status\":\"completed\","
    "\"implementation\":\"independent_c_example\","
    "\"primitive_id\":\"lokai.f32.linear.v1\",\"backend\":\"cpu\","
    "\"memory_domain\":\"host\",\"storage_format\":\"f32\"}";

typedef struct ExampleContext {
    uint64_t invocation_count;
} ExampleContext;

static int bytes_equal(LokaiBytesV1 value, const uint8_t *expected, size_t expected_len) {
    return value.ptr != NULL && value.len == expected_len &&
           memcmp(value.ptr, expected, expected_len) == 0;
}

static int valid_header(LokaiAbiHeaderV1 header, size_t expected_size) {
    return header.abi_version == LOKAI_RUNTIME_ABI_VERSION_V1 &&
           header.struct_size >= expected_size;
}

static int valid_view(
    const LokaiPrimitiveTensorViewV1 *view,
    const uint8_t *role,
    size_t role_len,
    uint32_t access) {
    return view != NULL &&
           valid_header(view->header, sizeof(*view)) &&
           bytes_equal(view->role, role, role_len) &&
           bytes_equal(view->storage_format, F32_ID, sizeof(F32_ID) - 1) &&
           view->data != NULL &&
           view->memory_domain == LOKAI_PRIMITIVE_MEMORY_HOST &&
           view->access_flags == access &&
           view->device_ordinal == 0 &&
           view->element_count > 0 &&
           view->byte_len == view->element_count * sizeof(float);
}

static int32_t create_context(
    const LokaiSessionOpenV1 *request,
    LokaiPrimitiveContextHandleV1 *context_out) {
    if (request == NULL || context_out == NULL ||
        !valid_header(request->header, sizeof(*request)) ||
        request->sealed_phase_a_contract.ptr == NULL ||
        request->sealed_phase_a_contract.len == 0) {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    ExampleContext *context = (ExampleContext *)calloc(1, sizeof(*context));
    if (context == NULL) {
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
        weight->strides_bytes[1] != sizeof(float) ||
        weight->strides_bytes[0] != weight->dims[1] * sizeof(float) ||
        input->strides_bytes[0] != sizeof(float) ||
        output->strides_bytes[0] != sizeof(float)) {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }

    const size_t rows = (size_t)weight->dims[0];
    const size_t columns = (size_t)weight->dims[1];
    const float *weights = (const float *)weight->data;
    const float *inputs = (const float *)input->data;
    float *outputs = (float *)output->data;
    for (size_t row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (size_t column = 0; column < columns; ++column) {
            sum += weights[row * columns + column] * inputs[column];
        }
        outputs[row] = sum;
    }

    ((ExampleContext *)opaque_context)->invocation_count += 1;
    memset(result_out, 0, sizeof(*result_out));
    result_out->header.abi_version = LOKAI_RUNTIME_ABI_VERSION_V1;
    result_out->header.struct_size = sizeof(*result_out);
    result_out->status = LOKAI_RUNTIME_STATUS_OK;
    result_out->receipt.ptr = RECEIPT;
    result_out->receipt.len = sizeof(RECEIPT) - 1;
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
    free(context);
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
    LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX,
    {MODULE_ID, sizeof(MODULE_ID) - 1},
    {0},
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
