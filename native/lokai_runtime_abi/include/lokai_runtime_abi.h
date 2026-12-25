#ifndef LOKAI_RUNTIME_ABI_H
#define LOKAI_RUNTIME_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOKAI_RUNTIME_ABI_VERSION_V1 1u
#define LOKAI_RUNTIME_MODULE_ENTRYPOINT_V1 "lokai_runtime_module_v1"
#define LOKAI_RUNTIME_CANCEL_SESSION_V1 "lokai_runtime_cancel_session_v1"
#define LOKAI_PRIMITIVE_MODULE_ENTRYPOINT_V1 "lokai_primitive_module_v1"

#define LOKAI_RUNTIME_STATUS_OK 0
#define LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT -1
#define LOKAI_RUNTIME_STATUS_ABI_MISMATCH -2
#define LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED -3
#define LOKAI_RUNTIME_STATUS_EXECUTION_FAILED -4
#define LOKAI_RUNTIME_STATUS_CANCELLED -5
#define LOKAI_RUNTIME_MAX_CANCEL_REASON_BYTES UINT64_C(4096)

#define LOKAI_MODULE_KIND_MODEL_EXECUTOR (UINT64_C(1) << 0)
#define LOKAI_MODULE_KIND_BACKEND_PROVIDER (UINT64_C(1) << 1)
#define LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER (UINT64_C(1) << 2)
#define LOKAI_MODULE_TRUST_REQUIRES_SANDBOX (UINT64_C(1) << 16)
#define LOKAI_MODULE_TRUST_SIGNED_IN_PROCESS (UINT64_C(1) << 17)
#define LOKAI_MODULE_CLASS_EXTERNAL_OPAQUE_EXECUTOR (UINT64_C(1) << 24)

/* Capability claims are not trust or promotion. The protected host verifies them. */
#define LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL (UINT64_C(1) << 32)
#define LOKAI_MODULE_CAP_TOPK_TRACE (UINT64_C(1) << 33)
#define LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE (UINT64_C(1) << 34)
#define LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP (UINT64_C(1) << 35)
#define LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS (UINT64_C(1) << 36)
#define LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL (UINT64_C(1) << 37)
#define LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE (UINT64_C(1) << 38)
#define LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT (UINT64_C(1) << 39)
#define LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK \
    (LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL | \
     LOKAI_MODULE_CAP_TOPK_TRACE | \
     LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE | \
     LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP | \
     LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS | \
     LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL | \
     LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE)
#define LOKAI_MODULE_KNOWN_CAPABILITY_MASK \
    (LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK | \
     LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT)

#define LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS (UINT64_C(1) << 0)
#define LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE (UINT64_C(1) << 1)
#define LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN (UINT64_C(1) << 2)
#define LOKAI_EXECUTION_FLAG_ALLOW_TOOL_PROPOSALS (UINT64_C(1) << 3)
#define LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256 (UINT64_C(1) << 4)
#define LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE (UINT64_C(1) << 5)
#define LOKAI_EXECUTION_FLAG_REQUIRE_MULTIMODAL_WORK_UNIT (UINT64_C(1) << 6)

/* Result reserved slots: flags, trace pointer/count, output-row pointer/count. */
#define LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1 (UINT64_C(1) << 0)
#define LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1 (UINT64_C(1) << 1)
#define LOKAI_EXECUTION_RESULT_MAX_ROW_COUNT (UINT64_C(1) << 20)
#define LOKAI_EXECUTION_TRACE_KIND_TOPK UINT64_C(1)
#define LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH UINT64_C(2)
#define LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE UINT64_C(3)
#define LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE UINT64_C(4)
#define LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING UINT64_C(5)
#define LOKAI_EXECUTION_TRACE_MAX_COUNT UINT64_C(16)

typedef struct LokaiAbiHeaderV1 {
    uint32_t abi_version;
    uint32_t struct_size;
} LokaiAbiHeaderV1;

typedef struct LokaiBytesV1 {
    const uint8_t *ptr;
    uint64_t len;
} LokaiBytesV1;

typedef struct LokaiTokenRowsV1 {
    const uint32_t *token_ids;
    uint64_t token_count;
    const uint64_t *row_offsets;
    uint32_t row_count;
    uint32_t reserved;
} LokaiTokenRowsV1;

typedef struct LokaiSessionOpenV1 {
    LokaiAbiHeaderV1 header;
    LokaiBytesV1 request_id;
    LokaiBytesV1 model_id;
    LokaiBytesV1 backend_id;
    LokaiBytesV1 runtime_payload_handle;
    LokaiBytesV1 sealed_phase_a_contract;
    uint8_t sealed_phase_a_contract_sha256[32];
    uint64_t phase_a_epoch;
    uint64_t module_policy_flags;
    uint64_t reserved[8];
} LokaiSessionOpenV1;

typedef struct LokaiExecuteRequestV1 {
    LokaiAbiHeaderV1 header;
    LokaiTokenRowsV1 input;
    uint32_t requested_steps;
    uint32_t maximum_steps;
    uint32_t topk_trace_width;
    uint32_t reserved_u32;
    uint64_t execution_flags;
    LokaiBytesV1 work_unit_contract;
    uint8_t work_unit_contract_sha256[32];
    uint64_t reserved[8];
} LokaiExecuteRequestV1;

typedef struct LokaiExecutionTraceV1 {
    LokaiAbiHeaderV1 header;
    uint64_t trace_kind;
    uint64_t record_count;
    LokaiBytesV1 payload;
    uint8_t payload_sha256[32];
    uint64_t reserved[4];
} LokaiExecutionTraceV1;

typedef struct LokaiExecutionResultV1 {
    LokaiAbiHeaderV1 header;
    int32_t status;
    int32_t reserved_i32;
    const uint32_t *output_token_ids;
    uint64_t output_token_count;
    LokaiBytesV1 receipt;
    uint8_t generated_token_ids_sha256[32];
    uint8_t receipt_sha256[32];
    uint64_t module_elapsed_ns;
    uint64_t reserved[8]; /* ABI-stable result extension table. */
} LokaiExecutionResultV1;

typedef void *LokaiSessionHandleV1;

typedef struct LokaiSessionCancelV1 {
    LokaiAbiHeaderV1 header;
    LokaiBytesV1 reason;
    uint64_t cancellation_epoch;
    uint64_t flags;
    uint64_t reserved[4];
} LokaiSessionCancelV1;

typedef int32_t (*LokaiCreateSessionV1)(
    const LokaiSessionOpenV1 *request,
    LokaiSessionHandleV1 *session_out);
typedef int32_t (*LokaiExecuteSessionV1)(
    LokaiSessionHandleV1 session,
    const LokaiExecuteRequestV1 *request,
    LokaiExecutionResultV1 *result_out);
typedef void (*LokaiReleaseResultV1)(
    LokaiSessionHandleV1 session,
    LokaiExecutionResultV1 *result);
typedef void (*LokaiDestroySessionV1)(LokaiSessionHandleV1 session);
typedef int32_t (*LokaiCancelSessionV1)(
    LokaiSessionHandleV1 session,
    const LokaiSessionCancelV1 *request);
typedef int32_t (*LokaiQueryManifestV1)(LokaiBytesV1 *manifest_out);

typedef struct LokaiRuntimeModuleV1 {
    LokaiAbiHeaderV1 header;
    uint64_t module_kind_flags;
    LokaiBytesV1 module_id;
    uint8_t module_build_sha256[32];
    LokaiCreateSessionV1 create_session;
    LokaiExecuteSessionV1 execute_session;
    LokaiReleaseResultV1 release_result;
    LokaiDestroySessionV1 destroy_session;
    LokaiQueryManifestV1 query_manifest;
    uintptr_t reserved[8];
} LokaiRuntimeModuleV1;

typedef const LokaiRuntimeModuleV1 *(*LokaiRuntimeModuleEntrypointV1)(
    uint32_t host_abi_version);

#define LOKAI_PRIMITIVE_MEMORY_HOST 0u
#define LOKAI_PRIMITIVE_MEMORY_CUDA_DEVICE 1u
#define LOKAI_PRIMITIVE_MEMORY_VULKAN_BUFFER 2u
#define LOKAI_PRIMITIVE_ACCESS_READ (UINT32_C(1) << 0)
#define LOKAI_PRIMITIVE_ACCESS_WRITE (UINT32_C(1) << 1)
#define LOKAI_PRIMITIVE_MAX_TENSORS 64u
#define LOKAI_PRIMITIVE_MAX_RANK 4u
#define LOKAI_EXECUTION_PLAN_MAX_BUFFERS 4096u
#define LOKAI_EXECUTION_PLAN_MAX_NODES 4096u
#define LOKAI_EXECUTION_PLAN_MAX_NODE_IO 64u
#define LOKAI_EXECUTION_PLAN_MAX_INFLIGHT 64u

#define LOKAI_PLAN_BUFFER_CLASS_SOURCE (UINT64_C(1) << 0)
#define LOKAI_PLAN_BUFFER_CLASS_ACTIVATION (UINT64_C(1) << 1)
#define LOKAI_PLAN_BUFFER_CLASS_STATE (UINT64_C(1) << 2)
#define LOKAI_PLAN_BUFFER_CLASS_SCRATCH (UINT64_C(1) << 3)
#define LOKAI_PLAN_BUFFER_CLASS_OUTPUT (UINT64_C(1) << 4)
#define LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED (UINT64_C(1) << 8)
#define LOKAI_PLAN_BUFFER_OWNER_MODULE_PRIVATE (UINT64_C(1) << 9)
#define LOKAI_PLAN_BUFFER_PERSISTENT (UINT64_C(1) << 16)
#define LOKAI_PLAN_BUFFER_MUTABLE_STATE (UINT64_C(1) << 17)
#define LOKAI_PLAN_BUFFER_EXTERNAL_INPUT (UINT64_C(1) << 18)

#define LOKAI_PLAN_NODE_DETERMINISTIC (UINT64_C(1) << 0)
#define LOKAI_PLAN_NODE_ALLOW_IN_PLACE (UINT64_C(1) << 1)
#define LOKAI_PLAN_NODE_EMIT_TENSOR_TOUCH (UINT64_C(1) << 2)
#define LOKAI_PLAN_NODE_EMIT_EXACT_RECEIPT (UINT64_C(1) << 3)

#define LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE (UINT64_C(1) << 0)
#define LOKAI_DEVICE_LEASE_SUBMIT_TRANSFER (UINT64_C(1) << 1)
#define LOKAI_DEVICE_LEASE_ALLOCATE_BOUNDED_SCRATCH (UINT64_C(1) << 2)
#define LOKAI_DEVICE_LEASE_WAIT_EPOCH (UINT64_C(1) << 3)
#define LOKAI_DEVICE_LEASE_SIGNAL_EPOCH (UINT64_C(1) << 4)

typedef struct LokaiExecutionPlanBufferV1 {
    LokaiAbiHeaderV1 header;
    uint64_t buffer_id;
    LokaiBytesV1 role;
    LokaiBytesV1 storage_format;
    LokaiBytesV1 numeric_contract_id;
    uint64_t byte_len;
    uint64_t element_count;
    uint32_t rank;
    uint32_t memory_domain;
    uint32_t access_flags;
    uint32_t device_ordinal;
    uint64_t lifecycle_flags;
    uint64_t first_epoch;
    uint64_t last_epoch;
    uint64_t dims[4];
    uint64_t strides_bytes[4];
    uint8_t source_identity_sha256[32];
    uint64_t reserved[4];
} LokaiExecutionPlanBufferV1;

typedef struct LokaiExecutionPlanNodeV1 {
    LokaiAbiHeaderV1 header;
    uint64_t node_id;
    LokaiBytesV1 primitive_id;
    LokaiBytesV1 semantic_role;
    LokaiBytesV1 backend_id;
    const uint64_t *input_buffer_ids;
    uint32_t input_count;
    const uint64_t *output_buffer_ids;
    uint32_t output_count;
    const uint64_t *dependency_node_ids;
    uint32_t dependency_count;
    uint64_t node_flags;
    uint64_t scratch_bytes;
    uint64_t wait_epoch;
    uint64_t signal_epoch;
    uint64_t reserved[4];
} LokaiExecutionPlanNodeV1;

typedef struct LokaiBorrowedDeviceLeaseV1 {
    LokaiAbiHeaderV1 header;
    uint8_t lease_id[32];
    LokaiBytesV1 backend_id;
    uint32_t memory_domain;
    uint32_t device_ordinal;
    uint64_t capability_flags;
    uint64_t lease_epoch;
    uint64_t expires_after_epoch;
    uint64_t max_scratch_bytes;
    uint32_t max_inflight_nodes;
    uint32_t reserved_u32;
    uint64_t reserved[4];
} LokaiBorrowedDeviceLeaseV1;

typedef struct LokaiModelExecutionPlanV1 {
    LokaiAbiHeaderV1 header;
    LokaiBytesV1 plan_id;
    LokaiBytesV1 architecture_id;
    LokaiBytesV1 backend_id;
    uint8_t plan_sha256[32];
    uint8_t model_config_sha256[32];
    uint8_t tensor_map_sha256[32];
    uint8_t execution_contract_sha256[32];
    const LokaiExecutionPlanBufferV1 *buffers;
    uint32_t buffer_count;
    const LokaiExecutionPlanNodeV1 *nodes;
    uint32_t node_count;
    uint32_t max_inflight_nodes;
    uint32_t device_ordinal;
    uint64_t scratch_budget_bytes;
    uint64_t source_budget_bytes;
    uint64_t activation_budget_bytes;
    uint64_t state_budget_bytes;
    uint64_t execution_flags;
    uint64_t reserved[8];
} LokaiModelExecutionPlanV1;

typedef struct LokaiPrimitiveTensorViewV1 {
    LokaiAbiHeaderV1 header;
    LokaiBytesV1 role;
    LokaiBytesV1 storage_format;
    void *data;
    uint64_t byte_len;
    uint64_t element_count;
    uint32_t rank;
    uint32_t memory_domain;
    uint32_t access_flags;
    uint32_t device_ordinal;
    uint64_t dims[4];
    uint64_t strides_bytes[4];
    uint64_t reserved[4];
} LokaiPrimitiveTensorViewV1;

typedef struct LokaiPrimitiveExecuteRequestV1 {
    LokaiAbiHeaderV1 header;
    LokaiBytesV1 primitive_id;
    LokaiBytesV1 backend_id;
    const LokaiPrimitiveTensorViewV1 *inputs;
    uint32_t input_count;
    LokaiPrimitiveTensorViewV1 *outputs;
    uint32_t output_count;
    uint64_t execution_flags;
    LokaiBytesV1 execution_contract;
    uint8_t execution_contract_sha256[32];
    LokaiBytesV1 backend_context;
    uint64_t reserved[8];
} LokaiPrimitiveExecuteRequestV1;

typedef struct LokaiPrimitiveExecutionResultV1 {
    LokaiAbiHeaderV1 header;
    int32_t status;
    int32_t reserved_i32;
    LokaiBytesV1 receipt;
    uint8_t output_bytes_sha256[32];
    uint8_t receipt_sha256[32];
    uint64_t module_elapsed_ns;
    uint64_t reserved[8];
} LokaiPrimitiveExecutionResultV1;

typedef void *LokaiPrimitiveContextHandleV1;
typedef int32_t (*LokaiCreatePrimitiveContextV1)(
    const LokaiSessionOpenV1 *request,
    LokaiPrimitiveContextHandleV1 *context_out);
typedef int32_t (*LokaiExecutePrimitiveV1)(
    LokaiPrimitiveContextHandleV1 context,
    const LokaiPrimitiveExecuteRequestV1 *request,
    LokaiPrimitiveExecutionResultV1 *result_out);
typedef void (*LokaiReleasePrimitiveResultV1)(
    LokaiPrimitiveContextHandleV1 context,
    LokaiPrimitiveExecutionResultV1 *result);
typedef void (*LokaiDestroyPrimitiveContextV1)(LokaiPrimitiveContextHandleV1 context);

typedef struct LokaiPrimitiveModuleV1 {
    LokaiAbiHeaderV1 header;
    uint64_t module_kind_flags;
    LokaiBytesV1 module_id;
    uint8_t module_build_sha256[32];
    LokaiCreatePrimitiveContextV1 create_context;
    LokaiExecutePrimitiveV1 execute_primitive;
    LokaiReleasePrimitiveResultV1 release_result;
    LokaiDestroyPrimitiveContextV1 destroy_context;
    LokaiQueryManifestV1 query_manifest;
    uintptr_t reserved[8];
} LokaiPrimitiveModuleV1;

typedef const LokaiPrimitiveModuleV1 *(*LokaiPrimitiveModuleEntrypointV1)(
    uint32_t host_abi_version);

#ifdef __cplusplus
}
#endif

#endif
