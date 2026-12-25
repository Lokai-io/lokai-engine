#![no_std]

//! Stable C ABI shared by the Lokai host and compiled runtime modules.
//!
//! This crate contains contracts only. It intentionally contains no Phase A
//! routing geometry, policy selection, scheduler implementation, model math,
//! kernel source, credentials, or licensing secrets.

use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;

pub const LOKAI_RUNTIME_ABI_VERSION_V1: u32 = 1;
pub const LOKAI_RUNTIME_MODULE_ENTRYPOINT_V1: &[u8] = b"lokai_runtime_module_v1\0";
pub const LOKAI_RUNTIME_CANCEL_SESSION_V1: &[u8] = b"lokai_runtime_cancel_session_v1\0";
pub const LOKAI_PRIMITIVE_MODULE_ENTRYPOINT_V1: &[u8] = b"lokai_primitive_module_v1\0";

pub const LOKAI_RUNTIME_STATUS_OK: i32 = 0;
pub const LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const LOKAI_RUNTIME_STATUS_ABI_MISMATCH: i32 = -2;
pub const LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED: i32 = -3;
pub const LOKAI_RUNTIME_STATUS_EXECUTION_FAILED: i32 = -4;
pub const LOKAI_RUNTIME_STATUS_CANCELLED: i32 = -5;
pub const LOKAI_RUNTIME_MAX_CANCEL_REASON_BYTES: u64 = 4096;

pub const LOKAI_MODULE_KIND_MODEL_EXECUTOR: u64 = 1 << 0;
pub const LOKAI_MODULE_KIND_BACKEND_PROVIDER: u64 = 1 << 1;
pub const LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER: u64 = 1 << 2;
pub const LOKAI_MODULE_TRUST_REQUIRES_SANDBOX: u64 = 1 << 16;
pub const LOKAI_MODULE_TRUST_SIGNED_IN_PROCESS: u64 = 1 << 17;
pub const LOKAI_MODULE_CLASS_EXTERNAL_OPAQUE_EXECUTOR: u64 = 1 << 24;

// These flags are capability claims, not trust or promotion. The protected
// host must verify every claimed surface before admitting a trusted route.
pub const LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL: u64 = 1 << 32;
pub const LOKAI_MODULE_CAP_TOPK_TRACE: u64 = 1 << 33;
pub const LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE: u64 = 1 << 34;
pub const LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP: u64 = 1 << 35;
pub const LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS: u64 = 1 << 36;
pub const LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL: u64 = 1 << 37;
pub const LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE: u64 = 1 << 38;
/// The module consumes a content-addressed multimodal manifest from the
/// existing hashed work-unit byte envelope. This does not authorize network
/// fetches or imply that any particular modality has been qualified.
pub const LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT: u64 = 1 << 39;
pub const LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK: u64 =
    LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
        | LOKAI_MODULE_CAP_TOPK_TRACE
        | LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE
        | LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
        | LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS
        | LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL
        | LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE;
/// Every capability understood by this ABI revision. Optional workload
/// capabilities remain outside the full-assurance baseline so text-only
/// production modules are not required to claim multimodal execution.
pub const LOKAI_MODULE_KNOWN_CAPABILITY_MASK: u64 =
    LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK | LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT;

pub const LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS: u64 = 1 << 0;
pub const LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE: u64 = 1 << 1;
pub const LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN: u64 = 1 << 2;
pub const LOKAI_EXECUTION_FLAG_ALLOW_TOOL_PROPOSALS: u64 = 1 << 3;
pub const LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256: u64 = 1 << 4;
pub const LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE: u64 = 1 << 5;
/// Fail closed unless the selected module claims and validates the sealed
/// multimodal work-unit contract carried in `work_unit_contract`.
pub const LOKAI_EXECUTION_FLAG_REQUIRE_MULTIMODAL_WORK_UNIT: u64 = 1 << 6;

// `LokaiExecutionResultV1::reserved` is an ABI-stable extension table. Slot 0
// is the extension bitmask. Trace descriptors use slots 1..=2 and output row
// starts use slots 3..=4. Remaining slots must stay zero.
pub const LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1: u64 = 1 << 0;
pub const LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1: u64 = 1 << 1;
pub const LOKAI_EXECUTION_RESULT_MAX_ROW_COUNT: u64 = 1 << 20;
pub const LOKAI_EXECUTION_TRACE_KIND_TOPK: u64 = 1;
pub const LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH: u64 = 2;
pub const LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE: u64 = 3;
pub const LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE: u64 = 4;
pub const LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING: u64 = 5;
pub const LOKAI_EXECUTION_TRACE_MAX_COUNT: u64 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiAbiHeaderV1 {
    pub abi_version: u32,
    pub struct_size: u32,
}

impl LokaiAbiHeaderV1 {
    pub const fn new<T>() -> Self {
        Self {
            abi_version: LOKAI_RUNTIME_ABI_VERSION_V1,
            struct_size: size_of::<T>() as u32,
        }
    }

    pub const fn supports<T>(&self) -> bool {
        self.abi_version == LOKAI_RUNTIME_ABI_VERSION_V1
            && self.struct_size >= size_of::<T>() as u32
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiBytesV1 {
    pub ptr: *const u8,
    pub len: u64,
}

impl LokaiBytesV1 {
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null(),
            len: 0,
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.len == 0 || !self.ptr.is_null()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiTokenRowsV1 {
    pub token_ids: *const u32,
    pub token_count: u64,
    pub row_offsets: *const u64,
    pub row_count: u32,
    pub reserved: u32,
}

impl LokaiTokenRowsV1 {
    pub fn is_well_formed(&self) -> bool {
        (self.token_count == 0 || !self.token_ids.is_null())
            && (self.row_count == 0 || !self.row_offsets.is_null())
    }
}

/// Session creation is one governed boundary crossing, never a per-token call.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiSessionOpenV1 {
    pub header: LokaiAbiHeaderV1,
    pub request_id: LokaiBytesV1,
    pub model_id: LokaiBytesV1,
    pub backend_id: LokaiBytesV1,
    pub runtime_payload_handle: LokaiBytesV1,
    pub sealed_phase_a_contract: LokaiBytesV1,
    pub sealed_phase_a_contract_sha256: [u8; 32],
    pub phase_a_epoch: u64,
    pub module_policy_flags: u64,
    pub reserved: [u64; 8],
}

impl LokaiSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && self.request_id.is_well_formed()
            && self.model_id.is_well_formed()
            && self.backend_id.is_well_formed()
            && self.runtime_payload_handle.is_well_formed()
            && self.sealed_phase_a_contract.is_well_formed()
            && self.sealed_phase_a_contract.len > 0
    }
}

/// The compiled module owns the complete token loop for this request.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiExecuteRequestV1 {
    pub header: LokaiAbiHeaderV1,
    pub input: LokaiTokenRowsV1,
    pub requested_steps: u32,
    pub maximum_steps: u32,
    pub topk_trace_width: u32,
    pub reserved_u32: u32,
    pub execution_flags: u64,
    pub work_unit_contract: LokaiBytesV1,
    pub work_unit_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl LokaiExecuteRequestV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && self.input.is_well_formed()
            && self.maximum_steps >= self.requested_steps
            && self.work_unit_contract.is_well_formed()
            && self.work_unit_contract.len > 0
    }
}

/// One independently hashable binary trace owned by the module until result
/// release. Schemas are selected by `trace_kind` and indexed by the receipt.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiExecutionTraceV1 {
    pub header: LokaiAbiHeaderV1,
    pub trace_kind: u64,
    pub record_count: u64,
    pub payload: LokaiBytesV1,
    pub payload_sha256: [u8; 32],
    pub reserved: [u64; 4],
}

impl LokaiExecutionTraceV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && matches!(
                self.trace_kind,
                LOKAI_EXECUTION_TRACE_KIND_TOPK
                    | LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH
                    | LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE
                    | LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE
                    | LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING
            )
            && self.record_count != 0
            && self.payload.is_well_formed()
            && self.payload.len != 0
            && self.payload_sha256 != [0; 32]
            && self.reserved.iter().all(|value| *value == 0)
    }
}

/// Module-owned buffers remain valid until `release_result` is called.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiExecutionResultV1 {
    pub header: LokaiAbiHeaderV1,
    pub status: i32,
    pub reserved_i32: i32,
    pub output_token_ids: *const u32,
    pub output_token_count: u64,
    pub receipt: LokaiBytesV1,
    pub generated_token_ids_sha256: [u8; 32],
    pub receipt_sha256: [u8; 32],
    pub module_elapsed_ns: u64,
    pub reserved: [u64; 8],
}

impl LokaiExecutionResultV1 {
    pub const fn empty() -> Self {
        Self {
            header: LokaiAbiHeaderV1::new::<Self>(),
            status: LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
            reserved_i32: 0,
            output_token_ids: ptr::null(),
            output_token_count: 0,
            receipt: LokaiBytesV1::empty(),
            generated_token_ids_sha256: [0; 32],
            receipt_sha256: [0; 32],
            module_elapsed_ns: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && (self.output_token_count == 0 || !self.output_token_ids.is_null())
            && self.receipt.is_well_formed()
            && self.extensions_are_well_formed()
    }

    pub const fn has_trace_table_v1(&self) -> bool {
        self.reserved[0] & LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1 != 0
    }

    pub fn trace_table_v1(&self) -> Option<(*const LokaiExecutionTraceV1, u64)> {
        if !self.has_trace_table_v1() {
            return None;
        }
        Some((
            self.reserved[1] as usize as *const LokaiExecutionTraceV1,
            self.reserved[2],
        ))
    }

    pub const fn has_output_row_offsets_v1(&self) -> bool {
        self.reserved[0] & LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1 != 0
    }

    pub fn output_row_offsets_v1(&self) -> Option<(*const u64, u64)> {
        if !self.has_output_row_offsets_v1() {
            return None;
        }
        Some((self.reserved[3] as usize as *const u64, self.reserved[4]))
    }

    fn extensions_are_well_formed(&self) -> bool {
        let supported = LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1
            | LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1;
        if self.reserved[0] & !supported != 0 {
            return false;
        }
        let trace_valid = if self.has_trace_table_v1() {
            self.reserved[1] != 0
                && (1..=LOKAI_EXECUTION_TRACE_MAX_COUNT).contains(&self.reserved[2])
        } else {
            self.reserved[1] == 0 && self.reserved[2] == 0
        };
        let output_rows_valid = if self.has_output_row_offsets_v1() {
            self.reserved[3] != 0
                && (1..=LOKAI_EXECUTION_RESULT_MAX_ROW_COUNT).contains(&self.reserved[4])
        } else {
            self.reserved[3] == 0 && self.reserved[4] == 0
        };
        trace_valid && output_rows_valid && self.reserved[5..].iter().all(|value| *value == 0)
    }
}

pub type LokaiSessionHandleV1 = *mut c_void;

/// Cancellation is an optional ABI-v1 extension symbol so the original module
/// structure remains binary compatible. Modules claiming live repair must
/// export the symbol and observe the sticky session-scoped cancellation epoch.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiSessionCancelV1 {
    pub header: LokaiAbiHeaderV1,
    pub reason: LokaiBytesV1,
    pub cancellation_epoch: u64,
    pub flags: u64,
    pub reserved: [u64; 4],
}

impl LokaiSessionCancelV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && self.reason.is_well_formed()
            && self.reason.len <= LOKAI_RUNTIME_MAX_CANCEL_REASON_BYTES
            && self.cancellation_epoch > 0
    }
}

pub type LokaiCreateSessionV1 = unsafe extern "C" fn(
    request: *const LokaiSessionOpenV1,
    session_out: *mut LokaiSessionHandleV1,
) -> i32;

pub type LokaiExecuteSessionV1 = unsafe extern "C" fn(
    session: LokaiSessionHandleV1,
    request: *const LokaiExecuteRequestV1,
    result_out: *mut LokaiExecutionResultV1,
) -> i32;

pub type LokaiReleaseResultV1 =
    unsafe extern "C" fn(session: LokaiSessionHandleV1, result: *mut LokaiExecutionResultV1);

pub type LokaiDestroySessionV1 = unsafe extern "C" fn(session: LokaiSessionHandleV1);

pub type LokaiCancelSessionV1 = unsafe extern "C" fn(
    session: LokaiSessionHandleV1,
    request: *const LokaiSessionCancelV1,
) -> i32;

pub type LokaiQueryManifestV1 = unsafe extern "C" fn(manifest_out: *mut LokaiBytesV1) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LokaiRuntimeModuleV1 {
    pub header: LokaiAbiHeaderV1,
    pub module_kind_flags: u64,
    pub module_id: LokaiBytesV1,
    pub module_build_sha256: [u8; 32],
    pub create_session: Option<LokaiCreateSessionV1>,
    pub execute_session: Option<LokaiExecuteSessionV1>,
    pub release_result: Option<LokaiReleaseResultV1>,
    pub destroy_session: Option<LokaiDestroySessionV1>,
    pub query_manifest: Option<LokaiQueryManifestV1>,
    pub reserved: [usize; 8],
}
impl LokaiRuntimeModuleV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && self.module_id.is_well_formed()
            && self.module_id.len > 0
            && self.create_session.is_some()
            && self.execute_session.is_some()
            && self.release_result.is_some()
            && self.destroy_session.is_some()
            && self.query_manifest.is_some()
    }

    pub const fn claims_full_glass_box_capabilities(&self) -> bool {
        self.module_kind_flags & LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK
            == LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK
    }

    pub const fn is_external_opaque_executor(&self) -> bool {
        self.module_kind_flags & LOKAI_MODULE_CLASS_EXTERNAL_OPAQUE_EXECUTOR != 0
    }

    pub const fn has_consistent_assurance_claim(&self) -> bool {
        !(self.is_external_opaque_executor() && self.claims_full_glass_box_capabilities())
    }
}

pub type LokaiRuntimeModuleEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const LokaiRuntimeModuleV1;

pub const LOKAI_PRIMITIVE_MEMORY_HOST: u32 = 0;
pub const LOKAI_PRIMITIVE_MEMORY_CUDA_DEVICE: u32 = 1;
pub const LOKAI_PRIMITIVE_MEMORY_VULKAN_BUFFER: u32 = 2;

pub const LOKAI_PRIMITIVE_ACCESS_READ: u32 = 1 << 0;
pub const LOKAI_PRIMITIVE_ACCESS_WRITE: u32 = 1 << 1;

pub const LOKAI_PRIMITIVE_MAX_TENSORS: u32 = 64;
pub const LOKAI_PRIMITIVE_MAX_RANK: u32 = 4;

pub const LOKAI_EXECUTION_PLAN_MAX_BUFFERS: u32 = 4096;
pub const LOKAI_EXECUTION_PLAN_MAX_NODES: u32 = 4096;
pub const LOKAI_EXECUTION_PLAN_MAX_NODE_IO: u32 = 64;
pub const LOKAI_EXECUTION_PLAN_MAX_INFLIGHT: u32 = 64;

pub const LOKAI_PLAN_BUFFER_CLASS_SOURCE: u64 = 1 << 0;
pub const LOKAI_PLAN_BUFFER_CLASS_ACTIVATION: u64 = 1 << 1;
pub const LOKAI_PLAN_BUFFER_CLASS_STATE: u64 = 1 << 2;
pub const LOKAI_PLAN_BUFFER_CLASS_SCRATCH: u64 = 1 << 3;
pub const LOKAI_PLAN_BUFFER_CLASS_OUTPUT: u64 = 1 << 4;
pub const LOKAI_PLAN_BUFFER_CLASS_MASK: u64 = LOKAI_PLAN_BUFFER_CLASS_SOURCE
    | LOKAI_PLAN_BUFFER_CLASS_ACTIVATION
    | LOKAI_PLAN_BUFFER_CLASS_STATE
    | LOKAI_PLAN_BUFFER_CLASS_SCRATCH
    | LOKAI_PLAN_BUFFER_CLASS_OUTPUT;
pub const LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED: u64 = 1 << 8;
pub const LOKAI_PLAN_BUFFER_OWNER_MODULE_PRIVATE: u64 = 1 << 9;
pub const LOKAI_PLAN_BUFFER_OWNER_MASK: u64 =
    LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED | LOKAI_PLAN_BUFFER_OWNER_MODULE_PRIVATE;
pub const LOKAI_PLAN_BUFFER_PERSISTENT: u64 = 1 << 16;
pub const LOKAI_PLAN_BUFFER_MUTABLE_STATE: u64 = 1 << 17;
pub const LOKAI_PLAN_BUFFER_EXTERNAL_INPUT: u64 = 1 << 18;

pub const LOKAI_PLAN_NODE_DETERMINISTIC: u64 = 1 << 0;
pub const LOKAI_PLAN_NODE_ALLOW_IN_PLACE: u64 = 1 << 1;
pub const LOKAI_PLAN_NODE_EMIT_TENSOR_TOUCH: u64 = 1 << 2;
pub const LOKAI_PLAN_NODE_EMIT_EXACT_RECEIPT: u64 = 1 << 3;
pub const LOKAI_PLAN_NODE_FLAGS_MASK: u64 = LOKAI_PLAN_NODE_DETERMINISTIC
    | LOKAI_PLAN_NODE_ALLOW_IN_PLACE
    | LOKAI_PLAN_NODE_EMIT_TENSOR_TOUCH
    | LOKAI_PLAN_NODE_EMIT_EXACT_RECEIPT;

pub const LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE: u64 = 1 << 0;
pub const LOKAI_DEVICE_LEASE_SUBMIT_TRANSFER: u64 = 1 << 1;
pub const LOKAI_DEVICE_LEASE_ALLOCATE_BOUNDED_SCRATCH: u64 = 1 << 2;
pub const LOKAI_DEVICE_LEASE_WAIT_EPOCH: u64 = 1 << 3;
pub const LOKAI_DEVICE_LEASE_SIGNAL_EPOCH: u64 = 1 << 4;
pub const LOKAI_DEVICE_LEASE_CAPABILITY_MASK: u64 = LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE
    | LOKAI_DEVICE_LEASE_SUBMIT_TRANSFER
    | LOKAI_DEVICE_LEASE_ALLOCATE_BOUNDED_SCRATCH
    | LOKAI_DEVICE_LEASE_WAIT_EPOCH
    | LOKAI_DEVICE_LEASE_SIGNAL_EPOCH;

fn digest_is_nonzero(value: &[u8; 32]) -> bool {
    value.iter().any(|byte| *byte != 0)
}

/// Declarative tensor storage in a model execution plan. This structure never
/// carries a raw host pointer, CUDA stream, Vulkan queue, or allocator handle.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiExecutionPlanBufferV1 {
    pub header: LokaiAbiHeaderV1,
    pub buffer_id: u64,
    pub role: LokaiBytesV1,
    pub storage_format: LokaiBytesV1,
    pub numeric_contract_id: LokaiBytesV1,
    pub byte_len: u64,
    pub element_count: u64,
    pub rank: u32,
    pub memory_domain: u32,
    pub access_flags: u32,
    pub device_ordinal: u32,
    pub lifecycle_flags: u64,
    pub first_epoch: u64,
    pub last_epoch: u64,
    pub dims: [u64; 4],
    pub strides_bytes: [u64; 4],
    pub source_identity_sha256: [u8; 32],
    pub reserved: [u64; 4],
}

impl LokaiExecutionPlanBufferV1 {
    pub fn is_well_formed(&self) -> bool {
        if !self.header.supports::<Self>()
            || self.buffer_id == 0
            || !self.role.is_well_formed()
            || self.role.len == 0
            || !self.storage_format.is_well_formed()
            || self.storage_format.len == 0
            || !self.numeric_contract_id.is_well_formed()
            || self.numeric_contract_id.len == 0
            || self.byte_len == 0
            || self.element_count == 0
            || self.rank == 0
            || self.rank > LOKAI_PRIMITIVE_MAX_RANK
            || self.memory_domain > LOKAI_PRIMITIVE_MEMORY_VULKAN_BUFFER
            || self.access_flags & (LOKAI_PRIMITIVE_ACCESS_READ | LOKAI_PRIMITIVE_ACCESS_WRITE) == 0
            || self.access_flags & !(LOKAI_PRIMITIVE_ACCESS_READ | LOKAI_PRIMITIVE_ACCESS_WRITE)
                != 0
            || (self.lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_MASK).count_ones() != 1
            || (self.lifecycle_flags & LOKAI_PLAN_BUFFER_OWNER_MASK).count_ones() != 1
            || self.lifecycle_flags
                & !(LOKAI_PLAN_BUFFER_CLASS_MASK
                    | LOKAI_PLAN_BUFFER_OWNER_MASK
                    | LOKAI_PLAN_BUFFER_PERSISTENT
                    | LOKAI_PLAN_BUFFER_MUTABLE_STATE
                    | LOKAI_PLAN_BUFFER_EXTERNAL_INPUT)
                != 0
            || self.first_epoch > self.last_epoch
        {
            return false;
        }
        if self.lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_SOURCE != 0
            && !digest_is_nonzero(&self.source_identity_sha256)
        {
            return false;
        }
        let mut product = 1u64;
        let mut index = 0usize;
        while index < self.rank as usize {
            if self.dims[index] == 0 {
                return false;
            }
            match product.checked_mul(self.dims[index]) {
                Some(value) => product = value,
                None => return false,
            }
            index += 1;
        }
        product == self.element_count
    }
}

/// One execution island in a declarative plan. Buffer and dependency IDs refer
/// to entries in the enclosing plan and remain caller-owned for the call.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiExecutionPlanNodeV1 {
    pub header: LokaiAbiHeaderV1,
    pub node_id: u64,
    pub primitive_id: LokaiBytesV1,
    pub semantic_role: LokaiBytesV1,
    pub backend_id: LokaiBytesV1,
    pub input_buffer_ids: *const u64,
    pub input_count: u32,
    pub output_buffer_ids: *const u64,
    pub output_count: u32,
    pub dependency_node_ids: *const u64,
    pub dependency_count: u32,
    pub node_flags: u64,
    pub scratch_bytes: u64,
    pub wait_epoch: u64,
    pub signal_epoch: u64,
    pub reserved: [u64; 4],
}

impl LokaiExecutionPlanNodeV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && self.node_id != 0
            && self.primitive_id.is_well_formed()
            && self.primitive_id.len > 0
            && self.semantic_role.is_well_formed()
            && self.semantic_role.len > 0
            && self.backend_id.is_well_formed()
            && self.backend_id.len > 0
            && self.input_count > 0
            && self.input_count <= LOKAI_EXECUTION_PLAN_MAX_NODE_IO
            && !self.input_buffer_ids.is_null()
            && self.output_count > 0
            && self.output_count <= LOKAI_EXECUTION_PLAN_MAX_NODE_IO
            && !self.output_buffer_ids.is_null()
            && self.dependency_count <= LOKAI_EXECUTION_PLAN_MAX_NODE_IO
            && (self.dependency_count == 0 || !self.dependency_node_ids.is_null())
            && self.node_flags & !LOKAI_PLAN_NODE_FLAGS_MASK == 0
            && self.signal_epoch > self.wait_epoch
    }
}

/// A host-issued bounded capability. It identifies an admitted device lease but
/// deliberately exposes no raw stream, queue, event, command-buffer, or allocator.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiBorrowedDeviceLeaseV1 {
    pub header: LokaiAbiHeaderV1,
    pub lease_id: [u8; 32],
    pub backend_id: LokaiBytesV1,
    pub memory_domain: u32,
    pub device_ordinal: u32,
    pub capability_flags: u64,
    pub lease_epoch: u64,
    pub expires_after_epoch: u64,
    pub max_scratch_bytes: u64,
    pub max_inflight_nodes: u32,
    pub reserved_u32: u32,
    pub reserved: [u64; 4],
}

impl LokaiBorrowedDeviceLeaseV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && digest_is_nonzero(&self.lease_id)
            && self.backend_id.is_well_formed()
            && self.backend_id.len > 0
            && self.memory_domain <= LOKAI_PRIMITIVE_MEMORY_VULKAN_BUFFER
            && self.capability_flags != 0
            && self.capability_flags & !LOKAI_DEVICE_LEASE_CAPABILITY_MASK == 0
            && self.expires_after_epoch >= self.lease_epoch
            && self.max_inflight_nodes > 0
            && self.max_inflight_nodes <= LOKAI_EXECUTION_PLAN_MAX_INFLIGHT
    }
}

/// Public model-shaped execution-plan descriptor. Relational graph validation
/// remains a host responsibility before a module receives an admitted plan.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiModelExecutionPlanV1 {
    pub header: LokaiAbiHeaderV1,
    pub plan_id: LokaiBytesV1,
    pub architecture_id: LokaiBytesV1,
    pub backend_id: LokaiBytesV1,
    pub plan_sha256: [u8; 32],
    pub model_config_sha256: [u8; 32],
    pub tensor_map_sha256: [u8; 32],
    pub execution_contract_sha256: [u8; 32],
    pub buffers: *const LokaiExecutionPlanBufferV1,
    pub buffer_count: u32,
    pub nodes: *const LokaiExecutionPlanNodeV1,
    pub node_count: u32,
    pub max_inflight_nodes: u32,
    pub device_ordinal: u32,
    pub scratch_budget_bytes: u64,
    pub source_budget_bytes: u64,
    pub activation_budget_bytes: u64,
    pub state_budget_bytes: u64,
    pub execution_flags: u64,
    pub reserved: [u64; 8],
}

impl LokaiModelExecutionPlanV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && self.plan_id.is_well_formed()
            && self.plan_id.len > 0
            && self.architecture_id.is_well_formed()
            && self.architecture_id.len > 0
            && self.backend_id.is_well_formed()
            && self.backend_id.len > 0
            && digest_is_nonzero(&self.plan_sha256)
            && digest_is_nonzero(&self.model_config_sha256)
            && digest_is_nonzero(&self.tensor_map_sha256)
            && digest_is_nonzero(&self.execution_contract_sha256)
            && self.buffer_count > 0
            && self.buffer_count <= LOKAI_EXECUTION_PLAN_MAX_BUFFERS
            && !self.buffers.is_null()
            && self.node_count > 0
            && self.node_count <= LOKAI_EXECUTION_PLAN_MAX_NODES
            && !self.nodes.is_null()
            && self.max_inflight_nodes > 0
            && self.max_inflight_nodes <= LOKAI_EXECUTION_PLAN_MAX_INFLIGHT
    }
}

/// A caller-owned tensor view valid only for one primitive invocation.
///
/// `data` is a host pointer when `memory_domain` is HOST. Other domains reserve
/// the field as an opaque backend address/handle and require a separately
/// qualified backend ownership contract before use.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiPrimitiveTensorViewV1 {
    pub header: LokaiAbiHeaderV1,
    pub role: LokaiBytesV1,
    pub storage_format: LokaiBytesV1,
    pub data: *mut c_void,
    pub byte_len: u64,
    pub element_count: u64,
    pub rank: u32,
    pub memory_domain: u32,
    pub access_flags: u32,
    pub device_ordinal: u32,
    pub dims: [u64; 4],
    pub strides_bytes: [u64; 4],
    pub reserved: [u64; 4],
}

impl LokaiPrimitiveTensorViewV1 {
    pub fn is_well_formed(&self) -> bool {
        if !self.header.supports::<Self>()
            || !self.role.is_well_formed()
            || self.role.len == 0
            || !self.storage_format.is_well_formed()
            || self.storage_format.len == 0
            || self.byte_len == 0
            || self.element_count == 0
            || self.data.is_null()
            || self.rank == 0
            || self.rank > LOKAI_PRIMITIVE_MAX_RANK
            || self.memory_domain > LOKAI_PRIMITIVE_MEMORY_VULKAN_BUFFER
            || self.access_flags & (LOKAI_PRIMITIVE_ACCESS_READ | LOKAI_PRIMITIVE_ACCESS_WRITE) == 0
            || self.access_flags & !(LOKAI_PRIMITIVE_ACCESS_READ | LOKAI_PRIMITIVE_ACCESS_WRITE)
                != 0
        {
            return false;
        }
        let mut product = 1u64;
        let mut index = 0usize;
        while index < self.rank as usize {
            if self.dims[index] == 0 {
                return false;
            }
            match product.checked_mul(self.dims[index]) {
                Some(value) => product = value,
                None => return false,
            }
            index += 1;
        }
        product == self.element_count
    }
}

/// One execution-island/primitive invocation. The caller owns every tensor
/// buffer; the provider may mutate only views carrying WRITE access.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiPrimitiveExecuteRequestV1 {
    pub header: LokaiAbiHeaderV1,
    pub primitive_id: LokaiBytesV1,
    pub backend_id: LokaiBytesV1,
    pub inputs: *const LokaiPrimitiveTensorViewV1,
    pub input_count: u32,
    pub outputs: *mut LokaiPrimitiveTensorViewV1,
    pub output_count: u32,
    pub execution_flags: u64,
    pub execution_contract: LokaiBytesV1,
    pub execution_contract_sha256: [u8; 32],
    pub backend_context: LokaiBytesV1,
    pub reserved: [u64; 8],
}

impl LokaiPrimitiveExecuteRequestV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && self.primitive_id.is_well_formed()
            && self.primitive_id.len > 0
            && self.backend_id.is_well_formed()
            && self.backend_id.len > 0
            && self.input_count > 0
            && self.input_count <= LOKAI_PRIMITIVE_MAX_TENSORS
            && !self.inputs.is_null()
            && self.output_count > 0
            && self.output_count <= LOKAI_PRIMITIVE_MAX_TENSORS
            && !self.outputs.is_null()
            && self.execution_contract.is_well_formed()
            && self.execution_contract.len > 0
            && self.backend_context.is_well_formed()
    }
}

/// Provider-owned receipt storage remains valid until `release_result`.
/// Tensor outputs remain caller-owned throughout the invocation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiPrimitiveExecutionResultV1 {
    pub header: LokaiAbiHeaderV1,
    pub status: i32,
    pub reserved_i32: i32,
    pub receipt: LokaiBytesV1,
    pub output_bytes_sha256: [u8; 32],
    pub receipt_sha256: [u8; 32],
    pub module_elapsed_ns: u64,
    pub reserved: [u64; 8],
}

impl LokaiPrimitiveExecutionResultV1 {
    pub const fn empty() -> Self {
        Self {
            header: LokaiAbiHeaderV1::new::<Self>(),
            status: LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
            reserved_i32: 0,
            receipt: LokaiBytesV1::empty(),
            output_bytes_sha256: [0; 32],
            receipt_sha256: [0; 32],
            module_elapsed_ns: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>() && self.receipt.is_well_formed()
    }
}

pub type LokaiPrimitiveContextHandleV1 = *mut c_void;

pub type LokaiCreatePrimitiveContextV1 = unsafe extern "C" fn(
    request: *const LokaiSessionOpenV1,
    context_out: *mut LokaiPrimitiveContextHandleV1,
) -> i32;

pub type LokaiExecutePrimitiveV1 = unsafe extern "C" fn(
    context: LokaiPrimitiveContextHandleV1,
    request: *const LokaiPrimitiveExecuteRequestV1,
    result_out: *mut LokaiPrimitiveExecutionResultV1,
) -> i32;

pub type LokaiReleasePrimitiveResultV1 = unsafe extern "C" fn(
    context: LokaiPrimitiveContextHandleV1,
    result: *mut LokaiPrimitiveExecutionResultV1,
);

pub type LokaiDestroyPrimitiveContextV1 =
    unsafe extern "C" fn(context: LokaiPrimitiveContextHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LokaiPrimitiveModuleV1 {
    pub header: LokaiAbiHeaderV1,
    pub module_kind_flags: u64,
    pub module_id: LokaiBytesV1,
    pub module_build_sha256: [u8; 32],
    pub create_context: Option<LokaiCreatePrimitiveContextV1>,
    pub execute_primitive: Option<LokaiExecutePrimitiveV1>,
    pub release_result: Option<LokaiReleasePrimitiveResultV1>,
    pub destroy_context: Option<LokaiDestroyPrimitiveContextV1>,
    pub query_manifest: Option<LokaiQueryManifestV1>,
    pub reserved: [usize; 8],
}

impl LokaiPrimitiveModuleV1 {
    pub fn is_well_formed(&self) -> bool {
        self.header.supports::<Self>()
            && self.module_kind_flags & LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER != 0
            && self.module_id.is_well_formed()
            && self.module_id.len > 0
            && self.create_context.is_some()
            && self.execute_primitive.is_some()
            && self.release_result.is_some()
            && self.destroy_context.is_some()
            && self.query_manifest.is_some()
    }
}

pub type LokaiPrimitiveModuleEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const LokaiPrimitiveModuleV1;

#[cfg(test)]
mod tests {
    use super::*;

    static MODULE_ID: &[u8] = b"lokai.test.module";

    unsafe extern "C" fn create_session(
        _request: *const LokaiSessionOpenV1,
        session_out: *mut LokaiSessionHandleV1,
    ) -> i32 {
        if session_out.is_null() {
            return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
        }
        unsafe {
            *session_out = 1usize as LokaiSessionHandleV1;
        }
        LOKAI_RUNTIME_STATUS_OK
    }

    unsafe extern "C" fn execute_session(
        _session: LokaiSessionHandleV1,
        _request: *const LokaiExecuteRequestV1,
        result_out: *mut LokaiExecutionResultV1,
    ) -> i32 {
        if result_out.is_null() {
            return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
        }
        unsafe {
            *result_out = LokaiExecutionResultV1::empty();
            (*result_out).status = LOKAI_RUNTIME_STATUS_OK;
        }
        LOKAI_RUNTIME_STATUS_OK
    }

    unsafe extern "C" fn release_result(
        _session: LokaiSessionHandleV1,
        _result: *mut LokaiExecutionResultV1,
    ) {
    }

    unsafe extern "C" fn destroy_session(_session: LokaiSessionHandleV1) {}

    unsafe extern "C" fn query_manifest(manifest_out: *mut LokaiBytesV1) -> i32 {
        if manifest_out.is_null() {
            return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
        }
        unsafe {
            *manifest_out = LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            };
        }
        LOKAI_RUNTIME_STATUS_OK
    }

    unsafe extern "C" fn create_primitive_context(
        _request: *const LokaiSessionOpenV1,
        context_out: *mut LokaiPrimitiveContextHandleV1,
    ) -> i32 {
        if context_out.is_null() {
            return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
        }
        unsafe {
            *context_out = 1usize as LokaiPrimitiveContextHandleV1;
        }
        LOKAI_RUNTIME_STATUS_OK
    }

    unsafe extern "C" fn execute_primitive(
        _context: LokaiPrimitiveContextHandleV1,
        _request: *const LokaiPrimitiveExecuteRequestV1,
        result_out: *mut LokaiPrimitiveExecutionResultV1,
    ) -> i32 {
        if result_out.is_null() {
            return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
        }
        unsafe {
            *result_out = LokaiPrimitiveExecutionResultV1::empty();
            (*result_out).status = LOKAI_RUNTIME_STATUS_OK;
        }
        LOKAI_RUNTIME_STATUS_OK
    }

    unsafe extern "C" fn release_primitive_result(
        _context: LokaiPrimitiveContextHandleV1,
        _result: *mut LokaiPrimitiveExecutionResultV1,
    ) {
    }

    unsafe extern "C" fn destroy_primitive_context(_context: LokaiPrimitiveContextHandleV1) {}

    fn valid_module() -> LokaiRuntimeModuleV1 {
        LokaiRuntimeModuleV1 {
            header: LokaiAbiHeaderV1::new::<LokaiRuntimeModuleV1>(),
            module_kind_flags: LOKAI_MODULE_KIND_MODEL_EXECUTOR
                | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX,
            module_id: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            module_build_sha256: [7; 32],
            create_session: Some(create_session),
            execute_session: Some(execute_session),
            release_result: Some(release_result),
            destroy_session: Some(destroy_session),
            query_manifest: Some(query_manifest),
            reserved: [0; 8],
        }
    }

    fn valid_primitive_module() -> LokaiPrimitiveModuleV1 {
        LokaiPrimitiveModuleV1 {
            header: LokaiAbiHeaderV1::new::<LokaiPrimitiveModuleV1>(),
            module_kind_flags: LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER
                | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX,
            module_id: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            module_build_sha256: [5; 32],
            create_context: Some(create_primitive_context),
            execute_primitive: Some(execute_primitive),
            release_result: Some(release_primitive_result),
            destroy_context: Some(destroy_primitive_context),
            query_manifest: Some(query_manifest),
            reserved: [0; 8],
        }
    }

    fn valid_plan_buffer() -> LokaiExecutionPlanBufferV1 {
        LokaiExecutionPlanBufferV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanBufferV1>(),
            buffer_id: 1,
            role: LokaiBytesV1 {
                ptr: b"weight".as_ptr(),
                len: 6,
            },
            storage_format: LokaiBytesV1 {
                ptr: b"f32".as_ptr(),
                len: 3,
            },
            numeric_contract_id: LokaiBytesV1 {
                ptr: b"lokai.numeric.f32.v1".as_ptr(),
                len: 20,
            },
            byte_len: 16,
            element_count: 4,
            rank: 2,
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            access_flags: LOKAI_PRIMITIVE_ACCESS_READ,
            device_ordinal: 0,
            lifecycle_flags: LOKAI_PLAN_BUFFER_CLASS_SOURCE | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED,
            first_epoch: 0,
            last_epoch: 1,
            dims: [2, 2, 0, 0],
            strides_bytes: [8, 4, 0, 0],
            source_identity_sha256: [3; 32],
            reserved: [0; 4],
        }
    }

    #[test]
    fn headers_are_versioned_and_size_bound() {
        let header = LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>();
        assert!(header.supports::<LokaiExecuteRequestV1>());
        assert!(!LokaiAbiHeaderV1 {
            abi_version: LOKAI_RUNTIME_ABI_VERSION_V1 + 1,
            struct_size: header.struct_size,
        }
        .supports::<LokaiExecuteRequestV1>());
        assert!(!LokaiAbiHeaderV1 {
            abi_version: LOKAI_RUNTIME_ABI_VERSION_V1,
            struct_size: header.struct_size - 1,
        }
        .supports::<LokaiExecuteRequestV1>());
    }

    #[test]
    fn execute_request_requires_a_sealed_work_unit_and_bounded_steps() {
        let mut request = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: ptr::null(),
                token_count: 0,
                row_offsets: ptr::null(),
                row_count: 0,
                reserved: 0,
            },
            requested_steps: 16,
            maximum_steps: 256,
            topk_trace_width: 256,
            reserved_u32: 0,
            execution_flags: LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS,
            work_unit_contract: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            work_unit_contract_sha256: [9; 32],
            reserved: [0; 8],
        };
        assert!(request.is_well_formed());
        request.maximum_steps = 8;
        assert!(!request.is_well_formed());
        request.maximum_steps = 256;
        request.work_unit_contract = LokaiBytesV1::empty();
        assert!(!request.is_well_formed());
    }

    #[test]
    fn cancellation_request_is_versioned_epoch_bound_and_optionally_reasoned() {
        let mut request = LokaiSessionCancelV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionCancelV1>(),
            reason: LokaiBytesV1::empty(),
            cancellation_epoch: 1,
            flags: 0,
            reserved: [0; 4],
        };
        assert!(request.is_well_formed());
        request.cancellation_epoch = 0;
        assert!(!request.is_well_formed());
        request.cancellation_epoch = 2;
        request.reason = LokaiBytesV1 {
            ptr: ptr::null(),
            len: 1,
        };
        assert!(!request.is_well_formed());
        let oversized_reason = 0u8;
        request.reason = LokaiBytesV1 {
            ptr: &oversized_reason,
            len: LOKAI_RUNTIME_MAX_CANCEL_REASON_BYTES + 1,
        };
        assert!(!request.is_well_formed());
    }

    #[test]
    fn module_requires_the_complete_session_lifecycle() {
        let mut module = valid_module();
        assert!(module.is_well_formed());
        assert!(!module.claims_full_glass_box_capabilities());
        module.execute_session = None;
        assert!(!module.is_well_formed());
    }

    #[test]
    fn full_glass_box_is_an_explicit_complete_capability_claim() {
        let mut module = valid_module();
        module.module_kind_flags |= LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
        assert!(module.claims_full_glass_box_capabilities());
        assert!(module.has_consistent_assurance_claim());

        module.module_kind_flags |= LOKAI_MODULE_CLASS_EXTERNAL_OPAQUE_EXECUTOR;
        assert!(!module.has_consistent_assurance_claim());
    }

    #[test]
    fn multimodal_is_known_without_changing_the_full_assurance_baseline() {
        assert_eq!(
            LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK & LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT,
            0
        );
        assert_ne!(
            LOKAI_MODULE_KNOWN_CAPABILITY_MASK & LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT,
            0
        );
    }

    #[test]
    fn result_buffers_have_explicit_release_ownership() {
        let result = LokaiExecutionResultV1::empty();
        assert!(result.is_well_formed());
        assert_eq!(result.status, LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
        assert!(valid_module().release_result.is_some());
    }

    #[test]
    fn result_trace_table_is_bounded_and_hash_addressable() {
        let trace = b"LKTOPK1\0trace";
        let digest = [7u8; 32];
        let descriptor = LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_TOPK,
            record_count: 1,
            payload: LokaiBytesV1 {
                ptr: trace.as_ptr(),
                len: trace.len() as u64,
            },
            payload_sha256: digest,
            reserved: [0; 4],
        };
        assert!(descriptor.is_well_formed());
        let mut result = LokaiExecutionResultV1::empty();
        let row_offsets = [0u64, 2];
        result.reserved[0] = LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1
            | LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1;
        result.reserved[1] = &descriptor as *const LokaiExecutionTraceV1 as usize as u64;
        result.reserved[2] = 1;
        result.reserved[3] = row_offsets.as_ptr() as usize as u64;
        result.reserved[4] = row_offsets.len() as u64;
        assert!(result.is_well_formed());
        let (table, count) = result.trace_table_v1().unwrap();
        assert_eq!(table, &descriptor);
        assert_eq!(count, 1);
        let (rows, row_count) = result.output_row_offsets_v1().unwrap();
        assert_eq!(rows, row_offsets.as_ptr());
        assert_eq!(row_count, 2);

        result.reserved[1] = 0;
        assert!(!result.is_well_formed());
        result = LokaiExecutionResultV1::empty();
        result.reserved[0] = LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1;
        result.reserved[3] = row_offsets.as_ptr() as usize as u64;
        result.reserved[4] = 0;
        assert!(!result.is_well_formed());
        result = LokaiExecutionResultV1::empty();
        result.reserved[7] = 1;
        assert!(!result.is_well_formed());
    }

    #[test]
    fn extended_trace_kinds_are_abi_well_formed() {
        let trace = b"LKHIDN1\0trace";
        for trace_kind in [
            LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE,
            LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE,
        ] {
            let descriptor = LokaiExecutionTraceV1 {
                header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
                trace_kind,
                record_count: 1,
                payload: LokaiBytesV1 {
                    ptr: trace.as_ptr(),
                    len: trace.len() as u64,
                },
                payload_sha256: [7; 32],
                reserved: [0; 4],
            };
            assert!(descriptor.is_well_formed());
        }
    }

    #[test]
    fn primitive_tensor_view_requires_a_bounded_shape_and_access() {
        let mut value = 1.0f32;
        let mut view = LokaiPrimitiveTensorViewV1 {
            header: LokaiAbiHeaderV1::new::<LokaiPrimitiveTensorViewV1>(),
            role: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            storage_format: LokaiBytesV1 {
                ptr: b"f32".as_ptr(),
                len: 3,
            },
            data: (&mut value as *mut f32).cast(),
            byte_len: 4,
            element_count: 1,
            rank: 1,
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            access_flags: LOKAI_PRIMITIVE_ACCESS_READ,
            device_ordinal: 0,
            dims: [1, 0, 0, 0],
            strides_bytes: [4, 0, 0, 0],
            reserved: [0; 4],
        };
        assert!(view.is_well_formed());
        view.element_count = 2;
        assert!(!view.is_well_formed());
        view.element_count = 1;
        view.memory_domain = 99;
        assert!(!view.is_well_formed());
        view.memory_domain = LOKAI_PRIMITIVE_MEMORY_HOST;
        view.access_flags = 1 << 9;
        assert!(!view.is_well_formed());
    }

    #[test]
    fn primitive_request_requires_bounded_tensor_sets_and_contract() {
        let mut value = 1.0f32;
        let view = LokaiPrimitiveTensorViewV1 {
            header: LokaiAbiHeaderV1::new::<LokaiPrimitiveTensorViewV1>(),
            role: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            storage_format: LokaiBytesV1 {
                ptr: b"f32".as_ptr(),
                len: 3,
            },
            data: (&mut value as *mut f32).cast(),
            byte_len: 4,
            element_count: 1,
            rank: 1,
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            access_flags: LOKAI_PRIMITIVE_ACCESS_READ | LOKAI_PRIMITIVE_ACCESS_WRITE,
            device_ordinal: 0,
            dims: [1, 0, 0, 0],
            strides_bytes: [4, 0, 0, 0],
            reserved: [0; 4],
        };
        let mut output = view;
        let mut request = LokaiPrimitiveExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecuteRequestV1>(),
            primitive_id: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            backend_id: LokaiBytesV1 {
                ptr: b"cpu".as_ptr(),
                len: 3,
            },
            inputs: &view,
            input_count: 1,
            outputs: &mut output,
            output_count: 1,
            execution_flags: 0,
            execution_contract: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            execution_contract_sha256: [4; 32],
            backend_context: LokaiBytesV1::empty(),
            reserved: [0; 8],
        };
        assert!(request.is_well_formed());
        request.input_count = LOKAI_PRIMITIVE_MAX_TENSORS + 1;
        assert!(!request.is_well_formed());
        request.input_count = 1;
        request.execution_contract = LokaiBytesV1::empty();
        assert!(!request.is_well_formed());
    }

    #[test]
    fn primitive_module_requires_kind_and_complete_lifecycle() {
        let mut module = valid_primitive_module();
        assert!(module.is_well_formed());
        module.module_kind_flags &= !LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER;
        assert!(!module.is_well_formed());
        module.module_kind_flags |= LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER;
        module.execute_primitive = None;
        assert!(!module.is_well_formed());
    }

    #[test]
    fn execution_plan_buffer_requires_one_class_one_owner_and_source_identity() {
        let mut buffer = valid_plan_buffer();
        assert!(buffer.is_well_formed());
        buffer.lifecycle_flags |= LOKAI_PLAN_BUFFER_CLASS_ACTIVATION;
        assert!(!buffer.is_well_formed());
        buffer.lifecycle_flags = LOKAI_PLAN_BUFFER_CLASS_SOURCE
            | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED
            | LOKAI_PLAN_BUFFER_OWNER_MODULE_PRIVATE;
        assert!(!buffer.is_well_formed());
        buffer.lifecycle_flags =
            LOKAI_PLAN_BUFFER_CLASS_SOURCE | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED;
        buffer.source_identity_sha256 = [0; 32];
        assert!(!buffer.is_well_formed());
    }

    #[test]
    fn execution_plan_node_and_device_lease_are_epoch_bounded() {
        let inputs = [1u64];
        let outputs = [2u64];
        let mut node = LokaiExecutionPlanNodeV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanNodeV1>(),
            node_id: 10,
            primitive_id: LokaiBytesV1 {
                ptr: b"lokai.f32.linear.v1".as_ptr(),
                len: 19,
            },
            semantic_role: LokaiBytesV1 {
                ptr: b"attention.output".as_ptr(),
                len: 16,
            },
            backend_id: LokaiBytesV1 {
                ptr: b"cpu".as_ptr(),
                len: 3,
            },
            input_buffer_ids: inputs.as_ptr(),
            input_count: 1,
            output_buffer_ids: outputs.as_ptr(),
            output_count: 1,
            dependency_node_ids: ptr::null(),
            dependency_count: 0,
            node_flags: LOKAI_PLAN_NODE_DETERMINISTIC | LOKAI_PLAN_NODE_EMIT_EXACT_RECEIPT,
            scratch_bytes: 0,
            wait_epoch: 0,
            signal_epoch: 1,
            reserved: [0; 4],
        };
        assert!(node.is_well_formed());
        node.signal_epoch = 0;
        assert!(!node.is_well_formed());

        let mut lease = LokaiBorrowedDeviceLeaseV1 {
            header: LokaiAbiHeaderV1::new::<LokaiBorrowedDeviceLeaseV1>(),
            lease_id: [8; 32],
            backend_id: LokaiBytesV1 {
                ptr: b"cpu".as_ptr(),
                len: 3,
            },
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            device_ordinal: 0,
            capability_flags: LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE
                | LOKAI_DEVICE_LEASE_WAIT_EPOCH
                | LOKAI_DEVICE_LEASE_SIGNAL_EPOCH,
            lease_epoch: 4,
            expires_after_epoch: 8,
            max_scratch_bytes: 1024,
            max_inflight_nodes: 2,
            reserved_u32: 0,
            reserved: [0; 4],
        };
        assert!(lease.is_well_formed());
        lease.max_inflight_nodes = LOKAI_EXECUTION_PLAN_MAX_INFLIGHT + 1;
        assert!(!lease.is_well_formed());
    }

    #[test]
    fn model_execution_plan_requires_hash_bound_bounded_graphs() {
        let buffer = valid_plan_buffer();
        let inputs = [1u64];
        let outputs = [1u64];
        let node = LokaiExecutionPlanNodeV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanNodeV1>(),
            node_id: 10,
            primitive_id: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            semantic_role: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            backend_id: LokaiBytesV1 {
                ptr: b"cpu".as_ptr(),
                len: 3,
            },
            input_buffer_ids: inputs.as_ptr(),
            input_count: 1,
            output_buffer_ids: outputs.as_ptr(),
            output_count: 1,
            dependency_node_ids: ptr::null(),
            dependency_count: 0,
            node_flags: LOKAI_PLAN_NODE_DETERMINISTIC,
            scratch_bytes: 0,
            wait_epoch: 0,
            signal_epoch: 1,
            reserved: [0; 4],
        };
        let mut plan = LokaiModelExecutionPlanV1 {
            header: LokaiAbiHeaderV1::new::<LokaiModelExecutionPlanV1>(),
            plan_id: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            architecture_id: LokaiBytesV1 {
                ptr: MODULE_ID.as_ptr(),
                len: MODULE_ID.len() as u64,
            },
            backend_id: LokaiBytesV1 {
                ptr: b"cpu".as_ptr(),
                len: 3,
            },
            plan_sha256: [1; 32],
            model_config_sha256: [2; 32],
            tensor_map_sha256: [3; 32],
            execution_contract_sha256: [4; 32],
            buffers: &buffer,
            buffer_count: 1,
            nodes: &node,
            node_count: 1,
            max_inflight_nodes: 1,
            device_ordinal: 0,
            scratch_budget_bytes: 0,
            source_budget_bytes: 16,
            activation_budget_bytes: 0,
            state_budget_bytes: 0,
            execution_flags: 0,
            reserved: [0; 8],
        };
        assert!(plan.is_well_formed());
        plan.plan_sha256 = [0; 32];
        assert!(!plan.is_well_formed());
        plan.plan_sha256 = [1; 32];
        plan.node_count = LOKAI_EXECUTION_PLAN_MAX_NODES + 1;
        assert!(!plan.is_well_formed());
    }
}
