//! Hash-first loader and session owner for compiled Lokai runtime modules.
//!
//! Dynamic loading happens once per module/session boundary. Model token loops,
//! backend scheduling, Warden decisions, and result construction stay inside
//! the loaded native module and never call back into Python.

use libloading::Library;
use lokai_runtime_abi::{
    LokaiAbiHeaderV1, LokaiBorrowedDeviceLeaseV1, LokaiBytesV1, LokaiCancelSessionV1,
    LokaiExecuteRequestV1, LokaiExecutionPlanBufferV1, LokaiExecutionPlanNodeV1,
    LokaiExecutionResultV1, LokaiModelExecutionPlanV1, LokaiPrimitiveContextHandleV1,
    LokaiPrimitiveExecuteRequestV1, LokaiPrimitiveExecutionResultV1,
    LokaiPrimitiveModuleEntrypointV1, LokaiPrimitiveModuleV1, LokaiPrimitiveTensorViewV1,
    LokaiRuntimeModuleEntrypointV1, LokaiRuntimeModuleV1, LokaiSessionCancelV1,
    LokaiSessionHandleV1, LokaiSessionOpenV1, LOKAI_DEVICE_LEASE_SIGNAL_EPOCH,
    LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE, LOKAI_DEVICE_LEASE_SUBMIT_TRANSFER,
    LOKAI_DEVICE_LEASE_WAIT_EPOCH, LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
    LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE, LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE,
    LOKAI_EXECUTION_RESULT_MAX_ROW_COUNT, LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
    LOKAI_EXECUTION_TRACE_KIND_TOPK, LOKAI_EXECUTION_TRACE_MAX_COUNT,
    LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL, LOKAI_MODULE_KIND_MODEL_EXECUTOR,
    LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER, LOKAI_PLAN_BUFFER_CLASS_ACTIVATION,
    LOKAI_PLAN_BUFFER_CLASS_OUTPUT, LOKAI_PLAN_BUFFER_CLASS_SCRATCH,
    LOKAI_PLAN_BUFFER_CLASS_SOURCE, LOKAI_PLAN_BUFFER_CLASS_STATE,
    LOKAI_PLAN_BUFFER_EXTERNAL_INPUT, LOKAI_PLAN_BUFFER_MUTABLE_STATE,
    LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED, LOKAI_PLAN_BUFFER_PERSISTENT,
    LOKAI_PLAN_NODE_ALLOW_IN_PLACE, LOKAI_PLAN_NODE_DETERMINISTIC,
    LOKAI_PLAN_NODE_EMIT_EXACT_RECEIPT, LOKAI_PRIMITIVE_ACCESS_READ, LOKAI_PRIMITIVE_ACCESS_WRITE,
    LOKAI_PRIMITIVE_MEMORY_HOST, LOKAI_PRIMITIVE_MODULE_ENTRYPOINT_V1,
    LOKAI_RUNTIME_ABI_VERSION_V1, LOKAI_RUNTIME_CANCEL_SESSION_V1,
    LOKAI_RUNTIME_MODULE_ENTRYPOINT_V1, LOKAI_RUNTIME_STATUS_OK,
};
use lokai_runtime_core::{persist_execution_trace_sidecar, ExecutionTraceSidecar};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;
use std::sync::Arc;

const MAX_MODULE_ID_BYTES: u64 = 4096;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_RECEIPT_BYTES: u64 = 16 * 1024 * 1024;
// A transport threshold, not a capture/work limit. Larger traces use the
// native binary writer and return a hash-bound reference instead of a copy.
const INLINE_EXECUTION_TRACE_BYTES: u64 = 16 * 1024 * 1024;

fn execution_result_diagnostic(stage: &str, detail: impl fmt::Display) {
    if std::env::var_os("LOKAI_RUNTIME_LOADER_DIAGNOSTIC_ERRORS").is_some() {
        eprintln!("lokai_runtime_loader_execution_result_{stage}:{detail}");
    }
}
const MAX_EXECUTION_CONTRACT_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeModuleInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub module_build_sha256: String,
    pub module_kind_flags: u64,
    pub claims_full_glass_box_capabilities: bool,
    pub external_opaque_executor: bool,
    pub live_repair_claimed: bool,
    pub cancellation_supported: bool,
    pub manifest: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedExecutionTrace {
    pub trace_kind: u64,
    pub record_count: u64,
    pub payload: Vec<u8>,
    pub sidecar: Option<ExecutionTraceSidecar>,
    pub payload_sha256: [u8; 32],
}

impl OwnedExecutionTrace {
    pub fn payload_bytes(&self) -> u64 {
        self.sidecar
            .as_ref()
            .map_or(self.payload.len() as u64, |value| value.payload_bytes)
    }

    fn payload_hash_matches(&self) -> bool {
        match &self.sidecar {
            Some(value) => {
                self.payload.is_empty()
                    && value.trace_kind == self.trace_kind
                    && value.record_count == self.record_count
                    && value.payload_sha256 == self.payload_sha256
                    && value.verify().unwrap_or(false)
            }
            None => sha256_bytes(&self.payload) == self.payload_sha256,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedExecutionResult {
    pub status: i32,
    pub output_token_ids: Vec<u32>,
    pub output_row_offsets: Vec<u64>,
    pub receipt: Vec<u8>,
    pub traces: Vec<OwnedExecutionTrace>,
    pub generated_token_ids_sha256: [u8; 32],
    pub receipt_sha256: [u8; 32],
    pub module_elapsed_ns: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimitiveModuleInspection {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub module_id: String,
    pub module_build_sha256: String,
    pub module_kind_flags: u64,
    pub manifest: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimitiveAdmissionPolicy {
    pub module_id: String,
    pub primitive_id: String,
    pub backend_id: String,
    pub storage_format: String,
    pub role_storage_formats: Vec<(String, String)>,
    pub memory_domain: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelExecutionPlanPolicy {
    pub plan_id: String,
    pub architecture_id: String,
    pub backend_id: String,
    pub plan_sha256: [u8; 32],
    pub model_config_sha256: [u8; 32],
    pub tensor_map_sha256: [u8; 32],
    pub execution_contract_sha256: [u8; 32],
    pub memory_domain: u32,
    pub device_ordinal: u32,
    pub maximum_source_bytes: u64,
    pub maximum_activation_bytes: u64,
    pub maximum_state_bytes: u64,
    pub maximum_scratch_bytes: u64,
    pub maximum_inflight_nodes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelExecutionPlanAdmissionReceipt {
    pub plan_sha256: [u8; 32],
    pub buffer_count: u32,
    pub node_count: u32,
    pub source_bytes: u64,
    pub activation_and_output_bytes: u64,
    pub state_bytes: u64,
    pub scratch_required_bytes: u64,
    pub maximum_signal_epoch: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceF32LinearPlanBinding {
    pub declared_plan_sha256: [u8; 32],
    pub approved_plan_sha256: [u8; 32],
    pub model_config_sha256: [u8; 32],
    pub tensor_map_sha256: [u8; 32],
    pub execution_contract_sha256: [u8; 32],
    pub source_identity_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceF32LinearPlanAdmission {
    pub receipt: ModelExecutionPlanAdmissionReceipt,
    pub lease_id: [u8; 32],
}

impl PrimitiveAdmissionPolicy {
    pub fn host_f32_linear(module_id: impl Into<String>) -> Self {
        Self {
            module_id: module_id.into(),
            primitive_id: "lokai.f32.linear.v1".into(),
            backend_id: "cpu".into(),
            storage_format: "f32".into(),
            role_storage_formats: Vec::new(),
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        }
    }

    pub fn host_q1_0_linear(module_id: impl Into<String>) -> Self {
        Self {
            module_id: module_id.into(),
            primitive_id: "lokai.q1_0.linear.v1".into(),
            backend_id: "cpu".into(),
            storage_format: "f32".into(),
            role_storage_formats: vec![("weight".into(), "q1_0".into())],
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        }
    }

    pub fn host_q1_0_linear_group(module_id: impl Into<String>) -> Self {
        Self {
            module_id: module_id.into(),
            primitive_id: "lokai.q1_0.linear_group.v1".into(),
            backend_id: "cpu".into(),
            storage_format: "f32".into(),
            role_storage_formats: vec![("weight".into(), "q1_0".into())],
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        }
    }

    pub fn host_q1_0_swiglu_ffn(module_id: impl Into<String>) -> Self {
        Self {
            module_id: module_id.into(),
            primitive_id: "lokai.q1_0.swiglu_ffn.v1".into(),
            backend_id: "cpu".into(),
            storage_format: "f32".into(),
            role_storage_formats: vec![("weight".into(), "q1_0".into())],
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        }
    }

    pub fn host_qwen35_q1_linear_prefill_body(module_id: impl Into<String>) -> Self {
        Self {
            module_id: module_id.into(),
            primitive_id: "lokai.qwen35.q1.linear_prefill_body.v1".into(),
            backend_id: "cpu".into(),
            storage_format: "f32".into(),
            role_storage_formats: vec![
                ("weight".into(), "q1_0".into()),
                ("static".into(), "f32".into()),
                ("state".into(), "f32".into()),
            ],
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        }
    }

    fn storage_format_for_role(&self, role: &[u8]) -> &[u8] {
        self.role_storage_formats
            .iter()
            .find_map(|(candidate, storage)| {
                (candidate.as_bytes() == role).then_some(storage.as_bytes())
            })
            .unwrap_or_else(|| self.storage_format.as_bytes())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedPrimitiveExecutionResult {
    pub status: i32,
    pub receipt: Vec<u8>,
    pub output_bytes_sha256: [u8; 32],
    pub receipt_sha256: [u8; 32],
    pub module_elapsed_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveFallbackMode {
    Strict,
    AllowBuiltin,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HostF32LinearIslandResult {
    pub output: Vec<f32>,
    pub output_sha256: String,
    pub selected_path: String,
    pub fallback_reason: Option<String>,
    pub provider_receipt: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HostQ1LinearIslandResult {
    pub output: Vec<f32>,
    pub output_sha256: Option<String>,
    pub selected_path: String,
    pub provider_receipt: Vec<u8>,
    pub module_elapsed_ns: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HostQ1LinearGroupIslandResult {
    pub outputs: Vec<Vec<f32>>,
    pub output_sha256: Option<String>,
    pub selected_path: String,
    pub provider_receipt: Vec<u8>,
    pub module_elapsed_ns: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HostQ1SwiGluFfnIslandResult {
    pub output: Vec<f32>,
    pub output_sha256: Option<String>,
    pub selected_path: String,
    pub provider_receipt: Vec<u8>,
    pub module_elapsed_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35LinearBodyGeometry {
    pub hidden_dim: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub epsilon: f32,
}

#[derive(Clone, Copy)]
pub struct HostQwen35LinearBodySources<'a> {
    pub qkv: &'a [u8],
    pub gate: &'a [u8],
    pub alpha: &'a [u8],
    pub beta: &'a [u8],
    pub output: &'a [u8],
    pub conv: &'a [f32],
    pub ssm_a: &'a [f32],
    pub dt_bias: &'a [f32],
    pub norm: &'a [f32],
}

#[derive(Clone, Debug, PartialEq)]
pub struct HostQwen35LinearBodyIslandResult {
    pub output: Vec<f32>,
    pub conv_tail: Vec<f32>,
    pub recurrent_state: Vec<f32>,
    pub output_sha256: Option<String>,
    pub selected_path: String,
    pub provider_receipt: Vec<u8>,
    pub module_elapsed_ns: u64,
}

#[derive(Debug)]
pub enum LoaderError {
    InvalidExpectedSha256,
    ArtifactNotFile(PathBuf),
    ArtifactRead(std::io::Error),
    ArtifactSha256Mismatch {
        expected: String,
        actual: String,
    },
    DynamicLoad(String),
    EntrypointMissing(String),
    EntrypointRejectedAbi,
    NullModule,
    InvalidModuleContract,
    RuntimeModuleKindMissing,
    InconsistentAssuranceClaim,
    InvalidModuleId,
    ManifestQueryFailed(i32),
    InvalidManifestBuffer,
    InvalidSessionRequest,
    SessionCreateFailed(i32),
    NullSession,
    InvalidCancellationRequest,
    SessionCancellationUnsupported,
    SessionCancelFailed(i32),
    InvalidExecutionRequest,
    SessionExecuteFailed(i32),
    InvalidExecutionResult,
    TracePersistenceFailed {
        trace_kind: u64,
        payload_bytes: u64,
        detail: String,
    },
    TraceAllocationFailed {
        payload_bytes: u64,
        detail: String,
    },
    RuntimeResultHashMismatch(&'static str),
    PrimitiveModuleKindMissing,
    PrimitivePolicyRejected(String),
    ExecutionPlanRejected(String),
    PrimitiveContextCreateFailed(i32),
    NullPrimitiveContext,
    InvalidPrimitiveRequest,
    PrimitiveExecuteFailed(i32),
    InvalidPrimitiveResult,
    ExecutionContractSha256Mismatch,
    InvalidF32LinearShape,
    InvalidQ1LinearShape,
    PrimitiveProviderRequired,
    PrimitiveResultHashMismatch(&'static str),
    BufferTooLarge {
        len: u64,
        maximum: u64,
    },
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArtifactRead(error) => write!(f, "artifact read failed: {error}"),
            Self::ArtifactSha256Mismatch { expected, actual } => {
                write!(f, "artifact sha256 mismatch: {actual}!={expected}")
            }
            Self::DynamicLoad(error) => write!(f, "dynamic load failed: {error}"),
            Self::EntrypointMissing(error) => write!(f, "module entrypoint missing: {error}"),
            Self::PrimitivePolicyRejected(error) => {
                write!(f, "primitive policy rejected: {error}")
            }
            Self::ExecutionPlanRejected(error) => {
                write!(f, "execution plan rejected: {error}")
            }
            Self::SessionCreateFailed(status) => {
                write!(
                    f,
                    "session creation failed: {} ({status})",
                    runtime_status_name(*status)
                )
            }
            Self::SessionExecuteFailed(status) => {
                write!(
                    f,
                    "session execution failed: {} ({status})",
                    runtime_status_name(*status)
                )
            }
            other => write!(f, "{other:?}"),
        }
    }
}

fn runtime_status_name(status: i32) -> &'static str {
    match status {
        -1 => "invalid_argument",
        -2 => "abi_mismatch",
        -3 => "authority_rejected",
        -4 => "execution_failed",
        -5 => "cancelled",
        _ => "unknown_status",
    }
}

impl std::error::Error for LoaderError {}

pub struct LoadedRuntimeModule {
    module: LokaiRuntimeModuleV1,
    cancel_session: Option<LokaiCancelSessionV1>,
    inspection: RuntimeModuleInspection,
    _library: ProcessPinnedLibrary,
}

// Qualified in-process modules are warm service infrastructure. Their native
// code may own thread-local runtime state that is unsafe to tear down through
// an arbitrary mid-process dlclose/FreeLibrary boundary. Sessions and contexts
// are still destroyed normally; the library mapping leaves with the process.
struct ProcessPinnedLibrary {
    _library: ManuallyDrop<Library>,
}

impl ProcessPinnedLibrary {
    fn new(library: Library) -> Self {
        Self {
            _library: ManuallyDrop::new(library),
        }
    }
}

impl LoadedRuntimeModule {
    pub fn inspection(&self) -> &RuntimeModuleInspection {
        &self.inspection
    }

    pub fn create_session(
        &self,
        request: &LokaiSessionOpenV1,
    ) -> Result<RuntimeSession<'_>, LoaderError> {
        Ok(RuntimeSession {
            owner: self,
            shared: self.create_session_shared(request)?,
        })
    }

    /// Transfer both the qualified module and its native session into one
    /// service-owned value. No per-token call needs to return to the loader.
    pub fn into_owned_session(
        self,
        request: &LokaiSessionOpenV1,
    ) -> Result<OwnedRuntimeSession, LoaderError> {
        let shared = self.create_session_shared(request)?;
        Ok(OwnedRuntimeSession {
            shared,
            owner: self,
        })
    }

    fn create_session_shared(
        &self,
        request: &LokaiSessionOpenV1,
    ) -> Result<Arc<RuntimeSessionShared>, LoaderError> {
        if !request.is_well_formed() {
            return Err(LoaderError::InvalidSessionRequest);
        }
        let create = self
            .module
            .create_session
            .ok_or(LoaderError::InvalidModuleContract)?;
        let mut handle: LokaiSessionHandleV1 = ptr::null_mut();
        let status = unsafe { create(request, &mut handle) };
        if status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::SessionCreateFailed(status));
        }
        if handle.is_null() {
            return Err(LoaderError::NullSession);
        }
        Ok(Arc::new(RuntimeSessionShared {
            handle: handle as usize,
            destroy: self.module.destroy_session,
        }))
    }
}

pub struct RuntimeSession<'module> {
    owner: &'module LoadedRuntimeModule,
    shared: Arc<RuntimeSessionShared>,
}

pub struct OwnedRuntimeSession {
    shared: Arc<RuntimeSessionShared>,
    owner: LoadedRuntimeModule,
}

impl OwnedRuntimeSession {
    pub fn inspection(&self) -> &RuntimeModuleInspection {
        self.owner.inspection()
    }

    pub fn cancellation_handle(&self) -> Result<RuntimeCancellationHandle, LoaderError> {
        runtime_cancellation_handle(&self.owner, &self.shared)
    }

    pub fn cancel(&self, request: &LokaiSessionCancelV1) -> Result<(), LoaderError> {
        self.cancellation_handle()?.cancel(request)
    }

    pub fn execute(
        &mut self,
        request: &LokaiExecuteRequestV1,
    ) -> Result<OwnedExecutionResult, LoaderError> {
        execute_runtime_session(&self.owner, &self.shared, request)
    }
}

struct RuntimeSessionShared {
    handle: usize,
    destroy: Option<lokai_runtime_abi::LokaiDestroySessionV1>,
}

// ABI modules that export cancellation promise that the session handle remains
// valid and the cancellation entry point is thread-safe while execution owns
// the same session. Arc retains the native lifetime through both operations.
unsafe impl Send for RuntimeSessionShared {}
unsafe impl Sync for RuntimeSessionShared {}

impl Drop for RuntimeSessionShared {
    fn drop(&mut self) {
        if self.handle == 0 {
            return;
        }
        if let Some(destroy) = self.destroy {
            unsafe { destroy(self.handle as LokaiSessionHandleV1) };
        }
        self.handle = 0;
    }
}

pub struct RuntimeCancellationHandle {
    shared: Arc<RuntimeSessionShared>,
    cancel: LokaiCancelSessionV1,
}

// Only the cancellation extension crosses threads. RuntimeSession keeps
// execute/release ownership and still requires exclusive mutable access. The
// module mapping is process-pinned, so the owned handle can safely outlive the
// loader value while this Arc keeps the exact native session alive.
unsafe impl Send for RuntimeCancellationHandle {}
unsafe impl Sync for RuntimeCancellationHandle {}

impl RuntimeCancellationHandle {
    pub fn cancel(&self, request: &LokaiSessionCancelV1) -> Result<(), LoaderError> {
        if !request.is_well_formed() {
            return Err(LoaderError::InvalidCancellationRequest);
        }
        let status = unsafe {
            (self.cancel)(
                self.shared.handle as LokaiSessionHandleV1,
                request as *const LokaiSessionCancelV1,
            )
        };
        if status == LOKAI_RUNTIME_STATUS_OK {
            Ok(())
        } else {
            Err(LoaderError::SessionCancelFailed(status))
        }
    }
}

impl<'module> RuntimeSession<'module> {
    pub fn cancellation_handle(&self) -> Result<RuntimeCancellationHandle, LoaderError> {
        runtime_cancellation_handle(self.owner, &self.shared)
    }

    pub fn cancel(&self, request: &LokaiSessionCancelV1) -> Result<(), LoaderError> {
        self.cancellation_handle()?.cancel(request)
    }

    pub fn execute(
        &mut self,
        request: &LokaiExecuteRequestV1,
    ) -> Result<OwnedExecutionResult, LoaderError> {
        execute_runtime_session(self.owner, &self.shared, request)
    }
}

fn runtime_cancellation_handle(
    owner: &LoadedRuntimeModule,
    shared: &Arc<RuntimeSessionShared>,
) -> Result<RuntimeCancellationHandle, LoaderError> {
    let cancel = owner
        .cancel_session
        .ok_or(LoaderError::SessionCancellationUnsupported)?;
    Ok(RuntimeCancellationHandle {
        shared: Arc::clone(shared),
        cancel,
    })
}

fn execute_runtime_session(
    owner: &LoadedRuntimeModule,
    shared: &Arc<RuntimeSessionShared>,
    request: &LokaiExecuteRequestV1,
) -> Result<OwnedExecutionResult, LoaderError> {
    if !request.is_well_formed() {
        return Err(LoaderError::InvalidExecutionRequest);
    }
    let execute = owner
        .module
        .execute_session
        .ok_or(LoaderError::InvalidModuleContract)?;
    let release = owner
        .module
        .release_result
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut result = LokaiExecutionResultV1::empty();
    let handle = shared.handle as LokaiSessionHandleV1;
    let status = unsafe { execute(handle, request, &mut result) };
    let owned = (|| {
        if status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::SessionExecuteFailed(status));
        }
        if !result.is_well_formed() {
            execution_result_diagnostic(
                "contract_invalid",
                format_args!(
                    "status={} output_tokens={} receipt_bytes={} extension_flags={} trace_count={} row_offset_count={}",
                    result.status,
                    result.output_token_count,
                    result.receipt.len,
                    result.reserved[0],
                    result.reserved[2],
                    result.reserved[4],
                ),
            );
            return Err(LoaderError::InvalidExecutionResult);
        }
        if result.status != LOKAI_RUNTIME_STATUS_OK {
            execution_result_diagnostic("status_invalid", format_args!("status={}", result.status));
            return Err(LoaderError::InvalidExecutionResult);
        }
        let output_token_ids = if result.output_token_count == 0 {
            Vec::new()
        } else {
            let count = usize::try_from(result.output_token_count)
                .map_err(|_| LoaderError::InvalidExecutionResult)?;
            unsafe { slice::from_raw_parts(result.output_token_ids, count) }.to_vec()
        };
        let output_row_offsets = copy_output_row_offsets(request, &result, output_token_ids.len())?;
        let receipt =
            unsafe { copy_bytes(result.receipt.ptr, result.receipt.len, MAX_RECEIPT_BYTES) }
                .map_err(|error| {
                    execution_result_diagnostic(
                        "receipt_copy_invalid",
                        format_args!("receipt_bytes={} error={error}", result.receipt.len),
                    );
                    LoaderError::InvalidExecutionResult
                })?;
        let traces = copy_runtime_traces(&result)?;
        validate_runtime_result_hashes(request, &result, &output_token_ids, &receipt, &traces)?;
        Ok(OwnedExecutionResult {
            status: result.status,
            output_token_ids,
            output_row_offsets,
            receipt,
            traces,
            generated_token_ids_sha256: result.generated_token_ids_sha256,
            receipt_sha256: result.receipt_sha256,
            module_elapsed_ns: result.module_elapsed_ns,
        })
    })();
    // Release module-owned buffers even when its status or digest is rejected.
    unsafe { release(handle, &mut result) };
    owned
}

fn copy_output_row_offsets(
    request: &LokaiExecuteRequestV1,
    result: &LokaiExecutionResultV1,
    output_token_count: usize,
) -> Result<Vec<u64>, LoaderError> {
    let expected_count = usize::try_from(request.input.row_count).map_err(|_| {
        execution_result_diagnostic(
            "row_offset_expected_count_invalid",
            format_args!("row_count={}", request.input.row_count),
        );
        LoaderError::InvalidExecutionResult
    })?;
    let Some((offsets, count)) = result.output_row_offsets_v1() else {
        if expected_count > 1 {
            execution_result_diagnostic(
                "row_offsets_missing",
                format_args!("expected_count={expected_count}"),
            );
            return Err(LoaderError::InvalidExecutionResult);
        }
        return Ok(if expected_count == 1 {
            vec![0]
        } else {
            Vec::new()
        });
    };
    if offsets.is_null()
        || count > LOKAI_EXECUTION_RESULT_MAX_ROW_COUNT
        || usize::try_from(count).ok() != Some(expected_count)
    {
        execution_result_diagnostic(
            "row_offsets_descriptor_invalid",
            format_args!(
                "offsets_null={} count={} expected_count={} maximum={}",
                offsets.is_null(),
                count,
                expected_count,
                LOKAI_EXECUTION_RESULT_MAX_ROW_COUNT,
            ),
        );
        return Err(LoaderError::InvalidExecutionResult);
    }
    let copied = unsafe { slice::from_raw_parts(offsets, expected_count) }.to_vec();
    let output_token_count = output_token_count as u64;
    if copied.first().copied() != Some(0)
        || copied.iter().any(|offset| *offset > output_token_count)
        || copied.windows(2).any(|pair| pair[0] > pair[1])
    {
        execution_result_diagnostic(
            "row_offsets_values_invalid",
            format_args!(
                "count={} first={:?} output_token_count={}",
                copied.len(),
                copied.first(),
                output_token_count,
            ),
        );
        return Err(LoaderError::InvalidExecutionResult);
    }
    Ok(copied)
}

fn copy_runtime_traces(
    result: &LokaiExecutionResultV1,
) -> Result<Vec<OwnedExecutionTrace>, LoaderError> {
    let sidecar_root = std::env::var_os("LOKAI_RUNTIME_TRACE_SIDECAR_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            lokai_runtime_core::execution_trace_file_path_raw()
                .map(|path| PathBuf::from(format!("{path}.sidecars")))
        });
    let persist_small = std::env::var("LOKAI_RUNTIME_TRACE_PERSIST_ALL")
        .ok()
        .is_some_and(|value| matches!(value.trim(), "1" | "true" | "on"));
    copy_runtime_traces_with_storage_policy(result, sidecar_root.as_deref(), persist_small)
}

#[cfg(test)]
fn copy_runtime_traces_into(
    result: &LokaiExecutionResultV1,
    sidecar_root: &Path,
) -> Result<Vec<OwnedExecutionTrace>, LoaderError> {
    copy_runtime_traces_with_storage(result, Some(sidecar_root))
}

#[cfg(test)]
fn copy_runtime_traces_with_storage(
    result: &LokaiExecutionResultV1,
    sidecar_root: Option<&Path>,
) -> Result<Vec<OwnedExecutionTrace>, LoaderError> {
    copy_runtime_traces_with_storage_policy(result, sidecar_root, false)
}

fn copy_runtime_traces_with_storage_policy(
    result: &LokaiExecutionResultV1,
    sidecar_root: Option<&Path>,
    persist_small: bool,
) -> Result<Vec<OwnedExecutionTrace>, LoaderError> {
    let Some((table, count)) = result.trace_table_v1() else {
        return Ok(Vec::new());
    };
    if table.is_null() || !(1..=LOKAI_EXECUTION_TRACE_MAX_COUNT).contains(&count) {
        execution_result_diagnostic(
            "trace_table_invalid",
            format_args!(
                "table_null={} count={} maximum={}",
                table.is_null(),
                count,
                LOKAI_EXECUTION_TRACE_MAX_COUNT,
            ),
        );
        return Err(LoaderError::InvalidExecutionResult);
    }
    let count = usize::try_from(count).map_err(|_| LoaderError::InvalidExecutionResult)?;
    let descriptors = unsafe { slice::from_raw_parts(table, count) };
    let mut kinds = HashSet::new();
    let mut traces = Vec::with_capacity(count);
    for (index, descriptor) in descriptors.iter().enumerate() {
        if !descriptor.is_well_formed() {
            execution_result_diagnostic(
                "trace_descriptor_invalid",
                format_args!(
                    "index={} kind={} record_count={} payload_bytes={} payload_null={}",
                    index,
                    descriptor.trace_kind,
                    descriptor.record_count,
                    descriptor.payload.len,
                    descriptor.payload.ptr.is_null(),
                ),
            );
            return Err(LoaderError::InvalidExecutionResult);
        }
        if !kinds.insert(descriptor.trace_kind) {
            execution_result_diagnostic(
                "trace_kind_duplicate",
                format_args!("index={} kind={}", index, descriptor.trace_kind),
            );
            return Err(LoaderError::InvalidExecutionResult);
        }
        let length = usize::try_from(descriptor.payload.len)
            .ok()
            .filter(|value| *value <= isize::MAX as usize)
            .ok_or(LoaderError::InvalidExecutionResult)?;
        // Module-owned memory remains valid until release_result. Validate and
        // persist while borrowed, rather than allocating another whole trace.
        let borrowed = unsafe { slice::from_raw_parts(descriptor.payload.ptr, length) };
        let destination =
            sidecar_root.filter(|_| persist_small || descriptor.payload.len > INLINE_EXECUTION_TRACE_BYTES);
        let (payload, sidecar) = if let Some(destination) = destination {
            // Persistence checks the declared SHA on these same borrowed bytes.
            // Inline transport validates below; neither path skips verification.
            let reference = persist_execution_trace_sidecar(
                destination,
                descriptor.trace_kind,
                descriptor.record_count,
                borrowed,
                descriptor.payload_sha256,
            )
            .map_err(|error| {
                if error.kind() == std::io::ErrorKind::InvalidData {
                    LoaderError::RuntimeResultHashMismatch("execution_trace")
                } else {
                    LoaderError::TracePersistenceFailed {
                        trace_kind: descriptor.trace_kind,
                        payload_bytes: descriptor.payload.len,
                        detail: error.to_string(),
                    }
                }
            })?;
            (Vec::new(), Some(reference))
        } else {
            if sha256_bytes(borrowed) != descriptor.payload_sha256 {
                return Err(LoaderError::RuntimeResultHashMismatch("execution_trace"));
            }
            // No configured persistent sink means memory-only transport. Never
            // turn ephemeral/private work into an implicit temporary disk log.
            let mut payload = Vec::new();
            payload.try_reserve_exact(length).map_err(|error| {
                LoaderError::TraceAllocationFailed {
                    payload_bytes: descriptor.payload.len,
                    detail: error.to_string(),
                }
            })?;
            payload.extend_from_slice(borrowed);
            (payload, None)
        };
        traces.push(OwnedExecutionTrace {
            trace_kind: descriptor.trace_kind,
            record_count: descriptor.record_count,
            payload,
            sidecar,
            payload_sha256: descriptor.payload_sha256,
        });
    }
    Ok(traces)
}

fn validate_runtime_result_hashes(
    request: &LokaiExecuteRequestV1,
    result: &LokaiExecutionResultV1,
    output_token_ids: &[u32],
    receipt: &[u8],
    traces: &[OwnedExecutionTrace],
) -> Result<(), LoaderError> {
    if digest_claimed(&result.receipt_sha256) && sha256_bytes(receipt) != result.receipt_sha256 {
        return Err(LoaderError::RuntimeResultHashMismatch("receipt"));
    }
    let output_hash_required =
        request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256 != 0;
    if output_hash_required || digest_claimed(&result.generated_token_ids_sha256) {
        if !digest_claimed(&result.generated_token_ids_sha256) {
            return Err(LoaderError::RuntimeResultHashMismatch(
                "missing_output_tokens",
            ));
        }
        let mut hasher = Sha256::new();
        for token_id in output_token_ids {
            hasher.update(token_id.to_le_bytes());
        }
        let actual: [u8; 32] = hasher.finalize().into();
        if actual != result.generated_token_ids_sha256 {
            return Err(LoaderError::RuntimeResultHashMismatch("output_tokens"));
        }
    }
    let topk_required = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE != 0;
    let topk_trace = traces
        .iter()
        .find(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TOPK);
    if topk_required && topk_trace.is_none() {
        return Err(LoaderError::RuntimeResultHashMismatch("missing_topk_trace"));
    }
    if let Some(topk_trace) = topk_trace {
        if topk_trace.payload_bytes() == 0
            || topk_trace.record_count == 0
            || !digest_claimed(&topk_trace.payload_sha256)
        {
            return Err(LoaderError::RuntimeResultHashMismatch("missing_topk_trace"));
        }
        if !topk_trace.payload_hash_matches() {
            return Err(LoaderError::RuntimeResultHashMismatch("topk_trace"));
        }
    }
    let tensor_touch_required =
        request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE != 0;
    let tensor_touch_trace = traces
        .iter()
        .find(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH);
    if tensor_touch_required && tensor_touch_trace.is_none() {
        return Err(LoaderError::RuntimeResultHashMismatch(
            "missing_tensor_touch_trace",
        ));
    }
    if let Some(tensor_touch_trace) = tensor_touch_trace {
        if tensor_touch_trace.payload_bytes() == 0
            || tensor_touch_trace.record_count == 0
            || !digest_claimed(&tensor_touch_trace.payload_sha256)
        {
            return Err(LoaderError::RuntimeResultHashMismatch(
                "missing_tensor_touch_trace",
            ));
        }
        if !tensor_touch_trace.payload_hash_matches() {
            return Err(LoaderError::RuntimeResultHashMismatch("tensor_touch_trace"));
        }
    }
    Ok(())
}

pub struct LoadedPrimitiveModule {
    module: LokaiPrimitiveModuleV1,
    inspection: PrimitiveModuleInspection,
    policy: PrimitiveAdmissionPolicy,
    _library: ProcessPinnedLibrary,
}

impl LoadedPrimitiveModule {
    pub fn inspection(&self) -> &PrimitiveModuleInspection {
        &self.inspection
    }

    pub fn policy(&self) -> &PrimitiveAdmissionPolicy {
        &self.policy
    }

    pub fn create_context(
        &self,
        request: &LokaiSessionOpenV1,
    ) -> Result<PrimitiveContext<'_>, LoaderError> {
        if !request.is_well_formed() {
            return Err(LoaderError::InvalidSessionRequest);
        }
        let create = self
            .module
            .create_context
            .ok_or(LoaderError::InvalidModuleContract)?;
        let mut handle: LokaiPrimitiveContextHandleV1 = ptr::null_mut();
        let status = unsafe { create(request, &mut handle) };
        if status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::PrimitiveContextCreateFailed(status));
        }
        if handle.is_null() {
            return Err(LoaderError::NullPrimitiveContext);
        }
        Ok(PrimitiveContext {
            owner: self,
            handle,
        })
    }
}

pub struct PrimitiveContext<'module> {
    owner: &'module LoadedPrimitiveModule,
    handle: LokaiPrimitiveContextHandleV1,
}

/// Owns both the loaded provider library and its native context so callers can
/// retain one qualified provider across a complete model/session lifecycle.
pub struct OwnedPrimitiveContext {
    owner: LoadedPrimitiveModule,
    handle: LokaiPrimitiveContextHandleV1,
}

impl OwnedPrimitiveContext {
    pub fn inspection(&self) -> &PrimitiveModuleInspection {
        self.owner.inspection()
    }

    pub fn execute_host_f32_linear(
        &mut self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        input: &[f32],
    ) -> Result<HostF32LinearIslandResult, LoaderError> {
        execute_host_f32_linear_with_handle(&self.owner, self.handle, weights, rows, cols, input)
    }

    pub fn execute_host_q1_0_linear(
        &mut self,
        payload: &[u8],
        input: &[f32],
        rows: usize,
        input_dim: usize,
        output_dim: usize,
    ) -> Result<HostQ1LinearIslandResult, LoaderError> {
        execute_host_q1_0_linear_with_handle(
            &self.owner,
            self.handle,
            payload,
            input,
            rows,
            input_dim,
            output_dim,
        )
    }

    pub fn execute_host_q1_0_linear_group(
        &mut self,
        payloads: &[&[u8]],
        input: &[f32],
        rows: usize,
        input_dim: usize,
        output_dims: &[usize],
    ) -> Result<HostQ1LinearGroupIslandResult, LoaderError> {
        execute_host_q1_0_linear_group_with_handle(
            &self.owner,
            self.handle,
            payloads,
            input,
            rows,
            input_dim,
            output_dims,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_host_q1_0_swiglu_ffn(
        &mut self,
        gate_payload: &[u8],
        up_payload: &[u8],
        down_payload: &[u8],
        input: &[f32],
        rows: usize,
        hidden_dim: usize,
        ffn_dim: usize,
    ) -> Result<HostQ1SwiGluFfnIslandResult, LoaderError> {
        execute_host_q1_0_swiglu_ffn_with_handle(
            &self.owner,
            self.handle,
            gate_payload,
            up_payload,
            down_payload,
            input,
            rows,
            hidden_dim,
            ffn_dim,
            false,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_host_q1_0_swiglu_ffn_adaptive_row_tiled(
        &mut self,
        gate_payload: &[u8],
        up_payload: &[u8],
        down_payload: &[u8],
        input: &[f32],
        rows: usize,
        hidden_dim: usize,
        ffn_dim: usize,
    ) -> Result<HostQ1SwiGluFfnIslandResult, LoaderError> {
        execute_host_q1_0_swiglu_ffn_with_handle(
            &self.owner,
            self.handle,
            gate_payload,
            up_payload,
            down_payload,
            input,
            rows,
            hidden_dim,
            ffn_dim,
            true,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_host_q1_0_swiglu_ffn_adaptive_row_tiled_fused_gate_up(
        &mut self,
        gate_payload: &[u8],
        up_payload: &[u8],
        down_payload: &[u8],
        input: &[f32],
        rows: usize,
        hidden_dim: usize,
        ffn_dim: usize,
    ) -> Result<HostQ1SwiGluFfnIslandResult, LoaderError> {
        execute_host_q1_0_swiglu_ffn_with_handle(
            &self.owner,
            self.handle,
            gate_payload,
            up_payload,
            down_payload,
            input,
            rows,
            hidden_dim,
            ffn_dim,
            true,
            true,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_host_q1_0_swiglu_ffn_adaptive_row_tiled_fused_gate_up_shared_activation(
        &mut self,
        gate_payload: &[u8],
        up_payload: &[u8],
        down_payload: &[u8],
        input: &[f32],
        rows: usize,
        hidden_dim: usize,
        ffn_dim: usize,
    ) -> Result<HostQ1SwiGluFfnIslandResult, LoaderError> {
        execute_host_q1_0_swiglu_ffn_with_handle(
            &self.owner,
            self.handle,
            gate_payload,
            up_payload,
            down_payload,
            input,
            rows,
            hidden_dim,
            ffn_dim,
            true,
            true,
            true,
        )
    }

    pub fn execute_host_qwen35_q1_linear_prefill_body(
        &mut self,
        sources: HostQwen35LinearBodySources<'_>,
        geometry: Qwen35LinearBodyGeometry,
        input: &[f32],
        rows: usize,
    ) -> Result<HostQwen35LinearBodyIslandResult, LoaderError> {
        execute_host_qwen35_q1_linear_prefill_body_with_handle(
            &self.owner,
            self.handle,
            sources,
            geometry,
            input,
            rows,
        )
    }
}

impl Drop for OwnedPrimitiveContext {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        if let Some(destroy) = self.owner.module.destroy_context {
            unsafe { destroy(self.handle) };
        }
        self.handle = ptr::null_mut();
    }
}

impl PrimitiveContext<'_> {
    pub fn execute(
        &mut self,
        request: &LokaiPrimitiveExecuteRequestV1,
    ) -> Result<OwnedPrimitiveExecutionResult, LoaderError> {
        validate_primitive_request(request, &self.owner.policy)?;
        let execute = self
            .owner
            .module
            .execute_primitive
            .ok_or(LoaderError::InvalidModuleContract)?;
        let release = self
            .owner
            .module
            .release_result
            .ok_or(LoaderError::InvalidModuleContract)?;
        let mut result = LokaiPrimitiveExecutionResultV1::empty();
        let status = unsafe { execute(self.handle, request, &mut result) };
        let owned = (|| {
            if status != LOKAI_RUNTIME_STATUS_OK {
                return Err(LoaderError::PrimitiveExecuteFailed(status));
            }
            if !result.is_well_formed() || result.status != LOKAI_RUNTIME_STATUS_OK {
                return Err(LoaderError::InvalidPrimitiveResult);
            }
            let receipt =
                unsafe { copy_bytes(result.receipt.ptr, result.receipt.len, MAX_RECEIPT_BYTES) }
                    .map_err(|_| LoaderError::InvalidPrimitiveResult)?;
            if digest_claimed(&result.receipt_sha256)
                && sha256_bytes(&receipt) != result.receipt_sha256
            {
                return Err(LoaderError::PrimitiveResultHashMismatch("receipt"));
            }
            Ok(OwnedPrimitiveExecutionResult {
                status: result.status,
                receipt,
                output_bytes_sha256: result.output_bytes_sha256,
                receipt_sha256: result.receipt_sha256,
                module_elapsed_ns: result.module_elapsed_ns,
            })
        })();
        unsafe { release(self.handle, &mut result) };
        owned
    }

    pub fn execute_host_f32_linear(
        &mut self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        input: &[f32],
    ) -> Result<HostF32LinearIslandResult, LoaderError> {
        execute_host_f32_linear_with_handle(self.owner, self.handle, weights, rows, cols, input)
    }
}

fn execute_host_f32_linear_with_handle(
    owner: &LoadedPrimitiveModule,
    handle: LokaiPrimitiveContextHandleV1,
    weights: &[f32],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<HostF32LinearIslandResult, LoaderError> {
    validate_f32_linear_shape(weights, rows, cols, input)?;
    let mut output = vec![0.0f32; rows];
    let role_weight = b"weight";
    let role_input = b"input";
    let role_output = b"output";
    let storage_format = owner.policy.storage_format.as_bytes();
    let weight_view = host_f32_tensor_view(
        role_weight,
        storage_format,
        weights.as_ptr() as *mut f32,
        &[rows, cols],
        &[cols * 4, 4],
        LOKAI_PRIMITIVE_ACCESS_READ,
    );
    let input_view = host_f32_tensor_view(
        role_input,
        storage_format,
        input.as_ptr() as *mut f32,
        &[cols],
        &[4],
        LOKAI_PRIMITIVE_ACCESS_READ,
    );
    let output_view = host_f32_tensor_view(
        role_output,
        storage_format,
        output.as_mut_ptr(),
        &[rows],
        &[4],
        LOKAI_PRIMITIVE_ACCESS_WRITE,
    );
    let inputs = [weight_view, input_view];
    let mut outputs = [output_view];
    let execution_contract =
        br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"f32_linear"}"#;
    let request = LokaiPrimitiveExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecuteRequestV1>(),
        primitive_id: bytes(owner.policy.primitive_id.as_bytes()),
        backend_id: bytes(owner.policy.backend_id.as_bytes()),
        inputs: inputs.as_ptr(),
        input_count: inputs.len() as u32,
        outputs: outputs.as_mut_ptr(),
        output_count: outputs.len() as u32,
        execution_flags: 0,
        execution_contract: bytes(execution_contract),
        execution_contract_sha256: sha256_bytes(execution_contract),
        backend_context: LokaiBytesV1::empty(),
        reserved: [0; 8],
    };
    validate_primitive_request(&request, &owner.policy)?;
    let execute = owner
        .module
        .execute_primitive
        .ok_or(LoaderError::InvalidModuleContract)?;
    let release = owner
        .module
        .release_result
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut result = LokaiPrimitiveExecutionResultV1::empty();
    let status = unsafe { execute(handle, &request, &mut result) };
    let provider_result = (|| {
        if status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::PrimitiveExecuteFailed(status));
        }
        if !result.is_well_formed() || result.status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::InvalidPrimitiveResult);
        }
        let receipt =
            unsafe { copy_bytes(result.receipt.ptr, result.receipt.len, MAX_RECEIPT_BYTES) }
                .map_err(|_| LoaderError::InvalidPrimitiveResult)?;
        if digest_claimed(&result.receipt_sha256) && sha256_bytes(&receipt) != result.receipt_sha256
        {
            return Err(LoaderError::PrimitiveResultHashMismatch("receipt"));
        }
        Ok(OwnedPrimitiveExecutionResult {
            status: result.status,
            receipt,
            output_bytes_sha256: result.output_bytes_sha256,
            receipt_sha256: result.receipt_sha256,
            module_elapsed_ns: result.module_elapsed_ns,
        })
    })();
    unsafe { release(handle, &mut result) };
    let provider_result = provider_result?;
    let output_digest = sha256_f32_digest(&output);
    if digest_claimed(&provider_result.output_bytes_sha256)
        && provider_result.output_bytes_sha256 != output_digest
    {
        return Err(LoaderError::PrimitiveResultHashMismatch("output"));
    }
    Ok(HostF32LinearIslandResult {
        output_sha256: hex_sha256(&output_digest),
        output,
        selected_path: "external_primitive_provider".into(),
        fallback_reason: None,
        provider_receipt: provider_result.receipt,
    })
}

fn execute_host_q1_0_linear_with_handle(
    owner: &LoadedPrimitiveModule,
    handle: LokaiPrimitiveContextHandleV1,
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<HostQ1LinearIslandResult, LoaderError> {
    const Q1_BLOCK_VALUES: usize = 128;
    const Q1_BLOCK_BYTES: usize = 18;
    if rows == 0
        || input_dim == 0
        || output_dim == 0
        || input_dim % Q1_BLOCK_VALUES != 0
        || input.len()
            != rows
                .checked_mul(input_dim)
                .ok_or(LoaderError::InvalidQ1LinearShape)?
    {
        return Err(LoaderError::InvalidQ1LinearShape);
    }
    let packed_row_bytes = input_dim
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or(LoaderError::InvalidQ1LinearShape)?;
    if payload.len()
        != output_dim
            .checked_mul(packed_row_bytes)
            .ok_or(LoaderError::InvalidQ1LinearShape)?
    {
        return Err(LoaderError::InvalidQ1LinearShape);
    }
    let output_elements = rows
        .checked_mul(output_dim)
        .ok_or(LoaderError::InvalidQ1LinearShape)?;
    let mut output = vec![0.0f32; output_elements];
    let weight_view = host_tensor_view(
        b"weight",
        owner.policy.storage_format_for_role(b"weight"),
        payload.as_ptr() as *mut u8,
        payload.len(),
        output_dim.saturating_mul(input_dim),
        &[output_dim, input_dim],
        &[packed_row_bytes, 0],
        LOKAI_PRIMITIVE_ACCESS_READ,
    );
    let input_view = host_tensor_view(
        b"input",
        owner.policy.storage_format_for_role(b"input"),
        input.as_ptr() as *mut u8,
        input.len().saturating_mul(std::mem::size_of::<f32>()),
        input.len(),
        &[rows, input_dim],
        &[
            input_dim.saturating_mul(std::mem::size_of::<f32>()),
            std::mem::size_of::<f32>(),
        ],
        LOKAI_PRIMITIVE_ACCESS_READ,
    );
    let output_view = host_tensor_view(
        b"output",
        owner.policy.storage_format_for_role(b"output"),
        output.as_mut_ptr().cast(),
        output.len().saturating_mul(std::mem::size_of::<f32>()),
        output.len(),
        &[rows, output_dim],
        &[
            output_dim.saturating_mul(std::mem::size_of::<f32>()),
            std::mem::size_of::<f32>(),
        ],
        LOKAI_PRIMITIVE_ACCESS_WRITE,
    );
    let inputs = [weight_view, input_view];
    let mut outputs = [output_view];
    let execution_contract =
        br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"q1_0_linear"}"#;
    let request = LokaiPrimitiveExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecuteRequestV1>(),
        primitive_id: bytes(owner.policy.primitive_id.as_bytes()),
        backend_id: bytes(owner.policy.backend_id.as_bytes()),
        inputs: inputs.as_ptr(),
        input_count: inputs.len() as u32,
        outputs: outputs.as_mut_ptr(),
        output_count: outputs.len() as u32,
        execution_flags: 0,
        execution_contract: bytes(execution_contract),
        execution_contract_sha256: sha256_bytes(execution_contract),
        backend_context: LokaiBytesV1::empty(),
        reserved: [0; 8],
    };
    validate_primitive_request(&request, &owner.policy)?;
    let execute = owner
        .module
        .execute_primitive
        .ok_or(LoaderError::InvalidModuleContract)?;
    let release = owner
        .module
        .release_result
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut result = LokaiPrimitiveExecutionResultV1::empty();
    let status = unsafe { execute(handle, &request, &mut result) };
    let provider_result = (|| {
        if status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::PrimitiveExecuteFailed(status));
        }
        if !result.is_well_formed() || result.status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::InvalidPrimitiveResult);
        }
        let receipt =
            unsafe { copy_bytes(result.receipt.ptr, result.receipt.len, MAX_RECEIPT_BYTES) }
                .map_err(|_| LoaderError::InvalidPrimitiveResult)?;
        if digest_claimed(&result.receipt_sha256) && sha256_bytes(&receipt) != result.receipt_sha256
        {
            return Err(LoaderError::PrimitiveResultHashMismatch("receipt"));
        }
        Ok(OwnedPrimitiveExecutionResult {
            status: result.status,
            receipt,
            output_bytes_sha256: result.output_bytes_sha256,
            receipt_sha256: result.receipt_sha256,
            module_elapsed_ns: result.module_elapsed_ns,
        })
    })();
    unsafe { release(handle, &mut result) };
    let provider_result = provider_result?;
    let output_sha256 = if digest_claimed(&provider_result.output_bytes_sha256) {
        let output_digest = sha256_f32_digest(&output);
        if provider_result.output_bytes_sha256 != output_digest {
            return Err(LoaderError::PrimitiveResultHashMismatch("output"));
        }
        Some(hex_sha256(&output_digest))
    } else {
        None
    };
    Ok(HostQ1LinearIslandResult {
        output_sha256,
        output,
        selected_path: "external_q1_primitive_provider".into(),
        provider_receipt: provider_result.receipt,
        module_elapsed_ns: provider_result.module_elapsed_ns,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_host_q1_0_linear_group_with_handle(
    owner: &LoadedPrimitiveModule,
    handle: LokaiPrimitiveContextHandleV1,
    payloads: &[&[u8]],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dims: &[usize],
) -> Result<HostQ1LinearGroupIslandResult, LoaderError> {
    const Q1_BLOCK_VALUES: usize = 128;
    const Q1_BLOCK_BYTES: usize = 18;
    if payloads.is_empty()
        || payloads.len() > 4
        || payloads.len() != output_dims.len()
        || rows == 0
        || input_dim == 0
        || input_dim % Q1_BLOCK_VALUES != 0
        || input.len()
            != rows
                .checked_mul(input_dim)
                .ok_or(LoaderError::InvalidQ1LinearShape)?
    {
        return Err(LoaderError::InvalidQ1LinearShape);
    }
    let packed_row_bytes = input_dim
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or(LoaderError::InvalidQ1LinearShape)?;
    for (payload, output_dim) in payloads.iter().zip(output_dims.iter().copied()) {
        if output_dim == 0
            || payload.len()
                != output_dim
                    .checked_mul(packed_row_bytes)
                    .ok_or(LoaderError::InvalidQ1LinearShape)?
        {
            return Err(LoaderError::InvalidQ1LinearShape);
        }
    }

    let mut outputs = output_dims
        .iter()
        .map(|output_dim| {
            rows.checked_mul(*output_dim)
                .map(|elements| vec![0.0f32; elements])
                .ok_or(LoaderError::InvalidQ1LinearShape)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut inputs = payloads
        .iter()
        .zip(output_dims.iter().copied())
        .map(|(payload, output_dim)| {
            host_tensor_view(
                b"weight",
                owner.policy.storage_format_for_role(b"weight"),
                payload.as_ptr() as *mut u8,
                payload.len(),
                output_dim.saturating_mul(input_dim),
                &[output_dim, input_dim],
                &[packed_row_bytes, 0],
                LOKAI_PRIMITIVE_ACCESS_READ,
            )
        })
        .collect::<Vec<_>>();
    inputs.push(host_tensor_view(
        b"input",
        owner.policy.storage_format_for_role(b"input"),
        input.as_ptr() as *mut u8,
        input.len().saturating_mul(std::mem::size_of::<f32>()),
        input.len(),
        &[rows, input_dim],
        &[
            input_dim.saturating_mul(std::mem::size_of::<f32>()),
            std::mem::size_of::<f32>(),
        ],
        LOKAI_PRIMITIVE_ACCESS_READ,
    ));
    let mut output_views = outputs
        .iter_mut()
        .zip(output_dims.iter().copied())
        .map(|(output, output_dim)| {
            host_tensor_view(
                b"output",
                owner.policy.storage_format_for_role(b"output"),
                output.as_mut_ptr().cast(),
                output.len().saturating_mul(std::mem::size_of::<f32>()),
                output.len(),
                &[rows, output_dim],
                &[
                    output_dim.saturating_mul(std::mem::size_of::<f32>()),
                    std::mem::size_of::<f32>(),
                ],
                LOKAI_PRIMITIVE_ACCESS_WRITE,
            )
        })
        .collect::<Vec<_>>();
    let execution_contract =
        br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"q1_0_linear_group","shared_input_preparation":true}"#;
    let request = LokaiPrimitiveExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecuteRequestV1>(),
        primitive_id: bytes(owner.policy.primitive_id.as_bytes()),
        backend_id: bytes(owner.policy.backend_id.as_bytes()),
        inputs: inputs.as_ptr(),
        input_count: inputs.len() as u32,
        outputs: output_views.as_mut_ptr(),
        output_count: output_views.len() as u32,
        execution_flags: 0,
        execution_contract: bytes(execution_contract),
        execution_contract_sha256: sha256_bytes(execution_contract),
        backend_context: LokaiBytesV1::empty(),
        reserved: [0; 8],
    };
    validate_primitive_request(&request, &owner.policy)?;
    let execute = owner
        .module
        .execute_primitive
        .ok_or(LoaderError::InvalidModuleContract)?;
    let release = owner
        .module
        .release_result
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut result = LokaiPrimitiveExecutionResultV1::empty();
    let status = unsafe { execute(handle, &request, &mut result) };
    let provider_result = (|| {
        if status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::PrimitiveExecuteFailed(status));
        }
        if !result.is_well_formed() || result.status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::InvalidPrimitiveResult);
        }
        let receipt =
            unsafe { copy_bytes(result.receipt.ptr, result.receipt.len, MAX_RECEIPT_BYTES) }
                .map_err(|_| LoaderError::InvalidPrimitiveResult)?;
        if digest_claimed(&result.receipt_sha256) && sha256_bytes(&receipt) != result.receipt_sha256
        {
            return Err(LoaderError::PrimitiveResultHashMismatch("receipt"));
        }
        Ok(OwnedPrimitiveExecutionResult {
            status: result.status,
            receipt,
            output_bytes_sha256: result.output_bytes_sha256,
            receipt_sha256: result.receipt_sha256,
            module_elapsed_ns: result.module_elapsed_ns,
        })
    })();
    unsafe { release(handle, &mut result) };
    let provider_result = provider_result?;
    let output_sha256 = if digest_claimed(&provider_result.output_bytes_sha256) {
        let output_digest = sha256_f32_group_digest(&outputs);
        if provider_result.output_bytes_sha256 != output_digest {
            return Err(LoaderError::PrimitiveResultHashMismatch("output"));
        }
        Some(hex_sha256(&output_digest))
    } else {
        None
    };
    Ok(HostQ1LinearGroupIslandResult {
        outputs,
        output_sha256,
        selected_path: "external_q1_group_primitive_provider".into(),
        provider_receipt: provider_result.receipt,
        module_elapsed_ns: provider_result.module_elapsed_ns,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_host_q1_0_swiglu_ffn_with_handle(
    owner: &LoadedPrimitiveModule,
    handle: LokaiPrimitiveContextHandleV1,
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    adaptive_row_tiling: bool,
    fused_gate_up_swiglu: bool,
    shared_gate_up_activation_reads: bool,
) -> Result<HostQ1SwiGluFfnIslandResult, LoaderError> {
    const Q1_BLOCK_VALUES: usize = 128;
    const Q1_BLOCK_BYTES: usize = 18;
    if rows == 0
        || hidden_dim == 0
        || ffn_dim == 0
        || hidden_dim % Q1_BLOCK_VALUES != 0
        || ffn_dim % Q1_BLOCK_VALUES != 0
        || input.len()
            != rows
                .checked_mul(hidden_dim)
                .ok_or(LoaderError::InvalidQ1LinearShape)?
    {
        return Err(LoaderError::InvalidQ1LinearShape);
    }
    let gate_row_bytes = hidden_dim
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or(LoaderError::InvalidQ1LinearShape)?;
    let down_row_bytes = ffn_dim
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or(LoaderError::InvalidQ1LinearShape)?;
    if gate_payload.len()
        != ffn_dim
            .checked_mul(gate_row_bytes)
            .ok_or(LoaderError::InvalidQ1LinearShape)?
        || up_payload.len() != gate_payload.len()
        || down_payload.len()
            != hidden_dim
                .checked_mul(down_row_bytes)
                .ok_or(LoaderError::InvalidQ1LinearShape)?
    {
        return Err(LoaderError::InvalidQ1LinearShape);
    }

    let payloads = [gate_payload, up_payload, down_payload];
    let payload_dims = [
        (ffn_dim, hidden_dim),
        (ffn_dim, hidden_dim),
        (hidden_dim, ffn_dim),
    ];
    let payload_row_bytes = [gate_row_bytes, gate_row_bytes, down_row_bytes];
    let mut inputs = payloads
        .iter()
        .zip(payload_dims)
        .zip(payload_row_bytes)
        .map(|((payload, (output_dim, input_dim)), row_bytes)| {
            host_tensor_view(
                b"weight",
                owner.policy.storage_format_for_role(b"weight"),
                payload.as_ptr() as *mut u8,
                payload.len(),
                output_dim.saturating_mul(input_dim),
                &[output_dim, input_dim],
                &[row_bytes, 0],
                LOKAI_PRIMITIVE_ACCESS_READ,
            )
        })
        .collect::<Vec<_>>();
    inputs.push(host_tensor_view(
        b"input",
        owner.policy.storage_format_for_role(b"input"),
        input.as_ptr() as *mut u8,
        input.len().saturating_mul(std::mem::size_of::<f32>()),
        input.len(),
        &[rows, hidden_dim],
        &[
            hidden_dim.saturating_mul(std::mem::size_of::<f32>()),
            std::mem::size_of::<f32>(),
        ],
        LOKAI_PRIMITIVE_ACCESS_READ,
    ));
    let mut output = vec![0.0f32; rows.saturating_mul(hidden_dim)];
    let mut outputs = [host_tensor_view(
        b"output",
        owner.policy.storage_format_for_role(b"output"),
        output.as_mut_ptr().cast(),
        output.len().saturating_mul(std::mem::size_of::<f32>()),
        output.len(),
        &[rows, hidden_dim],
        &[
            hidden_dim.saturating_mul(std::mem::size_of::<f32>()),
            std::mem::size_of::<f32>(),
        ],
        LOKAI_PRIMITIVE_ACCESS_WRITE,
    )];
    let execution_contract = if shared_gate_up_activation_reads {
        br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"q1_0_swiglu_ffn","lifecycle":["fused_gate_up_silu_multiply_shared_activation_reads","down"],"packed_projection_row_tiling":"adaptive_1_2_4","scratch_owner":"module_context"}"#.as_slice()
    } else if fused_gate_up_swiglu {
        br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"q1_0_swiglu_ffn","lifecycle":["fused_gate_up_silu_multiply","down"],"packed_projection_row_tiling":"adaptive_1_2_4","scratch_owner":"module_context"}"#.as_slice()
    } else if adaptive_row_tiling {
        br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"q1_0_swiglu_ffn","lifecycle":["gate_up","silu_multiply","down"],"packed_projection_row_tiling":"adaptive_1_2_4","scratch_owner":"module_context"}"#.as_slice()
    } else {
        br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"q1_0_swiglu_ffn","lifecycle":["gate_up","silu_multiply","down"],"scratch_owner":"module_context"}"#.as_slice()
    };
    let adaptive_row_tiling_context = [
        u32::from(adaptive_row_tiling),
        u32::from(fused_gate_up_swiglu),
        u32::from(shared_gate_up_activation_reads),
    ];
    let adaptive_row_tiling_context_bytes = unsafe {
        std::slice::from_raw_parts(
            adaptive_row_tiling_context.as_ptr().cast::<u8>(),
            if shared_gate_up_activation_reads {
                std::mem::size_of::<[u32; 3]>()
            } else if fused_gate_up_swiglu {
                std::mem::size_of::<[u32; 2]>()
            } else {
                std::mem::size_of::<u32>()
            },
        )
    };
    let backend_context = if adaptive_row_tiling {
        bytes(adaptive_row_tiling_context_bytes)
    } else {
        LokaiBytesV1::empty()
    };
    let request = LokaiPrimitiveExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecuteRequestV1>(),
        primitive_id: bytes(owner.policy.primitive_id.as_bytes()),
        backend_id: bytes(owner.policy.backend_id.as_bytes()),
        inputs: inputs.as_ptr(),
        input_count: inputs.len() as u32,
        outputs: outputs.as_mut_ptr(),
        output_count: outputs.len() as u32,
        execution_flags: LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
        execution_contract: bytes(execution_contract),
        execution_contract_sha256: sha256_bytes(execution_contract),
        backend_context,
        reserved: [0; 8],
    };
    validate_primitive_request(&request, &owner.policy)?;
    let execute = owner
        .module
        .execute_primitive
        .ok_or(LoaderError::InvalidModuleContract)?;
    let release = owner
        .module
        .release_result
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut result = LokaiPrimitiveExecutionResultV1::empty();
    let status = unsafe { execute(handle, &request, &mut result) };
    let provider_result = (|| {
        if status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::PrimitiveExecuteFailed(status));
        }
        if !result.is_well_formed() || result.status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::InvalidPrimitiveResult);
        }
        let receipt =
            unsafe { copy_bytes(result.receipt.ptr, result.receipt.len, MAX_RECEIPT_BYTES) }
                .map_err(|_| LoaderError::InvalidPrimitiveResult)?;
        if digest_claimed(&result.receipt_sha256) && sha256_bytes(&receipt) != result.receipt_sha256
        {
            return Err(LoaderError::PrimitiveResultHashMismatch("receipt"));
        }
        Ok(OwnedPrimitiveExecutionResult {
            status: result.status,
            receipt,
            output_bytes_sha256: result.output_bytes_sha256,
            receipt_sha256: result.receipt_sha256,
            module_elapsed_ns: result.module_elapsed_ns,
        })
    })();
    unsafe { release(handle, &mut result) };
    let provider_result = provider_result?;
    let output_digest = sha256_f32_digest(&output);
    if provider_result.output_bytes_sha256 != output_digest {
        return Err(LoaderError::PrimitiveResultHashMismatch("output"));
    }
    Ok(HostQ1SwiGluFfnIslandResult {
        output,
        output_sha256: Some(hex_sha256(&output_digest)),
        selected_path: "external_q1_swiglu_ffn_primitive_provider".into(),
        provider_receipt: provider_result.receipt,
        module_elapsed_ns: provider_result.module_elapsed_ns,
    })
}

fn execute_host_qwen35_q1_linear_prefill_body_with_handle(
    owner: &LoadedPrimitiveModule,
    handle: LokaiPrimitiveContextHandleV1,
    sources: HostQwen35LinearBodySources<'_>,
    geometry: Qwen35LinearBodyGeometry,
    input: &[f32],
    rows: usize,
) -> Result<HostQwen35LinearBodyIslandResult, LoaderError> {
    const Q1_BLOCK_VALUES: usize = 128;
    const Q1_BLOCK_BYTES: usize = 18;
    let key_dim = geometry
        .num_k_heads
        .checked_mul(geometry.head_k_dim)
        .ok_or(LoaderError::InvalidQ1LinearShape)?;
    let value_dim = geometry
        .num_v_heads
        .checked_mul(geometry.head_v_dim)
        .ok_or(LoaderError::InvalidQ1LinearShape)?;
    let qkv_dim = key_dim
        .checked_mul(2)
        .and_then(|value| value.checked_add(value_dim))
        .ok_or(LoaderError::InvalidQ1LinearShape)?;
    if rows == 0
        || geometry.hidden_dim == 0
        || geometry.num_k_heads == 0
        || geometry.num_v_heads == 0
        || geometry.head_k_dim == 0
        || geometry.head_v_dim == 0
        || geometry.conv_kernel < 2
        || !geometry.epsilon.is_finite()
        || geometry.epsilon <= 0.0
        || geometry.hidden_dim % Q1_BLOCK_VALUES != 0
        || value_dim % Q1_BLOCK_VALUES != 0
        || input.len()
            != rows
                .checked_mul(geometry.hidden_dim)
                .ok_or(LoaderError::InvalidQ1LinearShape)?
    {
        return Err(LoaderError::InvalidQ1LinearShape);
    }
    let packed_bytes = |input_dim: usize, output_dim: usize| {
        input_dim
            .checked_div(Q1_BLOCK_VALUES)
            .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
            .and_then(|row_bytes| row_bytes.checked_mul(output_dim))
            .ok_or(LoaderError::InvalidQ1LinearShape)
    };
    let q1_specs = [
        (sources.qkv, qkv_dim, geometry.hidden_dim),
        (sources.gate, value_dim, geometry.hidden_dim),
        (sources.alpha, geometry.num_v_heads, geometry.hidden_dim),
        (sources.beta, geometry.num_v_heads, geometry.hidden_dim),
        (sources.output, geometry.hidden_dim, value_dim),
    ];
    for (payload, output_dim, input_dim) in q1_specs {
        if payload.len() != packed_bytes(input_dim, output_dim)? {
            return Err(LoaderError::InvalidQ1LinearShape);
        }
    }
    if sources.conv.len() != geometry.conv_kernel.saturating_mul(qkv_dim)
        || sources.ssm_a.len() != geometry.num_v_heads
        || sources.dt_bias.len() != geometry.num_v_heads
        || sources.norm.len() != geometry.head_v_dim
    {
        return Err(LoaderError::InvalidQ1LinearShape);
    }

    let mut inputs = Vec::with_capacity(10);
    for (payload, output_dim, input_dim) in q1_specs {
        let row_bytes = packed_bytes(input_dim, 1)?;
        inputs.push(host_tensor_view(
            b"weight",
            owner.policy.storage_format_for_role(b"weight"),
            payload.as_ptr() as *mut u8,
            payload.len(),
            output_dim.saturating_mul(input_dim),
            &[output_dim, input_dim],
            &[row_bytes, 0],
            LOKAI_PRIMITIVE_ACCESS_READ,
        ));
    }
    for (values, dims) in [
        (sources.conv, vec![geometry.conv_kernel, qkv_dim]),
        (sources.ssm_a, vec![geometry.num_v_heads]),
        (sources.dt_bias, vec![geometry.num_v_heads]),
        (sources.norm, vec![geometry.head_v_dim]),
    ] {
        let strides = contiguous_f32_strides(&dims);
        inputs.push(host_tensor_view(
            b"static",
            owner.policy.storage_format_for_role(b"static"),
            values.as_ptr() as *mut u8,
            values.len().saturating_mul(std::mem::size_of::<f32>()),
            values.len(),
            &dims,
            &strides,
            LOKAI_PRIMITIVE_ACCESS_READ,
        ));
    }
    inputs.push(host_tensor_view(
        b"input",
        owner.policy.storage_format_for_role(b"input"),
        input.as_ptr() as *mut u8,
        input.len().saturating_mul(std::mem::size_of::<f32>()),
        input.len(),
        &[rows, geometry.hidden_dim],
        &[
            geometry
                .hidden_dim
                .saturating_mul(std::mem::size_of::<f32>()),
            std::mem::size_of::<f32>(),
        ],
        LOKAI_PRIMITIVE_ACCESS_READ,
    ));

    let mut output = vec![0.0f32; rows.saturating_mul(geometry.hidden_dim)];
    let mut conv_tail = vec![0.0f32; (geometry.conv_kernel - 1).saturating_mul(qkv_dim)];
    let mut recurrent_state = vec![
        0.0f32;
        geometry
            .num_v_heads
            .saturating_mul(geometry.head_k_dim)
            .saturating_mul(geometry.head_v_dim)
    ];
    let mut outputs = [
        host_tensor_view(
            b"output",
            owner.policy.storage_format_for_role(b"output"),
            output.as_mut_ptr().cast(),
            output.len().saturating_mul(std::mem::size_of::<f32>()),
            output.len(),
            &[rows, geometry.hidden_dim],
            &[
                geometry
                    .hidden_dim
                    .saturating_mul(std::mem::size_of::<f32>()),
                std::mem::size_of::<f32>(),
            ],
            LOKAI_PRIMITIVE_ACCESS_WRITE,
        ),
        host_tensor_view(
            b"state",
            owner.policy.storage_format_for_role(b"state"),
            conv_tail.as_mut_ptr().cast(),
            conv_tail.len().saturating_mul(std::mem::size_of::<f32>()),
            conv_tail.len(),
            &[geometry.conv_kernel - 1, qkv_dim],
            &[
                qkv_dim.saturating_mul(std::mem::size_of::<f32>()),
                std::mem::size_of::<f32>(),
            ],
            LOKAI_PRIMITIVE_ACCESS_WRITE,
        ),
        host_tensor_view(
            b"state",
            owner.policy.storage_format_for_role(b"state"),
            recurrent_state.as_mut_ptr().cast(),
            recurrent_state
                .len()
                .saturating_mul(std::mem::size_of::<f32>()),
            recurrent_state.len(),
            &[
                geometry.num_v_heads,
                geometry.head_k_dim,
                geometry.head_v_dim,
            ],
            &[
                geometry
                    .head_k_dim
                    .saturating_mul(geometry.head_v_dim)
                    .saturating_mul(4),
                geometry.head_v_dim.saturating_mul(4),
                4,
            ],
            LOKAI_PRIMITIVE_ACCESS_WRITE,
        ),
    ];
    let geometry_words = [
        geometry.hidden_dim as u32,
        geometry.num_k_heads as u32,
        geometry.num_v_heads as u32,
        geometry.head_k_dim as u32,
        geometry.head_v_dim as u32,
        geometry.conv_kernel as u32,
        geometry.epsilon.to_bits(),
    ];
    let geometry_bytes = unsafe {
        std::slice::from_raw_parts(
            geometry_words.as_ptr().cast::<u8>(),
            geometry_words.len() * 4,
        )
    };
    let execution_contract = br#"{"schema":"lokai.primitive_execution_contract.v1","operation":"qwen35_q1_linear_prefill_body","state_handoff":"host_after_single_device_program","scratch_owner":"module_context"}"#;
    let request = LokaiPrimitiveExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveExecuteRequestV1>(),
        primitive_id: bytes(owner.policy.primitive_id.as_bytes()),
        backend_id: bytes(owner.policy.backend_id.as_bytes()),
        inputs: inputs.as_ptr(),
        input_count: inputs.len() as u32,
        outputs: outputs.as_mut_ptr(),
        output_count: outputs.len() as u32,
        execution_flags: LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
        execution_contract: bytes(execution_contract),
        execution_contract_sha256: sha256_bytes(execution_contract),
        backend_context: bytes(geometry_bytes),
        reserved: [0; 8],
    };
    validate_primitive_request(&request, &owner.policy)?;
    let execute = owner
        .module
        .execute_primitive
        .ok_or(LoaderError::InvalidModuleContract)?;
    let release = owner
        .module
        .release_result
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut result = LokaiPrimitiveExecutionResultV1::empty();
    let status = unsafe { execute(handle, &request, &mut result) };
    let provider_result = (|| {
        if status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::PrimitiveExecuteFailed(status));
        }
        if !result.is_well_formed() || result.status != LOKAI_RUNTIME_STATUS_OK {
            return Err(LoaderError::InvalidPrimitiveResult);
        }
        let receipt =
            unsafe { copy_bytes(result.receipt.ptr, result.receipt.len, MAX_RECEIPT_BYTES) }
                .map_err(|_| LoaderError::InvalidPrimitiveResult)?;
        if digest_claimed(&result.receipt_sha256) && sha256_bytes(&receipt) != result.receipt_sha256
        {
            return Err(LoaderError::PrimitiveResultHashMismatch("receipt"));
        }
        Ok(OwnedPrimitiveExecutionResult {
            status: result.status,
            receipt,
            output_bytes_sha256: result.output_bytes_sha256,
            receipt_sha256: result.receipt_sha256,
            module_elapsed_ns: result.module_elapsed_ns,
        })
    })();
    unsafe { release(handle, &mut result) };
    let provider_result = provider_result?;
    let output_digest = sha256_f32_digest(&output);
    if provider_result.output_bytes_sha256 != output_digest {
        return Err(LoaderError::PrimitiveResultHashMismatch("output"));
    }
    Ok(HostQwen35LinearBodyIslandResult {
        output,
        conv_tail,
        recurrent_state,
        output_sha256: Some(hex_sha256(&output_digest)),
        selected_path: "external_qwen35_q1_linear_prefill_body_provider".into(),
        provider_receipt: provider_result.receipt,
        module_elapsed_ns: provider_result.module_elapsed_ns,
    })
}

fn contiguous_f32_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![0usize; dims.len()];
    let mut stride = std::mem::size_of::<f32>();
    for index in (0..dims.len()).rev() {
        strides[index] = stride;
        stride = stride.saturating_mul(dims[index]);
    }
    strides
}

impl Drop for PrimitiveContext<'_> {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        if let Some(destroy) = self.owner.module.destroy_context {
            unsafe { destroy(self.handle) };
        }
        self.handle = ptr::null_mut();
    }
}

pub fn load_runtime_module(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<LoadedRuntimeModule, LoaderError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if !valid_sha256(&expected) {
        return Err(LoaderError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_file() {
        return Err(LoaderError::ArtifactNotFile(artifact_path.to_path_buf()));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(LoaderError::ArtifactSha256Mismatch { expected, actual });
    }

    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| LoaderError::DynamicLoad(error.to_string()))?;
    let module = unsafe {
        let entrypoint = library
            .get::<LokaiRuntimeModuleEntrypointV1>(LOKAI_RUNTIME_MODULE_ENTRYPOINT_V1)
            .map_err(|error| LoaderError::EntrypointMissing(error.to_string()))?;
        let pointer = entrypoint(LOKAI_RUNTIME_ABI_VERSION_V1);
        if pointer.is_null() {
            return Err(LoaderError::EntrypointRejectedAbi);
        }
        *pointer
    };
    if !module.is_well_formed() {
        return Err(LoaderError::InvalidModuleContract);
    }
    if module.module_kind_flags & LOKAI_MODULE_KIND_MODEL_EXECUTOR == 0 {
        return Err(LoaderError::RuntimeModuleKindMissing);
    }
    if !module.has_consistent_assurance_claim() {
        return Err(LoaderError::InconsistentAssuranceClaim);
    }
    let cancel_session = unsafe {
        library
            .get::<LokaiCancelSessionV1>(LOKAI_RUNTIME_CANCEL_SESSION_V1)
            .ok()
            .map(|symbol| *symbol)
    };
    validate_runtime_cancellation_claim(module.module_kind_flags, cancel_session.is_some())?;

    let module_id = unsafe {
        copy_bytes(
            module.module_id.ptr,
            module.module_id.len,
            MAX_MODULE_ID_BYTES,
        )?
    };
    let module_id = String::from_utf8(module_id).map_err(|_| LoaderError::InvalidModuleId)?;
    if module_id.trim().is_empty() {
        return Err(LoaderError::InvalidModuleId);
    }
    let query_manifest = module
        .query_manifest
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut manifest = lokai_runtime_abi::LokaiBytesV1::empty();
    let manifest_status = unsafe { query_manifest(&mut manifest) };
    if manifest_status != LOKAI_RUNTIME_STATUS_OK {
        return Err(LoaderError::ManifestQueryFailed(manifest_status));
    }
    if !manifest.is_well_formed() {
        return Err(LoaderError::InvalidManifestBuffer);
    }
    let manifest = unsafe { copy_bytes(manifest.ptr, manifest.len, MAX_MANIFEST_BYTES)? };
    let inspection = RuntimeModuleInspection {
        artifact_path: artifact_path.to_path_buf(),
        artifact_sha256: actual,
        module_id,
        module_build_sha256: hex_sha256(&module.module_build_sha256),
        module_kind_flags: module.module_kind_flags,
        claims_full_glass_box_capabilities: module.claims_full_glass_box_capabilities(),
        external_opaque_executor: module.is_external_opaque_executor(),
        live_repair_claimed: module.module_kind_flags & LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL != 0,
        cancellation_supported: cancel_session.is_some(),
        manifest,
    };
    Ok(LoadedRuntimeModule {
        module,
        cancel_session,
        inspection,
        _library: ProcessPinnedLibrary::new(library),
    })
}

fn validate_runtime_cancellation_claim(
    module_kind_flags: u64,
    cancellation_supported: bool,
) -> Result<(), LoaderError> {
    if module_kind_flags & LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL != 0 && !cancellation_supported {
        Err(LoaderError::SessionCancellationUnsupported)
    } else {
        Ok(())
    }
}

pub fn load_primitive_module(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
    policy: PrimitiveAdmissionPolicy,
) -> Result<LoadedPrimitiveModule, LoaderError> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if !valid_sha256(&expected) {
        return Err(LoaderError::InvalidExpectedSha256);
    }
    let artifact_path = artifact_path.as_ref();
    if !artifact_path.is_file() {
        return Err(LoaderError::ArtifactNotFile(artifact_path.to_path_buf()));
    }
    let actual = sha256_file(artifact_path)?;
    if actual != expected {
        return Err(LoaderError::ArtifactSha256Mismatch { expected, actual });
    }

    let library = unsafe { Library::new(artifact_path) }
        .map_err(|error| LoaderError::DynamicLoad(error.to_string()))?;
    let module = unsafe {
        let entrypoint = library
            .get::<LokaiPrimitiveModuleEntrypointV1>(LOKAI_PRIMITIVE_MODULE_ENTRYPOINT_V1)
            .map_err(|error| LoaderError::EntrypointMissing(error.to_string()))?;
        let pointer = entrypoint(LOKAI_RUNTIME_ABI_VERSION_V1);
        if pointer.is_null() {
            return Err(LoaderError::EntrypointRejectedAbi);
        }
        *pointer
    };
    if !module.is_well_formed() {
        return Err(LoaderError::InvalidModuleContract);
    }
    if module.module_kind_flags & LOKAI_MODULE_KIND_PRIMITIVE_PROVIDER == 0 {
        return Err(LoaderError::PrimitiveModuleKindMissing);
    }
    let module_id = unsafe {
        copy_bytes(
            module.module_id.ptr,
            module.module_id.len,
            MAX_MODULE_ID_BYTES,
        )?
    };
    let module_id = String::from_utf8(module_id).map_err(|_| LoaderError::InvalidModuleId)?;
    if module_id != policy.module_id {
        return Err(LoaderError::PrimitivePolicyRejected(format!(
            "module_id:{module_id}!={}",
            policy.module_id
        )));
    }
    if policy.memory_domain != LOKAI_PRIMITIVE_MEMORY_HOST {
        return Err(LoaderError::PrimitivePolicyRejected(
            "only_host_memory_is_qualified".into(),
        ));
    }
    let query_manifest = module
        .query_manifest
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut manifest = LokaiBytesV1::empty();
    let manifest_status = unsafe { query_manifest(&mut manifest) };
    if manifest_status != LOKAI_RUNTIME_STATUS_OK {
        return Err(LoaderError::ManifestQueryFailed(manifest_status));
    }
    if !manifest.is_well_formed() {
        return Err(LoaderError::InvalidManifestBuffer);
    }
    let manifest = unsafe { copy_bytes(manifest.ptr, manifest.len, MAX_MANIFEST_BYTES)? };
    let inspection = PrimitiveModuleInspection {
        artifact_path: artifact_path.to_path_buf(),
        artifact_sha256: actual,
        module_id,
        module_build_sha256: hex_sha256(&module.module_build_sha256),
        module_kind_flags: module.module_kind_flags,
        manifest,
    };
    Ok(LoadedPrimitiveModule {
        module,
        inspection,
        policy,
        _library: ProcessPinnedLibrary::new(library),
    })
}

pub fn load_owned_primitive_context(
    artifact_path: impl AsRef<Path>,
    expected_sha256: &str,
    policy: PrimitiveAdmissionPolicy,
    request: &LokaiSessionOpenV1,
) -> Result<OwnedPrimitiveContext, LoaderError> {
    if !request.is_well_formed() {
        return Err(LoaderError::InvalidSessionRequest);
    }
    let owner = load_primitive_module(artifact_path, expected_sha256, policy)?;
    let create = owner
        .module
        .create_context
        .ok_or(LoaderError::InvalidModuleContract)?;
    let mut handle: LokaiPrimitiveContextHandleV1 = ptr::null_mut();
    let status = unsafe { create(request, &mut handle) };
    if status != LOKAI_RUNTIME_STATUS_OK {
        return Err(LoaderError::PrimitiveContextCreateFailed(status));
    }
    if handle.is_null() {
        return Err(LoaderError::NullPrimitiveContext);
    }
    Ok(OwnedPrimitiveContext { owner, handle })
}

pub fn execute_host_f32_linear_island(
    provider: Option<&mut PrimitiveContext<'_>>,
    weights: &[f32],
    rows: usize,
    cols: usize,
    input: &[f32],
    fallback_mode: PrimitiveFallbackMode,
) -> Result<HostF32LinearIslandResult, LoaderError> {
    validate_f32_linear_shape(weights, rows, cols, input)?;
    if let Some(provider) = provider {
        match provider.execute_host_f32_linear(weights, rows, cols, input) {
            Ok(result) => return Ok(result),
            Err(error) if fallback_mode == PrimitiveFallbackMode::AllowBuiltin => {
                let output = builtin_host_f32_linear(weights, rows, cols, input)?;
                return Ok(HostF32LinearIslandResult {
                    output_sha256: sha256_f32(&output),
                    output,
                    selected_path: "builtin_fallback".into(),
                    fallback_reason: Some(error.to_string()),
                    provider_receipt: Vec::new(),
                });
            }
            Err(error) => return Err(error),
        }
    }
    if fallback_mode == PrimitiveFallbackMode::Strict {
        return Err(LoaderError::PrimitiveProviderRequired);
    }
    let output = builtin_host_f32_linear(weights, rows, cols, input)?;
    Ok(HostF32LinearIslandResult {
        output_sha256: sha256_f32(&output),
        output,
        selected_path: "builtin_fallback".into(),
        fallback_reason: Some("provider_unavailable".into()),
        provider_receipt: Vec::new(),
    })
}

pub fn builtin_host_f32_linear(
    weights: &[f32],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, LoaderError> {
    validate_f32_linear_shape(weights, rows, cols, input)?;
    let mut output = vec![0.0f32; rows];
    for row in 0..rows {
        let mut sum = 0.0f32;
        for column in 0..cols {
            sum += weights[row * cols + column] * input[column];
        }
        output[row] = sum;
    }
    Ok(output)
}

/// Admit the public, host-staged, single-projection F32 plan against a bounded
/// host-issued device lease. The plan carries no raw backend handles.
pub fn admit_reference_f32_linear_plan(
    backend_id: &str,
    rows: usize,
    cols: usize,
    binding: &ReferenceF32LinearPlanBinding,
) -> Result<ReferenceF32LinearPlanAdmission, LoaderError> {
    if backend_id.is_empty() || rows == 0 || cols == 0 {
        return Err(LoaderError::ExecutionPlanRejected(
            "projection_shape".into(),
        ));
    }
    let rows_u64 = u64::try_from(rows)
        .map_err(|_| LoaderError::ExecutionPlanRejected("projection_shape".into()))?;
    let cols_u64 = u64::try_from(cols)
        .map_err(|_| LoaderError::ExecutionPlanRejected("projection_shape".into()))?;
    let source_elements = rows_u64
        .checked_mul(cols_u64)
        .ok_or_else(|| LoaderError::ExecutionPlanRejected("source_budget".into()))?;
    let source_bytes = source_elements
        .checked_mul(4)
        .ok_or_else(|| LoaderError::ExecutionPlanRejected("source_budget".into()))?;
    let input_bytes = cols_u64
        .checked_mul(4)
        .ok_or_else(|| LoaderError::ExecutionPlanRejected("activation_budget".into()))?;
    let output_bytes = rows_u64
        .checked_mul(4)
        .ok_or_else(|| LoaderError::ExecutionPlanRejected("activation_budget".into()))?;
    let activation_bytes = input_bytes
        .checked_add(output_bytes)
        .ok_or_else(|| LoaderError::ExecutionPlanRejected("activation_budget".into()))?;

    let expected_model_config =
        sha256_bytes(format!("lokai-reference-f32-linear-config:{rows}x{cols}").as_bytes());
    let expected_tensor_map =
        sha256_bytes(format!("lokai-reference-f32-linear-tensor-map:{rows}x{cols}").as_bytes());
    let expected_execution_contract = sha256_bytes(
        format!("lokai-reference-{backend_id}-f32-linear-host-staged:{rows}x{cols}").as_bytes(),
    );
    let expected_source_identity = sha256_bytes(
        format!("lokai-reference-{backend_id}-f32-linear-weight:{rows}x{cols}").as_bytes(),
    );
    if binding.model_config_sha256 != expected_model_config {
        return Err(LoaderError::ExecutionPlanRejected(
            "model_config_identity".into(),
        ));
    }
    if binding.tensor_map_sha256 != expected_tensor_map {
        return Err(LoaderError::ExecutionPlanRejected(
            "tensor_map_identity".into(),
        ));
    }
    if binding.execution_contract_sha256 != expected_execution_contract {
        return Err(LoaderError::ExecutionPlanRejected(
            "execution_contract_identity".into(),
        ));
    }
    if binding.source_identity_sha256 != expected_source_identity {
        return Err(LoaderError::ExecutionPlanRejected("source_identity".into()));
    }

    let f32_contract = b"lokai.numeric.f32.v1";
    let buffers = [
        LokaiExecutionPlanBufferV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanBufferV1>(),
            buffer_id: 1,
            role: bytes(b"hidden.input"),
            storage_format: bytes(b"f32"),
            numeric_contract_id: bytes(f32_contract),
            byte_len: input_bytes,
            element_count: cols_u64,
            rank: 2,
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            access_flags: LOKAI_PRIMITIVE_ACCESS_READ,
            device_ordinal: 0,
            lifecycle_flags: LOKAI_PLAN_BUFFER_CLASS_ACTIVATION
                | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED
                | LOKAI_PLAN_BUFFER_EXTERNAL_INPUT,
            first_epoch: 0,
            last_epoch: 0,
            dims: [1, cols_u64, 0, 0],
            strides_bytes: [input_bytes, 4, 0, 0],
            source_identity_sha256: [0; 32],
            reserved: [0; 4],
        },
        LokaiExecutionPlanBufferV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanBufferV1>(),
            buffer_id: 2,
            role: bytes(b"projection.weight"),
            storage_format: bytes(b"f32"),
            numeric_contract_id: bytes(f32_contract),
            byte_len: source_bytes,
            element_count: source_elements,
            rank: 2,
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            access_flags: LOKAI_PRIMITIVE_ACCESS_READ,
            device_ordinal: 0,
            lifecycle_flags: LOKAI_PLAN_BUFFER_CLASS_SOURCE
                | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED
                | LOKAI_PLAN_BUFFER_PERSISTENT,
            first_epoch: 0,
            last_epoch: 0,
            dims: [rows_u64, cols_u64, 0, 0],
            strides_bytes: [input_bytes, 4, 0, 0],
            source_identity_sha256: binding.source_identity_sha256,
            reserved: [0; 4],
        },
        LokaiExecutionPlanBufferV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanBufferV1>(),
            buffer_id: 3,
            role: bytes(b"projection.output"),
            storage_format: bytes(b"f32"),
            numeric_contract_id: bytes(f32_contract),
            byte_len: output_bytes,
            element_count: rows_u64,
            rank: 2,
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            access_flags: LOKAI_PRIMITIVE_ACCESS_WRITE,
            device_ordinal: 0,
            lifecycle_flags: LOKAI_PLAN_BUFFER_CLASS_OUTPUT | LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED,
            first_epoch: 1,
            last_epoch: 1,
            dims: [1, rows_u64, 0, 0],
            strides_bytes: [output_bytes, 4, 0, 0],
            source_identity_sha256: [0; 32],
            reserved: [0; 4],
        },
    ];
    let input_ids = [1u64, 2u64];
    let output_ids = [3u64];
    let backend_bytes = backend_id.as_bytes();
    let node = LokaiExecutionPlanNodeV1 {
        header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanNodeV1>(),
        node_id: 10,
        primitive_id: bytes(b"lokai.f32.linear.v1"),
        semantic_role: bytes(b"projection.linear"),
        backend_id: bytes(backend_bytes),
        input_buffer_ids: input_ids.as_ptr(),
        input_count: input_ids.len() as u32,
        output_buffer_ids: output_ids.as_ptr(),
        output_count: output_ids.len() as u32,
        dependency_node_ids: ptr::null(),
        dependency_count: 0,
        node_flags: LOKAI_PLAN_NODE_DETERMINISTIC | LOKAI_PLAN_NODE_EMIT_EXACT_RECEIPT,
        scratch_bytes: 0,
        wait_epoch: 0,
        signal_epoch: 1,
        reserved: [0; 4],
    };
    let plan_id = format!("lokai.reference.{backend_id}.f32.linear.v1");
    let architecture_id = "lokai.reference.f32.linear.v1";
    let plan = LokaiModelExecutionPlanV1 {
        header: LokaiAbiHeaderV1::new::<LokaiModelExecutionPlanV1>(),
        plan_id: bytes(plan_id.as_bytes()),
        architecture_id: bytes(architecture_id.as_bytes()),
        backend_id: bytes(backend_bytes),
        plan_sha256: binding.declared_plan_sha256,
        model_config_sha256: binding.model_config_sha256,
        tensor_map_sha256: binding.tensor_map_sha256,
        execution_contract_sha256: binding.execution_contract_sha256,
        buffers: buffers.as_ptr(),
        buffer_count: buffers.len() as u32,
        nodes: &node,
        node_count: 1,
        max_inflight_nodes: 1,
        device_ordinal: 0,
        scratch_budget_bytes: 0,
        source_budget_bytes: source_bytes,
        activation_budget_bytes: activation_bytes,
        state_budget_bytes: 0,
        execution_flags: 0,
        reserved: [0; 8],
    };
    let lease_id = sha256_bytes(
        format!(
            "lokai-device-lease:{backend_id}:0:{}",
            hex_sha256(&binding.declared_plan_sha256)
        )
        .as_bytes(),
    );
    let lease = LokaiBorrowedDeviceLeaseV1 {
        header: LokaiAbiHeaderV1::new::<LokaiBorrowedDeviceLeaseV1>(),
        lease_id,
        backend_id: bytes(backend_bytes),
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        device_ordinal: 0,
        capability_flags: LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE
            | LOKAI_DEVICE_LEASE_SUBMIT_TRANSFER
            | LOKAI_DEVICE_LEASE_WAIT_EPOCH
            | LOKAI_DEVICE_LEASE_SIGNAL_EPOCH,
        lease_epoch: 0,
        expires_after_epoch: 1,
        max_scratch_bytes: 0,
        max_inflight_nodes: 1,
        reserved_u32: 0,
        reserved: [0; 4],
    };
    let policy = ModelExecutionPlanPolicy {
        plan_id,
        architecture_id: architecture_id.into(),
        backend_id: backend_id.into(),
        plan_sha256: binding.approved_plan_sha256,
        model_config_sha256: binding.model_config_sha256,
        tensor_map_sha256: binding.tensor_map_sha256,
        execution_contract_sha256: binding.execution_contract_sha256,
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        device_ordinal: 0,
        maximum_source_bytes: source_bytes,
        maximum_activation_bytes: activation_bytes,
        maximum_state_bytes: 0,
        maximum_scratch_bytes: 0,
        maximum_inflight_nodes: 1,
    };
    let receipt = unsafe { validate_model_execution_plan(&plan, &lease, &policy) }?;
    Ok(ReferenceF32LinearPlanAdmission { receipt, lease_id })
}

/// Independently validates an execution plan against protected-host policy.
///
/// # Safety
///
/// Every non-null pointer reachable from `plan` and `lease` must remain valid,
/// aligned, and immutable for the duration of this call. Counts must describe
/// initialized arrays of their declared ABI element type. The validator checks
/// all declared bounds before consuming those arrays, but it cannot establish
/// foreign allocation provenance from a raw pointer.
pub unsafe fn validate_model_execution_plan(
    plan: &LokaiModelExecutionPlanV1,
    lease: &LokaiBorrowedDeviceLeaseV1,
    policy: &ModelExecutionPlanPolicy,
) -> Result<ModelExecutionPlanAdmissionReceipt, LoaderError> {
    if !plan.is_well_formed() {
        return Err(LoaderError::ExecutionPlanRejected("plan_contract".into()));
    }
    if !lease.is_well_formed() {
        return Err(LoaderError::ExecutionPlanRejected(
            "device_lease_contract".into(),
        ));
    }
    let plan_id = unsafe { copy_plan_identifier(plan.plan_id) }?;
    let architecture_id = unsafe { copy_plan_identifier(plan.architecture_id) }?;
    let backend_id = unsafe { copy_plan_identifier(plan.backend_id) }?;
    let lease_backend_id = unsafe { copy_plan_identifier(lease.backend_id) }?;
    if plan_id != policy.plan_id.as_bytes() {
        return Err(LoaderError::ExecutionPlanRejected("plan_id".into()));
    }
    if architecture_id != policy.architecture_id.as_bytes() {
        return Err(LoaderError::ExecutionPlanRejected("architecture_id".into()));
    }
    if backend_id != policy.backend_id.as_bytes() || lease_backend_id != backend_id {
        return Err(LoaderError::ExecutionPlanRejected("backend_id".into()));
    }
    if plan.plan_sha256 != policy.plan_sha256
        || plan.model_config_sha256 != policy.model_config_sha256
        || plan.tensor_map_sha256 != policy.tensor_map_sha256
        || plan.execution_contract_sha256 != policy.execution_contract_sha256
    {
        return Err(LoaderError::ExecutionPlanRejected("identity_hash".into()));
    }
    if plan.device_ordinal != policy.device_ordinal
        || lease.device_ordinal != policy.device_ordinal
        || lease.memory_domain != policy.memory_domain
    {
        return Err(LoaderError::ExecutionPlanRejected("device_identity".into()));
    }
    let required_lease_caps = LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE
        | LOKAI_DEVICE_LEASE_WAIT_EPOCH
        | LOKAI_DEVICE_LEASE_SIGNAL_EPOCH;
    if lease.capability_flags & required_lease_caps != required_lease_caps {
        return Err(LoaderError::ExecutionPlanRejected(
            "device_lease_capabilities".into(),
        ));
    }
    if policy.memory_domain != LOKAI_PRIMITIVE_MEMORY_HOST
        && lease.capability_flags & LOKAI_DEVICE_LEASE_SUBMIT_TRANSFER == 0
    {
        return Err(LoaderError::ExecutionPlanRejected(
            "device_transfer_capability".into(),
        ));
    }
    if plan.max_inflight_nodes > policy.maximum_inflight_nodes
        || plan.max_inflight_nodes > lease.max_inflight_nodes
        || plan.source_budget_bytes > policy.maximum_source_bytes
        || plan.activation_budget_bytes > policy.maximum_activation_bytes
        || plan.state_budget_bytes > policy.maximum_state_bytes
        || plan.scratch_budget_bytes > policy.maximum_scratch_bytes
        || plan.scratch_budget_bytes > lease.max_scratch_bytes
    {
        return Err(LoaderError::ExecutionPlanRejected("declared_budget".into()));
    }

    let buffers = unsafe { checked_plan_slice(plan.buffers, plan.buffer_count, "buffers") }?;
    let nodes = unsafe { checked_plan_slice(plan.nodes, plan.node_count, "nodes") }?;
    let mut buffer_by_id = HashMap::with_capacity(buffers.len());
    let mut source_bytes = 0u64;
    let mut activation_and_output_bytes = 0u64;
    let mut state_bytes = 0u64;
    let mut scratch_buffer_bytes = 0u64;
    for buffer in buffers {
        if !buffer.is_well_formed()
            || buffer.memory_domain != policy.memory_domain
            || buffer.device_ordinal != policy.device_ordinal
        {
            return Err(LoaderError::ExecutionPlanRejected("buffer_contract".into()));
        }
        if buffer_by_id.insert(buffer.buffer_id, buffer).is_some() {
            return Err(LoaderError::ExecutionPlanRejected(
                "duplicate_buffer_id".into(),
            ));
        }
        if buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_SOURCE != 0 {
            source_bytes = checked_plan_add(source_bytes, buffer.byte_len, "source_bytes")?;
        } else if buffer.lifecycle_flags
            & (LOKAI_PLAN_BUFFER_CLASS_ACTIVATION | LOKAI_PLAN_BUFFER_CLASS_OUTPUT)
            != 0
        {
            activation_and_output_bytes = checked_plan_add(
                activation_and_output_bytes,
                buffer.byte_len,
                "activation_bytes",
            )?;
        } else if buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_STATE != 0 {
            state_bytes = checked_plan_add(state_bytes, buffer.byte_len, "state_bytes")?;
        } else if buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_SCRATCH != 0 {
            scratch_buffer_bytes =
                checked_plan_add(scratch_buffer_bytes, buffer.byte_len, "scratch_bytes")?;
        }
    }
    if source_bytes > plan.source_budget_bytes
        || activation_and_output_bytes > plan.activation_budget_bytes
        || state_bytes > plan.state_budget_bytes
    {
        return Err(LoaderError::ExecutionPlanRejected("observed_budget".into()));
    }

    let mut node_by_id = HashMap::with_capacity(nodes.len());
    let mut writers: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut maximum_node_scratch = 0u64;
    let mut maximum_signal_epoch = 0u64;
    for node in nodes {
        if !node.is_well_formed() {
            return Err(LoaderError::ExecutionPlanRejected("node_contract".into()));
        }
        if node_by_id.insert(node.node_id, node).is_some() {
            return Err(LoaderError::ExecutionPlanRejected(
                "duplicate_node_id".into(),
            ));
        }
        if unsafe { copy_plan_identifier(node.backend_id) }? != backend_id {
            return Err(LoaderError::ExecutionPlanRejected("node_backend".into()));
        }
        if node.wait_epoch < lease.lease_epoch || node.signal_epoch > lease.expires_after_epoch {
            return Err(LoaderError::ExecutionPlanRejected(
                "node_outside_device_lease".into(),
            ));
        }
        maximum_node_scratch = maximum_node_scratch.max(node.scratch_bytes);
        maximum_signal_epoch = maximum_signal_epoch.max(node.signal_epoch);
        let input_ids =
            unsafe { checked_plan_slice(node.input_buffer_ids, node.input_count, "node_inputs") }?;
        if input_ids.iter().collect::<HashSet<_>>().len() != input_ids.len() {
            return Err(LoaderError::ExecutionPlanRejected(
                "duplicate_node_input".into(),
            ));
        }
        for buffer_id in input_ids {
            let buffer = buffer_by_id
                .get(buffer_id)
                .ok_or_else(|| LoaderError::ExecutionPlanRejected("input_buffer_missing".into()))?;
            if buffer.access_flags & LOKAI_PRIMITIVE_ACCESS_READ == 0
                || node.wait_epoch < buffer.first_epoch
                || node.wait_epoch > buffer.last_epoch
            {
                return Err(LoaderError::ExecutionPlanRejected(
                    "input_access_or_lifetime".into(),
                ));
            }
        }
        let output_ids = unsafe {
            checked_plan_slice(node.output_buffer_ids, node.output_count, "node_outputs")
        }?;
        if output_ids.iter().collect::<HashSet<_>>().len() != output_ids.len() {
            return Err(LoaderError::ExecutionPlanRejected(
                "duplicate_node_output".into(),
            ));
        }
        if node.node_flags & LOKAI_PLAN_NODE_ALLOW_IN_PLACE == 0
            && output_ids
                .iter()
                .any(|buffer_id| input_ids.contains(buffer_id))
        {
            return Err(LoaderError::ExecutionPlanRejected(
                "in_place_not_declared".into(),
            ));
        }
        for buffer_id in output_ids {
            let buffer = buffer_by_id.get(buffer_id).ok_or_else(|| {
                LoaderError::ExecutionPlanRejected("output_buffer_missing".into())
            })?;
            if buffer.access_flags & LOKAI_PRIMITIVE_ACCESS_WRITE == 0
                || buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_SOURCE != 0
                || node.signal_epoch < buffer.first_epoch
                || node.signal_epoch > buffer.last_epoch
            {
                return Err(LoaderError::ExecutionPlanRejected(
                    "output_access_or_lifetime".into(),
                ));
            }
            writers.entry(*buffer_id).or_default().push(node.node_id);
        }
    }
    let scratch_required_bytes = maximum_node_scratch
        .checked_mul(plan.max_inflight_nodes as u64)
        .and_then(|value| value.checked_add(scratch_buffer_bytes))
        .ok_or_else(|| LoaderError::ExecutionPlanRejected("scratch_overflow".into()))?;
    if scratch_required_bytes > plan.scratch_budget_bytes {
        return Err(LoaderError::ExecutionPlanRejected("scratch_budget".into()));
    }
    for buffer in buffers {
        let writer_count = writers.get(&buffer.buffer_id).map_or(0, Vec::len);
        if writer_count > 1 && buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_MUTABLE_STATE == 0 {
            return Err(LoaderError::ExecutionPlanRejected(
                "multiple_writers".into(),
            ));
        }
        if writer_count == 0
            && buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_SOURCE == 0
            && buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_EXTERNAL_INPUT == 0
        {
            return Err(LoaderError::ExecutionPlanRejected("writer_missing".into()));
        }
    }

    let mut indegree: HashMap<u64, usize> =
        nodes.iter().map(|node| (node.node_id, 0usize)).collect();
    let mut dependents: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut dependencies_by_node: HashMap<u64, Vec<u64>> = HashMap::new();
    for node in nodes {
        let dependencies = unsafe {
            checked_plan_slice(
                node.dependency_node_ids,
                node.dependency_count,
                "node_dependencies",
            )
        }?;
        let mut unique_dependencies = HashSet::with_capacity(dependencies.len());
        for dependency_id in dependencies {
            if *dependency_id == node.node_id || !unique_dependencies.insert(*dependency_id) {
                return Err(LoaderError::ExecutionPlanRejected(
                    "invalid_dependency".into(),
                ));
            }
            let dependency = node_by_id
                .get(dependency_id)
                .ok_or_else(|| LoaderError::ExecutionPlanRejected("dependency_missing".into()))?;
            if dependency.signal_epoch > node.wait_epoch {
                return Err(LoaderError::ExecutionPlanRejected(
                    "dependency_epoch".into(),
                ));
            }
            *indegree.get_mut(&node.node_id).expect("node was indexed") += 1;
            dependents
                .entry(*dependency_id)
                .or_default()
                .push(node.node_id);
        }
        dependencies_by_node.insert(node.node_id, dependencies.to_vec());
    }
    let mut ready: VecDeque<u64> = indegree
        .iter()
        .filter_map(|(node_id, degree)| (*degree == 0).then_some(*node_id))
        .collect();
    let mut visited = 0usize;
    while let Some(node_id) = ready.pop_front() {
        visited += 1;
        if let Some(children) = dependents.get(&node_id) {
            for child in children {
                let degree = indegree.get_mut(child).expect("dependent was indexed");
                *degree -= 1;
                if *degree == 0 {
                    ready.push_back(*child);
                }
            }
        }
    }
    if visited != nodes.len() {
        return Err(LoaderError::ExecutionPlanRejected(
            "dependency_cycle".into(),
        ));
    }
    for node in nodes {
        let mut ancestors = HashSet::new();
        let mut pending = dependencies_by_node
            .get(&node.node_id)
            .cloned()
            .unwrap_or_default();
        while let Some(dependency_id) = pending.pop() {
            if !ancestors.insert(dependency_id) {
                continue;
            }
            if let Some(parents) = dependencies_by_node.get(&dependency_id) {
                pending.extend(parents.iter().copied());
            }
        }
        let input_ids =
            unsafe { checked_plan_slice(node.input_buffer_ids, node.input_count, "node_inputs") }?;
        for buffer_id in input_ids {
            let buffer = buffer_by_id
                .get(buffer_id)
                .expect("input existence was validated");
            if buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_SOURCE != 0
                || buffer.lifecycle_flags & LOKAI_PLAN_BUFFER_EXTERNAL_INPUT != 0
            {
                continue;
            }
            let ordered_writer = writers.get(buffer_id).is_some_and(|writer_ids| {
                writer_ids.iter().any(|writer_id| {
                    ancestors.contains(writer_id)
                        && node_by_id
                            .get(writer_id)
                            .is_some_and(|writer| writer.signal_epoch <= node.wait_epoch)
                })
            });
            if !ordered_writer {
                return Err(LoaderError::ExecutionPlanRejected(
                    "input_writer_unordered".into(),
                ));
            }
        }
    }
    if maximum_signal_epoch > lease.expires_after_epoch {
        return Err(LoaderError::ExecutionPlanRejected(
            "device_lease_expired".into(),
        ));
    }

    Ok(ModelExecutionPlanAdmissionReceipt {
        plan_sha256: plan.plan_sha256,
        buffer_count: plan.buffer_count,
        node_count: plan.node_count,
        source_bytes,
        activation_and_output_bytes,
        state_bytes,
        scratch_required_bytes,
        maximum_signal_epoch,
    })
}

unsafe fn copy_plan_identifier(value: LokaiBytesV1) -> Result<Vec<u8>, LoaderError> {
    unsafe { copy_bytes(value.ptr, value.len, MAX_MODULE_ID_BYTES) }
        .map_err(|_| LoaderError::ExecutionPlanRejected("identifier".into()))
}

fn checked_plan_add(left: u64, right: u64, label: &str) -> Result<u64, LoaderError> {
    left.checked_add(right)
        .ok_or_else(|| LoaderError::ExecutionPlanRejected(format!("{label}_overflow")))
}

unsafe fn checked_plan_slice<'a, T>(
    pointer: *const T,
    count: u32,
    field: &str,
) -> Result<&'a [T], LoaderError> {
    if count == 0 {
        return Ok(&[]);
    }
    if pointer.is_null() {
        return Err(LoaderError::ExecutionPlanRejected(format!(
            "{field}_pointer"
        )));
    }
    let count = usize::try_from(count)
        .map_err(|_| LoaderError::ExecutionPlanRejected(format!("{field}_count")))?;
    let byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| LoaderError::ExecutionPlanRejected(format!("{field}_size")))?;
    if byte_len > isize::MAX as usize {
        return Err(LoaderError::ExecutionPlanRejected(format!("{field}_size")));
    }
    Ok(unsafe { slice::from_raw_parts(pointer, count) })
}

fn validate_primitive_request(
    request: &LokaiPrimitiveExecuteRequestV1,
    policy: &PrimitiveAdmissionPolicy,
) -> Result<(), LoaderError> {
    if !request.is_well_formed() {
        return Err(LoaderError::InvalidPrimitiveRequest);
    }
    let primitive_id = unsafe {
        copy_bytes(
            request.primitive_id.ptr,
            request.primitive_id.len,
            MAX_MODULE_ID_BYTES,
        )
    }
    .map_err(|_| LoaderError::InvalidPrimitiveRequest)?;
    let backend_id = unsafe {
        copy_bytes(
            request.backend_id.ptr,
            request.backend_id.len,
            MAX_MODULE_ID_BYTES,
        )
    }
    .map_err(|_| LoaderError::InvalidPrimitiveRequest)?;
    if primitive_id != policy.primitive_id.as_bytes() {
        return Err(LoaderError::PrimitivePolicyRejected("primitive_id".into()));
    }
    if backend_id != policy.backend_id.as_bytes() {
        return Err(LoaderError::PrimitivePolicyRejected("backend_id".into()));
    }
    let contract = unsafe {
        copy_bytes(
            request.execution_contract.ptr,
            request.execution_contract.len,
            MAX_EXECUTION_CONTRACT_BYTES,
        )
    }
    .map_err(|_| LoaderError::InvalidPrimitiveRequest)?;
    if sha256_bytes(&contract) != request.execution_contract_sha256 {
        return Err(LoaderError::ExecutionContractSha256Mismatch);
    }
    let inputs = unsafe { slice::from_raw_parts(request.inputs, request.input_count as usize) };
    let outputs = unsafe { slice::from_raw_parts(request.outputs, request.output_count as usize) };
    for view in inputs {
        validate_tensor_view(view, policy, LOKAI_PRIMITIVE_ACCESS_READ)?;
    }
    for view in outputs {
        validate_tensor_view(view, policy, LOKAI_PRIMITIVE_ACCESS_WRITE)?;
    }
    Ok(())
}

fn validate_tensor_view(
    view: &LokaiPrimitiveTensorViewV1,
    policy: &PrimitiveAdmissionPolicy,
    required_access: u32,
) -> Result<(), LoaderError> {
    if !view.is_well_formed()
        || view.memory_domain != policy.memory_domain
        || view.access_flags & required_access == 0
    {
        return Err(LoaderError::PrimitivePolicyRejected(
            "tensor_memory_or_access".into(),
        ));
    }
    let role = unsafe { copy_bytes(view.role.ptr, view.role.len, MAX_MODULE_ID_BYTES) }
        .map_err(|_| LoaderError::InvalidPrimitiveRequest)?;
    let storage = unsafe {
        copy_bytes(
            view.storage_format.ptr,
            view.storage_format.len,
            MAX_MODULE_ID_BYTES,
        )
    }
    .map_err(|_| LoaderError::InvalidPrimitiveRequest)?;
    if storage != policy.storage_format_for_role(&role) {
        return Err(LoaderError::PrimitivePolicyRejected(
            "storage_format".into(),
        ));
    }
    Ok(())
}

fn validate_f32_linear_shape(
    weights: &[f32],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<(), LoaderError> {
    if rows == 0
        || cols == 0
        || rows.checked_mul(cols) != Some(weights.len())
        || input.len() != cols
        || rows.checked_mul(4).is_none()
        || cols.checked_mul(4).is_none()
    {
        return Err(LoaderError::InvalidF32LinearShape);
    }
    Ok(())
}

fn host_f32_tensor_view(
    role: &[u8],
    storage_format: &[u8],
    data: *mut f32,
    dims: &[usize],
    strides_bytes: &[usize],
    access_flags: u32,
) -> LokaiPrimitiveTensorViewV1 {
    let mut abi_dims = [0u64; 4];
    let mut abi_strides = [0u64; 4];
    let mut element_count = 1u64;
    for (index, dimension) in dims.iter().copied().enumerate() {
        abi_dims[index] = dimension as u64;
        abi_strides[index] = strides_bytes[index] as u64;
        element_count = element_count.saturating_mul(dimension as u64);
    }
    LokaiPrimitiveTensorViewV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveTensorViewV1>(),
        role: bytes(role),
        storage_format: bytes(storage_format),
        data: data.cast(),
        byte_len: element_count.saturating_mul(4),
        element_count,
        rank: dims.len() as u32,
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        access_flags,
        device_ordinal: 0,
        dims: abi_dims,
        strides_bytes: abi_strides,
        reserved: [0; 4],
    }
}

fn host_tensor_view(
    role: &[u8],
    storage_format: &[u8],
    data: *mut u8,
    byte_len: usize,
    element_count: usize,
    dims: &[usize],
    strides_bytes: &[usize],
    access_flags: u32,
) -> LokaiPrimitiveTensorViewV1 {
    let mut abi_dims = [0u64; 4];
    let mut abi_strides = [0u64; 4];
    for (index, dimension) in dims.iter().copied().enumerate() {
        abi_dims[index] = dimension as u64;
        abi_strides[index] = strides_bytes[index] as u64;
    }
    LokaiPrimitiveTensorViewV1 {
        header: LokaiAbiHeaderV1::new::<LokaiPrimitiveTensorViewV1>(),
        role: bytes(role),
        storage_format: bytes(storage_format),
        data: data.cast(),
        byte_len: byte_len as u64,
        element_count: element_count as u64,
        rank: dims.len() as u32,
        memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
        access_flags,
        device_ordinal: 0,
        dims: abi_dims,
        strides_bytes: abi_strides,
        reserved: [0; 4],
    }
}

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn sha256_bytes(value: &[u8]) -> [u8; 32] {
    Sha256::digest(value).into()
}

fn sha256_f32(values: &[f32]) -> String {
    hex_sha256(&sha256_f32_digest(values))
}

fn sha256_f32_digest(values: &[f32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    hasher.finalize().into()
}

fn sha256_f32_group_digest(outputs: &[Vec<f32>]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for output in outputs {
        for value in output {
            hasher.update(value.to_le_bytes());
        }
    }
    hasher.finalize().into()
}

fn digest_claimed(value: &[u8; 32]) -> bool {
    value.iter().any(|byte| *byte != 0)
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn sha256_file(path: &Path) -> Result<String, LoaderError> {
    let mut file = File::open(path).map_err(LoaderError::ArtifactRead)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(LoaderError::ArtifactRead)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hex_sha256(&hasher.finalize()))
}

fn hex_sha256(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

unsafe fn copy_bytes(pointer: *const u8, len: u64, maximum: u64) -> Result<Vec<u8>, LoaderError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if len > maximum {
        return Err(LoaderError::BufferTooLarge { len, maximum });
    }
    if pointer.is_null() {
        return Err(LoaderError::InvalidManifestBuffer);
    }
    let len = usize::try_from(len).map_err(|_| LoaderError::InvalidManifestBuffer)?;
    Ok(unsafe { slice::from_raw_parts(pointer, len) }.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_runtime_abi::{LokaiExecutionPlanBufferV1, LokaiExecutionPlanNodeV1};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn plan_buffer(
        buffer_id: u64,
        role: &'static [u8],
        lifecycle_flags: u64,
        access_flags: u32,
        first_epoch: u64,
        last_epoch: u64,
    ) -> LokaiExecutionPlanBufferV1 {
        LokaiExecutionPlanBufferV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanBufferV1>(),
            buffer_id,
            role: bytes(role),
            storage_format: bytes(b"f32"),
            numeric_contract_id: bytes(b"lokai.numeric.f32.v1"),
            byte_len: 4,
            element_count: 1,
            rank: 1,
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            access_flags,
            device_ordinal: 0,
            lifecycle_flags,
            first_epoch,
            last_epoch,
            dims: [1, 0, 0, 0],
            strides_bytes: [4, 0, 0, 0],
            source_identity_sha256: if lifecycle_flags & LOKAI_PLAN_BUFFER_CLASS_SOURCE != 0 {
                [7; 32]
            } else {
                [0; 32]
            },
            reserved: [0; 4],
        }
    }

    #[test]
    fn rejects_invalid_expected_digest_before_touching_artifact() {
        assert!(matches!(
            load_runtime_module("missing", "not-a-digest"),
            Err(LoaderError::InvalidExpectedSha256)
        ));
    }

    #[test]
    fn whole_session_claimed_hashes_are_checked_against_owned_buffers() {
        let mut request = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: lokai_runtime_abi::LokaiTokenRowsV1 {
                token_ids: ptr::null(),
                token_count: 0,
                row_offsets: ptr::null(),
                row_count: 0,
                reserved: 0,
            },
            requested_steps: 0,
            maximum_steps: 1,
            topk_trace_width: 0,
            reserved_u32: 0,
            execution_flags: LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
            work_unit_contract: LokaiBytesV1::empty(),
            work_unit_contract_sha256: [0; 32],
            reserved: [0; 8],
        };
        let tokens = [11u32, 22, 33];
        let receipt = b"sealed";
        let mut result = LokaiExecutionResultV1::empty();
        result.generated_token_ids_sha256 = sha256_bytes(
            &tokens
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        result.receipt_sha256 = sha256_bytes(receipt);
        assert!(validate_runtime_result_hashes(&request, &result, &tokens, receipt, &[]).is_ok());

        assert!(matches!(
            validate_runtime_result_hashes(&request, &result, &tokens, b"changed", &[]),
            Err(LoaderError::RuntimeResultHashMismatch("receipt"))
        ));
        result.receipt_sha256 = [0; 32];
        assert!(matches!(
            validate_runtime_result_hashes(&request, &result, &[11, 22, 34], receipt, &[]),
            Err(LoaderError::RuntimeResultHashMismatch("output_tokens"))
        ));
        result.generated_token_ids_sha256 = [0; 32];
        assert!(matches!(
            validate_runtime_result_hashes(&request, &result, &tokens, receipt, &[]),
            Err(LoaderError::RuntimeResultHashMismatch(
                "missing_output_tokens"
            ))
        ));
        request.execution_flags = 0;
        assert!(validate_runtime_result_hashes(&request, &result, &tokens, receipt, &[]).is_ok());

        let topk_trace = b"LKTOPK1\0sealed";
        let topk_sha256 = sha256_bytes(topk_trace);
        request.execution_flags = LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE;
        let trace = OwnedExecutionTrace {
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_TOPK,
            record_count: 1,
            payload: topk_trace.to_vec(),
            sidecar: None,
            payload_sha256: topk_sha256,
        };
        assert!(validate_runtime_result_hashes(
            &request,
            &result,
            &tokens,
            receipt,
            std::slice::from_ref(&trace)
        )
        .is_ok());
        let mut changed = trace.clone();
        changed.payload = b"changed".to_vec();
        assert!(matches!(
            validate_runtime_result_hashes(
                &request,
                &result,
                &tokens,
                receipt,
                std::slice::from_ref(&changed)
            ),
            Err(LoaderError::RuntimeResultHashMismatch("topk_trace"))
        ));

        request.execution_flags = LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE;
        assert!(matches!(
            validate_runtime_result_hashes(&request, &result, &tokens, receipt, &[]),
            Err(LoaderError::RuntimeResultHashMismatch(
                "missing_tensor_touch_trace"
            ))
        ));
        let tensor_touch_payload = b"LKTENS1\0sealed";
        let tensor_touch_trace = OwnedExecutionTrace {
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
            record_count: 1,
            payload: tensor_touch_payload.to_vec(),
            sidecar: None,
            payload_sha256: sha256_bytes(tensor_touch_payload),
        };
        assert!(validate_runtime_result_hashes(
            &request,
            &result,
            &tokens,
            receipt,
            std::slice::from_ref(&tensor_touch_trace)
        )
        .is_ok());
    }

    #[test]
    fn explicit_capture_preserves_small_traces_without_implicit_disk_logging() {
        let root = std::env::temp_dir().join(format!(
            "lokai-small-trace-capture-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let payload = b"small private teacher targets";
        let descriptor = lokai_runtime_abi::LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<lokai_runtime_abi::LokaiExecutionTraceV1>(),
            trace_kind: lokai_runtime_abi::LOKAI_EXECUTION_TRACE_KIND_TOPK,
            record_count: 1,
            payload: bytes(payload),
            payload_sha256: sha256_bytes(payload),
            reserved: [0; 4],
        };
        let mut result = LokaiExecutionResultV1::empty();
        result.reserved[0] = lokai_runtime_abi::LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1;
        result.reserved[1] = &descriptor as *const _ as usize as u64;
        result.reserved[2] = 1;
        for (destination, persist_small) in [(None, true), (Some(root.as_path()), false)] {
            let traces = copy_runtime_traces_with_storage_policy(&result, destination, persist_small).unwrap();
            assert_eq!(traces[0].payload, payload);
            assert!(traces[0].sidecar.is_none());
            assert!(!root.exists());
        }
        let traces = copy_runtime_traces_with_storage_policy(&result, Some(&root), true).unwrap();
        assert!(traces[0].payload.is_empty());
        let reference = traces[0].sidecar.as_ref().unwrap();
        assert!(reference.verify().unwrap());
        assert_eq!(reference.payload_bytes, payload.len() as u64);
        assert_eq!(std::fs::read(&reference.binary_path).unwrap()[84..], payload[..]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "explicit large-trace component benchmark, not inference qualification"]
    fn benchmark_large_trace_single_pass_verification() {
        let length = std::env::var("LOKAI_TRACE_BENCH_BYTES").ok()
            .map(|value| value.parse::<usize>().unwrap())
            .unwrap_or(64 * 1024 * 1024);
        let payload = vec![0x5au8; length.max(INLINE_EXECUTION_TRACE_BYTES as usize + 1)];
        let digest = sha256_bytes(&payload);
        let descriptor = lokai_runtime_abi::LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<lokai_runtime_abi::LokaiExecutionTraceV1>(),
            trace_kind: lokai_runtime_abi::LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING,
            record_count: (payload.len() / 80) as u64,
            payload: bytes(&payload), payload_sha256: digest, reserved: [0; 4],
        };
        let mut result = LokaiExecutionResultV1::empty();
        result.reserved[0] = lokai_runtime_abi::LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1;
        result.reserved[1] = &descriptor as *const _ as usize as u64;
        result.reserved[2] = 1;
        let root = std::env::temp_dir().join(format!(
            "lokai-single-hash-benchmark-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        for duplicated in [true, false, false, true] {
            let start = std::time::Instant::now();
            // Reconstruct the retained path's redundant pre-persistence pass.
            if duplicated { assert_eq!(sha256_bytes(&payload), digest); }
            let traces = copy_runtime_traces_into(&result, &root).unwrap();
            let elapsed = start.elapsed().as_secs_f64();
            let reference = traces[0].sidecar.as_ref().unwrap();
            assert!(reference.verify().unwrap());
            println!("{}", serde_json::json!({
                "schema": "lokai.trace-verification-component-benchmark.v1",
                "reconstructed_duplicate_validation": duplicated,
                "payload_bytes": payload.len(), "seconds": elapsed,
                "sidecar_readback_verified": true,
                "model_inference_speedup_proven": false,
            }));
            std::fs::remove_dir_all(reference.binary_path.parent().unwrap()).unwrap();
        }
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn large_trace_kinds_use_verified_sidecars_not_a_capture_ceiling() {
        use lokai_runtime_abi::LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE;
        let root = std::env::temp_dir().join(format!(
            "lokai-loader-large-traces-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let payload = vec![0x5au8; INLINE_EXECUTION_TRACE_BYTES as usize + 1];
        assert!(!root.exists());
        let descriptor = lokai_runtime_abi::LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<lokai_runtime_abi::LokaiExecutionTraceV1>(),
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE,
            record_count: 819,
            payload: bytes(&payload),
            payload_sha256: sha256_bytes(&payload),
            reserved: [0; 4],
        };
        let mut result = LokaiExecutionResultV1::empty();
        result.reserved[0] = lokai_runtime_abi::LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1;
        result.reserved[1] =
            &descriptor as *const lokai_runtime_abi::LokaiExecutionTraceV1 as usize as u64;
        result.reserved[2] = 1;

        let memory_only = copy_runtime_traces_with_storage(&result, None).unwrap();
        assert_eq!(memory_only[0].payload, payload);
        assert!(memory_only[0].sidecar.is_none());
        assert!(
            !root.exists(),
            "no sink must not silently persist private traces"
        );
        drop(memory_only);

        for kind in [
            LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE,
            LOKAI_EXECUTION_TRACE_KIND_TOPK,
            LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
            lokai_runtime_abi::LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING,
            lokai_runtime_abi::LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE,
        ] {
            let candidate = lokai_runtime_abi::LokaiExecutionTraceV1 {
                trace_kind: kind,
                ..descriptor
            };
            result.reserved[1] = &candidate as *const _ as usize as u64;
            let traces =
                copy_runtime_traces_into(&result, &root).expect("large trace is persisted");
            assert_eq!(traces.len(), 1);
            let trace = &traces[0];
            assert!(trace.payload.is_empty());
            assert_eq!(trace.payload_bytes(), payload.len() as u64);
            assert!(trace.payload_hash_matches());
            let reference = trace.sidecar.as_ref().unwrap();
            assert_eq!(reference.payload_offset, 84);
            let mut binary = std::fs::read(&reference.binary_path).unwrap();
            binary[84] ^= 1;
            std::fs::write(&reference.binary_path, &binary).unwrap();
            assert!(
                !trace.payload_hash_matches(),
                "tampered sidecar must not verify"
            );
            for path in [
                &reference.binary_path,
                &reference.index_path,
                &reference.manifest_path,
            ] {
                std::fs::remove_file(path).unwrap();
            }
            std::fs::remove_dir(reference.binary_path.parent().unwrap()).unwrap();
        }
        let bad_hash = lokai_runtime_abi::LokaiExecutionTraceV1 {
            payload_sha256: [1; 32],
            ..descriptor
        };
        let existing: std::collections::BTreeSet<_> = std::fs::read_dir(&root).unwrap()
            .map(|entry| entry.unwrap().file_name()).collect();
        result.reserved[1] = &bad_hash as *const _ as usize as u64;
        assert!(matches!(
            copy_runtime_traces_into(&result, &root),
            Err(LoaderError::RuntimeResultHashMismatch("execution_trace"))
        ));
        let after: std::collections::BTreeSet<_> = std::fs::read_dir(&root).unwrap()
            .map(|entry| entry.unwrap().file_name()).collect();
        assert_eq!(existing, after, "invalid evidence created new storage");
        // An unavailable destination reports the actual persistence problem,
        // not a generic model failure or a silently discarded trace.
        let blocked = root.join("not-a-directory");
        std::fs::write(&blocked, b"occupied").unwrap();
        result.reserved[1] = &descriptor as *const _ as usize as u64;
        assert!(matches!(
            copy_runtime_traces_into(&result, &blocked),
            Err(LoaderError::TracePersistenceFailed { .. })
        ));
        std::fs::remove_file(blocked).unwrap();
        // The Linux reuse index belongs to this exclusively created test tree.
        assert!(root.starts_with(std::env::temp_dir()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn small_traces_stay_inline_and_impossible_slice_lengths_are_rejected() {
        let payload = b"trace";
        let descriptor = lokai_runtime_abi::LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<lokai_runtime_abi::LokaiExecutionTraceV1>(),
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_TOPK,
            record_count: 1,
            payload: bytes(payload),
            payload_sha256: sha256_bytes(payload),
            reserved: [0; 4],
        };
        let mut result = LokaiExecutionResultV1::empty();
        result.reserved[0] = lokai_runtime_abi::LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1;
        result.reserved[1] = &descriptor as *const _ as usize as u64;
        result.reserved[2] = 1;
        let traces =
            copy_runtime_traces_into(&result, Path::new("unused-inline-destination")).unwrap();
        assert_eq!(traces[0].payload, payload);
        assert!(traces[0].sidecar.is_none());
        let invalid = lokai_runtime_abi::LokaiExecutionTraceV1 {
            payload: LokaiBytesV1 {
                ptr: payload.as_ptr(),
                len: u64::MAX,
            },
            ..descriptor
        };
        result.reserved[1] = &invalid as *const _ as usize as u64;
        assert!(matches!(
            copy_runtime_traces_into(&result, Path::new("unused-inline-destination")),
            Err(LoaderError::InvalidExecutionResult)
        ));
    }

    #[test]
    fn output_row_offsets_are_bounded_and_required_for_multi_row_results() {
        let input_tokens = [1u32, 2, 3, 4];
        let input_row_offsets = [0u64, 2];
        let request = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: lokai_runtime_abi::LokaiTokenRowsV1 {
                token_ids: input_tokens.as_ptr(),
                token_count: input_tokens.len() as u64,
                row_offsets: input_row_offsets.as_ptr(),
                row_count: input_row_offsets.len() as u32,
                reserved: 0,
            },
            requested_steps: 1,
            maximum_steps: 1,
            topk_trace_width: 0,
            reserved_u32: 0,
            execution_flags: 0,
            work_unit_contract: LokaiBytesV1::empty(),
            work_unit_contract_sha256: [0; 32],
            reserved: [0; 8],
        };
        let output_row_offsets = [0u64, 3];
        let mut result = LokaiExecutionResultV1::empty();
        result.reserved[0] = lokai_runtime_abi::LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1;
        result.reserved[3] = output_row_offsets.as_ptr() as usize as u64;
        result.reserved[4] = output_row_offsets.len() as u64;
        assert_eq!(
            copy_output_row_offsets(&request, &result, 5).unwrap(),
            output_row_offsets
        );

        result.reserved = [0; 8];
        assert!(matches!(
            copy_output_row_offsets(&request, &result, 5),
            Err(LoaderError::InvalidExecutionResult)
        ));

        let malformed = [1u64, 0];
        result.reserved[0] = lokai_runtime_abi::LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1;
        result.reserved[3] = malformed.as_ptr() as usize as u64;
        result.reserved[4] = malformed.len() as u64;
        assert!(matches!(
            copy_output_row_offsets(&request, &result, 5),
            Err(LoaderError::InvalidExecutionResult)
        ));

        let out_of_bounds = [0u64, 6];
        result.reserved[3] = out_of_bounds.as_ptr() as usize as u64;
        assert!(matches!(
            copy_output_row_offsets(&request, &result, 5),
            Err(LoaderError::InvalidExecutionResult)
        ));

        result.reserved[3] = output_row_offsets.as_ptr() as usize as u64;
        result.reserved[4] = 1;
        assert!(matches!(
            copy_output_row_offsets(&request, &result, 5),
            Err(LoaderError::InvalidExecutionResult)
        ));
    }

    #[test]
    fn legacy_single_row_result_normalizes_to_zero_offset() {
        let input_token = [1u32];
        let input_row_offset = [0u64];
        let request = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: lokai_runtime_abi::LokaiTokenRowsV1 {
                token_ids: input_token.as_ptr(),
                token_count: 1,
                row_offsets: input_row_offset.as_ptr(),
                row_count: 1,
                reserved: 0,
            },
            requested_steps: 1,
            maximum_steps: 1,
            topk_trace_width: 0,
            reserved_u32: 0,
            execution_flags: 0,
            work_unit_contract: LokaiBytesV1::empty(),
            work_unit_contract_sha256: [0; 32],
            reserved: [0; 8],
        };
        assert_eq!(
            copy_output_row_offsets(&request, &LokaiExecutionResultV1::empty(), 0).unwrap(),
            [0]
        );
    }

    #[test]
    fn live_repair_claim_requires_the_cancellation_extension_symbol() {
        assert!(matches!(
            validate_runtime_cancellation_claim(LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL, false),
            Err(LoaderError::SessionCancellationUnsupported)
        ));
        assert!(
            validate_runtime_cancellation_claim(LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL, true).is_ok()
        );
        assert!(validate_runtime_cancellation_claim(0, false).is_ok());
    }

    #[test]
    fn hash_first_gate_rejects_mismatch_before_dynamic_load() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "lokai_runtime_loader_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::write(&path, b"not-a-library").unwrap();
        let error = match load_runtime_module(&path, &"0".repeat(64)) {
            Ok(_) => panic!("hash mismatch unexpectedly loaded"),
            Err(error) => error,
        };
        assert!(matches!(error, LoaderError::ArtifactSha256Mismatch { .. }));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn exact_non_library_reaches_dynamic_loader_only_after_hash_gate() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "lokai_runtime_loader_exact_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::write(&path, b"not-a-library").unwrap();
        let digest = sha256_file(&path).unwrap();
        let error = match load_runtime_module(&path, &digest) {
            Ok(_) => panic!("non-library unexpectedly loaded"),
            Err(error) => error,
        };
        assert!(matches!(error, LoaderError::DynamicLoad(_)));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn primitive_loader_rejects_invalid_digest_before_artifact_lookup() {
        let policy = PrimitiveAdmissionPolicy::host_f32_linear("fixture");
        assert!(matches!(
            load_primitive_module("missing", "not-a-digest", policy),
            Err(LoaderError::InvalidExpectedSha256)
        ));
    }

    #[test]
    fn q1_policy_binds_packed_weights_without_weakening_f32_io() {
        let policy = PrimitiveAdmissionPolicy::host_q1_0_linear("q1-fixture");
        assert_eq!(policy.storage_format_for_role(b"weight"), b"q1_0");
        assert_eq!(policy.storage_format_for_role(b"input"), b"f32");
        assert_eq!(policy.storage_format_for_role(b"output"), b"f32");
        assert_eq!(policy.storage_format_for_role(b"unknown"), b"f32");
    }

    #[test]
    fn builtin_f32_linear_and_missing_provider_fallback_are_exact() {
        let weights = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let input = [2.0f32, -1.0, 0.5];
        let baseline = builtin_host_f32_linear(&weights, 2, 3, &input).unwrap();
        assert_eq!(baseline, vec![1.5, 6.0]);
        let fallback = execute_host_f32_linear_island(
            None,
            &weights,
            2,
            3,
            &input,
            PrimitiveFallbackMode::AllowBuiltin,
        )
        .unwrap();
        assert_eq!(fallback.output, baseline);
        assert_eq!(fallback.selected_path, "builtin_fallback");
        assert_eq!(
            fallback.fallback_reason.as_deref(),
            Some("provider_unavailable")
        );
    }

    #[test]
    fn strict_f32_linear_island_refuses_silent_fallback() {
        let error = execute_host_f32_linear_island(
            None,
            &[1.0f32],
            1,
            1,
            &[2.0f32],
            PrimitiveFallbackMode::Strict,
        )
        .unwrap_err();
        assert!(matches!(error, LoaderError::PrimitiveProviderRequired));
    }

    #[test]
    fn builtin_f32_linear_rejects_invalid_shapes() {
        assert!(matches!(
            builtin_host_f32_linear(&[1.0f32, 2.0], 2, 2, &[1.0f32]),
            Err(LoaderError::InvalidF32LinearShape)
        ));
    }

    #[test]
    fn reference_f32_linear_plan_is_shape_backend_and_policy_bound() {
        let rows = 4usize;
        let cols = 3usize;
        let backend = "cuda";
        let mut binding = ReferenceF32LinearPlanBinding {
            declared_plan_sha256: [1; 32],
            approved_plan_sha256: [1; 32],
            model_config_sha256: sha256_bytes(
                format!("lokai-reference-f32-linear-config:{rows}x{cols}").as_bytes(),
            ),
            tensor_map_sha256: sha256_bytes(
                format!("lokai-reference-f32-linear-tensor-map:{rows}x{cols}").as_bytes(),
            ),
            execution_contract_sha256: sha256_bytes(
                format!("lokai-reference-{backend}-f32-linear-host-staged:{rows}x{cols}")
                    .as_bytes(),
            ),
            source_identity_sha256: sha256_bytes(
                format!("lokai-reference-{backend}-f32-linear-weight:{rows}x{cols}").as_bytes(),
            ),
        };
        let admitted = admit_reference_f32_linear_plan(backend, rows, cols, &binding).unwrap();
        assert_eq!(admitted.receipt.buffer_count, 3);
        assert_eq!(admitted.receipt.node_count, 1);
        assert_eq!(admitted.receipt.source_bytes, 48);
        assert_eq!(admitted.receipt.activation_and_output_bytes, 28);
        assert_ne!(admitted.lease_id, [0; 32]);

        binding.approved_plan_sha256 = [2; 32];
        assert!(matches!(
            admit_reference_f32_linear_plan(backend, rows, cols, &binding),
            Err(LoaderError::ExecutionPlanRejected(ref reason)) if reason == "identity_hash"
        ));
        binding.approved_plan_sha256 = binding.declared_plan_sha256;
        assert!(matches!(
            admit_reference_f32_linear_plan(backend, rows + 1, cols, &binding),
            Err(LoaderError::ExecutionPlanRejected(ref reason)) if reason == "model_config_identity"
        ));
    }

    #[test]
    fn native_owned_buffers_are_bounded_before_pointer_access() {
        let error = unsafe { copy_bytes(ptr::null(), MAX_RECEIPT_BYTES + 1, MAX_RECEIPT_BYTES) }
            .unwrap_err();
        assert!(matches!(
            error,
            LoaderError::BufferTooLarge {
                len,
                maximum: MAX_RECEIPT_BYTES
            } if len == MAX_RECEIPT_BYTES + 1
        ));
    }

    #[test]
    fn provider_hash_claims_are_explicit_not_inferred() {
        assert!(!digest_claimed(&[0; 32]));
        let mut claimed = [0u8; 32];
        claimed[31] = 1;
        assert!(digest_claimed(&claimed));
    }

    #[test]
    fn protected_host_independently_admits_a_bounded_execution_plan() {
        let input_ids = [1u64, 2u64];
        let output_ids = [3u64];
        let buffers = [
            plan_buffer(
                1,
                b"hidden.input",
                LOKAI_PLAN_BUFFER_CLASS_ACTIVATION
                    | lokai_runtime_abi::LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED
                    | LOKAI_PLAN_BUFFER_EXTERNAL_INPUT,
                LOKAI_PRIMITIVE_ACCESS_READ,
                0,
                0,
            ),
            plan_buffer(
                2,
                b"layer.0.weight",
                LOKAI_PLAN_BUFFER_CLASS_SOURCE
                    | lokai_runtime_abi::LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED,
                LOKAI_PRIMITIVE_ACCESS_READ,
                0,
                0,
            ),
            plan_buffer(
                3,
                b"model.output",
                LOKAI_PLAN_BUFFER_CLASS_OUTPUT
                    | lokai_runtime_abi::LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED,
                LOKAI_PRIMITIVE_ACCESS_WRITE,
                1,
                1,
            ),
        ];
        let node = LokaiExecutionPlanNodeV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanNodeV1>(),
            node_id: 10,
            primitive_id: bytes(b"lokai.f32.linear.v1"),
            semantic_role: bytes(b"layer.0.linear"),
            backend_id: bytes(b"cpu"),
            input_buffer_ids: input_ids.as_ptr(),
            input_count: input_ids.len() as u32,
            output_buffer_ids: output_ids.as_ptr(),
            output_count: output_ids.len() as u32,
            dependency_node_ids: ptr::null(),
            dependency_count: 0,
            node_flags: lokai_runtime_abi::LOKAI_PLAN_NODE_DETERMINISTIC,
            scratch_bytes: 0,
            wait_epoch: 0,
            signal_epoch: 1,
            reserved: [0; 4],
        };
        let mut plan = LokaiModelExecutionPlanV1 {
            header: LokaiAbiHeaderV1::new::<LokaiModelExecutionPlanV1>(),
            plan_id: bytes(b"lokai.test.plan.v1"),
            architecture_id: bytes(b"lokai.test.architecture.v1"),
            backend_id: bytes(b"cpu"),
            plan_sha256: [1; 32],
            model_config_sha256: [2; 32],
            tensor_map_sha256: [3; 32],
            execution_contract_sha256: [4; 32],
            buffers: buffers.as_ptr(),
            buffer_count: buffers.len() as u32,
            nodes: &node,
            node_count: 1,
            max_inflight_nodes: 1,
            device_ordinal: 0,
            scratch_budget_bytes: 0,
            source_budget_bytes: 4,
            activation_budget_bytes: 8,
            state_budget_bytes: 0,
            execution_flags: 0,
            reserved: [0; 8],
        };
        let mut lease = LokaiBorrowedDeviceLeaseV1 {
            header: LokaiAbiHeaderV1::new::<LokaiBorrowedDeviceLeaseV1>(),
            lease_id: [9; 32],
            backend_id: bytes(b"cpu"),
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            device_ordinal: 0,
            capability_flags: LOKAI_DEVICE_LEASE_SUBMIT_COMPUTE
                | LOKAI_DEVICE_LEASE_WAIT_EPOCH
                | LOKAI_DEVICE_LEASE_SIGNAL_EPOCH,
            lease_epoch: 0,
            expires_after_epoch: 1,
            max_scratch_bytes: 0,
            max_inflight_nodes: 1,
            reserved_u32: 0,
            reserved: [0; 4],
        };
        let policy = ModelExecutionPlanPolicy {
            plan_id: "lokai.test.plan.v1".into(),
            architecture_id: "lokai.test.architecture.v1".into(),
            backend_id: "cpu".into(),
            plan_sha256: [1; 32],
            model_config_sha256: [2; 32],
            tensor_map_sha256: [3; 32],
            execution_contract_sha256: [4; 32],
            memory_domain: LOKAI_PRIMITIVE_MEMORY_HOST,
            device_ordinal: 0,
            maximum_source_bytes: 4,
            maximum_activation_bytes: 8,
            maximum_state_bytes: 0,
            maximum_scratch_bytes: 0,
            maximum_inflight_nodes: 1,
        };
        let receipt = unsafe { validate_model_execution_plan(&plan, &lease, &policy) }.unwrap();
        assert_eq!(receipt.source_bytes, 4);
        assert_eq!(receipt.activation_and_output_bytes, 8);
        assert_eq!(receipt.maximum_signal_epoch, 1);

        lease.expires_after_epoch = 0;
        assert!(matches!(
            unsafe { validate_model_execution_plan(&plan, &lease, &policy) },
            Err(LoaderError::ExecutionPlanRejected(ref reason)) if reason == "node_outside_device_lease"
        ));
        lease.expires_after_epoch = 1;
        plan.source_budget_bytes = 1;
        assert!(matches!(
            unsafe { validate_model_execution_plan(&plan, &lease, &policy) },
            Err(LoaderError::ExecutionPlanRejected(ref reason)) if reason == "observed_budget"
        ));

        plan.source_budget_bytes = 4;
        let reader_inputs = [3u64, 2u64];
        let reader_outputs = [4u64];
        let dependencies = [10u64];
        let mut reader = LokaiExecutionPlanNodeV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionPlanNodeV1>(),
            node_id: 20,
            primitive_id: bytes(b"lokai.f32.linear.v1"),
            semantic_role: bytes(b"layer.1.linear"),
            backend_id: bytes(b"cpu"),
            input_buffer_ids: reader_inputs.as_ptr(),
            input_count: reader_inputs.len() as u32,
            output_buffer_ids: reader_outputs.as_ptr(),
            output_count: reader_outputs.len() as u32,
            dependency_node_ids: ptr::null(),
            dependency_count: 0,
            node_flags: lokai_runtime_abi::LOKAI_PLAN_NODE_DETERMINISTIC,
            scratch_bytes: 0,
            wait_epoch: 1,
            signal_epoch: 2,
            reserved: [0; 4],
        };
        let mut extended_buffers = [
            buffers[0],
            buffers[1],
            buffers[2],
            plan_buffer(
                4,
                b"model.output.2",
                LOKAI_PLAN_BUFFER_CLASS_OUTPUT
                    | lokai_runtime_abi::LOKAI_PLAN_BUFFER_OWNER_HOST_BORROWED,
                LOKAI_PRIMITIVE_ACCESS_WRITE,
                2,
                2,
            ),
        ];
        extended_buffers[1].last_epoch = 1;
        extended_buffers[2].last_epoch = 1;
        extended_buffers[2].access_flags =
            LOKAI_PRIMITIVE_ACCESS_READ | LOKAI_PRIMITIVE_ACCESS_WRITE;
        let extended_nodes = [node, reader];
        plan.buffers = extended_buffers.as_ptr();
        plan.buffer_count = extended_buffers.len() as u32;
        plan.nodes = extended_nodes.as_ptr();
        plan.node_count = extended_nodes.len() as u32;
        plan.activation_budget_bytes = 12;
        lease.expires_after_epoch = 2;
        let mut extended_policy = policy.clone();
        extended_policy.maximum_activation_bytes = 12;
        let unordered_result =
            unsafe { validate_model_execution_plan(&plan, &lease, &extended_policy) };
        assert!(
            matches!(
                unordered_result,
                Err(LoaderError::ExecutionPlanRejected(ref reason)) if reason == "input_writer_unordered"
            ),
            "unexpected unordered-plan result: {unordered_result:?}"
        );

        reader.dependency_node_ids = dependencies.as_ptr();
        reader.dependency_count = dependencies.len() as u32;
        let ordered_nodes = [node, reader];
        plan.nodes = ordered_nodes.as_ptr();
        let receipt =
            unsafe { validate_model_execution_plan(&plan, &lease, &extended_policy) }.unwrap();
        assert_eq!(receipt.node_count, 2);
        assert_eq!(receipt.maximum_signal_epoch, 2);
    }
}
