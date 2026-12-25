//! Fail-closed persistent Qwen3.6 Q4 CUDA runtime ABI.

#[cfg(all(
    target_os = "linux",
    not(feature = "row-set-runtime"),
    not(any(feature = "candidate-32k-context", feature = "candidate-64k-context"))
))]
use lokai_model_qwen36::open_qwen35_q4_native_owner;
#[cfg(all(
    target_os = "linux",
    not(feature = "row-set-runtime"),
    feature = "candidate-32k-context"
))]
use lokai_model_qwen36::open_qwen35_q4_native_owner_32k_candidate;
#[cfg(all(target_os = "linux", feature = "candidate-64k-context"))]
use lokai_model_qwen36::open_qwen35_q4_native_owner_64k_candidate;
use lokai_model_qwen36::Qwen35RuntimeActivation;
#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    build_tensor_touch_plan, build_tensor_touch_trace, prewarm_qwen35_mtp_device_weights,
    Qwen35AdaptiveCompletionContract, Qwen35MtpPreFcConfig, Qwen35MtpRuntimeBinding,
    Qwen35MtpSidecar, Qwen35MtpSidecarConfig, Qwen35Q4CachedDecodeMode, Qwen35Q4NativeOwnerConfig,
    Qwen35Q4TokenTrace, TensorTouchPlanEntry,
};
#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
use lokai_model_qwen36::{
    open_qwen35_q4_native_row_set_owner, Qwen35Q4NativeRowSetOwner, Qwen35Q4NativeRowSetSession,
    Qwen35Q4PrefixStateCheckpoint,
};
#[cfg(all(target_os = "linux", not(feature = "row-set-runtime")))]
use lokai_model_qwen36::{
    Qwen35MtpExecutionPolicy, Qwen35Q4NativeOwner, Qwen35Q4NativeSession, Qwen35Q4PromptPrefillMode,
};
use lokai_runtime_abi::*;
#[cfg(target_os = "linux")]
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(target_os = "linux")]
use std::sync::Mutex;
use std::time::Instant;

#[cfg(not(feature = "row-set-runtime"))]
pub const QWEN36_Q4_CUDA_RUNTIME_MODULE_IDENTITY: &str = "lokai.model.qwen36.q4.cuda";
#[cfg(feature = "row-set-runtime")]
pub const QWEN36_Q4_CUDA_RUNTIME_MODULE_IDENTITY: &str = "lokai.model.qwen36.q4.row_set.cuda";
const RUNTIME_MODULE_ID: &[u8] = QWEN36_Q4_CUDA_RUNTIME_MODULE_IDENTITY.as_bytes();
const MODEL_ID: &str = crate::MODEL_ID;
const BACKEND_ID: &str = "cuda";
#[cfg(not(feature = "row-set-runtime"))]
const RUNTIME_PATH_ID: &str = "qwen3_5_hybrid.q4.cuda.spine";
#[cfg(feature = "row-set-runtime")]
const RUNTIME_PATH_ID: &str = "qwen3_5_hybrid.q4.row_set.cuda.spine";
const VOCAB_SIZE: usize = 248_320;
#[cfg(all(
    not(feature = "row-set-runtime"),
    not(any(feature = "candidate-32k-context", feature = "candidate-64k-context"))
))]
const MAXIMUM_CONTEXT_ROWS: usize = 16_384;
#[cfg(all(not(feature = "row-set-runtime"), feature = "candidate-32k-context"))]
const MAXIMUM_CONTEXT_ROWS: usize = 32_768;
#[cfg(feature = "candidate-64k-context")]
const MAXIMUM_CONTEXT_ROWS: usize = 65_536;
#[cfg(feature = "row-set-runtime")]
const MAXIMUM_CONTEXT_ROWS: usize = 8_192;
const MAXIMUM_STEPS: u32 = MAXIMUM_CONTEXT_ROWS as u32;
const MAXIMUM_TOPK_TRACE_WIDTH: u32 = 256;
#[cfg(feature = "row-set-runtime")]
const PRODUCT_LOGICAL_ROW_COUNT: u32 = 20;
#[cfg(feature = "row-set-runtime")]
const MAXIMUM_LOGICAL_ROW_COUNT: u32 = 1024;
const PHYSICAL_ROW_COUNT: u32 = 4;
#[cfg(target_os = "linux")]
static CUDA_ACTIVATION_LOCK: Mutex<()> = Mutex::new(());

const RUNTIME_MODULE_MANIFEST: &[u8] = crate::RUNTIME_MODULE_MANIFEST;

#[cfg(target_os = "linux")]
const PHASE_A_WORK_AUTHORITY_SCHEMA_V1: &str = "lokai.phase_a.work_authority.v1";

#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq)]
struct ActivationAuthorityIdentity {
    runtime_payload_sha256: String,
    route_binding_sha256: String,
    hardware_snapshot_sha256: String,
    runtime_path_admission_sha256: String,
    identity_sha256: [u8; 32],
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq)]
struct WorkPhaseAAuthority {
    request_id: String,
    phase_a_epoch: u64,
    capability_route_receipt_sha256: String,
    authority_sha256: [u8; 32],
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq)]
enum WorkSessionContract {
    Independent,
    Start { session_id: String, iteration: u64 },
    Append { session_id: String, iteration: u64 },
}

#[cfg(all(target_os = "linux", not(feature = "row-set-runtime")))]
struct Q4ConversationState {
    session_id: String,
    iteration: u64,
    native_session: Qwen35Q4NativeSession,
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
struct Q4RowSetConversationState {
    session_id: String,
    iteration: u64,
    native_session: Qwen35Q4NativeRowSetSession,
    concurrent_composition: Option<Q4ConcurrentParentComposition>,
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct Q4ConcurrentParentComposition {
    composition_id: String,
    specialist_row_count: usize,
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
struct Q4RetainedParentPrefix {
    composition_id: String,
    prefix_token_count: usize,
    prefix_token_ids_sha256: String,
    checkpoint: Qwen35Q4PrefixStateCheckpoint,
    capture_receipt: Value,
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
#[derive(Clone, Debug, PartialEq, Eq)]
enum LineageCompositionContract {
    None,
    OrientParentWithSpecialists {
        composition_id: String,
        parent_row_index: usize,
        specialist_row_count: usize,
        parent_prompt_token_ids_sha256: String,
        specialist_prompt_token_ids_sha256: Vec<String>,
    },
    AppendSpecialistEvidence {
        composition_id: String,
        parent_row_index: usize,
        specialist_row_count: usize,
        evidence_token_ids_sha256: String,
    },
    Capture {
        composition_id: String,
        prefix_token_count: usize,
        prefix_token_ids_sha256: String,
    },
    Resume {
        composition_id: String,
        prefix_token_count: usize,
        prefix_token_ids_sha256: String,
        parent_suffix_token_ids_sha256: String,
    },
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
fn lineage_composition_session_compatible(
    composition: &LineageCompositionContract,
    session: &WorkSessionContract,
) -> bool {
    matches!(composition, LineageCompositionContract::None)
        || matches!(
            (composition, session),
            (
                LineageCompositionContract::OrientParentWithSpecialists { .. },
                WorkSessionContract::Start { .. }
            ) | (
                LineageCompositionContract::AppendSpecialistEvidence { .. },
                WorkSessionContract::Append { .. }
            ) | (
                LineageCompositionContract::Capture { .. },
                WorkSessionContract::Independent
            ) | (
                LineageCompositionContract::Resume { .. },
                WorkSessionContract::Independent | WorkSessionContract::Start { .. }
            )
        )
}

struct Q4RuntimeSession {
    #[cfg(all(target_os = "linux", not(feature = "row-set-runtime")))]
    owner: Option<Qwen35Q4NativeOwner>,
    #[cfg(all(target_os = "linux", not(feature = "row-set-runtime")))]
    conversation: Option<Q4ConversationState>,
    #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
    row_set_owner: Option<Qwen35Q4NativeRowSetOwner>,
    #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
    row_set_conversation: Option<Q4RowSetConversationState>,
    #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
    retained_parent_prefix: Option<Q4RetainedParentPrefix>,
    #[cfg(not(target_os = "linux"))]
    _activation: Qwen35RuntimeActivation,
    #[cfg(target_os = "linux")]
    owner_receipt: Value,
    #[cfg(target_os = "linux")]
    cached_decode_mode: Qwen35Q4CachedDecodeMode,
    #[cfg(target_os = "linux")]
    mtp_runtime: Option<Qwen35MtpRuntimeBinding>,
    #[cfg(target_os = "linux")]
    mtp_sidecar: Option<Qwen35MtpSidecar>,
    #[cfg_attr(feature = "row-set-runtime", allow(dead_code))]
    #[cfg(target_os = "linux")]
    mtp_sidecar_receipt: Value,
    #[cfg_attr(feature = "row-set-runtime", allow(dead_code))]
    #[cfg(target_os = "linux")]
    mtp_device_prewarm_receipt: Value,
    #[cfg(target_os = "linux")]
    tensor_touch_catalog_sha256: [u8; 32],
    #[cfg(target_os = "linux")]
    tensor_touch_plan: Vec<TensorTouchPlanEntry>,
    configured_top_k: u32,
    cancellation_epoch: AtomicU64,
    active_result: Option<Q4ExecutionBuffers>,
    poisoned: bool,
    session_create_us: u64,
    activation_open_us: u64,
    native_owner_open_us: u64,
    mtp_sidecar_open_us: u64,
    mtp_device_prewarm_us: u64,
    completed_work_units: u64,
    #[cfg(target_os = "linux")]
    activation_authority: ActivationAuthorityIdentity,
    #[cfg(target_os = "linux")]
    last_work_phase_a_epoch: u64,
}

struct Q4ExecutionBuffers {
    output_token_ids: Vec<u32>,
    output_row_offsets: Vec<u64>,
    receipt: Vec<u8>,
    topk_trace: Vec<u8>,
    topk_trace_record_count: u64,
    topk_trace_sha256: [u8; 32],
    tensor_touch_trace: Vec<u8>,
    tensor_touch_trace_record_count: u64,
    tensor_touch_trace_sha256: [u8; 32],
    traces: Vec<LokaiExecutionTraceV1>,
    generated_token_ids_sha256: [u8; 32],
    receipt_sha256: [u8; 32],
    module_elapsed_ns: u64,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q4TensorTouchCounters {
    source_activations: u64,
    body_executions: u64,
    prompt_embedding_publications: u64,
    continuation_embedding_launches: u64,
    output_head_executions: u64,
}

#[cfg(target_os = "linux")]
struct Q4TensorTouchCapture {
    captured: bool,
    trace: Vec<u8>,
    record_count: u64,
    trace_sha256: [u8; 32],
    sidecar_enqueued: bool,
    counters: Q4TensorTouchCounters,
}

#[cfg(target_os = "linux")]
impl Q4TensorTouchCapture {
    fn disabled() -> Self {
        Self {
            captured: false,
            trace: Vec::new(),
            record_count: 0,
            trace_sha256: [0; 32],
            sidecar_enqueued: false,
            counters: Q4TensorTouchCounters {
                source_activations: 0,
                body_executions: 0,
                prompt_embedding_publications: 0,
                continuation_embedding_launches: 0,
                output_head_executions: 0,
            },
        }
    }

    fn receipt(&self) -> Value {
        json!({
            "captured": self.captured,
            "schema_version": if self.captured { "lokai.tensor_touch_trace.v1" } else { "" },
            "counter_scope": if self.captured { "work_unit" } else { "none" },
            "record_count": self.record_count,
            "byte_count": self.trace.len(),
            "sha256": if self.captured { hex_digest(&self.trace_sha256) } else { String::new() },
            "transport": if self.captured { "abi_result_binary_extension" } else { "none" },
            "native_binary_sidecar_enqueued": self.sidecar_enqueued,
            "native_counters": {
                "source_activations": self.counters.source_activations,
                "body_executions": self.counters.body_executions,
                "prompt_embedding_publications": self.counters.prompt_embedding_publications,
                "continuation_embedding_launches": self.counters.continuation_embedding_launches,
                "output_head_executions": self.counters.output_head_executions,
            },
            "signal_class": "stable_source_identity_and_execution_touch",
            "activation_salience": false,
            "quantization_noise_localization": false,
            "safe_drop_evidence": false,
        })
    }
}

#[cfg(target_os = "linux")]
fn q4_tensor_touch_counters(
    receipt: &Value,
    source_activations: u64,
) -> Result<Q4TensorTouchCounters, String> {
    fn add(total: &mut u64, value: u64, label: &str) -> Result<(), String> {
        *total = total
            .checked_add(value)
            .ok_or_else(|| format!("qwen36_q4_tensor_touch_counter_overflow:{label}"))?;
        Ok(())
    }

    if let Some(rows) = receipt.get("rows").and_then(Value::as_array) {
        let mut counters = Q4TensorTouchCounters {
            source_activations,
            body_executions: 0,
            prompt_embedding_publications: 0,
            continuation_embedding_launches: 0,
            output_head_executions: 0,
        };
        for row in rows {
            let prompt_body = row
                .get("prompt_body_executions")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cache_body = row
                .get("cache_body_executions")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            add(
                &mut counters.body_executions,
                prompt_body
                    .checked_add(cache_body)
                    .ok_or_else(|| "qwen36_q4_tensor_touch_row_body_overflow".to_string())?,
                "body",
            )?;
            add(
                &mut counters.prompt_embedding_publications,
                row.get("prompt_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                "prompt_embeddings",
            )?;
            add(
                &mut counters.continuation_embedding_launches,
                cache_body,
                "continuation_embeddings",
            )?;
            add(
                &mut counters.output_head_executions,
                row.get("output_head_executions")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                "output_head",
            )?;
        }
        return Ok(counters);
    }

    let legacy_body_executions = receipt
        .pointer("/body/executions")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let prompt_body_executions = receipt
        .get("prompt_body_executions")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let decode_body_executions = receipt
        .get("decode_body_executions")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let body_executions = if legacy_body_executions > 0 {
        legacy_body_executions
    } else {
        prompt_body_executions
            .checked_add(decode_body_executions)
            .ok_or_else(|| "qwen36_q4_tensor_touch_pb1_body_overflow".to_string())?
    };
    let embedding_executions = receipt
        .pointer("/token_io/embeddings")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let token_io_output_head_executions = receipt
        .pointer("/token_io/executions")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_head_executions = if token_io_output_head_executions > 0 {
        token_io_output_head_executions
    } else {
        receipt
            .get("output_head_executions")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    let prompt_tokens = receipt
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(embedding_executions);
    Ok(Q4TensorTouchCounters {
        source_activations,
        body_executions,
        prompt_embedding_publications: prompt_tokens,
        continuation_embedding_launches: embedding_executions.saturating_sub(prompt_tokens),
        output_head_executions,
    })
}

#[cfg(target_os = "linux")]
fn capture_q4_tensor_touch(
    state: &Q4RuntimeSession,
    receipt: &Value,
    capture: bool,
) -> Result<Q4TensorTouchCapture, i32> {
    if !capture {
        return Ok(Q4TensorTouchCapture::disabled());
    }
    let record_count = state.tensor_touch_plan.len() as u64;
    let counters = q4_tensor_touch_counters(receipt, record_count)
        .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let trace = build_tensor_touch_trace(
        state.tensor_touch_catalog_sha256,
        &state.tensor_touch_plan,
        counters.body_executions,
        counters.prompt_embedding_publications,
        counters.continuation_embedding_launches,
        counters.output_head_executions,
    )
    .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let trace_sha256: [u8; 32] = Sha256::digest(&trace).into();
    let sidecar_enqueued = lokai_runtime_core::emit_execution_trace_payload(
        LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
        record_count,
        &trace,
        trace_sha256,
    );
    Ok(Q4TensorTouchCapture {
        captured: true,
        trace,
        record_count,
        trace_sha256,
        sidecar_enqueued,
        counters,
    })
}

unsafe fn bytes_from_abi<'a>(value: LokaiBytesV1, maximum: usize) -> Option<&'a [u8]> {
    if !value.is_well_formed() || value.len > maximum as u64 {
        return None;
    }
    if value.len == 0 {
        return Some(&[]);
    }
    Some(unsafe { slice::from_raw_parts(value.ptr, value.len as usize) })
}

unsafe fn utf8_from_abi(value: LokaiBytesV1, maximum: usize) -> Option<String> {
    let bytes = unsafe { bytes_from_abi(value, maximum) }?;
    std::str::from_utf8(bytes).ok().map(str::to_owned)
}

#[cfg(target_os = "linux")]
fn nonzero_sha256_text(value: &Value, field: &str) -> Result<String, String> {
    let text = value
        .get(field)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if text.len() != 64
        || text == "0".repeat(64)
        || text.bytes().any(|byte| !byte.is_ascii_hexdigit())
    {
        return Err(format!("qwen36_q4_authority_sha256_invalid:{field}"));
    }
    Ok(text)
}

#[cfg(target_os = "linux")]
fn authority_identity_sha256(fields: &[&str]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for field in fields {
        hasher.update((field.len() as u64).to_le_bytes());
        hasher.update(field.as_bytes());
    }
    hasher.finalize().into()
}

#[cfg(target_os = "linux")]
fn activation_authority_identity(
    sealed_phase_a_contract: &[u8],
    runtime_payload: &[u8],
) -> Result<ActivationAuthorityIdentity, String> {
    let phase_a: Value = serde_json::from_slice(sealed_phase_a_contract)
        .map_err(|error| format!("qwen36_q4_activation_authority_parse:{error}"))?;
    if phase_a.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || phase_a.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || phase_a.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("qwen36_q4_activation_authority_identity_mismatch".into());
    }
    let runtime_payload_sha256 = nonzero_sha256_text(&phase_a, "runtime_payload_sha256")?;
    let computed_runtime_payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    if runtime_payload_sha256 != hex_digest(&computed_runtime_payload_sha256) {
        return Err("qwen36_q4_activation_runtime_payload_mismatch".into());
    }
    let route_binding_sha256 = nonzero_sha256_text(&phase_a, "route_binding_sha256")?;
    let hardware_snapshot_sha256 = nonzero_sha256_text(&phase_a, "hardware_snapshot_sha256")?;
    let runtime_path_admission_sha256 =
        nonzero_sha256_text(&phase_a, "runtime_path_admission_sha256")?;
    let identity_sha256 = authority_identity_sha256(&[
        MODEL_ID,
        BACKEND_ID,
        RUNTIME_PATH_ID,
        &runtime_payload_sha256,
        &route_binding_sha256,
        &hardware_snapshot_sha256,
        &runtime_path_admission_sha256,
    ]);
    Ok(ActivationAuthorityIdentity {
        runtime_payload_sha256,
        route_binding_sha256,
        hardware_snapshot_sha256,
        runtime_path_admission_sha256,
        identity_sha256,
    })
}

#[cfg(target_os = "linux")]
fn work_phase_a_authority(
    work_contract: &[u8],
    activation: &ActivationAuthorityIdentity,
    last_epoch: u64,
) -> Result<Option<WorkPhaseAAuthority>, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen36_q4_work_authority_parse:{error}"))?;
    let Some(authority) = root.get("phase_a_work_authority") else {
        return Ok(None);
    };
    let authority = authority
        .as_object()
        .ok_or_else(|| "qwen36_q4_work_authority_not_object".to_string())?;
    const ALLOWED_FIELDS: [&str; 11] = [
        "schema_version",
        "request_id",
        "phase_a_epoch",
        "model_id",
        "backend_id",
        "runtime_path_id",
        "runtime_payload_sha256",
        "route_binding_sha256",
        "hardware_snapshot_sha256",
        "runtime_path_admission_sha256",
        "capability_route_receipt_sha256",
    ];
    if let Some(field) = authority
        .keys()
        .find(|field| !ALLOWED_FIELDS.contains(&field.as_str()))
    {
        return Err(format!("qwen36_q4_work_authority_unexpected_field:{field}"));
    }
    let string = |field: &str| authority.get(field).and_then(Value::as_str);
    if string("schema_version") != Some(PHASE_A_WORK_AUTHORITY_SCHEMA_V1)
        || string("model_id") != Some(MODEL_ID)
        || string("backend_id") != Some(BACKEND_ID)
        || string("runtime_path_id") != Some(RUNTIME_PATH_ID)
        || string("runtime_payload_sha256") != Some(activation.runtime_payload_sha256.as_str())
        || string("route_binding_sha256") != Some(activation.route_binding_sha256.as_str())
        || string("hardware_snapshot_sha256") != Some(activation.hardware_snapshot_sha256.as_str())
        || string("runtime_path_admission_sha256")
            != Some(activation.runtime_path_admission_sha256.as_str())
    {
        return Err("qwen36_q4_work_authority_activation_mismatch".into());
    }
    let request_id = string("request_id").unwrap_or_default().trim().to_owned();
    if request_id.is_empty() || request_id.len() > 4096 {
        return Err("qwen36_q4_work_authority_request_id_invalid".into());
    }
    let phase_a_epoch = authority
        .get("phase_a_epoch")
        .and_then(Value::as_u64)
        .filter(|epoch| *epoch > last_epoch)
        .ok_or_else(|| "qwen36_q4_work_authority_epoch_replay".to_string())?;
    let authority_value = Value::Object(authority.clone());
    let capability_route_receipt_sha256 =
        nonzero_sha256_text(&authority_value, "capability_route_receipt_sha256")?;
    let phase_a_epoch_text = phase_a_epoch.to_string();
    let activation_identity = hex_digest(&activation.identity_sha256);
    let authority_sha256 = authority_identity_sha256(&[
        &request_id,
        &phase_a_epoch_text,
        &activation_identity,
        &capability_route_receipt_sha256,
    ]);
    Ok(Some(WorkPhaseAAuthority {
        request_id,
        phase_a_epoch,
        capability_route_receipt_sha256,
        authority_sha256,
    }))
}

unsafe extern "C" fn create_session(
    request: *const LokaiSessionOpenV1,
    session_out: *mut LokaiSessionHandleV1,
) -> i32 {
    let session_create_started = Instant::now();
    if request.is_null() || session_out.is_null() || !unsafe { (*request).is_well_formed() } {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    unsafe { *session_out = ptr::null_mut() };
    let request = unsafe { &*request };
    let Some(model_id) = (unsafe { utf8_from_abi(request.model_id, 4096) }) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let Some(backend_id) = (unsafe { utf8_from_abi(request.backend_id, 4096) }) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    if model_id != MODEL_ID || backend_id != BACKEND_ID {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    let Some(runtime_payload) =
        (unsafe { bytes_from_abi(request.runtime_payload_handle, 4 * 1024 * 1024) })
    else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let Some(phase_a_contract) =
        (unsafe { bytes_from_abi(request.sealed_phase_a_contract, 4 * 1024 * 1024) })
    else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    #[cfg(target_os = "linux")]
    let activation_authority =
        match activation_authority_identity(phase_a_contract, runtime_payload) {
            Ok(value) => value,
            Err(error) => {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_activation_authority_failed:{error}");
                }
                return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
            }
        };
    let activation_open_started = Instant::now();
    let activation = match Qwen35RuntimeActivation::open(
        &model_id,
        &backend_id,
        request.phase_a_epoch,
        phase_a_contract,
        request.sealed_phase_a_contract_sha256,
        runtime_payload,
    ) {
        Ok(value) => value,
        Err(error) => {
            if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                eprintln!("qwen36_q4_runtime_activation_failed:{error}");
            }
            return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
        }
    };
    let activation_open_us = elapsed_us(activation_open_started);
    let configured_top_k = match activation.q4_runtime() {
        Some(binding) if (1..=MAXIMUM_TOPK_TRACE_WIDTH).contains(&binding.top_k) => binding.top_k,
        _ => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    #[cfg(target_os = "linux")]
    let (tensor_touch_catalog_sha256, tensor_touch_plan) = {
        let role_plan = match activation.role_plan() {
            Some(value) => value,
            None => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
        };
        let plan = match build_tensor_touch_plan(activation.catalog(), role_plan) {
            Ok(value) => value,
            Err(error) => {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_tensor_touch_plan_failed:{error}");
                }
                return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
            }
        };
        (activation.catalog().catalog_sha256(), plan)
    };

    #[cfg(all(target_os = "linux", not(feature = "row-set-runtime")))]
    let (owner, owner_receipt, cached_decode_mode, mtp_runtime, native_owner_open_us) = {
        let binding = match activation.q4_runtime().cloned() {
            Some(value) => value,
            None => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
        };
        let mtp_runtime = activation.mtp_runtime().cloned();
        let body_variant =
            match lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::from_name(
                &binding.body_variant,
            ) {
                Ok(value) => value,
                Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
            };
        let component_sha256 = hex_digest(&binding.component_sha256);
        let config = Qwen35Q4NativeOwnerConfig {
            cuda_architecture: binding.cuda_architecture,
            component_artifact: binding.component_artifact,
            component_sha256,
            body_variant,
            cache_capacity_rows: binding.cache_capacity_rows,
            primary_kv_dtype: match lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::from_code(
                binding.primary_kv_dtype_code,
            ) {
                Ok(value) => value,
                Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
            },
            projection_threads: binding.projection_threads,
            rope_theta: binding.rope_theta,
            top_k: binding.top_k,
            rms_epsilon: binding.rms_epsilon,
            prompt_prefill_mode: binding.prompt_prefill_mode,
            input_rms_norm_mode: binding.input_rms_norm_mode,
            attention_input_mode: binding.attention_input_mode,
            output_head_mode: binding.output_head_mode,
            stream_label: "qwen36_q4_runtime_module".into(),
        };
        let native_owner_open_started = Instant::now();
        let guard = match CUDA_ACTIVATION_LOCK.lock() {
            Ok(value) => value,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        };
        #[cfg(not(any(feature = "candidate-32k-context", feature = "candidate-64k-context")))]
        let owner_result = open_qwen35_q4_native_owner(activation, config);
        #[cfg(feature = "candidate-32k-context")]
        let owner_result = open_qwen35_q4_native_owner_32k_candidate(activation, config);
        #[cfg(feature = "candidate-64k-context")]
        let owner_result = open_qwen35_q4_native_owner_64k_candidate(activation, config);
        let owner = match owner_result {
            Ok(value) => value,
            Err(error) => {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_native_owner_open_failed:{error}");
                }
                return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
            }
        };
        drop(guard);
        let native_owner_open_us = elapsed_us(native_owner_open_started);
        let owner_receipt = owner.receipt();
        (
            owner,
            owner_receipt,
            binding.cached_decode_mode,
            mtp_runtime,
            native_owner_open_us,
        )
    };
    #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
    let (row_set_owner, owner_receipt, cached_decode_mode, mtp_runtime, native_owner_open_us) = {
        let binding = match activation.q4_runtime().cloned() {
            Some(value) => value,
            None => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
        };
        let body_variant =
            match lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant::from_name(
                &binding.body_variant,
            ) {
                Ok(value) => value,
                Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
            };
        let config = Qwen35Q4NativeOwnerConfig {
            cuda_architecture: binding.cuda_architecture,
            component_artifact: binding.component_artifact,
            component_sha256: hex_digest(&binding.component_sha256),
            body_variant,
            cache_capacity_rows: binding.cache_capacity_rows,
            primary_kv_dtype: match lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::from_code(
                binding.primary_kv_dtype_code,
            ) {
                Ok(value) => value,
                Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
            },
            projection_threads: binding.projection_threads,
            rope_theta: binding.rope_theta,
            top_k: binding.top_k,
            rms_epsilon: binding.rms_epsilon,
            prompt_prefill_mode: binding.prompt_prefill_mode,
            input_rms_norm_mode: binding.input_rms_norm_mode,
            attention_input_mode: binding.attention_input_mode,
            output_head_mode: binding.output_head_mode,
            stream_label: "qwen36_q4_row_set_runtime_module".into(),
        };
        let native_owner_open_started = Instant::now();
        let guard = match CUDA_ACTIVATION_LOCK.lock() {
            Ok(value) => value,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        };
        let owner = match open_qwen35_q4_native_row_set_owner(activation, config) {
            Ok(value) => value,
            Err(error) => {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_native_row_set_owner_open_failed:{error}");
                }
                return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
            }
        };
        drop(guard);
        let owner_receipt = owner.receipt();
        (
            owner,
            owner_receipt,
            binding.cached_decode_mode,
            None::<Qwen35MtpRuntimeBinding>,
            elapsed_us(native_owner_open_started),
        )
    };
    #[cfg(not(target_os = "linux"))]
    let native_owner_open_us = 0;

    #[cfg(target_os = "linux")]
    let (
        mtp_sidecar,
        mtp_sidecar_receipt,
        mtp_sidecar_open_us,
        mtp_device_prewarm_receipt,
        mtp_device_prewarm_us,
    ) = match mtp_runtime.as_ref() {
        Some(binding) => {
            let started = Instant::now();
            let sidecar = match Qwen35MtpSidecar::open(Qwen35MtpSidecarConfig {
                model_id: MODEL_ID.into(),
                pack_root: binding.pack_root.clone(),
                admitted_manifest_sha256: binding.admitted_manifest_sha256,
                model_config_sha256: binding.model_config_sha256,
                tokenizer_sha256: binding.tokenizer_sha256,
                sources: binding.sources.clone(),
            }) {
                Ok(value) => value,
                Err(error) => {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_mtp_sidecar_activation_failed:{error}");
                    }
                    return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
                }
            };
            if sidecar.binding_sha256() != binding.expected_binding_sha256 {
                return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
            }
            let receipt = sidecar.receipt();
            let sidecar_open_us = elapsed_us(started);
            let prewarm_started = Instant::now();
            let guard = match CUDA_ACTIVATION_LOCK.lock() {
                Ok(value) => value,
                Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
            };
            let prewarm = match prewarm_qwen35_mtp_device_weights(&sidecar, &mtp_pre_fc_config()) {
                Ok(value) => value,
                Err(error) => {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_mtp_device_prewarm_failed:{error}");
                    }
                    return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
                }
            };
            drop(guard);
            if prewarm.get("ok").and_then(Value::as_bool) != Some(true)
                || prewarm.get("requested_projections").and_then(Value::as_u64) != Some(8)
            {
                return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
            }
            (
                Some(sidecar),
                receipt,
                sidecar_open_us,
                prewarm,
                elapsed_us(prewarm_started),
            )
        }
        None => (None, Value::Null, 0, Value::Null, 0),
    };
    #[cfg(not(target_os = "linux"))]
    let mtp_sidecar_open_us = 0;
    #[cfg(not(target_os = "linux"))]
    let mtp_device_prewarm_us = 0;

    let session = Box::new(Q4RuntimeSession {
        #[cfg(all(target_os = "linux", not(feature = "row-set-runtime")))]
        owner: Some(owner),
        #[cfg(all(target_os = "linux", not(feature = "row-set-runtime")))]
        conversation: None,
        #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
        row_set_owner: Some(row_set_owner),
        #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
        row_set_conversation: None,
        #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
        retained_parent_prefix: None,
        #[cfg(not(target_os = "linux"))]
        _activation: activation,
        #[cfg(target_os = "linux")]
        owner_receipt,
        #[cfg(target_os = "linux")]
        cached_decode_mode,
        #[cfg(target_os = "linux")]
        mtp_runtime,
        #[cfg(target_os = "linux")]
        mtp_sidecar,
        #[cfg(target_os = "linux")]
        mtp_sidecar_receipt,
        #[cfg(target_os = "linux")]
        mtp_device_prewarm_receipt,
        #[cfg(target_os = "linux")]
        tensor_touch_catalog_sha256,
        #[cfg(target_os = "linux")]
        tensor_touch_plan,
        configured_top_k,
        cancellation_epoch: AtomicU64::new(0),
        active_result: None,
        poisoned: false,
        session_create_us: elapsed_us(session_create_started),
        activation_open_us,
        native_owner_open_us,
        mtp_sidecar_open_us,
        mtp_device_prewarm_us,
        completed_work_units: 0,
        #[cfg(target_os = "linux")]
        activation_authority,
        #[cfg(target_os = "linux")]
        last_work_phase_a_epoch: 0,
    });
    unsafe { *session_out = Box::into_raw(session).cast() };
    LOKAI_RUNTIME_STATUS_OK
}

unsafe extern "C" fn execute_session(
    session: LokaiSessionHandleV1,
    request: *const LokaiExecuteRequestV1,
    result_out: *mut LokaiExecutionResultV1,
) -> i32 {
    if session.is_null()
        || request.is_null()
        || result_out.is_null()
        || !unsafe { (*request).is_well_formed() }
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    unsafe { *result_out = LokaiExecutionResultV1::empty() };
    let state = unsafe { &mut *session.cast::<Q4RuntimeSession>() };
    if state.cancellation_epoch.load(Ordering::Acquire) > 0 {
        return LOKAI_RUNTIME_STATUS_CANCELLED;
    }
    if state.poisoned || state.active_result.is_some() {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    let request = unsafe { &*request };
    let Some(work_contract) =
        (unsafe { bytes_from_abi(request.work_unit_contract, 4 * 1024 * 1024) })
    else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let work_contract_sha256: [u8; 32] = Sha256::digest(work_contract).into();
    if work_contract_sha256 != request.work_unit_contract_sha256 {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }

    #[cfg(target_os = "linux")]
    {
        let work_authority = match work_phase_a_authority(
            work_contract,
            &state.activation_authority,
            state.last_work_phase_a_epoch,
        ) {
            Ok(value) => value,
            Err(error) => {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_work_authority_failed:{error}");
                }
                return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
            }
        };
        if let Some(authority) = work_authority.as_ref() {
            state.last_work_phase_a_epoch = authority.phase_a_epoch;
        }
        state.poisoned = true;
        let started = Instant::now();
        let execution = match execute_q4_request(
            state,
            request,
            work_contract,
            work_contract_sha256,
            work_authority.as_ref(),
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let module_elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let mut receipt_value = execution.receipt;
        receipt_value["module_elapsed_ns"] = json!(module_elapsed_ns);
        let work_unit_ordinal = state.completed_work_units.saturating_add(1);
        receipt_value["work_unit_ordinal"] = json!(work_unit_ordinal);
        receipt_value["activation_amortized"] = json!(work_unit_ordinal > 1);
        receipt_value["activation_timing"] = json!({
            "clock": "host_monotonic",
            "session_create_us": state.session_create_us,
            "activation_open_us": state.activation_open_us,
            "native_owner_open_us": state.native_owner_open_us,
            "mtp_sidecar_open_us": state.mtp_sidecar_open_us,
            "mtp_device_prewarm_us": state.mtp_device_prewarm_us,
            "mtp_sidecar_session_owned": state.mtp_sidecar.is_some(),
            "mtp_device_weights_prewarmed": state.mtp_runtime.is_some(),
        });
        let receipt = match serde_json::to_vec(&receipt_value) {
            Ok(value) => value,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        };
        let token_bytes = execution
            .output_token_ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        let generated_token_ids_sha256 = Sha256::digest(&token_bytes).into();
        let receipt_sha256 = Sha256::digest(&receipt).into();
        state.active_result = Some(Q4ExecutionBuffers {
            output_token_ids: execution.output_token_ids,
            output_row_offsets: execution.output_row_offsets,
            receipt,
            topk_trace: execution.topk_trace,
            topk_trace_record_count: execution.topk_trace_record_count,
            topk_trace_sha256: execution.topk_trace_sha256,
            tensor_touch_trace: execution.tensor_touch_trace,
            tensor_touch_trace_record_count: execution.tensor_touch_trace_record_count,
            tensor_touch_trace_sha256: execution.tensor_touch_trace_sha256,
            traces: Vec::new(),
            generated_token_ids_sha256,
            receipt_sha256,
            module_elapsed_ns,
        });
        state.completed_work_units = work_unit_ordinal;
        state.poisoned = false;
        let active = state.active_result.as_mut().unwrap();
        if !active.topk_trace.is_empty() {
            active.traces.push(LokaiExecutionTraceV1 {
                header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
                trace_kind: LOKAI_EXECUTION_TRACE_KIND_TOPK,
                record_count: active.topk_trace_record_count,
                payload: LokaiBytesV1 {
                    ptr: active.topk_trace.as_ptr(),
                    len: active.topk_trace.len() as u64,
                },
                payload_sha256: active.topk_trace_sha256,
                reserved: [0; 4],
            });
        }
        if !active.tensor_touch_trace.is_empty() {
            active.traces.push(LokaiExecutionTraceV1 {
                header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
                trace_kind: LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
                record_count: active.tensor_touch_trace_record_count,
                payload: LokaiBytesV1 {
                    ptr: active.tensor_touch_trace.as_ptr(),
                    len: active.tensor_touch_trace.len() as u64,
                },
                payload_sha256: active.tensor_touch_trace_sha256,
                reserved: [0; 4],
            });
        }
        let mut extensions = [0u64; 8];
        if !active.traces.is_empty() {
            extensions[0] |= LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1;
            extensions[1] = active.traces.as_ptr() as usize as u64;
            extensions[2] = active.traces.len() as u64;
        }
        extensions[0] |= LOKAI_EXECUTION_RESULT_EXT_OUTPUT_ROW_OFFSETS_V1;
        extensions[3] = active.output_row_offsets.as_ptr() as usize as u64;
        extensions[4] = active.output_row_offsets.len() as u64;
        unsafe {
            *result_out = LokaiExecutionResultV1 {
                header: LokaiAbiHeaderV1::new::<LokaiExecutionResultV1>(),
                status: LOKAI_RUNTIME_STATUS_OK,
                reserved_i32: 0,
                output_token_ids: active.output_token_ids.as_ptr(),
                output_token_count: active.output_token_ids.len() as u64,
                receipt: LokaiBytesV1 {
                    ptr: active.receipt.as_ptr(),
                    len: active.receipt.len() as u64,
                },
                generated_token_ids_sha256: active.generated_token_ids_sha256,
                receipt_sha256: active.receipt_sha256,
                module_elapsed_ns: active.module_elapsed_ns,
                reserved: extensions,
            }
        };
        return LOKAI_RUNTIME_STATUS_OK;
    }
    #[cfg(not(target_os = "linux"))]
    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
struct Q4Execution {
    output_token_ids: Vec<u32>,
    output_row_offsets: Vec<u64>,
    receipt: Value,
    topk_trace: Vec<u8>,
    topk_trace_record_count: u64,
    topk_trace_sha256: [u8; 32],
    tensor_touch_trace: Vec<u8>,
    tensor_touch_trace_record_count: u64,
    tensor_touch_trace_sha256: [u8; 32],
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TopkLineageShape {
    logical_row_id: u64,
    physical_row: u64,
    record_count: u64,
    output_token_count: u64,
}

#[cfg(target_os = "linux")]
fn mtp_pre_fc_config() -> Qwen35MtpPreFcConfig {
    Qwen35MtpPreFcConfig {
        rms_epsilon: 1.0e-6,
        maximum_resident_bytes: 1024 * 1024 * 1024,
        reserve_bytes: 1024 * 1024 * 1024,
        source_chunk_bytes: 64 * 1024 * 1024,
    }
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
fn execute_q4_request(
    state: &mut Q4RuntimeSession,
    request: &LokaiExecuteRequestV1,
    work_contract: &[u8],
    work_contract_sha256: [u8; 32],
    work_authority: Option<&WorkPhaseAAuthority>,
) -> Result<Q4Execution, i32> {
    let supported_flags = LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS
        | LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
        | LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE
        | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN
        | LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256;
    let capture_topk = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE != 0;
    let capture_tensor_touch =
        request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE != 0;
    if request.execution_flags & !supported_flags != 0
        || request.execution_flags & LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN == 0
        || !(1..=MAXIMUM_LOGICAL_ROW_COUNT).contains(&request.input.row_count)
        || request.input.token_count < request.input.row_count as u64
        || request.input.token_ids.is_null()
        || request.input.row_offsets.is_null()
        || request.requested_steps == 0
        || request.requested_steps > request.maximum_steps
        || request.maximum_steps == 0
        || request.maximum_steps > MAXIMUM_STEPS
        || request.topk_trace_width > MAXIMUM_TOPK_TRACE_WIDTH
        || request.topk_trace_width > state.configured_top_k
        || (capture_topk && request.topk_trace_width == 0)
        || (!capture_topk && request.topk_trace_width != 0)
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let row_offsets = unsafe {
        slice::from_raw_parts(request.input.row_offsets, request.input.row_count as usize)
    };
    if row_offsets.first().copied() != Some(0)
        || row_offsets
            .last()
            .copied()
            .is_none_or(|offset| offset >= request.input.token_count)
        || row_offsets.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let session_contract = work_session_contract(work_contract)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let same_response_parent = same_response_parent_continuation(work_contract)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let semantic_interruption = semantic_interruption_transition(work_contract)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let lineage_composition = lineage_composition_contract(work_contract)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let concurrent_parent_start = matches!(
        (&lineage_composition, &session_contract),
        (
            LineageCompositionContract::OrientParentWithSpecialists { .. },
            WorkSessionContract::Start { .. }
        )
    );
    if (!matches!(&session_contract, WorkSessionContract::Independent)
        && request.input.row_count != 1
        && !concurrent_parent_start)
        || (same_response_parent
            && !matches!(&session_contract, WorkSessionContract::Append { .. }))
        || (semantic_interruption
            && (!matches!(&session_contract, WorkSessionContract::Append { .. })
                || same_response_parent
                || !matches!(&lineage_composition, LineageCompositionContract::None)))
        || !lineage_composition_session_compatible(&lineage_composition, &session_contract)
        || work_contract_requests_mtp(work_contract)?
    {
        return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
    }
    let input_tokens = unsafe {
        slice::from_raw_parts(request.input.token_ids, request.input.token_count as usize)
    };
    let prompts = row_offsets
        .iter()
        .enumerate()
        .map(|(row, &start)| {
            let end = row_offsets
                .get(row + 1)
                .copied()
                .unwrap_or(request.input.token_count);
            if end <= start || end > request.input.token_count {
                return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
            }
            let start =
                usize::try_from(start).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
            let end = usize::try_from(end).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
            Ok(input_tokens[start..end].to_vec())
        })
        .collect::<Result<Vec<_>, i32>>()?;
    match &lineage_composition {
        LineageCompositionContract::None => {
            if state.retained_parent_prefix.is_some() {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
            if matches!(&session_contract, WorkSessionContract::Append { .. })
                && state
                    .row_set_conversation
                    .as_ref()
                    .is_some_and(|conversation| conversation.concurrent_composition.is_some())
            {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
        }
        LineageCompositionContract::OrientParentWithSpecialists {
            parent_row_index,
            specialist_row_count,
            parent_prompt_token_ids_sha256,
            specialist_prompt_token_ids_sha256,
            ..
        } => {
            if state.retained_parent_prefix.is_some()
                || *parent_row_index != 0
                || prompts.len() != specialist_row_count.saturating_add(1)
                || prompts.len() < 2
                || prompts.len() > 4
                || specialist_prompt_token_ids_sha256.len() != *specialist_row_count
                || token_ids_sha256(&prompts[0]) != *parent_prompt_token_ids_sha256
                || prompts[1..]
                    .iter()
                    .zip(specialist_prompt_token_ids_sha256)
                    .any(|(prompt, expected)| token_ids_sha256(prompt) != expected.as_str())
            {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
        }
        LineageCompositionContract::AppendSpecialistEvidence {
            composition_id,
            parent_row_index,
            specialist_row_count,
            evidence_token_ids_sha256,
        } => {
            let conversation = state
                .row_set_conversation
                .as_ref()
                .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
            let retained = conversation
                .concurrent_composition
                .as_ref()
                .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
            if prompts.len() != 1
                || *parent_row_index != 0
                || retained.composition_id != *composition_id
                || retained.specialist_row_count != *specialist_row_count
                || token_ids_sha256(&prompts[0]) != *evidence_token_ids_sha256
            {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
        }
        LineageCompositionContract::Capture {
            prefix_token_count,
            prefix_token_ids_sha256,
            ..
        } => {
            if state.retained_parent_prefix.is_some()
                || prompts.len() < 2
                || *prefix_token_count == 0
                || prompts
                    .iter()
                    .any(|prompt| prompt.len() <= *prefix_token_count)
                || prompts[1..].iter().any(|prompt| {
                    prompt[..*prefix_token_count] != prompts[0][..*prefix_token_count]
                })
                || token_ids_sha256(&prompts[0][..*prefix_token_count]) != *prefix_token_ids_sha256
            {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
        }
        LineageCompositionContract::Resume {
            composition_id,
            prefix_token_count,
            prefix_token_ids_sha256,
            parent_suffix_token_ids_sha256,
        } => {
            let retained = state
                .retained_parent_prefix
                .as_ref()
                .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
            if prompts.len() != 1
                || retained.composition_id != *composition_id
                || retained.prefix_token_count != *prefix_token_count
                || retained.prefix_token_ids_sha256 != *prefix_token_ids_sha256
                || retained.checkpoint.cache_rows() as usize != *prefix_token_count
                || token_ids_sha256(&prompts[0]) != *parent_suffix_token_ids_sha256
            {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
        }
    }
    let append_cache_rows = match &session_contract {
        WorkSessionContract::Append {
            session_id,
            iteration,
        } => {
            let conversation = state
                .row_set_conversation
                .as_ref()
                .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
            if conversation.session_id != *session_id
                || conversation.iteration.saturating_add(1) != *iteration
            {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
            conversation
                .native_session
                .cache_rows()
                .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
                .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)? as usize
        }
        WorkSessionContract::Independent | WorkSessionContract::Start { .. } => 0,
    };
    let context_shape_valid = if let LineageCompositionContract::Resume {
        prefix_token_count, ..
    } = &lineage_composition
    {
        prefix_token_count
            .checked_add(prompts[0].len())
            .and_then(|rows| rows.checked_add(request.maximum_steps as usize))
            .is_some_and(|rows| rows <= MAXIMUM_CONTEXT_ROWS)
    } else if matches!(&session_contract, WorkSessionContract::Append { .. }) {
        let model_input_rows = if same_response_parent {
            0
        } else {
            prompts[0].len()
        };
        // Advancing the retained pending token produces the first decode
        // output, so ordinary appends have no net context adjustment. The
        // semantic seal inserts one additional synthetic stop-token row.
        let transition_context_adjustment =
            append_transition_context_adjustment(semantic_interruption);
        append_cache_rows
            .checked_add(transition_context_adjustment)
            .and_then(|rows| rows.checked_add(model_input_rows))
            .and_then(|rows| rows.checked_add(request.maximum_steps as usize))
            .is_some_and(|rows| rows <= MAXIMUM_CONTEXT_ROWS)
    } else {
        prompts.iter().all(|prompt| {
            prompt
                .len()
                .checked_add(request.maximum_steps as usize)
                .is_some_and(|rows| rows <= MAXIMUM_CONTEXT_ROWS)
        })
    };
    if !context_shape_valid {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let contract = completion_contract(work_contract, request.maximum_steps as usize, VOCAB_SIZE)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let adaptive_requested =
        request.execution_flags & LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS != 0;
    if adaptive_requested != contract.enabled {
        return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
    }
    let admitted_steps = if contract.enabled {
        request.maximum_steps as usize
    } else {
        request.requested_steps as usize
    };
    let reset_row_set_conversation = |state: &mut Q4RuntimeSession| -> Result<(), i32> {
        if let Some(conversation) = state.row_set_conversation.take() {
            let (_, owner, _) = conversation
                .native_session
                .finish_reusable()
                .map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_row_set_conversation_rearm_failed:{error}");
                    }
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
            state.row_set_owner = Some(owner);
        }
        Ok(())
    };
    if !matches!(&session_contract, WorkSessionContract::Append { .. }) {
        reset_row_set_conversation(state)?;
    }
    let mut specialist_evidence_transition = Value::Null;
    let mut semantic_interruption_seal = Value::Null;
    let (
        execution,
        owner_rearm,
        cross_request_kv_continuation,
        session_receipt,
        retained_parent_prefix,
        conversation_active,
    ) = if request.input.row_count > PHYSICAL_ROW_COUNT {
        if !matches!(&session_contract, WorkSessionContract::Independent)
            || !matches!(&lineage_composition, LineageCompositionContract::None)
            || state.retained_parent_prefix.is_some()
        {
            return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
        }
        let owner = state
            .row_set_owner
            .take()
            .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        let mut worker = owner.into_bounded_worker();
        let execution = worker
            .execute(&prompts, contract, admitted_steps, state.cached_decode_mode)
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_bounded_worker_failed:{error}");
                }
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        let wave_count = execution
            .receipt
            .get("wave_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let completed_waves_total = execution
            .receipt
            .get("completed_waves_total")
            .and_then(Value::as_u64)
            .unwrap_or(wave_count);
        state.row_set_owner = Some(
            worker
                .into_owner()
                .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?,
        );
        (
            execution,
            json!({
                "action": "retain_bounded_logical_row_owner",
                "logical_width": request.input.row_count,
                "physical_width": PHYSICAL_ROW_COUNT,
                "wave_count": wave_count,
                "completed_waves_total": completed_waves_total,
                "continuous_slot_refill": false,
            }),
            false,
            Value::Null,
            None::<Q4RetainedParentPrefix>,
            false,
        )
    } else {
        let (mut session, conversation_identity, retained_parent_prefix) = match &session_contract {
            WorkSessionContract::Append {
                session_id,
                iteration,
            } => {
                let conversation = state
                    .row_set_conversation
                    .take()
                    .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
                if conversation.session_id != *session_id
                    || conversation.iteration.saturating_add(1) != *iteration
                {
                    return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
                }
                let mut native_session = conversation.native_session;
                let transition = if matches!(
                    &lineage_composition,
                    LineageCompositionContract::AppendSpecialistEvidence { .. }
                ) {
                    native_session
                        .prepare_specialist_evidence_append(
                            &prompts[0],
                            contract,
                            admitted_steps,
                            state.cached_decode_mode,
                        )
                        .map(|receipt| {
                            specialist_evidence_transition = receipt;
                        })
                } else if same_response_parent {
                    native_session.prepare_same_response_continuation(
                        contract,
                        admitted_steps,
                        state.cached_decode_mode,
                    )
                } else if semantic_interruption {
                    native_session
                        .prepare_semantic_interruption_append(
                            &prompts[0],
                            contract,
                            admitted_steps,
                            state.cached_decode_mode,
                        )
                        .map(|receipt| {
                            semantic_interruption_seal = receipt;
                        })
                } else {
                    native_session.prepare_conversation_append(
                        &prompts[0],
                        contract,
                        admitted_steps,
                        state.cached_decode_mode,
                    )
                };
                transition.map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_row_set_conversation_append_failed:{error}");
                    }
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
                (native_session, Some((session_id.clone(), *iteration)), None)
            }
            WorkSessionContract::Start {
                session_id,
                iteration,
            } => {
                let owner = state
                    .row_set_owner
                    .take()
                    .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
                let logical_width = if concurrent_parent_start {
                    prompts.len()
                } else {
                    1
                };
                let native_session = owner
                    .into_session(contract, admitted_steps, logical_width)
                    .map_err(|error| {
                        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                            .is_some()
                        {
                            eprintln!("qwen36_q4_row_set_session_open_failed:{error}");
                        }
                        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                    })?;
                let retained_parent_prefix = if matches!(
                    &lineage_composition,
                    LineageCompositionContract::Resume { .. }
                ) {
                    state.retained_parent_prefix.take()
                } else {
                    None
                };
                (
                    native_session,
                    Some((session_id.clone(), *iteration)),
                    retained_parent_prefix,
                )
            }
            WorkSessionContract::Independent => {
                let owner = state
                    .row_set_owner
                    .take()
                    .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
                let native_session = owner
                    .into_session(contract, admitted_steps, prompts.len())
                    .map_err(|error| {
                        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                            .is_some()
                        {
                            eprintln!("qwen36_q4_row_set_session_open_failed:{error}");
                        }
                        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                    })?;
                let retained_parent_prefix = if matches!(
                    &lineage_composition,
                    LineageCompositionContract::Resume { .. }
                ) {
                    state.retained_parent_prefix.take()
                } else {
                    None
                };
                (native_session, None, retained_parent_prefix)
            }
        };
        if !matches!(&session_contract, WorkSessionContract::Append { .. }) {
            let prompt_result = match (&lineage_composition, retained_parent_prefix.as_ref()) {
                (LineageCompositionContract::OrientParentWithSpecialists { .. }, None) => {
                    session.execute_prompts(&prompts)
                }
                (
                    LineageCompositionContract::Capture {
                        composition_id,
                        prefix_token_count,
                        ..
                    },
                    None,
                ) => session.execute_prompts_retaining_shared_prefix(
                    &prompts,
                    *prefix_token_count,
                    composition_id,
                ),
                (LineageCompositionContract::Resume { .. }, Some(retained)) => session
                    .restore_retained_parent_prefix(&retained.checkpoint)
                    .and_then(|_| session.execute_prompts(&prompts)),
                (LineageCompositionContract::None, None) => session.execute_prompts(&prompts),
                _ => Err("qwen36_q4_lineage_composition_runtime_state_invalid".into()),
            };
            prompt_result.map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_row_set_prompt_failed:{error}");
                }
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        }
        session
            .execute_adaptive_decode_with_mode(state.cached_decode_mode)
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_row_set_decode_failed:{error}");
                }
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        let conversation_active = conversation_identity.is_some();
        let (execution, owner_rearm, cross_request_kv_continuation, session_receipt) =
            if let Some((session_id, iteration)) = conversation_identity {
                let (execution, concurrent_parent_retention) = if concurrent_parent_start {
                    session
                        .retain_parent_after_concurrent_wave()
                        .map_err(|error| {
                            if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                                .is_some()
                            {
                                eprintln!("qwen36_q4_parent_specialist_retention_failed:{error}");
                            }
                            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                        })?
                } else {
                    (session.snapshot_conversation_turn(), Value::Null)
                };
                let cache_rows = session
                    .cache_rows()
                    .map_err(|error| {
                        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                            .is_some()
                        {
                            eprintln!("qwen36_q4_row_set_conversation_cache_failed:{error}");
                        }
                        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                    })?
                    .ok_or_else(|| {
                        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                            .is_some()
                        {
                            eprintln!("qwen36_q4_row_set_conversation_cache_missing");
                        }
                        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                    })?;
                let conversation_turn = execution
                    .receipt
                    .get("conversation_turn")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                            .is_some()
                        {
                            eprintln!("qwen36_q4_row_set_conversation_turn_missing");
                        }
                        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                    })?;
                if conversation_turn != iteration {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!(
                    "qwen36_q4_row_set_conversation_turn_mismatch:{conversation_turn}!={iteration}"
                );
                    }
                    return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
                }
                let reused_rows = execution
                    .receipt
                    .get("context_rows_before_turn")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let (linear_device_states_reused, full_device_states_reused) =
                    retained_device_state_reuse_counts(&execution.receipt, reused_rows).map_err(
                        |error| {
                            if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                                .is_some()
                            {
                                eprintln!(
                                    "qwen36_q4_row_set_retained_state_receipt_failed:{error}"
                                );
                            }
                            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                        },
                    )?;
                let carried_terminal_rows = u64::from(
                    execution
                        .receipt
                        .get("carried_terminal_token_id")
                        .is_some_and(|value| !value.is_null()),
                );
                let carried_transition_rows = execution
                    .receipt
                    .get("carried_transition_rows")
                    .and_then(Value::as_u64)
                    .unwrap_or(carried_terminal_rows);
                let model_input_rows = if same_response_parent {
                    0
                } else {
                    prompts[0].len() as u64
                };
                let appended_rows = model_input_rows.saturating_add(carried_transition_rows);
                let session_id_sha256: [u8; 32] = Sha256::digest(session_id.as_bytes()).into();
                let session_id_sha256 = hex_digest(&session_id_sha256);
                let concurrent_composition = match &lineage_composition {
                    LineageCompositionContract::OrientParentWithSpecialists {
                        composition_id,
                        specialist_row_count,
                        ..
                    } => Some(Q4ConcurrentParentComposition {
                        composition_id: composition_id.clone(),
                        specialist_row_count: *specialist_row_count,
                    }),
                    LineageCompositionContract::AppendSpecialistEvidence { .. } => None,
                    _ => state
                        .row_set_conversation
                        .as_ref()
                        .and_then(|conversation| conversation.concurrent_composition.clone()),
                };
                state.row_set_conversation = Some(Q4RowSetConversationState {
                    session_id: session_id.clone(),
                    iteration,
                    native_session: session,
                    concurrent_composition,
                });
                (
                    execution,
                    json!({
                        "action": if concurrent_parent_start {
                            "retain_parent_retire_specialists"
                        } else {
                            "retain_conversation"
                        },
                        "cache_rows": cache_rows,
                        "session_id_sha256": session_id_sha256.clone(),
                        "iteration": iteration,
                        "concurrent_parent_retention": concurrent_parent_retention,
                    }),
                    true,
                    json!({
                        "mode": if iteration == 1 { "start" } else { "append" },
                        "iteration": iteration,
                        "session_id_sha256": session_id_sha256,
                        "cache_rows": cache_rows,
                        "reused_rows": reused_rows,
                        "appended_rows": appended_rows,
                        "avoided_cold_prefill_rows": reused_rows,
                        "linear_attention_device_states_reused": linear_device_states_reused,
                        "full_attention_device_states_reused": full_device_states_reused,
                        "carried_terminal_rows": carried_terminal_rows,
                        "carried_transition_rows": carried_transition_rows,
                        "stored_for_next_turn": true,
                        "status": "retained_exact_native_state",
                    }),
                )
            } else {
                let retained_capture = if matches!(
                    &lineage_composition,
                    LineageCompositionContract::Capture { .. }
                ) {
                    session.take_retained_prefix_checkpoint()
                } else {
                    None
                };
                let (execution, owner, owner_rearm) =
                    session.finish_reusable().map_err(|error| {
                        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                            .is_some()
                        {
                            eprintln!("qwen36_q4_row_set_rearm_failed:{error}");
                        }
                        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                    })?;
                state.row_set_owner = Some(owner);
                if let (
                    LineageCompositionContract::Capture {
                        composition_id,
                        prefix_token_count,
                        prefix_token_ids_sha256,
                    },
                    Some((checkpoint, capture_receipt)),
                ) = (&lineage_composition, retained_capture)
                {
                    state.retained_parent_prefix = Some(Q4RetainedParentPrefix {
                        composition_id: composition_id.clone(),
                        prefix_token_count: *prefix_token_count,
                        prefix_token_ids_sha256: prefix_token_ids_sha256.clone(),
                        checkpoint,
                        capture_receipt,
                    });
                } else if matches!(
                    &lineage_composition,
                    LineageCompositionContract::Capture { .. }
                ) {
                    return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
                }
                (execution, json!(owner_rearm), false, Value::Null)
            };
        (
            execution,
            owner_rearm,
            cross_request_kv_continuation,
            session_receipt,
            retained_parent_prefix,
            conversation_active,
        )
    };
    if execution
        .rows
        .iter()
        .any(|row| row.generated_token_ids.is_empty())
    {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }
    let mut output_token_ids = Vec::new();
    let mut output_row_offsets = Vec::with_capacity(execution.rows.len());
    let mut token_trace = Vec::new();
    let mut topk_lineage_shapes = Vec::with_capacity(execution.rows.len());
    let mut topk_row_record_counts = Vec::with_capacity(execution.rows.len());
    for row in &execution.rows {
        output_row_offsets.push(output_token_ids.len() as u64);
        output_token_ids.extend_from_slice(&row.generated_token_ids);
        token_trace.extend_from_slice(&row.token_trace);
        topk_row_record_counts.push(if capture_topk {
            row.token_trace.len() as u64
        } else {
            0
        });
        if capture_topk {
            let physical_row = row
                .receipt
                .get("physical_row")
                .and_then(Value::as_u64)
                .unwrap_or(row.row as u64);
            topk_lineage_shapes.push(TopkLineageShape {
                logical_row_id: row.row as u64,
                physical_row,
                record_count: row.token_trace.len() as u64,
                output_token_count: row.generated_token_ids.len() as u64,
            });
        }
    }
    let topk_lineage_index = if capture_topk {
        build_topk_lineage_index(&topk_lineage_shapes)
            .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
    } else {
        json!({
            "schema_version": "lokai.topk_trace.lineage_index.v1",
            "captured": false,
            "record_order": "row_major",
            "total_record_count": 0,
            "total_output_token_count": 0,
            "spans": [],
        })
    };
    let topk_trace = if capture_topk {
        build_topk_trace(request.topk_trace_width, work_contract_sha256, &token_trace)
            .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
    } else {
        Vec::new()
    };
    let topk_trace_sha256 = if topk_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&topk_trace).into()
    };
    let topk_trace_record_count = if capture_topk {
        token_trace.len() as u64
    } else {
        0
    };
    let topk_trace_sidecar_enqueued = !topk_trace.is_empty()
        && lokai_runtime_core::emit_execution_trace_payload(
            LOKAI_EXECUTION_TRACE_KIND_TOPK,
            topk_trace_record_count,
            &topk_trace,
            topk_trace_sha256,
        );
    let tensor_touch_capture =
        capture_q4_tensor_touch(state, &execution.receipt, capture_tensor_touch)?;
    let execution_trace_sidecar_stats = lokai_runtime_core::execution_trace_file_stats();
    let row_set_receipt = bind_row_set_receipt_lineages(execution.receipt, &topk_row_record_counts)
        .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let receipt = json!({
        "schema_version": "lokai.qwen36.q4_row_set_runtime_module.execution.v1",
        "module_id": QWEN36_Q4_CUDA_RUNTIME_MODULE_IDENTITY,
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "input_token_count": input_tokens.len(),
        "model_input_token_count": if same_response_parent { 0 } else { input_tokens.len() },
        "effective_input_token_count": if same_response_parent {
            1
        } else {
            input_tokens.len()
        },
        "same_response_parent_continuation": same_response_parent,
        "transport_input_tokens_ignored": if same_response_parent { input_tokens.len() } else { 0 },
        "pending_token_injected": same_response_parent,
        "continuation_append": matches!(&session_contract, WorkSessionContract::Append { .. }),
        "lineage_composition": lineage_composition_receipt(
            &lineage_composition,
            retained_parent_prefix.as_ref(),
            state.retained_parent_prefix.as_ref(),
        ),
        "specialist_evidence_transition": specialist_evidence_transition,
        "semantic_interruption_seal": semantic_interruption_seal,
        "work_unit_contract_sha256": hex_digest(&work_contract_sha256),
        "phase_a_work_authority": work_authority.map(|authority| json!({
            "request_id": authority.request_id,
            "phase_a_epoch": authority.phase_a_epoch,
            "capability_route_receipt_sha256": authority.capability_route_receipt_sha256,
            "authority_sha256": hex_digest(&authority.authority_sha256),
        })),
        "per_work_phase_a_authority_reseal": work_authority.is_some(),
        "logical_width": execution.rows.len(),
        "physical_width": PHYSICAL_ROW_COUNT,
        "logical_scheduler": if request.input.row_count > PHYSICAL_ROW_COUNT {
            "bounded_physical_waves"
        } else {
            "single_physical_wave"
        },
        "logical_wave_count": row_set_receipt.get("wave_count").and_then(Value::as_u64).unwrap_or(1),
        "continuous_slot_refill": false,
        "output_row_offsets": output_row_offsets,
        "row_generated_token_counts": execution.rows.iter().map(|row| row.generated_token_ids.len()).collect::<Vec<_>>(),
        "row_wardens": execution.rows.iter().map(|row| row.warden.clone()).collect::<Vec<_>>(),
        "row_set": row_set_receipt,
        "owner_rearm": owner_rearm,
        "owner_activation": state.owner_receipt,
        "cross_request_kv_continuation": cross_request_kv_continuation,
        "conversation_session": session_receipt,
        "topk_trace": {
            "captured": capture_topk,
            "schema_version": if capture_topk { "lokai.topk_trace.v1" } else { "" },
            "record_order": "row_major",
            "width": if capture_topk { request.topk_trace_width } else { 0 },
            "record_count": topk_trace_record_count,
            "byte_count": topk_trace.len(),
            "sha256": if capture_topk { hex_digest(&topk_trace_sha256) } else { String::new() },
            "training_signal_class": "live_top2_parity_only",
            "teacher_target_eligible": false,
            "lineage_index": topk_lineage_index,
            "native_binary_sidecar_enqueued": topk_trace_sidecar_enqueued,
        },
        "tensor_touch_trace": tensor_touch_capture.receipt(),
        "execution_trace_sidecar": {
            "schema_version": "lokai.execution_trace_binary_direct.v1",
            "configured": lokai_runtime_core::execution_trace_file_path_raw().is_some(),
            "writer": "lokai_runtime_core_async_binary_v1",
            "json_payloads": false,
            "write_count": execution_trace_sidecar_stats.0,
            "async_enqueued": execution_trace_sidecar_stats.1,
            "async_backpressure": execution_trace_sidecar_stats.2,
            "async_disconnected": execution_trace_sidecar_stats.3,
        },
        "independent_rows_only": false,
        "independent_rows_supported": true,
        "conversation_logical_width_one": true,
        "conversation_active": conversation_active,
        "terminal_sources_shared": true,
        "native_prompt_embedding": true,
        "native_token_loop": true,
        "python_hotpath_required": false,
        "monolith_callback": false,
        "torch_used": false,
        "production_admission": false,
    });
    Ok(Q4Execution {
        output_token_ids,
        output_row_offsets,
        receipt,
        topk_trace,
        topk_trace_record_count,
        topk_trace_sha256,
        tensor_touch_trace: tensor_touch_capture.trace,
        tensor_touch_trace_record_count: tensor_touch_capture.record_count,
        tensor_touch_trace_sha256: tensor_touch_capture.trace_sha256,
    })
}

#[cfg(any(all(target_os = "linux", not(feature = "row-set-runtime")), test))]
fn projected_initial_session_context_rows(
    prompt_rows: usize,
    maximum_steps: usize,
    continuation_enabled: bool,
) -> Option<usize> {
    prompt_rows
        .checked_sub(1)
        .and_then(|rows| rows.checked_add(maximum_steps))
        .and_then(|rows| rows.checked_add(usize::from(continuation_enabled)))
}

#[cfg(all(target_os = "linux", not(feature = "row-set-runtime")))]
fn execute_q4_request(
    state: &mut Q4RuntimeSession,
    request: &LokaiExecuteRequestV1,
    work_contract: &[u8],
    work_contract_sha256: [u8; 32],
    work_authority: Option<&WorkPhaseAAuthority>,
) -> Result<Q4Execution, i32> {
    let supported_flags = LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS
        | LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
        | LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE
        | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN
        | LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256;
    let capture_topk = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE != 0;
    let capture_tensor_touch =
        request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE != 0;
    if request.execution_flags & !supported_flags != 0
        || request.execution_flags & LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN == 0
        || request.input.row_count != 1
        || request.input.token_count == 0
        || request.input.token_ids.is_null()
        || request.input.row_offsets.is_null()
        || request.requested_steps == 0
        || request.requested_steps > request.maximum_steps
        || request.maximum_steps == 0
        || request.maximum_steps > MAXIMUM_STEPS
        || request.topk_trace_width > MAXIMUM_TOPK_TRACE_WIDTH
        || request.topk_trace_width > state.configured_top_k
        || (capture_topk && request.topk_trace_width == 0)
        || (!capture_topk && request.topk_trace_width != 0)
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let row_offsets = unsafe {
        slice::from_raw_parts(request.input.row_offsets, request.input.row_count as usize)
    };
    if row_offsets != [0] {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let input_tokens = unsafe {
        slice::from_raw_parts(request.input.token_ids, request.input.token_count as usize)
    };
    let session_contract = work_session_contract(work_contract)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let same_response_parent = same_response_parent_continuation(work_contract)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let semantic_interruption = semantic_interruption_transition(work_contract)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    if (same_response_parent && !matches!(&session_contract, WorkSessionContract::Append { .. }))
        || (semantic_interruption
            && (!matches!(&session_contract, WorkSessionContract::Append { .. })
                || same_response_parent))
    {
        return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
    }
    let append_cache_rows = match &session_contract {
        WorkSessionContract::Append {
            session_id,
            iteration,
        } => {
            let conversation = state
                .conversation
                .as_ref()
                .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
            if conversation.session_id != *session_id
                || conversation.iteration.saturating_add(1) != *iteration
            {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
            conversation
                .native_session
                .cache_rows()
                .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)? as usize
        }
        WorkSessionContract::Independent | WorkSessionContract::Start { .. } => 0,
    };
    let contract = completion_contract(work_contract, request.maximum_steps as usize, VOCAB_SIZE)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let maximum_rows = if matches!(&session_contract, WorkSessionContract::Append { .. }) {
        let model_input_rows = if same_response_parent {
            0
        } else {
            input_tokens.len()
        };
        append_cache_rows
            .checked_add(append_transition_context_adjustment(semantic_interruption))
            .and_then(|rows| rows.checked_add(model_input_rows))
            .and_then(|rows| rows.checked_add(request.maximum_steps as usize))
    } else {
        projected_initial_session_context_rows(
            input_tokens.len(),
            request.maximum_steps as usize,
            contract.continuation_enabled,
        )
    }
    .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    if maximum_rows > MAXIMUM_CONTEXT_ROWS {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let adaptive_requested =
        request.execution_flags & LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS != 0;
    if adaptive_requested != contract.enabled {
        return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
    }
    let mtp_policy = match state.mtp_runtime.as_ref() {
        Some(binding) => Qwen35MtpExecutionPolicy::from_work_contract(
            work_contract,
            &binding.policy_id,
            binding.draft_depth as usize,
        )
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?,
        None => {
            if work_contract_requests_mtp(work_contract)? {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
            None
        }
    };
    if mtp_policy.is_some()
        && (!contract.enabled
            || state.mtp_runtime.is_none()
            || request.maximum_steps < 4
            || !matches!(&session_contract, WorkSessionContract::Independent))
    {
        return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
    }
    let admitted_steps = if contract.enabled {
        request.maximum_steps as usize
    } else {
        request.requested_steps as usize
    };
    let reset_conversation_owner = |state: &mut Q4RuntimeSession| -> Result<(), i32> {
        if let Some(conversation) = state.conversation.take() {
            let (_, owner, _) = conversation
                .native_session
                .finish_reusable()
                .map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_conversation_rearm_failed:{error}");
                    }
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
            state.owner = Some(owner);
        }
        Ok(())
    };
    if !matches!(&session_contract, WorkSessionContract::Append { .. }) {
        reset_conversation_owner(state)?;
    }
    let mut semantic_interruption_seal = Value::Null;
    let (mut native_session, conversation_identity) = match &session_contract {
        WorkSessionContract::Append {
            session_id,
            iteration,
        } => {
            let conversation = state
                .conversation
                .take()
                .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
            if conversation.session_id != *session_id
                || conversation.iteration.saturating_add(1) != *iteration
            {
                return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
            }
            let mut native_session = conversation.native_session;
            let transition = if same_response_parent {
                native_session.prepare_same_response_continuation(
                    contract,
                    admitted_steps,
                    state.cached_decode_mode,
                )
            } else if semantic_interruption {
                native_session
                    .prepare_semantic_interruption_append(
                        input_tokens,
                        contract,
                        admitted_steps,
                        state.cached_decode_mode,
                    )
                    .map(|receipt| {
                        semantic_interruption_seal = receipt;
                    })
            } else {
                native_session.prepare_conversation_append(
                    input_tokens,
                    contract,
                    admitted_steps,
                    state.cached_decode_mode,
                )
            };
            transition.map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_conversation_append_failed:{error}");
                }
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
            (native_session, Some((session_id.clone(), *iteration)))
        }
        WorkSessionContract::Start {
            session_id,
            iteration,
        } => {
            let owner = state
                .owner
                .take()
                .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
            let native_session = owner
                .into_session(contract, admitted_steps)
                .map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_native_session_open_failed:{error}");
                    }
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
            (native_session, Some((session_id.clone(), *iteration)))
        }
        WorkSessionContract::Independent => {
            let owner = state
                .owner
                .take()
                .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
            let native_session = owner
                .into_session(contract, admitted_steps)
                .map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_native_session_open_failed:{error}");
                    }
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
            (native_session, None)
        }
    };
    if std::env::var("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DEVICE_PROFILE")
        .ok()
        .as_deref()
        == Some("1")
    {
        native_session
            .enable_decode_device_profile_for_validation()
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_native_device_profile_failed:{error}");
                }
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
    }
    let mtp_sidecar_receipt = if mtp_policy.is_some() {
        state.mtp_sidecar_receipt.clone()
    } else {
        Value::Null
    };
    if let Some(policy) = mtp_policy.as_ref() {
        let binding = state
            .mtp_runtime
            .as_ref()
            .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
        if binding.mode != "prompt_boundary_once"
            || binding.draft_depth as usize != policy.draft_depth
            || binding.full_lifecycle_speed_qualified
            || binding.production_admission
            || native_session.receipt()["prompt_prefill_mode"]
                != Qwen35Q4PromptPrefillMode::BlockMajorExact.as_str()
        {
            return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
        }
        let sidecar = state
            .mtp_sidecar
            .as_ref()
            .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
        if sidecar.binding_sha256() != binding.expected_binding_sha256 {
            return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
        }
        native_session
            .execute_prompt_boundary_mtp_adaptive_decode(
                input_tokens,
                &sidecar,
                &mtp_pre_fc_config(),
                policy.draft_depth,
                state.cached_decode_mode,
            )
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_native_mtp_decode_failed:{error}");
                }
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
    } else {
        if !matches!(&session_contract, WorkSessionContract::Append { .. }) {
            native_session
                .execute_prompt(input_tokens)
                .map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_native_prompt_failed:{error}");
                    }
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
        }
        native_session
            .execute_adaptive_decode_with_mode_interruptible(state.cached_decode_mode, || {
                state.cancellation_epoch.load(Ordering::Acquire) > 0
            })
            .map_err(|error| {
                if state.cancellation_epoch.load(Ordering::Acquire) > 0 {
                    return LOKAI_RUNTIME_STATUS_CANCELLED;
                }
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("qwen36_q4_native_decode_failed:{error}");
                }
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
    }
    let (execution, owner_rearm, cross_request_kv_continuation, session_receipt) =
        if let Some((session_id, iteration)) = conversation_identity {
            let execution = native_session.snapshot_conversation_turn();
            let cache_rows = native_session.cache_rows();
            let conversation_turn = execution
                .receipt
                .get("conversation_turn")
                .and_then(Value::as_u64)
                .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
            if conversation_turn != iteration {
                return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
            }
            let reused_rows = execution
                .receipt
                .get("context_rows_before_turn")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let (linear_device_states_reused, full_device_states_reused) =
                retained_device_state_reuse_counts(&execution.receipt, reused_rows).map_err(
                    |error| {
                        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                            .is_some()
                        {
                            eprintln!("qwen36_q4_retained_state_receipt_failed:{error}");
                        }
                        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                    },
                )?;
            let carried_terminal_rows = u64::from(
                execution
                    .receipt
                    .get("carried_terminal_token_advanced")
                    .and_then(Value::as_bool)
                    == Some(true),
            );
            let carried_transition_rows =
                carried_terminal_rows.saturating_add(u64::from(semantic_interruption));
            let appended_rows = conversation_appended_rows(
                input_tokens.len() as u64,
                carried_transition_rows,
                same_response_parent,
            );
            let session_id_sha256: [u8; 32] = Sha256::digest(session_id.as_bytes()).into();
            let session_id_sha256 = hex_digest(&session_id_sha256);
            state.conversation = Some(Q4ConversationState {
                session_id: session_id.clone(),
                iteration,
                native_session,
            });
            (
                execution,
                json!({
                    "action": "retain_conversation",
                    "cache_rows": cache_rows,
                    "session_id_sha256": session_id_sha256.clone(),
                    "iteration": iteration,
                }),
                true,
                json!({
                    "mode": if iteration == 1 { "start" } else { "append" },
                    "iteration": iteration,
                    "session_id_sha256": session_id_sha256,
                    "cache_rows": cache_rows,
                    "reused_rows": reused_rows,
                    "appended_rows": appended_rows,
                    "avoided_cold_prefill_rows": reused_rows,
                    "linear_attention_device_states_reused": linear_device_states_reused,
                    "full_attention_device_states_reused": full_device_states_reused,
                    "carried_terminal_rows": carried_terminal_rows,
                    "carried_transition_rows": carried_transition_rows,
                    "stored_for_next_turn": true,
                    "status": "retained_exact_native_state",
                }),
            )
        } else {
            let (execution, owner, owner_rearm) =
                native_session.finish_reusable().map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("qwen36_q4_native_owner_rearm_failed:{error}");
                    }
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
            state.owner = Some(owner);
            (execution, owner_rearm, false, Value::Null)
        };
    if execution.generated_token_ids.is_empty() {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }
    let topk_trace = if capture_topk {
        build_topk_trace(
            request.topk_trace_width,
            work_contract_sha256,
            &execution.token_trace,
        )
        .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
    } else {
        Vec::new()
    };
    let topk_trace_sha256 = if topk_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&topk_trace).into()
    };
    let topk_trace_record_count = if capture_topk {
        execution.token_trace.len() as u64
    } else {
        0
    };
    let topk_trace_sidecar_enqueued = !topk_trace.is_empty()
        && lokai_runtime_core::emit_execution_trace_payload(
            LOKAI_EXECUTION_TRACE_KIND_TOPK,
            topk_trace_record_count,
            &topk_trace,
            topk_trace_sha256,
        );
    let tensor_touch_capture =
        capture_q4_tensor_touch(state, &execution.receipt, capture_tensor_touch)?;
    let execution_trace_sidecar_stats = lokai_runtime_core::execution_trace_file_stats();
    let warden_receipt = execution
        .receipt
        .get("warden")
        .cloned()
        .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let activation_identity_sha256 = hex_digest(&state.activation_authority.identity_sha256);
    let receipt = json!({
        "schema_version": "lokai.qwen36.q4.native_module_execution.v1",
        "owner": "lokai_model_qwen36_q4_module",
        "runtime_path_id": RUNTIME_PATH_ID,
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "input_token_count": input_tokens.len(),
        "model_input_token_count": if same_response_parent { 0 } else { input_tokens.len() },
        "effective_input_token_count": if same_response_parent {
            usize::from(execution.receipt.get("carried_terminal_token_advanced").and_then(Value::as_bool) == Some(true))
        } else {
            input_tokens.len()
        },
        "same_response_parent_continuation": same_response_parent,
        "transport_input_tokens_ignored": if same_response_parent { input_tokens.len() } else { 0 },
        "pending_token_injected": same_response_parent
            && execution.receipt.get("carried_terminal_token_advanced").and_then(Value::as_bool) == Some(true),
        "continuation_append": matches!(&session_contract, WorkSessionContract::Append { .. }),
        "semantic_interruption_seal": semantic_interruption_seal,
        "output_token_count": execution.generated_token_ids.len(),
        "requested_steps": request.requested_steps,
        "maximum_steps": request.maximum_steps,
        "work_unit_contract_sha256": hex_digest(&work_contract_sha256),
        "activation_owner": state.owner_receipt,
        "warden": warden_receipt,
        "execution": execution.receipt,
        "owner_rearm": owner_rearm,
        "conversation_session": session_receipt,
        "cached_decode_mode": state.cached_decode_mode.as_str(),
        "mtp_execution": {
            "requested": mtp_policy.is_some(),
            "executed": mtp_policy.is_some(),
            "effective": mtp_policy.is_some(),
            "activation_bound": state.mtp_runtime.is_some(),
            "sidecar_session_owned": state.mtp_sidecar.is_some(),
            "device_weights_prewarmed": state.mtp_runtime.is_some(),
            "device_prewarm": if state.mtp_runtime.is_some() { state.mtp_device_prewarm_receipt.clone() } else { Value::Null },
            "qualification_scope": if mtp_policy.is_some() { "architecture_and_exactness_only" } else { "not_requested" },
            "component_qualified": mtp_policy.is_some(),
            "full_lifecycle_speed_qualified": false,
            "promotion_eligible": false,
            "production_admission": false,
            "policy": mtp_policy.as_ref().map(Qwen35MtpExecutionPolicy::as_json),
            "sidecar": mtp_sidecar_receipt,
            "ordinary_decode_preserved_when_absent": true,
        },
        "topk_trace": {
            "captured": capture_topk,
            "schema_version": if capture_topk { "lokai.topk_trace.v1" } else { "" },
            "width": if capture_topk { request.topk_trace_width } else { 0 },
            "record_count": topk_trace_record_count,
            "byte_count": topk_trace.len(),
            "sha256": if capture_topk { hex_digest(&topk_trace_sha256) } else { String::new() },
            "transport": if capture_topk { "abi_result_binary_extension" } else { "none" },
            "native_binary_sidecar_enqueued": topk_trace_sidecar_enqueued,
        },
        "tensor_touch_trace": tensor_touch_capture.receipt(),
        "execution_trace_sidecar": {
            "schema_version": "lokai.execution_trace_binary_direct.v1",
            "configured": lokai_runtime_core::execution_trace_file_path_raw().is_some(),
            "writer": "lokai_runtime_core_async_binary_v1",
            "json_payloads": false,
            "write_count": execution_trace_sidecar_stats.0,
            "async_enqueued": execution_trace_sidecar_stats.1,
            "async_backpressure": execution_trace_sidecar_stats.2,
            "async_disconnected": execution_trace_sidecar_stats.3,
        },
        "single_work_unit_per_activated_owner": false,
        "reusable_sequential_owner": true,
        "reuse_scope": if work_authority.is_some() {
            "immutable_activation_with_per_work_phase_a_reseal"
        } else {
            "activation_bound_independent_work_units"
        },
        "cross_request_kv_continuation": cross_request_kv_continuation,
        "per_work_phase_a_authority_reseal": work_authority.is_some(),
        "activation_authority": {
            "identity_sha256": activation_identity_sha256,
            "runtime_payload_sha256": state.activation_authority.runtime_payload_sha256,
            "route_binding_sha256": state.activation_authority.route_binding_sha256,
            "hardware_snapshot_sha256": state.activation_authority.hardware_snapshot_sha256,
            "runtime_path_admission_sha256": state.activation_authority.runtime_path_admission_sha256,
        },
        "phase_a_work_authority": work_authority.map(|authority| json!({
            "schema_version": PHASE_A_WORK_AUTHORITY_SCHEMA_V1,
            "request_id": authority.request_id,
            "phase_a_epoch": authority.phase_a_epoch,
            "capability_route_receipt_sha256": authority.capability_route_receipt_sha256,
            "authority_sha256": hex_digest(&authority.authority_sha256),
            "activation_identity_sha256": activation_identity_sha256,
            "replay_guard": "strictly_increasing_session_epoch",
        })),
        "result_release_required_before_next_work_unit": true,
        "native_prompt_embedding": true,
        "native_token_loop": true,
        "python_hotpath_required": false,
        "monolith_callback": false,
        "torch_used": false,
        "production_admission": false,
    });
    Ok(Q4Execution {
        output_token_ids: execution.generated_token_ids,
        output_row_offsets: vec![0],
        receipt,
        topk_trace,
        topk_trace_record_count,
        topk_trace_sha256,
        tensor_touch_trace: tensor_touch_capture.trace,
        tensor_touch_trace_record_count: tensor_touch_capture.record_count,
        tensor_touch_trace_sha256: tensor_touch_capture.trace_sha256,
    })
}

#[cfg(target_os = "linux")]
fn build_topk_trace(
    trace_width: u32,
    work_contract_sha256: [u8; 32],
    records: &[Qwen35Q4TokenTrace],
) -> Result<Vec<u8>, String> {
    if records.is_empty() || !(1..=MAXIMUM_TOPK_TRACE_WIDTH).contains(&trace_width) {
        return Err("qwen36_q4_module_topk_trace_invalid".into());
    }
    let width = trace_width as usize;
    if records.iter().any(|record| {
        record.topk_ids.len() < width
            || record.topk_values.len() < width
            || record.topk_ids.first().copied() != Some(record.token_id)
    }) {
        return Err("qwen36_q4_module_topk_record_invalid".into());
    }
    let record_bytes = 16usize
        .checked_add(width * 8)
        .ok_or_else(|| "qwen36_q4_module_topk_record_overflow".to_string())?;
    let payload_bytes = records
        .len()
        .checked_mul(record_bytes)
        .ok_or_else(|| "qwen36_q4_module_topk_payload_overflow".to_string())?;
    let mut trace = Vec::with_capacity(64 + payload_bytes);
    trace.extend_from_slice(b"LKTOPK1\0");
    trace.extend_from_slice(&1u32.to_le_bytes());
    trace.extend_from_slice(&trace_width.to_le_bytes());
    trace.extend_from_slice(&(records.len() as u64).to_le_bytes());
    trace.extend_from_slice(&work_contract_sha256);
    trace.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    for (step, record) in records.iter().enumerate() {
        trace.extend_from_slice(&(step as u32).to_le_bytes());
        trace.extend_from_slice(&record.token_id.to_le_bytes());
        trace.extend_from_slice(&record.nonfinite_count.to_le_bytes());
        for (index, value) in record.topk_ids.iter().zip(&record.topk_values).take(width) {
            trace.extend_from_slice(&index.to_le_bytes());
            trace.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(trace)
}

#[cfg(target_os = "linux")]
fn build_topk_lineage_index(shapes: &[TopkLineageShape]) -> Result<Value, String> {
    if shapes.is_empty() {
        return Err("qwen36_q4_row_set_topk_lineage_index_empty".into());
    }
    let mut record_cursor = 0u64;
    let mut output_cursor = 0u64;
    let mut spans = Vec::with_capacity(shapes.len());
    for shape in shapes {
        if shape.record_count != shape.output_token_count {
            return Err("qwen36_q4_row_set_topk_lineage_count_mismatch".into());
        }
        let record_end = record_cursor
            .checked_add(shape.record_count)
            .ok_or_else(|| "qwen36_q4_row_set_topk_lineage_record_overflow".to_string())?;
        let output_end = output_cursor
            .checked_add(shape.output_token_count)
            .ok_or_else(|| "qwen36_q4_row_set_topk_lineage_output_overflow".to_string())?;
        spans.push(json!({
            "logical_row_id": shape.logical_row_id,
            "physical_row": shape.physical_row,
            "record_start": record_cursor,
            "record_count": shape.record_count,
            "record_end_exclusive": record_end,
            "output_token_offset": output_cursor,
            "output_token_count": shape.output_token_count,
        }));
        record_cursor = record_end;
        output_cursor = output_end;
    }
    Ok(json!({
        "schema_version": "lokai.topk_trace.lineage_index.v1",
        "captured": true,
        "record_order": "row_major",
        "total_record_count": record_cursor,
        "total_output_token_count": output_cursor,
        "spans": spans,
    }))
}

#[cfg(target_os = "linux")]
fn bind_row_set_receipt_lineages(
    mut receipt: Value,
    topk_record_counts: &[u64],
) -> Result<Value, String> {
    let rows = receipt
        .get_mut("rows")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "qwen36_q4_row_set_receipt_rows_missing".to_string())?;
    if rows.len() != topk_record_counts.len() {
        return Err(format!(
            "qwen36_q4_row_set_receipt_row_count:{}!={}",
            rows.len(),
            topk_record_counts.len()
        ));
    }
    for (logical_row_id, row) in rows.iter_mut().enumerate() {
        let object = row
            .as_object_mut()
            .ok_or_else(|| format!("qwen36_q4_row_set_receipt_row_invalid:{logical_row_id}"))?;
        if object.get("row").and_then(Value::as_u64) != Some(logical_row_id as u64) {
            return Err(format!(
                "qwen36_q4_row_set_receipt_logical_row_mismatch:{logical_row_id}"
            ));
        }
        let physical_row = object
            .get("physical_row")
            .and_then(Value::as_u64)
            .unwrap_or(logical_row_id as u64);
        if physical_row >= u64::from(PHYSICAL_ROW_COUNT) {
            return Err(format!(
                "qwen36_q4_row_set_receipt_physical_row_invalid:{logical_row_id}:{physical_row}"
            ));
        }
        object.insert("logical_row_id".into(), Value::from(logical_row_id as u64));
        object.insert("physical_row".into(), Value::from(physical_row));
        object.insert(
            "topk_trace_record_count".into(),
            Value::from(topk_record_counts[logical_row_id]),
        );
    }
    Ok(receipt)
}

#[cfg(target_os = "linux")]
fn completion_contract(
    work_contract: &[u8],
    maximum_steps: usize,
    vocab_size: usize,
) -> Result<Qwen35AdaptiveCompletionContract, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen36_q4_module_work_contract_parse:{error}"))?;
    let candidate = if root.get("schema_version").and_then(Value::as_str)
        == Some("lokai.qwen35_adaptive_completion.v1")
    {
        &root
    } else {
        root.get("adaptive_completion")
            .or_else(|| root.get("warden"))
            .ok_or_else(|| "qwen36_q4_module_completion_contract_missing".to_string())?
    };
    Qwen35AdaptiveCompletionContract::from_json(
        &serde_json::to_string(candidate).map_err(|error| error.to_string())?,
        maximum_steps,
        vocab_size,
    )
}

#[cfg(target_os = "linux")]
fn work_session_contract(work_contract: &[u8]) -> Result<WorkSessionContract, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen36_q4_work_session_parse:{error}"))?;
    let Some(raw) = root.get("harness_session") else {
        return Ok(WorkSessionContract::Independent);
    };
    let session = raw
        .as_object()
        .ok_or_else(|| "qwen36_q4_work_session_not_object".to_string())?;
    if session.get("enabled").and_then(Value::as_bool) != Some(true) {
        if session.get("mode").and_then(Value::as_str) == Some("disabled") {
            return Ok(WorkSessionContract::Independent);
        }
        return Err("qwen36_q4_work_session_disabled_shape_invalid".into());
    }
    if session.get("schema_version").and_then(Value::as_str)
        != Some("lokai.qwen35_hybrid_session.v1")
    {
        return Err("qwen36_q4_work_session_schema_invalid".into());
    }
    let session_id = session
        .get("session_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned();
    if !(8..=128).contains(&session_id.len())
        || !session_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err("qwen36_q4_work_session_id_invalid".into());
    }
    let iteration = session
        .get("iteration")
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or_else(|| "qwen36_q4_work_session_iteration_invalid".to_string())?;
    let mode = session
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let reset = session.get("reset").and_then(Value::as_bool);
    match (mode, iteration, reset) {
        ("start", 1, Some(true)) => Ok(WorkSessionContract::Start {
            session_id,
            iteration,
        }),
        ("append", 2.., Some(false)) => Ok(WorkSessionContract::Append {
            session_id,
            iteration,
        }),
        _ => Err("qwen36_q4_work_session_transition_invalid".into()),
    }
}

#[cfg(target_os = "linux")]
fn same_response_parent_continuation(work_contract: &[u8]) -> Result<bool, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen36_q4_same_response_contract_parse:{error}"))?;
    let Some(session) = root.get("harness_session").and_then(Value::as_object) else {
        return Ok(false);
    };
    let scope = match session.get("continuation_scope") {
        None | Some(Value::Null) => "",
        Some(Value::String(value)) => value.as_str(),
        Some(_) => return Err("qwen36_q4_same_response_scope_not_string".into()),
    };
    if scope.is_empty() {
        return Ok(false);
    }
    if scope != "same_response_parent"
        || session.get("enabled").and_then(Value::as_bool) != Some(true)
        || session.get("mode").and_then(Value::as_str) != Some("append")
        || session.get("reset").and_then(Value::as_bool) != Some(false)
        || session
            .get("iteration")
            .and_then(Value::as_u64)
            .filter(|iteration| *iteration >= 2)
            .is_none()
    {
        return Err("qwen36_q4_same_response_scope_shape_invalid".into());
    }
    Ok(true)
}

#[cfg(target_os = "linux")]
fn semantic_interruption_transition(work_contract: &[u8]) -> Result<bool, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen36_q4_semantic_interruption_parse:{error}"))?;
    let Some(session) = root.get("harness_session").and_then(Value::as_object) else {
        return Ok(false);
    };
    let transition = match session.get("interrupted_turn_transition") {
        None | Some(Value::Null) => "",
        Some(Value::String(value)) => value.as_str(),
        Some(_) => return Err("qwen36_q4_semantic_interruption_not_string".into()),
    };
    if transition.is_empty() {
        return Ok(false);
    }
    let continuation_scope = session
        .get("continuation_scope")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if transition != "semantic_warden_seal"
        || !continuation_scope.is_empty()
        || session.get("enabled").and_then(Value::as_bool) != Some(true)
        || session.get("mode").and_then(Value::as_str) != Some("append")
        || session.get("reset").and_then(Value::as_bool) != Some(false)
        || session
            .get("iteration")
            .and_then(Value::as_u64)
            .filter(|iteration| *iteration >= 2)
            .is_none()
    {
        return Err("qwen36_q4_semantic_interruption_shape_invalid".into());
    }
    Ok(true)
}

#[cfg(target_os = "linux")]
fn append_transition_context_adjustment(semantic_interruption: bool) -> usize {
    usize::from(semantic_interruption)
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
fn lineage_composition_contract(
    work_contract: &[u8],
) -> Result<LineageCompositionContract, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen36_q4_lineage_composition_parse:{error}"))?;
    let Some(raw) = root.get("lineage_composition") else {
        return Ok(LineageCompositionContract::None);
    };
    let value = raw
        .as_object()
        .ok_or_else(|| "qwen36_q4_lineage_composition_not_object".to_string())?;
    const COMMON_FIELDS: [&str; 3] = ["schema_version", "mode", "composition_id"];
    const PREFIX_FIELDS: [&str; 2] = ["prefix_token_count", "prefix_token_ids_sha256"];
    const ORIENT_FIELDS: [&str; 4] = [
        "parent_row_index",
        "specialist_row_count",
        "parent_prompt_token_ids_sha256",
        "specialist_prompt_token_ids_sha256",
    ];
    const EVIDENCE_APPEND_FIELDS: [&str; 3] = [
        "parent_row_index",
        "specialist_row_count",
        "evidence_token_ids_sha256",
    ];
    let mode = value
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if let Some(field) = value.keys().find(|field| {
        !COMMON_FIELDS.contains(&field.as_str())
            && !(matches!(mode, "capture_specialist_prefix" | "resume_parent")
                && PREFIX_FIELDS.contains(&field.as_str()))
            && !(mode == "resume_parent" && field.as_str() == "parent_suffix_token_ids_sha256")
            && !(mode == "orient_parent_with_specialists"
                && ORIENT_FIELDS.contains(&field.as_str()))
            && !(mode == "append_specialist_evidence"
                && EVIDENCE_APPEND_FIELDS.contains(&field.as_str()))
    }) {
        return Err(format!(
            "qwen36_q4_lineage_composition_unexpected_field:{field}"
        ));
    }
    if value.get("schema_version").and_then(Value::as_str)
        != Some("lokai.qwen35.lineage_composition.v1")
    {
        return Err("qwen36_q4_lineage_composition_schema_invalid".into());
    }
    let composition_id = value
        .get("composition_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned();
    if !(8..=128).contains(&composition_id.len())
        || !composition_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err("qwen36_q4_lineage_composition_id_invalid".into());
    }
    match mode {
        "orient_parent_with_specialists" => {
            let parent_row_index = value
                .get("parent_row_index")
                .and_then(Value::as_u64)
                .and_then(|row| usize::try_from(row).ok())
                .filter(|row| *row == 0)
                .ok_or_else(|| "qwen36_q4_lineage_composition_parent_row_invalid".to_string())?;
            let specialist_row_count = value
                .get("specialist_row_count")
                .and_then(Value::as_u64)
                .and_then(|count| usize::try_from(count).ok())
                .filter(|count| (1..=3).contains(count))
                .ok_or_else(|| {
                    "qwen36_q4_lineage_composition_specialist_count_invalid".to_string()
                })?;
            let parent_prompt_token_ids_sha256 = value
                .get("parent_prompt_token_ids_sha256")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if !valid_hex_sha256(&parent_prompt_token_ids_sha256) {
                return Err("qwen36_q4_lineage_composition_parent_prompt_sha_invalid".into());
            }
            let specialist_prompt_token_ids_sha256 = value
                .get("specialist_prompt_token_ids_sha256")
                .and_then(Value::as_array)
                .filter(|hashes| hashes.len() == specialist_row_count)
                .ok_or_else(|| {
                    "qwen36_q4_lineage_composition_specialist_prompt_shas_invalid".to_string()
                })?
                .iter()
                .map(|hash| {
                    let hash = hash
                        .as_str()
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase();
                    valid_hex_sha256(&hash).then_some(hash).ok_or_else(|| {
                        "qwen36_q4_lineage_composition_specialist_prompt_sha_invalid".to_string()
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(LineageCompositionContract::OrientParentWithSpecialists {
                composition_id,
                parent_row_index,
                specialist_row_count,
                parent_prompt_token_ids_sha256,
                specialist_prompt_token_ids_sha256,
            })
        }
        "append_specialist_evidence" => {
            let parent_row_index = value
                .get("parent_row_index")
                .and_then(Value::as_u64)
                .and_then(|row| usize::try_from(row).ok())
                .filter(|row| *row == 0)
                .ok_or_else(|| "qwen36_q4_lineage_composition_parent_row_invalid".to_string())?;
            let specialist_row_count = value
                .get("specialist_row_count")
                .and_then(Value::as_u64)
                .and_then(|count| usize::try_from(count).ok())
                .filter(|count| (1..=3).contains(count))
                .ok_or_else(|| {
                    "qwen36_q4_lineage_composition_specialist_count_invalid".to_string()
                })?;
            let evidence_token_ids_sha256 = value
                .get("evidence_token_ids_sha256")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if !valid_hex_sha256(&evidence_token_ids_sha256) {
                return Err("qwen36_q4_lineage_composition_evidence_sha_invalid".into());
            }
            Ok(LineageCompositionContract::AppendSpecialistEvidence {
                composition_id,
                parent_row_index,
                specialist_row_count,
                evidence_token_ids_sha256,
            })
        }
        "capture_specialist_prefix" | "resume_parent" => {
            let prefix_token_count = value
                .get("prefix_token_count")
                .and_then(Value::as_u64)
                .and_then(|count| usize::try_from(count).ok())
                .filter(|count| *count > 0 && *count < MAXIMUM_CONTEXT_ROWS)
                .ok_or_else(|| "qwen36_q4_lineage_composition_prefix_count_invalid".to_string())?;
            let prefix_token_ids_sha256 = value
                .get("prefix_token_ids_sha256")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if !valid_hex_sha256(&prefix_token_ids_sha256) {
                return Err("qwen36_q4_lineage_composition_prefix_sha_invalid".into());
            }
            if mode == "capture_specialist_prefix" {
                return Ok(LineageCompositionContract::Capture {
                    composition_id,
                    prefix_token_count,
                    prefix_token_ids_sha256,
                });
            }
            let parent_suffix_token_ids_sha256 = value
                .get("parent_suffix_token_ids_sha256")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if !valid_hex_sha256(&parent_suffix_token_ids_sha256) {
                return Err("qwen36_q4_lineage_composition_parent_suffix_sha_invalid".into());
            }
            Ok(LineageCompositionContract::Resume {
                composition_id,
                prefix_token_count,
                prefix_token_ids_sha256,
                parent_suffix_token_ids_sha256,
            })
        }
        _ => Err("qwen36_q4_lineage_composition_mode_invalid".into()),
    }
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
fn token_ids_sha256(token_ids: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for token_id in token_ids {
        hasher.update(token_id.to_le_bytes());
    }
    hex_digest(&hasher.finalize().into())
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
fn valid_hex_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
fn lineage_composition_receipt(
    contract: &LineageCompositionContract,
    resumed: Option<&Q4RetainedParentPrefix>,
    stored: Option<&Q4RetainedParentPrefix>,
) -> Value {
    match contract {
        LineageCompositionContract::None => Value::Null,
        LineageCompositionContract::OrientParentWithSpecialists {
            composition_id,
            parent_row_index,
            specialist_row_count,
            parent_prompt_token_ids_sha256,
            specialist_prompt_token_ids_sha256,
        } => json!({
            "schema_version": "lokai.qwen35.lineage_composition_receipt.v1",
            "mode": "orient_parent_with_specialists",
            "composition_id_sha256": hex_digest(&Sha256::digest(composition_id.as_bytes()).into()),
            "parent_row_index": parent_row_index,
            "specialist_row_count": specialist_row_count,
            "parent_prompt_token_ids_sha256": parent_prompt_token_ids_sha256,
            "specialist_prompt_token_ids_sha256": specialist_prompt_token_ids_sha256,
            "parent_concurrent_with_specialists": true,
            "parent_exact_native_state_retained": true,
            "parent_orientation_replayed": false,
            "specialist_outputs_replayed_into_parent": false,
            "host_materialization": false,
            "immutable_sources_replayed": false,
        }),
        LineageCompositionContract::AppendSpecialistEvidence {
            composition_id,
            parent_row_index,
            specialist_row_count,
            evidence_token_ids_sha256,
        } => json!({
            "schema_version": "lokai.qwen35.lineage_composition_receipt.v1",
            "mode": "append_specialist_evidence",
            "composition_id_sha256": hex_digest(&Sha256::digest(composition_id.as_bytes()).into()),
            "parent_row_index": parent_row_index,
            "specialist_row_count": specialist_row_count,
            "evidence_token_ids_sha256": evidence_token_ids_sha256,
            "parent_exact_native_state_reused": true,
            "parent_context_replayed": false,
            "parent_orientation_replayed": false,
            "specialist_outputs_replayed_into_parent": false,
            "host_materialization": false,
            "immutable_sources_replayed": false,
        }),
        LineageCompositionContract::Capture {
            composition_id,
            prefix_token_count,
            prefix_token_ids_sha256,
        } => json!({
            "schema_version": "lokai.qwen35.lineage_composition_receipt.v1",
            "mode": "capture_specialist_prefix",
            "composition_id_sha256": hex_digest(&Sha256::digest(composition_id.as_bytes()).into()),
            "prefix_token_count": prefix_token_count,
            "prefix_token_ids_sha256": prefix_token_ids_sha256,
            "checkpoint_stored_for_parent": stored.is_some(),
            "checkpoint_capture": stored.map(|value| value.capture_receipt.clone()),
            "host_materialization": false,
            "immutable_sources_replayed": false,
        }),
        LineageCompositionContract::Resume {
            composition_id,
            prefix_token_count,
            prefix_token_ids_sha256,
            parent_suffix_token_ids_sha256,
        } => json!({
            "schema_version": "lokai.qwen35.lineage_composition_receipt.v1",
            "mode": "resume_parent",
            "composition_id_sha256": hex_digest(&Sha256::digest(composition_id.as_bytes()).into()),
            "prefix_token_count": prefix_token_count,
            "prefix_token_ids_sha256": prefix_token_ids_sha256,
            "parent_suffix_token_ids_sha256": parent_suffix_token_ids_sha256,
            "checkpoint_consumed": resumed.is_some(),
            "checkpoint_capture": resumed.map(|value| value.capture_receipt.clone()),
            "checkpoint_remaining": stored.is_some(),
            "host_materialization": false,
            "immutable_sources_replayed": false,
        }),
    }
}

#[cfg(target_os = "linux")]
fn conversation_appended_rows(
    transport_input_rows: u64,
    carried_terminal_rows: u64,
    same_response_parent: bool,
) -> u64 {
    let model_input_rows = if same_response_parent {
        0
    } else {
        transport_input_rows
    };
    model_input_rows.saturating_add(carried_terminal_rows)
}

#[cfg(target_os = "linux")]
fn work_contract_requests_mtp(work_contract: &[u8]) -> Result<bool, i32> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    let Some(value) = root.get("mtp_execution") else {
        return Ok(false);
    };
    let object = value
        .as_object()
        .ok_or(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
    Ok(object.get("enabled").and_then(Value::as_bool) != Some(false))
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(target_os = "linux")]
fn retained_device_state_reuse_counts(
    execution_receipt: &Value,
    reused_rows: u64,
) -> Result<(u64, u64), &'static str> {
    if reused_rows == 0 {
        return Ok((0, 0));
    }
    let body = execution_receipt
        .get("body")
        .ok_or("retained_state_body_missing")?;
    let retained_state = body.get("row_zero_retained_state").unwrap_or(body);
    let linear = retained_state
        .get("linear_states")
        .and_then(|value| value.get("state_count"))
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or("retained_state_linear_count_missing")?;
    let full = retained_state
        .get("full_attention_kv")
        .and_then(|value| value.get("block_count"))
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or("retained_state_full_attention_count_missing")?;
    Ok((linear, full))
}

unsafe extern "C" fn release_result(
    session: LokaiSessionHandleV1,
    result: *mut LokaiExecutionResultV1,
) {
    if !session.is_null() {
        unsafe { (*session.cast::<Q4RuntimeSession>()).active_result = None };
    }
    if !result.is_null() {
        unsafe { *result = LokaiExecutionResultV1::empty() };
    }
}

unsafe extern "C" fn destroy_session(session: LokaiSessionHandleV1) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session.cast::<Q4RuntimeSession>()) });
    }
    if lokai_runtime_core::execution_trace_file_path_raw().is_some() {
        let _ = lokai_runtime_core::flush_execution_trace_file_sink();
    }
}

#[no_mangle]
pub unsafe extern "C" fn lokai_runtime_cancel_session_v1(
    session: LokaiSessionHandleV1,
    request: *const LokaiSessionCancelV1,
) -> i32 {
    if session.is_null() || request.is_null() || !unsafe { (*request).is_well_formed() } {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let state = unsafe { &*session.cast::<Q4RuntimeSession>() };
    let epoch = unsafe { (*request).cancellation_epoch };
    match state
        .cancellation_epoch
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            (epoch >= current).then_some(epoch)
        }) {
        Ok(_) => LOKAI_RUNTIME_STATUS_OK,
        Err(_) => LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    }
}

unsafe extern "C" fn query_manifest(manifest_out: *mut LokaiBytesV1) -> i32 {
    if manifest_out.is_null() {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    unsafe {
        *manifest_out = LokaiBytesV1 {
            ptr: RUNTIME_MODULE_MANIFEST.as_ptr(),
            len: RUNTIME_MODULE_MANIFEST.len() as u64,
        }
    };
    LOKAI_RUNTIME_STATUS_OK
}

static mut RUNTIME_MODULE: LokaiRuntimeModuleV1 = LokaiRuntimeModuleV1 {
    header: LokaiAbiHeaderV1::new::<LokaiRuntimeModuleV1>(),
    module_kind_flags: LOKAI_MODULE_KIND_MODEL_EXECUTOR
        | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX
        | LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
        | LOKAI_MODULE_CAP_TOPK_TRACE
        | LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE
        | LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
        | LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS
        | LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE,
    module_id: LokaiBytesV1 {
        ptr: RUNTIME_MODULE_ID.as_ptr(),
        len: RUNTIME_MODULE_ID.len() as u64,
    },
    module_build_sha256: crate::MODULE_BUILD_SHA256,
    create_session: Some(create_session),
    execute_session: Some(execute_session),
    release_result: Some(release_result),
    destroy_session: Some(destroy_session),
    query_manifest: Some(query_manifest),
    reserved: [0; 8],
};

#[no_mangle]
pub extern "C" fn lokai_runtime_module_v1(host_abi_version: u32) -> *const LokaiRuntimeModuleV1 {
    if host_abi_version != LOKAI_RUNTIME_ABI_VERSION_V1 {
        return ptr::null();
    }
    ptr::addr_of!(RUNTIME_MODULE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn retained_state_counts_accept_row_set_and_pb1_receipt_shapes() {
        let row_set = json!({
            "body": {
                "row_zero_retained_state": {
                    "linear_states": {"state_count": 48},
                    "full_attention_kv": {"block_count": 16}
                }
            }
        });
        let pb1 = json!({
            "body": {
                "linear_states": {"state_count": 48},
                "full_attention_kv": {"block_count": 16}
            }
        });

        assert_eq!(
            retained_device_state_reuse_counts(&row_set, 2),
            Ok((48, 16))
        );
        assert_eq!(retained_device_state_reuse_counts(&pb1, 2), Ok((48, 16)));
        assert_eq!(
            retained_device_state_reuse_counts(&json!({}), 0),
            Ok((0, 0))
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn retained_state_counts_fail_closed_when_row_set_state_is_absent() {
        let receipt = json!({"body": {"row_zero_retained_state": null}});

        assert_eq!(
            retained_device_state_reuse_counts(&receipt, 2),
            Err("retained_state_linear_count_missing")
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn tensor_touch_counters_bind_pb1_native_receipt() {
        let receipt = json!({
            "prompt_tokens": 7,
            "prompt_body_executions": 7,
            "decode_body_executions": 10,
            "output_head_executions": 8,
            "token_io": {"embeddings": 11, "executions": 8},
        });

        assert_eq!(
            q4_tensor_touch_counters(&receipt, 1_224),
            Ok(Q4TensorTouchCounters {
                source_activations: 1_224,
                body_executions: 17,
                prompt_embedding_publications: 7,
                continuation_embedding_launches: 4,
                output_head_executions: 8,
            })
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn tensor_touch_counters_sum_row_set_native_receipts() {
        let receipt = json!({
            "rows": [
                {
                    "prompt_tokens": 5,
                    "prompt_body_executions": 4,
                    "cache_body_executions": 3,
                    "output_head_executions": 3
                },
                {
                    "prompt_tokens": 9,
                    "prompt_body_executions": 8,
                    "cache_body_executions": 2,
                    "output_head_executions": 2
                }
            ]
        });

        assert_eq!(
            q4_tensor_touch_counters(&receipt, 1_224),
            Ok(Q4TensorTouchCounters {
                source_activations: 1_224,
                body_executions: 17,
                prompt_embedding_publications: 14,
                continuation_embedding_launches: 5,
                output_head_executions: 5,
            })
        );
    }

    #[test]
    fn manifest_is_candidate_only_and_does_not_overclaim_traces_or_live_repair() {
        let manifest: serde_json::Value = serde_json::from_slice(RUNTIME_MODULE_MANIFEST).unwrap();
        assert_eq!(
            manifest["module_id"],
            QWEN36_Q4_CUDA_RUNTIME_MODULE_IDENTITY
        );
        assert_eq!(manifest["runtime_path_id"], RUNTIME_PATH_ID);
        assert_eq!(manifest["model_ids"], serde_json::json!([MODEL_ID]));
        #[cfg(not(feature = "row-set-runtime"))]
        {
            assert_eq!(
                manifest["execution_limits"]["maximum_context_rows"],
                MAXIMUM_CONTEXT_ROWS
            );
            assert_eq!(manifest["execution_limits"]["maximum_steps"], MAXIMUM_STEPS);
            assert_eq!(manifest["ownership"]["prompt_boundary_mtp_candidate"], true);
            assert_eq!(manifest["ownership"]["cross_request_kv_continuation"], true);
            assert_eq!(manifest["ownership"]["semantic_interruption_seal"], true);
            #[cfg(feature = "candidate-32k-context")]
            assert_eq!(manifest["ownership"]["candidate_32k_context"], true);
            #[cfg(not(feature = "candidate-32k-context"))]
            assert!(manifest["ownership"]["candidate_32k_context"].is_null());
            #[cfg(feature = "candidate-64k-context")]
            {
                assert_eq!(manifest["ownership"]["candidate_64k_context"], true);
                assert_eq!(manifest["ownership"]["primary_bf16_required"], true);
            }
            assert_eq!(
                manifest["decode"]["mtp_mode"],
                "architecture_qualified_speed_disqualified"
            );
        }
        #[cfg(feature = "row-set-runtime")]
        {
            assert_eq!(manifest["execution_limits"]["minimum_row_count"], 1);
            assert_eq!(
                manifest["execution_limits"]["row_count"],
                PRODUCT_LOGICAL_ROW_COUNT
            );
            assert_eq!(
                manifest["execution_limits"]["maximum_logical_row_count"],
                MAXIMUM_LOGICAL_ROW_COUNT
            );
            assert_eq!(
                manifest["execution_limits"]["physical_row_count"],
                PHYSICAL_ROW_COUNT
            );
            assert_eq!(
                manifest["execution_limits"]["maximum_context_rows_per_row"],
                MAXIMUM_CONTEXT_ROWS
            );
            assert_eq!(
                manifest["execution_limits"]["maximum_steps_per_row"],
                MAXIMUM_STEPS
            );
            assert_eq!(manifest["ownership"]["physical_pb4_cached_body"], true);
            assert_eq!(
                manifest["ownership"]["native_logical_row_wave_scheduler"],
                true
            );
            assert_eq!(manifest["ownership"]["continuous_slot_refill"], false);
            assert_eq!(manifest["ownership"]["variable_logical_width"], true);
            assert_eq!(manifest["ownership"]["shared_terminal_sources"], true);
            assert_eq!(manifest["ownership"]["cross_request_kv_continuation"], true);
            assert_eq!(
                manifest["ownership"]["concurrent_parent_specialist_orientation"],
                true
            );
            assert_eq!(manifest["ownership"]["specialist_evidence_append"], true);
            assert_eq!(manifest["ownership"]["semantic_interruption_seal"], true);
            assert_eq!(manifest["ownership"]["topk_trace_lineage_index"], true);
            assert_eq!(
                manifest["trace"]["topk"]["lineage_index_schema"],
                "lokai.topk_trace.lineage_index.v1"
            );
            assert_eq!(
                manifest["trace"]["topk"]["training_signal_class"],
                "live_top2_parity_only"
            );
            assert_eq!(manifest["trace"]["topk"]["teacher_target_eligible"], false);
            assert_eq!(
                manifest["execution_assurance"]["conversation_logical_width_one"],
                true
            );
            assert_eq!(manifest["decode"]["mtp_mode"], "not_admitted");
        }
        assert_eq!(MAXIMUM_STEPS as usize, MAXIMUM_CONTEXT_ROWS);
        assert_eq!(
            manifest["execution_limits"]["maximum_topk_trace_width"],
            MAXIMUM_TOPK_TRACE_WIDTH
        );
        assert_eq!(manifest["trace"]["topk"]["activation_selected_width"], true);
        assert_eq!(
            manifest["execution_assurance"]["production_admission"],
            false
        );
        assert_eq!(
            manifest["execution_assurance"]["python_hotpath_required"],
            false
        );
        assert_eq!(manifest["ownership"]["tensor_touch_trace"], true);
        assert_eq!(
            manifest["trace"]["tensor_touch"]["schema"],
            "lokai.tensor_touch_trace.v1"
        );
        assert_eq!(
            manifest["trace"]["tensor_touch"]["signal_class"],
            "stable_source_identity_and_execution_touch"
        );
        assert_eq!(
            manifest["trace"]["tensor_touch"]["activation_salience"],
            false
        );
        assert_eq!(
            manifest["trace"]["tensor_touch"]["safe_drop_evidence"],
            false
        );
        assert_eq!(
            manifest["ownership"]["per_work_phase_a_authority_reseal"],
            true
        );
        #[cfg(not(feature = "row-set-runtime"))]
        assert_eq!(manifest["cancellation"]["scope"], "native_token_boundary");
        #[cfg(feature = "row-set-runtime")]
        assert_eq!(manifest["cancellation"]["scope"], "sticky_pre_execution");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn binary_topk_trace_supports_teacher_width_without_weakening_record_checks() {
        let records = vec![Qwen35Q4TokenTrace {
            token_ordinal: 0,
            token_id: 7,
            topk_ids: (0..MAXIMUM_TOPK_TRACE_WIDTH)
                .map(|index| if index == 0 { 7 } else { index + 7 })
                .collect(),
            topk_values: (0..MAXIMUM_TOPK_TRACE_WIDTH)
                .map(|index| 100.0 - index as f32)
                .collect(),
            nonfinite_count: 0,
        }];

        let trace = build_topk_trace(MAXIMUM_TOPK_TRACE_WIDTH, [0x5a; 32], &records).unwrap();
        assert_eq!(&trace[..8], b"LKTOPK1\0");
        assert_eq!(
            u32::from_le_bytes(trace[12..16].try_into().unwrap()),
            MAXIMUM_TOPK_TRACE_WIDTH
        );
        assert_eq!(trace.len(), 64 + 16 + MAXIMUM_TOPK_TRACE_WIDTH as usize * 8);
        assert!(build_topk_trace(MAXIMUM_TOPK_TRACE_WIDTH + 1, [0; 32], &records).is_err());

        let mut invalid = records;
        invalid[0].topk_ids[0] = 8;
        assert!(build_topk_trace(MAXIMUM_TOPK_TRACE_WIDTH, [0; 32], &invalid).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn topk_lineage_index_binds_contiguous_row_major_records() {
        let index = build_topk_lineage_index(&[
            TopkLineageShape {
                logical_row_id: 0,
                physical_row: 0,
                record_count: 2,
                output_token_count: 2,
            },
            TopkLineageShape {
                logical_row_id: 1,
                physical_row: 1,
                record_count: 3,
                output_token_count: 3,
            },
        ])
        .unwrap();

        assert_eq!(index["total_record_count"], 5);
        assert_eq!(index["total_output_token_count"], 5);
        assert_eq!(index["spans"][0]["record_start"], 0);
        assert_eq!(index["spans"][0]["record_end_exclusive"], 2);
        assert_eq!(index["spans"][1]["record_start"], 2);
        assert_eq!(index["spans"][1]["output_token_offset"], 2);
        assert_eq!(index["spans"][1]["record_end_exclusive"], 5);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn topk_lineage_index_rejects_trace_output_count_mismatch() {
        let result = build_topk_lineage_index(&[TopkLineageShape {
            logical_row_id: 0,
            physical_row: 0,
            record_count: 1,
            output_token_count: 2,
        }]);

        assert_eq!(
            result,
            Err("qwen36_q4_row_set_topk_lineage_count_mismatch".into())
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn row_set_receipt_lineages_are_explicit_and_fail_closed() {
        let receipt =
            bind_row_set_receipt_lineages(json!({"rows": [{"row": 0}, {"row": 1}]}), &[2, 3])
                .unwrap();
        assert_eq!(receipt["rows"][0]["logical_row_id"], 0);
        assert_eq!(receipt["rows"][0]["physical_row"], 0);
        assert_eq!(receipt["rows"][1]["logical_row_id"], 1);
        assert_eq!(receipt["rows"][1]["physical_row"], 1);
        assert_eq!(receipt["rows"][0]["topk_trace_record_count"], 2);
        assert_eq!(receipt["rows"][1]["topk_trace_record_count"], 3);

        let waved = bind_row_set_receipt_lineages(
            json!({"rows": [
                {"row": 0, "physical_row": 0},
                {"row": 1, "physical_row": 1},
                {"row": 2, "physical_row": 2},
                {"row": 3, "physical_row": 3},
                {"row": 4, "physical_row": 0},
                {"row": 5, "physical_row": 1}
            ]}),
            &[1, 1, 1, 1, 1, 1],
        )
        .unwrap();
        assert_eq!(waved["rows"][4]["logical_row_id"], 4);
        assert_eq!(waved["rows"][4]["physical_row"], 0);
        assert_eq!(waved["rows"][5]["logical_row_id"], 5);
        assert_eq!(waved["rows"][5]["physical_row"], 1);

        assert!(bind_row_set_receipt_lineages(json!({"rows": [{"row": 0}]}), &[1, 1]).is_err());
        assert!(bind_row_set_receipt_lineages(json!({"rows": [{"row": 1}]}), &[1]).is_err());
        assert!(bind_row_set_receipt_lineages(
            json!({"rows": [{"row": 0, "physical_row": 4}]}),
            &[1]
        )
        .is_err());
        assert!(bind_row_set_receipt_lineages(json!({}), &[1]).is_err());
    }

    #[test]
    fn module_claims_only_implemented_candidate_capabilities() {
        let module = unsafe { &*lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1) };
        assert!(module.is_well_formed());
        assert!(!module.claims_full_glass_box_capabilities());
        assert_ne!(
            module.module_kind_flags & LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE,
            0
        );
        assert_eq!(
            module.module_kind_flags & LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL,
            0
        );
        assert!(lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1 + 1).is_null());
    }

    #[test]
    fn continuation_reserves_terminal_token_state_in_initial_context() {
        let prompt_rows = MAXIMUM_CONTEXT_ROWS - 2_112;
        assert_eq!(
            projected_initial_session_context_rows(prompt_rows, 2_113, false),
            Some(MAXIMUM_CONTEXT_ROWS)
        );
        assert_eq!(
            projected_initial_session_context_rows(prompt_rows, 2_113, true),
            Some(MAXIMUM_CONTEXT_ROWS + 1)
        );
        assert_eq!(
            projected_initial_session_context_rows(prompt_rows, 2_112, true),
            Some(MAXIMUM_CONTEXT_ROWS)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn per_work_phase_a_authority_binds_activation_and_rejects_replay() {
        let payload = b"runtime-payload";
        let payload_sha256: [u8; 32] = Sha256::digest(payload).into();
        let phase_a = serde_json::to_vec(&json!({
            "model_id": MODEL_ID,
            "backend_id": BACKEND_ID,
            "runtime_path_id": RUNTIME_PATH_ID,
            "runtime_payload_sha256": hex_digest(&payload_sha256),
            "route_binding_sha256": "11".repeat(32),
            "hardware_snapshot_sha256": "22".repeat(32),
            "runtime_path_admission_sha256": "33".repeat(32),
        }))
        .unwrap();
        let activation = activation_authority_identity(&phase_a, payload).unwrap();
        let work = serde_json::to_vec(&json!({
            "enabled": false,
            "phase_a_work_authority": {
                "schema_version": PHASE_A_WORK_AUTHORITY_SCHEMA_V1,
                "request_id": "work-1",
                "phase_a_epoch": 7,
                "model_id": MODEL_ID,
                "backend_id": BACKEND_ID,
                "runtime_path_id": RUNTIME_PATH_ID,
                "runtime_payload_sha256": activation.runtime_payload_sha256,
                "route_binding_sha256": activation.route_binding_sha256,
                "hardware_snapshot_sha256": activation.hardware_snapshot_sha256,
                "runtime_path_admission_sha256": activation.runtime_path_admission_sha256,
                "capability_route_receipt_sha256": "44".repeat(32),
            }
        }))
        .unwrap();

        let authority = work_phase_a_authority(&work, &activation, 0)
            .unwrap()
            .unwrap();
        assert_eq!(authority.request_id, "work-1");
        assert_eq!(authority.phase_a_epoch, 7);
        assert!(work_phase_a_authority(&work, &activation, 7)
            .unwrap_err()
            .contains("epoch_replay"));

        let mut mismatched: Value = serde_json::from_slice(&work).unwrap();
        mismatched["phase_a_work_authority"]["hardware_snapshot_sha256"] = json!("55".repeat(32));
        let mismatched = serde_json::to_vec(&mismatched).unwrap();
        assert!(work_phase_a_authority(&mismatched, &activation, 0)
            .unwrap_err()
            .contains("activation_mismatch"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn conversation_contract_is_explicit_and_strictly_ordered() {
        let start = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 1,
                "mode": "start",
                "reset": true,
            }
        }))
        .unwrap();
        assert_eq!(
            work_session_contract(&start).unwrap(),
            WorkSessionContract::Start {
                session_id: "session_1234".into(),
                iteration: 1,
            }
        );

        let append = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 2,
                "mode": "append",
                "reset": false,
            }
        }))
        .unwrap();
        assert_eq!(
            work_session_contract(&append).unwrap(),
            WorkSessionContract::Append {
                session_id: "session_1234".into(),
                iteration: 2,
            }
        );

        let invalid = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 3,
                "mode": "start",
                "reset": true,
            }
        }))
        .unwrap();
        assert!(work_session_contract(&invalid).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn same_response_parent_contract_is_explicit_and_append_only() {
        let ordinary_append = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 2,
                "mode": "append",
                "reset": false,
            }
        }))
        .unwrap();
        assert!(!same_response_parent_continuation(&ordinary_append).unwrap());

        let same_response_append = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 2,
                "mode": "append",
                "reset": false,
                "continuation_scope": "same_response_parent",
            }
        }))
        .unwrap();
        assert!(same_response_parent_continuation(&same_response_append).unwrap());
        assert_eq!(conversation_appended_rows(3, 1, true), 1);
        assert_eq!(conversation_appended_rows(3, 1, false), 4);

        let invalid_start = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 2,
                "mode": "start",
                "reset": true,
                "continuation_scope": "same_response_parent",
            }
        }))
        .unwrap();
        assert!(same_response_parent_continuation(&invalid_start).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn semantic_interruption_contract_is_explicit_and_append_only() {
        let ordinary_append = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 2,
                "mode": "append",
                "reset": false,
            }
        }))
        .unwrap();
        assert!(!semantic_interruption_transition(&ordinary_append).unwrap());

        let semantic_append = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 2,
                "mode": "append",
                "reset": false,
                "interrupted_turn_transition": "semantic_warden_seal",
            }
        }))
        .unwrap();
        assert!(semantic_interruption_transition(&semantic_append).unwrap());

        let invalid_scope = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 2,
                "mode": "append",
                "reset": false,
                "continuation_scope": "same_response_parent",
                "interrupted_turn_transition": "semantic_warden_seal",
            }
        }))
        .unwrap();
        assert!(semantic_interruption_transition(&invalid_scope).is_err());
        assert_eq!(append_transition_context_adjustment(false), 0);
        assert_eq!(append_transition_context_adjustment(true), 1);
    }

    #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
    #[test]
    fn lineage_composition_contract_binds_capture_and_parent_suffix() {
        let orient = serde_json::to_vec(&json!({
            "lineage_composition": {
                "schema_version": "lokai.qwen35.lineage_composition.v1",
                "mode": "orient_parent_with_specialists",
                "composition_id": "composition_1234",
                "parent_row_index": 0,
                "specialist_row_count": 3,
                "parent_prompt_token_ids_sha256": "01".repeat(32),
                "specialist_prompt_token_ids_sha256": [
                    "02".repeat(32),
                    "03".repeat(32),
                    "04".repeat(32),
                ],
            }
        }))
        .unwrap();
        assert_eq!(
            lineage_composition_contract(&orient).unwrap(),
            LineageCompositionContract::OrientParentWithSpecialists {
                composition_id: "composition_1234".into(),
                parent_row_index: 0,
                specialist_row_count: 3,
                parent_prompt_token_ids_sha256: "01".repeat(32),
                specialist_prompt_token_ids_sha256: vec![
                    "02".repeat(32),
                    "03".repeat(32),
                    "04".repeat(32),
                ],
            }
        );

        let mut invalid_orient: Value = serde_json::from_slice(&orient).unwrap();
        invalid_orient["lineage_composition"]["specialist_row_count"] = json!(2);
        assert!(
            lineage_composition_contract(&serde_json::to_vec(&invalid_orient).unwrap()).is_err()
        );

        let evidence_append = serde_json::to_vec(&json!({
            "lineage_composition": {
                "schema_version": "lokai.qwen35.lineage_composition.v1",
                "mode": "append_specialist_evidence",
                "composition_id": "composition_1234",
                "parent_row_index": 0,
                "specialist_row_count": 3,
                "evidence_token_ids_sha256": "05".repeat(32),
            }
        }))
        .unwrap();
        assert_eq!(
            lineage_composition_contract(&evidence_append).unwrap(),
            LineageCompositionContract::AppendSpecialistEvidence {
                composition_id: "composition_1234".into(),
                parent_row_index: 0,
                specialist_row_count: 3,
                evidence_token_ids_sha256: "05".repeat(32),
            }
        );

        let capture = serde_json::to_vec(&json!({
            "lineage_composition": {
                "schema_version": "lokai.qwen35.lineage_composition.v1",
                "mode": "capture_specialist_prefix",
                "composition_id": "composition_1234",
                "prefix_token_count": 97,
                "prefix_token_ids_sha256": "11".repeat(32),
            }
        }))
        .unwrap();
        assert_eq!(
            lineage_composition_contract(&capture).unwrap(),
            LineageCompositionContract::Capture {
                composition_id: "composition_1234".into(),
                prefix_token_count: 97,
                prefix_token_ids_sha256: "11".repeat(32),
            }
        );

        let resume = serde_json::to_vec(&json!({
            "lineage_composition": {
                "schema_version": "lokai.qwen35.lineage_composition.v1",
                "mode": "resume_parent",
                "composition_id": "composition_1234",
                "prefix_token_count": 97,
                "prefix_token_ids_sha256": "11".repeat(32),
                "parent_suffix_token_ids_sha256": "22".repeat(32),
            }
        }))
        .unwrap();
        assert_eq!(
            lineage_composition_contract(&resume).unwrap(),
            LineageCompositionContract::Resume {
                composition_id: "composition_1234".into(),
                prefix_token_count: 97,
                prefix_token_ids_sha256: "11".repeat(32),
                parent_suffix_token_ids_sha256: "22".repeat(32),
            }
        );

        let mut unexpected: Value = serde_json::from_slice(&capture).unwrap();
        unexpected["lineage_composition"]["parent_suffix_token_ids_sha256"] =
            json!("22".repeat(32));
        assert!(lineage_composition_contract(&serde_json::to_vec(&unexpected).unwrap()).is_err());
    }

    #[cfg(all(target_os = "linux", feature = "row-set-runtime"))]
    #[test]
    fn retained_parent_may_start_but_not_append_a_conversation() {
        let orient = LineageCompositionContract::OrientParentWithSpecialists {
            composition_id: "composition_1234".into(),
            parent_row_index: 0,
            specialist_row_count: 3,
            parent_prompt_token_ids_sha256: "01".repeat(32),
            specialist_prompt_token_ids_sha256: vec![
                "02".repeat(32),
                "03".repeat(32),
                "04".repeat(32),
            ],
        };
        let capture = LineageCompositionContract::Capture {
            composition_id: "composition_1234".into(),
            prefix_token_count: 97,
            prefix_token_ids_sha256: "11".repeat(32),
        };
        let evidence_append = LineageCompositionContract::AppendSpecialistEvidence {
            composition_id: "composition_1234".into(),
            parent_row_index: 0,
            specialist_row_count: 3,
            evidence_token_ids_sha256: "05".repeat(32),
        };
        let resume = LineageCompositionContract::Resume {
            composition_id: "composition_1234".into(),
            prefix_token_count: 97,
            prefix_token_ids_sha256: "11".repeat(32),
            parent_suffix_token_ids_sha256: "22".repeat(32),
        };
        let start = WorkSessionContract::Start {
            session_id: "session_1234".into(),
            iteration: 1,
        };
        let append = WorkSessionContract::Append {
            session_id: "session_1234".into(),
            iteration: 2,
        };

        assert!(lineage_composition_session_compatible(
            &capture,
            &WorkSessionContract::Independent
        ));
        assert!(!lineage_composition_session_compatible(&capture, &start));
        assert!(lineage_composition_session_compatible(&resume, &start));
        assert!(!lineage_composition_session_compatible(&resume, &append));
        assert!(lineage_composition_session_compatible(&orient, &start));
        assert!(!lineage_composition_session_compatible(&orient, &append));
        assert!(!lineage_composition_session_compatible(
            &evidence_append,
            &start
        ));
        assert!(lineage_composition_session_compatible(
            &evidence_append,
            &append
        ));
        assert!(!lineage_composition_session_compatible(
            &orient,
            &WorkSessionContract::Independent
        ));
        assert!(!lineage_composition_session_compatible(
            &evidence_append,
            &WorkSessionContract::Independent
        ));
    }
}
