//! Stable whole-session ABI for a compile-time-bound standard-Qwen3 CPU variant.

use crate::execution_trace::{RankedTokens, Traces, MAX_WIDTH};
use crate::{
    Qwen3CpuModelSession, Qwen3CpuProjectionMode, Qwen3CpuSourcePack, Qwen3CpuSourcePackOpen,
};
use lokai_runtime_abi::*;
use lokai_runtime_cpu_pool::install_with_engine_pool;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const QWEN3_CPU_RUNTIME_MODULE_IDENTITY: &str = crate::RUNTIME_MODULE_IDENTITY;
pub const QWEN3_CPU_RUNTIME_MODEL_IDENTITY: &str = crate::RUNTIME_MODEL_IDENTITY;
pub const QWEN3_CPU_RUNTIME_PATH_IDENTITY: &str = crate::RUNTIME_PATH_IDENTITY;
pub const QWEN3_CPU_RUNTIME_QTYPE_IDENTITY: &str = crate::RUNTIME_QTYPE_IDENTITY;
pub const QWEN3_CPU_RUNTIME_PAYLOAD_SCHEMA: &str = crate::RUNTIME_PAYLOAD_SCHEMA_IDENTITY;
#[cfg(not(qwen3_cpu_q4_variant))]
pub const QWEN3_Q8_CPU_RUNTIME_MODULE_IDENTITY: &str = QWEN3_CPU_RUNTIME_MODULE_IDENTITY;
const MODULE_ID: &[u8] = QWEN3_CPU_RUNTIME_MODULE_IDENTITY.as_bytes();
const MODEL_ID: &str = QWEN3_CPU_RUNTIME_MODEL_IDENTITY;
const BACKEND_ID: &str = "cpu";
const RUNTIME_PATH_ID: &str = QWEN3_CPU_RUNTIME_PATH_IDENTITY;
const PHASE_A_BINDING_SCHEMA: &str = "lokai.phase_a.runtime_module_binding.v1";
const PHASE_A_WORK_AUTHORITY_SCHEMA: &str = "lokai.phase_a.work_authority.v1";
const RUNTIME_PAYLOAD_SCHEMA: &str = QWEN3_CPU_RUNTIME_PAYLOAD_SCHEMA;
const MODEL_PACK_LOCATOR_SCHEMA: &str = "lokai.qwen35.runtime_pack_locator.v1";
const MAX_CONTRACT_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug)]
struct RuntimePayload {
    pack_root: PathBuf,
    model_config_path: PathBuf,
    tensor_map_path: PathBuf,
    identity_manifest_path: PathBuf,
    config_digest: Option<String>,
    map_digest: Option<String>,
    identity_digest: Option<String>,
    context_capacity_rows: usize,
    projection_mode: Qwen3CpuProjectionMode,
    blockwise_prefill_canary: bool,
    blockwise_prefill_min_rows: usize,
}

struct ExecutionBuffers {
    traces: Traces,
    output_token_ids: Vec<u32>,
    receipt: Vec<u8>,
    generated_token_ids_sha256: [u8; 32],
    receipt_sha256: [u8; 32],
    module_elapsed_ns: u64,
}

#[derive(Debug)]
struct ActivationAuthority {
    contract_sha256: [u8; 32],
    runtime_payload_sha256: String,
    route_binding_sha256: String,
    hardware_snapshot_sha256: String,
    runtime_path_admission_sha256: String,
}

struct WorkAuthority {
    phase_a_epoch: u64,
    authority_sha256: [u8; 32],
    request_id: String,
    capability_route_receipt_sha256: String,
}

// Only the epoch can be read or changed concurrently with execute. Borrow
// the two fields separately so cancellation never aliases a mutable session.
struct RuntimeHandle {
    epoch: Arc<AtomicU64>,
    session: RuntimeSession,
}

struct RuntimeSession {
    owner: Qwen3CpuModelSession,
    #[cfg(feature = "retained-session-canary")]
    lifecycle: lokai_model_qwen36_session::Qwen35SessionLifecycle,
    #[cfg(feature = "shared-warden-canary")]
    completion_channel: Option<lokai_prefill_engine::adaptive_completion::CompletionChannel>,
    blockwise_prefill_canary: bool,
    blockwise_prefill_min_rows: usize,
    active_result: Option<ExecutionBuffers>,
    poisoned: bool,
    activation_authority: ActivationAuthority,
    last_phase_a_epoch: u64,
}

unsafe fn abi_bytes<'a>(value: LokaiBytesV1, maximum: usize) -> Option<&'a [u8]> {
    if !value.is_well_formed() || value.len > maximum as u64 {
        return None;
    }
    if value.len == 0 {
        return Some(&[]);
    }
    Some(unsafe { slice::from_raw_parts(value.ptr, value.len as usize) })
}

unsafe fn abi_text(value: LokaiBytesV1, maximum: usize) -> Option<String> {
    let bytes = unsafe { abi_bytes(value, maximum) }?;
    std::str::from_utf8(bytes).ok().map(str::to_owned)
}

fn parse_absolute_path(root: &Value, field: &str) -> Result<PathBuf, String> {
    let path = root
        .get(field)
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| format!("qwen3_q8_cpu_runtime_payload_path_missing:{field}"))?;
    if !path.is_absolute() {
        return Err(format!(
            "qwen3_q8_cpu_runtime_payload_path_not_absolute:{field}"
        ));
    }
    Ok(path)
}

fn parse_pack_path(root: &Value, field: &str, relative_field: &str) -> Result<PathBuf, String> {
    if root.get(field).is_some() {
        return parse_absolute_path(root, field);
    }
    let pack_root = parse_absolute_path(root, "pack_root")?;
    let relative = root
        .get(relative_field)
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| format!("qwen3_q8_cpu_runtime_payload_path_missing:{relative_field}"))?;
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(format!(
            "qwen3_q8_cpu_runtime_payload_relative_path_invalid:{relative_field}"
        ));
    }
    Ok(pack_root.join(relative))
}

fn parse_runtime_payload(bytes: &[u8]) -> Result<RuntimePayload, String> {
    let root: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("qwen3_q8_cpu_runtime_payload_parse:{error}"))?;
    let schema = root
        .get("schema_version")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !matches!(schema, RUNTIME_PAYLOAD_SCHEMA | MODEL_PACK_LOCATOR_SCHEMA)
        || root.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || root.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || (root.get("runtime_path_id").is_some()
            && root.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID))
    {
        return Err("qwen3_q8_cpu_runtime_payload_identity_mismatch".into());
    }
    let context_capacity_rows = root
        .get("context_capacity_rows")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value >= 2 && *value <= 262_144)
        .ok_or_else(|| "qwen3_q8_cpu_runtime_payload_context_invalid".to_string())?;
    let projection_mode = match root
        .get("projection_mode")
        .and_then(Value::as_str)
        .unwrap_or("auto")
    {
        "auto" => Qwen3CpuProjectionMode::Auto,
        "reference" | "scalar" => Qwen3CpuProjectionMode::Reference,
        "avx2" => Qwen3CpuProjectionMode::Avx2,
        "avx2_fused_ffn" => Qwen3CpuProjectionMode::Avx2FusedFfn,
        "avx2_adaptive_ffn_qkv" => Qwen3CpuProjectionMode::Avx2AdaptiveFfnQkv,
        "avx2_adaptive_row_interleaved" => Qwen3CpuProjectionMode::Avx2AdaptiveRowInterleaved,
        "avx2_q8_decode_wide_prefill" => Qwen3CpuProjectionMode::Avx2Q8DecodeWidePrefill,
        "avx2_q8_all" => Qwen3CpuProjectionMode::Avx2Q8All,
        "avx2_classic_integer" => Qwen3CpuProjectionMode::Avx2ClassicInteger,
        #[cfg(target_arch = "aarch64")]
        "neon_classic_integer" => Qwen3CpuProjectionMode::NeonClassicInteger,
        #[cfg(feature = "avx512-canary")]
        "avx512" => Qwen3CpuProjectionMode::Avx512,
        #[cfg(feature = "avx512-canary")]
        "avx512_wide_prefill_avx2_decode" => Qwen3CpuProjectionMode::Avx512WidePrefill,
        #[cfg(feature = "avx512-canary")]
        "avx512_matrix_prefill_avx2_decode" => Qwen3CpuProjectionMode::Avx512MatrixPrefill,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_ffn" => Qwen3CpuProjectionMode::AvxVnniFfn,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_all" => Qwen3CpuProjectionMode::AvxVnniAll,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_multirow" => Qwen3CpuProjectionMode::AvxVnniMultirow,
        value => {
            return Err(format!(
                "qwen3_q8_cpu_runtime_payload_projection_invalid:{value}"
            ))
        }
    };
    let blockwise_prefill_canary = match root
        .get("prefill_mode")
        .and_then(Value::as_str)
        .unwrap_or("token_major")
    {
        "token_major" => false,
        "block_major_causal_canary" => true,
        value => {
            return Err(format!(
                "qwen3_q8_cpu_runtime_payload_prefill_mode_invalid:{value}"
            ))
        }
    };
    let blockwise_prefill_min_rows = if blockwise_prefill_canary {
        root.get("blockwise_prefill_min_rows")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(16)
    } else {
        0
    };
    if blockwise_prefill_canary
        && !(2..=context_capacity_rows).contains(&blockwise_prefill_min_rows)
    {
        return Err("qwen3_q8_cpu_runtime_payload_prefill_threshold_invalid".into());
    }
    let digest = |key: &str| root.get(key).map(|_| required_sha256(&root, key)).transpose();
    Ok(RuntimePayload {
        pack_root: parse_absolute_path(&root, "pack_root")?,
        model_config_path: parse_pack_path(
            &root,
            "model_config_path",
            "model_config_relative_path",
        )?,
        tensor_map_path: parse_pack_path(&root, "tensor_map_path", "tensor_map_relative_path")?,
        identity_manifest_path: parse_absolute_path(&root, "identity_manifest_path")?,
        config_digest: digest("model_config_sha256")?,
        map_digest: digest("tensor_map_sha256")?,
        identity_digest: digest("identity_manifest_sha256")?,
        context_capacity_rows,
        projection_mode,
        blockwise_prefill_canary,
        blockwise_prefill_min_rows,
    })
}

// Validate the exact bytes handed to the MLF loader, not a second path read.
fn read_metadata(path: &std::path::Path, expected: Option<&str>) -> Result<Vec<u8>, i32> {
    let bytes = fs::read(path).map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    if let Some(expected) = expected {
        if hex_digest(&Sha256::digest(&bytes).into()) != expected {
            return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
        }
    }
    Ok(bytes)
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn required_sha256(root: &Value, field: &str) -> Result<String, String> {
    let value = root.get(field).and_then(Value::as_str).unwrap_or_default();
    if !valid_sha256(value) {
        return Err(format!("qwen3_q8_cpu_phase_a_field_invalid:{field}"));
    }
    Ok(value.to_ascii_lowercase())
}

fn validate_phase_a(
    bytes: &[u8],
    declared_sha256: [u8; 32],
    runtime_payload: &[u8],
) -> Result<ActivationAuthority, String> {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    if digest != declared_sha256 {
        return Err("qwen3_q8_cpu_phase_a_digest_mismatch".into());
    }
    let root: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("qwen3_q8_cpu_phase_a_parse:{error}"))?;
    if root.get("schema_version").and_then(Value::as_str) != Some(PHASE_A_BINDING_SCHEMA)
        || root.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || root.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || root.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("qwen3_q8_cpu_phase_a_identity_mismatch".into());
    }
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    if root.get("runtime_payload_sha256").and_then(Value::as_str)
        != Some(hex_digest(&payload_sha256).as_str())
    {
        return Err("qwen3_q8_cpu_phase_a_runtime_payload_mismatch".into());
    }
    Ok(ActivationAuthority {
        contract_sha256: digest,
        runtime_payload_sha256: hex_digest(&payload_sha256),
        route_binding_sha256: required_sha256(&root, "route_binding_sha256")?,
        hardware_snapshot_sha256: required_sha256(&root, "hardware_snapshot_sha256")?,
        runtime_path_admission_sha256: required_sha256(&root, "runtime_path_admission_sha256")?,
    })
}

fn validate_work_authority(
    work_contract: &[u8],
    activation: &ActivationAuthority,
    last_phase_a_epoch: u64,
) -> Result<WorkAuthority, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen3_q8_cpu_work_contract_parse:{error}"))?;
    let authority = root
        .get("phase_a_work_authority")
        .ok_or_else(|| "qwen3_q8_cpu_work_authority_missing".to_string())?;
    if authority.get("schema_version").and_then(Value::as_str)
        != Some(PHASE_A_WORK_AUTHORITY_SCHEMA)
        || authority.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || authority.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || authority.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("qwen3_q8_cpu_work_authority_identity_mismatch".into());
    }
    let request_id = authority
        .get("request_id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && value.len() <= 4096)
        .ok_or_else(|| "qwen3_q8_cpu_work_authority_request_id_invalid".to_string())?;
    let phase_a_epoch = authority
        .get("phase_a_epoch")
        .and_then(Value::as_u64)
        .filter(|value| *value > last_phase_a_epoch)
        .ok_or_else(|| "qwen3_q8_cpu_work_authority_epoch_not_monotonic".to_string())?;
    for (field, expected) in [
        (
            "runtime_payload_sha256",
            activation.runtime_payload_sha256.as_str(),
        ),
        (
            "route_binding_sha256",
            activation.route_binding_sha256.as_str(),
        ),
        (
            "hardware_snapshot_sha256",
            activation.hardware_snapshot_sha256.as_str(),
        ),
        (
            "runtime_path_admission_sha256",
            activation.runtime_path_admission_sha256.as_str(),
        ),
    ] {
        if required_sha256(authority, field)? != expected {
            return Err(format!(
                "qwen3_q8_cpu_work_authority_binding_mismatch:{field}"
            ));
        }
    }
    let capability_route_receipt_sha256 =
        required_sha256(authority, "capability_route_receipt_sha256")?;
    let authority_bytes = serde_json::to_vec(authority)
        .map_err(|error| format!("qwen3_q8_cpu_work_authority_serialize:{error}"))?;
    Ok(WorkAuthority {
        phase_a_epoch,
        authority_sha256: Sha256::digest(authority_bytes).into(),
        request_id: request_id.to_owned(),
        capability_route_receipt_sha256,
    })
}

unsafe extern "C" fn create_session(
    request: *const LokaiSessionOpenV1,
    session_out: *mut LokaiSessionHandleV1,
) -> i32 {
    if request.is_null() || session_out.is_null() || !unsafe { (*request).is_well_formed() } {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    unsafe { *session_out = ptr::null_mut() };
    let request = unsafe { &*request };
    let Some(model_id) = (unsafe { abi_text(request.model_id, 4096) }) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let Some(backend_id) = (unsafe { abi_text(request.backend_id, 4096) }) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    if model_id != MODEL_ID || backend_id != BACKEND_ID || request.phase_a_epoch == 0 {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    let Some(runtime_payload_bytes) =
        (unsafe { abi_bytes(request.runtime_payload_handle, MAX_CONTRACT_BYTES) })
    else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let Some(phase_a_bytes) =
        (unsafe { abi_bytes(request.sealed_phase_a_contract, MAX_CONTRACT_BYTES) })
    else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let activation_authority = match validate_phase_a(
        phase_a_bytes,
        request.sealed_phase_a_contract_sha256,
        runtime_payload_bytes,
    ) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    let payload = match parse_runtime_payload(runtime_payload_bytes) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    let source_pack = match Qwen3CpuSourcePack::open(Qwen3CpuSourcePackOpen {
        pack_root: payload.pack_root,
        model_config_json: match read_metadata(&payload.model_config_path, payload.config_digest.as_deref()) {
            Ok(value) => value,
            Err(status) => return status,
        },
        tensor_map_json: match read_metadata(&payload.tensor_map_path, payload.map_digest.as_deref()) {
            Ok(value) => value,
            Err(status) => return status,
        },
        identity_manifest_json: match read_metadata(&payload.identity_manifest_path, payload.identity_digest.as_deref()) {
            Ok(value) => value,
            Err(status) => return status,
        },
    }) {
        Ok(value) => Arc::new(value),
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    let owner = match Qwen3CpuModelSession::open(
        source_pack,
        payload.projection_mode,
        payload.context_capacity_rows,
    ) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    let epoch = Arc::clone(&owner.cancellation_epoch);
    let session = RuntimeSession {
        owner,
        #[cfg(feature = "retained-session-canary")]
        lifecycle: Default::default(),
        #[cfg(feature = "shared-warden-canary")]
        completion_channel: None,
        blockwise_prefill_canary: payload.blockwise_prefill_canary,
        blockwise_prefill_min_rows: payload.blockwise_prefill_min_rows,
        active_result: None,
        poisoned: false,
        activation_authority,
        last_phase_a_epoch: request.phase_a_epoch,
    };
    let handle = Box::new(RuntimeHandle { epoch, session });
    unsafe { *session_out = Box::into_raw(handle).cast() };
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
    let state = unsafe { &mut (*session.cast::<RuntimeHandle>()).session };
    if state.owner.check_cancellation().is_err() {
        return LOKAI_RUNTIME_STATUS_CANCELLED;
    }
    if state.poisoned || state.active_result.is_some() {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    let request = unsafe { &*request };
    let capture_topk = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE != 0;
    let capture_touches = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE != 0;
    if request.input.row_count != 1
        || request.input.token_count == 0
        || request.requested_steps == 0
        || request.maximum_steps == 0
        || !valid_trace_width(request.topk_trace_width, capture_topk)
        || request.execution_flags & LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN == 0
        || request.execution_flags & LOKAI_EXECUTION_FLAG_REQUIRE_MULTIMODAL_WORK_UNIT != 0
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let Some(work_contract) =
        (unsafe { abi_bytes(request.work_unit_contract, MAX_CONTRACT_BYTES) })
    else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let work_contract_sha256: [u8; 32] = Sha256::digest(work_contract).into();
    if work_contract_sha256 != request.work_unit_contract_sha256 {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    let authority = match validate_work_authority(
        work_contract,
        &state.activation_authority,
        state.last_phase_a_epoch,
    ) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    let row_offsets = unsafe {
        slice::from_raw_parts(request.input.row_offsets, request.input.row_count as usize)
    };
    if row_offsets != [0] {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let token_ids = unsafe {
        slice::from_raw_parts(request.input.token_ids, request.input.token_count as usize)
    };
    let allow_adaptive = request.execution_flags & LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS != 0;
    let maximum_new_tokens = if allow_adaptive {
        request.maximum_steps
    } else {
        request.requested_steps
    } as usize;

    #[cfg(feature = "retained-session-canary")]
    let plan = match crate::retained::RetainedWork::prepare(
        &state.lifecycle, state.owner.cache_rows(), work_contract, token_ids,
    ) {
        Ok(plan) => plan,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    #[cfg(feature = "retained-session-canary")]
    let token_ids = plan.tokens.as_slice();
    #[cfg(feature = "retained-session-canary")]
    let maximum_new_tokens = match lokai_prefill_engine::context_bounded_generation_steps(
        plan.rows_before(), token_ids.len(), state.owner.context_capacity_rows(),
        maximum_new_tokens, allow_adaptive,
    ) {
        Ok(steps) => steps,
        Err(_) => return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT,
    };
    #[cfg(feature = "shared-warden-canary")]
    {
        let channel = if plan.same_response { state.completion_channel } else { None };
        state.owner.warden = match crate::warden::CpuWarden::from_work(
            work_contract, request.requested_steps as usize, request.maximum_steps as usize,
            state.owner.source_pack().role_plan().geometry.vocabulary_size, allow_adaptive, channel,
        ) {
            Ok(None) if cfg!(feature = "governed-cpu-trial") => {
                return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
            }
            Ok(warden) => warden,
            Err(_) => return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT,
        };
    }
    let top_k = if capture_topk { request.topk_trace_width as usize } else { 1 };
    state.owner.ranked_tokens = if capture_topk {
        match RankedTokens::new(request.topk_trace_width, work_contract_sha256) {
            Ok(trace) => Some(trace),
            Err(_) => return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT,
        }
    } else {
        None
    };
    state.poisoned = true;
    #[cfg(feature = "retained-session-canary")]
    if !plan.append() {
        state.owner.reset();
    }
    #[cfg(not(feature = "retained-session-canary"))]
    state.owner.reset();
    let started = Instant::now();
    let blockwise_prefill_canary =
        state.blockwise_prefill_canary && token_ids.len() >= state.blockwise_prefill_min_rows;
    let owner = &mut state.owner;
    let result = install_with_engine_pool(|| {
        if blockwise_prefill_canary {
            owner.execute_greedy_blockwise_canary(token_ids, maximum_new_tokens, top_k)
        } else {
            owner.execute_greedy(token_ids, maximum_new_tokens, top_k)
        }
    });
    #[cfg(feature = "action-progress")]
    let progress_drained = lokai_prefill_engine::action_progress::finish_action_progress();
    let ranked = state.owner.ranked_tokens.take();
    if state.owner.check_cancellation().is_err() {
        // No continuation can inherit a partially written KV row.
        return LOKAI_RUNTIME_STATUS_CANCELLED;
    }
    let (execution, thread_policy) = match result {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    let (generated_token_ids, mut receipt_value) = match execution {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    let module_elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let row_nonfinite_count = receipt_value
        .get("row_receipts")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|row| row.get("nonfinite_count").and_then(Value::as_u64))
                .sum::<u64>()
        })
        .unwrap_or(u64::MAX);
    let prompt_nonfinite_count = if blockwise_prefill_canary {
        receipt_value
            .get("prompt_batch_receipt")
            .and_then(|value| value.get("nonfinite_count"))
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX)
    } else {
        0
    };
    let nonfinite_count = row_nonfinite_count.saturating_add(prompt_nonfinite_count);
    if nonfinite_count != 0 {
        return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
    }
    let traces = match Traces::commit(
        state.owner.source_pack(), ranked, capture_touches, token_ids.len(),
        &generated_token_ids, &mut receipt_value,
    ) {
        Ok(traces) => traces,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    state.last_phase_a_epoch = authority.phase_a_epoch;
    #[cfg(feature = "action-progress")]
    if let Some(drained) = progress_drained {
        receipt_value["async_progress_drained"] = json!(drained);
    }
    receipt_value["runtime_module_id"] = json!(QWEN3_CPU_RUNTIME_MODULE_IDENTITY);
    receipt_value["runtime_qtype"] = json!(QWEN3_CPU_RUNTIME_QTYPE_IDENTITY);
    receipt_value["runtime_path_id"] = json!(RUNTIME_PATH_ID);
    receipt_value["cpu_attention_schedule"] = json!(crate::session::cpu_attention_schedule_id());
    receipt_value["monolith_callback"] = json!(false);
    receipt_value["python_hot_callback"] = json!(false);
    receipt_value["torch_used"] = json!(false);
    receipt_value["work_unit_contract_sha256"] = json!(hex_digest(&work_contract_sha256));
    receipt_value["activation_authority_sha256"] =
        json!(hex_digest(&state.activation_authority.contract_sha256));
    receipt_value["phase_a_work_authority"] = json!({
        "request_id": authority.request_id,
        "phase_a_epoch": authority.phase_a_epoch,
        "authority_sha256": hex_digest(&authority.authority_sha256),
        "capability_route_receipt_sha256": authority.capability_route_receipt_sha256,
        "per_work_phase_a_authority_reseal": true,
    });
    #[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
    {
        receipt_value["cpu_ffn_panels"] = state.owner.panel_receipt();
    }
    receipt_value["runtime_thread_policy"] = json!({
        "schema_version": "lokai.runtime_cpu_pool.v1",
        "selection_boundary": "work_unit",
        "available_parallelism": thread_policy.available_parallelism,
        "effective_threads": thread_policy.effective_threads,
        "thread_source": thread_policy.thread_source,
        "pool_cache_hit": thread_policy.cache_hit,
        "per_token_pool_rebuild": false,
    });
    receipt_value["runtime_prefill_policy"] = json!({
        "requested_mode": if state.blockwise_prefill_canary { "block_major_causal_canary" } else { "token_major" },
        "effective_mode": if blockwise_prefill_canary { "block_major_causal_canary" } else { "token_major" },
        "blockwise_prefill_min_rows": state.blockwise_prefill_min_rows,
        "prompt_rows": token_ids.len(),
        "product_auto": false,
        "sealed_by_runtime_payload": true,
    });
    let stop_reason = receipt_value
        .get("stop_reason")
        .and_then(Value::as_str)
        .unwrap_or("execution_complete")
        .to_owned();
    let (initial_decode_steps, continuation_decode_steps, native_continued) =
        continuation_accounting(
            allow_adaptive,
            request.requested_steps as usize,
            generated_token_ids.len(),
        );
    receipt_value["native_warden"] = json!({
        "required": true,
        "adaptive_steps": allow_adaptive,
        "requested_steps": request.requested_steps,
        "maximum_steps": request.maximum_steps,
        "effective_generation_bound": maximum_new_tokens,
        "bound_is_product_hard_cap": false,
        "native_continuation_enabled": allow_adaptive,
        "native_continued": native_continued,
        "initial_decode_steps": initial_decode_steps,
        "continuation_decode_steps": continuation_decode_steps,
        "continuation_reused_live_state": native_continued,
        "stop_reason": stop_reason,
        "nonfinite_count": nonfinite_count,
        "nonfinite_output_accepted": false,
    });
    #[cfg(feature = "shared-warden-canary")]
    let mut repair = false;
    #[cfg(feature = "shared-warden-canary")]
    {
        state.completion_channel = None;
        if let Some(warden) = state.owner.warden.take() {
            let (mut report, channel) = match warden.finish(generated_token_ids.len()) {
                Ok(outcome) => outcome,
                Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
            };
            let reason = match report["terminated_by"].as_str() {
                Some("accepted_stop_token") => "stop_token",
                Some("max_decode_steps") => "maximum_steps",
                Some(reason) => {
                    repair = true;
                    reason
                }
                None => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
            };
            receipt_value["stop_reason"] = json!(reason);
            receipt_value["native_warden"]["stop_reason"] = json!(reason);
            report["content_complete"] = report["completion_accepted"].clone();
            receipt_value["warden"] = report;
            state.completion_channel = channel;
        }
    }
    #[cfg(feature = "retained-session-canary")]
    {
        state.lifecycle = match plan.finish(
            &generated_token_ids, state.owner.cache_rows(), &mut receipt_value,
        ) {
            Ok(next) => next,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        };
        #[cfg(feature = "shared-warden-canary")]
        if repair {
            // Keep physical row counters for the work receipt, but never
            // append the interrupted draft to a subsequent request.
            state.lifecycle = Default::default();
            state.owner.reset();
            receipt_value["committed"] = json!(false);
            receipt_value["cross_request_kv_continuation"] = json!(false);
            if let Some(session) = receipt_value.get_mut("conversation_session") {
                session["status"] = json!("discarded_for_warden_repair");
                session["stored_for_next_turn"] = json!(false);
                session["cache_rows"] = json!(0);
            }
        }
    }
    #[cfg(feature = "governed-cpu-trial")]
    {
        let rows_used = if receipt_value["same_response_parent"] == true {
            0
        } else {
            request.input.token_count
        };
        receipt_value["committed"] = json!(!repair);
        receipt_value["native_token_state"] = json!({
            "schema_version": "lokai.native.cpu_token_state.v1",
            "device": "cpu", "owner": "rust_whole_session",
            "selection_count": generated_token_ids.len(),
            "native_feedback_rows": generated_token_ids.len() - 1,
            "python_hot_path_callbacks": 0,
            "pending_token_injected": receipt_value["pending_token_injected"],
            "next_pending_rows": usize::from(state.lifecycle.pending_token().is_some()),
            "retained_rows": state.owner.cache_rows(),
            "model_owner_reset": repair,
            "transport_rows_consumed": rows_used,
        });
    }
    let receipt = match serde_json::to_vec(&receipt_value) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    let generated_token_ids_sha256 = sha256_u32(&generated_token_ids);
    let receipt_sha256 = Sha256::digest(&receipt).into();
    if state.owner.check_cancellation().is_err() {
        return LOKAI_RUNTIME_STATUS_CANCELLED;
    }
    state.active_result = Some(ExecutionBuffers {
        traces,
        output_token_ids: generated_token_ids,
        receipt,
        generated_token_ids_sha256,
        receipt_sha256,
        module_elapsed_ns,
    });
    state.poisoned = false;
    let active = state.active_result.as_ref().expect("stored above");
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
            reserved: active.traces.extensions(),
        }
    };
    LOKAI_RUNTIME_STATUS_OK
}

fn valid_trace_width(width: u32, capture: bool) -> bool {
    // Existing callers may request selection width one without a trace.
    if capture { (1..=MAX_WIDTH).contains(&width) } else { width <= 1 }
}

fn continuation_accounting(
    allow_adaptive: bool,
    requested_steps: usize,
    generated_steps: usize,
) -> (usize, usize, bool) {
    let continuation_steps = generated_steps.saturating_sub(requested_steps);
    (
        requested_steps,
        continuation_steps,
        allow_adaptive && continuation_steps > 0,
    )
}

unsafe extern "C" fn release_result(
    session: LokaiSessionHandleV1,
    result: *mut LokaiExecutionResultV1,
) {
    if !session.is_null() {
        unsafe { (*session.cast::<RuntimeHandle>()).session.active_result = None };
    }
    if !result.is_null() {
        unsafe { *result = LokaiExecutionResultV1::empty() };
    }
}

unsafe extern "C" fn destroy_session(session: LokaiSessionHandleV1) {
    if !session.is_null() {
        unsafe { drop(Box::from_raw(session.cast::<RuntimeHandle>())) };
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
    let cancellation_epoch = unsafe { &(*session.cast::<RuntimeHandle>()).epoch };
    let epoch = unsafe { (*request).cancellation_epoch };
    match cancellation_epoch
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
            ptr: crate::RUNTIME_MODULE_MANIFEST.as_ptr(),
            len: crate::RUNTIME_MODULE_MANIFEST.len() as u64,
        }
    };
    LOKAI_RUNTIME_STATUS_OK
}

fn sha256_u32(values: &[u32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    hasher.finalize().into()
}

pub(crate) fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

const GOVERNED_CPU_CAPS: u64 = if cfg!(feature = "governed-cpu-trial") {
    LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL | LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE
} else {
    0
};

static mut RUNTIME_MODULE: LokaiRuntimeModuleV1 = LokaiRuntimeModuleV1 {
    header: LokaiAbiHeaderV1::new::<LokaiRuntimeModuleV1>(),
    module_kind_flags: LOKAI_MODULE_KIND_MODEL_EXECUTOR
        | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX
        | LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
        | LOKAI_MODULE_CAP_TOPK_TRACE
        | LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE
        | LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
        | GOVERNED_CPU_CAPS
        | LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS,
    module_id: LokaiBytesV1 {
        ptr: MODULE_ID.as_ptr(),
        len: MODULE_ID.len() as u64,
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
#[allow(unused_unsafe)] // Rust 1.75 requires this block; current Rust treats addr_of! as safe.
pub extern "C" fn lokai_runtime_module_v1(host_abi_version: u32) -> *const LokaiRuntimeModuleV1 {
    if host_abi_version != LOKAI_RUNTIME_ABI_VERSION_V1 {
        return ptr::null();
    }
    // The descriptor is initialized once and only exposed as a const pointer;
    // no code in this module mutates or dereferences it through this boundary.
    unsafe { ptr::addr_of!(RUNTIME_MODULE) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_width_is_explicit_and_does_not_grant_unrelated_capabilities() {
        assert!(valid_trace_width(0, false));
        assert!(valid_trace_width(1, false));
        assert!(!valid_trace_width(2, false));
        assert!(!valid_trace_width(0, true));
        assert!(valid_trace_width(MAX_WIDTH, true));
        assert!(!valid_trace_width(MAX_WIDTH + 1, true));
        let flags = unsafe { (*lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1)).module_kind_flags };
        assert_ne!(flags & LOKAI_MODULE_CAP_TOPK_TRACE, 0);
        assert_ne!(flags & LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE, 0);
        let optional = LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL | LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE;
        assert_eq!(flags & optional, if cfg!(feature = "governed-cpu-trial") { optional } else { 0 });
        let manifest: Value = serde_json::from_slice(crate::RUNTIME_MODULE_MANIFEST).unwrap();
        assert_eq!(manifest["ownership"]["live_repair_control"], flags & optional != 0);
        assert_eq!(manifest["ownership"]["native_cpu_token_state"], flags & optional != 0);
        assert_eq!(manifest["execution_assurance"]["production_admission"], false);
        assert_eq!(manifest["execution_limits"]["maximum_topk_trace_width"], MAX_WIDTH);
        assert_eq!(manifest["trace"]["tensor_touch"]["supported"], true);
        assert_eq!(manifest["trace"]["topk"]["supported"], true);
    }

    #[test]
    fn payload_metadata_hash_is_checked_on_the_bytes_loaded() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let bytes = fs::read(&path).unwrap();
        let actual = hex_digest(&Sha256::digest(&bytes).into());
        assert_eq!(read_metadata(&path, Some(&actual)).unwrap(), bytes);
        assert_eq!(read_metadata(&path, Some(&"0".repeat(64))), Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED));
    }

    #[test]
    fn receipt_route_digest_is_bound_to_each_work_unit() {
        let activation = ActivationAuthority {
            contract_sha256: [7; 32],
            runtime_payload_sha256: "a".repeat(64),
            route_binding_sha256: "b".repeat(64),
            hardware_snapshot_sha256: "c".repeat(64),
            runtime_path_admission_sha256: "d".repeat(64),
        };
        for (epoch, digest) in [(2_u64, "e".repeat(64)), (3, "f".repeat(64))] {
            let mut work = json!({"phase_a_work_authority": {
                "schema_version": "lokai.phase_a.work_authority.v1",
                "model_id": MODEL_ID, "backend_id": BACKEND_ID, "runtime_path_id": RUNTIME_PATH_ID,
                "request_id": format!("test-{epoch}"), "phase_a_epoch": epoch,
                "runtime_payload_sha256": activation.runtime_payload_sha256,
                "route_binding_sha256": activation.route_binding_sha256,
                "hardware_snapshot_sha256": activation.hardware_snapshot_sha256,
                "runtime_path_admission_sha256": activation.runtime_path_admission_sha256,
                "capability_route_receipt_sha256": digest,
            }});
            let validate = |value: &Value| {
                validate_work_authority(&serde_json::to_vec(value).unwrap(), &activation, epoch - 1)
            };
            let authority = validate(&work).unwrap();
            assert_eq!(authority.capability_route_receipt_sha256, digest);
            work["phase_a_work_authority"]["capability_route_receipt_sha256"] = Value::Null;
            assert!(validate(&work).is_err());
        }
    }

    #[test]
    fn manifest_discloses_candidate_limits() {
        let value: Value = serde_json::from_slice(crate::RUNTIME_MODULE_MANIFEST).unwrap();
        assert_eq!(value["module_id"], QWEN3_CPU_RUNTIME_MODULE_IDENTITY);
        assert_eq!(value["model_ids"][0], QWEN3_CPU_RUNTIME_MODEL_IDENTITY);
        assert_eq!(value["runtime_path_id"], QWEN3_CPU_RUNTIME_PATH_IDENTITY);
        assert_eq!(value["qtypes"][0], QWEN3_CPU_RUNTIME_QTYPE_IDENTITY);
        assert_eq!(value["execution_assurance"]["production_admission"], false);
        assert_eq!(
            value["execution_limits"]["mission_completion_hard_cap"],
            false
        );
        assert_eq!(
            value["ownership"]["per_work_phase_a_authority_reseal"],
            true
        );
        assert_eq!(value["ownership"]["adaptive_cpu_pool"], true);
        assert_eq!(value["ownership"]["terminal_prompt_output_head_only"], true);
        assert_eq!(
            value["ownership"]["block_major_causal_prefill_canary"],
            true
        );
        assert_eq!(
            value["ownership"]["cpu_pool_selection_boundary"],
            "work_unit"
        );
        assert_eq!(value["execution_assurance"]["monolith_callback"], false);
        let projection_modes = value["cpu"]["projection_modes"].as_array().unwrap();
        for (key, active) in [
            ("classic_block_dot_prefill", cfg!(feature = "block-dot-prefill")),
            ("classic_integer_order", cfg!(feature = "ordered-block-dot")),
            ("cpu_ffn_panels", cfg!(feature = "cpu-ffn-panels")),
            ("q4_integer_decode", cfg!(feature = "q4-vnni-decode")),
            ("q8_integer_decode", cfg!(feature = "q8-offset-decode")),
            ("q4_avx2_prompt_layout", cfg!(feature = "q4-panel-reuse")),
            ("q8_avx2_prompt_layout", cfg!(feature = "q8-packed-tiles")),
        ] {
            assert_eq!(value["cpu"][key].is_string(), cfg!(target_arch = "x86_64") && active, "{key}");
        }
        assert_eq!(value["cpu"]["attention_schedule"], crate::session::cpu_attention_schedule_id());
        if cfg!(target_arch = "aarch64") {
            assert_eq!(projection_modes, &vec!["neon_classic_integer", "scalar"]);
            return;
        }
        assert!(projection_modes.iter().any(|mode| mode == "avx2"));
        assert!(projection_modes.iter().any(|mode| mode == "avx2_q8_decode_wide_prefill"));
        assert!(projection_modes.iter().any(|mode| mode == "avx2_classic_integer"));
        assert!(projection_modes.iter().any(|mode| mode == "avx2_fused_ffn"));
        assert!(projection_modes
            .iter()
            .any(|mode| mode == "avx2_adaptive_ffn_qkv"));
        assert!(projection_modes
            .iter()
            .any(|mode| mode == "avx2_adaptive_row_interleaved"));
        assert!(projection_modes.iter().any(|mode| mode == "scalar"));
        assert_eq!(projection_modes.iter().any(|mode| mode == "avx512"), cfg!(feature = "avx512-canary"));
        #[cfg(feature = "avxvnni-canary")]
        assert!(projection_modes.iter().any(|mode| mode == "avxvnni_ffn"));
        #[cfg(feature = "avxvnni-canary")]
        assert!(projection_modes.iter().any(|mode| mode == "avxvnni_all"));
        #[cfg(feature = "avxvnni-canary")]
        assert!(projection_modes
            .iter()
            .any(|mode| mode == "avxvnni_multirow"));
        #[cfg(not(feature = "avxvnni-canary"))]
        assert!(!projection_modes.iter().any(|mode| mode == "avxvnni_ffn"));
        #[cfg(not(feature = "avxvnni-canary"))]
        assert!(!projection_modes.iter().any(|mode| mode == "avxvnni_all"));
        #[cfg(not(feature = "avxvnni-canary"))]
        assert!(!projection_modes
            .iter()
            .any(|mode| mode == "avxvnni_multirow"));
    }

    #[test]
    fn continuation_accounting_only_claims_steps_beyond_the_initial_window() {
        let continued = continuation_accounting(true, 4, 9);
        assert_eq!(continued, (4, 5, true));
        assert_eq!(continuation_accounting(true, 9, 4), (9, 0, false));
        assert_eq!(continuation_accounting(false, 4, 9), (4, 5, false));
    }

    #[test]
    fn runtime_module_contract_is_complete() {
        let module = unsafe { &*lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1) };
        assert!(module.is_well_formed());
        assert_ne!(module.module_build_sha256, [0; 32]);
        assert!(lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1 + 1).is_null());
    }

    #[test]
    fn payload_rejects_relative_paths_and_wrong_identity() {
        let payload = serde_json::to_vec(&json!({
            "schema_version": RUNTIME_PAYLOAD_SCHEMA,
            "model_id": MODEL_ID,
            "backend_id": BACKEND_ID,
            "runtime_path_id": RUNTIME_PATH_ID,
            "pack_root": "relative",
            "model_config_path": "relative",
            "tensor_map_path": "relative",
            "identity_manifest_path": "relative",
            "context_capacity_rows": 64,
        }))
        .unwrap();
        assert!(parse_runtime_payload(&payload).is_err());

        let mut wrong: Value = serde_json::from_slice(&payload).unwrap();
        wrong["model_id"] = json!("not_the_model");
        assert!(parse_runtime_payload(&serde_json::to_vec(&wrong).unwrap()).is_err());
    }

    #[test]
    fn payload_seals_blockwise_prefill_threshold() {
        let root = std::env::current_dir().unwrap();
        let mut payload = json!({
            "schema_version": RUNTIME_PAYLOAD_SCHEMA,
            "model_id": MODEL_ID,
            "backend_id": BACKEND_ID,
            "runtime_path_id": RUNTIME_PATH_ID,
            "pack_root": root,
            "model_config_relative_path": "model_config.json",
            "tensor_map_relative_path": "tensor_map.json",
            "identity_manifest_path": root.join("identity.json"),
            "context_capacity_rows": 64,
            "prefill_mode": "block_major_causal_canary",
            "blockwise_prefill_min_rows": 16,
        });
        let parsed = parse_runtime_payload(&serde_json::to_vec(&payload).unwrap()).unwrap();
        assert!(parsed.blockwise_prefill_canary);
        assert_eq!(parsed.blockwise_prefill_min_rows, 16);

        payload["blockwise_prefill_min_rows"] = json!(1);
        assert!(parse_runtime_payload(&serde_json::to_vec(&payload).unwrap()).is_err());
        payload["blockwise_prefill_min_rows"] = json!(16);
        payload["prefill_mode"] = json!("unsealed_auto");
        assert!(parse_runtime_payload(&serde_json::to_vec(&payload).unwrap()).is_err());
    }
}
