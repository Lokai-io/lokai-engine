use crate::execution_trace::{
    build_tensor_touch_plan, build_tensor_touch_trace, build_topk_trace, TensorTouchPlan,
};
use lokai_model_gemma4::Gemma4CpuTokenTextSession;
use lokai_runtime_abi::*;
use lokai_runtime_core::{
    emit_execution_trace_payload, execution_trace_file_path_raw, execution_trace_file_stats,
    AdaptiveCompletionContract, AdaptiveCompletionState,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[cfg(feature = "bf16")]
pub const GEMMA4_CPU_RUNTIME_MODULE_IDENTITY: &str = "lokai.model.gemma4_e2b.bf16.cpu";
#[cfg(feature = "q8_0_g32")]
pub const GEMMA4_CPU_RUNTIME_MODULE_IDENTITY: &str = "lokai.model.gemma4_e2b.q8_0_g32.cpu";
const MODULE_ID: &[u8] = GEMMA4_CPU_RUNTIME_MODULE_IDENTITY.as_bytes();
const MODEL_ID: &str = "gemma4_e2b_it_safetensors_source";
const BACKEND_ID: &str = "cpu";
#[cfg(feature = "bf16")]
const RUNTIME_PATH_ID: &str = "gemma4.bf16.cpu.spine";
#[cfg(feature = "q8_0_g32")]
const RUNTIME_PATH_ID: &str = "gemma4.q8_0_g32.cpu.spine";
#[cfg(feature = "bf16")]
const RUNTIME_PAYLOAD_SCHEMA: &str = "lokai.gemma4.bf16.cpu.runtime_payload.v1";
#[cfg(feature = "q8_0_g32")]
const RUNTIME_PAYLOAD_SCHEMA: &str = "lokai.gemma4.q8_0_g32.cpu.runtime_payload.v1";
#[cfg(feature = "q8_0_g32")]
const QUANTIZATION_CONTRACT: &str = "ggml_q8_0_g32_v1";
#[cfg(feature = "q8_0_g32")]
const QUANTIZED_MODEL_ID: &str = "gemma4_e2b_it_q8_0_g32_multimodal_safe_v1";
const PHASE_A_BINDING_SCHEMA: &str = "lokai.phase_a.runtime_module_binding.v1";
const PHASE_A_WORK_AUTHORITY_SCHEMA: &str = "lokai.phase_a.work_authority.v1";
const MAX_CONTRACT_BYTES: usize = 4 * 1024 * 1024;
const MAX_TOPK_WIDTH: u32 = 256;
const LAYER_COUNT: usize = 35;

#[derive(Debug)]
struct RuntimePayload {
    bindings_path: PathBuf,
    bridge_plan_path: PathBuf,
    pack_root: PathBuf,
    pack_provenance_path: PathBuf,
    bindings_sha256: String,
    bridge_plan_sha256: String,
    pack_provenance_sha256: String,
    admitted_manifest_sha256: [u8; 32],
    source_artifact_sha256: [u8; 32],
    chunk_rows: usize,
    rms_eps: f32,
    softcap: f32,
    stop_token_ids: Vec<usize>,
}

struct ExecutionBuffers {
    output_token_ids: Vec<u32>,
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

#[derive(Debug)]
struct ActivationAuthority {
    contract_sha256: [u8; 32],
    runtime_payload_sha256: String,
    route_binding_sha256: String,
    hardware_snapshot_sha256: String,
    runtime_path_admission_sha256: String,
}

struct RuntimeSession {
    owner: Gemma4CpuTokenTextSession,
    payload: RuntimePayload,
    tensor_touch_plan: TensorTouchPlan,
    active_result: Option<ExecutionBuffers>,
    cancellation_epoch: AtomicU64,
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

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn required_sha256(root: &Value, field: &str) -> Result<String, String> {
    let value = root.get(field).and_then(Value::as_str).unwrap_or_default();
    if !valid_sha256(value) {
        return Err(format!("gemma4_cpu_sha256_invalid:{field}"));
    }
    Ok(value.to_ascii_lowercase())
}

fn required_sha256_bytes(root: &Value, field: &str) -> Result<[u8; 32], String> {
    let value = required_sha256(root, field)?;
    let mut digest = [0u8; 32];
    for (index, pair) in value.as_bytes().chunks_exact(2).enumerate() {
        let text =
            std::str::from_utf8(pair).map_err(|_| format!("gemma4_cpu_sha256_invalid:{field}"))?;
        digest[index] = u8::from_str_radix(text, 16)
            .map_err(|_| format!("gemma4_cpu_sha256_invalid:{field}"))?;
    }
    if digest == [0; 32] {
        return Err(format!("gemma4_cpu_sha256_zero:{field}"));
    }
    Ok(digest)
}

fn parse_absolute_path(root: &Value, field: &str) -> Result<PathBuf, String> {
    let path = root
        .get(field)
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| format!("gemma4_cpu_runtime_payload_path_missing:{field}"))?;
    if !path.is_absolute() {
        return Err(format!(
            "gemma4_cpu_runtime_payload_path_not_absolute:{field}"
        ));
    }
    Ok(path)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|error| {
        format!(
            "gemma4_cpu_source_identity_read_failed:{}:{error}",
            path.display()
        )
    })?;
    Ok(hex_digest(&Sha256::digest(bytes).into()))
}

fn validate_file_identity(path: &Path, expected: &str, label: &str) -> Result<(), String> {
    let actual = sha256_file(path)?;
    if actual != expected {
        return Err(format!(
            "gemma4_cpu_source_identity_mismatch:{label}:{actual}!={expected}"
        ));
    }
    Ok(())
}

#[cfg(feature = "q8_0_g32")]
fn count_quantized_bindings(value: &Value) -> Result<usize, String> {
    match value {
        Value::Array(values) => values.iter().try_fold(0usize, |count, value| {
            count_quantized_bindings(value).map(|nested| count + nested)
        }),
        Value::Object(values) => {
            if let Some(dtype) = values.get("mlf_dtype").and_then(Value::as_str) {
                if !matches!(dtype, "bf16" | "q8_0") {
                    return Err(format!("gemma4_cpu_q8_binding_dtype_not_admitted:{dtype}"));
                }
            }
            let own = values
                .get("ggml_quant_contract")
                .and_then(Value::as_object)
                .and_then(|contract| contract.get("id"))
                .and_then(Value::as_str)
                .map(|contract| {
                    if contract == QUANTIZATION_CONTRACT {
                        Ok(1usize)
                    } else {
                        Err(format!(
                            "gemma4_cpu_q8_binding_contract_not_admitted:{contract}"
                        ))
                    }
                })
                .transpose()?
                .unwrap_or_default();
            values.values().try_fold(own, |count, value| {
                count_quantized_bindings(value).map(|nested| count + nested)
            })
        }
        _ => Ok(0),
    }
}

#[cfg(feature = "q8_0_g32")]
fn validate_q8_candidate_identity(payload: &RuntimePayload) -> Result<(), String> {
    let bindings: Value = serde_json::from_slice(
        &fs::read(&payload.bindings_path)
            .map_err(|error| format!("gemma4_cpu_q8_bindings_read_failed:{error}"))?,
    )
    .map_err(|error| format!("gemma4_cpu_q8_bindings_parse_failed:{error}"))?;
    let quantized_bindings = count_quantized_bindings(&bindings)?;
    if quantized_bindings != 317 {
        return Err(format!(
            "gemma4_cpu_q8_binding_count_mismatch:{quantized_bindings}!=317"
        ));
    }

    let provenance: Value = serde_json::from_slice(
        &fs::read(&payload.pack_provenance_path)
            .map_err(|error| format!("gemma4_cpu_q8_provenance_read_failed:{error}"))?,
    )
    .map_err(|error| format!("gemma4_cpu_q8_provenance_parse_failed:{error}"))?;
    let derivation = provenance
        .get("derivation")
        .and_then(Value::as_object)
        .ok_or_else(|| "gemma4_cpu_q8_provenance_derivation_missing".to_string())?;
    if derivation.get("contract").and_then(Value::as_str) != Some(QUANTIZATION_CONTRACT)
        || derivation.get("model_id").and_then(Value::as_str) != Some(QUANTIZED_MODEL_ID)
        || derivation.get("promotion_blocked").and_then(Value::as_bool) != Some(true)
    {
        return Err("gemma4_cpu_q8_provenance_identity_mismatch".into());
    }
    Ok(())
}

fn parse_runtime_payload(bytes: &[u8]) -> Result<RuntimePayload, String> {
    let root: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("gemma4_cpu_runtime_payload_parse:{error}"))?;
    if root.get("schema_version").and_then(Value::as_str) != Some(RUNTIME_PAYLOAD_SCHEMA)
        || root.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || root.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || root.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("gemma4_cpu_runtime_payload_identity_mismatch".into());
    }
    #[cfg(feature = "q8_0_g32")]
    if root.get("quantization_contract").and_then(Value::as_str) != Some(QUANTIZATION_CONTRACT)
        || root.get("quantized_model_id").and_then(Value::as_str) != Some(QUANTIZED_MODEL_ID)
    {
        return Err("gemma4_cpu_q8_runtime_payload_identity_mismatch".into());
    }
    let chunk_rows = root
        .get("chunk_rows")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| (1..=262_144).contains(value))
        .ok_or_else(|| "gemma4_cpu_runtime_payload_chunk_rows_invalid".to_string())?;
    let rms_eps = root
        .get("rms_eps")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value > 0.0 && *value <= f32::MAX as f64)
        .ok_or_else(|| "gemma4_cpu_runtime_payload_rms_eps_invalid".to_string())?
        as f32;
    let softcap = root
        .get("softcap")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value > 0.0 && *value <= f32::MAX as f64)
        .ok_or_else(|| "gemma4_cpu_runtime_payload_softcap_invalid".to_string())?
        as f32;
    let stop_token_ids = root
        .get("stop_token_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| "gemma4_cpu_runtime_payload_stop_ids_missing".to_string())?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| "gemma4_cpu_runtime_payload_stop_id_invalid".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if root.get("source_identity_kind").and_then(Value::as_str)
        != Some("derived_mlf_payload_manifest_v1")
    {
        return Err("gemma4_cpu_runtime_payload_source_identity_kind_invalid".into());
    }
    let payload = RuntimePayload {
        bindings_path: parse_absolute_path(&root, "bindings_path")?,
        bridge_plan_path: parse_absolute_path(&root, "bridge_plan_path")?,
        pack_root: parse_absolute_path(&root, "pack_root")?,
        pack_provenance_path: parse_absolute_path(&root, "pack_provenance_path")?,
        bindings_sha256: required_sha256(&root, "bindings_sha256")?,
        bridge_plan_sha256: required_sha256(&root, "bridge_plan_sha256")?,
        pack_provenance_sha256: required_sha256(&root, "pack_provenance_sha256")?,
        admitted_manifest_sha256: required_sha256_bytes(&root, "admitted_manifest_sha256")?,
        source_artifact_sha256: required_sha256_bytes(&root, "source_artifact_sha256")?,
        chunk_rows,
        rms_eps,
        softcap,
        stop_token_ids,
    };
    validate_file_identity(&payload.bindings_path, &payload.bindings_sha256, "bindings")?;
    validate_file_identity(
        &payload.bridge_plan_path,
        &payload.bridge_plan_sha256,
        "bridge_plan",
    )?;
    validate_file_identity(
        &payload.pack_provenance_path,
        &payload.pack_provenance_sha256,
        "pack_provenance",
    )?;
    if !payload.pack_root.is_dir() {
        return Err("gemma4_cpu_runtime_payload_pack_root_not_directory".into());
    }
    #[cfg(feature = "q8_0_g32")]
    validate_q8_candidate_identity(&payload)?;
    Ok(payload)
}

fn validate_phase_a(
    bytes: &[u8],
    declared_sha256: [u8; 32],
    runtime_payload: &[u8],
) -> Result<ActivationAuthority, String> {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    if digest != declared_sha256 {
        return Err("gemma4_cpu_phase_a_digest_mismatch".into());
    }
    let root: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("gemma4_cpu_phase_a_parse:{error}"))?;
    if root.get("schema_version").and_then(Value::as_str) != Some(PHASE_A_BINDING_SCHEMA)
        || root.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || root.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || root.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("gemma4_cpu_phase_a_identity_mismatch".into());
    }
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    if root.get("runtime_payload_sha256").and_then(Value::as_str)
        != Some(hex_digest(&payload_sha256).as_str())
    {
        return Err("gemma4_cpu_phase_a_runtime_payload_mismatch".into());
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
) -> Result<(u64, [u8; 32], String), String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("gemma4_cpu_work_contract_parse:{error}"))?;
    let authority = root
        .get("phase_a_work_authority")
        .ok_or_else(|| "gemma4_cpu_work_authority_missing".to_string())?;
    if authority.get("schema_version").and_then(Value::as_str)
        != Some(PHASE_A_WORK_AUTHORITY_SCHEMA)
        || authority.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || authority.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || authority.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("gemma4_cpu_work_authority_identity_mismatch".into());
    }
    let request_id = authority
        .get("request_id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && value.len() <= 4096)
        .ok_or_else(|| "gemma4_cpu_work_authority_request_id_invalid".to_string())?;
    let phase_a_epoch = authority
        .get("phase_a_epoch")
        .and_then(Value::as_u64)
        .filter(|value| *value > last_phase_a_epoch)
        .ok_or_else(|| "gemma4_cpu_work_authority_epoch_not_monotonic".to_string())?;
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
                "gemma4_cpu_work_authority_binding_mismatch:{field}"
            ));
        }
    }
    required_sha256(authority, "capability_route_receipt_sha256")?;
    let authority_bytes = serde_json::to_vec(authority)
        .map_err(|error| format!("gemma4_cpu_work_authority_serialize:{error}"))?;
    Ok((
        phase_a_epoch,
        Sha256::digest(authority_bytes).into(),
        request_id.to_owned(),
    ))
}

fn completion_contract(
    work_contract: &[u8],
    maximum_steps: usize,
    vocabulary: usize,
) -> Result<AdaptiveCompletionContract, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("gemma4_cpu_completion_contract_parse:{error}"))?;
    let candidate = if matches!(
        root.get("schema_version").and_then(Value::as_str),
        Some("lokai.adaptive_completion.v1") | Some("lokai.qwen35_adaptive_completion.v1")
    ) {
        &root
    } else if let Some(candidate) = root
        .get("adaptive_completion")
        .or_else(|| root.get("warden"))
    {
        candidate
    } else {
        return AdaptiveCompletionContract::from_json(
            r#"{"schema_version":"lokai.adaptive_completion.v1","enabled":false}"#,
            maximum_steps,
            vocabulary,
        );
    };
    AdaptiveCompletionContract::from_json(
        &serde_json::to_string(candidate).map_err(|error| error.to_string())?,
        maximum_steps,
        vocabulary,
    )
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
    let tensor_touch_plan = match build_tensor_touch_plan(
        &payload.bindings_path,
        &payload.pack_root,
        payload.admitted_manifest_sha256,
        payload.source_artifact_sha256,
        LAYER_COUNT,
    ) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    let layer_sequence = (0..LAYER_COUNT).collect::<Vec<_>>();
    let owner = match Gemma4CpuTokenTextSession::open(
        &payload.bindings_path,
        &payload.bridge_plan_path,
        &payload.pack_root,
        &layer_sequence,
    ) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    let session = Box::new(RuntimeSession {
        owner,
        payload,
        tensor_touch_plan,
        active_result: None,
        cancellation_epoch: AtomicU64::new(0),
        poisoned: false,
        activation_authority,
        last_phase_a_epoch: request.phase_a_epoch,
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
    let state = unsafe { &mut *session.cast::<RuntimeSession>() };
    if state.cancellation_epoch.load(Ordering::Acquire) > 0 {
        return LOKAI_RUNTIME_STATUS_CANCELLED;
    }
    if state.poisoned || state.active_result.is_some() {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    let request = unsafe { &*request };
    let unsupported_flags = LOKAI_EXECUTION_FLAG_ALLOW_TOOL_PROPOSALS
        | LOKAI_EXECUTION_FLAG_REQUIRE_MULTIMODAL_WORK_UNIT;
    let capture_topk = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE != 0;
    let capture_tensor_touch =
        request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE != 0;
    if request.input.row_count != 1
        || request.input.token_count == 0
        || request.requested_steps == 0
        || request.maximum_steps < request.requested_steps
        || request.topk_trace_width > MAX_TOPK_WIDTH
        || (capture_topk && request.topk_trace_width == 0)
        || request.execution_flags & unsupported_flags != 0
    {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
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
    let (phase_a_epoch, authority_sha256, request_id) = match validate_work_authority(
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
    }
    .iter()
    .map(|value| *value as usize)
    .collect::<Vec<_>>();
    let contract = match completion_contract(
        work_contract,
        request.maximum_steps as usize,
        state.owner.vocabulary_size(),
    ) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    let adaptive_flag = request.execution_flags & LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS != 0;
    if contract.enabled != adaptive_flag
        || (!contract.enabled && request.maximum_steps != request.requested_steps)
    {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    let top_k = request.topk_trace_width.max(1) as usize;

    state.poisoned = true;
    let started = Instant::now();
    let (execution, warden_receipt) = if contract.enabled {
        match state.owner.generate_adaptive_greedy(
            &token_ids,
            request.maximum_steps as usize,
            top_k,
            state.payload.chunk_rows,
            state.payload.rms_eps,
            state.payload.softcap,
            &contract,
        ) {
            Ok(value) => value,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        }
    } else {
        let execution = match state.owner.generate_greedy(
            &token_ids,
            request.requested_steps as usize,
            top_k,
            state.payload.chunk_rows,
            state.payload.rms_eps,
            state.payload.softcap,
            &state.payload.stop_token_ids,
        ) {
            Ok(value) => value,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        };
        let mut warden = AdaptiveCompletionState::new(&contract);
        warden.finalize_budget(&contract);
        let receipt = warden.as_json(&contract, execution.generated_steps);
        (execution, receipt)
    };
    let output_token_ids = match execution
        .generated_ids
        .iter()
        .map(|value| u32::try_from(*value))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    let generated_steps = execution.generated_steps as u64;
    let topk_trace = if capture_topk {
        match build_topk_trace(
            request.topk_trace_width,
            work_contract_sha256,
            &execution.decode_steps,
        ) {
            Ok(value) => value,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        }
    } else {
        Vec::new()
    };
    let topk_trace_record_count = if capture_topk { generated_steps } else { 0 };
    let topk_trace_sha256 = if topk_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&topk_trace).into()
    };
    let body_execution_count = generated_steps.saturating_add(1);
    let embedding_execution_count = body_execution_count;
    let output_execution_count = generated_steps;
    let tensor_touch_trace = if capture_tensor_touch {
        match build_tensor_touch_trace(
            &state.tensor_touch_plan,
            body_execution_count,
            embedding_execution_count,
            output_execution_count,
        ) {
            Ok(value) => value,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        }
    } else {
        Vec::new()
    };
    let tensor_touch_trace_record_count = if capture_tensor_touch {
        state.tensor_touch_plan.entries.len() as u64
    } else {
        0
    };
    let tensor_touch_trace_sha256 = if tensor_touch_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&tensor_touch_trace).into()
    };
    let topk_trace_sidecar_enqueued = !topk_trace.is_empty()
        && emit_execution_trace_payload(
            LOKAI_EXECUTION_TRACE_KIND_TOPK,
            topk_trace_record_count,
            &topk_trace,
            topk_trace_sha256,
        );
    let tensor_touch_trace_sidecar_enqueued = !tensor_touch_trace.is_empty()
        && emit_execution_trace_payload(
            LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
            tensor_touch_trace_record_count,
            &tensor_touch_trace,
            tensor_touch_trace_sha256,
        );
    let execution_trace_sidecar_stats = execution_trace_file_stats();
    let mut receipt_value = match serde_json::to_value(execution) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    state.last_phase_a_epoch = phase_a_epoch;
    receipt_value["runtime_module_id"] = json!(GEMMA4_CPU_RUNTIME_MODULE_IDENTITY);
    receipt_value["runtime_path_id"] = json!(RUNTIME_PATH_ID);
    receipt_value["projection_provider"] =
        json!(lokai_model_gemma4::gemma4_q8_projection_provider_id());
    receipt_value["monolith_callback"] = json!(false);
    receipt_value["python_hot_callback"] = json!(false);
    receipt_value["torch_used"] = json!(false);
    receipt_value["production_admission"] = json!(false);
    receipt_value["work_unit_contract_sha256"] = json!(hex_digest(&work_contract_sha256));
    receipt_value["activation_authority_sha256"] =
        json!(hex_digest(&state.activation_authority.contract_sha256));
    receipt_value["phase_a_work_authority"] = json!({
        "request_id": request_id,
        "phase_a_epoch": phase_a_epoch,
        "authority_sha256": hex_digest(&authority_sha256),
        "per_work_phase_a_authority_reseal": true,
    });
    receipt_value["adaptive_completion_contract"] =
        contract.as_json(request.maximum_steps as usize);
    receipt_value["native_warden"] = warden_receipt;
    receipt_value["phase_a_catalog_sha256"] =
        json!(hex_digest(&state.tensor_touch_plan.catalog_sha256));
    receipt_value["topk_trace"] = json!({
        "captured": capture_topk,
        "schema_version": if capture_topk { "lokai.topk_trace.v1" } else { "" },
        "width": if capture_topk { request.topk_trace_width } else { 0 },
        "record_count": topk_trace_record_count,
        "byte_count": topk_trace.len(),
        "sha256": if capture_topk { hex_digest(&topk_trace_sha256) } else { String::new() },
        "transport": if capture_topk { "abi_result_binary_extension" } else { "none" },
        "native_binary_sidecar_enqueued": topk_trace_sidecar_enqueued,
    });
    receipt_value["tensor_touch_trace"] = json!({
        "captured": capture_tensor_touch,
        "schema_version": if capture_tensor_touch { "lokai.tensor_touch_trace.v1" } else { "" },
        "counter_scope": if capture_tensor_touch {
            "source_session_cumulative_compute_current_work"
        } else {
            "none"
        },
        "record_count": tensor_touch_trace_record_count,
        "byte_count": tensor_touch_trace.len(),
        "sha256": if capture_tensor_touch { hex_digest(&tensor_touch_trace_sha256) } else { String::new() },
        "transport": if capture_tensor_touch { "abi_result_binary_extension" } else { "none" },
        "native_binary_sidecar_enqueued": tensor_touch_trace_sidecar_enqueued,
        "native_counters": {
            "source_activations": state.tensor_touch_plan.entries.len(),
            "body_executions": body_execution_count,
            "embedding_executions": embedding_execution_count,
            "output_head_executions": output_execution_count,
        },
    });
    receipt_value["execution_trace_sidecar"] = json!({
        "schema_version": "lokai.execution_trace_binary_direct.v1",
        "configured": execution_trace_file_path_raw().is_some(),
        "writer": "lokai_runtime_core_async_binary_v1",
        "json_payloads": false,
        "write_count": execution_trace_sidecar_stats.0,
        "async_enqueued": execution_trace_sidecar_stats.1,
        "async_backpressure": execution_trace_sidecar_stats.2,
        "async_disconnected": execution_trace_sidecar_stats.3,
    });
    receipt_value["unsupported_capabilities"] = json!({
        "tool_proposals": true,
        "multimodal_execution": true,
    });
    let receipt = match serde_json::to_vec(&receipt_value) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    let module_elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let generated_token_ids_sha256 = sha256_u32(&output_token_ids);
    let receipt_sha256 = Sha256::digest(&receipt).into();
    state.active_result = Some(ExecutionBuffers {
        output_token_ids,
        receipt,
        topk_trace,
        topk_trace_record_count,
        topk_trace_sha256,
        tensor_touch_trace,
        tensor_touch_trace_record_count,
        tensor_touch_trace_sha256,
        traces: Vec::new(),
        generated_token_ids_sha256,
        receipt_sha256,
        module_elapsed_ns,
    });
    state.poisoned = false;
    let active = state.active_result.as_mut().expect("stored above");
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
        extensions[0] = LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1;
        extensions[1] = active.traces.as_ptr() as usize as u64;
        extensions[2] = active.traces.len() as u64;
    }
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
    LOKAI_RUNTIME_STATUS_OK
}

unsafe extern "C" fn release_result(
    session: LokaiSessionHandleV1,
    result: *mut LokaiExecutionResultV1,
) {
    if !session.is_null() {
        unsafe { (*session.cast::<RuntimeSession>()).active_result = None };
    }
    if !result.is_null() {
        unsafe { *result = LokaiExecutionResultV1::empty() };
    }
}

unsafe extern "C" fn destroy_session(session: LokaiSessionHandleV1) {
    if !session.is_null() {
        unsafe { drop(Box::from_raw(session.cast::<RuntimeSession>())) };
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
    let state = unsafe { &*session.cast::<RuntimeSession>() };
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

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

static mut RUNTIME_MODULE: LokaiRuntimeModuleV1 = LokaiRuntimeModuleV1 {
    header: LokaiAbiHeaderV1::new::<LokaiRuntimeModuleV1>(),
    module_kind_flags: LOKAI_MODULE_KIND_MODEL_EXECUTOR
        | LOKAI_MODULE_TRUST_REQUIRES_SANDBOX
        | LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL
        | LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
        | LOKAI_MODULE_CAP_EXACT_LIFECYCLE_RECEIPTS
        | LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL
        | LOKAI_MODULE_CAP_TOPK_TRACE
        | LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE,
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
#[allow(unused_unsafe)]
pub extern "C" fn lokai_runtime_module_v1(host_abi_version: u32) -> *const LokaiRuntimeModuleV1 {
    if host_abi_version != LOKAI_RUNTIME_ABI_VERSION_V1 {
        return ptr::null();
    }
    unsafe { ptr::addr_of!(RUNTIME_MODULE) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_discloses_fail_closed_candidate_limits() {
        let value: Value = serde_json::from_slice(crate::RUNTIME_MODULE_MANIFEST).unwrap();
        assert_eq!(value["module_id"], GEMMA4_CPU_RUNTIME_MODULE_IDENTITY);
        assert_eq!(value["model_ids"][0], MODEL_ID);
        assert_eq!(value["runtime_path_id"], RUNTIME_PATH_ID);
        assert_eq!(
            value["runtime_payload_contract"]["schema_version"],
            RUNTIME_PAYLOAD_SCHEMA
        );
        assert_eq!(
            value["runtime_payload_contract"]["path_hash_pairs"]
                .as_array()
                .map(Vec::len),
            Some(3)
        );
        assert_eq!(value["execution_assurance"]["production_admission"], false);
        assert_eq!(value["execution_assurance"]["native_warden"], true);
        assert_eq!(value["execution_assurance"]["adaptive_completion"], true);
        assert_eq!(value["execution_assurance"]["binary_topk_trace"], true);
        assert_eq!(value["execution_assurance"]["tensor_touch_trace"], true);
        assert_eq!(value["trace"]["topk"]["binary_sidecar"], true);
        assert_eq!(value["trace"]["tensor_touch"]["supported"], true);
        assert_eq!(value["multimodal"]["execution_qualified"], false);
        assert_eq!(
            value["execution_limits"]["mission_completion_hard_cap"],
            false
        );
        #[cfg(feature = "bf16")]
        assert_eq!(value["qtypes"], json!(["BF16"]));
        #[cfg(feature = "q8_0_g32")]
        {
            assert_eq!(value["qtypes"], json!(["Q8_0"]));
            assert_eq!(value["retained_source_qtypes"], json!(["BF16"]));
            assert_eq!(value["quantization_contract"], QUANTIZATION_CONTRACT);
        }
    }

    #[cfg(feature = "q8_0_g32")]
    #[test]
    fn q8_identity_rejects_foreign_packed_contracts() {
        let foreign = json!({
            "tensor": {
                "mlf_dtype": "q4_0",
                "ggml_quant_contract": {"id": "ggml_q4_0_g32_v1"}
            }
        });
        let error = count_quantized_bindings(&foreign).unwrap_err();
        assert!(error.starts_with("gemma4_cpu_q8_binding_dtype_not_admitted:"));
    }

    #[test]
    fn module_descriptor_is_well_formed_and_abi_bound() {
        let module = unsafe { &*lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1) };
        assert!(module.is_well_formed());
        assert_ne!(
            module.module_kind_flags & LOKAI_MODULE_CAP_NATIVE_WARDEN_TOKEN_CONTROL,
            0
        );
        assert_ne!(module.module_kind_flags & LOKAI_MODULE_CAP_TOPK_TRACE, 0);
        assert_ne!(
            module.module_kind_flags & LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE,
            0
        );
        assert!(!module.claims_full_glass_box_capabilities());
        assert!(module.has_consistent_assurance_claim());
        assert!(lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1 + 1).is_null());
    }
}
