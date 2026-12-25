//! Fail-closed Bonsai Q1 bounded row-set runtime ABI.

#[cfg(target_os = "linux")]
use lokai_model_qwen36_core::Qwen35AdaptiveCompletionContract;
use lokai_model_qwen36_core::Qwen35RuntimeActivation;
#[cfg(target_os = "linux")]
use lokai_model_qwen36_session::{work_session_contract, WorkSessionContract};
use lokai_runtime_abi::*;
#[cfg(target_os = "linux")]
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(target_os = "linux")]
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Instant;

#[cfg(target_os = "linux")]
use crate::tensor_touch::{
    build_tensor_touch_plan, build_tensor_touch_trace, TensorTouchPlanEntry,
};

pub const QWEN35_BONSAI_Q1_ROW_SET_MODULE_IDENTITY: &str =
    "lokai.model.qwen35_bonsai.q1.row_set.cuda";
const RUNTIME_MODULE_ID: &[u8] = QWEN35_BONSAI_Q1_ROW_SET_MODULE_IDENTITY.as_bytes();
const MODEL_ID: &str = "prism_bonsai_27b_q1_0_g128";
const BACKEND_ID: &str = "cuda";
const RUNTIME_PATH_ID: &str = "qwen3_5_hybrid.q1.row_set.cuda.spine";
#[cfg(all(
    not(feature = "row-set-physical-8"),
    not(feature = "row-set-group4-ffn")
))]
const QUALIFIED_PROFILE_ID: &str = "qwen35_bonsai_q1_row_set_cuda_qualified_v1";
#[cfg(all(feature = "row-set-physical-8", not(feature = "row-set-group4-ffn")))]
const QUALIFIED_PROFILE_ID: &str = "qwen35_bonsai_q1_row_set_cuda_pb8_candidate_v1";
#[cfg(all(not(feature = "row-set-physical-8"), feature = "row-set-group4-ffn"))]
const QUALIFIED_PROFILE_ID: &str = "qwen35_bonsai_q1_row_set_cuda_group4_ffn_candidate_v1";
#[cfg(all(feature = "row-set-physical-8", feature = "row-set-group4-ffn"))]
const QUALIFIED_PROFILE_ID: &str = "qwen35_bonsai_q1_row_set_cuda_pb8_group4_ffn_candidate_v1";
const VOCAB_SIZE: usize = 248_320;
#[cfg(not(feature = "row-set-physical-8"))]
const PHYSICAL_WIDTH: usize = 4;
#[cfg(feature = "row-set-physical-8")]
const PHYSICAL_WIDTH: usize = 8;
const MAXIMUM_LOGICAL_WIDTH: usize = 20;
const MAXIMUM_CONTEXT_ROWS: usize = lokai_model_qwen36_core::QWEN35_Q1_CONTEXT_MAX_ROWS;
// Row-set prefill advances persistent row state token-major and does not use
// the PB1 prompt-batch arena. Reserve one context row for governed decode.
const MAXIMUM_PROMPT_ROWS: usize = MAXIMUM_CONTEXT_ROWS - 1;
const MAXIMUM_STEPS: u32 = MAXIMUM_CONTEXT_ROWS as u32;
const MAXIMUM_TOPK_TRACE_WIDTH: u32 = 2;
#[cfg(target_os = "linux")]
const PHASE_A_WORK_AUTHORITY_SCHEMA_V1: &str = "lokai.phase_a.work_authority.v1";
#[cfg(target_os = "linux")]
static CUDA_ACTIVATION_LOCK: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
const QUALIFIED_PROFILE_FLAGS_BASE: [&str; 19] = [
    "LOKAI_Q1_Q8_FFN_SPLIT_K4_PAIR",
    "LOKAI_Q1_Q8_FFN_SPLIT_K4_DOWN",
    "LOKAI_Q1_Q8_FFN_SPLIT_K4_PACKED_FACTORS",
    "LOKAI_Q1_Q8_FFN_SPLIT_K4_VECTOR_ACTIVATION",
    "LOKAI_Q1_Q8_FFN_PAIR_OCCUPANCY12",
    "LOKAI_Q1_DECODE_FUSED_FFN_NORM_Q8",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_INPUT",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OUTPUT",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_PACKED_FACTORS",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_VECTOR_ACTIVATION",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OCCUPANCY10",
    "LOKAI_Q1_DECODE_FUSED_ATTENTION_NORM_Q8",
    "LOKAI_Q1_LINEAR_RECURRENT_SHARED_QK_UPDATE_OUTPUT",
    "LOKAI_Q1_LINEAR_RECURRENT_PARALLEL_STATE",
    "LOKAI_Q1_DECODE_STATIC_ATTENTION_INPUT",
    "LOKAI_Q1_EXACT_PREFILL_ACTIVATED_DOWN_STATIC_TILE8",
    "LOKAI_Q1_FULL_APPEND_KV_PARALLEL",
    "LOKAI_Q1_FULL_QUERY_PARALLEL",
    "LOKAI_Q1_ROW_SET_PAIRED_FFN",
];

#[cfg(all(target_os = "linux", not(feature = "row-set-group4-ffn")))]
const QUALIFIED_PROFILE_FLAGS: &[&str] = &QUALIFIED_PROFILE_FLAGS_BASE;

#[cfg(all(target_os = "linux", feature = "row-set-group4-ffn"))]
const QUALIFIED_PROFILE_FLAGS: &[&str] = &[
    "LOKAI_Q1_Q8_FFN_SPLIT_K4_PAIR",
    "LOKAI_Q1_Q8_FFN_SPLIT_K4_DOWN",
    "LOKAI_Q1_Q8_FFN_SPLIT_K4_PACKED_FACTORS",
    "LOKAI_Q1_Q8_FFN_SPLIT_K4_VECTOR_ACTIVATION",
    "LOKAI_Q1_Q8_FFN_PAIR_OCCUPANCY12",
    "LOKAI_Q1_DECODE_FUSED_FFN_NORM_Q8",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_INPUT",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OUTPUT",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_PACKED_FACTORS",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_VECTOR_ACTIVATION",
    "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OCCUPANCY10",
    "LOKAI_Q1_DECODE_FUSED_ATTENTION_NORM_Q8",
    "LOKAI_Q1_LINEAR_RECURRENT_SHARED_QK_UPDATE_OUTPUT",
    "LOKAI_Q1_LINEAR_RECURRENT_PARALLEL_STATE",
    "LOKAI_Q1_DECODE_STATIC_ATTENTION_INPUT",
    "LOKAI_Q1_EXACT_PREFILL_ACTIVATED_DOWN_STATIC_TILE8",
    "LOKAI_Q1_FULL_APPEND_KV_PARALLEL",
    "LOKAI_Q1_FULL_QUERY_PARALLEL",
    "LOKAI_Q1_ROW_SET_PAIRED_FFN",
    "LOKAI_Q1_ROW_SET_GROUP4_FFN",
];

const RUNTIME_MODULE_MANIFEST_TEMPLATE: &[u8] = br#"{"schema":"lokai.runtime_module_abi.v1","abi_version":1,"module_id":"lokai.model.qwen35_bonsai.q1.row_set.cuda","runtime_path_id":"qwen3_5_hybrid.q1.row_set.cuda.spine","model_ids":["prism_bonsai_27b_q1_0_g128"],"architecture_ids":["qwen3_5_hybrid"],"backend_ids":["cuda"],"qtypes":["Q1_0"],"runtime_payload_contract":{"schema_version":"lokai.qwen35.runtime_pack_locator.v1","required_fields":["schema_version","model_id","backend_id","runtime_path_id","pack_root","qtype","model_config_relative_path","model_config_sha256","tensor_map_relative_path","tensor_map_sha256","tokenizer_relative_path","tokenizer_sha256","admitted_manifest_sha256","source_artifact_sha256","source_identity_kind","kernel_module_sha256","context_capacity_rows","role_plan_block_count","cuda_architecture","q1_runtime","source_pipeline"],"path_hash_pairs":[]},"phase_path_ids":["phase.qwen35.bonsai.q1.row_set"],"policy_ids":["policy.qwen35.bonsai.q1.row_set.candidate"],"readiness":"native_row_set_execution_candidate","minimums":{"device_bytes":5502926848,"host_bytes":0},"ownership":{"sealed_phase_a_activation":true,"mlf_catalog":true,"compiled_role_plan":true,"bounded_pinned_source_pipeline":true,"packed_device_source_stages":true,"persistent_activation_owner":true,"reusable_row_set_owner":true,"per_work_phase_a_authority_reseal":true,"native_token_body_assembly":true,"native_prompt_embedding":true,"native_token_loop":true,"native_warden_execution":true,"native_logical_row_wave_scheduler":true,"shared_terminal_sources":true,"lineage_local_mutable_state":true,"variable_logical_width":true,"physical_pb4_cached_body":true,"physical_pb8_cached_body":false,"paired_token_major_prefill":true,"shared_prefix_prefill_once":true,"device_state_prefix_fork":true,"global_shared_prefix_device_checkpoint":true,"result_commit":true,"topk_trace":true,"topk_trace_lineage_index":true,"tensor_touch_trace":true},"execution_limits":{"minimum_row_count":1,"row_count":20,"physical_row_count":4,"maximum_logical_row_count":20,"maximum_prompt_rows_per_row":1024,"maximum_context_rows_per_row":2048,"maximum_steps_per_row":2048,"maximum_topk_trace_width":2,"mission_completion_hard_cap":false},"decode":{"adaptive_lease_renewal":true,"mtp_mode":"not_admitted"},"runtime_profile":{"profile_id":"qwen35_bonsai_q1_row_set_cuda_qualified_v1","required_before_activation":true,"source":"phase_a_hardware_policy","silent_fallback":false},"trace":{"topk":{"schema":"lokai.topk_trace.v1","transport":"abi_result_binary_extension","record_order":"row_major","lineage_index_schema":"lokai.topk_trace.lineage_index.v1","training_signal_class":"live_top2_parity_only","teacher_target_eligible":false},"tensor_touch":{"schema":"lokai.tensor_touch_trace.v1","transport":"abi_result_binary_extension","native_counter_bound":true,"counter_scope":"session_cumulative","shared_source_activation":true}},"cancellation":{"symbol":"lokai_runtime_cancel_session_v1","scope":"sticky_pre_execution"},"execution_assurance":{"classification":"private_fail_closed_candidate","qualified_profile_required":true,"independent_rows_supported":true,"unused_physical_lanes_inactive":true,"sequential_work_units_require_result_release":true,"rearm_failure_poisons_owner":true,"narrow_warden_tail_disclosed":true,"semantic_prefill_equivalence_proven":true,"exact_prefill_parity_claimed":false,"full_lokai_trusted_runtime_claimed":false,"production_admission":false,"monolith_callback":false}}"#;

static RUNTIME_MODULE_MANIFEST: OnceLock<Vec<u8>> = OnceLock::new();

fn runtime_module_manifest() -> &'static [u8] {
    RUNTIME_MODULE_MANIFEST
        .get_or_init(|| {
            let mut manifest: serde_json::Value =
                serde_json::from_slice(RUNTIME_MODULE_MANIFEST_TEMPLATE)
                    .expect("row-set runtime manifest template");
            manifest["execution_limits"]["physical_row_count"] =
                serde_json::Value::from(PHYSICAL_WIDTH as u64);
            manifest["execution_limits"]["maximum_prompt_rows_per_row"] =
                serde_json::Value::from(MAXIMUM_PROMPT_ROWS as u64);
            manifest["ownership"]["physical_pb4_cached_body"] =
                serde_json::Value::from(PHYSICAL_WIDTH == 4);
            manifest["ownership"]["physical_pb8_cached_body"] =
                serde_json::Value::from(PHYSICAL_WIDTH == 8);
            manifest["ownership"]["group4_ffn_body"] =
                serde_json::Value::from(cfg!(feature = "row-set-group4-ffn"));
            manifest["runtime_profile"]["profile_id"] =
                serde_json::Value::from(QUALIFIED_PROFILE_ID);
            serde_json::to_vec(&manifest).expect("row-set runtime manifest serialization")
        })
        .as_slice()
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
struct ActivationAuthorityIdentity {
    runtime_payload_sha256: String,
    route_binding_sha256: String,
    hardware_snapshot_sha256: String,
    runtime_path_admission_sha256: String,
    identity_sha256: [u8; 32],
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
struct WorkPhaseAAuthority {
    request_id: String,
    phase_a_epoch: u64,
    capability_route_receipt_sha256: String,
    authority_sha256: [u8; 32],
}

struct RowSetRuntimeSession {
    #[cfg(target_os = "linux")]
    owner: Option<lokai_model_qwen36::Qwen35Q1RowSetOwner>,
    #[cfg(target_os = "linux")]
    tensor_touch_plan: Vec<TensorTouchPlanEntry>,
    #[cfg(target_os = "linux")]
    phase_a_catalog_sha256: [u8; 32],
    #[cfg(not(target_os = "linux"))]
    _activation: Qwen35RuntimeActivation,
    #[cfg(target_os = "linux")]
    owner_activation_receipt: Value,
    cancellation_epoch: AtomicU64,
    active_result: Option<RowSetExecutionBuffers>,
    poisoned: bool,
    session_create_us: u64,
    activation_open_us: u64,
    owner_open_us: u64,
    completed_work_units: u64,
    #[cfg(target_os = "linux")]
    activation_authority: ActivationAuthorityIdentity,
    #[cfg(target_os = "linux")]
    qualified_profile_sha256: [u8; 32],
    #[cfg(target_os = "linux")]
    last_work_phase_a_epoch: u64,
}

struct RowSetExecutionBuffers {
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
struct RowSetExecution {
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
        return Err(format!(
            "qwen35_q1_row_set_authority_sha256_invalid:{field}"
        ));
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
fn qualified_profile_sha256() -> Result<[u8; 32], String> {
    let mut hasher = Sha256::new();
    hasher.update((QUALIFIED_PROFILE_ID.len() as u64).to_le_bytes());
    hasher.update(QUALIFIED_PROFILE_ID.as_bytes());
    for flag in QUALIFIED_PROFILE_FLAGS {
        if std::env::var(flag).ok().as_deref() != Some("1") {
            return Err(format!("qwen35_q1_row_set_profile_flag_missing:{flag}"));
        }
        hasher.update((flag.len() as u64).to_le_bytes());
        hasher.update(flag.as_bytes());
        hasher.update(1u64.to_le_bytes());
        hasher.update(b"1");
    }
    Ok(hasher.finalize().into())
}

#[cfg(target_os = "linux")]
fn activation_authority_identity(
    sealed_phase_a_contract: &[u8],
    runtime_payload: &[u8],
) -> Result<ActivationAuthorityIdentity, String> {
    let phase_a: Value = serde_json::from_slice(sealed_phase_a_contract)
        .map_err(|error| format!("qwen35_q1_row_set_activation_authority_parse:{error}"))?;
    if phase_a.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || phase_a.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || phase_a.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("qwen35_q1_row_set_activation_authority_identity_mismatch".into());
    }
    let runtime_payload_sha256 = nonzero_sha256_text(&phase_a, "runtime_payload_sha256")?;
    let computed_runtime_payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    if runtime_payload_sha256 != hex_digest(&computed_runtime_payload_sha256) {
        return Err("qwen35_q1_row_set_activation_runtime_payload_mismatch".into());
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
        .map_err(|error| format!("qwen35_q1_row_set_work_authority_parse:{error}"))?;
    let Some(authority) = root.get("phase_a_work_authority") else {
        return Ok(None);
    };
    let authority = authority
        .as_object()
        .ok_or_else(|| "qwen35_q1_row_set_work_authority_not_object".to_string())?;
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
        return Err(format!(
            "qwen35_q1_row_set_work_authority_unexpected_field:{field}"
        ));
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
        return Err("qwen35_q1_row_set_work_authority_activation_mismatch".into());
    }
    let request_id = string("request_id").unwrap_or_default().trim().to_owned();
    if request_id.is_empty() || request_id.len() > 4096 {
        return Err("qwen35_q1_row_set_work_authority_request_id_invalid".into());
    }
    let phase_a_epoch = authority
        .get("phase_a_epoch")
        .and_then(Value::as_u64)
        .filter(|epoch| *epoch > last_epoch)
        .ok_or_else(|| "qwen35_q1_row_set_work_authority_epoch_replay".to_string())?;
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
            Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
        };
    #[cfg(target_os = "linux")]
    let qualified_profile_sha256 = match qualified_profile_sha256() {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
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
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    let activation_open_us = elapsed_us(activation_open_started);
    #[cfg(target_os = "linux")]
    let phase_a_catalog_sha256 = activation.catalog().catalog_sha256();
    #[cfg(target_os = "linux")]
    let tensor_touch_plan = match activation
        .role_plan()
        .ok_or_else(|| "qwen35_q1_row_set_touch_role_plan_missing".to_string())
        .and_then(|role_plan| build_tensor_touch_plan(activation.catalog(), role_plan))
    {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    #[cfg(target_os = "linux")]
    let owner_open_started = Instant::now();
    #[cfg(target_os = "linux")]
    let activation_guard = match CUDA_ACTIVATION_LOCK.lock() {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    #[cfg(target_os = "linux")]
    let owner = match lokai_model_qwen36::open_qwen35_q1_row_set_owner(
        activation,
        PHYSICAL_WIDTH,
        "q1_row_set_runtime_module",
    ) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    #[cfg(target_os = "linux")]
    drop(activation_guard);
    #[cfg(target_os = "linux")]
    let owner_open_us = elapsed_us(owner_open_started);
    #[cfg(target_os = "linux")]
    let owner_activation_receipt = owner.receipt();
    #[cfg(not(target_os = "linux"))]
    let owner_open_us = 0;
    let session_create_us = elapsed_us(session_create_started);
    let session = Box::new(RowSetRuntimeSession {
        #[cfg(target_os = "linux")]
        owner: Some(owner),
        #[cfg(target_os = "linux")]
        tensor_touch_plan,
        #[cfg(target_os = "linux")]
        phase_a_catalog_sha256,
        #[cfg(not(target_os = "linux"))]
        _activation: activation,
        #[cfg(target_os = "linux")]
        owner_activation_receipt,
        cancellation_epoch: AtomicU64::new(0),
        active_result: None,
        poisoned: false,
        session_create_us,
        activation_open_us,
        owner_open_us,
        completed_work_units: 0,
        #[cfg(target_os = "linux")]
        activation_authority,
        #[cfg(target_os = "linux")]
        qualified_profile_sha256,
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
    let state = unsafe { &mut *session.cast::<RowSetRuntimeSession>() };
    if state.cancellation_epoch.load(Ordering::Acquire) > 0 {
        return LOKAI_RUNTIME_STATUS_CANCELLED;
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
    if state.poisoned || state.active_result.is_some() {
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
            Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
        };
        if let Some(authority) = work_authority.as_ref() {
            state.last_work_phase_a_epoch = authority.phase_a_epoch;
        }
        state.poisoned = true;
        let started = Instant::now();
        let mut execution = match execute_row_set_request(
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
        let work_unit_ordinal = state.completed_work_units.saturating_add(1);
        execution.receipt["module_elapsed_ns"] = json!(module_elapsed_ns);
        execution.receipt["work_unit_ordinal"] = json!(work_unit_ordinal);
        execution.receipt["activation_amortized"] = json!(work_unit_ordinal > 1);
        execution.receipt["activation_timing"] = json!({
            "clock": "host_monotonic",
            "session_create_us": state.session_create_us,
            "activation_open_us": state.activation_open_us,
            "owner_open_us": state.owner_open_us,
        });
        let receipt = match serde_json::to_vec(&execution.receipt) {
            Ok(value) => value,
            Err(error) => return execution_failed("receipt_serialize", error),
        };
        let token_bytes = execution
            .output_token_ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        let generated_token_ids_sha256 = Sha256::digest(&token_bytes).into();
        let receipt_sha256 = Sha256::digest(&receipt).into();
        state.active_result = Some(RowSetExecutionBuffers {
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
        let active = state.active_result.as_mut().expect("result stored above");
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
            };
        }
        return LOKAI_RUNTIME_STATUS_OK;
    }
    #[cfg(not(target_os = "linux"))]
    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
fn execute_row_set_request(
    state: &mut RowSetRuntimeSession,
    request: &LokaiExecuteRequestV1,
    work_contract: &[u8],
    work_contract_sha256: [u8; 32],
    work_authority: Option<&WorkPhaseAAuthority>,
) -> Result<RowSetExecution, i32> {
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
        || !(1..=MAXIMUM_LOGICAL_WIDTH as u32).contains(&request.input.row_count)
        || request.input.token_count < request.input.row_count as u64
        || request.input.token_ids.is_null()
        || request.input.row_offsets.is_null()
        || request.requested_steps == 0
        || request.requested_steps > request.maximum_steps
        || request.maximum_steps == 0
        || request.maximum_steps > MAXIMUM_STEPS
        || request.topk_trace_width > MAXIMUM_TOPK_TRACE_WIDTH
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
    if !matches!(session_contract, WorkSessionContract::Independent) {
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
            let start =
                usize::try_from(start).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
            let end = usize::try_from(end).map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
            if end <= start || end > input_tokens.len() {
                return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
            }
            Ok(input_tokens[start..end].to_vec())
        })
        .collect::<Result<Vec<_>, i32>>()?;
    if prompts.iter().any(|prompt| {
        prompt.len() > MAXIMUM_PROMPT_ROWS
            || prompt
                .len()
                .checked_add(request.maximum_steps as usize)
                .is_none_or(|rows| rows > MAXIMUM_CONTEXT_ROWS)
    }) {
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
    let mut owner = state
        .owner
        .take()
        .ok_or_else(|| execution_failed("owner_missing", "owner unavailable"))?;
    let owner_rearm = if state.completed_work_units > 0 {
        owner
            .rearm_independent_rows(prompts.len().min(PHYSICAL_WIDTH))
            .map_err(|error| execution_failed("owner_rearm", error))?
    } else {
        Vec::new()
    };
    let prompt_prefill_mode = if std::env::var("LOKAI_Q1_ROW_SET_SHARED_PREFIX_FORK")
        .ok()
        .as_deref()
        == Some("1")
    {
        lokai_model_qwen36::Qwen35Q1PromptPrefillMode::SharedPrefixFork
    } else {
        lokai_model_qwen36::Qwen35Q1PromptPrefillMode::PairedTokenMajor
    };
    let work = prompts
        .into_iter()
        .enumerate()
        .map(
            |(logical_row_id, prompt_token_ids)| lokai_model_qwen36::Qwen35Q1BoundedRowWork {
                logical_row_id: logical_row_id as u64,
                prompt_token_ids,
                completion_contract: contract.clone(),
                admitted_decode_steps: admitted_steps,
            },
        )
        .collect::<Vec<_>>();
    let mut worker = owner.into_bounded_worker_with_prefill_mode(prompt_prefill_mode);
    let execution = worker
        .execute(work)
        .map_err(|error| execution_failed("worker_execute", error))?;
    state.owner = Some(
        worker
            .into_owner()
            .map_err(|error| execution_failed("owner_recover", error))?,
    );
    if execution
        .rows
        .iter()
        .any(|row| row.generated_token_ids.is_empty())
    {
        return Err(execution_failed(
            "generated_rows_empty",
            "one or more rows produced no output tokens",
        ));
    }
    let wave_receipts = execution
        .receipt
        .get("waves")
        .and_then(Value::as_array)
        .ok_or_else(|| execution_failed("wave_receipts_missing", "waves missing"))?;
    let expected_wave_count = execution.rows.len().div_ceil(PHYSICAL_WIDTH);
    if wave_receipts.len() != expected_wave_count || wave_receipts.is_empty() {
        return Err(execution_failed(
            "wave_receipt_count",
            format!(
                "observed={}:expected={expected_wave_count}",
                wave_receipts.len()
            ),
        ));
    }
    let sum_wave_u64 = |field: &str| {
        wave_receipts
            .iter()
            .map(|wave| wave.get(field).and_then(Value::as_u64).unwrap_or(0))
            .sum::<u64>()
    };
    let shared_prefix_prefill_once_per_wave = wave_receipts
        .iter()
        .all(|wave| wave.get("shared_prefix_prefill_once") == Some(&Value::Bool(true)));
    let shared_prefix_token_counts = wave_receipts
        .iter()
        .filter_map(|wave| {
            wave.get("shared_prefix_token_count")
                .and_then(Value::as_u64)
        })
        .collect::<Vec<_>>();
    let shared_prefix_token_count = shared_prefix_token_counts
        .first()
        .copied()
        .filter(|value| {
            shared_prefix_token_counts
                .iter()
                .all(|candidate| candidate == value)
        })
        .unwrap_or(0);
    let global_prefix_checkpoint = execution
        .receipt
        .get("global_shared_prefix_checkpoint")
        .cloned()
        .unwrap_or(Value::Null);
    let global_prefix_applied = global_prefix_checkpoint
        .get("applied")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let global_prefix_establish_us = global_prefix_checkpoint
        .get("prefix_establish_elapsed_us")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let single_wave_shared_prefix = wave_receipts.len() == 1 && shared_prefix_prefill_once_per_wave;
    let shared_prefix = if global_prefix_applied {
        json!({
            "path": "single_global_body_prefill_reusable_device_checkpoint_and_wave_fork",
            "wave_count": wave_receipts.len(),
            "prefill_once_globally": true,
            "prefill_once_per_wave": false,
            "host_materialization": false,
            "immutable_sources_replayed_between_waves": false,
            "checkpoint": global_prefix_checkpoint,
            "waves": wave_receipts.iter().enumerate().map(|(wave_index, wave)| json!({
                "wave_index": wave_index,
                "shared_prefix": wave.get("shared_prefix").cloned().unwrap_or(Value::Null),
            })).collect::<Vec<_>>(),
        })
    } else if wave_receipts.len() == 1 {
        wave_receipts[0]
            .get("shared_prefix")
            .cloned()
            .unwrap_or_else(|| json!({"path":"not_applied"}))
    } else {
        json!({
            "path": "single_body_prefill_device_state_fork_per_physical_wave",
            "wave_count": wave_receipts.len(),
            "prefill_once_per_wave": shared_prefix_prefill_once_per_wave,
            "host_materialization": false,
            "immutable_sources_replayed_between_waves": true,
            "waves": wave_receipts.iter().enumerate().map(|(wave_index, wave)| json!({
                "wave_index": wave_index,
                "shared_prefix": wave.get("shared_prefix").cloned().unwrap_or(Value::Null),
            })).collect::<Vec<_>>(),
        })
    };
    let row_receipts = execution
        .rows
        .iter()
        .map(|row| {
            let mut receipt = row.receipt.clone();
            if let Some(object) = receipt.as_object_mut() {
                object.insert("logical_row_id".into(), Value::from(row.logical_row_id));
                object.insert("physical_row".into(), Value::from(row.physical_row as u64));
            }
            receipt
        })
        .collect::<Vec<_>>();
    let row_set_receipt = json!({
        "schema_version": "lokai.qwen35.q1_native_logical_row_set.v1",
        "owner": "lokai_model_qwen36::q1_row_set_runtime::Qwen35Q1BoundedWorker",
        "logical_width": execution.rows.len(),
        "physical_width": PHYSICAL_WIDTH,
        "wave_count": wave_receipts.len(),
        "execution_order": "native_logical_wave_token_major_block_major_paired_ffn",
        "prompt_prefill_mode": prompt_prefill_mode.as_str(),
        "prompt_wall_us": sum_wave_u64("prompt_wall_us").saturating_add(global_prefix_establish_us),
        "shared_prefix_token_count": shared_prefix_token_count,
        "shared_prefix_prefill_once": global_prefix_applied || single_wave_shared_prefix,
        "shared_prefix_prefill_once_globally": global_prefix_applied || single_wave_shared_prefix,
        "shared_prefix_prefill_once_per_wave": !global_prefix_applied && !single_wave_shared_prefix
            && shared_prefix_prefill_once_per_wave,
        "shared_prefix": shared_prefix,
        "decode_wall_us": sum_wave_u64("decode_wall_us"),
        "physical_body_waves": sum_wave_u64("physical_body_waves"),
        "narrow_tail_body_executions": sum_wave_u64("narrow_tail_body_executions"),
        "narrow_tail_policy": "pb1_only_after_warden_width_drop",
        "physical_body_elapsed_us": sum_wave_u64("physical_body_elapsed_us"),
        "physical_body_kernel_launches": sum_wave_u64("physical_body_kernel_launches"),
        "physical_body_weight_row_reuses": sum_wave_u64("physical_body_weight_row_reuses"),
        "terminal_sources_shared": true,
        "mutable_state_lineage_local": true,
        "rows": row_receipts,
        "waves": wave_receipts,
        "bounded_worker": execution.receipt,
        "python_used": false,
        "torch_used": false,
        "monolith_callback": false,
    });
    let mut output_token_ids = Vec::new();
    let mut output_row_offsets = Vec::with_capacity(execution.rows.len());
    let mut trace_records = Vec::new();
    let mut topk_lineage_shapes = Vec::with_capacity(execution.rows.len());
    for row in &execution.rows {
        output_row_offsets.push(output_token_ids.len() as u64);
        output_token_ids.extend_from_slice(&row.generated_token_ids);
        if capture_topk {
            trace_records.extend_from_slice(&row.token_trace);
            topk_lineage_shapes.push(TopkLineageShape {
                logical_row_id: row.logical_row_id,
                physical_row: row.physical_row as u64,
                record_count: row.token_trace.len() as u64,
                output_token_count: row.generated_token_ids.len() as u64,
            });
        }
    }
    let topk_lineage_index = if capture_topk {
        build_topk_lineage_index(&topk_lineage_shapes)
            .map_err(|error| execution_failed("topk_lineage_index", error))?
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
        build_topk_trace(
            request.topk_trace_width,
            work_contract_sha256,
            &trace_records,
        )
        .map_err(|error| execution_failed("topk_trace", error))?
    } else {
        Vec::new()
    };
    let topk_trace_sha256 = if topk_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&topk_trace).into()
    };
    let topk_trace_record_count = if capture_topk {
        trace_records.len() as u64
    } else {
        0
    };
    let tensor_touch_counters = state
        .owner
        .as_ref()
        .ok_or_else(|| execution_failed("tensor_touch_owner_missing", "owner missing"))?
        .tensor_touch_counters()
        .map_err(|error| execution_failed("tensor_touch_counters", error))?;
    if tensor_touch_counters.source_activations != state.tensor_touch_plan.len() as u64 {
        return Err(execution_failed(
            "tensor_touch_source_count",
            format!(
                "observed={}:expected={}",
                tensor_touch_counters.source_activations,
                state.tensor_touch_plan.len()
            ),
        ));
    }
    let tensor_touch_trace = if capture_tensor_touch {
        build_tensor_touch_trace(
            state.phase_a_catalog_sha256,
            &state.tensor_touch_plan,
            tensor_touch_counters.body_executions,
            tensor_touch_counters.prompt_embedding_publications,
            tensor_touch_counters.continuation_embedding_launches,
            tensor_touch_counters.output_head_executions,
        )
        .map_err(|error| execution_failed("tensor_touch_trace", error))?
    } else {
        Vec::new()
    };
    let tensor_touch_trace_sha256 = if tensor_touch_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&tensor_touch_trace).into()
    };
    let tensor_touch_trace_record_count = if capture_tensor_touch {
        state.tensor_touch_plan.len() as u64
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
    let tensor_touch_trace_sidecar_enqueued = !tensor_touch_trace.is_empty()
        && lokai_runtime_core::emit_execution_trace_payload(
            LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
            tensor_touch_trace_record_count,
            &tensor_touch_trace,
            tensor_touch_trace_sha256,
        );
    let execution_trace_sidecar_stats = lokai_runtime_core::execution_trace_file_stats();
    let activation_identity_sha256 = hex_digest(&state.activation_authority.identity_sha256);
    let receipt = json!({
        "schema_version": "lokai.qwen35_bonsai.q1_row_set_runtime_module.execution.v1",
        "module_id": QWEN35_BONSAI_Q1_ROW_SET_MODULE_IDENTITY,
        "owner": "lokai_model_qwen36_module::q1_row_set",
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "work_unit_contract_sha256": hex_digest(&work_contract_sha256),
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
        "per_work_phase_a_authority_reseal": work_authority.is_some(),
        "qualified_kernel_profile": {
            "profile_id": QUALIFIED_PROFILE_ID,
            "profile_sha256": hex_digest(&state.qualified_profile_sha256),
            "required_flags": QUALIFIED_PROFILE_FLAGS,
            "validated_before_activation": true,
            "source": "phase_a_hardware_policy",
            "silent_fallback": false,
        },
        "logical_width": execution.rows.len(),
        "physical_width": PHYSICAL_WIDTH,
        "native_logical_row_wave_scheduler": true,
        "output_row_offsets": output_row_offsets,
        "row_generated_token_counts": execution.rows.iter().map(|row| row.generated_token_ids.len()).collect::<Vec<_>>(),
        "row_wardens": execution.rows.iter().map(|row| row.warden.clone()).collect::<Vec<_>>(),
        "row_set": row_set_receipt,
        "owner_rearm": owner_rearm,
        "owner_activation": state.owner_activation_receipt,
        "prompt_prefill_mode": prompt_prefill_mode.as_str(),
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
        "tensor_touch_trace": {
            "captured": capture_tensor_touch,
            "schema_version": if capture_tensor_touch { "lokai.tensor_touch_trace.v1" } else { "" },
            "counter_scope": if capture_tensor_touch { "session_cumulative" } else { "none" },
            "shared_source_activation": true,
            "record_count": tensor_touch_trace_record_count,
            "byte_count": tensor_touch_trace.len(),
            "sha256": if capture_tensor_touch { hex_digest(&tensor_touch_trace_sha256) } else { String::new() },
            "transport": if capture_tensor_touch { "abi_result_binary_extension" } else { "none" },
            "native_binary_sidecar_enqueued": tensor_touch_trace_sidecar_enqueued,
            "native_counters": {
                "source_activations": tensor_touch_counters.source_activations,
                "body_executions": tensor_touch_counters.body_executions,
                "prompt_embedding_publications": tensor_touch_counters.prompt_embedding_publications,
                "continuation_embedding_launches": tensor_touch_counters.continuation_embedding_launches,
                "output_head_executions": tensor_touch_counters.output_head_executions,
            },
        },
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
        "independent_rows_only": true,
        "independent_rows_supported": true,
        "parent_runtime_path_id": "qwen3_5_hybrid.q1.cuda",
        "terminal_sources_shared": true,
        "mutable_state_lineage_local": true,
        "result_release_required_before_next_work_unit": true,
        "native_prompt_embedding": true,
        "native_token_loop": true,
        "monolith_callback": false,
        "torch_used": false,
        "production_admission": false,
    });
    Ok(RowSetExecution {
        output_token_ids,
        output_row_offsets,
        receipt,
        topk_trace,
        topk_trace_record_count,
        topk_trace_sha256,
        tensor_touch_trace,
        tensor_touch_trace_record_count,
        tensor_touch_trace_sha256,
    })
}

#[cfg(target_os = "linux")]
fn execution_failed(stage: &str, error: impl std::fmt::Display) -> i32 {
    if std::env::var("LOKAI_PRIVATE_RUNTIME_DIAGNOSTICS").as_deref() == Ok("1") {
        eprintln!("q1_row_set_module_execution_failed:{stage}:{error}");
    }
    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
fn completion_contract(
    work_contract: &[u8],
    maximum_steps: usize,
    vocab_size: usize,
) -> Result<Qwen35AdaptiveCompletionContract, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen35_q1_row_set_work_contract_parse:{error}"))?;
    let candidate = if root.get("schema_version").and_then(Value::as_str)
        == Some("lokai.qwen35_adaptive_completion.v1")
    {
        &root
    } else {
        root.get("adaptive_completion")
            .or_else(|| root.get("warden"))
            .ok_or_else(|| "qwen35_q1_row_set_completion_contract_missing".to_string())?
    };
    Qwen35AdaptiveCompletionContract::from_json(
        &serde_json::to_string(candidate).map_err(|error| error.to_string())?,
        maximum_steps,
        vocab_size,
    )
}

#[cfg(target_os = "linux")]
fn build_topk_lineage_index(shapes: &[TopkLineageShape]) -> Result<Value, String> {
    if shapes.is_empty() {
        return Err("qwen35_q1_row_set_topk_lineage_index_empty".into());
    }
    let mut record_cursor = 0u64;
    let mut output_cursor = 0u64;
    let mut spans = Vec::with_capacity(shapes.len());
    for shape in shapes {
        if shape.record_count != shape.output_token_count {
            return Err("qwen35_q1_row_set_topk_lineage_count_mismatch".into());
        }
        let record_end = record_cursor
            .checked_add(shape.record_count)
            .ok_or_else(|| "qwen35_q1_row_set_topk_lineage_record_overflow".to_string())?;
        let output_end = output_cursor
            .checked_add(shape.output_token_count)
            .ok_or_else(|| "qwen35_q1_row_set_topk_lineage_output_overflow".to_string())?;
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
fn build_topk_trace(
    trace_width: u32,
    work_contract_sha256: [u8; 32],
    records: &[lokai_backend_cuda::q1_token_io_session::Q1TokenSelection],
) -> Result<Vec<u8>, String> {
    if records.is_empty() || !matches!(trace_width, 1 | 2) {
        return Err("qwen35_q1_row_set_topk_trace_invalid".into());
    }
    let width = trace_width as usize;
    if records.iter().any(|record| {
        record.indices.len() < width || record.values.len() < width || record.nonfinite_count > 0
    }) {
        return Err("qwen35_q1_row_set_topk_record_invalid".into());
    }
    let record_bytes = 16usize
        .checked_add(width * 8)
        .ok_or_else(|| "qwen35_q1_row_set_topk_record_overflow".to_string())?;
    let payload_bytes = records
        .len()
        .checked_mul(record_bytes)
        .ok_or_else(|| "qwen35_q1_row_set_topk_payload_overflow".to_string())?;
    let mut trace = Vec::with_capacity(64 + payload_bytes);
    trace.extend_from_slice(b"LKTOPK1\0");
    trace.extend_from_slice(&1u32.to_le_bytes());
    trace.extend_from_slice(&trace_width.to_le_bytes());
    trace.extend_from_slice(&(records.len() as u64).to_le_bytes());
    trace.extend_from_slice(&work_contract_sha256);
    trace.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    for (step, record) in records.iter().enumerate() {
        let selected_token = *record
            .indices
            .first()
            .ok_or_else(|| "qwen35_q1_row_set_topk_selected_missing".to_string())?;
        trace.extend_from_slice(&(step as u32).to_le_bytes());
        trace.extend_from_slice(&selected_token.to_le_bytes());
        trace.extend_from_slice(&record.nonfinite_count.to_le_bytes());
        for (index, value) in record.indices.iter().zip(&record.values).take(width) {
            trace.extend_from_slice(&index.to_le_bytes());
            trace.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(trace)
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

unsafe extern "C" fn release_result(
    session: LokaiSessionHandleV1,
    result: *mut LokaiExecutionResultV1,
) {
    if !session.is_null() {
        unsafe { (*session.cast::<RowSetRuntimeSession>()).active_result = None };
    }
    if !result.is_null() {
        unsafe { *result = LokaiExecutionResultV1::empty() };
    }
}

unsafe extern "C" fn destroy_session(session: LokaiSessionHandleV1) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session.cast::<RowSetRuntimeSession>()) });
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
    let state = unsafe { &*session.cast::<RowSetRuntimeSession>() };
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
    let manifest = runtime_module_manifest();
    unsafe {
        *manifest_out = LokaiBytesV1 {
            ptr: manifest.as_ptr(),
            len: manifest.len() as u64,
        };
    }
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

    #[test]
    fn manifest_declares_bounded_variable_width_without_production_promotion() {
        let manifest: serde_json::Value =
            serde_json::from_slice(runtime_module_manifest()).expect("manifest");
        assert_eq!(manifest["runtime_path_id"], RUNTIME_PATH_ID);
        assert_eq!(manifest["architecture_ids"][0], "qwen3_5_hybrid");
        assert_eq!(
            manifest["runtime_payload_contract"]["schema_version"],
            "lokai.qwen35.runtime_pack_locator.v1"
        );
        assert_eq!(
            manifest["phase_path_ids"][0],
            "phase.qwen35.bonsai.q1.row_set"
        );
        assert_eq!(manifest["minimums"]["device_bytes"], 5_502_926_848u64);
        assert_eq!(manifest["execution_limits"]["minimum_row_count"], 1);
        assert_eq!(
            manifest["execution_limits"]["row_count"],
            MAXIMUM_LOGICAL_WIDTH
        );
        assert_eq!(
            manifest["execution_limits"]["physical_row_count"],
            PHYSICAL_WIDTH
        );
        assert_eq!(
            manifest["execution_limits"]["maximum_prompt_rows_per_row"],
            MAXIMUM_PROMPT_ROWS
        );
        assert_eq!(
            manifest["execution_limits"]["maximum_context_rows_per_row"],
            MAXIMUM_CONTEXT_ROWS
        );
        assert_eq!(MAXIMUM_PROMPT_ROWS + 1, MAXIMUM_CONTEXT_ROWS);
        assert!(MAXIMUM_PROMPT_ROWS > lokai_model_qwen36_core::QWEN35_Q1_PREFILL_MAX_ROWS);
        assert_eq!(
            manifest["ownership"]["native_logical_row_wave_scheduler"],
            true
        );
        assert_eq!(
            manifest["ownership"]["global_shared_prefix_device_checkpoint"],
            true
        );
        assert_eq!(
            manifest["ownership"]["physical_pb4_cached_body"],
            PHYSICAL_WIDTH == 4
        );
        assert_eq!(
            manifest["ownership"]["physical_pb8_cached_body"],
            PHYSICAL_WIDTH == 8
        );
        assert_eq!(
            manifest["ownership"]["group4_ffn_body"],
            cfg!(feature = "row-set-group4-ffn")
        );
        assert_eq!(
            manifest["execution_limits"]["mission_completion_hard_cap"],
            false
        );
        assert_eq!(
            manifest["execution_assurance"]["production_admission"],
            false
        );
        assert_eq!(
            manifest["runtime_profile"]["profile_id"],
            QUALIFIED_PROFILE_ID
        );
        assert_eq!(manifest["runtime_profile"]["silent_fallback"], false);
        assert_eq!(manifest["ownership"]["topk_trace_lineage_index"], true);
        assert_eq!(manifest["ownership"]["tensor_touch_trace"], true);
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
            manifest["trace"]["tensor_touch"]["counter_scope"],
            "session_cumulative"
        );
        assert_eq!(
            manifest["trace"]["tensor_touch"]["shared_source_activation"],
            true
        );
        let module_kind_flags = unsafe { ptr::addr_of!(RUNTIME_MODULE).read().module_kind_flags };
        assert_ne!(module_kind_flags & LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE, 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn topk_lineage_index_binds_contiguous_row_major_records() {
        let index = build_topk_lineage_index(&[
            TopkLineageShape {
                logical_row_id: 4,
                physical_row: 0,
                record_count: 2,
                output_token_count: 2,
            },
            TopkLineageShape {
                logical_row_id: 9,
                physical_row: 1,
                record_count: 3,
                output_token_count: 3,
            },
        ])
        .expect("lineage index");
        assert_eq!(index["total_record_count"], 5);
        assert_eq!(index["total_output_token_count"], 5);
        assert_eq!(index["spans"][0]["record_start"], 0);
        assert_eq!(index["spans"][0]["record_end_exclusive"], 2);
        assert_eq!(index["spans"][1]["record_start"], 2);
        assert_eq!(index["spans"][1]["record_end_exclusive"], 5);
        assert_eq!(index["spans"][1]["logical_row_id"], 9);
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
            result.expect_err("mismatch must fail closed"),
            "qwen35_q1_row_set_topk_lineage_count_mismatch"
        );
    }
}
