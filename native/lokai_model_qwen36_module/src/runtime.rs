//! Whole-session ABI shell for the Bonsai/Qwen3.5 Q1 CUDA model module.
//!
//! Session activation and execution are model-owned. Prefill, the qualified Q1
//! token body, output selection, Warden commit, and independent-work rearming
//! share this owner. This module never calls `lokai_engine_rs`.

#[cfg(target_os = "linux")]
use lokai_backend_cuda::q1_token_body_contract::Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH;
use lokai_model_qwen36_core::Qwen35RuntimeActivation;
#[cfg(target_os = "linux")]
use lokai_model_qwen36_core::{Qwen35AdaptiveCompletionContract, Qwen35AdaptiveCompletionState};
#[cfg(test)]
use lokai_model_qwen36_session::validate_session_transition;
use lokai_model_qwen36_session::Qwen35SessionLifecycle;
#[cfg(target_os = "linux")]
use lokai_model_qwen36_session::{
    run_qwen35_decode_loop, PreparedSessionTransition, Qwen35DecodeLoopError, Qwen35TokenSelection,
};
#[cfg(any(target_os = "linux", test))]
use lokai_model_qwen36_session::{work_session_contract, WorkSessionContract};
use lokai_runtime_abi::*;
#[cfg(target_os = "linux")]
use serde_json::json;
#[cfg(any(target_os = "linux", test))]
use serde_json::Value;
use sha2::{Digest, Sha256};
#[cfg(any(target_os = "linux", test))]
use std::fs;
#[cfg(any(target_os = "linux", test))]
use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(target_os = "linux")]
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[cfg(target_os = "linux")]
use crate::tensor_touch::{
    build_tensor_touch_plan, build_tensor_touch_trace, TensorTouchPlanEntry,
};

pub const QWEN35_BONSAI_CUDA_RUNTIME_MODULE_IDENTITY: &str = "lokai.model.qwen35_bonsai.cuda";
const RUNTIME_MODULE_ID: &[u8] = QWEN35_BONSAI_CUDA_RUNTIME_MODULE_IDENTITY.as_bytes();
const BONSAI_MODEL_ID: &str = "prism_bonsai_27b_q1_0_g128";
const CUDA_BACKEND_ID: &str = "cuda";
#[cfg(any(target_os = "linux", test))]
const RUNTIME_PATH_ID: &str = "qwen3_5_hybrid.q1.cuda";
#[cfg(any(target_os = "linux", test))]
// Default activation remains unchanged. Larger private allocations require
// the explicit tiled/split kernels, checked before allocating KV.
const MAXIMUM_CANDIDATE_CONTEXT_ROWS: u32 = 8_192;
#[cfg(test)]
const MAXIMUM_PROMPT_ROWS: u32 = MAXIMUM_CANDIDATE_CONTEXT_ROWS - 1;
#[cfg(target_os = "linux")]
const DEFAULT_CONTEXT_ROWS: u32 = lokai_model_qwen36_core::QWEN35_Q1_PREFILL_MAX_ROWS as u32;
#[cfg(any(target_os = "linux", test))]
const MAXIMUM_GENERATION_STEPS: u32 = MAXIMUM_CANDIDATE_CONTEXT_ROWS;
#[cfg(target_os = "linux")]
const OUTPUT_PROJECTION_THREADS: u32 = 1_024;
#[cfg(target_os = "linux")]
static CUDA_ACTIVATION_LOCK: Mutex<()> = Mutex::new(());
#[cfg(target_os = "linux")]
const PHASE_A_WORK_AUTHORITY_SCHEMA_V1: &str = "lokai.phase_a.work_authority.v1";
#[cfg(any(target_os = "linux", test))]
const ADAPTER_FEATURE_CAPTURE_SCHEMA_V1: &str = "lokai.adapter_feature_capture.v1";
#[cfg(any(target_os = "linux", test))]
const ADAPTER_FEATURE_TRACE_SCHEMA_V1: &str = "lokai.adapter_feature_trace.v1";
#[cfg(any(target_os = "linux", test))]
const LOGIT_ADAPTER_CANARY_SCHEMA_V1: &str = "lokai.logit_adapter_canary.v1";
const RUNTIME_MODULE_MANIFEST: &[u8] = br#"{"schema":"lokai.runtime_module_abi.v1","abi_version":1,"module_id":"lokai.model.qwen35_bonsai.cuda","runtime_path_id":"qwen3_5_hybrid.q1.cuda","model_ids":["prism_bonsai_27b_q1_0_g128"],"backend_ids":["cuda"],"qtypes":["Q1_0"],"readiness":"native_session_execution_candidate","ownership":{"sealed_phase_a_activation":true,"mlf_catalog":true,"compiled_role_plan":true,"bounded_pinned_source_pipeline":true,"packed_device_source_stages":true,"event_proven_source_retirement":true,"persistent_activation_owner":true,"reusable_sequential_owner":true,"per_work_phase_a_authority_reseal":true,"independent_work_state_rearm":true,"native_token_body_assembly":true,"native_prompt_embedding":true,"chunked_prompt_prefill":true,"native_token_loop":true,"native_warden_execution":true,"cross_request_kv_continuation":true,"same_response_parent_continuation":true,"topk_trace":true,"tensor_touch_trace":true,"adapter_feature_trace":true,"logit_adapter_canary_application":true,"result_commit":true},"execution_limits":{"row_count":1,"maximum_prompt_rows":8191,"maximum_context_rows":8192,"maximum_steps":8192,"maximum_topk_trace_width":2,"mission_completion_hard_cap":false},"tiled_context_candidate":{"maximum_context_rows":65536,"kv_bytes_per_row":131072,"bf16_kv_bytes_per_row":65536,"bf16_maximum_context_rows":262144,"q8_history":{"layout":"q8_page128_bf16_ring","minimum_context_rows":65536,"maximum_context_rows":262144,"ring_rows":16384,"exact_tail_rows":8192,"page_rows":128,"append_only":true,"production_admission":false},"prefill":"tiled","decode":"split_source","production_admission":false},"trace":{"topk":{"schema":"lokai.topk_trace.v1","transport":"abi_result_binary_extension","single_sync_checkpoint":true},"tensor_touch":{"schema":"lokai.tensor_touch_trace.v1","transport":"abi_result_binary_extension","native_counter_bound":true,"counter_scope":"session_cumulative"},"adapter_feature":{"schema":"lokai.adapter_feature_trace.v1","transport":"abi_result_binary_extension","scope":"private_training_only","teacher_forced":true}},"cancellation":{"symbol":"lokai_runtime_cancel_session_v1","sticky":true,"epoch_bound":true},"execution_assurance":{"classification":"private_fail_closed_candidate","single_work_unit_per_activated_owner":false,"sequential_work_units_require_result_release":true,"full_lokai_trusted_runtime_claimed":false,"production_admission":false,"monolith_callback":false}}"#;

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
        return Err(format!("qwen35_q1_authority_sha256_invalid:{field}"));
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
        .map_err(|error| format!("qwen35_q1_activation_authority_parse:{error}"))?;
    if phase_a.get("model_id").and_then(Value::as_str) != Some(BONSAI_MODEL_ID)
        || phase_a.get("backend_id").and_then(Value::as_str) != Some(CUDA_BACKEND_ID)
        || phase_a.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("qwen35_q1_activation_authority_identity_mismatch".into());
    }
    let runtime_payload_sha256 = nonzero_sha256_text(&phase_a, "runtime_payload_sha256")?;
    let computed_runtime_payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    if runtime_payload_sha256 != hex_digest(&computed_runtime_payload_sha256) {
        return Err("qwen35_q1_activation_runtime_payload_mismatch".into());
    }
    let route_binding_sha256 = nonzero_sha256_text(&phase_a, "route_binding_sha256")?;
    let hardware_snapshot_sha256 = nonzero_sha256_text(&phase_a, "hardware_snapshot_sha256")?;
    let runtime_path_admission_sha256 =
        nonzero_sha256_text(&phase_a, "runtime_path_admission_sha256")?;
    let identity_sha256 = authority_identity_sha256(&[
        BONSAI_MODEL_ID,
        CUDA_BACKEND_ID,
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
        .map_err(|error| format!("qwen35_q1_work_authority_parse:{error}"))?;
    let Some(authority) = root.get("phase_a_work_authority") else {
        return Ok(None);
    };
    let authority = authority
        .as_object()
        .ok_or_else(|| "qwen35_q1_work_authority_not_object".to_string())?;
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
        return Err(format!("qwen35_q1_work_authority_unexpected_field:{field}"));
    }
    let string = |field: &str| authority.get(field).and_then(Value::as_str);
    if string("schema_version") != Some(PHASE_A_WORK_AUTHORITY_SCHEMA_V1)
        || string("model_id") != Some(BONSAI_MODEL_ID)
        || string("backend_id") != Some(CUDA_BACKEND_ID)
        || string("runtime_path_id") != Some(RUNTIME_PATH_ID)
        || string("runtime_payload_sha256") != Some(activation.runtime_payload_sha256.as_str())
        || string("route_binding_sha256") != Some(activation.route_binding_sha256.as_str())
        || string("hardware_snapshot_sha256") != Some(activation.hardware_snapshot_sha256.as_str())
        || string("runtime_path_admission_sha256")
            != Some(activation.runtime_path_admission_sha256.as_str())
    {
        return Err("qwen35_q1_work_authority_activation_mismatch".into());
    }
    let request_id = string("request_id").unwrap_or_default().trim().to_owned();
    if request_id.is_empty() || request_id.len() > 4096 {
        return Err("qwen35_q1_work_authority_request_id_invalid".into());
    }
    let phase_a_epoch = authority
        .get("phase_a_epoch")
        .and_then(Value::as_u64)
        .filter(|epoch| *epoch > last_epoch)
        .ok_or_else(|| "qwen35_q1_work_authority_epoch_replay".to_string())?;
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

#[cfg(target_os = "linux")]
struct BonsaiCudaOwner {
    source_session: lokai_model_qwen36::Qwen35CudaRuntimeSession,
    token_body: Option<lokai_model_qwen36::Qwen35Q1TokenBodyRuntime>,
    token_io: Option<lokai_backend_cuda::q1_token_io_session::Q1TokenIoSession>,
    tensor_touch_plan: Vec<TensorTouchPlanEntry>,
    context_capacity_rows: u32,
}

enum BonsaiRuntimeOwner {
    #[cfg(target_os = "linux")]
    Cuda(BonsaiCudaOwner),
    #[cfg(not(target_os = "linux"))]
    Activation(Qwen35RuntimeActivation),
}

impl BonsaiRuntimeOwner {
    fn activation(&self) -> &Qwen35RuntimeActivation {
        match self {
            #[cfg(target_os = "linux")]
            Self::Cuda(owner) => owner.source_session.activation(),
            #[cfg(not(target_os = "linux"))]
            Self::Activation(activation) => activation,
        }
    }

    fn token_body_ready(&self) -> bool {
        match self {
            #[cfg(target_os = "linux")]
            Self::Cuda(owner) => owner.token_body.is_some(),
            #[cfg(not(target_os = "linux"))]
            Self::Activation(_) => false,
        }
    }

    fn token_io_ready(&self) -> bool {
        match self {
            #[cfg(target_os = "linux")]
            Self::Cuda(owner) => owner.token_io.is_some(),
            #[cfg(not(target_os = "linux"))]
            Self::Activation(_) => false,
        }
    }

    #[cfg(target_os = "linux")]
    fn context_capacity_rows(&self) -> u32 {
        match self {
            #[cfg(target_os = "linux")]
            Self::Cuda(owner) => owner.context_capacity_rows,
        }
    }
}

#[cfg(target_os = "linux")]
fn open_cuda_owner(activation: Qwen35RuntimeActivation) -> Result<BonsaiCudaOwner, String> {
    let q1_runtime =
        activation
            .q1_runtime()
            .unwrap_or(lokai_model_qwen36::Qwen35Q1RuntimeBinding {
                cache_capacity_rows: u64::from(DEFAULT_CONTEXT_ROWS),
                primary_kv_dtype_code: 1,
                output_projection_threads: OUTPUT_PROJECTION_THREADS,
                rope_theta: 10_000_000.0,
                top_k: 2,
                rms_epsilon: 1.0e-6,
            });
    if q1_runtime.cache_capacity_rows == 0
        || q1_runtime.cache_capacity_rows
            > lokai_backend_cuda::q1_full_block_contract::Q1_FULL_BLOCK_MAX_TILED_ROWS
        || q1_runtime.output_projection_threads != OUTPUT_PROJECTION_THREADS
        || q1_runtime.rope_theta.to_bits() != 10_000_000.0f32.to_bits()
        || q1_runtime.top_k != 2
        || q1_runtime.rms_epsilon.to_bits() != 1.0e-6f32.to_bits()
    {
        return Err("qwen35_module_q1_runtime_unqualified".into());
    }
    let context_capacity_rows = q1_runtime.cache_capacity_rows as u32;
    let role_plan = activation.role_plan().cloned();
    let catalog = activation.catalog().clone();
    let mut source_session = lokai_model_qwen36::Qwen35CudaRuntimeSession::open(activation)?;
    let Some(role_plan) = role_plan else {
        return Ok(BonsaiCudaOwner {
            source_session,
            token_body: None,
            token_io: None,
            tensor_touch_plan: Vec::new(),
            context_capacity_rows,
        });
    };
    let tensor_touch_plan = build_tensor_touch_plan(&catalog, &role_plan)?;
    let stream = Arc::new(
        lokai_backend_cuda::cuda_session_stream::CudaSessionStream::create("qwen35_bonsai_module")?,
    );
    let q8_history = q1_runtime.primary_kv_dtype_code == 3;
    let dtype = if q8_history {
        lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::Bf16
    } else {
        lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::from_code(q1_runtime.primary_kv_dtype_code)?
    };
    let mut body_builder = lokai_model_qwen36::Qwen35Q1TokenBodyBuilder::new_with_history(
        Arc::clone(&stream),
        role_plan.clone(),
        q1_runtime.cache_capacity_rows,
        q1_runtime.rope_theta,
        dtype,
        q8_history,
    )?;
    let islands = lokai_model_qwen36::dense_cuda_exact_block_islands(&catalog, &role_plan, 0)
        .map_err(|error| format!("qwen35_module_source_islands:{error}"))?;
    source_session.admit_token_sources(islands)?;
    for block in 0..role_plan.blocks.len() {
        let stage = source_session
            .take_next_persistent_source_stage_with_host(
                stream.pointer(),
                &format!("qwen35_bonsai_module.b{block}"),
                |host_stage| body_builder.prepare_host_state(&catalog, host_stage),
            )?
            .ok_or_else(|| format!("qwen35_module_source_stage_missing:b{block}"))?
            .0;
        let packed =
            lokai_model_qwen36::Qwen35Q1PackedBlockSources::bind(&catalog, &role_plan, stage)?;
        body_builder.record_packed_block(packed)?;
    }
    if source_session
        .take_next_persistent_source_stage(stream.pointer(), "qwen35_bonsai_module.trailing_stage")?
        .is_some()
    {
        return Err("qwen35_module_source_stage_trailing".into());
    }
    let token_body = body_builder.finish()?;
    let terminal = lokai_model_qwen36::dense_cuda_exact_terminal_island(&catalog, &role_plan, 1)
        .map_err(|error| format!("qwen35_module_terminal_island:{error}"))?;
    source_session.admit_token_sources(vec![terminal])?;
    let terminal_stage = source_session
        .take_next_persistent_source_stage(stream.pointer(), "qwen35_bonsai_module.token_io")?
        .ok_or_else(|| "qwen35_module_terminal_stage_missing".to_string())?;
    if source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            "qwen35_bonsai_module.trailing_terminal_stage",
        )?
        .is_some()
    {
        return Err("qwen35_module_terminal_stage_trailing".into());
    }
    if source_session.persistent_source_count() != tensor_touch_plan.len() as u64 {
        return Err(format!(
            "qwen35_module_touch_activation_count:{}!={}",
            source_session.persistent_source_count(),
            tensor_touch_plan.len()
        ));
    }
    let hidden_size = role_plan
        .embedding
        .shape
        .first()
        .copied()
        .ok_or_else(|| "qwen35_module_embedding_hidden_missing".to_string())?
        as u64;
    let vocab_size = role_plan
        .embedding
        .shape
        .get(1)
        .copied()
        .ok_or_else(|| "qwen35_module_embedding_vocab_missing".to_string())?
        as u64;
    let token_io = lokai_backend_cuda::q1_token_io_session::Q1TokenIoSession::bind(
        Arc::clone(&stream),
        terminal_stage,
        lokai_backend_cuda::q1_token_io_session::Q1TokenIoSourceSlots {
            embedding: role_plan.embedding.plan_slot,
            output_norm: role_plan.final_norm.plan_slot,
            output_head: role_plan.output_head.plan_slot,
        },
        vocab_size,
        hidden_size,
        q1_runtime.top_k,
        q1_runtime.output_projection_threads,
        q1_runtime.rms_epsilon,
    )?;
    Ok(BonsaiCudaOwner {
        source_session,
        token_body: Some(token_body),
        token_io: Some(token_io),
        tensor_touch_plan,
        context_capacity_rows,
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct BonsaiRuntimeSession {
    owner: BonsaiRuntimeOwner,
    decode_execution_policy_flags: u64,
    cancellation_epoch: AtomicU64,
    active_result: Option<BonsaiExecutionBuffers>,
    lifecycle: Qwen35SessionLifecycle,
    poisoned: bool,
    session_create_us: u64,
    activation_open_us: u64,
    cuda_owner_open_us: u64,
    #[cfg(target_os = "linux")]
    activation_authority: ActivationAuthorityIdentity,
    #[cfg(target_os = "linux")]
    last_work_phase_a_epoch: u64,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct BonsaiExecutionBuffers {
    output_token_ids: Vec<u32>,
    receipt: Vec<u8>,
    topk_trace: Vec<u8>,
    topk_trace_record_count: u64,
    topk_trace_sha256: [u8; 32],
    tensor_touch_trace: Vec<u8>,
    tensor_touch_trace_record_count: u64,
    tensor_touch_trace_sha256: [u8; 32],
    adapter_feature_trace: Vec<u8>,
    adapter_feature_trace_record_count: u64,
    adapter_feature_trace_sha256: [u8; 32],
    traces: Vec<LokaiExecutionTraceV1>,
    generated_token_ids_sha256: [u8; 32],
    receipt_sha256: [u8; 32],
    module_elapsed_ns: u64,
}

#[cfg(target_os = "linux")]
struct BonsaiCudaExecution {
    output_token_ids: Vec<u32>,
    receipt: Value,
    topk_trace: Vec<u8>,
    topk_trace_record_count: u64,
    topk_trace_sha256: [u8; 32],
    tensor_touch_trace: Vec<u8>,
    tensor_touch_trace_record_count: u64,
    tensor_touch_trace_sha256: [u8; 32],
    adapter_feature_trace: Vec<u8>,
    adapter_feature_trace_record_count: u64,
    adapter_feature_trace_sha256: [u8; 32],
    cache_rows_after: u64,
    pending_token: u32,
    lifecycle_transition: PreparedSessionTransition,
}

#[cfg(target_os = "linux")]
struct TopkTraceRecord {
    selected_token: u32,
    indices: Vec<u32>,
    values: Vec<f32>,
    nonfinite_count: u64,
}

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct AdapterFeatureCapture {
    teacher_forced_completion_ids: Vec<u32>,
}

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Debug, PartialEq)]
struct LogitAdapterCanary {
    adapter_id: String,
    a: Vec<f32>,
    b: Vec<f32>,
    a_sha256: [u8; 32],
    b_sha256: [u8; 32],
    identity_sha256: [u8; 32],
    hidden: usize,
    rank: usize,
    scale: f32,
}

#[cfg(any(target_os = "linux", test))]
impl LogitAdapterCanary {
    fn apply(&self, hidden: &mut [f32]) -> Result<(), String> {
        if hidden.len() != self.hidden {
            return Err(format!(
                "qwen35_logit_adapter_hidden_shape:{}!={}",
                hidden.len(),
                self.hidden
            ));
        }
        let mut mid = vec![0.0f32; self.rank];
        for (rank, mid_value) in mid.iter_mut().enumerate() {
            let row = &self.b[rank * self.hidden..(rank + 1) * self.hidden];
            *mid_value = row
                .iter()
                .zip(hidden.iter())
                .map(|(weight, value)| weight * value)
                .sum();
        }
        for (index, value) in hidden.iter_mut().enumerate() {
            let row = &self.a[index * self.rank..(index + 1) * self.rank];
            let delta: f32 = row
                .iter()
                .zip(mid.iter())
                .map(|(weight, value)| weight * value)
                .sum();
            *value += self.scale * delta;
        }
        if let Some((index, _)) = hidden
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(format!("qwen35_logit_adapter_output_nonfinite:{index}"));
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", test))]
fn checked_output_topk_indices(indices: &[i64]) -> Result<Vec<u32>, String> {
    indices
        .iter()
        .enumerate()
        .map(|(position, token)| {
            u32::try_from(*token)
                .map_err(|_| format!("qwen35_output_topk_token_invalid:{position}:{token}"))
        })
        .collect()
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

unsafe extern "C" fn create_session(
    request: *const LokaiSessionOpenV1,
    session_out: *mut LokaiSessionHandleV1,
) -> i32 {
    let session_create_started = Instant::now();
    if request.is_null() || session_out.is_null() || !unsafe { (*request).is_well_formed() } {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    unsafe {
        *session_out = ptr::null_mut();
    }
    let request = unsafe { &*request };
    let Some(model_id) = (unsafe { utf8_from_abi(request.model_id, 4096) }) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let Some(backend_id) = (unsafe { utf8_from_abi(request.backend_id, 4096) }) else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    if model_id != BONSAI_MODEL_ID || backend_id != CUDA_BACKEND_ID {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    #[cfg(target_os = "linux")]
    if request.module_policy_flags & !Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH != 0
        || request.module_policy_flags.count_ones() > 1
    {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    #[cfg(not(target_os = "linux"))]
    if request.module_policy_flags != 0 {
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
    let activation_open_started = Instant::now();
    let activation = match Qwen35RuntimeActivation::open(
        &model_id,
        &backend_id,
        request.phase_a_epoch,
        phase_a_contract,
        request.sealed_phase_a_contract_sha256,
        runtime_payload,
    ) {
        Ok(activation) => activation,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    let activation_open_us = activation_open_started
        .elapsed()
        .as_micros()
        .min(u64::MAX as u128) as u64;
    #[cfg(target_os = "linux")]
    let cuda_owner_open_started = Instant::now();
    #[cfg(target_os = "linux")]
    let activation_guard = match CUDA_ACTIVATION_LOCK.lock() {
        Ok(guard) => guard,
        Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
    };
    #[cfg(target_os = "linux")]
    let owner = match open_cuda_owner(activation) {
        Ok(owner) => BonsaiRuntimeOwner::Cuda(owner),
        Err(error) => return execution_failed("open_cuda_owner", error),
    };
    #[cfg(target_os = "linux")]
    drop(activation_guard);
    #[cfg(target_os = "linux")]
    let cuda_owner_open_us = cuda_owner_open_started
        .elapsed()
        .as_micros()
        .min(u64::MAX as u128) as u64;
    #[cfg(not(target_os = "linux"))]
    let owner = BonsaiRuntimeOwner::Activation(activation);
    #[cfg(not(target_os = "linux"))]
    let cuda_owner_open_us = 0;
    let session_create_us = session_create_started
        .elapsed()
        .as_micros()
        .min(u64::MAX as u128) as u64;
    let session = Box::new(BonsaiRuntimeSession {
        owner,
        decode_execution_policy_flags: request.module_policy_flags,
        cancellation_epoch: AtomicU64::new(0),
        active_result: None,
        lifecycle: Qwen35SessionLifecycle::new(),
        poisoned: false,
        session_create_us,
        activation_open_us,
        cuda_owner_open_us,
        #[cfg(target_os = "linux")]
        activation_authority,
        #[cfg(target_os = "linux")]
        last_work_phase_a_epoch: 0,
    });
    unsafe {
        *session_out = Box::into_raw(session).cast();
    }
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
    unsafe {
        *result_out = LokaiExecutionResultV1::empty();
    }
    let state = unsafe { &mut *session.cast::<BonsaiRuntimeSession>() };
    let _sealed_catalog_identity = state.owner.activation().catalog().catalog_sha256();
    let _native_token_body_ready = state.owner.token_body_ready();
    let _native_token_io_ready = state.owner.token_io_ready();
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
        return authority_rejected("work_contract_sha256", "mismatch");
    }
    if state.poisoned || state.active_result.is_some() {
        return authority_rejected("session_result_lifecycle", "busy_or_poisoned");
    }
    #[cfg(target_os = "linux")]
    {
        let work_authority = match work_phase_a_authority(
            work_contract,
            &state.activation_authority,
            state.last_work_phase_a_epoch,
        ) {
            Ok(value) => value,
            Err(error) => return authority_rejected("phase_a_work_authority", error),
        };
        if let Some(authority) = work_authority.as_ref() {
            state.last_work_phase_a_epoch = authority.phase_a_epoch;
        }
        let started = Instant::now();
        let execution = execute_cuda_request(
            state,
            request,
            work_contract,
            work_contract_sha256,
            work_authority.as_ref(),
        );
        let mut execution = match execution {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(error) = state.lifecycle.commit(
            &execution.lifecycle_transition,
            execution.cache_rows_after,
            execution.pending_token,
        ) {
            return authority_rejected("session_commit", error);
        }
        let module_elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        execution.receipt["module_elapsed_ns"] = json!(module_elapsed_ns);
        execution.receipt["activation_timing"] = json!({
            "clock": "host_monotonic",
            "session_create_us": state.session_create_us,
            "activation_open_us": state.activation_open_us,
            "cuda_owner_open_us": state.cuda_owner_open_us,
        });
        let receipt = match serde_json::to_vec(&execution.receipt) {
            Ok(receipt) => receipt,
            Err(_) => return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED,
        };
        let token_bytes = execution
            .output_token_ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        let generated_token_ids_sha256 = Sha256::digest(&token_bytes).into();
        let receipt_sha256 = Sha256::digest(&receipt).into();
        state.active_result = Some(BonsaiExecutionBuffers {
            output_token_ids: execution.output_token_ids,
            receipt,
            topk_trace: execution.topk_trace,
            topk_trace_record_count: execution.topk_trace_record_count,
            topk_trace_sha256: execution.topk_trace_sha256,
            tensor_touch_trace: execution.tensor_touch_trace,
            tensor_touch_trace_record_count: execution.tensor_touch_trace_record_count,
            tensor_touch_trace_sha256: execution.tensor_touch_trace_sha256,
            adapter_feature_trace: execution.adapter_feature_trace,
            adapter_feature_trace_record_count: execution.adapter_feature_trace_record_count,
            adapter_feature_trace_sha256: execution.adapter_feature_trace_sha256,
            traces: Vec::new(),
            generated_token_ids_sha256,
            receipt_sha256,
            module_elapsed_ns,
        });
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
        if !active.adapter_feature_trace.is_empty() {
            active.traces.push(LokaiExecutionTraceV1 {
                header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
                trace_kind: LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE,
                record_count: active.adapter_feature_trace_record_count,
                payload: LokaiBytesV1 {
                    ptr: active.adapter_feature_trace.as_ptr(),
                    len: active.adapter_feature_trace.len() as u64,
                },
                payload_sha256: active.adapter_feature_trace_sha256,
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
            };
        }
        state.poisoned = false;
        return LOKAI_RUNTIME_STATUS_OK;
    }
    #[cfg(not(target_os = "linux"))]
    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
}

fn authority_rejected(stage: &str, error: impl std::fmt::Display) -> i32 {
    if std::env::var("LOKAI_PRIVATE_RUNTIME_DIAGNOSTICS").as_deref() == Ok("1") {
        eprintln!("q1_module_authority_rejected:{stage}:{error}");
    }
    LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED
}

#[cfg(target_os = "linux")]
fn execution_failed(stage: &str, error: impl std::fmt::Display) -> i32 {
    if std::env::var("LOKAI_PRIVATE_RUNTIME_DIAGNOSTICS").as_deref() == Ok("1") {
        eprintln!("q1_module_execution_failed:{stage}:{error}");
    }
    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
fn independent_owner_rearm_required(
    lifecycle: &Qwen35SessionLifecycle,
    requested: &WorkSessionContract,
) -> Result<bool, String> {
    lifecycle.owner_rearm_required(requested)
}

#[cfg(any(target_os = "linux", test))]
fn same_response_parent_continuation(work_contract: &[u8]) -> Result<bool, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen35_same_response_contract_parse:{error}"))?;
    let Some(session) = root.get("harness_session").and_then(Value::as_object) else {
        return Ok(false);
    };
    let scope = match session.get("continuation_scope") {
        None | Some(Value::Null) => "",
        Some(Value::String(value)) => value.as_str(),
        Some(_) => return Err("qwen35_same_response_scope_not_string".into()),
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
        return Err("qwen35_same_response_scope_shape_invalid".into());
    }
    Ok(true)
}

#[cfg(any(target_os = "linux", test))]
fn adapter_feature_capture(
    work_contract: &[u8],
    target_steps: usize,
    vocab_size: u32,
) -> Result<Option<AdapterFeatureCapture>, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen35_adapter_feature_contract_parse:{error}"))?;
    let Some(raw) = root.get("adapter_feature_capture") else {
        return Ok(None);
    };
    let capture = raw
        .as_object()
        .ok_or_else(|| "qwen35_adapter_feature_contract_not_object".to_string())?;
    const ALLOWED_FIELDS: [&str; 3] =
        ["schema_version", "enabled", "teacher_forced_completion_ids"];
    if let Some(field) = capture
        .keys()
        .find(|field| !ALLOWED_FIELDS.contains(&field.as_str()))
    {
        return Err(format!(
            "qwen35_adapter_feature_contract_unexpected_field:{field}"
        ));
    }
    if capture.get("schema_version").and_then(Value::as_str)
        != Some(ADAPTER_FEATURE_CAPTURE_SCHEMA_V1)
        || capture.get("enabled").and_then(Value::as_bool) != Some(true)
    {
        return Err("qwen35_adapter_feature_contract_identity_invalid".into());
    }
    let ids = capture
        .get("teacher_forced_completion_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| "qwen35_adapter_feature_ids_missing".to_string())?;
    if ids.len() != target_steps || ids.is_empty() {
        return Err(format!(
            "qwen35_adapter_feature_step_count:{}!={target_steps}",
            ids.len()
        ));
    }
    let mut teacher_forced_completion_ids = Vec::with_capacity(ids.len());
    for value in ids {
        let token = value
            .as_u64()
            .and_then(|token| u32::try_from(token).ok())
            .filter(|token| *token < vocab_size)
            .ok_or_else(|| "qwen35_adapter_feature_token_invalid".to_string())?;
        teacher_forced_completion_ids.push(token);
    }
    Ok(Some(AdapterFeatureCapture {
        teacher_forced_completion_ids,
    }))
}

#[cfg(any(target_os = "linux", test))]
fn parse_sha256(value: &str, label: &str) -> Result<[u8; 32], String> {
    let text = value.trim().to_ascii_lowercase();
    if text.len() != 64 || text.bytes().any(|byte| !byte.is_ascii_hexdigit()) {
        return Err(format!("qwen35_logit_adapter_sha256_invalid:{label}"));
    }
    let mut digest = [0u8; 32];
    for (index, chunk) in text.as_bytes().chunks_exact(2).enumerate() {
        let pair = std::str::from_utf8(chunk)
            .map_err(|_| format!("qwen35_logit_adapter_sha256_utf8:{label}"))?;
        digest[index] = u8::from_str_radix(pair, 16)
            .map_err(|_| format!("qwen35_logit_adapter_sha256_decode:{label}"))?;
    }
    Ok(digest)
}

#[cfg(any(target_os = "linux", test))]
fn load_logit_adapter_tensor(
    path: &Path,
    expected_sha256: [u8; 32],
    expected_name: &str,
    expected_shape: [usize; 2],
) -> Result<Vec<f32>, String> {
    if !path.is_absolute() {
        return Err(format!(
            "qwen35_logit_adapter_path_not_absolute:{}",
            path.display()
        ));
    }
    let expected_values = expected_shape[0]
        .checked_mul(expected_shape[1])
        .ok_or_else(|| "qwen35_logit_adapter_value_count_overflow".to_string())?;
    let expected_payload_bytes = expected_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "qwen35_logit_adapter_payload_bytes_overflow".to_string())?;
    let metadata =
        fs::metadata(path).map_err(|error| format!("qwen35_logit_adapter_metadata:{error}"))?;
    if !metadata.is_file()
        || metadata.len() == 0
        || metadata.len() > (expected_payload_bytes as u64).saturating_add(1024 * 1024)
    {
        return Err(format!(
            "qwen35_logit_adapter_file_size:{}:{}",
            path.display(),
            metadata.len()
        ));
    }
    let bytes = fs::read(path).map_err(|error| format!("qwen35_logit_adapter_read:{error}"))?;
    let actual_sha256: [u8; 32] = Sha256::digest(&bytes).into();
    if actual_sha256 != expected_sha256 {
        return Err(format!(
            "qwen35_logit_adapter_file_hash_mismatch:{}",
            path.display()
        ));
    }
    let (header, payload_offset) = lokai_runtime_core::parse_mlf_header_bytes(&bytes)
        .map_err(|error| format!("qwen35_logit_adapter_mlf_header:{error}"))?;
    if header.version != 1
        || header.dtype != 2
        || header.tensor_name != expected_name
        || header.shard_index != 0
        || header.source_file_offset != 0
        || header.shape != [expected_shape[0] as u64, expected_shape[1] as u64]
        || header.payload_bytes != expected_payload_bytes as u64
    {
        return Err(format!(
            "qwen35_logit_adapter_mlf_contract:{}:{:?}",
            header.tensor_name, header.shape
        ));
    }
    let payload_offset = usize::try_from(payload_offset)
        .map_err(|_| "qwen35_logit_adapter_payload_offset_overflow".to_string())?;
    let payload_end = payload_offset
        .checked_add(expected_payload_bytes)
        .ok_or_else(|| "qwen35_logit_adapter_payload_end_overflow".to_string())?;
    let file_end = payload_end
        .checked_add(std::mem::size_of::<u64>())
        .ok_or_else(|| "qwen35_logit_adapter_file_end_overflow".to_string())?;
    if file_end != bytes.len() {
        return Err(format!(
            "qwen35_logit_adapter_payload_plus_checksum_length:{file_end}!={}",
            bytes.len()
        ));
    }
    let values = bytes[payload_offset..payload_end]
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("exact f32 chunk")))
        .collect::<Vec<_>>();
    if values.len() != expected_values {
        return Err(format!(
            "qwen35_logit_adapter_value_count:{}!={expected_values}",
            values.len()
        ));
    }
    if let Some((index, _)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!("qwen35_logit_adapter_weight_nonfinite:{index}"));
    }
    Ok(values)
}

#[cfg(any(target_os = "linux", test))]
fn logit_adapter_canary(
    work_contract: &[u8],
    expected_hidden: usize,
) -> Result<Option<LogitAdapterCanary>, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen35_logit_adapter_contract_parse:{error}"))?;
    let Some(raw) = root.get("logit_adapter_canary") else {
        return Ok(None);
    };
    let contract = raw
        .as_object()
        .ok_or_else(|| "qwen35_logit_adapter_contract_not_object".to_string())?;
    const ALLOWED_FIELDS: [&str; 10] = [
        "schema_version",
        "enabled",
        "adapter_id",
        "a_path",
        "a_sha256",
        "b_path",
        "b_sha256",
        "hidden_size",
        "rank",
        "scale",
    ];
    if let Some(field) = contract
        .keys()
        .find(|field| !ALLOWED_FIELDS.contains(&field.as_str()))
    {
        return Err(format!(
            "qwen35_logit_adapter_contract_unexpected_field:{field}"
        ));
    }
    if contract.get("schema_version").and_then(Value::as_str)
        != Some(LOGIT_ADAPTER_CANARY_SCHEMA_V1)
        || contract.get("enabled").and_then(Value::as_bool) != Some(true)
    {
        return Err("qwen35_logit_adapter_contract_identity_invalid".into());
    }
    let adapter_id = contract
        .get("adapter_id")
        .and_then(Value::as_str)
        .filter(|value| {
            !value.is_empty()
                && value.len() <= 160
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
        })
        .ok_or_else(|| "qwen35_logit_adapter_id_invalid".to_string())?
        .to_string();
    let hidden = contract
        .get("hidden_size")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value == expected_hidden)
        .ok_or_else(|| "qwen35_logit_adapter_hidden_invalid".to_string())?;
    let rank = contract
        .get("rank")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| (1..=256).contains(value))
        .ok_or_else(|| "qwen35_logit_adapter_rank_invalid".to_string())?;
    let scale = contract
        .get("scale")
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0 && *value <= 8.0)
        .ok_or_else(|| "qwen35_logit_adapter_scale_invalid".to_string())?;
    let a_path = contract
        .get("a_path")
        .and_then(Value::as_str)
        .map(Path::new)
        .ok_or_else(|| "qwen35_logit_adapter_a_path_missing".to_string())?;
    let b_path = contract
        .get("b_path")
        .and_then(Value::as_str)
        .map(Path::new)
        .ok_or_else(|| "qwen35_logit_adapter_b_path_missing".to_string())?;
    let a_sha256 = parse_sha256(
        contract
            .get("a_sha256")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        "a",
    )?;
    let b_sha256 = parse_sha256(
        contract
            .get("b_sha256")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        "b",
    )?;
    let a = load_logit_adapter_tensor(a_path, a_sha256, "logit_adapter_a.weight", [hidden, rank])?;
    let b = load_logit_adapter_tensor(b_path, b_sha256, "logit_adapter_b.weight", [rank, hidden])?;
    let mut identity = Sha256::new();
    identity.update(b"lokai.logit-adapter-canary.identity.v1\0");
    identity.update((adapter_id.len() as u64).to_le_bytes());
    identity.update(adapter_id.as_bytes());
    identity.update(a_sha256);
    identity.update(b_sha256);
    identity.update((hidden as u64).to_le_bytes());
    identity.update((rank as u64).to_le_bytes());
    identity.update(scale.to_bits().to_le_bytes());
    Ok(Some(LogitAdapterCanary {
        adapter_id,
        a,
        b,
        a_sha256,
        b_sha256,
        identity_sha256: identity.finalize().into(),
        hidden,
        rank,
        scale,
    }))
}

#[cfg(target_os = "linux")]
fn execute_cuda_request(
    state: &mut BonsaiRuntimeSession,
    request: &LokaiExecuteRequestV1,
    work_contract: &[u8],
    work_contract_sha256: [u8; 32],
    work_authority: Option<&WorkPhaseAAuthority>,
) -> Result<BonsaiCudaExecution, i32> {
    let execution_started = Instant::now();
    let capture_topk = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE != 0;
    let capture_tensor_touch =
        request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE != 0;
    if request.input.row_count != 1
        || request.input.token_count == 0
        || request.input.token_ids.is_null()
        || request.input.row_offsets.is_null()
        || request.requested_steps == 0
        || request.maximum_steps == 0
        || request.maximum_steps > MAXIMUM_GENERATION_STEPS
        || request.topk_trace_width > 2
        || (capture_topk && request.topk_trace_width == 0)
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
        .map_err(|error| authority_rejected("work_session_contract", error))?;
    let same_response_parent = same_response_parent_continuation(work_contract)
        .map_err(|error| authority_rejected("same_response_parent_contract", error))?;
    let owner_rearm_required =
        independent_owner_rearm_required(&state.lifecycle, &session_contract)
            .map_err(|error| authority_rejected("owner_rearm_contract", error))?;
    let independent_owner_rearm = if owner_rearm_required {
        // Rearming mutates the retained owner. Any failure from this point must
        // keep the session fail-closed until the owner is rebuilt.
        state.poisoned = true;
        let owner = match &mut state.owner {
            BonsaiRuntimeOwner::Cuda(owner) => owner,
        };
        let token_body = owner
            .token_body
            .as_mut()
            .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        let receipt = token_body
            .rearm_independent_work()
            .map_err(|error| execution_failed("independent_owner_rearm", error))?;
        state.lifecycle = Qwen35SessionLifecycle::new();
        receipt
    } else {
        Value::Null
    };
    let lifecycle_contract = if owner_rearm_required {
        session_contract.after_owner_rearm()
    } else {
        session_contract.clone()
    };
    let lifecycle_transition = state
        .lifecycle
        .prepare(&lifecycle_contract)
        .map_err(|error| authority_rejected("session_prepare", error))?;
    let continuation_append = lifecycle_transition.continuation_append;
    let conversation_after = lifecycle_transition.conversation_after.clone();
    let cache_rows_before = lifecycle_transition.cache_rows_before;
    let pending_token = lifecycle_transition.pending_token;
    let decode_execution_policy_flags = state.decode_execution_policy_flags;
    if decode_execution_policy_flags != 0 && conversation_after.is_some() {
        return Err(authority_rejected(
            "decode_execution_policy_scope",
            "linear_graph_candidate_requires_independent_work",
        ));
    }
    if same_response_parent && (!continuation_append || pending_token.is_none()) {
        return Err(authority_rejected(
            "same_response_parent_state",
            "append_or_pending_token_missing",
        ));
    }
    let model_input_tokens = if same_response_parent {
        &[][..]
    } else {
        input_tokens
    };
    let mut effective_input_tokens =
        Vec::with_capacity(model_input_tokens.len() + usize::from(pending_token.is_some()));
    if let Some(token) = pending_token {
        effective_input_tokens.push(token);
    }
    effective_input_tokens.extend_from_slice(model_input_tokens);
    let maximum_rows = effective_input_tokens
        .len()
        .checked_sub(1)
        .and_then(|rows| rows.checked_add(request.maximum_steps as usize))
        .and_then(|rows| rows.checked_add(cache_rows_before as usize))
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let context_capacity_rows = state.owner.context_capacity_rows();
    let kv_storage = state.owner.activation().q1_runtime().map_or("f32", |r| r.kv_storage_name());
    let bf16_primary = matches!(kv_storage, "bf16" | "q8_page128_bf16_ring");
    if maximum_rows > context_capacity_rows as usize {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let contract = completion_contract(work_contract, request.maximum_steps as usize, 248_320)
        .map_err(|error| authority_rejected("completion_contract", error))?;
    let logit_adapter = logit_adapter_canary(work_contract, 5_120)
        .map_err(|error| authority_rejected("logit_adapter_canary", error))?;
    if logit_adapter.is_some()
        && (!matches!(
            session_contract,
            WorkSessionContract::Independent | WorkSessionContract::IndependentOwnerRearm { .. }
        ) || same_response_parent
            || continuation_append)
    {
        return Err(authority_rejected(
            "logit_adapter_canary_scope",
            "requires_independent_noncontinuation_work",
        ));
    }
    let phase_a_catalog_sha256 = state.owner.activation().catalog().catalog_sha256();
    let cancellation_epoch = &state.cancellation_epoch;
    let owner = match &mut state.owner {
        BonsaiRuntimeOwner::Cuda(owner) => owner,
    };
    let tensor_touch_plan = owner.tensor_touch_plan.clone();
    let token_body = owner
        .token_body
        .as_mut()
        .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let token_io = owner
        .token_io
        .as_mut()
        .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let body_cache_rows = token_body.cache_rows();
    if (!continuation_append && body_cache_rows.is_some())
        || (continuation_append && body_cache_rows != Some(cache_rows_before))
    {
        state.poisoned = true;
        return Err(authority_rejected(
            "body_cache_lineage",
            format!(
                "append={continuation_append}:body={body_cache_rows:?}:expected={cache_rows_before}"
            ),
        ));
    }
    if state.cancellation_epoch.load(Ordering::Acquire) > 0 {
        return Err(LOKAI_RUNTIME_STATUS_CANCELLED);
    }
    let prompt_prefill_device_profile_requested =
        std::env::var("LOKAI_Q1_PROMPT_PREFILL_DEVICE_PROFILE").as_deref() == Ok("1");
    let prompt_wide_prefill_requested =
        std::env::var("LOKAI_Q1_PROMPT_WIDE_PREFILL").as_deref() == Ok("1");
    let token_chain_device_profile_requested =
        std::env::var("LOKAI_Q1_TOKEN_CHAIN_DEVICE_PROFILE").as_deref() == Ok("1");
    if prompt_wide_prefill_requested && prompt_prefill_device_profile_requested {
        return Err(authority_rejected(
            "prompt_wide_prefill_profile",
            "legacy_chunk_profile_is_not_valid_for_prompt_wide_execution",
        ));
    }
    if token_chain_device_profile_requested && contract.enabled {
        return Err(authority_rejected(
            "token_chain_device_profile",
            "requires_fixed_decode",
        ));
    }
    // Contract and lifecycle preparation above are read-only unless an owner
    // rearm was required. Mark the owner poisoned only at the first ordinary
    // model-state mutation so a rejected replay cannot destroy healthy state.
    state.poisoned = true;
    use lokai_backend_cuda::q1_q8_ffn_runtime::SubmissionCounts;
    let path_start = SubmissionCounts::snapshot();
    let prefill_started = Instant::now();
    let prompt_chunk_rows = if bf16_primary && !prompt_wide_prefill_requested {
        token_body.prepare_prompt_batch(effective_input_tokens.len()).map_err(|error| {
            eprintln!("q1_prompt_batch_preparation_failed:{error}");
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?
    } else {
        lokai_model_qwen36_core::QWEN35_Q1_PREFILL_MAX_ROWS
    };
    let prompt_chunk_count = effective_input_tokens.len().div_ceil(prompt_chunk_rows);
    let profile_chunk_index = prompt_chunk_count.saturating_sub(1);
    let mut profile_chunk_rows = 0usize;
    let mut chunk_cache_rows = cache_rows_before;
    let mut prompt = None;
    let mut prefill_engine_receipt = Value::Null;
    if prompt_wide_prefill_requested {
        let wide = token_body
            .execute_prompt_wide_for_validation(
                cache_rows_before,
                &effective_input_tokens,
                lokai_model_qwen36_core::QWEN35_Q1_PREFILL_MAX_ROWS,
                token_io,
            )
            .map_err(|error| {
                eprintln!("q1_prompt_wide_prefill_execution_failed:{error}");
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        chunk_cache_rows = wide.prompt.body.cache_rows_after;
        prefill_engine_receipt = serde_json::to_value(&wide.prefill).map_err(|error| {
            eprintln!("q1_prompt_wide_prefill_receipt_failed:{error}");
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
        prompt = Some(wide.prompt);
    } else {
        for (chunk_index, chunk) in effective_input_tokens
            .chunks(prompt_chunk_rows)
            .enumerate()
        {
            if prompt_prefill_device_profile_requested && chunk_index == profile_chunk_index {
                token_io.arm_prompt_prefill_profile().map_err(|error| {
                    eprintln!("q1_prompt_prefill_profile_arm_failed:{error}");
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
                profile_chunk_rows = chunk.len();
            }
            let chunk_prompt = token_body
                .execute_prompt_batch(chunk_cache_rows, chunk, token_io)
                .map_err(|error| {
                    if prompt_prefill_device_profile_requested {
                        eprintln!("q1_prompt_prefill_profile_execution_failed:{error}");
                    }
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
            chunk_cache_rows = chunk_prompt.body.cache_rows_after;
            prompt = Some(chunk_prompt);
        }
    }
    let prompt = prompt.ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let prefill_submission_us = prefill_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let cache_rows_after_prefill = chunk_cache_rows;
    let mut prompt_prefill_device_profile = None;
    let mut token_chain_device_profile = None;
    let mut token_body_stage_profile = None;
    let mut token_body_stage_profile_armed = false;
    let mut token_chain_device_profile_started = false;
    let mut warden = Qwen35AdaptiveCompletionState::new(&contract);
    let target_steps = if contract.enabled {
        request.maximum_steps as usize
    } else {
        request.requested_steps as usize
    };
    let feature_capture = adapter_feature_capture(work_contract, target_steps, 248_320)
        .map_err(|error| authority_rejected("adapter_feature_capture", error))?;
    if feature_capture.is_some() && logit_adapter.is_some() {
        return Err(authority_rejected(
            "adapter_canary_mode",
            "feature_capture_and_adapter_application_are_mutually_exclusive",
        ));
    }
    if feature_capture.is_some()
        && (!matches!(
            session_contract,
            WorkSessionContract::Independent | WorkSessionContract::IndependentOwnerRearm { .. }
        ) || same_response_parent
            || contract.enabled)
    {
        return Err(authority_rejected(
            "adapter_feature_capture_scope",
            "requires_independent_fixed_step_work",
        ));
    }
    let token_chain_device_profile_expected_steps = target_steps.saturating_sub(1) as u64;
    let first_output_started = Instant::now();
    let first_result = prompt.token;
    let mut adapter_projection_count = 0u64;
    let (topk_values, topk_indices, nonfinite_count) = if let Some(adapter) = &logit_adapter {
        let mut hidden = token_io
            .materialize_output_norm_for_validation()
            .map_err(|error| execution_failed("logit_adapter_first_hidden", error))?;
        adapter
            .apply(&mut hidden)
            .map_err(|error| execution_failed("logit_adapter_first_apply", error))?;
        let selection = token_body
            .project_normalized_host_for_adapter_canary(&hidden, token_io)
            .map_err(|error| execution_failed("logit_adapter_first_projection", error))?;
        adapter_projection_count = adapter_projection_count.saturating_add(1);
        selection
    } else {
        token_io
            .materialize_topk()
            .map_err(|error| execution_failed("first_output_materialize", error))?
    };
    let first_output_materialize_and_drain_us = first_output_started
        .elapsed()
        .as_micros()
        .min(u64::MAX as u128) as u64;
    if prompt_prefill_device_profile_requested {
        prompt_prefill_device_profile = Some(
            token_io
                .collect_prompt_prefill_profile()
                .map_err(|error| execution_failed("prompt_prefill_profile_collect", error))?,
        );
    }
    let topk_indices = checked_output_topk_indices(&topk_indices)
        .map_err(|error| execution_failed("first_output_topk_indices", error))?;
    let selected_token = topk_indices
        .first()
        .copied()
        .ok_or_else(|| execution_failed("first_output_selected_token", "missing"))?;
    if first_result.selected_token_device_address == 0 {
        return Err(execution_failed(
            "first_output_selected_token_device_address",
            "missing",
        ));
    }
    if prompt_prefill_device_profile_requested && prompt_prefill_device_profile.is_none() {
        return Err(execution_failed(
            "prompt_prefill_profile_receipt",
            "missing",
        ));
    }
    let first_selection = Qwen35TokenSelection {
        selected_token,
        topk_indices,
        topk_values,
        nonfinite_count,
    };
    let decode_execution_policy_armed = if decode_execution_policy_flags
        == Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH
        && target_steps > 1
    {
        token_body
            .transition_prefill_to_linear_graph_decode()
            .map_err(|error| execution_failed("decode_execution_policy_transition", error))?;
        true
    } else {
        false
    };
    let mut adapter_feature_rows = Vec::new();
    if feature_capture.is_some() {
        adapter_feature_rows.push(
            token_io
                .materialize_output_norm_for_validation()
                .map_err(|error| execution_failed("adapter_feature_first_hidden", error))?,
        );
    }
    let mut observed = Vec::with_capacity(target_steps);
    let decode = run_qwen35_decode_loop(
        first_selection,
        target_steps,
        cache_rows_after_prefill,
        |step_index, cache_rows| {
            if let Some(capture) = feature_capture.as_ref() {
                token_body
                    .prepare_prompt_token(
                        capture.teacher_forced_completion_ids[step_index - 1],
                        token_io,
                    )
                    .map_err(|error| execution_failed("prepare_teacher_forced_token", error))?;
            } else if step_index == 1 {
                token_body
                    .prepare_prompt_token(selected_token, token_io)
                    .map_err(|error| execution_failed("prepare_first_decode_token", error))?;
            }
            if token_chain_device_profile_requested
                && token_chain_device_profile_expected_steps > 0
                && !token_chain_device_profile_started
            {
                token_io
                    .arm_prompt_prefill_profile()
                    .map_err(|error| execution_failed("token_body_stage_profile_arm", error))?;
                token_body_stage_profile_armed = true;
            }
            let result = if token_chain_device_profile_requested
                && token_chain_device_profile_expected_steps > 0
                && !token_chain_device_profile_started
            {
                let result = token_body
                    .execute_token_chain_profile_start(
                        cache_rows,
                        1,
                        token_chain_device_profile_expected_steps,
                        decode_execution_policy_flags,
                        token_io,
                    )
                    .map_err(|error| execution_failed("token_chain_device_profile_arm", error))?;
                token_chain_device_profile_started = true;
                result
            } else {
                token_body
                    .execute_token_chain(cache_rows, 1, decode_execution_policy_flags, token_io)
                    .map_err(|error| execution_failed("token_chain_execute", error))?
            };
            let selection = if let Some(adapter) = &logit_adapter {
                let mut hidden = token_io
                    .materialize_output_norm_for_validation()
                    .map_err(|error| execution_failed("logit_adapter_decode_hidden", error))?;
                adapter
                    .apply(&mut hidden)
                    .map_err(|error| execution_failed("logit_adapter_decode_apply", error))?;
                let (topk_values, topk_indices, nonfinite_count) = token_body
                    .project_normalized_host_for_adapter_canary(&hidden, token_io)
                    .map_err(|error| execution_failed("logit_adapter_decode_projection", error))?;
                adapter_projection_count = adapter_projection_count.saturating_add(1);
                let topk_indices = checked_output_topk_indices(&topk_indices)
                    .map_err(|error| execution_failed("logit_adapter_decode_topk", error))?;
                let selected_token = topk_indices.first().copied().ok_or_else(|| {
                    execution_failed("logit_adapter_decode_selected_token", "missing")
                })?;
                Qwen35TokenSelection {
                    selected_token,
                    topk_indices: if capture_topk {
                        topk_indices
                            .into_iter()
                            .take(request.topk_trace_width as usize)
                            .collect()
                    } else {
                        Vec::new()
                    },
                    topk_values: if capture_topk {
                        topk_values
                            .into_iter()
                            .take(request.topk_trace_width as usize)
                            .collect()
                    } else {
                        Vec::new()
                    },
                    nonfinite_count,
                }
            } else {
                let checkpoint = token_io
                    .materialize_checkpoint(
                        &result,
                        if capture_topk {
                            request.topk_trace_width
                        } else {
                            0
                        },
                    )
                    .map_err(|error| execution_failed("token_checkpoint_materialize", error))?;
                if checkpoint.selected_tokens.len() != 1 {
                    return Err(execution_failed(
                        "token_checkpoint_selected_count",
                        checkpoint.selected_tokens.len(),
                    ));
                }
                Qwen35TokenSelection {
                    selected_token: checkpoint.selected_tokens[0],
                    topk_indices: checkpoint.topk_indices,
                    topk_values: checkpoint.topk_values,
                    nonfinite_count: checkpoint.nonfinite_count,
                }
            };
            if token_body_stage_profile_armed && token_body_stage_profile.is_none() {
                token_body_stage_profile =
                    Some(token_io.collect_prompt_prefill_profile().map_err(|error| {
                        execution_failed("token_body_stage_profile_collect", error)
                    })?);
            }
            if feature_capture.is_some() {
                adapter_feature_rows.push(
                    token_io
                        .materialize_output_norm_for_validation()
                        .map_err(|error| {
                            execution_failed("adapter_feature_decode_hidden", error)
                        })?,
                );
            }
            Ok(selection)
        },
        || cancellation_epoch.load(Ordering::Acquire) > 0,
        |tokens| {
            observed.extend(tokens[observed.len()..].iter().map(|token| *token as usize));
            warden.observe(&contract, &observed)
        },
    )
    .map_err(|error| match error {
        Qwen35DecodeLoopError::InvalidTargetSteps => LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT,
        Qwen35DecodeLoopError::Cancelled => LOKAI_RUNTIME_STATUS_CANCELLED,
        Qwen35DecodeLoopError::Backend(status) => status,
    })?;
    let generated = decode.generated_tokens;
    let cache_rows = decode.cache_rows_after;
    let decode_step_elapsed_us = decode.decode_step_elapsed_us;
    let topk_records = if capture_topk {
        decode
            .selections
            .into_iter()
            .map(|selection| TopkTraceRecord {
                selected_token: selection.selected_token,
                indices: selection.topk_indices,
                values: selection.topk_values,
                nonfinite_count: selection.nonfinite_count,
            })
            .collect()
    } else {
        Vec::new()
    };
    if token_chain_device_profile_requested && token_chain_device_profile_expected_steps > 0 {
        if !token_chain_device_profile_started {
            return Err(execution_failed(
                "token_chain_device_profile_started",
                "false",
            ));
        }
        token_chain_device_profile = Some(
            token_io
                .collect_token_chain_profile()
                .map_err(|error| execution_failed("token_chain_device_profile_collect", error))?,
        );
    }
    warden.finalize_budget(&contract);
    let next_pending_token = generated
        .last()
        .copied()
        .ok_or_else(|| execution_failed("next_pending_token", "missing"))?;
    let topk_trace = build_topk_trace(
        request.topk_trace_width,
        work_contract_sha256,
        &topk_records,
    )
    .map_err(|error| execution_failed("topk_trace_build", error))?;
    let topk_trace_sha256 = if topk_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&topk_trace).into()
    };
    let topk_trace_record_count = topk_records.len() as u64;
    if feature_capture.is_some() && adapter_feature_rows.len() != target_steps {
        return Err(execution_failed(
            "adapter_feature_row_count",
            format!("{}!={target_steps}", adapter_feature_rows.len()),
        ));
    }
    let adapter_feature_trace =
        build_adapter_feature_trace(work_contract_sha256, &adapter_feature_rows)
            .map_err(|error| execution_failed("adapter_feature_trace_build", error))?;
    let adapter_feature_trace_sha256 = if adapter_feature_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&adapter_feature_trace).into()
    };
    let adapter_feature_trace_record_count = adapter_feature_rows.len() as u64;
    let body_execution_count = token_body.execution_count();
    let prompt_embedding_count = token_io.prompt_embedding_publication_count();
    let continuation_embedding_count = token_io.continuation_embedding_launch_count();
    let base_output_execution_count = token_io.execution_count();
    let output_execution_count =
        base_output_execution_count.saturating_add(adapter_projection_count);
    let tensor_touch_trace = if capture_tensor_touch {
        build_tensor_touch_trace(
            phase_a_catalog_sha256,
            &tensor_touch_plan,
            body_execution_count,
            prompt_embedding_count,
            continuation_embedding_count,
            output_execution_count,
        )
        .map_err(|error| execution_failed("tensor_touch_trace_build", error))?
    } else {
        Vec::new()
    };
    let tensor_touch_trace_sha256 = if tensor_touch_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&tensor_touch_trace).into()
    };
    let tensor_touch_trace_record_count = if capture_tensor_touch {
        tensor_touch_plan.len() as u64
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
    let adapter_feature_trace_sidecar_enqueued = !adapter_feature_trace.is_empty()
        && lokai_runtime_core::emit_execution_trace_payload(
            LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE,
            adapter_feature_trace_record_count,
            &adapter_feature_trace,
            adapter_feature_trace_sha256,
        );
    let execution_trace_sidecar_stats = lokai_runtime_core::execution_trace_file_stats();
    let decode_step_sum_us = decode_step_elapsed_us
        .iter()
        .copied()
        .fold(0u64, u64::saturating_add);
    let execution_accounted_us = execution_started
        .elapsed()
        .as_micros()
        .min(u64::MAX as u128) as u64;
    let prompt_prefill_device_profile_receipt = match prompt_prefill_device_profile {
        Some(profile) => json!({
            "schema_version": "lokai.q1.prompt_prefill_device_profile.v1",
            "requested": true,
            "captured": true,
            "profile_scope": "final_chunk_sample_after_prompt_completion",
            "prompt_total_rows": effective_input_tokens.len(),
            "prompt_chunk_count": prompt_chunk_count,
            "prompt_chunk_index": profile_chunk_index,
            "prompt_chunk_rows": profile_chunk_rows,
            "expected_blocks": profile.expected_blocks,
            "recorded_blocks": profile.recorded_blocks,
            "event_record_count": profile.event_record_count,
            "attention_input_device_ns": profile.attention_input_device_ns,
            "linear_attention_input_device_ns": profile.linear_attention_input_device_ns,
            "full_attention_input_device_ns": profile.full_attention_input_device_ns,
            "attention_core_device_ns": profile.attention_core_device_ns,
            "linear_attention_core_device_ns": profile.linear_attention_core_device_ns,
            "full_attention_core_device_ns": profile.full_attention_core_device_ns,
            "attention_output_device_ns": profile.attention_output_device_ns,
            "linear_attention_output_device_ns": profile.linear_attention_output_device_ns,
            "full_attention_output_device_ns": profile.full_attention_output_device_ns,
            "residual_norm_device_ns": profile.residual_norm_device_ns,
            "linear_residual_norm_device_ns": profile.linear_residual_norm_device_ns,
            "full_residual_norm_device_ns": profile.full_residual_norm_device_ns,
            "ffn_gate_up_device_ns": profile.ffn_gate_up_device_ns,
            "linear_ffn_gate_up_device_ns": profile.linear_ffn_gate_up_device_ns,
            "full_ffn_gate_up_device_ns": profile.full_ffn_gate_up_device_ns,
            "ffn_down_residual_device_ns": profile.ffn_down_residual_device_ns,
            "linear_ffn_down_residual_device_ns": profile.linear_ffn_down_residual_device_ns,
            "full_ffn_down_residual_device_ns": profile.full_ffn_down_residual_device_ns,
            "linear_block_device_ns": profile.linear_block_device_ns,
            "full_block_device_ns": profile.full_block_device_ns,
            "inter_block_gap_device_ns": profile.inter_block_gap_device_ns,
            "body_device_ns": profile.body_device_ns,
            "activated_down_static_tile8_requested": profile.activated_down_static_tile8_requested,
            "activated_down_static_tile8_uses": profile.activated_down_static_tile8_uses,
            "activated_down_static_tile8_rows": profile.activated_down_static_tile8_rows,
            "prompt_q8_down_tile4_requested": profile.prompt_q8_down_tile4_requested,
            "prompt_q8_down_tile4_requests": profile.prompt_q8_down_tile4_requests,
            "prompt_q8_down_tile4_uses": profile.prompt_q8_down_tile4_uses,
            "prompt_q8_down_tile4_rows": profile.prompt_q8_down_tile4_rows,
            "prompt_q8_down_tile4_quantize_launches": profile.prompt_q8_down_tile4_quantize_launches,
            "prompt_q8_down_tile4_f32_projection_launches_avoided": profile.prompt_q8_down_tile4_f32_projection_launches_avoided,
            "prompt_q8_down_tile4_standalone_silu_launches_avoided": profile.prompt_q8_down_tile4_standalone_silu_launches_avoided,
            "host_sync_count": 0,
        }),
        None => json!({
            "schema_version": "lokai.q1.prompt_prefill_device_profile.v1",
            "requested": prompt_prefill_device_profile_requested,
            "captured": false,
            "host_sync_count": 0,
        }),
    };
    let token_chain_device_profile_receipt = match token_chain_device_profile {
        Some(profile) => {
            let chain_device_us = profile.chain_device_ns / 1_000;
            json!({
                "schema_version": "lokai.q1.token_chain_device_profile.v1",
                "requested": true,
                "captured": true,
                "fixed_decode_required": true,
                "expected_steps": profile.expected_steps,
                "recorded_steps": profile.recorded_steps,
                "event_record_count": profile.event_record_count,
                "body_device_ns": profile.body_device_ns,
                "output_head_device_ns": profile.output_head_device_ns,
                "continuation_device_ns": profile.continuation_device_ns,
                "inter_step_gap_device_ns": profile.inter_step_gap_device_ns,
                "chain_device_ns": profile.chain_device_ns,
                "host_decode_step_sum_us": decode_step_sum_us,
                "host_lifecycle_residual_us": decode_step_sum_us.saturating_sub(chain_device_us),
                "added_host_sync_count": 0,
                "existing_warden_checkpoint_sync_count": profile.recorded_steps,
            })
        }
        None => json!({
            "schema_version": "lokai.q1.token_chain_device_profile.v1",
            "requested": token_chain_device_profile_requested,
            "captured": false,
            "fixed_decode_required": true,
            "added_host_sync_count": 0,
        }),
    };
    let token_body_stage_profile_receipt = match token_body_stage_profile {
        Some(profile) => json!({
            "schema_version": "lokai.q1.token_body_stage_device_profile.v1",
            "requested": true,
            "captured": true,
            "profiled_steps": 1,
            "expected_blocks": profile.expected_blocks,
            "recorded_blocks": profile.recorded_blocks,
            "event_record_count": profile.event_record_count,
            "attention_input_device_ns": profile.attention_input_device_ns,
            "linear_attention_input_device_ns": profile.linear_attention_input_device_ns,
            "full_attention_input_device_ns": profile.full_attention_input_device_ns,
            "attention_core_device_ns": profile.attention_core_device_ns,
            "linear_attention_core_device_ns": profile.linear_attention_core_device_ns,
            "full_attention_core_device_ns": profile.full_attention_core_device_ns,
            "attention_output_device_ns": profile.attention_output_device_ns,
            "linear_attention_output_device_ns": profile.linear_attention_output_device_ns,
            "full_attention_output_device_ns": profile.full_attention_output_device_ns,
            "residual_norm_device_ns": profile.residual_norm_device_ns,
            "linear_residual_norm_device_ns": profile.linear_residual_norm_device_ns,
            "full_residual_norm_device_ns": profile.full_residual_norm_device_ns,
            "ffn_gate_up_device_ns": profile.ffn_gate_up_device_ns,
            "linear_ffn_gate_up_device_ns": profile.linear_ffn_gate_up_device_ns,
            "full_ffn_gate_up_device_ns": profile.full_ffn_gate_up_device_ns,
            "ffn_down_residual_device_ns": profile.ffn_down_residual_device_ns,
            "linear_ffn_down_residual_device_ns": profile.linear_ffn_down_residual_device_ns,
            "full_ffn_down_residual_device_ns": profile.full_ffn_down_residual_device_ns,
            "linear_block_device_ns": profile.linear_block_device_ns,
            "full_block_device_ns": profile.full_block_device_ns,
            "inter_block_gap_device_ns": profile.inter_block_gap_device_ns,
            "body_device_ns": profile.body_device_ns,
            "added_host_sync_count": 0,
        }),
        None => json!({
            "schema_version": "lokai.q1.token_body_stage_device_profile.v1",
            "requested": token_chain_device_profile_requested,
            "captured": false,
            "added_host_sync_count": 0,
        }),
    };
    let conversation_session = conversation_after.as_ref().map_or(Value::Null, |session| {
        let session_id_sha256: [u8; 32] = Sha256::digest(session.session_id.as_bytes()).into();
        let carried_terminal_rows = u64::from(pending_token.is_some());
        json!({
            "mode": if session.iteration == 1 { "start" } else { "append" },
            "iteration": session.iteration,
            "session_id_sha256": hex_digest(&session_id_sha256),
            "cache_rows": cache_rows,
            "reused_rows": cache_rows_before,
            "appended_rows": (model_input_tokens.len() as u64).saturating_add(carried_terminal_rows),
            "avoided_cold_prefill_rows": cache_rows_before,
            "carried_terminal_rows": carried_terminal_rows,
            "stored_for_next_turn": true,
            "status": "retained_exact_native_state",
        })
    });
    let activation_identity_sha256 = hex_digest(&state.activation_authority.identity_sha256);
    let activation_authority_receipt = json!({
        "identity_sha256": activation_identity_sha256,
        "runtime_payload_sha256": state.activation_authority.runtime_payload_sha256,
        "route_binding_sha256": state.activation_authority.route_binding_sha256,
        "hardware_snapshot_sha256": state.activation_authority.hardware_snapshot_sha256,
        "runtime_path_admission_sha256": state.activation_authority.runtime_path_admission_sha256,
    });
    let per_work_phase_a_authority_reseal = work_authority.is_some();
    let phase_a_work_authority_receipt = work_authority.map(|authority| {
        json!({
            "schema_version": PHASE_A_WORK_AUTHORITY_SCHEMA_V1,
            "request_id": authority.request_id,
            "phase_a_epoch": authority.phase_a_epoch,
            "capability_route_receipt_sha256": authority.capability_route_receipt_sha256,
            "authority_sha256": hex_digest(&authority.authority_sha256),
            "activation_identity_sha256": activation_identity_sha256,
            "replay_guard": "strictly_increasing_session_epoch",
        })
    });
    let logit_adapter_receipt = logit_adapter.as_ref().map_or_else(
        || json!({
            "enabled": false,
            "scope": "none",
            "projection_count": 0,
        }),
        |adapter| json!({
            "schema_version": LOGIT_ADAPTER_CANARY_SCHEMA_V1,
            "enabled": true,
            "scope": "private_non_promoting_canary",
            "adapter_id": adapter.adapter_id,
            "a_sha256": hex_digest(&adapter.a_sha256),
            "b_sha256": hex_digest(&adapter.b_sha256),
            "identity_sha256": hex_digest(&adapter.identity_sha256),
            "hidden_size": adapter.hidden,
            "rank": adapter.rank,
            "scale": adapter.scale,
            "application_boundary": "post_final_norm_pre_output_projection",
            "math": "x_plus_scale_a_b_x",
            "projection_count": adapter_projection_count,
            "projection_count_scope": "current_work",
            "base_output_head_execution_count": base_output_execution_count,
            "base_output_head_execution_count_scope": "session_cumulative",
            "total_output_head_execution_count": output_execution_count,
            "total_output_head_execution_count_scope": "session_cumulative_base_plus_current_work_adapter",
            "canary_extra_explicit_stream_sync_count": adapter_projection_count.saturating_mul(3),
            "canary_extra_blocking_copy_count": adapter_projection_count.saturating_mul(5),
            "device_resident_application": false,
            "promotion_allowed": false,
        }),
    );
    let mut receipt = json!({
        "schema_version": "lokai.qwen35_bonsai.native_session_execution.v1",
        "owner": "lokai_model_qwen36_module",
        "runtime_path_id": RUNTIME_PATH_ID,
        "model_id": BONSAI_MODEL_ID,
        "backend_id": CUDA_BACKEND_ID,
        "decode_execution_policy": {
            "requested_flags": decode_execution_policy_flags,
            "linear_graph_requested": decode_execution_policy_flags
                == Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
            "armed_after_exact_prefill": decode_execution_policy_armed,
            "scope": if decode_execution_policy_flags == 0 {
                "none"
            } else {
                "independent_work_only_candidate"
            },
        },
        "input_token_count": input_tokens.len(),
        "model_input_token_count": model_input_tokens.len(),
        "effective_input_token_count": effective_input_tokens.len(),
        "prompt_chunk_count": prompt_chunk_count,
        "prompt_chunk_max_rows": prompt_chunk_rows,
        "prompt_prefill_execution_geometry": if prompt_wide_prefill_requested {
            "block_major_prompt_tiles"
        } else {
            "chunk_major_complete_body"
        },
        "prompt_wide_prefill_requested": prompt_wide_prefill_requested,
        "prefill_engine": prefill_engine_receipt,
        "same_response_parent_continuation": same_response_parent,
        "transport_input_tokens_ignored": if same_response_parent { input_tokens.len() } else { 0 },
        "pending_token_injected": pending_token.is_some(),
        "continuation_append": continuation_append,
        "session_execution_ordinal": lifecycle_transition.execution_ordinal,
        "cache_rows_before": cache_rows_before,
        "output_token_count": generated.len(),
        "requested_steps": request.requested_steps,
        "maximum_steps": request.maximum_steps,
        "cache_rows_after": cache_rows,
        "maximum_context_rows": context_capacity_rows,
        "tiled_context_candidate": context_capacity_rows > MAXIMUM_CANDIDATE_CONTEXT_ROWS,
        "prefill_produced_token_count": usize::from(!generated.is_empty()),
        "q1_executed_paths": SubmissionCounts::snapshot().since(path_start),
        "primary_kv_storage_dtype": kv_storage,
        "cross_request_kv_continuation": conversation_after.is_some(),
        "conversation_session": conversation_session,
        "work_unit_contract_sha256": hex_digest(&work_contract_sha256),
        "phase_a_catalog_sha256": hex_digest(&phase_a_catalog_sha256),
        "source_session": owner.source_session.receipt(),
        "body": token_body.receipt(),
        "token_io": token_io.receipt(),
        "warden": warden.as_json(&contract, generated.len()),
        "timing": {
            "clock": "host_monotonic_at_existing_sync_boundaries",
            "execution_accounted_us": execution_accounted_us,
            "prefill_submission_us": prefill_submission_us,
            "first_output_materialize_and_drain_us": first_output_materialize_and_drain_us,
            "decode_step_count": decode_step_elapsed_us.len(),
            "decode_step_sum_us": decode_step_sum_us,
            "decode_steps_per_second": if decode_step_sum_us == 0 { 0.0 } else {
                1_000_000.0 * decode_step_elapsed_us.len() as f64 / decode_step_sum_us as f64
            },
            "decode_step_min_us": decode_step_elapsed_us.iter().copied().min().unwrap_or(0),
            "decode_step_max_us": decode_step_elapsed_us.iter().copied().max().unwrap_or(0),
            "decode_step_elapsed_us": decode_step_elapsed_us,
            "prompt_prefill_device_profile": prompt_prefill_device_profile_receipt,
            "token_chain_device_profile": token_chain_device_profile_receipt,
            "token_body_stage_device_profile": token_body_stage_profile_receipt,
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
        "tensor_touch_trace": {
            "captured": capture_tensor_touch,
            "schema_version": if capture_tensor_touch { "lokai.tensor_touch_trace.v1" } else { "" },
            "counter_scope": if capture_tensor_touch { "session_cumulative" } else { "none" },
            "record_count": tensor_touch_trace_record_count,
            "byte_count": tensor_touch_trace.len(),
            "sha256": if capture_tensor_touch { hex_digest(&tensor_touch_trace_sha256) } else { String::new() },
            "transport": if capture_tensor_touch { "abi_result_binary_extension" } else { "none" },
            "native_binary_sidecar_enqueued": tensor_touch_trace_sidecar_enqueued,
            "native_counters": {
                "source_activations": owner.source_session.persistent_source_count(),
                "body_executions": body_execution_count,
                "prompt_embedding_publications": prompt_embedding_count,
                "continuation_embedding_launches": continuation_embedding_count,
                "output_head_executions": output_execution_count,
            },
        },
        "adapter_feature_trace": {
            "captured": feature_capture.is_some(),
            "schema_version": if feature_capture.is_some() { ADAPTER_FEATURE_TRACE_SCHEMA_V1 } else { "" },
            "record_count": adapter_feature_trace_record_count,
            "hidden_size": adapter_feature_rows.first().map_or(0, Vec::len),
            "byte_count": adapter_feature_trace.len(),
            "sha256": if feature_capture.is_some() { hex_digest(&adapter_feature_trace_sha256) } else { String::new() },
            "transport": if feature_capture.is_some() { "abi_result_binary_extension" } else { "none" },
            "scope": if feature_capture.is_some() { "private_training_only" } else { "none" },
            "teacher_forced": feature_capture.is_some(),
            "native_binary_sidecar_enqueued": adapter_feature_trace_sidecar_enqueued,
        },
        "logit_adapter_canary": logit_adapter_receipt,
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
        "native_prompt_embedding": true,
        "native_token_loop": true,
        "monolith_callback": false,
        "torch_used": false,
        "production_admission": false,
    });
    let receipt_object = receipt
        .as_object_mut()
        .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    receipt_object.insert(
        "per_work_phase_a_authority_reseal".into(),
        Value::Bool(per_work_phase_a_authority_reseal),
    );
    receipt_object.insert("activation_authority".into(), activation_authority_receipt);
    receipt_object.insert(
        "phase_a_work_authority".into(),
        phase_a_work_authority_receipt.unwrap_or(Value::Null),
    );
    receipt_object.insert("independent_owner_rearm".into(), independent_owner_rearm);
    Ok(BonsaiCudaExecution {
        output_token_ids: generated,
        receipt,
        topk_trace,
        topk_trace_record_count,
        topk_trace_sha256,
        tensor_touch_trace,
        tensor_touch_trace_record_count,
        tensor_touch_trace_sha256,
        adapter_feature_trace,
        adapter_feature_trace_record_count,
        adapter_feature_trace_sha256,
        cache_rows_after: cache_rows,
        pending_token: next_pending_token,
        lifecycle_transition,
    })
}

#[cfg(target_os = "linux")]
fn build_topk_trace(
    trace_width: u32,
    work_contract_sha256: [u8; 32],
    records: &[TopkTraceRecord],
) -> Result<Vec<u8>, String> {
    if records.is_empty() {
        return Ok(Vec::new());
    }
    if !matches!(trace_width, 1 | 2)
        || records.iter().any(|record| {
            record.indices.len() != trace_width as usize
                || record.values.len() != trace_width as usize
                || record.indices.first().copied() != Some(record.selected_token)
        })
    {
        return Err("qwen35_module_topk_trace_invalid".into());
    }
    let record_bytes = 16usize
        .checked_add(trace_width as usize * 8)
        .ok_or_else(|| "qwen35_module_topk_record_overflow".to_string())?;
    let payload_bytes = records
        .len()
        .checked_mul(record_bytes)
        .ok_or_else(|| "qwen35_module_topk_payload_overflow".to_string())?;
    let mut trace = Vec::with_capacity(64 + payload_bytes);
    trace.extend_from_slice(b"LKTOPK1\0");
    trace.extend_from_slice(&1u32.to_le_bytes());
    trace.extend_from_slice(&trace_width.to_le_bytes());
    trace.extend_from_slice(&(records.len() as u64).to_le_bytes());
    trace.extend_from_slice(&work_contract_sha256);
    trace.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    for (step, record) in records.iter().enumerate() {
        trace.extend_from_slice(&(step as u32).to_le_bytes());
        trace.extend_from_slice(&record.selected_token.to_le_bytes());
        trace.extend_from_slice(&record.nonfinite_count.to_le_bytes());
        for (index, value) in record.indices.iter().zip(&record.values) {
            trace.extend_from_slice(&index.to_le_bytes());
            trace.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(trace)
}

#[cfg(any(target_os = "linux", test))]
fn build_adapter_feature_trace(
    work_contract_sha256: [u8; 32],
    rows: &[Vec<f32>],
) -> Result<Vec<u8>, String> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let hidden_size = rows[0].len();
    if hidden_size == 0
        || hidden_size > u32::MAX as usize
        || rows
            .iter()
            .any(|row| row.len() != hidden_size || row.iter().any(|value| !value.is_finite()))
    {
        return Err("qwen35_module_adapter_feature_rows_invalid".into());
    }
    let row_bytes = hidden_size
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|bytes| bytes.checked_add(8))
        .ok_or_else(|| "qwen35_module_adapter_feature_row_overflow".to_string())?;
    let payload_bytes = rows
        .len()
        .checked_mul(row_bytes)
        .ok_or_else(|| "qwen35_module_adapter_feature_payload_overflow".to_string())?;
    let mut trace = Vec::with_capacity(
        64usize
            .checked_add(payload_bytes)
            .ok_or_else(|| "qwen35_module_adapter_feature_trace_overflow".to_string())?,
    );
    trace.extend_from_slice(b"LKHIDN1\0");
    trace.extend_from_slice(&1u32.to_le_bytes());
    trace.extend_from_slice(&(hidden_size as u32).to_le_bytes());
    trace.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    trace.extend_from_slice(&work_contract_sha256);
    trace.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    for (step, row) in rows.iter().enumerate() {
        let step = u32::try_from(step)
            .map_err(|_| "qwen35_module_adapter_feature_step_overflow".to_string())?;
        trace.extend_from_slice(&step.to_le_bytes());
        trace.extend_from_slice(&0u32.to_le_bytes());
        for value in row {
            trace.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(trace)
}

#[cfg(target_os = "linux")]
fn completion_contract(
    work_contract: &[u8],
    maximum_steps: usize,
    vocab_size: usize,
) -> Result<Qwen35AdaptiveCompletionContract, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen35_module_work_contract_parse:{error}"))?;
    let candidate = if root.get("schema_version").and_then(Value::as_str)
        == Some("lokai.qwen35_adaptive_completion.v1")
    {
        &root
    } else {
        root.get("adaptive_completion")
            .or_else(|| root.get("warden"))
            .ok_or_else(|| "qwen35_module_completion_contract_missing".to_string())?
    };
    Qwen35AdaptiveCompletionContract::from_json(
        &serde_json::to_string(candidate).map_err(|error| error.to_string())?,
        maximum_steps,
        vocab_size,
    )
}

#[cfg(target_os = "linux")]
fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

unsafe extern "C" fn release_result(
    session: LokaiSessionHandleV1,
    result: *mut LokaiExecutionResultV1,
) {
    if !session.is_null() {
        unsafe {
            (*session.cast::<BonsaiRuntimeSession>()).active_result = None;
        }
    }
    if !result.is_null() {
        unsafe {
            *result = LokaiExecutionResultV1::empty();
        }
    }
}

unsafe extern "C" fn destroy_session(session: LokaiSessionHandleV1) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session.cast::<BonsaiRuntimeSession>()) });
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
    let state = unsafe { &*session.cast::<BonsaiRuntimeSession>() };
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
    use lokai_runtime_core::{MlfPayloadSlice, MlfSourceCatalog, MlfSourceSpec};
    use serde_json::json;
    use std::fs;
    #[cfg(target_os = "linux")]
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn bytes(value: &[u8]) -> LokaiBytesV1 {
        LokaiBytesV1 {
            ptr: value.as_ptr(),
            len: value.len() as u64,
        }
    }

    fn hex_digest(value: &[u8; 32]) -> String {
        value.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn work_session_contract_requires_exact_ordered_shape() {
        let independent = serde_json::to_vec(&json!({
            "harness_session": {"enabled": false, "mode": "disabled"}
        }))
        .unwrap();
        assert_eq!(
            work_session_contract(&independent).unwrap(),
            WorkSessionContract::Independent
        );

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
        assert!(!same_response_parent_continuation(&append).unwrap());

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

        let invalid_same_response_start = serde_json::to_vec(&json!({
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "session_1234",
                "iteration": 1,
                "mode": "start",
                "reset": true,
                "continuation_scope": "same_response_parent",
            }
        }))
        .unwrap();
        assert!(same_response_parent_continuation(&invalid_same_response_start).is_err());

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
    fn independent_owner_rearm_bridges_child_work_into_fresh_parent_start() {
        let mut independent = Qwen35SessionLifecycle::new();
        let prepared = independent
            .prepare(&WorkSessionContract::Independent)
            .unwrap();
        independent.commit(&prepared, 3, 42).unwrap();
        assert!(
            independent_owner_rearm_required(&independent, &WorkSessionContract::Independent,)
                .unwrap()
        );
        assert!(independent_owner_rearm_required(
            &independent,
            &WorkSessionContract::Start {
                session_id: "parent_session".into(),
                iteration: 1,
            },
        )
        .unwrap());

        let mut conversation = Qwen35SessionLifecycle::new();
        let prepared = conversation
            .prepare(&WorkSessionContract::Start {
                session_id: "parent_session".into(),
                iteration: 1,
            })
            .unwrap();
        conversation.commit(&prepared, 3, 42).unwrap();
        assert!(
            independent_owner_rearm_required(&conversation, &WorkSessionContract::Independent,)
                .unwrap()
        );
        assert!(independent_owner_rearm_required(
            &conversation,
            &WorkSessionContract::Start {
                session_id: "other_session".into(),
                iteration: 1,
            },
        )
        .unwrap());
        assert!(!independent_owner_rearm_required(
            &conversation,
            &WorkSessionContract::Start {
                session_id: "parent_session".into(),
                iteration: 1,
            },
        )
        .unwrap());
        assert!(!independent_owner_rearm_required(
            &conversation,
            &WorkSessionContract::Append {
                session_id: "parent_session".into(),
                iteration: 2,
            },
        )
        .unwrap());
        assert!(independent_owner_rearm_required(
            &conversation,
            &WorkSessionContract::Rotate {
                session_id: "parent_session".into(),
                prior_iteration: 1,
            },
        )
        .unwrap());
    }

    #[test]
    fn work_session_transition_rejects_replay_cross_session_and_dirty_independent_work() {
        let start = WorkSessionContract::Start {
            session_id: "session_1234".into(),
            iteration: 1,
        };
        let (append, active) = validate_session_transition(0, 0, false, None, &start).unwrap();
        assert!(!append);
        let active = active.unwrap();

        let second = WorkSessionContract::Append {
            session_id: "session_1234".into(),
            iteration: 2,
        };
        let (append, next) =
            validate_session_transition(1, 300, true, Some(&active), &second).unwrap();
        assert!(append);
        assert_eq!(next.unwrap().iteration, 2);

        assert!(validate_session_transition(1, 300, true, Some(&active), &start).is_err());
        assert!(validate_session_transition(
            1,
            300,
            true,
            Some(&active),
            &WorkSessionContract::Append {
                session_id: "other_session".into(),
                iteration: 2,
            },
        )
        .is_err());
        assert!(validate_session_transition(
            1,
            300,
            true,
            Some(&active),
            &WorkSessionContract::Append {
                session_id: "session_1234".into(),
                iteration: 3,
            },
        )
        .is_err());
        assert!(validate_session_transition(
            1,
            300,
            true,
            Some(&active),
            &WorkSessionContract::Independent,
        )
        .is_err());
    }

    #[cfg(target_os = "linux")]
    fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exponent = ((bits >> 10) & 0x1f) as u32;
        let mantissa = (bits & 0x03ff) as u32;
        let value = match exponent {
            0 => {
                if mantissa == 0 {
                    0
                } else {
                    let mut normalized = mantissa;
                    let mut shift = 0u32;
                    while normalized & 0x0400 == 0 {
                        normalized <<= 1;
                        shift += 1;
                    }
                    normalized &= 0x03ff;
                    ((127 - 15 - shift) << 23) | (normalized << 13)
                }
            }
            0x1f => 0x7f80_0000 | (mantissa << 13),
            _ => ((exponent + (127 - 15)) << 23) | (mantissa << 13),
        };
        f32::from_bits((sign << 31) | value)
    }

    #[cfg(target_os = "linux")]
    fn decode_q1_embedding_row(
        coordinate: &lokai_runtime_core::MlfTensorCoordinate,
        token_id: u32,
        hidden_size: usize,
    ) -> Vec<f32> {
        assert_eq!(hidden_size % 128, 0);
        let row_bytes = hidden_size / 128 * 18;
        let row_offset = coordinate
            .source_offset
            .checked_add(u64::from(token_id) * row_bytes as u64)
            .expect("embedding row offset");
        assert!(row_offset + row_bytes as u64 <= coordinate.source_end);
        let mut file = fs::File::open(&coordinate.path).unwrap();
        file.seek(SeekFrom::Start(row_offset)).unwrap();
        let mut packed = vec![0u8; row_bytes];
        file.read_exact(&mut packed).unwrap();
        let mut decoded = Vec::with_capacity(hidden_size);
        for block in packed.chunks_exact(18) {
            let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            for index in 0..128 {
                let bit = (block[2 + index / 8] >> (index % 8)) & 1;
                decoded.push(if bit == 0 { -scale } else { scale });
            }
        }
        decoded
    }

    #[cfg(target_os = "linux")]
    fn deterministic_f32(rows: usize, cols: usize, mut state: u64) -> Vec<f32> {
        let mut output = Vec::with_capacity(rows.saturating_mul(cols));
        if state == 0 {
            state = 0x9E37_79B9_7F4A_7C15;
        }
        for index in 0..rows.saturating_mul(cols) {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407)
                .wrapping_add(index as u64);
            let unit = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            output.push((unit - 0.5) * 0.25);
        }
        output
    }

    #[cfg(target_os = "linux")]
    fn f32_stats(values: &[f32]) -> serde_json::Value {
        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        let mut maximum_abs = 0.0f32;
        let mut sum = 0.0f64;
        let mut square_sum = 0.0f64;
        let mut nonfinite_count = 0usize;
        for value in values {
            for byte in value.to_le_bytes() {
                fnv ^= u64::from(byte);
                fnv = fnv.wrapping_mul(0x100_0000_01b3);
            }
            if !value.is_finite() {
                nonfinite_count += 1;
                continue;
            }
            maximum_abs = maximum_abs.max(value.abs());
            sum += f64::from(*value);
            square_sum += f64::from(*value) * f64::from(*value);
        }
        json!({
            "f32_le_fnv1a64": format!("{fnv:016x}"),
            "max_abs": maximum_abs,
            "mean": sum / values.len() as f64,
            "rms": (square_sum / values.len() as f64).sqrt(),
            "nonfinite_count": nonfinite_count,
        })
    }

    #[cfg(target_os = "linux")]
    fn read_real_pack_f32_binding(
        root: &Path,
        binding: &lokai_model_qwen36::DenseTensorBinding,
    ) -> Vec<f32> {
        let source = MlfSourceSpec {
            plan_slot: binding.plan_slot,
            relative_path: binding.mlf_relative_path.clone(),
            expected_tensor_name: binding.name.clone(),
            source_artifact_sha256: Sha256::digest(binding.mlf_relative_path.as_bytes()).into(),
            payload_slice: None,
        };
        let catalog = MlfSourceCatalog::open(root, [0x51; 32], [source]).unwrap();
        let coordinate = catalog.resolve(binding.plan_slot).unwrap();
        let mut file = fs::File::open(&coordinate.path).unwrap();
        file.seek(SeekFrom::Start(coordinate.source_offset))
            .unwrap();
        let byte_count = usize::try_from(coordinate.source_end - coordinate.source_offset).unwrap();
        assert_eq!(byte_count % size_of::<f32>(), 0);
        let mut bytes = vec![0u8; byte_count];
        file.read_exact(&mut bytes).unwrap();
        bytes
            .chunks_exact(size_of::<f32>())
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    #[cfg(target_os = "linux")]
    fn causal_conv_silu_for_layout(
        projected_qkv: &[f32],
        rows: usize,
        channels: usize,
        conv: &[f32],
        kernel_major: bool,
    ) -> Vec<f32> {
        const KERNEL: usize = 4;
        assert_eq!(projected_qkv.len(), rows * channels);
        assert_eq!(conv.len(), channels * KERNEL);
        let mut output = vec![0.0f32; projected_qkv.len()];
        for row in 0..rows {
            for channel in 0..channels {
                let mut sum = 0.0f32;
                for kernel in 0..KERNEL {
                    let source_row = row as isize + kernel as isize - (KERNEL as isize - 1);
                    if source_row < 0 {
                        continue;
                    }
                    let weight = if kernel_major {
                        conv[kernel * channels + channel]
                    } else {
                        conv[channel * KERNEL + kernel]
                    };
                    sum += projected_qkv[source_row as usize * channels + channel] * weight;
                }
                output[row * channels + channel] = sum / (1.0 + (-sum).exp());
            }
        }
        output
    }

    fn write_mlf(path: &Path, name: &str, payload: &[u8]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MLF1");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.push(1);
        bytes.push(0);
        bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(payload);
        fs::write(path, bytes).unwrap();
    }

    fn activation_fixture() -> (std::path::PathBuf, Vec<u8>, Vec<u8>, [u8; 32]) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("lokai-module-activation-{nonce}"));
        fs::create_dir_all(&root).unwrap();
        write_mlf(&root.join("tensor.mlf"), "tensor", &[1, 2, 3, 4]);
        let manifest = [3; 32];
        let source = MlfSourceSpec {
            plan_slot: 1,
            relative_path: "tensor.mlf".into(),
            expected_tensor_name: "tensor".into(),
            source_artifact_sha256: [4; 32],
            payload_slice: Some(MlfPayloadSlice {
                offset_bytes: 0,
                length_bytes: 4,
            }),
        };
        let catalog = MlfSourceCatalog::open(&root, manifest, [source.clone()]).unwrap();
        let payload = serde_json::to_vec(&json!({
            "schema_version": lokai_model_qwen36_core::QWEN35_RUNTIME_PAYLOAD_SCHEMA_V1,
            "model_id": BONSAI_MODEL_ID,
            "backend_id": CUDA_BACKEND_ID,
            "qtype": "Q1_0",
            "pack_root": root,
            "admitted_manifest_sha256": hex_digest(&manifest),
            "catalog_sha256": hex_digest(&catalog.catalog_sha256()),
            "model_config_sha256": hex_digest(&[5; 32]),
            "tensor_map_sha256": hex_digest(&[6; 32]),
            "tokenizer_sha256": hex_digest(&[7; 32]),
            "role_plan_sha256": hex_digest(&[8; 32]),
            "kernel_module_sha256": hex_digest(&[9; 32]),
            "source_pipeline": {
                "maximum_islands": 64,
                "maximum_demands": 1024,
                "maximum_stage_bytes": 1073741824u64,
                "maximum_live_stages": 2,
                "source_readers": 4,
                "byte_balanced_readers": true,
                "automatic_read_ahead": false,
            },
            "sources": [source],
        }))
        .unwrap();
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": lokai_model_qwen36_core::QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": BONSAI_MODEL_ID,
            "backend_id": CUDA_BACKEND_ID,
            "runtime_path_id": RUNTIME_PATH_ID,
            "runtime_payload_sha256": hex_digest(&payload_sha256),
            "route_binding_sha256": "11".repeat(32),
            "hardware_snapshot_sha256": "22".repeat(32),
            "runtime_path_admission_sha256": "33".repeat(32),
        }))
        .unwrap();
        let phase_hash: [u8; 32] = Sha256::digest(&phase_a).into();
        (root, payload, phase_a, phase_hash)
    }

    #[cfg(target_os = "linux")]
    include!("dispatch_preview.rs");

    #[cfg(target_os = "linux")]
    fn real_pack_activation_fixture(root: &Path) -> (Vec<u8>, Vec<u8>, [u8; 32], usize) {
        pack_activation_with_rows(root, 2048)
    }

    #[cfg(target_os = "linux")]
    fn pack_activation_with_rows(root: &Path, rows: u64) -> (Vec<u8>, Vec<u8>, [u8; 32], usize) {
        pack_activation_with_layout(root, rows, "bf16")
    }

    #[cfg(target_os = "linux")]
    fn pack_activation_with_layout(
        root: &Path, rows: u64, storage: &str,
    ) -> (Vec<u8>, Vec<u8>, [u8; 32], usize) {
        let config_raw = fs::read(root.join("model_config.json")).unwrap();
        let tensor_map_raw = fs::read(root.join("tensor_map.json")).unwrap();
        let tokenizer_raw = fs::read(root.join("tokenizer.json")).unwrap();
        let config: serde_json::Value = serde_json::from_slice(&config_raw).unwrap();
        let tensor_map: serde_json::Value = serde_json::from_slice(&tensor_map_raw).unwrap();
        let role_plan =
            lokai_model_qwen36::DenseTensorRolePlan::bind_json(&config, &tensor_map, 64).unwrap();
        let mut bindings = Vec::with_capacity(role_plan.role_count());
        bindings.push(&role_plan.embedding);
        for block in &role_plan.blocks {
            bindings.extend(block.bindings());
        }
        bindings.push(&role_plan.final_norm);
        bindings.push(&role_plan.output_head);
        let sources = bindings
            .iter()
            .map(|binding| {
                let source_artifact_sha256: [u8; 32] =
                    Sha256::digest(binding.mlf_relative_path.as_bytes()).into();
                MlfSourceSpec {
                    plan_slot: binding.plan_slot,
                    relative_path: binding.mlf_relative_path.clone(),
                    expected_tensor_name: binding.name.clone(),
                    source_artifact_sha256,
                    payload_slice: None,
                }
            })
            .collect::<Vec<_>>();
        let manifest: [u8; 32] =
            Sha256::digest([config_raw.as_slice(), tensor_map_raw.as_slice()].concat()).into();
        let catalog = MlfSourceCatalog::open(root, manifest, sources.clone()).unwrap();
        let mut spec = json!({
            "schema_version": lokai_model_qwen36::QWEN35_RUNTIME_PAYLOAD_SCHEMA_V1,
            "model_id": BONSAI_MODEL_ID,
            "backend_id": CUDA_BACKEND_ID,
            "qtype": "Q1_0",
            "pack_root": root,
            "admitted_manifest_sha256": hex_digest(&manifest),
            "catalog_sha256": hex_digest(&catalog.catalog_sha256()),
            "model_config_sha256": hex_digest(&Sha256::digest(&config_raw).into()),
            "tensor_map_sha256": hex_digest(&Sha256::digest(&tensor_map_raw).into()),
            "tokenizer_sha256": hex_digest(&Sha256::digest(&tokenizer_raw).into()),
            "role_plan_sha256": hex_digest(&role_plan.fingerprint_sha256),
            "kernel_module_sha256": hex_digest(&[9; 32]),
            "model_config_relative_path": "model_config.json",
            "tensor_map_relative_path": "tensor_map.json",
            "role_plan_block_count": 64,
            "q1_runtime": {
                "cache_capacity_rows": rows,
                "output_projection_threads": 1024,
                "rope_theta": 10_000_000.0,
                "top_k": 2,
                "rms_epsilon": 1.0e-6,
            },
            "source_pipeline": {
                "maximum_islands": 64,
                "maximum_demands": 1024,
                "maximum_stage_bytes": 1073741824u64,
                "maximum_live_stages": 2,
                "source_readers": 8,
                "byte_balanced_readers": true,
                "automatic_read_ahead": true,
            },
            "sources": sources,
        });
        if rows > 8192 {
            spec["tiled_context_candidate"] = json!(true);
            spec["context_capacity_rows"] = json!(rows);
            spec["tiled_context_kv_dtype"] = json!(storage);
        }
        let payload = serde_json::to_vec(&spec).unwrap();
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        let phase_a = serde_json::to_vec(&json!({
            "schema_version": lokai_model_qwen36::QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
            "model_id": BONSAI_MODEL_ID,
            "backend_id": CUDA_BACKEND_ID,
            "runtime_path_id": RUNTIME_PATH_ID,
            "runtime_payload_sha256": hex_digest(&payload_sha256),
            "route_binding_sha256": "11".repeat(32),
            "hardware_snapshot_sha256": "22".repeat(32),
            "runtime_path_admission_sha256": "33".repeat(32),
        }))
        .unwrap();
        let phase_hash: [u8; 32] = Sha256::digest(&phase_a).into();
        (payload, phase_a, phase_hash, catalog.len())
    }

    #[test]
    fn runtime_contract_reports_physical_source_ownership_without_overclaiming_execution() {
        let module = unsafe { &*lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1) };
        assert!(module.is_well_formed());
        assert_eq!(
            module.module_kind_flags & LOKAI_MODULE_KIND_MODEL_EXECUTOR,
            LOKAI_MODULE_KIND_MODEL_EXECUTOR
        );
        assert_eq!(
            module.module_kind_flags & LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP,
            LOKAI_MODULE_CAP_MLF_SOURCE_OWNERSHIP
        );
        assert_eq!(
            module.module_kind_flags & LOKAI_MODULE_CAP_TOPK_TRACE,
            LOKAI_MODULE_CAP_TOPK_TRACE
        );
        assert_eq!(
            module.module_kind_flags & LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE,
            LOKAI_MODULE_CAP_TENSOR_TOUCH_TRACE
        );
        assert!(!module.claims_full_glass_box_capabilities());
        assert_ne!(module.module_build_sha256, [0; 32]);
        let manifest: serde_json::Value = serde_json::from_slice(RUNTIME_MODULE_MANIFEST).unwrap();
        let candidate = &manifest["tiled_context_candidate"];
        assert_eq!(candidate["maximum_context_rows"], 65_536);
        assert_eq!(candidate["production_admission"], false);
        #[cfg(target_os = "linux")]
        {
            use lokai_backend_cuda::q1_full_block_contract::*;
            assert_eq!(candidate["maximum_context_rows"], Q1_FULL_BLOCK_MAX_F32_TILED_ROWS);
            assert_eq!(candidate["bf16_maximum_context_rows"], Q1_FULL_BLOCK_MAX_TILED_ROWS);
            assert_eq!(candidate["kv_bytes_per_row"], 16 * 2 * Q1_FULL_BLOCK_KV_SIZE * 4);
            assert_eq!(candidate["bf16_kv_bytes_per_row"], 16 * 2 * Q1_FULL_BLOCK_KV_SIZE * 2);
        }
        assert_eq!(manifest["readiness"], "native_session_execution_candidate");
        assert_eq!(manifest["ownership"]["packed_device_source_stages"], true);
        assert_eq!(manifest["ownership"]["native_token_body_assembly"], true);
        assert_eq!(manifest["ownership"]["chunked_prompt_prefill"], true);
        assert_eq!(manifest["ownership"]["native_token_loop"], true);
        assert_eq!(manifest["ownership"]["native_warden_execution"], true);
        assert_eq!(
            manifest["ownership"]["same_response_parent_continuation"],
            true
        );
        assert_eq!(manifest["ownership"]["persistent_activation_owner"], true);
        assert_eq!(manifest["ownership"]["reusable_sequential_owner"], true);
        assert_eq!(
            manifest["ownership"]["per_work_phase_a_authority_reseal"],
            true
        );
        assert_eq!(manifest["ownership"]["independent_work_state_rearm"], true);
        assert_eq!(manifest["ownership"]["topk_trace"], true);
        assert_eq!(manifest["trace"]["topk"]["single_sync_checkpoint"], true);
        assert_eq!(manifest["ownership"]["tensor_touch_trace"], true);
        assert_eq!(manifest["ownership"]["adapter_feature_trace"], true);
        assert_eq!(
            manifest["ownership"]["logit_adapter_canary_application"],
            true
        );
        assert_eq!(
            manifest["trace"]["adapter_feature"]["schema"],
            ADAPTER_FEATURE_TRACE_SCHEMA_V1
        );
        assert_eq!(
            manifest["trace"]["adapter_feature"]["scope"],
            "private_training_only"
        );
        assert_eq!(
            manifest["execution_limits"]["maximum_context_rows"],
            MAXIMUM_CANDIDATE_CONTEXT_ROWS
        );
        assert_eq!(
            manifest["execution_limits"]["maximum_prompt_rows"],
            MAXIMUM_PROMPT_ROWS
        );
        assert_eq!(MAXIMUM_PROMPT_ROWS + 1, MAXIMUM_CANDIDATE_CONTEXT_ROWS);
        assert!(MAXIMUM_PROMPT_ROWS > lokai_model_qwen36_core::QWEN35_Q1_PREFILL_MAX_ROWS as u32);
        assert_eq!(
            manifest["execution_limits"]["maximum_steps"],
            MAXIMUM_GENERATION_STEPS
        );
        assert_eq!(MAXIMUM_GENERATION_STEPS, MAXIMUM_CANDIDATE_CONTEXT_ROWS);
        assert_eq!(
            manifest["execution_limits"]["mission_completion_hard_cap"],
            false
        );
        assert_eq!(
            manifest["trace"]["tensor_touch"]["native_counter_bound"],
            true
        );
        assert_eq!(manifest["ownership"]["result_commit"], true);
        assert_eq!(
            manifest["execution_assurance"]["single_work_unit_per_activated_owner"],
            false
        );
        assert_eq!(
            manifest["execution_assurance"]["sequential_work_units_require_result_release"],
            true
        );
        assert_eq!(manifest["execution_assurance"]["monolith_callback"], false);
    }

    fn write_f32_matrix_mlf(
        path: &Path,
        name: &str,
        shape: [usize; 2],
        values: &[f32],
    ) -> [u8; 32] {
        assert_eq!(values.len(), shape[0] * shape[1]);
        let payload = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MLF1");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.push(2);
        bytes.push(0);
        bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&(shape[0] as u64).to_le_bytes());
        bytes.extend_from_slice(&(shape[1] as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&payload);
        // MLF v1 carries one eight-byte payload-checksum footer. The canary's
        // whole-file SHA256 binding authenticates this fixture and its footer.
        bytes.extend_from_slice(&0u64.to_le_bytes());
        fs::write(path, &bytes).unwrap();
        Sha256::digest(&bytes).into()
    }

    fn logit_adapter_fixture() -> (std::path::PathBuf, Vec<u8>) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai-logit-adapter-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let a_path = root.join("adapter_a.mlf");
        let b_path = root.join("adapter_b.mlf");
        let a_sha256 = write_f32_matrix_mlf(
            &a_path,
            "logit_adapter_a.weight",
            [3, 2],
            &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        );
        let b_sha256 = write_f32_matrix_mlf(
            &b_path,
            "logit_adapter_b.weight",
            [2, 3],
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let contract = serde_json::to_vec(&json!({
            "logit_adapter_canary": {
                "schema_version": LOGIT_ADAPTER_CANARY_SCHEMA_V1,
                "enabled": true,
                "adapter_id": "teacher_qwen36_to_bonsai_fixture",
                "a_path": a_path.to_string_lossy(),
                "a_sha256": hex_digest(&a_sha256),
                "b_path": b_path.to_string_lossy(),
                "b_sha256": hex_digest(&b_sha256),
                "hidden_size": 3,
                "rank": 2,
                "scale": 0.5,
            }
        }))
        .unwrap();
        (root, contract)
    }

    #[test]
    fn logit_adapter_canary_loads_hash_bound_mlf_and_applies_exact_math() {
        let (root, contract) = logit_adapter_fixture();
        let adapter = logit_adapter_canary(&contract, 3).unwrap().unwrap();
        assert_eq!(adapter.hidden, 3);
        assert_eq!(adapter.rank, 2);
        assert_ne!(adapter.identity_sha256, [0; 32]);
        let mut hidden = vec![1.0, 2.0, 3.0];
        adapter.apply(&mut hidden).unwrap();
        assert_eq!(hidden, vec![1.5, 3.0, 4.5]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn logit_adapter_canary_rejects_unbound_or_extended_contracts() {
        let (root, contract) = logit_adapter_fixture();
        let mut wrong_hash: Value = serde_json::from_slice(&contract).unwrap();
        wrong_hash["logit_adapter_canary"]["a_sha256"] = Value::String("00".repeat(32));
        assert!(
            logit_adapter_canary(&serde_json::to_vec(&wrong_hash).unwrap(), 3)
                .unwrap_err()
                .contains("hash_mismatch")
        );

        let mut extended: Value = serde_json::from_slice(&contract).unwrap();
        extended["logit_adapter_canary"]["fallback_to_monolith"] = Value::Bool(true);
        assert!(
            logit_adapter_canary(&serde_json::to_vec(&extended).unwrap(), 3)
                .unwrap_err()
                .contains("unexpected_field")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn logit_adapter_mlf_loader_rejects_wrong_shape_and_nonfinite_values() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai-logit-adapter-malformed-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let wrong_shape = root.join("wrong_shape.mlf");
        let wrong_shape_sha =
            write_f32_matrix_mlf(&wrong_shape, "logit_adapter_a.weight", [2, 3], &[1.0; 6]);
        assert!(load_logit_adapter_tensor(
            &wrong_shape,
            wrong_shape_sha,
            "logit_adapter_a.weight",
            [3, 2],
        )
        .unwrap_err()
        .contains("mlf_contract"));

        let nonfinite = root.join("nonfinite.mlf");
        let nonfinite_sha = write_f32_matrix_mlf(
            &nonfinite,
            "logit_adapter_a.weight",
            [3, 2],
            &[1.0, 2.0, f32::NAN, 4.0, 5.0, 6.0],
        );
        assert!(load_logit_adapter_tensor(
            &nonfinite,
            nonfinite_sha,
            "logit_adapter_a.weight",
            [3, 2],
        )
        .unwrap_err()
        .contains("weight_nonfinite"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn output_topk_indices_reject_negative_tokens_at_any_position() {
        assert_eq!(checked_output_topk_indices(&[7, 11]).unwrap(), vec![7, 11]);
        assert!(checked_output_topk_indices(&[7, -1])
            .unwrap_err()
            .contains("1:-1"));
    }

    #[test]
    fn adapter_feature_contract_is_exact_and_bounded() {
        let contract = serde_json::to_vec(&json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": false,
            "adapter_feature_capture": {
                "schema_version": ADAPTER_FEATURE_CAPTURE_SCHEMA_V1,
                "enabled": true,
                "teacher_forced_completion_ids": [7, 11],
            }
        }))
        .unwrap();
        assert_eq!(
            adapter_feature_capture(&contract, 2, 32).unwrap(),
            Some(AdapterFeatureCapture {
                teacher_forced_completion_ids: vec![7, 11],
            })
        );

        let wrong_length = serde_json::to_vec(&json!({
            "adapter_feature_capture": {
                "schema_version": ADAPTER_FEATURE_CAPTURE_SCHEMA_V1,
                "enabled": true,
                "teacher_forced_completion_ids": [7],
            }
        }))
        .unwrap();
        assert!(adapter_feature_capture(&wrong_length, 2, 32)
            .unwrap_err()
            .contains("step_count"));

        let out_of_bounds = serde_json::to_vec(&json!({
            "adapter_feature_capture": {
                "schema_version": ADAPTER_FEATURE_CAPTURE_SCHEMA_V1,
                "enabled": true,
                "teacher_forced_completion_ids": [7, 32],
            }
        }))
        .unwrap();
        assert!(adapter_feature_capture(&out_of_bounds, 2, 32)
            .unwrap_err()
            .contains("token_invalid"));

        let unexpected = serde_json::to_vec(&json!({
            "adapter_feature_capture": {
                "schema_version": ADAPTER_FEATURE_CAPTURE_SCHEMA_V1,
                "enabled": true,
                "teacher_forced_completion_ids": [7, 11],
                "fallback": true,
            }
        }))
        .unwrap();
        assert!(adapter_feature_capture(&unexpected, 2, 32)
            .unwrap_err()
            .contains("unexpected_field"));
    }

    #[test]
    fn adapter_feature_trace_is_hash_bound_and_row_addressable() {
        let work_hash = [0x5au8; 32];
        let rows = vec![vec![1.5, -2.25, 0.0], vec![4.0, 5.5, -6.75]];
        let trace = build_adapter_feature_trace(work_hash, &rows).unwrap();
        assert_eq!(&trace[..8], b"LKHIDN1\0");
        assert_eq!(u32::from_le_bytes(trace[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(trace[12..16].try_into().unwrap()), 3);
        assert_eq!(u64::from_le_bytes(trace[16..24].try_into().unwrap()), 2);
        assert_eq!(&trace[24..56], &work_hash);
        assert_eq!(u64::from_le_bytes(trace[56..64].try_into().unwrap()), 40);
        assert_eq!(u32::from_le_bytes(trace[64..68].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(trace[68..72].try_into().unwrap()), 0);
        assert_eq!(f32::from_le_bytes(trace[72..76].try_into().unwrap()), 1.5);
        assert_eq!(u32::from_le_bytes(trace[84..88].try_into().unwrap()), 1);
        assert_eq!(f32::from_le_bytes(trace[92..96].try_into().unwrap()), 4.0);
        assert_eq!(trace.len(), 104);

        let payload_sha256: [u8; 32] = Sha256::digest(&trace).into();
        let descriptor = LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE,
            record_count: rows.len() as u64,
            payload: bytes(&trace),
            payload_sha256,
            reserved: [0; 4],
        };
        assert!(descriptor.is_well_formed());
    }

    #[test]
    fn adapter_feature_trace_rejects_malformed_hidden_rows() {
        assert_eq!(
            build_adapter_feature_trace([1; 32], &[]).unwrap(),
            Vec::<u8>::new()
        );
        assert!(build_adapter_feature_trace([1; 32], &[Vec::new()]).is_err());
        assert!(build_adapter_feature_trace([1; 32], &[vec![1.0], vec![1.0, 2.0]]).is_err());
        assert!(build_adapter_feature_trace([1; 32], &[vec![f32::NAN]]).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn per_work_phase_a_authority_binds_activation_and_rejects_replay() {
        let payload = b"runtime-payload";
        let payload_sha256: [u8; 32] = Sha256::digest(payload).into();
        let phase_a = serde_json::to_vec(&json!({
            "model_id": BONSAI_MODEL_ID,
            "backend_id": CUDA_BACKEND_ID,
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
                "model_id": BONSAI_MODEL_ID,
                "backend_id": CUDA_BACKEND_ID,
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

    #[test]
    fn wrong_abi_and_empty_session_fail_closed() {
        assert!(lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1 + 1).is_null());
        let mut handle = 1usize as LokaiSessionHandleV1;
        assert_eq!(
            unsafe { create_session(ptr::null(), &mut handle) },
            LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT
        );
        assert!(handle as usize == 1);
    }

    #[test]
    fn session_rejects_unimplemented_decode_policy_bits() {
        let (_root, payload, phase_a, phase_hash) = activation_fixture();
        let request_id = b"unsupported-policy";
        let model_id = BONSAI_MODEL_ID.as_bytes();
        let backend_id = CUDA_BACKEND_ID.as_bytes();
        let open = LokaiSessionOpenV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
            request_id: bytes(request_id),
            model_id: bytes(model_id),
            backend_id: bytes(backend_id),
            runtime_payload_handle: bytes(&payload),
            sealed_phase_a_contract: bytes(&phase_a),
            sealed_phase_a_contract_sha256: phase_hash,
            phase_a_epoch: 11,
            module_policy_flags: 1 << 17,
            reserved: [0; 8],
        };
        let mut handle = ptr::null_mut();
        assert_eq!(
            unsafe { create_session(&open, &mut handle) },
            LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED
        );
        assert!(handle.is_null());
    }

    #[test]
    fn whole_session_abi_owns_activation_and_cancellation_without_monolith_fallback() {
        let (root, payload, phase_a, phase_hash) = activation_fixture();
        let request_id = b"request-1";
        let model_id = BONSAI_MODEL_ID.as_bytes();
        let backend_id = CUDA_BACKEND_ID.as_bytes();
        let open = LokaiSessionOpenV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
            request_id: bytes(request_id),
            model_id: bytes(model_id),
            backend_id: bytes(backend_id),
            runtime_payload_handle: bytes(&payload),
            sealed_phase_a_contract: bytes(&phase_a),
            sealed_phase_a_contract_sha256: phase_hash,
            phase_a_epoch: 11,
            module_policy_flags: 0,
            reserved: [0; 8],
        };
        let mut handle = ptr::null_mut();
        assert_eq!(
            unsafe { create_session(&open, &mut handle) },
            LOKAI_RUNTIME_STATUS_OK
        );
        assert!(!handle.is_null());
        let state = unsafe { &*handle.cast::<BonsaiRuntimeSession>() };
        assert_eq!(state.decode_execution_policy_flags, 0);
        assert_eq!(state.owner.activation().catalog().len(), 1);
        assert_eq!(
            state.owner.activation().activation_receipt()["phase_a_epoch"],
            11
        );

        let token_ids = [1u32];
        let row_offsets = [0u64];
        let work_contract = serde_json::to_vec(&json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": false,
            "min_decode_steps": 1,
            "initial_decode_steps": 1,
            "continuation_enabled": false,
            "stop_token_ids": [],
        }))
        .unwrap();
        let work_hash: [u8; 32] = Sha256::digest(&work_contract).into();
        let execute = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: token_ids.as_ptr(),
                token_count: token_ids.len() as u64,
                row_offsets: row_offsets.as_ptr(),
                row_count: 1,
                reserved: 0,
            },
            requested_steps: 1,
            maximum_steps: 8,
            topk_trace_width: 2,
            reserved_u32: 0,
            execution_flags: 0,
            work_unit_contract: bytes(&work_contract),
            work_unit_contract_sha256: work_hash,
            reserved: [0; 8],
        };
        let mut result = LokaiExecutionResultV1::empty();
        assert_eq!(
            unsafe { execute_session(handle, &execute, &mut result) },
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        );
        assert_eq!(result.output_token_count, 0);

        let reason = b"test cancellation";
        let cancel = LokaiSessionCancelV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionCancelV1>(),
            reason: bytes(reason),
            cancellation_epoch: 1,
            flags: 0,
            reserved: [0; 4],
        };
        assert_eq!(
            unsafe { lokai_runtime_cancel_session_v1(handle, &cancel) },
            LOKAI_RUNTIME_STATUS_OK
        );
        assert_eq!(
            unsafe { execute_session(handle, &execute, &mut result) },
            LOKAI_RUNTIME_STATUS_CANCELLED
        );
        unsafe { destroy_session(handle) };
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_prompt_embedding_matches_admitted_q1_payload() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let embedding_slot = activation.role_plan().unwrap().embedding.plan_slot;
        let coordinate = activation
            .catalog()
            .resolve(embedding_slot)
            .unwrap()
            .clone();
        let mut owner = open_cuda_owner(activation).unwrap();
        let token_body = owner.token_body.as_mut().unwrap();
        let token_io = owner.token_io.as_mut().unwrap();

        for token_id in [1u32, 2, 8_678, 248_045] {
            let device = token_body
                .materialize_prompt_embedding_for_validation(token_id, token_io)
                .unwrap();
            let host = decode_q1_embedding_row(&coordinate, token_id, 5_120);
            assert_eq!(device.len(), host.len());
            let mut maximum_abs = 0.0f32;
            let mut squared_error = 0.0f64;
            for (actual, expected) in device.iter().zip(&host) {
                maximum_abs = maximum_abs.max((actual - expected).abs());
                squared_error += f64::from(actual - expected).powi(2);
            }
            let rms = (squared_error / device.len() as f64).sqrt();
            assert_eq!(
                maximum_abs, 0.0,
                "token {token_id} maximum_abs={maximum_abs}"
            );
            assert_eq!(rms, 0.0, "token {token_id} rms={rms}");
            assert_eq!(
                Sha256::digest(
                    device
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<_>>()
                ),
                Sha256::digest(
                    host.iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<_>>()
                ),
                "token {token_id} decoded row hash"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_prompt_matrix_matches_admitted_q1_payload() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let embedding_slot = activation.role_plan().unwrap().embedding.plan_slot;
        let coordinate = activation
            .catalog()
            .resolve(embedding_slot)
            .unwrap()
            .clone();
        let mut owner = open_cuda_owner(activation).unwrap();
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];
        let device = owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_prompt_matrix_for_validation(&token_ids, owner.token_io.as_mut().unwrap())
            .unwrap();
        let host = token_ids
            .iter()
            .flat_map(|token_id| decode_q1_embedding_row(&coordinate, *token_id, 5_120))
            .collect::<Vec<_>>();
        assert_eq!(device, host);
        assert_eq!(device.len(), token_ids.len() * 5_120);
        let stats = f32_stats(&device);
        eprintln!("modular_prompt_matrix_stats={stats}");
        assert_eq!(stats["f32_le_fnv1a64"], "7e583af1a82852a5");
        assert!((stats["rms"].as_f64().unwrap() - 0.009_629_443_902_946_296).abs() < 1.0e-15);
        assert!((stats["mean"].as_f64().unwrap() - 2.280_288_729_174_384e-5).abs() < 1.0e-15);
        assert!((stats["max_abs"].as_f64().unwrap() - 0.016_113_281_25).abs() < 1.0e-15);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_prompt_projection_batch_matches_independent_rows() {
        fn extract_projection_row(values: &[f32], batch: usize, row: usize) -> Vec<f32> {
            let projection_dims = [10_240usize, 6_144, 48, 48];
            let mut result = Vec::with_capacity(projection_dims.iter().sum());
            let mut spec_offset = 0usize;
            for dim in projection_dims {
                let row_start = spec_offset + row * dim;
                result.extend_from_slice(&values[row_start..row_start + dim]);
                spec_offset += batch * dim;
            }
            result
        }

        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let mut owner = open_cuda_owner(activation).unwrap();
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];
        let batch = owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_block_attention_projection_for_validation(
                &token_ids,
                owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        assert_eq!(batch.len(), token_ids.len() * 16_480);

        let projection_specs = [
            ("attn_qkv", 10_240usize),
            ("attn_gate", 6_144usize),
            ("ssm_alpha", 48usize),
            ("ssm_beta", 48usize),
        ];
        let mut offset = 0usize;
        let mut projection_stats = Vec::with_capacity(projection_specs.len());
        for (name, width) in projection_specs {
            let values = token_ids.len() * width;
            let stats = f32_stats(&batch[offset..offset + values]);
            assert_eq!(stats["nonfinite_count"], 0, "block-zero {name} projection");
            projection_stats.push((name, stats));
            offset += values;
        }
        eprintln!("modular_frozen_block_zero_projection_stats={projection_stats:?}");

        for row in [0usize, token_ids.len() - 1] {
            let independent = owner
                .token_body
                .as_mut()
                .unwrap()
                .materialize_first_block_attention_projection_row_for_validation(
                    &token_ids,
                    row,
                    owner.token_io.as_mut().unwrap(),
                )
                .unwrap();
            let batched = extract_projection_row(&batch, token_ids.len(), row);
            assert_eq!(
                batched, independent,
                "block-zero prompt projection row {row}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_linear_core_batch_matches_rows_kernel_sequential() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let open_activation = || {
            Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap()
        };
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];

        let mut batch_owner = open_cuda_owner(open_activation()).unwrap();
        let batch = batch_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_block_linear_core_for_validation(
                &token_ids,
                batch_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        drop(batch_owner);

        let mut sequential_owner = open_cuda_owner(open_activation()).unwrap();
        let sequential = sequential_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_block_linear_core_rows_sequential_for_validation(
                &token_ids,
                sequential_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();

        assert_eq!(batch.len(), token_ids.len() * 6_144);
        assert_eq!(batch.len(), sequential.len());
        let first_mismatch = batch.iter().zip(&sequential).enumerate().find(
            |(_, (batch_value, sequential_value))| {
                batch_value.to_bits() != sequential_value.to_bits()
            },
        );
        if let Some((index, (batch_value, sequential_value))) = first_mismatch {
            let max_abs_difference = batch
                .iter()
                .zip(&sequential)
                .map(|(batch_value, sequential_value)| (batch_value - sequential_value).abs())
                .fold(0.0f32, f32::max);
            panic!(
                "block-zero linear core mismatch: index={index} row={} col={} batch={batch_value:?} sequential={sequential_value:?} max_abs_difference={max_abs_difference:?}",
                index / 6_144,
                index % 6_144,
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_first_linear_block_batch_matches_rows_kernel_sequential() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let open_activation = || {
            Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap()
        };
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];

        let mut batch_owner = open_cuda_owner(open_activation()).unwrap();
        let batch = batch_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_linear_block_for_validation(
                &token_ids,
                batch_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        drop(batch_owner);

        let mut sequential_owner = open_cuda_owner(open_activation()).unwrap();
        let sequential = sequential_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_linear_block_rows_sequential_for_validation(
                &token_ids,
                sequential_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();

        assert_eq!(batch.len(), token_ids.len() * 5_120);
        assert_eq!(batch.len(), sequential.len());
        let first_mismatch = batch.iter().zip(&sequential).enumerate().find(
            |(_, (batch_value, sequential_value))| {
                batch_value.to_bits() != sequential_value.to_bits()
            },
        );
        if let Some((index, (batch_value, sequential_value))) = first_mismatch {
            let max_abs_difference = batch
                .iter()
                .zip(&sequential)
                .map(|(batch_value, sequential_value)| (batch_value - sequential_value).abs())
                .fold(0.0f32, f32::max);
            panic!(
                "block-zero full linear mismatch: index={index} row={} col={} batch={batch_value:?} sequential={sequential_value:?} max_abs_difference={max_abs_difference:?}",
                index / 5_120,
                index % 5_120,
            );
        }
        let stats = f32_stats(&batch);
        eprintln!("modular_frozen_block_zero_stats={stats}");
        assert_eq!(stats["nonfinite_count"], 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_first_linear_block_stage_map_is_finite() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let mut owner = open_cuda_owner(activation).unwrap();
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];
        let stages = owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_linear_block_stages_for_validation(
                &token_ids,
                owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        let rows = token_ids.len();
        let projection_widths = [
            ("qkv", 10_240usize),
            ("gate", 6_144usize),
            ("alpha", 48usize),
            ("beta", 48usize),
        ];
        let mut projection_offset = 0usize;
        let mut reports = vec![
            ("normalized", f32_stats(&stages.normalized)),
            ("work", f32_stats(&stages.work)),
            ("core", f32_stats(&stages.core)),
            ("mixer_after", f32_stats(&stages.mixer_after)),
            ("ffn_input", f32_stats(&stages.ffn_input)),
            ("output", f32_stats(&stages.output)),
        ];
        for (name, width) in projection_widths {
            let values = rows * width;
            reports.push((
                name,
                f32_stats(&stages.projection[projection_offset..projection_offset + values]),
            ));
            projection_offset += values;
        }
        let gate_up_plane = rows * 17_408;
        reports.push(("ffn_gate", f32_stats(&stages.gate_up[..gate_up_plane])));
        reports.push(("ffn_up", f32_stats(&stages.gate_up[gate_up_plane..])));
        for (name, stats) in &reports {
            assert_eq!(stats["nonfinite_count"], 0, "block-zero stage {name}");
        }
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("model_config.json")).unwrap()).unwrap();
        let tensor_map: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("tensor_map.json")).unwrap()).unwrap();
        let role_plan =
            lokai_model_qwen36::DenseTensorRolePlan::bind_json(&config, &tensor_map, 64).unwrap();
        let lokai_model_qwen36::DenseMixerRolePlan::Linear(linear) = &role_plan.blocks[0].mixer
        else {
            panic!("Bonsai block zero must use linear attention");
        };
        let conv = read_real_pack_f32_binding(&root, &linear.conv1d);
        const LINEAR_QKV_SIZE: usize = 10_240;
        let qkv = &stages.projection[..rows * LINEAR_QKV_SIZE];
        let kernel_major = causal_conv_silu_for_layout(qkv, rows, LINEAR_QKV_SIZE, &conv, true);
        let channel_major = causal_conv_silu_for_layout(qkv, rows, LINEAR_QKV_SIZE, &conv, false);
        eprintln!(
            "modular_frozen_block_zero_conv_layout_map={{kernel_major:{},channel_major:{}}}",
            f32_stats(&kernel_major),
            f32_stats(&channel_major),
        );
        eprintln!("modular_frozen_block_zero_stage_map={reports:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_first_block_ssm_output_is_finite() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let mut owner = open_cuda_owner(activation).unwrap();
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];
        let ssm_output = owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_block_ssm_output_for_validation(
                &token_ids,
                owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        assert_eq!(ssm_output.len(), token_ids.len() * 5_120);
        let stats = f32_stats(&ssm_output);
        assert_eq!(stats["nonfinite_count"], 0);
        eprintln!("modular_frozen_block_zero_ssm_output={stats}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_first_linear_island_batch_matches_rows_kernel_sequential() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let open_activation = || {
            Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap()
        };
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];

        let mut batch_owner = open_cuda_owner(open_activation()).unwrap();
        let batch = batch_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_linear_island_for_validation(
                &token_ids,
                batch_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        drop(batch_owner);

        let mut sequential_owner = open_cuda_owner(open_activation()).unwrap();
        let sequential = sequential_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_linear_island_rows_sequential_for_validation(
                &token_ids,
                sequential_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();

        assert_eq!(batch.len(), token_ids.len() * 5_120);
        assert_eq!(batch.len(), sequential.len());
        let first_mismatch = batch.iter().zip(&sequential).enumerate().find(
            |(_, (batch_value, sequential_value))| {
                batch_value.to_bits() != sequential_value.to_bits()
            },
        );
        if let Some((index, (batch_value, sequential_value))) = first_mismatch {
            let max_abs_difference = batch
                .iter()
                .zip(&sequential)
                .map(|(batch_value, sequential_value)| (batch_value - sequential_value).abs())
                .fold(0.0f32, f32::max);
            panic!(
                "first linear island mismatch: index={index} row={} col={} batch={batch_value:?} sequential={sequential_value:?} max_abs_difference={max_abs_difference:?}",
                index / 5_120,
                index % 5_120,
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_first_full_block_batch_matches_rows_kernel_sequential() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let open_activation = || {
            Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap()
        };
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];

        let mut batch_owner = open_cuda_owner(open_activation()).unwrap();
        let batch = batch_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_full_block_for_validation(
                &token_ids,
                batch_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        drop(batch_owner);

        let mut sequential_owner = open_cuda_owner(open_activation()).unwrap();
        let sequential = sequential_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_full_block_rows_sequential_for_validation(
                &token_ids,
                sequential_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();

        assert_eq!(batch.len(), token_ids.len() * 5_120);
        assert_eq!(batch.len(), sequential.len());
        let first_mismatch = batch.iter().zip(&sequential).enumerate().find(
            |(_, (batch_value, sequential_value))| {
                batch_value.to_bits() != sequential_value.to_bits()
            },
        );
        if let Some((index, (batch_value, sequential_value))) = first_mismatch {
            let max_abs_difference = batch
                .iter()
                .zip(&sequential)
                .map(|(batch_value, sequential_value)| (batch_value - sequential_value).abs())
                .fold(0.0f32, f32::max);
            panic!(
                "first full block mismatch: index={index} row={} col={} batch={batch_value:?} sequential={sequential_value:?} max_abs_difference={max_abs_difference:?}",
                index / 5_120,
                index % 5_120,
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_first_hybrid_prefix_batch_matches_rows_kernel_sequential() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let open_activation = || {
            Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap()
        };
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];

        let mut batch_owner = open_cuda_owner(open_activation()).unwrap();
        let batch = batch_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_hybrid_prefix_for_validation(
                &token_ids,
                batch_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        drop(batch_owner);

        let mut sequential_owner = open_cuda_owner(open_activation()).unwrap();
        let sequential = sequential_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_first_hybrid_prefix_rows_sequential_for_validation(
                &token_ids,
                sequential_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();

        assert_eq!(batch.len(), token_ids.len() * 5_120);
        assert_eq!(batch.len(), sequential.len());
        let first_mismatch = batch.iter().zip(&sequential).enumerate().find(
            |(_, (batch_value, sequential_value))| {
                batch_value.to_bits() != sequential_value.to_bits()
            },
        );
        if let Some((index, (batch_value, sequential_value))) = first_mismatch {
            let max_abs_difference = batch
                .iter()
                .zip(&sequential)
                .map(|(batch_value, sequential_value)| (batch_value - sequential_value).abs())
                .fold(0.0f32, f32::max);
            panic!(
                "first hybrid prefix mismatch: index={index} row={} col={} batch={batch_value:?} sequential={sequential_value:?} max_abs_difference={max_abs_difference:?}",
                index / 5_120,
                index % 5_120,
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_full_prompt_body_batch_matches_rows_kernel_sequential() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let open_activation = || {
            Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap()
        };
        let token_ids = [248_045u32, 846, 198, 271];

        let mut batch_owner = open_cuda_owner(open_activation()).unwrap();
        let batch = batch_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_full_prompt_body_for_validation(
                &token_ids,
                batch_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        drop(batch_owner);

        let mut sequential_owner = open_cuda_owner(open_activation()).unwrap();
        let sequential = sequential_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_full_prompt_body_rows_sequential_for_validation(
                &token_ids,
                sequential_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();

        assert_eq!(batch.len(), token_ids.len() * 5_120);
        assert_eq!(batch.len(), sequential.len());
        let first_mismatch = batch.iter().zip(&sequential).enumerate().find(
            |(_, (batch_value, sequential_value))| {
                batch_value.to_bits() != sequential_value.to_bits()
            },
        );
        if let Some((index, (batch_value, sequential_value))) = first_mismatch {
            let max_abs_difference = batch
                .iter()
                .zip(&sequential)
                .map(|(batch_value, sequential_value)| (batch_value - sequential_value).abs())
                .fold(0.0f32, f32::max);
            panic!(
                "full prompt body mismatch: index={index} row={} col={} batch={batch_value:?} sequential={sequential_value:?} max_abs_difference={max_abs_difference:?}",
                index / 5_120,
                index % 5_120,
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_fused_prompt_body_matches_per_block_batch() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let open_activation = || {
            Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap()
        };
        let token_ids = [248_045u32, 846, 198, 271];

        let mut fused_owner = open_cuda_owner(open_activation()).unwrap();
        let fused = fused_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_full_prompt_body_fused_for_validation(
                &token_ids,
                fused_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();
        drop(fused_owner);

        let mut per_block_owner = open_cuda_owner(open_activation()).unwrap();
        let per_block = per_block_owner
            .token_body
            .as_mut()
            .unwrap()
            .materialize_full_prompt_body_for_validation(
                &token_ids,
                per_block_owner.token_io.as_mut().unwrap(),
            )
            .unwrap();

        assert_eq!(fused.len(), token_ids.len() * 5_120);
        assert_eq!(fused.len(), per_block.len());
        let first_mismatch =
            fused
                .iter()
                .zip(&per_block)
                .enumerate()
                .find(|(_, (fused_value, per_block_value))| {
                    fused_value.to_bits() != per_block_value.to_bits()
                });
        if let Some((index, (fused_value, per_block_value))) = first_mismatch {
            let max_abs_difference = fused
                .iter()
                .zip(&per_block)
                .map(|(fused_value, per_block_value)| (fused_value - per_block_value).abs())
                .fold(0.0f32, f32::max);
            panic!(
                "fused full body mismatch: index={index} row={} col={} fused={fused_value:?} per_block={per_block_value:?} max_abs_difference={max_abs_difference:?}",
                index / 5_120,
                index % 5_120,
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_fused_prompt_body_abba_frozen_prompt() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let open_activation = || {
            Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap()
        };
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];
        let run = |fused: bool| {
            let mut owner = open_cuda_owner(open_activation()).unwrap();
            let started = std::time::Instant::now();
            let output = if fused {
                owner
                    .token_body
                    .as_mut()
                    .unwrap()
                    .materialize_full_prompt_body_fused_for_validation(
                        &token_ids,
                        owner.token_io.as_mut().unwrap(),
                    )
                    .unwrap()
            } else {
                owner
                    .token_body
                    .as_mut()
                    .unwrap()
                    .materialize_full_prompt_body_for_validation(
                        &token_ids,
                        owner.token_io.as_mut().unwrap(),
                    )
                    .unwrap()
            };
            (output, started.elapsed())
        };

        let (control_a, control_a_wall) = run(false);
        let (fused_a, fused_a_wall) = run(true);
        let (fused_b, fused_b_wall) = run(true);
        let (control_b, control_b_wall) = run(false);
        assert_eq!(control_a, fused_a);
        assert_eq!(control_a, fused_b);
        assert_eq!(control_a, control_b);
        let control_mean_ms = (control_a_wall.as_secs_f64() + control_b_wall.as_secs_f64()) * 500.0;
        let fused_mean_ms = (fused_a_wall.as_secs_f64() + fused_b_wall.as_secs_f64()) * 500.0;
        eprintln!(
            "frozen_prompt_abba control_a_ms={:.3} fused_a_ms={:.3} fused_b_ms={:.3} control_b_ms={:.3} control_mean_ms={control_mean_ms:.3} fused_mean_ms={fused_mean_ms:.3} speedup={:.4}",
            control_a_wall.as_secs_f64() * 1_000.0,
            fused_a_wall.as_secs_f64() * 1_000.0,
            fused_b_wall.as_secs_f64() * 1_000.0,
            control_b_wall.as_secs_f64() * 1_000.0,
            control_mean_ms / fused_mean_ms,
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_block_zero_matches_compatibility_oracle() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let mut owner = open_cuda_owner(activation).unwrap();
        let input = deterministic_f32(1, 5_120, 20_260_815);
        assert_eq!(f32_stats(&input)["f32_le_fnv1a64"], "7063f61e84ee719e");
        let output = owner
            .token_body
            .as_mut()
            .unwrap()
            .execute_first_block_exact_prefill_for_validation(
                &input,
                owner.token_io.as_ref().unwrap(),
            )
            .unwrap();
        let stats = f32_stats(&output);
        eprintln!("modular_block_zero_stats={stats}");
        assert_eq!(stats["f32_le_fnv1a64"], "b026bf72539afea4");
        assert!((stats["max_abs"].as_f64().unwrap() - 22.754_577_636_718_75).abs() < 1.0e-6);
        assert!((stats["mean"].as_f64().unwrap() - 0.007_121_932_990_230_562).abs() < 1.0e-8);
        assert!((stats["rms"].as_f64().unwrap() - 0.352_334_700_498_867_7).abs() < 1.0e-8);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_prefix_four_reports_extraction_stats() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let mut owner = open_cuda_owner(activation).unwrap();
        let input = deterministic_f32(1, 5_120, 20_260_815);
        let output = owner
            .token_body
            .as_mut()
            .unwrap()
            .execute_prefix_exact_prefill_for_validation(
                &input,
                4,
                owner.token_io.as_ref().unwrap(),
            )
            .unwrap();
        eprintln!("modular_prefix_four_stats={}", f32_stats(&output));
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_frozen_v8_prompt_matches_qualified_monolith() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let mut owner = open_cuda_owner(activation).unwrap();
        let token_body = owner.token_body.as_mut().unwrap();
        let token_io = owner.token_io.as_mut().unwrap();
        let prompt = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];
        let expected = [56_009u32, 5_721, 47_364, 369, 8_751, 303, 449, 5_944];
        let prefill = token_body
            .execute_prompt_batch(0, &prompt, token_io)
            .unwrap();
        let mut cache_rows = prefill.body.cache_rows_after;
        let mut generated = Vec::with_capacity(expected.len());
        let first_result = prefill.token;
        assert_ne!(first_result.selected_token_device_address, 0);
        let (_, first_indices, _) = token_io.materialize_topk().unwrap();
        generated.push(first_indices[0] as u32);
        token_body
            .prepare_prompt_token(generated[0], token_io)
            .unwrap();
        for _ in 1..expected.len() {
            let result = token_body
                .execute_token_chain(cache_rows, 1, 0, token_io)
                .unwrap();
            let checkpoint = token_io.materialize_checkpoint(&result, 2).unwrap();
            assert_eq!(checkpoint.selected_tokens.len(), 1);
            generated.push(checkpoint.selected_tokens[0]);
            cache_rows += 1;
        }
        eprintln!("modular_frozen_v8_generated={generated:?}");
        assert_eq!(generated, expected);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_frozen_prompt_prefix_one_matches_monolith() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, _) = real_pack_activation_fixture(&root);
        let activation = Qwen35RuntimeActivation::open(
            BONSAI_MODEL_ID,
            CUDA_BACKEND_ID,
            1,
            &phase_a,
            phase_hash,
            &payload,
        )
        .unwrap();
        let mut owner = open_cuda_owner(activation).unwrap();
        let token_ids = [
            248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364,
            12_482, 303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455,
            198, 248_068, 271, 248_069, 271,
        ];
        let (values, indices, nonfinite) = owner
            .token_body
            .as_mut()
            .unwrap()
            .project_prompt_prefix_for_validation(&token_ids, 1, owner.token_io.as_mut().unwrap())
            .unwrap();
        eprintln!(
            "modular_frozen_prefix_one ids={indices:?} values={values:?} nonfinite={nonfinite}"
        );
        assert_eq!(nonfinite, 0);
        assert_eq!(indices, [96_393, 2_481]);
        assert!((values[0] - 2.244_298_2).abs() < 1.0e-6);
        assert!((values[1] - 2.132_056_5).abs() < 1.0e-6);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires the admitted Bonsai MLF pack and a CUDA device"]
    fn real_bonsai_pack_builds_complete_native_body_without_monolith() {
        let root = std::path::PathBuf::from(
            std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let (payload, phase_a, phase_hash, source_count) = real_pack_activation_fixture(&root);
        let model_id = BONSAI_MODEL_ID.as_bytes();
        let backend_id = CUDA_BACKEND_ID.as_bytes();
        let open = LokaiSessionOpenV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
            request_id: bytes(b"real-body-assembly"),
            model_id: bytes(model_id),
            backend_id: bytes(backend_id),
            runtime_payload_handle: bytes(&payload),
            sealed_phase_a_contract: bytes(&phase_a),
            sealed_phase_a_contract_sha256: phase_hash,
            phase_a_epoch: 1,
            module_policy_flags: 0,
            reserved: [0; 8],
        };
        let mut handle = ptr::null_mut();
        let open_status = unsafe { create_session(&open, &mut handle) };
        if open_status != LOKAI_RUNTIME_STATUS_OK {
            let activation = Qwen35RuntimeActivation::open(
                BONSAI_MODEL_ID,
                CUDA_BACKEND_ID,
                1,
                &phase_a,
                phase_hash,
                &payload,
            )
            .unwrap_or_else(|error| panic!("physical activation failed: {error}"));
            let error = open_cuda_owner(activation)
                .err()
                .unwrap_or_else(|| "ABI open failed after direct owner open succeeded".into());
            panic!("physical session open status {open_status}: {error}");
        }
        assert!(!handle.is_null());
        let state = unsafe { &*handle.cast::<BonsaiRuntimeSession>() };
        assert!(state.owner.token_body_ready());
        assert!(state.owner.token_io_ready());
        assert_eq!(state.owner.activation().catalog().len(), source_count);
        let owner = match &state.owner {
            BonsaiRuntimeOwner::Cuda(owner) => owner,
        };
        assert_eq!(
            owner.token_body.as_ref().unwrap().receipt()["logical_projection_sources"],
            496
        );
        assert_eq!(
            owner.token_body.as_ref().unwrap().receipt()["linear_states"]["state_count"],
            48
        );
        assert_eq!(
            owner.token_body.as_ref().unwrap().receipt()["full_attention_kv"]["block_count"],
            16
        );
        assert_eq!(
            owner.token_io.as_ref().unwrap().receipt()["vocab_size"],
            248_320
        );

        let token_ids = [1u32, 2u32];
        let row_offsets = [0u64];
        let work_contract = serde_json::to_vec(&json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": false,
            "min_decode_steps": 1,
            "initial_decode_steps": 2,
            "continuation_enabled": false,
            "stop_token_ids": [],
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "real_body_session_1234",
                "iteration": 1,
                "mode": "start",
                "reset": true,
            },
        }))
        .unwrap();
        let work_hash: [u8; 32] = Sha256::digest(&work_contract).into();
        let execute = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: token_ids.as_ptr(),
                token_count: token_ids.len() as u64,
                row_offsets: row_offsets.as_ptr(),
                row_count: 1,
                reserved: 0,
            },
            requested_steps: 2,
            maximum_steps: 2,
            topk_trace_width: 2,
            reserved_u32: 0,
            execution_flags: LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
                | LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
                | LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE
                | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN,
            work_unit_contract: bytes(&work_contract),
            work_unit_contract_sha256: work_hash,
            reserved: [0; 8],
        };
        let mut result = LokaiExecutionResultV1::empty();
        assert_eq!(
            unsafe { execute_session(handle, &execute, &mut result) },
            LOKAI_RUNTIME_STATUS_OK
        );
        assert!(result.is_well_formed());
        assert_eq!(result.status, LOKAI_RUNTIME_STATUS_OK);
        let generated = unsafe {
            slice::from_raw_parts(result.output_token_ids, result.output_token_count as usize)
        };
        assert_eq!(generated, [220, 16]);
        let generated_bytes = generated
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(
            result.generated_token_ids_sha256,
            <[u8; 32]>::from(Sha256::digest(&generated_bytes))
        );
        let receipt_bytes =
            unsafe { slice::from_raw_parts(result.receipt.ptr, result.receipt.len as usize) };
        assert_eq!(
            result.receipt_sha256,
            <[u8; 32]>::from(Sha256::digest(receipt_bytes))
        );
        let receipt: serde_json::Value = serde_json::from_slice(receipt_bytes).unwrap();
        assert_eq!(receipt["owner"], "lokai_model_qwen36_module");
        assert_eq!(receipt["native_prompt_embedding"], true);
        assert_eq!(receipt["native_token_loop"], true);
        assert_eq!(receipt["monolith_callback"], false);
        assert_eq!(receipt["torch_used"], false);
        assert_eq!(receipt["cache_rows_after"], 3);
        assert_eq!(receipt["prefill_produced_token_count"], 1);
        assert_eq!(receipt["timing"]["decode_step_count"], 1);
        assert!(receipt["timing"]["decode_steps_per_second"].as_f64().unwrap() > 0.0);
        assert_eq!(receipt["cross_request_kv_continuation"], true);
        assert_eq!(receipt["conversation_session"]["mode"], "start");
        assert_eq!(receipt["conversation_session"]["iteration"], 1);
        assert_eq!(receipt["conversation_session"]["cache_rows"], 3);
        assert_eq!(receipt["conversation_session"]["reused_rows"], 0);
        assert_eq!(receipt["conversation_session"]["appended_rows"], 2);
        assert_eq!(receipt["conversation_session"]["carried_terminal_rows"], 0);
        assert_eq!(
            receipt["conversation_session"]["stored_for_next_turn"],
            true
        );
        assert_eq!(
            receipt["conversation_session"]["session_id_sha256"],
            hex_digest(&Sha256::digest(b"real_body_session_1234").into())
        );
        assert_eq!(receipt["warden"]["owner"], "lokai_model_qwen36::warden");
        assert_eq!(
            receipt["warden"]["schema_version"],
            "lokai.qwen35_native_warden.v1"
        );
        assert_eq!(receipt["warden"]["actual_decode_steps"], 2);
        assert_eq!(receipt["warden"]["terminated_by"], "fixed_decode_steps");
        assert_eq!(receipt["topk_trace"]["captured"], true);
        assert_eq!(receipt["topk_trace"]["width"], 2);
        assert_eq!(receipt["topk_trace"]["record_count"], 2);
        assert_eq!(receipt["tensor_touch_trace"]["captured"], true);
        assert_eq!(
            receipt["tensor_touch_trace"]["counter_scope"],
            "session_cumulative"
        );
        assert_eq!(receipt["tensor_touch_trace"]["record_count"], source_count);
        assert_eq!(
            receipt["tensor_touch_trace"]["native_counters"]["body_executions"],
            3
        );
        assert_eq!(
            receipt["tensor_touch_trace"]["native_counters"]["prompt_embedding_publications"],
            3
        );
        assert_eq!(
            receipt["tensor_touch_trace"]["native_counters"]["continuation_embedding_launches"],
            1
        );
        assert_eq!(
            receipt["tensor_touch_trace"]["native_counters"]["output_head_executions"],
            2
        );
        let (traces, trace_count) = result.trace_table_v1().expect("binary trace table");
        assert_eq!(trace_count, 2);
        let traces = unsafe { slice::from_raw_parts(traces, trace_count as usize) };
        let trace = traces
            .iter()
            .find(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TOPK)
            .expect("top-k trace descriptor");
        assert!(trace.is_well_formed());
        let trace_bytes =
            unsafe { slice::from_raw_parts(trace.payload.ptr, trace.payload.len as usize) };
        assert_eq!(&trace_bytes[..8], b"LKTOPK1\0");
        assert_eq!(
            u32::from_le_bytes(trace_bytes[12..16].try_into().unwrap()),
            2
        );
        assert_eq!(
            u64::from_le_bytes(trace_bytes[16..24].try_into().unwrap()),
            2
        );
        assert_eq!(
            u32::from_le_bytes(trace_bytes[68..72].try_into().unwrap()),
            220
        );
        assert_eq!(
            u32::from_le_bytes(trace_bytes[100..104].try_into().unwrap()),
            16
        );
        assert_eq!(trace.record_count, 2);
        assert_eq!(
            trace.payload_sha256,
            <[u8; 32]>::from(Sha256::digest(trace_bytes))
        );
        let touch = traces
            .iter()
            .find(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH)
            .expect("tensor-touch trace descriptor");
        assert!(touch.is_well_formed());
        assert_eq!(touch.record_count, source_count as u64);
        let touch_bytes =
            unsafe { slice::from_raw_parts(touch.payload.ptr, touch.payload.len as usize) };
        assert_eq!(&touch_bytes[..8], b"LKTENS1\0");
        assert_eq!(
            u32::from_le_bytes(touch_bytes[12..16].try_into().unwrap()),
            80
        );
        assert_eq!(
            u64::from_le_bytes(touch_bytes[16..24].try_into().unwrap()),
            source_count as u64
        );
        let records = &touch_bytes[64..];
        assert_eq!(records.len(), source_count * 80);
        let record = |index: usize| &records[index * 80..(index + 1) * 80];
        let embedding = record(0);
        assert_eq!(u64::from_le_bytes(embedding[16..24].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(embedding[24..32].try_into().unwrap()), 4);
        assert_eq!(u64::from_le_bytes(embedding[32..40].try_into().unwrap()), 5);
        assert_eq!(
            u32::from_le_bytes(embedding[40..44].try_into().unwrap()),
            u32::MAX
        );
        assert_eq!(u32::from_le_bytes(embedding[44..48].try_into().unwrap()), 1);
        let first_body = record(1);
        assert_eq!(
            u64::from_le_bytes(first_body[24..32].try_into().unwrap()),
            3
        );
        assert_eq!(
            u32::from_le_bytes(first_body[44..48].try_into().unwrap()),
            2
        );
        let final_norm = record(source_count - 2);
        let output_head = record(source_count - 1);
        assert_eq!(
            u64::from_le_bytes(final_norm[24..32].try_into().unwrap()),
            2
        );
        assert_eq!(
            u32::from_le_bytes(final_norm[44..48].try_into().unwrap()),
            3
        );
        assert_eq!(
            u64::from_le_bytes(output_head[24..32].try_into().unwrap()),
            2
        );
        assert_eq!(
            u32::from_le_bytes(output_head[44..48].try_into().unwrap()),
            4
        );
        assert_eq!(
            touch.payload_sha256,
            <[u8; 32]>::from(Sha256::digest(touch_bytes))
        );
        assert_eq!(receipt["production_admission"], false);

        unsafe { release_result(handle, &mut result) };
        assert_eq!(result.output_token_count, 0);
        assert!(result.output_token_ids.is_null());
        assert_eq!(result.receipt.len, 0);
        assert!(result.receipt.ptr.is_null());

        let append_token_ids = [3u32, 4u32];
        let append_contract = serde_json::to_vec(&json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": false,
            "min_decode_steps": 1,
            "initial_decode_steps": 2,
            "continuation_enabled": false,
            "stop_token_ids": [],
            "harness_session": {
                "schema_version": "lokai.qwen35_hybrid_session.v1",
                "enabled": true,
                "session_id": "real_body_session_1234",
                "iteration": 2,
                "mode": "append",
                "reset": false,
            },
        }))
        .unwrap();
        let append_hash: [u8; 32] = Sha256::digest(&append_contract).into();
        let append = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: append_token_ids.as_ptr(),
                token_count: append_token_ids.len() as u64,
                row_offsets: row_offsets.as_ptr(),
                row_count: 1,
                reserved: 0,
            },
            requested_steps: 2,
            maximum_steps: 2,
            topk_trace_width: 2,
            reserved_u32: 0,
            execution_flags: LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
                | LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
                | LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE
                | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN,
            work_unit_contract: bytes(&append_contract),
            work_unit_contract_sha256: append_hash,
            reserved: [0; 8],
        };
        assert_eq!(
            unsafe { execute_session(handle, &append, &mut result) },
            LOKAI_RUNTIME_STATUS_OK
        );
        let append_generated = unsafe {
            slice::from_raw_parts(result.output_token_ids, result.output_token_count as usize)
        };
        eprintln!("modular_conversation_append_generated={append_generated:?}");
        assert_eq!(append_generated, [3, 2]);
        let append_receipt_bytes =
            unsafe { slice::from_raw_parts(result.receipt.ptr, result.receipt.len as usize) };
        let append_receipt: Value = serde_json::from_slice(append_receipt_bytes).unwrap();
        assert_eq!(append_receipt["pending_token_injected"], true);
        assert_eq!(append_receipt["continuation_append"], true);
        assert_eq!(append_receipt["session_execution_ordinal"], 2);
        assert_eq!(append_receipt["cache_rows_before"], 3);
        assert_eq!(append_receipt["cache_rows_after"], 7);
        assert_eq!(append_receipt["cross_request_kv_continuation"], true);
        assert_eq!(append_receipt["conversation_session"]["mode"], "append");
        assert_eq!(append_receipt["conversation_session"]["iteration"], 2);
        assert_eq!(append_receipt["conversation_session"]["cache_rows"], 7);
        assert_eq!(append_receipt["conversation_session"]["reused_rows"], 3);
        assert_eq!(append_receipt["conversation_session"]["appended_rows"], 3);
        assert_eq!(
            append_receipt["conversation_session"]["avoided_cold_prefill_rows"],
            3
        );
        assert_eq!(
            append_receipt["conversation_session"]["carried_terminal_rows"],
            1
        );
        assert_eq!(
            append_receipt["conversation_session"]["stored_for_next_turn"],
            true
        );
        let (append_traces, append_trace_count) =
            result.trace_table_v1().expect("append binary trace table");
        assert_eq!(append_trace_count, 2);
        let append_traces =
            unsafe { slice::from_raw_parts(append_traces, append_trace_count as usize) };
        assert!(append_traces
            .iter()
            .any(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TOPK));
        assert!(append_traces
            .iter()
            .any(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH));
        unsafe { release_result(handle, &mut result) };
        unsafe { destroy_session(handle) };
    }
}
