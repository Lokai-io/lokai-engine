//! Whole-session ABI for source-bound hybrid Qwen MLF owners.

use lokai_runtime_abi::*;
#[cfg(any(target_os = "linux", test))]
use lokai_model_qwen36_session::{
    work_session_contract, PreparedSessionTransition, Qwen35SessionLifecycle,
};
#[cfg(any(target_os = "linux", test))]
use lokai_runtime_core::{context_bounded_generation_steps, AdaptiveCompletionContract, AdaptiveCompletionState};
#[cfg(any(target_os = "linux", test))]
use lokai_runtime_core::token_sampling::{TokenSampler, TokenSamplingPolicy};
#[cfg(any(target_os = "linux", test))]
use serde_json::json;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(all(feature = "vision-rows", any(target_os = "linux", test)))]
#[path = "image_work.rs"]
mod image_work;

#[cfg(any(target_os = "linux", test))]
#[path = "action_progress.rs"]
mod action_progress;
#[cfg(any(target_os = "linux", test))]
#[path = "prompt_control.rs"]
mod prompt_control;
#[cfg(any(target_os = "linux", test))]
#[path = "execution_trace.rs"]
mod execution_trace;
#[cfg(any(target_os = "linux", test))]
#[path = "routing_evidence.rs"]
mod routing_evidence;
#[cfg(target_os = "linux")]
use routing_evidence::RoutingEvidencePipeline;

#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_core::executor::{
    Qwen4ExpChunkOutput, Qwen4ExpExecutor, Qwen4ExpRoutingTraceRecord, Qwen4ExpSequenceState,
    Qwen4ExpTopology,
};
#[cfg(all(test, not(target_os = "linux")))]
use lokai_model_qwen4_exp_core::executor::{Qwen4ExpRoutingTraceRecord, Qwen4ExpTopology};
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_core::{PackedLinearProvider, PackedTopKOutputs};
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::{
    MappedQ4PromptRouteCounts, Qwen4ExpCudaPackedBridgeStats, Qwen4ExpCudaPackedHostBridge,
};
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_mlf::row_exact_prefill_provider::{
    Qwen4ExpRowExactPrefillConfig, Qwen4ExpRowExactPrefillProvider,
};
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
#[cfg(target_os = "linux")]
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::time::Instant;

pub const QWEN4_EXP_CUDA_RUNTIME_MODULE_IDENTITY: &str = "lokai.model.qwen4_exp.cuda.v1";
const MODULE_ID: &[u8] = QWEN4_EXP_CUDA_RUNTIME_MODULE_IDENTITY.as_bytes();
const MODEL_ID: &str = "qwen3_8_flash_next_q2_0_full";
const NATIVE_MIXED_MODEL_ID: &str = "qwen38_flash_next_native_text_mtp_mixed_v1";
const NATIVE_FAST_K_MODEL_ID: &str = "qwen38_flash_next_native_fast_k_mixed_v1";
const NATIVE_FAST_K_Q8_DENSE_MODEL_ID: &str = "qwen38_flash_next_native_fast_k_q8_dense_mixed_v1";
const NATIVE_ROLE_Q3_MODEL_ID: &str = "qwen38_flash_next_native_role_q3_mixed_v2";
const NATIVE_SHARED_Q2_MODEL_ID: &str = "qwen38_flash_next_native_shared_expert_q2_overlay_v1";
const QWEN4_SOURCE_Q4_MODEL_ID: &str = "qwen4_35b_a3b_native_q4_source_v1";
const BACKEND_ID: &str = "cuda";
const RUNTIME_PATH_ID: &str = "qwen4_exp.q2_0.cuda";
const PHASE_A_BINDING_SCHEMA: &str = "lokai.phase_a.runtime_module_binding.v1";
const RUNTIME_PAYLOAD_SCHEMA: &str = "lokai.qwen4exp.cuda.runtime_payload.v1";
const GROUPED_MOE_PROFILE_ID: &str = "qwen4_exp.grouped_moe_rows_prefill";
const ROLLING_GROUPED_MOE_PROFILE_ID: &str = "qwen4_exp.grouped_moe_rows_chunk24_prefill";
const PACK_CACHE_MISSES_PROFILE_ID: &str =
    "qwen4_exp.device_resident_pack_cache_misses_exact_prefill";
const NATIVE_SM80_DIRECT_PROFILE_ID: &str = "qwen4_exp.native_sm80_direct_exact_prefill";
const PB1_PROFILE_ID: &str = "qwen4_exp.pb1_exact_decode";
const PB1_PROFILE_QUALIFICATION_SHA256: &str =
    "638c20774b0d6853246c30530bfec1566eadf0e5a973b4f1efb67b098e554aac";
const GROUPED_MOE_QUALIFIED_PROMPT_ROWS: &[usize] = &[30, 64];
const ROLLING_GROUPED_MOE_QUALIFIED_PROMPT_ROWS: &[usize] = &[30];
const PACK_CACHE_MISSES_QUALIFIED_PROMPT_ROWS: &[usize] = &[79, 194, 632];
const NATIVE_SM80_DIRECT_QUALIFIED_PROMPT_ROWS: &[usize] = &[194];
const NATIVE_SM80_DIRECT_DIAGNOSTIC_CHUNK_ROWS: usize = 194;
const ROLLING_GROUPED_MOE_REVOKED_PROMPT_ROWS: &[usize] = &[64, 92, 128];
const ROLLING_GROUPED_MOE_64_REVOCATION_EVIDENCE_SHA256: &str =
    "31cf2a3b60a4cb0dbeb4b4028b09ea1b282430e04267949a00f611e886f79127";
const ROLLING_GROUPED_MOE_92_REVOCATION_EVIDENCE_SHA256: &str =
    "bf48125cf5729906cf85179fc915e324d4e4102f349ade0f3bf9c4a3f797c895";
const ROLLING_GROUPED_MOE_128_REVOCATION_EVIDENCE_SHA256: &str =
    "73cd01096eb283ac096819f33d255cb98de373d4ecac5cdd5d961d7b35f4bccd";
const ROLLING_GROUPED_MOE_CHUNK_ROWS: usize = 24;
const MAX_CONTRACT_BYTES: usize = 4 * 1024 * 1024;
const MAXIMUM_CONTEXT_ROWS: usize = 1_048_576;
const MAXIMUM_TOPK_TRACE_WIDTH: u32 = 256;

const MODULE_MANIFEST: &[u8] = br#"{
  "schema": "lokai.runtime_module_abi.v1",
  "abi_version": 1,
  "module_id": "lokai.model.qwen4_exp.cuda.v1",
  "runtime_path_id": "qwen4_exp.q2_0.cuda",
  "model_ids": [
    "qwen3_8_flash_next_q2_0_full",
    "qwen38_flash_next_native_text_mtp_mixed_v1",
    "qwen38_flash_next_native_fast_k_mixed_v1",
    "qwen38_flash_next_native_fast_k_q8_dense_mixed_v1",
    "qwen38_flash_next_native_role_q3_mixed_v2",
    "qwen38_flash_next_native_shared_expert_q2_overlay_v1",
    "qwen4_35b_a3b_native_q4_source_v1"
  ],
  "architecture_ids": ["qwen4_exp"],
  "backend_ids": ["cuda"],
  "qtypes": ["Q2_0", "Q3_K", "Q4_0", "Q4_K", "Q5_K", "Q8_0", "BF16", "F32", "I64"],
  "token_selection": {
    "default": "greedy",
    "supported": ["greedy", "seeded_top_k_temperature_nucleus"],
    "configuration": "explicit_model_profile_environment",
    "receipt": "sampling_policy_rng_state_and_selected_token_ids"
  },
  "runtime_payload_contract": {
    "schema_version": "lokai.qwen4exp.cuda.runtime_payload.v1",
    "required_fields": [
      "schema_version",
      "model_id",
      "backend_id",
      "runtime_path_id",
      "pack_root",
      "authoring_receipt_path",
      "context_capacity_rows",
      "cuda_architecture",
      "prefill_profile_id",
      "profile_qualification_sha256",
      "expected_source_identity_sha256",
      "expected_authoring_receipt_sha256"
    ],
    "path_hash_pairs": [
      {
        "path_field": "authoring_receipt_path",
        "sha256_field": "expected_authoring_receipt_sha256"
      }
    ]
  },
  "phase_path_ids": ["phase.qwen4exp.flash_next.native_session"],
  "policy_ids": ["policy.qwen4exp.flash_next.candidate"],
  "readiness": "stable_abi_execution_candidate",
  "production_admission": false,
  "minimums": {
    "device_bytes": 17179869184,
    "host_bytes": 0
  },
  "ownership": {
    "sealed_phase_a_activation": true,
    "per_work_phase_a_authority_reseal": true,
    "reusable_sequential_owner": true,
    "independent_work_state_rearm": true,
    "exact_mlf_source": true,
    "persistent_sequence_state": true,
    "cross_request_kv_continuation": true,
    "same_response_parent_continuation": true,
    "retained_session_canary": true,
    "same_response_warden_channel": true,
    "native_token_feedback": true,
    "native_device_token_state": true,
    "tensor_touch_trace": true,
    "native_warden_token_control": true,
    "numeric_literal_repetition": true,
    "exact_lifecycle_receipts": true,
    "cancellation": true,
    "live_repair_control": true
  },
  "execution_limits": {
    "row_count": 1,
    "maximum_context_rows": 1048576,
    "maximum_topk_trace_width": 256,
    "mission_completion_hard_cap": false
  },
  "trace": {
    "tensor_touch": {
      "schema": "lokai.tensor_touch_trace.v1",
      "transport": "abi_result_binary_extension",
      "capture": "explicit_request_only",
      "signal_class": "stable_source_identity_and_execution_touch",
      "compute_counter_semantics": "logical_token_role_uses_not_kernel_launches",
      "expert_scope": "packed_tensor_reference_not_all_experts_or_all_bytes",
      "zero_compute_means_untouched": false,
      "activation_salience": false,
      "safe_drop_evidence": false
    }
  },
  "execution_assurance": {
    "classification": "private_fail_closed_candidate",
    "grouped_moe_prefill_shape_scoped": true,
    "grouped_moe_qualified_prompt_rows": [30, 64],
    "pack_cache_misses_profile_id": "qwen4_exp.device_resident_pack_cache_misses_exact_prefill",
    "pack_cache_misses_qualified_prompt_rows": [79, 194, 632],
    "pack_cache_misses_aggregate_lease_enabled": false,
    "native_sm80_direct_profile_id": "qwen4_exp.native_sm80_direct_exact_prefill",
    "native_sm80_direct_minimum_cuda_architecture": 80,
    "native_sm80_direct_qualified_prompt_rows": [194],
    "rolling_grouped_moe_prefill_chunk_rows": 24,
    "rolling_grouped_moe_qualified_prompt_rows": [30],
    "rolling_grouped_moe_revoked_prompt_rows": [64, 92, 128],
    "rolling_grouped_moe_revocation_evidence": [
      {
        "prompt_rows": 64,
        "sha256": "31cf2a3b60a4cb0dbeb4b4028b09ea1b282430e04267949a00f611e886f79127"
      },
      {
        "prompt_rows": 92,
        "sha256": "bf48125cf5729906cf85179fc915e324d4e4102f349ade0f3bf9c4a3f797c895"
      },
      {
        "prompt_rows": 128,
        "sha256": "73cd01096eb283ac096819f33d255cb98de373d4ecac5cdd5d961d7b35f4bccd"
      }
    ],
    "wide_bf16_projection_canary": true,
    "wide_bf16_projection_qualified": false,
    "pb1_sequential_prompt_execution": true,
    "pb1_qualified_prompt_rows": [30, 64, 128],
    "fallback_profile": {
      "profile_id": "qwen4_exp.pb1_exact_decode",
      "qualification_sha256": "638c20774b0d6853246c30530bfec1566eadf0e5a973b4f1efb67b098e554aac"
    },
    "unmeasured_and_losing_shapes_use_pb1": true,
    "single_work_unit_per_activated_owner": false,
    "sequential_work_units_require_result_release": true,
    "cross_request_continuation_qualified": true,
    "tensor_touch_trace_qualified": false,
    "predictive_expert_prefetch_qualified": false,
    "multimodal_qualified": false,
    "production_admission": false
  }
}"#;

fn diagnostic(stage: &str, error: impl std::fmt::Display) {
    if std::env::var_os("LOKAI_QWEN4EXP_DIAGNOSTIC_ERRORS").is_some() {
        eprintln!("qwen4exp_runtime_module_{stage}:{error}");
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RuntimePayload {
    model_id: String,
    pack_root: PathBuf,
    authoring_receipt_path: PathBuf,
    context_capacity_rows: usize,
    cuda_architecture: u32,
    prefill_profile_id: String,
    profile_qualification_sha256: String,
    expected_source_identity_sha256: String,
    expected_authoring_receipt_sha256: String,
    prompt_workspace_calibration: Option<Value>,
    #[cfg(feature = "vision-rows")]
    image_binding: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActivationAuthority {
    contract_sha256: [u8; 32],
    runtime_payload_sha256: String,
    route_binding_sha256: String,
    hardware_snapshot_sha256: String,
    device_identity_sha256: Option<String>,
    runtime_path_admission_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct WorkAuthority {
    request_id: String,
    phase_a_epoch: u64,
    authority_sha256: [u8; 32],
    capability_route_receipt_sha256: String,
}

fn grouped_moe_profile(profile_id: &str) -> bool {
    matches!(
        profile_id,
        GROUPED_MOE_PROFILE_ID
            | ROLLING_GROUPED_MOE_PROFILE_ID
            | PACK_CACHE_MISSES_PROFILE_ID
            | NATIVE_SM80_DIRECT_PROFILE_ID
    )
}

fn native_sm80_any_prompt_shape_canary() -> bool {
    matches!(
        std::env::var("LOKAI_QWEN4EXP_NATIVE_SM80_ANY_PROMPT_SHAPE_CANARY").as_deref(),
        Ok("1" | "true" | "on")
    )
}

fn parse_native_sm80_diagnostic_chunk_rows(raw: Option<&str>, prompt_rows: usize) -> Result<usize, String> {
    let requested = match raw {
        None => NATIVE_SM80_DIRECT_DIAGNOSTIC_CHUNK_ROWS,
        Some(value) => value.trim().parse::<usize>()
            .ok().filter(|rows| *rows > 0)
            .ok_or_else(|| "native_sm80_prompt_chunk_rows_must_be_a_positive_integer".to_string())?,
    };
    // Allocation and operator geometry checks remain authoritative. A larger
    // request must never silently become the old 194-row diagnostic fixture.
    Ok(requested.min(prompt_rows.max(1)))
}

fn native_sm80_diagnostic_chunk_rows(prompt_rows: usize) -> Result<usize, String> {
    parse_native_sm80_diagnostic_chunk_rows(
        std::env::var("LOKAI_QWEN4EXP_NATIVE_SM80_PROMPT_CHUNK_ROWS_CANARY")
            .ok()
            .as_deref(),
        prompt_rows,
    )
}

#[cfg(target_os = "linux")]
fn pack_cache_misses_profile(profile_id: &str) -> bool {
    matches!(
        profile_id,
        PACK_CACHE_MISSES_PROFILE_ID | NATIVE_SM80_DIRECT_PROFILE_ID
    )
}

fn prompt_chunk_rows(profile_id: &str, prompt_rows: usize) -> Result<usize, i32> {
    Ok(match profile_id {
        PB1_PROFILE_ID => 1,
        ROLLING_GROUPED_MOE_PROFILE_ID => ROLLING_GROUPED_MOE_CHUNK_ROWS.min(prompt_rows.max(1)),
        GROUPED_MOE_PROFILE_ID | PACK_CACHE_MISSES_PROFILE_ID => prompt_rows.max(1),
        NATIVE_SM80_DIRECT_PROFILE_ID if native_sm80_any_prompt_shape_canary() => {
            native_sm80_diagnostic_chunk_rows(prompt_rows).map_err(|error| {
                diagnostic("prompt_chunk_configuration_invalid", error);
                LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT
            })?
        }
        NATIVE_SM80_DIRECT_PROFILE_ID => prompt_rows.max(1),
        _ => 1,
    })
}

fn prompt_prefill_mode(profile_id: &str) -> &'static str {
    match profile_id {
        PB1_PROFILE_ID => "pb1_sequential_exact",
        ROLLING_GROUPED_MOE_PROFILE_ID => "grouped_moe_rolling_chunk24_exact",
        GROUPED_MOE_PROFILE_ID => "grouped_moe_shape_scoped",
        PACK_CACHE_MISSES_PROFILE_ID => "pack_cache_misses_shape_scoped_exact",
        NATIVE_SM80_DIRECT_PROFILE_ID => "native_sm80_direct_shape_scoped_exact",
        _ => "unqualified",
    }
}

fn layer_major_single_tile_enabled() -> bool {
    matches!(std::env::var("LOKAI_QWEN4EXP_CUDA_LAYER_MAJOR_SINGLE_TILE_CANARY").as_deref(),
        Ok("1" | "true" | "on"))
}

fn layer_major_prompt_geometry(rows: usize, tile_rows: usize, single_tile: bool) -> bool {
    rows >= 2 && tile_rows >= 2
        && (rows > tile_rows || single_tile)
        && (rows <= tile_rows || rows % tile_rows != 1 || (single_tile && tile_rows >= 3))
}

fn layer_major_prompt_slab_rows(profile_id: &str, rows: usize, tile_rows: usize)
    -> Result<Option<usize>, i32> {
    let enabled = matches!(std::env::var("LOKAI_QWEN4EXP_CUDA_LAYER_MAJOR_PREFILL_CANARY").as_deref(),
        Ok("1" | "true" | "on"));
    if !enabled || profile_id != NATIVE_SM80_DIRECT_PROFILE_ID
        || !layer_major_prompt_geometry(rows, tile_rows, layer_major_single_tile_enabled()) {
        return Ok(None);
    }
    let requested = std::env::var("LOKAI_QWEN4EXP_LAYER_MAJOR_PREFILL_SLAB_ROWS")
        .unwrap_or_else(|_| "32768".into()).parse::<usize>()
        .map_err(|_| LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    if requested < tile_rows { return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT); }
    Ok(Some((requested / tile_rows) * tile_rows))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PromptProfileSelection {
    configured_profile_id: String,
    configured_qualification_sha256: String,
    effective_profile_id: String,
    effective_qualification_sha256: String,
    fallback_applied: bool,
    reason: &'static str,
}

fn select_prompt_profile(payload: &RuntimePayload, prompt_rows: usize) -> PromptProfileSelection {
    let shape_revoked = payload.prefill_profile_id == ROLLING_GROUPED_MOE_PROFILE_ID
        && ROLLING_GROUPED_MOE_REVOKED_PROMPT_ROWS.contains(&prompt_rows);
    let shape_qualified = match payload.prefill_profile_id.as_str() {
        GROUPED_MOE_PROFILE_ID => GROUPED_MOE_QUALIFIED_PROMPT_ROWS.contains(&prompt_rows),
        ROLLING_GROUPED_MOE_PROFILE_ID => {
            ROLLING_GROUPED_MOE_QUALIFIED_PROMPT_ROWS.contains(&prompt_rows)
        }
        PACK_CACHE_MISSES_PROFILE_ID => {
            PACK_CACHE_MISSES_QUALIFIED_PROMPT_ROWS.contains(&prompt_rows)
        }
        NATIVE_SM80_DIRECT_PROFILE_ID => {
            NATIVE_SM80_DIRECT_QUALIFIED_PROMPT_ROWS.contains(&prompt_rows)
                || native_sm80_any_prompt_shape_canary()
        }
        PB1_PROFILE_ID => true,
        _ => false,
    };
    if shape_qualified {
        return PromptProfileSelection {
            configured_profile_id: payload.prefill_profile_id.clone(),
            configured_qualification_sha256: payload.profile_qualification_sha256.clone(),
            effective_profile_id: payload.prefill_profile_id.clone(),
            effective_qualification_sha256: payload.profile_qualification_sha256.clone(),
            fallback_applied: false,
            reason: if payload.prefill_profile_id == NATIVE_SM80_DIRECT_PROFILE_ID
                && !NATIVE_SM80_DIRECT_QUALIFIED_PROMPT_ROWS.contains(&prompt_rows)
            {
                "diagnostic_native_sm80_any_prompt_shape_canary"
            } else {
                "configured_profile_shape_qualified"
            },
        };
    }
    PromptProfileSelection {
        configured_profile_id: payload.prefill_profile_id.clone(),
        configured_qualification_sha256: payload.profile_qualification_sha256.clone(),
        effective_profile_id: PB1_PROFILE_ID.to_owned(),
        effective_qualification_sha256: PB1_PROFILE_QUALIFICATION_SHA256.to_owned(),
        fallback_applied: true,
        reason: if shape_revoked {
            "prompt_shape_revoked_by_natural_work_regression"
        } else {
            "prompt_rows_outside_profile_qualification"
        },
    }
}

#[cfg(any(target_os = "linux", test))]
#[derive(Debug)]
struct TopKTraceRow {
    step: usize,
    selected_token_id: u32,
    token_ids: Vec<u32>,
    logit_values: Vec<f32>,
}

#[cfg(any(target_os = "linux", test))]
fn build_binary_topk_trace(
    width: usize, work_contract_sha256: [u8; 32], rows: &[TopKTraceRow],
) -> Result<Vec<u8>, i32> {
    if width == 0 || width > MAXIMUM_TOPK_TRACE_WIDTH as usize || rows.is_empty()
        || rows.len() > u32::MAX as usize || work_contract_sha256 == [0; 32]
    {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let stride = 16usize.checked_add(width.checked_mul(8)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let payload_bytes = rows.len().checked_mul(stride)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let capacity = 64usize.checked_add(payload_bytes)
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(capacity).map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    bytes.extend_from_slice(b"LKTOPK1\0");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(width as u32).to_le_bytes());
    bytes.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&work_contract_sha256);
    bytes.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    for (step, row) in rows.iter().enumerate() {
        if row.step != step || row.token_ids.len() != width || row.logit_values.len() != width
            || row.logit_values.iter().any(|value| !value.is_finite())
            || row.token_ids.iter().collect::<std::collections::BTreeSet<_>>().len() != width
        {
            return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
        }
        let selected = row.token_ids.iter().position(|&id| id == row.selected_token_id)
            .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
        bytes.extend_from_slice(&(step as u32).to_le_bytes());
        bytes.extend_from_slice(&row.selected_token_id.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        // The shared format places the selected token first, even for sampling.
        // Preserve every captured score; this ordering does not select a token.
        for index in std::iter::once(selected).chain((0..width).filter(|&i| i != selected)) {
            bytes.extend_from_slice(&row.token_ids[index].to_le_bytes());
            bytes.extend_from_slice(&row.logit_values[index].to_le_bytes());
        }
    }
    Ok(bytes)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct ExecutionBuffers {
    output_token_ids: Vec<u32>,
    receipt: Vec<u8>,
    topk_trace: Vec<u8>,
    topk_trace_sha256: [u8; 32],
    expert_routing_trace: Vec<u8>,
    expert_routing_trace_sha256: [u8; 32],
    expert_routing_record_count: u64,
    #[cfg(target_os = "linux")]
    tensor_touch: Option<execution_trace::TensorTouchCapture>,
    traces: Vec<LokaiExecutionTraceV1>,
    generated_token_ids_sha256: [u8; 32],
    receipt_sha256: [u8; 32],
    module_elapsed_ns: u64,
}

fn expert_routing_descriptor_admitted(payload: &[u8], record_count: u64) -> bool {
    !payload.is_empty() && record_count > 0
}

fn retain_well_formed_execution_traces(traces: &mut Vec<LokaiExecutionTraceV1>) -> usize {
    let initial_count = traces.len();
    traces.retain(LokaiExecutionTraceV1::is_well_formed);
    initial_count.saturating_sub(traces.len())
}

struct RuntimeSession {
    model_id: String,
    #[cfg(target_os = "linux")]
    source: Qwen4ExpMlfSource,
    #[cfg(target_os = "linux")]
    tensor_touch_plan: Option<execution_trace::TensorTouchPlan>,
    #[cfg(target_os = "linux")]
    executor: Qwen4ExpExecutor,
    #[cfg(target_os = "linux")]
    sequence: Qwen4ExpSequenceState,
    #[cfg(target_os = "linux")]
    bridge: Arc<Qwen4ExpCudaPackedHostBridge>,
    #[cfg(target_os = "linux")]
    source_projection_prewarm: Value,
    #[cfg(target_os = "linux")]
    session_open_timing: Value,
    #[cfg(target_os = "linux")]
    payload: RuntimePayload,
    #[cfg(target_os = "linux")]
    prefill_configuration: Qwen4ExpRowExactPrefillConfig,
    #[cfg(target_os = "linux")]
    prompt_workspace_samples: Vec<(usize, usize)>,
    #[cfg(target_os = "linux")]
    prompt_slab: Option<SlabObservation>,
    prompt_workspace_calibration: Value,
    activation_authority: ActivationAuthority,
    last_phase_a_epoch: u64,
    cancellation_epoch: AtomicU64,
    active_result: Option<ExecutionBuffers>,
    poisoned: bool,
    completed_work_units: u64,
    #[cfg(target_os = "linux")]
    lifecycle: Qwen35SessionLifecycle,
    #[cfg(target_os = "linux")]
    sampler: TokenSampler,
    #[cfg(target_os = "linux")]
    completion_channel: Option<lokai_runtime_core::CompletionChannel>,
}

#[cfg(any(target_os = "linux", test))]
fn sampling_policy(temperature: &str, top_p: &str, top_k: &str, seed: &str) -> Result<TokenSamplingPolicy, String> {
    TokenSamplingPolicy {
        temperature: temperature.parse().map_err(|_| "sampling_temperature_invalid")?,
        top_p: top_p.parse().map_err(|_| "sampling_top_p_invalid")?,
        top_k: top_k.parse().map_err(|_| "sampling_top_k_invalid")?,
        seed: seed.parse().map_err(|_| "sampling_seed_invalid")?,
    }.validate().map_err(str::to_owned)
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

fn supported_model_id(value: &str) -> bool {
    matches!(
        value,
        MODEL_ID
            | NATIVE_MIXED_MODEL_ID
            | NATIVE_FAST_K_MODEL_ID
            | NATIVE_FAST_K_Q8_DENSE_MODEL_ID
            | NATIVE_ROLE_Q3_MODEL_ID
            | NATIVE_SHARED_Q2_MODEL_ID
            | QWEN4_SOURCE_Q4_MODEL_ID
    )
}

#[cfg(target_os = "linux")]
fn environment_enabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| value == "1")
}

#[cfg(target_os = "linux")]
fn environment_positive_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
}

fn required_sha256(root: &Value, field: &str) -> Result<String, String> {
    let value = root.get(field).and_then(Value::as_str).unwrap_or_default();
    if !valid_sha256(value) || value.bytes().all(|byte| byte == b'0') {
        return Err(format!("qwen4exp_sha256_invalid:{field}"));
    }
    Ok(value.to_ascii_lowercase())
}

fn absolute_path(root: &Value, field: &str) -> Result<PathBuf, String> {
    let value = root
        .get(field)
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| format!("qwen4exp_runtime_payload_path_missing:{field}"))?;
    if !value.is_absolute() {
        return Err(format!(
            "qwen4exp_runtime_payload_path_not_absolute:{field}"
        ));
    }
    Ok(value)
}

fn parse_runtime_payload(bytes: &[u8]) -> Result<RuntimePayload, String> {
    let root: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("qwen4exp_runtime_payload_parse:{error}"))?;
    let model_id = root
        .get("model_id")
        .and_then(Value::as_str)
        .filter(|value| supported_model_id(value))
        .ok_or_else(|| "qwen4exp_runtime_payload_model_unsupported".to_owned())?;
    if root.get("schema_version").and_then(Value::as_str) != Some(RUNTIME_PAYLOAD_SCHEMA)
        || root.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || root.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("qwen4exp_runtime_payload_identity_mismatch".into());
    }
    let context_capacity_rows = root
        .get("context_capacity_rows")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| (2..=MAXIMUM_CONTEXT_ROWS).contains(value))
        .ok_or_else(|| "qwen4exp_runtime_payload_context_invalid".to_string())?;
    let cuda_architecture = root
        .get("cuda_architecture")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| "qwen4exp_runtime_payload_cuda_arch_invalid".to_string())?;
    let prefill_profile_id = root
        .get("prefill_profile_id")
        .and_then(Value::as_str)
        .filter(|value| {
            matches!(
                *value,
                GROUPED_MOE_PROFILE_ID
                    | ROLLING_GROUPED_MOE_PROFILE_ID
                    | PACK_CACHE_MISSES_PROFILE_ID
                    | NATIVE_SM80_DIRECT_PROFILE_ID
                    | PB1_PROFILE_ID
            )
        })
        .ok_or_else(|| "qwen4exp_runtime_payload_profile_invalid".to_string())?
        .to_owned();
    let profile_qualification_sha256 = required_sha256(&root, "profile_qualification_sha256")?;
    if prefill_profile_id == PB1_PROFILE_ID
        && profile_qualification_sha256 != PB1_PROFILE_QUALIFICATION_SHA256
    {
        return Err("qwen4exp_runtime_payload_pb1_qualification_mismatch".into());
    }
    if prefill_profile_id == NATIVE_SM80_DIRECT_PROFILE_ID && cuda_architecture < 80 {
        return Err("qwen4exp_runtime_payload_native_sm80_architecture_unsupported".into());
    }
    Ok(RuntimePayload {
        model_id: model_id.to_owned(),
        pack_root: absolute_path(&root, "pack_root")?,
        authoring_receipt_path: absolute_path(&root, "authoring_receipt_path")?,
        context_capacity_rows,
        cuda_architecture,
        prefill_profile_id,
        profile_qualification_sha256,
        expected_source_identity_sha256: required_sha256(&root, "expected_source_identity_sha256")?,
        expected_authoring_receipt_sha256: required_sha256(
            &root,
            "expected_authoring_receipt_sha256",
        )?,
        prompt_workspace_calibration: root.get("prompt_workspace_calibration").filter(|value| !value.is_null()).cloned(),
        #[cfg(feature = "vision-rows")]
        image_binding: root.get("image_binding").cloned(),
    })
}

fn validate_phase_a(
    bytes: &[u8],
    declared_sha256: [u8; 32],
    runtime_payload: &[u8],
) -> Result<ActivationAuthority, String> {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    if digest != declared_sha256 {
        return Err("qwen4exp_phase_a_digest_mismatch".into());
    }
    let root: Value =
        serde_json::from_slice(bytes).map_err(|error| format!("qwen4exp_phase_a_parse:{error}"))?;
    let payload_root: Value = serde_json::from_slice(runtime_payload)
        .map_err(|error| format!("qwen4exp_phase_a_runtime_payload_parse:{error}"))?;
    let payload_model_id = payload_root
        .get("model_id")
        .and_then(Value::as_str)
        .filter(|value| supported_model_id(value))
        .ok_or_else(|| "qwen4exp_phase_a_runtime_model_unsupported".to_owned())?;
    if root.get("schema_version").and_then(Value::as_str) != Some(PHASE_A_BINDING_SCHEMA)
        || root.get("model_id").and_then(Value::as_str) != Some(payload_model_id)
        || root.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || root.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("qwen4exp_phase_a_identity_mismatch".into());
    }
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    let runtime_payload_sha256 = hex_digest(&payload_sha256);
    if root.get("runtime_payload_sha256").and_then(Value::as_str)
        != Some(runtime_payload_sha256.as_str())
    {
        return Err("qwen4exp_phase_a_runtime_payload_mismatch".into());
    }
    Ok(ActivationAuthority {
        contract_sha256: digest,
        runtime_payload_sha256,
        route_binding_sha256: required_sha256(&root, "route_binding_sha256")?,
        hardware_snapshot_sha256: required_sha256(&root, "hardware_snapshot_sha256")?,
        device_identity_sha256: verified_calibration_device_identity(&root),
        runtime_path_admission_sha256: required_sha256(&root, "runtime_path_admission_sha256")?,
    })
}

fn verified_calibration_device_identity(contract: &Value) -> Option<String> {
    let snapshot = contract.get("hardware_snapshot")?;
    let device = required_sha256(snapshot, "device_identity_sha256").ok()?;
    let mut device_bytes = [0u8; 32];
    for (index, value) in device_bytes.iter_mut().enumerate() {
        *value = u8::from_str_radix(&device[index * 2..index * 2 + 2], 16).ok()?;
    }
    let hardware = lokai_runtime_core::HardwareCapabilitySnapshot {
        backend_id: snapshot.get("backend_id")?.as_str()?.to_owned(),
        device_identity_sha256: device_bytes,
        available_device_bytes: snapshot.get("available_device_bytes")?.as_u64()?,
        available_host_bytes: snapshot.get("available_host_bytes")?.as_u64()?,
        feature_ids: snapshot.get("feature_ids")?.as_array()?.iter()
            .map(|value| value.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>()?,
    };
    if hardware.backend_id != BACKEND_ID
        || contract.get("hardware_snapshot_sha256")?.as_str()? != hex_digest(&hardware.snapshot_sha256())
    {
        return None;
    }
    Some(device)
}

fn validate_work_authority(
    work_contract: &[u8],
    activation: &ActivationAuthority,
    model_id: &str,
    last_phase_a_epoch: u64,
    expects_image: bool,
) -> Result<Option<WorkAuthority>, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen4exp_work_contract_parse:{error}"))?;
    if root["phase_a_work_authority"].get("image_projection").is_some() != expects_image {
        return Err("qwen4exp_image_contract_flag_mismatch".into());
    }
    let Some(authority) = root.get("phase_a_work_authority") else {
        return Ok(None);
    };
    if authority.get("schema_version").and_then(Value::as_str)
        != Some("lokai.phase_a.work_authority.v1")
        || authority.get("model_id").and_then(Value::as_str) != Some(model_id)
        || authority.get("backend_id").and_then(Value::as_str) != Some(BACKEND_ID)
        || authority.get("runtime_path_id").and_then(Value::as_str) != Some(RUNTIME_PATH_ID)
    {
        return Err("qwen4exp_work_authority_identity_mismatch".into());
    }
    let request_id = authority
        .get("request_id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && value.len() <= 4096)
        .ok_or_else(|| "qwen4exp_work_authority_request_id_invalid".to_string())?;
    let phase_a_epoch = authority
        .get("phase_a_epoch")
        .and_then(Value::as_u64)
        .filter(|value| *value > last_phase_a_epoch)
        .ok_or_else(|| "qwen4exp_work_authority_epoch_not_monotonic".to_string())?;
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
            return Err(format!("qwen4exp_work_authority_binding_mismatch:{field}"));
        }
    }
    let capability_route_receipt_sha256 =
        required_sha256(authority, "capability_route_receipt_sha256")?;
    let canonical = serde_json::to_vec(authority)
        .map_err(|error| format!("qwen4exp_work_authority_serialize:{error}"))?;
    Ok(Some(WorkAuthority {
        request_id: request_id.to_owned(),
        phase_a_epoch,
        authority_sha256: Sha256::digest(canonical).into(),
        capability_route_receipt_sha256,
    }))
}

#[cfg(any(target_os = "linux", test))]
fn completion_contract(
    work_contract: &[u8],
    requested_steps: usize,
    maximum_steps: usize,
    vocabulary_size: usize,
) -> Result<AdaptiveCompletionContract, String> {
    let root: Value = serde_json::from_slice(work_contract)
        .map_err(|error| format!("qwen4exp_work_contract_parse:{error}"))?;
    let candidate = if root.get("schema_version").and_then(Value::as_str)
        == Some("lokai.qwen35_adaptive_completion.v1")
    {
        &root
    } else {
        root.get("adaptive_completion")
            .or_else(|| root.get("warden"))
            .ok_or_else(|| "qwen4exp_completion_contract_missing".to_string())?
    };
    let contract = AdaptiveCompletionContract::from_json(
        &serde_json::to_string(candidate)
            .map_err(|error| format!("qwen4exp_completion_contract_serialize:{error}"))?,
        maximum_steps,
        vocabulary_size,
    )?;
    if requested_steps == 0
        || maximum_steps < requested_steps
        || contract.initial_decode_steps != requested_steps
        || contract.continuation_enabled != (contract.enabled && maximum_steps > requested_steps)
    {
        return Err("qwen4exp_completion_contract_invalid".into());
    }
    Ok(contract)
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
    if !supported_model_id(&model_id) || backend_id != BACKEND_ID || request.phase_a_epoch == 0 {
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
    if payload.model_id != model_id {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }

    #[cfg(target_os = "linux")]
    {
        let policy = match sampling_policy(
            &std::env::var("LOKAI_QWEN4EXP_SAMPLING_TEMPERATURE").unwrap_or_else(|_| "0".into()),
            &std::env::var("LOKAI_QWEN4EXP_SAMPLING_TOP_P").unwrap_or_else(|_| "0.95".into()),
            &std::env::var("LOKAI_QWEN4EXP_SAMPLING_TOP_K").unwrap_or_else(|_| "20".into()),
            &std::env::var("LOKAI_QWEN4EXP_SAMPLING_SEED").unwrap_or_else(|_| "0".into()),
        ) {
            Ok(policy) => policy,
            Err(error) => { diagnostic("sampling_policy_failed", error); return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT; }
        };
        let source_started = Instant::now();
        let source =
            match Qwen4ExpMlfSource::open(&payload.pack_root, &payload.authoring_receipt_path) {
                Ok(value) => value,
                Err(error) => {
                    diagnostic("source_open_failed", error);
                    return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
                }
            };
        if source.admission_receipt().source_identity_sha256
            != payload.expected_source_identity_sha256
            || source.admission_receipt().authoring_receipt_sha256
                != payload.expected_authoring_receipt_sha256
        {
            return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
        }
        #[cfg(feature = "vision-rows")]
        if let Some(binding) = &payload.image_binding {
            let Ok(bytes) = std::fs::read(payload.pack_root.join("model_config.json")) else {
                return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
            };
            if binding["text_config_sha256"] != hex_digest(&Sha256::digest(bytes).into()) {
                return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
            }
        }
        let topology = source.topology().clone();
        let source_open_us = elapsed_us(source_started);
        let bind_started = Instant::now();
        // Source admission binds the configuration and every tensor shape.
        // Provider plans consume those dimensions, not a previous checkpoint's identity.
        let bridge = match Qwen4ExpCudaPackedHostBridge::bind_for_source(
            &format!("compute_{}", payload.cuda_architecture),
            &payload.expected_source_identity_sha256,
        ) {
            Ok(value) => {
                let bind_us = elapsed_us(bind_started);
                let leases_started = Instant::now();
                if let Err(error) = value.prepare_source_device_leases(&source, &topology) {
                    diagnostic("source_device_lease_admission_failed", error);
                    return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
                }
                (Arc::new(value), bind_us, elapsed_us(leases_started))
            },
            Err(error) => {
                diagnostic("bridge_bind_failed", error);
                return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
            }
        };
        let (bridge, cuda_bind_us, source_leases_us) = bridge;
        let source_backing = match bridge.mapped_q4_source_backing_receipt() {
            Ok(receipt) => receipt,
            Err(error) => {
                diagnostic("mapped_q4_source_backing_receipt_failed", error);
                return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
            }
        };
        let source_projection_prewarm = if environment_enabled("LOKAI_QWEN4EXP_CUDA_SOURCE_PROJECTION_PREWARM_CANARY") {
            match bridge.prewarm_source_common_projections(&source) {
                Ok(value) => value,
                Err(error) => {
                    diagnostic("source_projection_prewarm_failed", error);
                    return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
                }
            }
        } else { json!({"enabled": false}) };
        let row_exact_provider_bound = grouped_moe_profile(&payload.prefill_profile_id);
        let prefill_configuration = Qwen4ExpRowExactPrefillConfig {
            aggregate_lease_enabled: row_exact_provider_bound
                && (!pack_cache_misses_profile(&payload.prefill_profile_id)
                    || environment_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_AGGREGATE_LEASE")),
            batched_linear_body_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_LINEAR_BODY"),
            batched_projection_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_PROJECTIONS"),
            wide_packed_projection_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_WIDE_PACKED_PROJECTIONS"),
            wide_bf16_projection_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_WIDE_BF16_PROJECTIONS"),
            wide_bf16_gated_residual_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_WIDE_BF16_GATED_RESIDUAL"),
            device_resident_linear_rows_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_CUDA_LINEAR_PROJECTION_BODY_ROWS"),
            device_resident_linear_pb1_rows_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_CUDA_LINEAR_PROJECTION_BODY_PB1_ROWS"),
            device_resident_linear_parallel_state_rows_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_PARALLEL_STATE_ROWS"),
            device_resident_linear_tiled_rows_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_TILED_RECURRENT_ROWS"),
            prompt_k_rows_projection_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_CUDA_PROMPT_K_PROJECTION_ROWS"),
            prompt_batch_lease_rows_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_CUDA_PROMPT_BATCH_LEASE_ROWS"),
            batched_router_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_CUDA_ROUTER_ROW_BATCH"),
            batched_moe_enabled: row_exact_provider_bound
                && environment_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_MOE"),
            batched_moe_max_rows: environment_positive_usize(
                "LOKAI_QWEN4EXP_PROMPT_MOE_ADAPTIVE_BATCH_MAX_ROWS",
            )
            .unwrap_or(usize::MAX),
        };
        let provider: Arc<dyn PackedLinearProvider> = if row_exact_provider_bound {
            Arc::new(Qwen4ExpRowExactPrefillProvider::new(
                bridge.clone(),
                prefill_configuration,
            ))
        } else {
            bridge.clone()
        };
        let executor =
            match Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), provider) {
                Ok(value) => value,
                Err(error) => {
                    diagnostic("executor_open_failed", error);
                    return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
                }
            };
        let sequence = match Qwen4ExpSequenceState::new(topology) {
            Ok(value) => value,
            Err(error) => {
                diagnostic("sequence_open_failed", error);
                return LOKAI_RUNTIME_STATUS_EXECUTION_FAILED;
            }
        };
        let (prompt_workspace_samples, prompt_workspace_calibration) =
            initial_workspace_calibration(&payload, &activation_authority,
                lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::projection_cublas_version());
        let session = Box::new(RuntimeSession {
            model_id: payload.model_id.clone(),
            source,
            tensor_touch_plan: None,
            executor,
            sequence,
            bridge,
            source_projection_prewarm,
            session_open_timing: json!({"source_open_us": source_open_us, "cuda_bind_us": cuda_bind_us,
                "source_leases_us": source_leases_us, "mapped_q4_backing": source_backing}),
            payload,
            prefill_configuration,
            prompt_workspace_samples,
            prompt_slab: None,
            prompt_workspace_calibration,
            activation_authority,
            last_phase_a_epoch: request.phase_a_epoch,
            cancellation_epoch: AtomicU64::new(0),
            active_result: None,
            poisoned: false,
            completed_work_units: 0,
            lifecycle: Qwen35SessionLifecycle::new(),
            sampler: TokenSampler::new(policy).expect("policy validated above"),
            completion_channel: None,
        });
        unsafe { *session_out = Box::into_raw(session).cast() };
        LOKAI_RUNTIME_STATUS_OK
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (payload, activation_authority);
        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
    }
}

#[cfg(any(target_os = "linux", test))]
fn canonicalize_routes(routes: &mut [Qwen4ExpRoutingTraceRecord]) {
    if routes.windows(2).all(|rows| {
        (rows[0].token_offset, rows[0].layer_index) < (rows[1].token_offset, rows[1].layer_index)
    }) { return; }
    routes.sort_by(|left, right| {
        left.token_offset
            .cmp(&right.token_offset)
            .then_with(|| left.layer_index.cmp(&right.layer_index))
            .then_with(|| left.expert_indices.cmp(&right.expert_indices))
            .then_with(|| {
                left.scores
                    .iter()
                    .map(|score| score.to_bits())
                    .cmp(right.scores.iter().map(|score| score.to_bits()))
            })
    });
}

#[cfg(any(target_os = "linux", test))]
fn update_route_digest(
    digest: &mut Sha256,
    record_count: &mut u64,
    routes: &mut [Qwen4ExpRoutingTraceRecord],
    batched: bool,
) {
    canonicalize_routes(routes);
    if batched {
        // Preserve the digest's byte stream while avoiding tiny SHA updates for
        // each expert and score. This buffer is not a record/capture limit.
        let mut bytes = Vec::with_capacity(64 * 1024);
        for route in routes.iter() {
            bytes.extend_from_slice(&(route.token_offset as u64).to_le_bytes());
            bytes.extend_from_slice(&(route.layer_index as u64).to_le_bytes());
            bytes.extend_from_slice(&(route.expert_indices.len() as u64).to_le_bytes());
            for expert in &route.expert_indices {
                bytes.extend_from_slice(&(*expert as u64).to_le_bytes());
            }
            for score in &route.scores {
                bytes.extend_from_slice(&score.to_bits().to_le_bytes());
            }
            *record_count = record_count.saturating_add(1);
            if bytes.len() >= 64 * 1024 {
                digest.update(&bytes);
                bytes.clear();
            }
        }
        digest.update(&bytes);
        return;
    }
    for route in routes.iter() {
        digest.update((route.token_offset as u64).to_le_bytes());
        digest.update((route.layer_index as u64).to_le_bytes());
        digest.update((route.expert_indices.len() as u64).to_le_bytes());
        for expert in &route.expert_indices {
            digest.update((*expert as u64).to_le_bytes());
        }
        for score in &route.scores {
            digest.update(score.to_bits().to_le_bytes());
        }
        *record_count = record_count.saturating_add(1);
    }
}

#[cfg(any(target_os = "linux", test))]
fn decode_sha256(value: &str) -> Result<[u8; 32], i32> {
    if value.len() != 64 {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }
    let mut decoded = [0u8; 32];
    for (index, output) in decoded.iter_mut().enumerate() {
        let start = index * 2;
        *output = u8::from_str_radix(&value[start..start + 2], 16)
            .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    }
    Ok(decoded)
}

#[cfg(any(target_os = "linux", test))]
fn build_expert_routing_trace(
    topology: &Qwen4ExpTopology,
    source_identity_sha256: &str,
    fed_token_ids: &[u32],
    routes: &mut [Qwen4ExpRoutingTraceRecord],
    direct: bool,
) -> Result<Vec<u8>, i32> {
    build_expert_routing_trace_at_offset(topology, source_identity_sha256, fed_token_ids, 0, routes, direct)
}

#[cfg(any(target_os = "linux", test))]
fn build_expert_routing_trace_at_offset(
    topology: &Qwen4ExpTopology,
    source_identity_sha256: &str,
    fed_token_ids: &[u32],
    fed_token_offset: usize,
    routes: &mut [Qwen4ExpRoutingTraceRecord],
    direct: bool,
) -> Result<Vec<u8>, i32> {
    const MAGIC_V1: &[u8; 8] = b"LKQ4RT01";
    const MAGIC_V2: &[u8; 8] = b"LKQ4RT02";
    const HEADER_BYTES: usize = 96;

    let experts_per_token = topology.experts_per_token;
    let materialization_disabled = matches!(
        std::env::var(
            "LOKAI_QWEN4EXP_CUDA_DEFERRED_ROUTE_TRACE_MATERIALIZE_DISABLED_CANARY",
        ),
        Ok(value) if matches!(value.trim(), "1" | "true" | "on")
    ) || matches!(
        std::env::var("LOKAI_QWEN4EXP_CUDA_DEFERRED_ROUTE_TRACE_CAPTURE_DISABLED_CANARY"),
        Ok(value) if matches!(value.trim(), "1" | "true" | "on")
    );
    if materialization_disabled {
        return Ok(Vec::new());
    }
    if routes.is_empty()
        || experts_per_token == 0
        || experts_per_token > u16::MAX as usize
        || topology.expert_count > u32::MAX as usize
        || topology.layer_kinds.len() > u32::MAX as usize
    {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }
    let wide_token_offsets = routes
        .iter()
        .any(|route| route.token_offset > u16::MAX as usize);
    let fixed_record_bytes = if wide_token_offsets { 20usize } else { 16usize };
    let record_bytes = fixed_record_bytes
        .checked_add(
            experts_per_token
                .checked_mul(6)
                .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?,
        )
        .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let payload_bytes = routes
        .len()
        .checked_mul(record_bytes)
        .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let prefix_bytes = if direct { HEADER_BYTES } else { 0 };
    let total_bytes = HEADER_BYTES.checked_add(payload_bytes)
        .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let mut payload = Vec::with_capacity(payload_bytes + prefix_bytes);
    payload.resize(prefix_bytes, 0);
    canonicalize_routes(routes);
    for route in routes.iter() {
        let fed_token_id = fed_token_ids
            .get(route.token_offset.checked_sub(fed_token_offset)
                .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?)
            .copied()
            .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        if route.expert_indices.len() != experts_per_token
            || route.scores.len() != experts_per_token
            || route.layer_index >= topology.layer_kinds.len()
            || route
                .expert_indices
                .iter()
                .any(|expert| *expert >= topology.expert_count)
            || route
                .scores
                .iter()
                .any(|score| !score.is_finite() || *score < 0.0)
        {
            return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
        }
        let step_index =
            u32::try_from(route.token_offset).map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        let layer_index =
            u16::try_from(route.layer_index).map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        payload.extend_from_slice(&step_index.to_le_bytes());
        payload.extend_from_slice(&fed_token_id.to_le_bytes());
        if wide_token_offsets {
            payload.extend_from_slice(&step_index.to_le_bytes());
            payload.extend_from_slice(&layer_index.to_le_bytes());
            payload.extend_from_slice(&(experts_per_token as u16).to_le_bytes());
            payload.extend_from_slice(&0u32.to_le_bytes());
        } else {
            payload.extend_from_slice(&(route.token_offset as u16).to_le_bytes());
            payload.extend_from_slice(&layer_index.to_le_bytes());
            payload.extend_from_slice(&(experts_per_token as u16).to_le_bytes());
            payload.extend_from_slice(&0u16.to_le_bytes());
        }
        for expert in &route.expert_indices {
            payload.extend_from_slice(
                &u16::try_from(*expert)
                    .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
                    .to_le_bytes(),
            );
        }
        for score in &route.scores {
            payload.extend_from_slice(&score.to_le_bytes());
        }
    }
    if payload.len() != payload_bytes + prefix_bytes {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }

    let source_identity = decode_sha256(source_identity_sha256)?;
    let mut sidecar = Vec::with_capacity(if direct { HEADER_BYTES } else { total_bytes });
    sidecar.extend_from_slice(if wide_token_offsets {
        MAGIC_V2
    } else {
        MAGIC_V1
    });
    sidecar.extend_from_slice(&(if wide_token_offsets { 2u32 } else { 1u32 }).to_le_bytes());
    sidecar.extend_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
    sidecar.extend_from_slice(
        &u32::try_from(record_bytes)
            .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
            .to_le_bytes(),
    );
    sidecar.extend_from_slice(&0u32.to_le_bytes());
    sidecar.extend_from_slice(&(topology.expert_count as u32).to_le_bytes());
    sidecar.extend_from_slice(&(experts_per_token as u32).to_le_bytes());
    sidecar.extend_from_slice(&(topology.layer_kinds.len() as u32).to_le_bytes());
    sidecar.extend_from_slice(&0u32.to_le_bytes());
    sidecar.extend_from_slice(&(routes.len() as u64).to_le_bytes());
    sidecar.extend_from_slice(&0u64.to_le_bytes());
    sidecar.extend_from_slice(&source_identity);
    sidecar.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    if sidecar.len() != HEADER_BYTES {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }
    if direct {
        payload[..HEADER_BYTES].copy_from_slice(&sidecar);
        Ok(payload)
    } else {
        sidecar.extend_from_slice(&payload);
        Ok(sidecar)
    }
}

#[cfg(target_os = "linux")]
fn exact_topk(
    output: &lokai_model_qwen4_exp_core::executor::Qwen4ExpChunkOutput,
) -> Result<&PackedTopKOutputs, i32> {
    output
        .terminal_topk
        .as_ref()
        .filter(|topk| topk.rows == 1 && topk.top_k > 0 && !topk.token_ids.is_empty())
        .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)
}

#[cfg(target_os = "linux")]
fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

#[cfg(any(target_os = "linux", test))]
fn counter_delta(before: u64, after: u64) -> u64 {
    after.saturating_sub(before)
}

#[cfg(any(target_os = "linux", test))]
fn host_kv_storage_semantics(precision: Option<&str>) -> Option<&'static str> {
    match precision {
        Some("f32") => Some("lossless_f32"),
        Some("bf16") => Some("bf16_qsa_operands_not_lossless_f32"),
        _ => None,
    }
}

#[cfg(any(target_os = "linux", test))]
fn terminal_device_phase_summary(
    enabled: bool, before_calls: u64, after_calls: u64,
    before_bytes: u64, after_bytes: u64,
) -> Value {
    json!({
        "enabled": enabled,
        "calls": counter_delta(before_calls, after_calls),
        "logical_host_bytes_avoided": counter_delta(before_bytes, after_bytes),
        "logical_bytes_are_not_wall_time_savings": true,
    })
}

#[cfg(target_os = "linux")]
fn bridge_phase_summary(
    before: &Qwen4ExpCudaPackedBridgeStats,
    after: &Qwen4ExpCudaPackedBridgeStats,
) -> Value {
    let mut summary = json!({
        "schema_version": "lokai.qwen4exp.bridge-phase-summary.v1",
        "timing_counters_may_overlap": true,
        "calls": counter_delta(before.calls, after.calls),
        "cuda_calls": counter_delta(before.cuda_calls, after.cuda_calls),
        "cuda_pair_calls": counter_delta(before.cuda_pair_calls, after.cuda_pair_calls),
        "cuda_q4_k_mmq_provider_id": after.cuda_q4_k_mmq_provider_id,
        "cuda_q2_gated_ffn_calls": counter_delta(
            before.cuda_q2_gated_ffn_calls,
            after.cuda_q2_gated_ffn_calls,
        ),
        "cuda_grouped_moe_calls": counter_delta(
            before.cuda_grouped_moe_calls,
            after.cuda_grouped_moe_calls,
        ),
        "cuda_moe_row_batch_calls": counter_delta(
            before.cuda_moe_row_batch_calls,
            after.cuda_moe_row_batch_calls,
        ),
        "cuda_moe_row_batch_unavailable": counter_delta(
            before.cuda_moe_row_batch_unavailable,
            after.cuda_moe_row_batch_unavailable,
        ),
        "cuda_moe_row_batch_tokens": counter_delta(
            before.cuda_moe_row_batch_tokens,
            after.cuda_moe_row_batch_tokens,
        ),
        "cuda_moe_row_batch_staging_enabled": after.cuda_moe_row_batch_staging_enabled,
        "cuda_moe_row_batch_staging_sources": counter_delta(
            before.cuda_moe_row_batch_staging_sources,
            after.cuda_moe_row_batch_staging_sources,
        ),
        "cuda_moe_row_batch_staging_bytes_uploaded": counter_delta(
            before.cuda_moe_row_batch_staging_bytes_uploaded,
            after.cuda_moe_row_batch_staging_bytes_uploaded,
        ),
        "cuda_moe_row_batch_staging_content_hits": counter_delta(
            before.cuda_moe_row_batch_staging_content_hits,
            after.cuda_moe_row_batch_staging_content_hits,
        ),
        "cuda_moe_row_batch_staging_resident_bytes": after.cuda_moe_row_batch_staging_resident_bytes,
        "cuda_moe_row_batch_packed_staging_enabled": after.cuda_moe_row_batch_packed_staging_enabled,
        "cuda_moe_row_batch_packed_staging_batches": counter_delta(
            before.cuda_moe_row_batch_packed_staging_batches,
            after.cuda_moe_row_batch_packed_staging_batches,
        ),
        "cuda_moe_row_batch_staging_copy_calls": counter_delta(
            before.cuda_moe_row_batch_staging_copy_calls,
            after.cuda_moe_row_batch_staging_copy_calls,
        ),
        "cuda_moe_row_batch_staging_pinned_resident_bytes": after.cuda_moe_row_batch_staging_pinned_resident_bytes,
        "cuda_moe_row_batch_staging_pack_us": counter_delta(
            before.cuda_moe_row_batch_staging_pack_us,
            after.cuda_moe_row_batch_staging_pack_us,
        ),
        "cuda_moe_row_batch_staging_copy_us": counter_delta(
            before.cuda_moe_row_batch_staging_copy_us,
            after.cuda_moe_row_batch_staging_copy_us,
        ),
        "cuda_moe_row_batch_weight_source_plan_us": counter_delta(
            before.cuda_moe_row_batch_weight_source_plan_us,
            after.cuda_moe_row_batch_weight_source_plan_us,
        ),
        "cuda_moe_row_batch_weight_cache_prepare_us": counter_delta(
            before.cuda_moe_row_batch_weight_cache_prepare_us,
            after.cuda_moe_row_batch_weight_cache_prepare_us,
        ),
        "cuda_linear_attention_calls": counter_delta(
            before.cuda_linear_attention_calls,
            after.cuda_linear_attention_calls,
        ),
        "cuda_linear_attention_launches": counter_delta(
            before.cuda_linear_attention_launches,
            after.cuda_linear_attention_launches,
        ),
        "cuda_linear_attention_host_state_materializations": counter_delta(
            before.cuda_linear_attention_host_state_materializations,
            after.cuda_linear_attention_host_state_materializations,
        ),
        "cuda_linear_attention_device_state_reuses": counter_delta(
            before.cuda_linear_attention_device_state_reuses,
            after.cuda_linear_attention_device_state_reuses,
        ),
        "weight_cache_hits": counter_delta(before.weight_cache_hits, after.weight_cache_hits),
        "weight_cache_misses": counter_delta(
            before.weight_cache_misses,
            after.weight_cache_misses,
        ),
        "weight_cache_stores": counter_delta(before.weight_cache_stores, after.weight_cache_stores),
        "weight_cache_bypasses": counter_delta(
            before.weight_cache_bypasses,
            after.weight_cache_bypasses,
        ),
        "weight_cache_async_prefetch_consume_waits": counter_delta(
            before.weight_cache_async_prefetch_consume_waits,
            after.weight_cache_async_prefetch_consume_waits,
        ),
        "weight_staging_allocations": counter_delta(
            before.weight_staging_allocations,
            after.weight_staging_allocations,
        ),
        "weight_staging_reuses": counter_delta(
            before.weight_staging_reuses,
            after.weight_staging_reuses,
        ),
        "packed_weight_bytes_uploaded": counter_delta(
            before.packed_weight_bytes_uploaded,
            after.packed_weight_bytes_uploaded,
        ),
        "input_bytes_uploaded": counter_delta(
            before.input_bytes_uploaded,
            after.input_bytes_uploaded,
        ),
        "output_bytes_read": counter_delta(before.output_bytes_read, after.output_bytes_read),
        "intermediate_host_bytes_avoided": counter_delta(
            before.intermediate_host_bytes_avoided,
            after.intermediate_host_bytes_avoided,
        ),
        "cuda_linear_attention_h2d_bytes": counter_delta(
            before.cuda_linear_attention_h2d_bytes,
            after.cuda_linear_attention_h2d_bytes,
        ),
        "cuda_linear_attention_d2h_bytes": counter_delta(
            before.cuda_linear_attention_d2h_bytes,
            after.cuda_linear_attention_d2h_bytes,
        ),
        "cuda_envelope_us": counter_delta(before.cuda_envelope_us, after.cuda_envelope_us),
        "project_envelope_us": counter_delta(
            before.project_envelope_us,
            after.project_envelope_us,
        ),
        "q2_project_envelope_us": counter_delta(
            before.q2_project_envelope_us,
            after.q2_project_envelope_us,
        ),
        "bf16_project_envelope_us": counter_delta(
            before.bf16_project_envelope_us,
            after.bf16_project_envelope_us,
        ),
        "other_project_envelope_us": counter_delta(
            before.other_project_envelope_us,
            after.other_project_envelope_us,
        ),
        "pair_envelope_us": counter_delta(before.pair_envelope_us, after.pair_envelope_us),
        "gated_ffn_envelope_us": counter_delta(
            before.gated_ffn_envelope_us,
            after.gated_ffn_envelope_us,
        ),
        "grouped_moe_envelope_us": counter_delta(
            before.grouped_moe_envelope_us,
            after.grouped_moe_envelope_us,
        ),
        "cuda_moe_row_batch_envelope_us": counter_delta(
            before.cuda_moe_row_batch_envelope_us,
            after.cuda_moe_row_batch_envelope_us,
        ),
        "cuda_complete_moe_envelope_us": counter_delta(
            before.cuda_complete_moe_envelope_us,
            after.cuda_complete_moe_envelope_us,
        ),
        "cuda_fused_shared_expert_envelope_us": counter_delta(
            before.cuda_fused_shared_expert_envelope_us,
            after.cuda_fused_shared_expert_envelope_us,
        ),
        "cuda_gated_residual_envelope_us": counter_delta(
            before.cuda_gated_residual_envelope_us,
            after.cuda_gated_residual_envelope_us,
        ),
        "cuda_gated_attention_projection_envelope_us": counter_delta(
            before.cuda_gated_attention_projection_envelope_us,
            after.cuda_gated_attention_projection_envelope_us,
        ),
        "cuda_gated_attention_projection_launches": counter_delta(
            before.cuda_gated_attention_projection_launches,
            after.cuda_gated_attention_projection_launches,
        ),
        "cuda_gated_attention_projection_parallel_calls": counter_delta(
            before.cuda_gated_attention_projection_parallel_calls,
            after.cuda_gated_attention_projection_parallel_calls,
        ),
        "cuda_linear_projection_body_fusion_envelope_us": counter_delta(
            before.cuda_linear_projection_body_fusion_envelope_us,
            after.cuda_linear_projection_body_fusion_envelope_us,
        ),
        "cuda_device_router_handoff_envelope_us": counter_delta(
            before.cuda_device_router_handoff_envelope_us,
            after.cuda_device_router_handoff_envelope_us,
        ),
        "cuda_device_router_topk_enabled": after.cuda_device_router_topk_enabled,
        "cuda_device_router_topk_calls": counter_delta(
            before.cuda_device_router_topk_calls,
            after.cuda_device_router_topk_calls,
        ),
        "cuda_device_router_topk_full_logits_bytes_avoided": counter_delta(
            before.cuda_device_router_topk_full_logits_bytes_avoided,
            after.cuda_device_router_topk_full_logits_bytes_avoided,
        ),
        "cuda_device_router_topk_route_weight_upload_bytes_avoided": counter_delta(
            before.cuda_device_router_topk_route_weight_upload_bytes_avoided,
            after.cuda_device_router_topk_route_weight_upload_bytes_avoided,
        ),
        "cuda_device_router_row_batch_calls": counter_delta(
            before.cuda_device_router_row_batch_calls,
            after.cuda_device_router_row_batch_calls,
        ),
        "cuda_device_router_row_batch_tokens": counter_delta(
            before.cuda_device_router_row_batch_tokens,
            after.cuda_device_router_row_batch_tokens,
        ),
        "cuda_device_router_row_batch_launches_avoided": counter_delta(
            before.cuda_device_router_row_batch_launches_avoided,
            after.cuda_device_router_row_batch_launches_avoided,
        ),
        "cuda_device_router_row_batch_input_bytes_gathered": counter_delta(
            before.cuda_device_router_row_batch_input_bytes_gathered,
            after.cuda_device_router_row_batch_input_bytes_gathered,
        ),
        "linear_attention_envelope_us": counter_delta(
            before.linear_attention_envelope_us,
            after.linear_attention_envelope_us,
        ),
        "cuda_linear_attention_host_total_us": counter_delta(
            before.cuda_linear_attention_host_total_us,
            after.cuda_linear_attention_host_total_us,
        ),
        "cuda_linear_attention_total_device_ns": counter_delta(
            before.cuda_linear_attention_total_device_ns,
            after.cuda_linear_attention_total_device_ns,
        ),
        "cuda_linear_layer_graph_enabled": after.cuda_linear_layer_graph_enabled,
        "cuda_linear_layer_graph_mixed_indexed_canary_enabled": after.cuda_linear_layer_graph_mixed_indexed_canary_enabled,
        "cuda_linear_prefix_graph_enabled": after.cuda_linear_prefix_graph_enabled,
        "cuda_linear_prefix_graph_span": after.cuda_linear_prefix_graph_span,
        "cuda_linear_layer_graph_layer_start": after.cuda_linear_layer_graph_layer_start,
        "cuda_linear_layer_graph_layer_limit": after.cuda_linear_layer_graph_layer_limit,
        "cuda_linear_layer_graph_span": after.cuda_linear_layer_graph_span,
        "cuda_linear_layer_graph_fast_forward_canary_enabled": after.cuda_linear_layer_graph_fast_forward_canary_enabled,
        "cuda_linear_layer_graph_captures": counter_delta(
            before.cuda_linear_layer_graph_captures,
            after.cuda_linear_layer_graph_captures,
        ),
        "cuda_linear_layer_graph_launches": counter_delta(
            before.cuda_linear_layer_graph_launches,
            after.cuda_linear_layer_graph_launches,
        ),
        "cuda_linear_layer_graph_fast_forwards": counter_delta(
            before.cuda_linear_layer_graph_fast_forwards,
            after.cuda_linear_layer_graph_fast_forwards,
        ),
        "cuda_linear_layer_graph_nodes": counter_delta(
            before.cuda_linear_layer_graph_nodes,
            after.cuda_linear_layer_graph_nodes,
        ),
        "cuda_indexed_attention_device_position_enabled": after.cuda_indexed_attention_device_position_enabled,
        "cuda_indexed_attention_device_position_updates": counter_delta(
            before.cuda_indexed_attention_device_position_updates,
            after.cuda_indexed_attention_device_position_updates,
        ),
        "cuda_output_topk_envelope_us": counter_delta(
            before.cuda_output_topk_envelope_us,
            after.cuda_output_topk_envelope_us,
        ),
    });
    if let Some(fields) = summary.as_object_mut() {
        fields.insert("cuda_mapped_q4_router_tail_graph_enabled".into(),
            json!(after.cuda_mapped_q4_router_tail_graph_enabled));
        for (name, before, after) in [
            ("cuda_router_moe_layer_graph_captures", before.cuda_router_moe_layer_graph_captures, after.cuda_router_moe_layer_graph_captures),
            ("cuda_router_moe_layer_graph_launches", before.cuda_router_moe_layer_graph_launches, after.cuda_router_moe_layer_graph_launches),
            ("cuda_router_moe_layer_graph_nodes", before.cuda_router_moe_layer_graph_nodes, after.cuda_router_moe_layer_graph_nodes),
        ] {
            fields.insert(name.into(), json!(counter_delta(before, after)));
        }
        fields.insert("cache_pinned_batch_upload".into(), json!({
            "calls": counter_delta(before.weight_cache_pinned_batch_calls, after.weight_cache_pinned_batch_calls),
            "bytes": counter_delta(before.weight_cache_pinned_batch_bytes, after.weight_cache_pinned_batch_bytes),
            "transfer_segments": counter_delta(before.weight_cache_pinned_batch_segments, after.weight_cache_pinned_batch_segments),
            "pack_us": counter_delta(before.weight_cache_pinned_batch_pack_us, after.weight_cache_pinned_batch_pack_us),
            "source_wait_us": counter_delta(before.weight_cache_pinned_batch_wait_us, after.weight_cache_pinned_batch_wait_us),
            "capacity_bytes": after.weight_cache_pinned_batch_capacity_bytes,
            "timing_counters_may_overlap": true,
        }));
        fields.insert("terminal_device_island".into(), terminal_device_phase_summary(
            after.cuda_terminal_device_island_enabled,
            before.cuda_terminal_device_island_calls,
            after.cuda_terminal_device_island_calls,
            before.cuda_terminal_device_island_host_bytes_avoided,
            after.cuda_terminal_device_island_host_bytes_avoided,
        ));
        for (name, value) in [
            (
                "cuda_linear_attention_host_projection_weight_prepare_us",
                counter_delta(
                    before.cuda_linear_attention_host_projection_weight_prepare_us,
                    after.cuda_linear_attention_host_projection_weight_prepare_us,
                ),
            ),
            (
                "cuda_linear_attention_host_projection_workspace_setup_us",
                counter_delta(
                    before.cuda_linear_attention_host_projection_workspace_setup_us,
                    after.cuda_linear_attention_host_projection_workspace_setup_us,
                ),
            ),
            (
                "cuda_linear_attention_host_projection_kernel_submit_us",
                counter_delta(
                    before.cuda_linear_attention_host_projection_kernel_submit_us,
                    after.cuda_linear_attention_host_projection_kernel_submit_us,
                ),
            ),
            (
                "cuda_linear_attention_host_consumer_handoff_us",
                counter_delta(
                    before.cuda_linear_attention_host_consumer_handoff_us,
                    after.cuda_linear_attention_host_consumer_handoff_us,
                ),
            ),
            (
                "cuda_linear_attention_host_body_source_prepare_us",
                counter_delta(
                    before.cuda_linear_attention_host_body_source_prepare_us,
                    after.cuda_linear_attention_host_body_source_prepare_us,
                ),
            ),
            (
                "cuda_linear_attention_host_body_kernel_submit_us",
                counter_delta(
                    before.cuda_linear_attention_host_body_kernel_submit_us,
                    after.cuda_linear_attention_host_body_kernel_submit_us,
                ),
            ),
            (
                "cuda_linear_attention_host_output_boundary_us",
                counter_delta(
                    before.cuda_linear_attention_host_output_boundary_us,
                    after.cuda_linear_attention_host_output_boundary_us,
                ),
            ),
            (
                "cuda_linear_attention_host_output_weight_prepare_us",
                counter_delta(
                    before.cuda_linear_attention_host_output_weight_prepare_us,
                    after.cuda_linear_attention_host_output_weight_prepare_us,
                ),
            ),
            (
                "cuda_linear_attention_host_output_workspace_setup_us",
                counter_delta(
                    before.cuda_linear_attention_host_output_workspace_setup_us,
                    after.cuda_linear_attention_host_output_workspace_setup_us,
                ),
            ),
            (
                "cuda_linear_attention_host_output_kernel_submit_us",
                counter_delta(
                    before.cuda_linear_attention_host_output_kernel_submit_us,
                    after.cuda_linear_attention_host_output_kernel_submit_us,
                ),
            ),
            (
                "cuda_linear_attention_host_output_router_readback_us",
                counter_delta(
                    before.cuda_linear_attention_host_output_router_readback_us,
                    after.cuda_linear_attention_host_output_router_readback_us,
                ),
            ),
            (
                "cuda_linear_attention_host_output_finalize_us",
                counter_delta(
                    before.cuda_linear_attention_host_output_finalize_us,
                    after.cuda_linear_attention_host_output_finalize_us,
                ),
            ),
            (
                "cuda_linear_attention_host_output_total_us",
                counter_delta(
                    before.cuda_linear_attention_host_output_total_us,
                    after.cuda_linear_attention_host_output_total_us,
                ),
            ),
            (
                "cuda_linear_attention_host_body_state_finalize_us",
                counter_delta(
                    before.cuda_linear_attention_host_body_state_finalize_us,
                    after.cuda_linear_attention_host_body_state_finalize_us,
                ),
            ),
            (
                "cuda_linear_attention_host_projection_output_finalize_us",
                counter_delta(
                    before.cuda_linear_attention_host_projection_output_finalize_us,
                    after.cuda_linear_attention_host_projection_output_finalize_us,
                ),
            ),
            (
                "cuda_linear_attention_host_bridge_finalize_us",
                counter_delta(
                    before.cuda_linear_attention_host_bridge_finalize_us,
                    after.cuda_linear_attention_host_bridge_finalize_us,
                ),
            ),
        ] {
            fields.insert(name.to_owned(), Value::from(value));
        }
    }
    summary["cuda_sparse_indexed_attention"] = json!({
        "enabled": after.cuda_sparse_indexed_attention_enabled,
        "prompt_path_enabled": after.cuda_sparse_indexed_prompt_path_enabled,
        "context_capacity_rows": after.cuda_sparse_indexed_context_capacity_rows,
        "prompt_batch_enabled": after.cuda_sparse_indexed_prompt_batch_enabled,
        "prompt_batch_rows": after.cuda_sparse_indexed_prompt_batch_rows,
        "kv_cache_precision": after.cuda_sparse_indexed_kv_cache_precision,
        "host_kv_cache_precision": after.cuda_sparse_indexed_host_kv_cache_precision,
        "host_kv_storage_semantics": host_kv_storage_semantics(after.cuda_sparse_indexed_host_kv_cache_precision),
        "host_kv_cache_storage_bytes": after.cuda_sparse_indexed_host_tail_bytes,
        "bulk_host_prefix_staging_calls": counter_delta(
            before.cuda_sparse_indexed_bulk_prefix_calls,
            after.cuda_sparse_indexed_bulk_prefix_calls,
        ),
        "bulk_host_prefix_staging_bytes": counter_delta(
            before.cuda_sparse_indexed_bulk_prefix_bytes,
            after.cuda_sparse_indexed_bulk_prefix_bytes,
        ),
        "selected_prefix_cache_calls": counter_delta(
            before.cuda_sparse_indexed_selected_prefix_calls,
            after.cuda_sparse_indexed_selected_prefix_calls,
        ),
        "tiled_prompt_index_score_calls": counter_delta(
            before.cuda_sparse_indexed_tiled_index_calls,
            after.cuda_sparse_indexed_tiled_index_calls,
        ),
        "bf16_hot_set_gemm_enabled": after.cuda_sparse_indexed_bf16_gemm_enabled,
        "bf16_hot_set_gemm_calls": counter_delta(
            before.cuda_sparse_indexed_bf16_gemm_calls,
            after.cuda_sparse_indexed_bf16_gemm_calls,
        ),
        "bf16_hot_set_kernel_launches": counter_delta(
            before.cuda_sparse_indexed_bf16_gemm_kernel_launches,
            after.cuda_sparse_indexed_bf16_gemm_kernel_launches,
        ),
        "bf16_hot_set_gemm_launches": counter_delta(
            before.cuda_sparse_indexed_bf16_gemm_gemm_launches,
            after.cuda_sparse_indexed_bf16_gemm_gemm_launches,
        ),
        "bf16_hot_set_workspace_bytes": after.cuda_sparse_indexed_bf16_gemm_workspace_bytes,
        "exact_host_tail_enabled": after.cuda_sparse_indexed_host_tail_enabled,
        "exact_host_tail_gpu_rows": after.cuda_sparse_indexed_host_tail_gpu_rows,
        "exact_host_tail_bytes": after.cuda_sparse_indexed_host_tail_bytes,
        "exact_host_tail_mirror_calls": counter_delta(
            before.cuda_sparse_indexed_host_tail_mirror_calls,
            after.cuda_sparse_indexed_host_tail_mirror_calls,
        ),
        "exact_host_tail_mirror_bytes": counter_delta(
            before.cuda_sparse_indexed_host_tail_mirror_bytes,
            after.cuda_sparse_indexed_host_tail_mirror_bytes,
        ),
        "exact_host_tail_attention_calls": counter_delta(
            before.cuda_sparse_indexed_host_tail_attention_calls,
            after.cuda_sparse_indexed_host_tail_attention_calls,
        ),
        "bounded_gpu_kv_enabled": after.cuda_sparse_indexed_bounded_gpu_enabled,
        "device_kv_bytes": after.cuda_sparse_indexed_device_kv_bytes,
        "logical_device_kv_bytes": after.cuda_sparse_indexed_logical_device_kv_bytes,
        "device_kv_bytes_avoided": after.cuda_sparse_indexed_device_kv_bytes_avoided,
        "tiered_append_calls": counter_delta(
            before.cuda_sparse_indexed_tiered_append_calls,
            after.cuda_sparse_indexed_tiered_append_calls,
        ),
        "tiered_append_host_bytes": counter_delta(
            before.cuda_sparse_indexed_tiered_append_host_bytes,
            after.cuda_sparse_indexed_tiered_append_host_bytes,
        ),
        "decode_calls": counter_delta(
            before.cuda_sparse_indexed_decode_calls,
            after.cuda_sparse_indexed_decode_calls,
        ),
        "prompt_calls": counter_delta(
            before.cuda_sparse_indexed_prompt_calls,
            after.cuda_sparse_indexed_prompt_calls,
        ),
        "prompt_batches": counter_delta(
            before.cuda_sparse_indexed_prompt_batches,
            after.cuda_sparse_indexed_prompt_batches,
        ),
        "prompt_rows": counter_delta(
            before.cuda_sparse_indexed_prompt_rows,
            after.cuda_sparse_indexed_prompt_rows,
        ),
        "launches": counter_delta(
            before.cuda_sparse_indexed_launches,
            after.cuda_sparse_indexed_launches,
        ),
        "last_cache_rows_after": after.cuda_sparse_indexed_last_cache_rows_after,
        "last_selection_capacity": after.cuda_sparse_indexed_last_selection_capacity,
        "last_selected_token_count": after.cuda_sparse_indexed_last_selected_token_count,
    });
    summary
}

fn independent_work_ready(poisoned: bool, has_active_result: bool) -> bool {
    !poisoned && !has_active_result
}

fn next_work_unit_ordinal(completed_work_units: u64) -> u64 {
    completed_work_units.saturating_add(1)
}

fn completion_retains_work_state(termination: &str) -> bool {
    matches!(termination, "accepted_stop_token" | "max_decode_steps" | "fixed_decode_steps")
}

fn mark_discarded_work_receipt(receipt: &mut Value) {
    receipt["committed"] = json!(false);
    receipt["cross_request_kv_continuation"] = json!(false);
    receipt["context"]["tokens_seen"] = json!(0);
    if let Some(session) = receipt.get_mut("conversation_session").filter(|value| value.is_object()) {
        session["status"] = json!("discarded_for_warden_repair");
        session["stored_for_next_turn"] = json!(false);
        session["cache_rows"] = json!(0);
        session["next_append_pending_rows"] = json!(0);
    }
}

fn release_prompt_workspaces_before_decode_enabled() -> bool {
    matches!(
        std::env::var("LOKAI_QWEN4EXP_RELEASE_PROMPT_WORKSPACES_BEFORE_DECODE_CANARY"),
        Ok(value) if matches!(value.trim(), "1" | "true" | "on")
    )
}

fn decode_stream_bf16_projection_prewarm_enabled() -> bool {
    matches!(
        std::env::var("LOKAI_QWEN4EXP_CUDA_DECODE_STREAM_BF16_PROJECTION_PREWARM_CANARY"),
        Ok(value) if matches!(value.trim(), "1" | "true" | "on")
    )
}

#[cfg(target_os = "linux")]
fn rearm_independent_work_state(state: &mut RuntimeSession) -> Result<(), i32> {
    if state.completed_work_units == 0 {
        return Ok(());
    }
    reset_work_state(state)
}

#[cfg(target_os = "linux")]
fn reset_work_state(state: &mut RuntimeSession) -> Result<(), i32> {
    state.bridge.rearm_independent_work().map_err(|error| {
        diagnostic("independent_work_rearm_failed", error);
        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
    })?;
    #[cfg(feature = "vision-rows")]
    if state.sequence.image_layout().is_some() {
        state.bridge.set_image_layout(None).map_err(|error| {
            diagnostic("image_rotary_reset_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
    }
    state.sequence = Qwen4ExpSequenceState::new(state.executor.topology().clone())
        .map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    state.lifecycle = Qwen35SessionLifecycle::new();
    state.completion_channel = None;
    Ok(())
}

#[cfg(any(target_os = "linux", test))]
fn retained_work_input(
    work_contract: &[u8],
    transition: &PreparedSessionTransition,
    input: &[u32],
) -> Result<(Vec<u32>, bool), String> {
    lokai_model_qwen36_session::retained_work_input(work_contract, transition, input)
        .map_err(|error| error.replacen("qwen35_module_", "qwen4exp_", 1))
}

fn reuse_decode_workspace(continuation_append: bool, same_response: bool, input_rows: usize) -> bool {
    // A suspended answer resumes by consuming its one pending token, exactly
    // like the next decode iteration. New prompt rows still require rearming.
    continuation_append && same_response && input_rows == 1
}

fn reuse_prompt_expert_tier(continuation_append: bool, same_response: bool, enabled: bool) -> bool {
    continuation_append && !same_response && enabled
}

#[cfg(any(target_os = "linux", test))]
fn workspace_configuration_digest(values: impl IntoIterator<Item = (String, String)>,
    cublas: Option<[i32; 3]>) -> String {
    let selected: std::collections::BTreeMap<_, _> = values.into_iter().filter(|(key, _)| {
        (key.starts_with("LOKAI_QWEN4EXP_") || key.starts_with("LOKAI_ENGINE_CUDA_")
            || key.starts_with("LOKAI_CUDA_") || key == "CUBLAS_WORKSPACE_CONFIG")
            && !key.starts_with("LOKAI_QWEN4EXP_ABI_CANARY_")
            && !key.contains("_MAPPED_DECODE_") && !key.contains("_WEIGHT_CACHE")
            && key != "LOKAI_QWEN4EXP_CUDA_EXPERT_PACK_CACHE_BYTES"
    }).collect();
    hex_digest(&Sha256::digest(serde_json::to_vec(&(selected, cublas)).expect("workspace identity serializes")).into())
}

#[cfg(any(target_os = "linux", test))]
fn initial_workspace_calibration(payload: &RuntimePayload, authority: &ActivationAuthority,
    cublas: Option<[i32; 3]>)
    -> (Vec<(usize, usize)>, Value)
{
    use lokai_prefill_engine::workspace::{admit_workspace_calibration, WorkspaceCalibrationIdentity};
    let identity = WorkspaceCalibrationIdentity {
        model_id: payload.model_id.clone(), source_sha256: payload.expected_source_identity_sha256.clone(),
        module_build_sha256: hex_digest(&crate::MODULE_BUILD_SHA256),
        hardware_identity_sha256: authority.device_identity_sha256.as_ref()
            .unwrap_or(&authority.hardware_snapshot_sha256).clone(),
        configuration_sha256: workspace_configuration_digest(std::env::vars(), cublas),
        prefill_profile_id: payload.prefill_profile_id.clone(),
        context_capacity_rows: payload.context_capacity_rows,
    };
    let (samples, status) = match payload.prompt_workspace_calibration.as_ref() {
        None => (Vec::new(), "not_configured"),
        Some(_) if cublas.is_none() => (Vec::new(), "projection_library_unverified"),
        Some(document) => match admit_workspace_calibration(document, &identity) {
            Ok(samples) => (samples, "admitted"),
            Err(reason) => (Vec::new(), reason),
        },
    };
    let receipt = json!({"schema_version": "lokai.prefill.workspace_calibration_admission.v1",
        "identity": identity, "status": status, "accepted_samples": samples.len(),
        "projection_cublas_version": cublas,
        "admission_snapshot_sha256": authority.hardware_snapshot_sha256,
        "hardware_identity_basis": if authority.device_identity_sha256.is_some() {
            "verified_admitted_device" } else { "legacy_admission_snapshot" },
        "scope": "controller_supplied_estimate_allocation_recovery_authoritative",
        "stale_calibration_blocks_execution": false});
    (samples, receipt)
}

// A tile sample includes one in-place F32 slab for the whole layer-major
// pass. Charge the slab once, not once per tile or at the last prompt's size.
// A foreign calibration has no physical lease proof; only a live owner can
// account for a smaller slab on its first narrower follow-up.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug)]
struct SlabObservation {
    tile: usize,
    bytes: usize,
    slab_rows: usize,
    slab_bytes: usize,
    context_rows: usize,
    score_rows: usize,
    attention_tile_bytes: usize,
    prefix_rows: usize,
}

#[cfg(any(target_os = "linux", test))]
impl SlabObservation {
    fn measured(
        topology: &Qwen4ExpTopology, rows: usize, tile: usize, slab: usize,
        context_rows: usize, bytes: usize, largest_lease: usize, (score_rows, attention_tile_bytes): (usize, usize),
        prefix_rows: usize,
    ) -> Option<Self> {
        let slab_rows = rows.min(slab);
        let slab_bytes = slab_rows.checked_mul(topology.hidden_size)?
            .checked_mul(topology.hc_count)?.checked_mul(std::mem::size_of::<f32>())?;
        if tile < 2 || slab_rows < tile || largest_lease < slab_bytes || bytes <= slab_bytes
            || attention_tile_bytes % tile != 0 || attention_tile_bytes > bytes - slab_bytes
            || context_rows < rows || prefix_rows < rows || prefix_rows > context_rows || score_rows == 0 || score_rows > tile
        {
            return None;
        }
        Some(Self { tile, bytes, slab_rows, slab_bytes, context_rows, score_rows, attention_tile_bytes, prefix_rows })
    }

    fn for_append(
        self, topology: &Qwen4ExpTopology, samples: &[(usize, usize)], rows: usize,
        context_rows: usize, capacity: usize,
    ) -> Option<usize> {
        if samples != [(self.tile, self.bytes)] || rows < 2 || rows > self.tile ||
            topology.hidden_size.checked_mul(topology.hc_count)?.checked_mul(std::mem::size_of::<f32>())?
                != self.slab_bytes.checked_div(self.slab_rows)? || rows >= self.slab_rows || context_rows < self.context_rows ||
            context_rows > capacity || topology.index_compression_ratio == 0
        {
            return None;
        }
        let slab = (self.slab_bytes / self.slab_rows).checked_mul(rows)?;
        let block = topology.index_compression_ratio;
        let before = self.context_rows.div_ceil(block).checked_mul(self.score_rows)?
            .checked_mul(std::mem::size_of::<f32>())?;
        let after = context_rows.div_ceil(block).checked_mul(self.score_rows.min(rows))?
            .checked_mul(std::mem::size_of::<f32>())?;
        // Budget the full growth of the shared K/V staging bucket even when
        // the selector ultimately uses only a subset. Keep every other byte.
        let bucket = |n: usize| n.max(4096).checked_next_power_of_two()
            .unwrap_or(capacity).min(capacity);
        let extra = bucket(context_rows).checked_sub(bucket(self.prefix_rows))?
            .checked_mul(topology.full_num_key_value_heads)?
            .checked_mul(topology.full_head_dim)?.checked_mul(2 * std::mem::size_of::<f32>())?;
        let row_credit = self.attention_credit(rows)?;
        self.bytes.checked_sub(self.slab_bytes)?.checked_sub(before)?.checked_sub(row_credit)?
            .checked_add(slab)?.checked_add(after)?.checked_add(extra)
    }

    fn attention_credit(self, rows: usize) -> Option<usize> {
        self.tile.checked_sub(rows)?.checked_mul(self.attention_tile_bytes.checked_div(self.tile)?)
    }
}

/// Forecast the physical GPU workspace bytes needed for a prompt of `rows` rows,
/// given retained physical samples of (rows, bytes) from prior releases.
///
/// Model: measured interpolation plus the physical cost floor, not a promise
/// that unseen workspace shapes are affine. QSA allocation recovery handles
/// tile/union-buffer growth that exceeds the estimate.
/// - 0 valid samples: None (do not admit, trigger rebuild)
/// - 1 sample: for rows < sample_rows, return full sample bytes;
///   for rows >= sample_rows, proportional scaling
/// - 2+ samples: merge repeated rows, preserve lower-row cost peaks, and
///   interpolate/extrapolate using the nearest bounding observations.
///
/// Guarantees: never underestimates any observed anchor, preserves interior peaks,
/// handles non-monotonic observations and repeated rows. Integer overflow returns
/// None, triggering the conservative rebuild fallback.
fn retained_prompt_workspace_forecast(samples: &[(usize, usize)], rows: usize) -> Option<usize> {
    if rows == 0 {
        return None;
    }
    // Filter valid samples
    let valid: Vec<(usize, usize)> = samples
        .iter()
        .copied()
        .filter(|(r, b)| *r > 0 && *b > 0)
        .collect();
    if valid.is_empty() {
        return None;
    }

    // Merge repeated rows: keep the maximum bytes for each distinct row count
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (r, b) in &valid {
        if let Some(entry) = merged.iter_mut().find(|(mr, _)| mr == r) {
            if *b > entry.1 {
                entry.1 = *b;
            }
        } else {
            merged.push((*r, *b));
        }
    }
    merged.sort_by_key(|(r, _)| *r);

    if merged.len() == 1 {
        let (prev_rows, bytes) = merged[0];
        if rows >= prev_rows {
            // Scale up proportionally
            bytes.checked_mul(rows)?.checked_add(prev_rows.saturating_sub(1)).map(|v| v / prev_rows)
        } else {
            // Below the only observation: conservative full cost
            Some(bytes)
        }
    } else {
        // Physical floor: max observed bytes among samples with rows <= target.
        // If target is below all observations, use the global minimum.
        let floor = merged
            .iter()
            .filter(|(r, _)| *r <= rows)
            .map(|(_, b)| *b)
            .max()
            .unwrap_or_else(|| merged.iter().map(|(_, b)| *b).min().unwrap());

        let estimate = if let Some((_, bytes)) = merged.iter().find(|(r, _)| *r == rows) {
            *bytes
        } else if rows < merged[0].0 {
            merged[0].1
        } else {
            let upper = merged.iter().position(|(r, _)| *r > rows)
                .unwrap_or(merged.len() - 1);
            let (r1, b1) = merged[upper - 1];
            let (r2, b2) = merged[upper];
            let numerator = b2.saturating_sub(b1).checked_mul(rows - r1)?;
            b1.checked_add(numerator.div_ceil(r2 - r1))?
        };
        Some(estimate.max(floor))
    }
}

#[cfg(any(target_os = "linux", test))]
fn observe_prompt_workspace(samples: &mut Vec<(usize, usize)>, rows: usize, bytes: usize) {
    if rows == 0 || bytes == 0 {
        return;
    }
    if let Some((_, maximum)) = samples.iter_mut().find(|(observed, _)| *observed == rows) {
        *maximum = (*maximum).max(bytes);
    } else {
        samples.push((rows, bytes));
    }
}

#[cfg(any(target_os = "linux", test))]
fn prompt_tile_for_workspace(samples: &[(usize, usize)], requested: usize, available: usize)
    -> Option<usize> {
    let (mut low, mut high) = (2usize, requested);
    let mut admitted = None;
    while low <= high {
        let rows = low + (high - low) / 2;
        if retained_prompt_workspace_forecast(samples, rows).is_some_and(|bytes| bytes <= available) {
            admitted = Some(rows);
            low = rows + 1;
        } else {
            high = rows - 1;
        }
    }
    admitted
}

#[cfg(any(target_os = "linux", test))]
fn balanced_prompt_tile(rows: usize, admitted: usize) -> usize {
    // Keep the minimum number of tiles but avoid moving a recurrent boundary
    // for every small change in free memory. Never exceed measured headroom.
    if admitted < 3 || rows <= admitted {
        return admitted;
    }
    let count = rows.div_ceil(admitted);
    let minimum = rows.div_ceil(count);
    // Align to the wide producer first and to a recurrent chunk if necessary.
    for alignment in [128, 16] {
        if let Some(width) = minimum.checked_next_multiple_of(alignment) {
            if width <= admitted && rows % width != 1 {
                return width;
            }
        }
    }
    admitted
}

#[cfg(any(target_os = "linux", test))]
fn prompt_workspace_sample_rows(rows: usize, tile: usize) -> usize {
    if tile >= 3 && rows == tile.saturating_add(1) { tile - 1 } else { rows.min(tile) }
}

#[cfg(any(target_os = "linux", test))]
fn subtract_retained_expert_counters(before: &Value, after: &mut Value) {
    for name in ["layer_calls", "overlay_hits", "adaptive_hits", "misses",
        "collision_fallbacks", "mapped_payload_bytes_fetched"] {
        if let Some(end) = after[name].as_u64() {
            after[name] = json!(end.saturating_sub(before[name].as_u64().unwrap_or(0)));
        }
    }
    if let Some(tier) = after["static_resident"].as_object_mut() {
        let gathered = tier.get("descriptor_gathers").and_then(Value::as_u64).unwrap_or(0);
        let previous = before["static_resident"]["descriptor_gathers"].as_u64().unwrap_or(0);
        tier.insert("descriptor_gathers".into(), json!(gathered.saturating_sub(previous)));
        for name in ["upload_us", "upload_copies", "uploaded_payload_bytes"] {
            let end = tier.get(name).and_then(Value::as_u64).unwrap_or(0);
            let previous = before["static_resident"][name].as_u64().unwrap_or(0);
            tier.insert(name.into(), json!(end.saturating_sub(previous)));
        }
    }
}

#[cfg(target_os = "linux")]
fn execute_prompt(
    state: &mut RuntimeSession,
    input_token_ids: &[u32],
    top_k: usize,
    profile_id: &str,
    chunk_rows: usize,
    evidence_pipeline: Option<&RoutingEvidencePipeline>,
    mut prompt_counts: Option<&mut MappedQ4PromptRouteCounts>,
) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>), i32> {
    let route_capacity = input_token_ids
        .len()
        .checked_mul(state.executor.topology().layer_kinds.len())
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let slab_rows = layer_major_prompt_slab_rows(profile_id, input_token_ids.len(), chunk_rows)?;
    if slab_rows.is_some() && !state.executor.layer_major_prompt_device_state_enabled() {
        diagnostic("layer_major_prompt_provider_unavailable", profile_id);
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }
    let work_rows = slab_rows.unwrap_or(chunk_rows);
    let chunk_count = input_token_ids.len().div_ceil(work_rows);
    let progress = std::env::var("LOKAI_ACTION_MODEL_PROGRESS_FILE")
        .is_ok_and(|value| !value.trim().is_empty());
    let mut output = None;
    let mut all_routes = Vec::with_capacity(if evidence_pipeline.is_some() { 0 } else { route_capacity });
    for (chunk_index, token_chunk) in input_token_ids.chunks(work_rows).enumerate() {
        let token_offset = chunk_index
            .checked_mul(work_rows)
            .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
        let final_chunk = chunk_index + 1 == chunk_count;
        let control = prompt_control::PromptControl::new(&state.cancellation_epoch, progress,
            token_chunk.len(), chunk_index, chunk_count);
        let result = if slab_rows.is_some() && (token_chunk.len() > chunk_rows
            || (layer_major_single_tile_enabled() && token_chunk.len() >= 2)) {
            state.executor.execute_layer_major_prefill_controlled(&state.source, token_chunk, chunk_rows,
                if final_chunk { top_k } else { 0 }, &mut state.sequence, Some(&control))
                .map(|(output, routes)| (final_chunk.then_some(output), routes))
        } else if final_chunk {
            state
                .executor
                .execute_chunk_topk_with_routing_trace_controlled(
                    &state.source,
                    token_chunk,
                    1,
                    top_k,
                    &mut state.sequence,
                    Some(&control),
                )
                .map(|(output, routes)| (Some(output), routes))
        } else {
            state
                .executor
                .execute_chunk_body_with_routing_trace_controlled(
                    &state.source,
                    token_chunk,
                    &mut state.sequence,
                    Some(&control),
                )
                .map(|routes| (None, routes))
        };
        let (next_output, mut routes) = result.map_err(|error| {
            if matches!(error, lokai_model_qwen4_exp_core::executor::ExecutorError::Cancelled) {
                return LOKAI_RUNTIME_STATUS_CANCELLED;
            }
            diagnostic(
                "prompt_chunk_execute_failed",
                format!(
                    "profile={} chunk_index={} token_offset={} chunk_rows={} error={error}",
                    profile_id,
                    chunk_index,
                    token_offset,
                    token_chunk.len(),
                ),
            );
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
        // Placement needs the same observations whether the trace is retained here or moved.
        if let Some(counts) = prompt_counts.as_deref_mut() {
            counts.observe(state.executor.topology(), &routes).map_err(|error| {
                diagnostic("mapped_q4_prompt_route_count_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        }
        for route in &mut routes {
            route.token_offset = route
                .token_offset
                .checked_add(token_offset)
                .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        }
        if let Some(pipeline) = evidence_pipeline {
            pipeline.send(token_offset, token_chunk.to_vec(), routes)?;
        } else {
            all_routes.extend(routes);
        }
        if let Some(next_output) = next_output {
            output = Some(next_output);
        }
    }
    if !all_routes.is_sorted_by_key(|route| (route.token_offset, route.layer_index)) {
        all_routes.sort_by_key(|route| (route.token_offset, route.layer_index));
    }
    output
        .map(|output| (output, all_routes))
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)
}

fn index_generation_rows(maximum_steps: usize) -> usize {
    maximum_steps.saturating_sub(1)
}

#[cfg(target_os = "linux")]
fn execute_work(
    state: &mut RuntimeSession,
    request: &LokaiExecuteRequestV1,
    work_contract: &[u8],
    work_contract_sha256: [u8; 32],
    work_authority: Option<WorkAuthority>,
    input_token_ids: Vec<u32>,
    work_unit_ordinal: u64,
    #[cfg(feature = "vision-rows")] image: Option<image_work::Projection>,
) -> Result<ExecutionBuffers, i32> {
    let preparation_started = Instant::now();
    let batched_route_evidence = environment_enabled("LOKAI_QWEN4EXP_CUDA_BATCHED_ROUTE_EVIDENCE_CANARY");
    let session_contract = work_session_contract(work_contract).map_err(|error| {
        diagnostic("work_session_contract_failed", error);
        LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED
    })?;
    let rearmed = state.lifecycle.owner_rearm_required(&session_contract).map_err(|error| {
        diagnostic("work_session_rearm_contract_failed", error);
        LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED
    })?;
    let lifecycle_contract = if rearmed {
        rearm_independent_work_state(state)?;
        session_contract.after_owner_rearm()
    } else {
        session_contract
    };
    let transition = state.lifecycle.prepare(&lifecycle_contract).map_err(|error| {
        diagnostic("work_session_transition_failed", error);
        LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED
    })?;
    if transition.cache_rows_before != state.sequence.tokens_seen as u64 {
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }
    let transport_input_tokens = input_token_ids.len();
    let (input_token_ids, same_response_parent) =
        retained_work_input(work_contract, &transition, &input_token_ids).map_err(|error| {
            diagnostic("work_session_input_failed", error);
            LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED
        })?;
    #[cfg(feature = "vision-rows")]
    let image_receipt = if let Some(image) = image {
        if transition.cache_rows_before != 0 || same_response_parent {
            return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
        }
        let layout = state.sequence.bind_image(&input_token_ids, image.grid, image.values)
            .map_err(|_| LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED)?;
        state.bridge.set_image_layout(Some(layout.merged_shape())).map_err(|error| {
            diagnostic("image_rotary_config_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
        Some(image.receipt)
    } else {
        None
    };
    let allow_adaptive = request.execution_flags & LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS != 0;
    let capture_topk = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE != 0;
    let capture_tensor_touch = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE != 0;
    if capture_tensor_touch && state.tensor_touch_plan.is_none() {
        let admission = state.source.admission_receipt();
        state.tensor_touch_plan = Some(execution_trace::TensorTouchPlan::open(
            &state.payload.pack_root,
            decode_sha256(&admission.authoring_receipt_sha256)?,
            decode_sha256(&admission.source_identity_sha256)?,
            decode_sha256(&admission.tensor_map_sha256)?,
            admission.tensor_count,
            state.executor.topology().layer_kinds.len(),
        ).map_err(|error| {
            diagnostic("tensor_touch_plan_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?);
    }
    let maximum_steps = if allow_adaptive {
        request.maximum_steps
    } else {
        request.requested_steps
    } as usize;
    let contract = completion_contract(
        work_contract,
        request.requested_steps as usize,
        maximum_steps,
        state.executor.topology().vocab_size,
    )
    .map_err(|error| {
        diagnostic(
            "completion_contract_failed",
            format!(
                "requested_steps={} maximum_steps={} error={error}",
                request.requested_steps, request.maximum_steps,
            ),
        );
        LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED
    })?;
    if contract.enabled != allow_adaptive {
        diagnostic(
            "completion_contract_mode_mismatch",
            format!(
                "contract_enabled={} allow_adaptive={}",
                contract.enabled, allow_adaptive,
            ),
        );
        return Err(LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED);
    }
    let authorized_generation_bound = maximum_steps;
    let maximum_steps = context_bounded_generation_steps(
        state.sequence.tokens_seen, input_token_ids.len(), state.payload.context_capacity_rows,
        authorized_generation_bound, allow_adaptive,
    ).map_err(|error| {
        diagnostic("generation_context_admission_failed", error);
        LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT
    })?;
    let context_limited_generation = maximum_steps < authorized_generation_bound;
    // The transport prompt is ignored for a pending-token renewal. Its
    // synthetic assistant opening must not reopen a closed reasoning channel.
    let mut completion_state = AdaptiveCompletionState::new(&contract);
    let prior_channel = state.completion_channel.filter(|_| same_response_parent);
    if let Some(cursor) = prior_channel {
        completion_state.resume_channel(&contract, cursor).map_err(|error| {
            diagnostic("completion_channel_resume_failed", error);
            LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT
        })?;
    }
    let contract_ready_us = elapsed_us(preparation_started);
    let decode_workspace_reused = reuse_decode_workspace(
        transition.continuation_append, same_response_parent, input_token_ids.len(),
    );
    let mut retained_prompt_experts = reuse_prompt_expert_tier(
        transition.continuation_append, same_response_parent,
        environment_enabled("LOKAI_QWEN4EXP_CUDA_REUSE_RETAINED_PROMPT_EXPERTS"),
    );
    let mut reused_mapped_q4 = if retained_prompt_experts || (decode_workspace_reused
        && environment_enabled("LOKAI_QWEN4EXP_CUDA_REUSE_SAME_RESPONSE_EXPERTS"))
    {
        state.bridge.retained_mapped_q4_decode()
    } else { None };
    if reused_mapped_q4.is_none() {
        state.bridge.pause_mapped_q4_decode().map_err(|error| {
            diagnostic("mapped_q4_decode_retire_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
    } else if retained_prompt_experts {
        state.bridge.suspend_retained_mapped_q4_decode_for_prompt();
    }
    let mut mapped_q4_counters_before = if reused_mapped_q4.is_some() {
        state.bridge.mapped_q4_decode_cache_receipt().map_err(|error| {
            diagnostic("mapped_q4_adaptive_start_receipt_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?
    } else { None };
    if transition.continuation_append && !decode_workspace_reused {
        state.bridge.prepare_retained_prompt().map_err(|error| {
            diagnostic("retained_prompt_workspace_prepare_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
    }
    let workspace_ready_us = elapsed_us(preparation_started);
    let index_required_rows = state.sequence.tokens_seen.checked_add(input_token_ids.len())
        // Prompt logits already predict the first output; only later outputs append KV.
        .and_then(|rows| rows.checked_add(index_generation_rows(maximum_steps)))
        .ok_or(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT)?;
    let mut index_growth_budget = None;
    let mut index_growth_peak = 0;
    let mut index_reclaimed_expert_tier = false;
    if reused_mapped_q4.is_some() {
        index_growth_peak = state.bridge.indexed_work_replacement_bytes(index_required_rows)
            .map_err(|error| {
                diagnostic("index_growth_peak_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        if index_growth_peak > 0 {
            let budget = state.bridge.retained_prompt_workspace_budget().map_err(|error| {
                diagnostic("index_growth_budget_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
            index_growth_budget = Some(budget);
            if index_growth_peak > budget {
                // The expert tier is replaceable; the retained sequence is not.
                state.bridge.pause_mapped_q4_decode().map_err(|error| {
                    diagnostic("index_growth_expert_retire_failed", error);
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
                retained_prompt_experts = false;
                reused_mapped_q4 = None;
                mapped_q4_counters_before = None;
                index_reclaimed_expert_tier = true;
            }
        }
    }
    let index_memory_admission = state.bridge.prepare_indexed_work_memory(index_required_rows)
        .map_err(|error| {
            diagnostic("indexed_work_memory_prepare_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
    let index_ready_us = elapsed_us(preparation_started);
    let prompt_profile = select_prompt_profile(&state.payload, input_token_ids.len());
    let requested_prompt_chunk_rows = prompt_chunk_rows(
        &prompt_profile.effective_profile_id, input_token_ids.len())?;
    let mut effective_prompt_chunk_rows = requested_prompt_chunk_rows;
    let tile_admission = prompt_profile.effective_profile_id == NATIVE_SM80_DIRECT_PROFILE_ID
        && environment_enabled("LOKAI_QWEN4EXP_CUDA_PROMPT_WORKSPACE_TILE_ADMISSION_CANARY");
    if tile_admission && (!layer_major_single_tile_enabled()
        || !environment_enabled("LOKAI_QWEN4EXP_CUDA_LAYER_MAJOR_PREFILL_CANARY")) {
        diagnostic("prompt_tile_admission_requires_layer_major_single_tile", "profile dependency");
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let slab_accounting = tile_admission && environment_enabled("LOKAI_QWEN4EXP_CUDA_SLAB_AWARE_ADMISSION");
    let reserved_rows = index_memory_admission["reserved_rows"].as_u64().unwrap_or(0) as usize;
    let prefix_rows = state.sequence.tokens_seen.saturating_add(input_token_ids.len());
    let mut retained_expert_workspace_admission = Value::Null;
    if retained_prompt_experts && reused_mapped_q4.is_some() {
        let sample_rows = if tile_admission { effective_prompt_chunk_rows } else { input_token_ids.len() };
        let baseline = retained_prompt_workspace_forecast(&state.prompt_workspace_samples, sample_rows);
        let slab_forecast = if slab_accounting && sample_rows == input_token_ids.len() {
            state.prompt_slab.and_then(|slab| slab.for_append(state.executor.topology(),
                &state.prompt_workspace_samples, sample_rows, reserved_rows,
                state.payload.context_capacity_rows))
        } else { None };
        let mut forecast = slab_forecast.or(baseline);
        let mut available = state.bridge.retained_prompt_workspace_budget().map_err(|error| {
            diagnostic("retained_prompt_workspace_budget_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
        if tile_admission && !forecast.is_some_and(|required| required <= available) {
            if let Some(rows) = prompt_tile_for_workspace(&state.prompt_workspace_samples,
                requested_prompt_chunk_rows, available).filter(|&rows|
                    layer_major_prompt_geometry(input_token_ids.len(), rows, true))
            {
                let balanced = if environment_enabled("LOKAI_QWEN4EXP_CUDA_BALANCED_PROMPT_TILES") {
                    balanced_prompt_tile(input_token_ids.len(), rows)
                } else { rows };
                let candidate = retained_prompt_workspace_forecast(&state.prompt_workspace_samples, balanced);
                if candidate.is_some_and(|required| required <= available) {
                    effective_prompt_chunk_rows = balanced;
                    forecast = candidate;
                } else {
                    effective_prompt_chunk_rows = rows;
                    forecast = retained_prompt_workspace_forecast(&state.prompt_workspace_samples, rows);
                }
            }
        }
        let reclaimed = if forecast.is_some_and(|required| required > available) {
            state.bridge.release_replaceable_prompt_weights_for_workspace().map_err(|error| {
                diagnostic("retained_prompt_replaceable_reclaim_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?
        } else { 0 };
        if reclaimed > 0 {
            available = state.bridge.retained_prompt_workspace_budget().map_err(|error| {
                diagnostic("retained_prompt_workspace_recheck_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        }
        let admitted = forecast.is_some_and(|required| required <= available);
        retained_expert_workspace_admission = json!({
            "basis": if slab_forecast.is_some() && effective_prompt_chunk_rows == sample_rows {
                "measured_layer_slab_and_index_geometry"
            } else { "measured_interpolation_with_physical_floor_and_qsa_allocation_recovery" },
            "unadjusted_forecast_bytes": baseline, "slab_forecast_bytes": slab_forecast,
            "attention_tile_credit_bytes": slab_forecast.and_then(|_|
                state.prompt_slab?.attention_credit(sample_rows)),
            "requested_prompt_rows": input_token_ids.len(),
            "requested_tile_rows": requested_prompt_chunk_rows,
            "effective_tile_rows": effective_prompt_chunk_rows,
            "physical_sample_row_basis": if tile_admission { "execution_tile_width" } else { "total_prompt_rows_legacy" },
            "physical_samples": state.prompt_workspace_samples,
            "sample_count": state.prompt_workspace_samples.len(),
            "forecast_bytes": forecast, "available_after_reserve_bytes": available,
            "reclaimed_replaceable_expert_bytes": reclaimed,
            "admitted": admitted, "sequence_state_preserved": true,
            "fallback": if admitted { "none" } else { "rebuild_expert_tiers_after_prompt" },
        });
        if !admitted {
            state.bridge.pause_mapped_q4_decode().map_err(|error| {
                diagnostic("mapped_q4_workspace_pressure_retire_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
            retained_prompt_experts = false;
            reused_mapped_q4 = None;
            mapped_q4_counters_before = None;
        }
    }
    let top_k = if capture_topk {
        request.topk_trace_width as usize
    } else {
        1
    };
    let mut sampler = state.sampler.clone();
    let initial_rng_state = sampler.rng_state();
    let initial_sample_draws = sampler.draws();
    let projection_top_k = top_k.max(sampler.policy().required_candidates());
    if projection_top_k > state.executor.topology().vocab_size {
        return Err(LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT);
    }
    let started = Instant::now();
    let preparation_us = elapsed_us(preparation_started);
    let evidence_pipeline = if environment_enabled("LOKAI_QWEN4EXP_CUDA_ASYNC_ROUTE_EVIDENCE_CANARY")
        && !environment_enabled("LOKAI_QWEN4EXP_CUDA_DEFERRED_ROUTE_TRACE_CAPTURE_DISABLED_CANARY")
        && !environment_enabled("LOKAI_QWEN4EXP_CUDA_DEFERRED_ROUTE_TRACE_MATERIALIZE_DISABLED_CANARY")
    {
        Some(RoutingEvidencePipeline::start(state.executor.topology().clone(),
            state.payload.expected_source_identity_sha256.clone())?)
    } else { None };
    let device_cache_before = state.bridge.device_expert_cache_snapshot()
        .map_err(|error| {
            diagnostic("device_expert_cache_receipt_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?.unwrap_or([0; 4]);
    let cpu_miss_before = state.bridge.native_cpu_miss_snapshot()
        .map_err(|error| { diagnostic("native_cpu_miss_receipt_failed", error); LOKAI_RUNTIME_STATUS_EXECUTION_FAILED })?;
    let bridge_before_prompt = state.bridge.stats();
    let _file_stage_work = state.bridge.file_stage_work().map_err(|error| {
        diagnostic("file_stage_work_begin_failed", error); LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
    })?;
    let file_stage_before = state.bridge.file_stage_snapshot().map_err(|error| {
        diagnostic("file_stage_receipt_failed", error); LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
    })?;
    let prompt_started = Instant::now();
    let mut prompt_counts = state.bridge.mapped_q4_prompt_route_counts(state.executor.topology())
        .map_err(|error| {
            diagnostic("mapped_q4_prompt_counts_prepare_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
    let (mut output, mut prompt_routes) = execute_prompt(
        state,
        &input_token_ids,
        projection_top_k,
        &prompt_profile.effective_profile_id,
        effective_prompt_chunk_rows,
        evidence_pipeline.as_ref(),
        prompt_counts.as_mut(),
    )?;
    #[cfg(feature = "vision-rows")]
    if image_receipt.is_some() {
        state.sequence.finish_image_prefill().map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    }
    let prompt_execute_us = elapsed_us(prompt_started);
    diagnostic(
        "prompt_complete",
        format!(
            "profile={} input_tokens={} route_records={}",
            prompt_profile.effective_profile_id,
            input_token_ids.len(),
            prompt_routes.len(),
        ),
    );
    let released_at_terminal_bytes = output.prompt_workspace_released_bytes;
    let prompt_retirement_started = Instant::now();
    let released_prompt_workspace_bytes =
        if !decode_workspace_reused
            && release_prompt_workspaces_before_decode_enabled()
            && released_at_terminal_bytes == 0
        {
            state
                .bridge
                .release_prompt_workspaces_before_decode()
                .map_err(|error| {
                    diagnostic("prompt_workspace_release_failed", error);
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?
        } else {
            released_at_terminal_bytes
        };
    let mut released_slab_bytes = None;
    if released_prompt_workspace_bytes > 0 {
        if !decode_workspace_reused {
            let sample_rows = if tile_admission {
                prompt_workspace_sample_rows(input_token_ids.len(), effective_prompt_chunk_rows)
            } else { input_token_ids.len() };
            let released = state.bridge.last_prompt_gpu_workspace_released_bytes();
            observe_prompt_workspace(&mut state.prompt_workspace_samples, sample_rows, released);
            if slab_accounting && state.prompt_workspace_samples.as_slice() == [(sample_rows, released)] {
                let slab = layer_major_prompt_slab_rows(&prompt_profile.effective_profile_id,
                    input_token_ids.len(), effective_prompt_chunk_rows)?;
                state.prompt_slab = slab.and_then(|slab| SlabObservation::measured(
                    state.executor.topology(), input_token_ids.len(), sample_rows, slab, reserved_rows,
                    released, state.bridge.largest_released_prompt_layer_lease(),
                    state.bridge.released_prompt_attention_geometry(sample_rows)?, prefix_rows));
                released_slab_bytes = state.prompt_slab.map(|slab| slab.slab_bytes);
            } else if state.prompt_workspace_samples.len() != 1 {
                state.prompt_slab = None;
            }
        }
        diagnostic(
            "prompt_workspace_release_complete",
            format!("released_bytes={released_prompt_workspace_bytes}"),
        );
    }
    let prompt_retirement_us = elapsed_us(prompt_retirement_started);
    let decode_prewarm_started = Instant::now();
    let (mapped_q4_layers, mapped_q4_resident_experts, mapped_q4_hot_bytes, mapped_q4_defer_admission) =
        if let Some((layers, resident, bytes)) = reused_mapped_q4 {
            let resident = if retained_prompt_experts {
                state.bridge.resume_retained_mapped_q4_decode_after_prompt().map_err(|error| {
                    diagnostic("mapped_q4_retained_prompt_resume_failed", error);
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?
            } else { resident };
            (layers, resident, bytes, false)
        } else {
            state.bridge.prepare_mapped_q4_decode(state.executor.topology(), prompt_counts).map_err(|error| {
            diagnostic("mapped_q4_decode_prepare_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?
        };
    if mapped_q4_layers != 0 {
        diagnostic("mapped_q4_decode_ready",
            format!("layers={mapped_q4_layers} resident_experts={mapped_q4_resident_experts} hot_bytes={mapped_q4_hot_bytes}"));
    }
    if !decode_workspace_reused && decode_stream_bf16_projection_prewarm_enabled() {
        state
            .bridge
            .prepare_decode_execution_stream_bf16_projection(state.executor.topology().hidden_size)
            .map_err(|error| {
                diagnostic("decode_stream_bf16_projection_prewarm_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
    }
    let decode_prewarm_us = elapsed_us(decode_prewarm_started);
    let prompt_wall_us = elapsed_us(prompt_started);
    let bridge_after_prompt = state.bridge.stats();
    let mut route_digest = Sha256::new();
    route_digest.update(b"lokai.qwen4exp.routing-trace-digest.v1");
    let mut route_record_count = 0u64;
    let prompt_route_evidence_started = Instant::now();
    update_route_digest(
        &mut route_digest,
        &mut route_record_count,
        &mut prompt_routes,
        batched_route_evidence,
    );
    let prompt_route_evidence_us = elapsed_us(prompt_route_evidence_started);
    let mut expert_routing_routes = prompt_routes;
    let mut generated = Vec::with_capacity(maximum_steps);
    let mut topk_rows = Vec::with_capacity(maximum_steps);
    let mut decode_control_us = 0u64;
    let mut decode_executor_us = 0u64;
    let mut decode_route_evidence_us = 0u64;
    let stop_reason;
    let mut action_progress = action_progress::ModelActionProgress::from_environment();
    let decode_started = Instant::now();
    loop {
        let control_started = Instant::now();
        if state.cancellation_epoch.load(Ordering::Acquire) > 0 {
            action_progress.flush_text(&generated);
            return Err(LOKAI_RUNTIME_STATUS_CANCELLED);
        }
        let topk = exact_topk(&output).map_err(|status| {
            diagnostic(
                "decode_output_topk_failed",
                format!(
                    "generated_steps={} logits={} status={status}",
                    generated.len(),
                    output.logits.len(),
                ),
            );
            status
        })?;
        let next_token = sampler.select(&topk.token_ids, &topk.logit_values).map_err(|error| {
            diagnostic("token_sampling_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
        if capture_topk {
            topk_rows.push(TopKTraceRow {
                step: generated.len(),
                selected_token_id: next_token,
                token_ids: topk.token_ids.iter().take(top_k).copied().collect(),
                logit_values: topk.logit_values.iter().take(top_k).copied().collect(),
            });
        }
        generated.push(next_token);
        let completed = completion_state.observe_next(&contract, next_token as usize);
        action_progress.observe(&generated, completed);
        if completed {
            decode_control_us = decode_control_us.saturating_add(elapsed_us(control_started));
            stop_reason = completion_state.terminated_by.clone();
            break;
        }
        if generated.len() >= maximum_steps {
            action_progress.flush_text(&generated);
            decode_control_us = decode_control_us.saturating_add(elapsed_us(control_started));
            completion_state.finalize_budget(&contract);
            stop_reason = if context_limited_generation {
                "context_capacity_reached".to_owned()
            } else if allow_adaptive {
                "maximum_adaptive_steps".to_owned()
            } else {
                "requested_steps_complete".to_owned()
            };
            break;
        }
        decode_control_us = decode_control_us.saturating_add(elapsed_us(control_started));
        let executor_started = Instant::now();
        let (next_output, mut routes) = state
            .executor
            .execute_chunk_topk_with_routing_trace(
                &state.source,
                &[next_token],
                1,
                projection_top_k,
                &mut state.sequence,
            )
            .map_err(|error| {
                diagnostic(
                    "decode_token_execute_failed",
                    format!(
                        "generated_steps={} next_token={} error={error}",
                        generated.len(),
                        next_token,
                    ),
                );
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        if mapped_q4_defer_admission && generated.len() == 1 {
            state.bridge.admit_mapped_q4_after_first_decode_step(state.executor.topology())
                .map_err(|error| {
                    diagnostic("mapped_q4_decode_deferred_admission_failed", error);
                    LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
                })?;
        }
        decode_executor_us = decode_executor_us.saturating_add(elapsed_us(executor_started));
        state.bridge.write_decode_layer_snapshot(work_unit_ordinal, generated.len())
            .map_err(|error| {
                diagnostic("decode_layer_snapshot_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        let route_evidence_started = Instant::now();
        let decode_token_offset = input_token_ids
            .len()
            .checked_add(generated.len().saturating_sub(1))
            .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        for route in &mut routes {
            route.token_offset = route
                .token_offset
                .checked_add(decode_token_offset)
                .ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
        }
        if let Some(pipeline) = &evidence_pipeline {
            pipeline.send(decode_token_offset, vec![next_token], routes)?;
        } else {
            update_route_digest(&mut route_digest, &mut route_record_count, &mut routes, batched_route_evidence);
            expert_routing_routes.extend(routes);
        }
        decode_route_evidence_us =
            decode_route_evidence_us.saturating_add(elapsed_us(route_evidence_started));
        output = next_output;
    }
    let decode_wall_us = elapsed_us(decode_started);
    let progress_drained = lokai_runtime_core::finish_action_progress();
    let mut mapped_q4_adaptive_cache = state.bridge.mapped_q4_decode_cache_receipt().map_err(|error| {
        diagnostic("mapped_q4_adaptive_receipt_failed", error);
        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
    })?;
    if let (Some(before), Some(after)) = (mapped_q4_counters_before.as_ref(), mapped_q4_adaptive_cache.as_mut()) {
        subtract_retained_expert_counters(before, after);
    }
    let device_expert_cache = state.bridge.device_expert_cache_snapshot()
        .map_err(|error| {
            diagnostic("device_expert_cache_receipt_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?.map(|after| {
            let [calls, hits, misses, collision_fallbacks] =
                std::array::from_fn(|i| after[i].saturating_sub(device_cache_before[i]));
            json!({
            "schema": "lokai.device-expert-cache.v1",
            "calls": calls, "hits": hits, "misses": misses,
            "collision_fallbacks": collision_fallbacks,
            "snapshot_scope": "completed_decode_boundary",
            "selection_scope": "nonresident_expert_selections",
            "counter_scope": "this_request",
            "cache_lifetime": "native_model_owner",
            "copy_configuration": state.bridge.device_expert_cache_copy_configuration(),
            "hot_path_host_counter_reads": 0,
        })});
    let native_cpu_miss = state.bridge.native_cpu_miss_snapshot()
        .map_err(|error| { diagnostic("native_cpu_miss_receipt_failed", error); LOKAI_RUNTIME_STATUS_EXECUTION_FAILED })?
        .map(|mut after| {
            for key in ["jobs", "experts", "compute_us", "failures"] {
                let before = cpu_miss_before.as_ref().and_then(|v| v[key].as_u64()).unwrap_or(0);
                after[key] = json!(after[key].as_u64().unwrap_or(0).saturating_sub(before));
            }
            after["scope"] = json!("this_request_completed_cpu_jobs");
            after
        });
    let bridge_after_decode = state.bridge.stats();
    let file_expert_shuttle = state.bridge.file_stage_snapshot().map_err(|error| {
        diagnostic("file_stage_receipt_failed", error); LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
    })?.map(|mut after| {
        for key in ["jobs", "bytes", "copy_us", "failures"] {
            let before = file_stage_before.as_ref().and_then(|v| v[key].as_u64()).unwrap_or(0);
            after[key] = json!(after[key].as_u64().unwrap_or(0).saturating_sub(before));
        }
        after["scope"] = json!("this_request_completed_file_stage_jobs");
        after
    });
    let prepared_q4_output = state.bridge.prepared_q4_output_snapshot().map_err(|error| {
        diagnostic("prepared_q4_output_receipt_failed", error);
        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
    })?;
    if generated.is_empty() {
        diagnostic("decode_empty", "no generated tokens");
        return Err(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED);
    }
    diagnostic(
        "decode_complete",
        format!(
            "generated_tokens={} route_records={}",
            generated.len(),
            expert_routing_routes.len(),
        ),
    );
    let decode_step_count = generated.len().saturating_sub(1);
    let decode_steps_per_second = if decode_wall_us == 0 {
        0.0
    } else {
        decode_step_count as f64 * 1_000_000.0 / decode_wall_us as f64
    };
    let mut routing_fed_token_ids = Vec::with_capacity(
        input_token_ids
            .len()
            .saturating_add(generated.len().saturating_sub(1)),
    );
    routing_fed_token_ids.extend_from_slice(&input_token_ids);
    routing_fed_token_ids.extend_from_slice(&generated[..generated.len().saturating_sub(1)]);
    let routing_sidecar_started = Instant::now();
    let pipeline_evidence = evidence_pipeline.map(RoutingEvidencePipeline::finish).transpose()?;
    let routing_pipeline_join_us = elapsed_us(routing_sidecar_started);
    let routing_pipeline_timing = pipeline_evidence.as_ref().map(|e| e.timing.clone());
    let (expert_routing_trace, expert_routing_record_count, route_digest) = if let Some(evidence) = pipeline_evidence {
        route_record_count = evidence.record_count;
        (evidence.sidecar, evidence.record_count, evidence.digest)
    } else {
    let expert_routing_trace = build_expert_routing_trace(
        state.executor.topology(),
        &state.payload.expected_source_identity_sha256,
        &routing_fed_token_ids,
        &mut expert_routing_routes,
        batched_route_evidence,
    )
    .map_err(|status| {
        diagnostic(
            "routing_trace_build_failed",
            format!(
                "status={} fed_tokens={} route_records={}",
                status,
                routing_fed_token_ids.len(),
                expert_routing_routes.len(),
            ),
        );
        status
    })?;
    (expert_routing_trace, expert_routing_routes.len() as u64, route_digest.finalize().into())
    };
    let routing_sidecar_pack_us = elapsed_us(routing_sidecar_started);
    let routing_sidecar_hash_started = Instant::now();
    let expert_routing_trace_sha256: [u8; 32] = if expert_routing_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&expert_routing_trace).into()
    };
    let routing_sidecar_hash_us = elapsed_us(routing_sidecar_hash_started);
    let routing_trace_materialization_disabled = matches!(
        std::env::var(
            "LOKAI_QWEN4EXP_CUDA_DEFERRED_ROUTE_TRACE_MATERIALIZE_DISABLED_CANARY",
        ),
        Ok(value) if matches!(value.trim(), "1" | "true" | "on")
    );
    let routing_trace_capture_disabled = matches!(
        std::env::var("LOKAI_QWEN4EXP_CUDA_DEFERRED_ROUTE_TRACE_CAPTURE_DISABLED_CANARY"),
        Ok(value) if matches!(value.trim(), "1" | "true" | "on")
    );
    let dropped_routing_records =
        if routing_trace_materialization_disabled || routing_trace_capture_disabled {
            routing_fed_token_ids
                .len()
                .saturating_mul(state.executor.topology().layer_kinds.len())
        } else {
            0
        };
    let module_elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let generated_token_ids_sha256 = sha256_u32(&generated);
    let input_token_ids_sha256 = sha256_u32(&input_token_ids);
    let topk_record_count = topk_rows.len();
    let topk_trace = if capture_topk {
        build_binary_topk_trace(top_k, work_contract_sha256, &topk_rows)?
    } else {
        Vec::new()
    };
    let topk_trace_sha256 = if topk_trace.is_empty() {
        [0; 32]
    } else {
        Sha256::digest(&topk_trace).into()
    };
    let topk_summary =
        topk_trace_summary(capture_topk, topk_record_count, top_k, &topk_trace_sha256);
    let continuation_decode_steps = generated
        .len()
        .saturating_sub(contract.initial_decode_steps);
    let native_continued = contract.continuation_enabled && continuation_decode_steps > 0;
    let pb1_sequential_prompt = prompt_profile.effective_profile_id == PB1_PROFILE_ID;
    let prompt_chunk_rows = effective_prompt_chunk_rows;
    let prompt_chunk_count = input_token_ids.len().div_ceil(prompt_chunk_rows);
    let layer_major_slab_rows = layer_major_prompt_slab_rows(&prompt_profile.effective_profile_id,
        input_token_ids.len(), prompt_chunk_rows)?;
    let prompt_prefill_mode = prompt_prefill_mode(&prompt_profile.effective_profile_id);
    let row_exact_provider_bound = grouped_moe_profile(&state.payload.prefill_profile_id);
    let row_exact_prompt_geometry = grouped_moe_profile(&prompt_profile.effective_profile_id);
    let prompt_moe_row_batch_calls = counter_delta(
        bridge_before_prompt.cuda_moe_row_batch_calls,
        bridge_after_prompt.cuda_moe_row_batch_calls,
    );
    let prompt_moe_row_batch_unavailable = counter_delta(
        bridge_before_prompt.cuda_moe_row_batch_unavailable,
        bridge_after_prompt.cuda_moe_row_batch_unavailable,
    );
    let prompt_body_summary = bridge_phase_summary(&bridge_before_prompt, &bridge_after_prompt);
    let decode_body_summary = bridge_phase_summary(&bridge_after_prompt, &bridge_after_decode);
    let mut receipt_value = json!({
        "schema_version": "lokai.qwen4exp.runtime-module-execution.v1",
        "status": "complete",
        "runtime_module_id": QWEN4_EXP_CUDA_RUNTIME_MODULE_IDENTITY,
        "runtime_path_id": RUNTIME_PATH_ID,
        "model_id": state.model_id,
        "sampling": {
            "policy": sampler.policy(),
            "algorithm": "top_k_then_temperature_then_nucleus_splitmix64_v1",
            "mode": if sampler.policy().temperature == 0.0 { "greedy" } else { "sampled" },
            "projection_top_k": projection_top_k,
            "trace_top_k": if capture_topk { top_k } else { 0 },
            "initial_rng_state": initial_rng_state,
            "final_rng_state": sampler.rng_state(),
            "initial_draws": initial_sample_draws,
            "final_draws": sampler.draws(),
        },
        "backend_id": BACKEND_ID,
        "module_build_sha256": hex_digest(&crate::MODULE_BUILD_SHA256),
        "source_admission": state.source.admission_receipt(),
        "source_projection_prewarm": state.source_projection_prewarm,
        "source_device_lease_declined_layers": state.bridge.source_device_lease_declined_layers(),
        "source_telemetry": state.source.telemetry(),
        "bridge": bridge_after_decode,
        "device_expert_cache": device_expert_cache,
        "packed_projection_configuration": state.bridge.packed_projection_configuration(),
        "prepared_q4_output_metadata": prepared_q4_output,
        "indexed_work_memory": {
            "admission": index_memory_admission,
            "prompt_expert_admission": retained_expert_workspace_admission,
            "prompt_expert_reuse": reused_mapped_q4.is_some() && retained_prompt_experts,
            "last_released_slab_bytes": released_slab_bytes,
            "expert_retention_check": {
                "budget_bytes": index_growth_budget,
                "replacement_bytes": index_growth_peak,
                "retired_expert_tier": index_reclaimed_expert_tier,
            },
            "resident": state.bridge.indexed_cache_memory_snapshot().map_err(|error| {
                diagnostic("indexed_memory_receipt_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?,
        },
        "common_weight_owners": state.bridge.common_weight_owner_snapshot().map_err(|error| {
            diagnostic("common_weight_owner_receipt_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?,
            "native_cpu_miss": native_cpu_miss,
        "expert_catalog_backing": state.bridge.native_expert_backing_snapshot().map_err(|error| {
            diagnostic("expert_backing_receipt_failed", error); LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?,
        "file_expert_shuttle": file_expert_shuttle,
        "cross_layer_expert_prefetch": state.bridge.cross_layer_predictor_receipt(),
        "provider_id": state.executor.packed_linear_provider_id(),
        "execution": {
            "prompt_tokens": input_token_ids.len(),
            "generated_tokens": generated.len(),
            "prefill_produced_token_count": 1,
            "decode_step_count": decode_step_count,
            "decode_steps_per_second": decode_steps_per_second,
            "prompt_wall_us": prompt_wall_us,
            "decode_wall_us": decode_wall_us,
            "prompt_prefill_mode": prompt_prefill_mode,
            "prompt_prefill_chunk_rows": prompt_chunk_rows,
            "decode_workspace_reused": decode_workspace_reused,
            "mapped_q4_decode_catalog": {
                "active": mapped_q4_layers != 0,
                "layers": mapped_q4_layers,
                "resident_expert_tuples_at_handoff": mapped_q4_resident_experts,
                "phase_local_hot_bytes": mapped_q4_hot_bytes,
                "same_response_expert_tier_reused": reused_mapped_q4.is_some() && same_response_parent,
                "retained_prompt_expert_tier_reused": reused_mapped_q4.is_some() && retained_prompt_experts,
                "retained_prompt_workspace_admission": retained_expert_workspace_admission,
                "hot_ranking_basis": if mapped_q4_hot_bytes > 0 {
                    state.bridge.mapped_q4_decode_hot_ranking_basis()
                } else { "none" },
                "changes_router_selection": false,
                "adaptive_cache": mapped_q4_adaptive_cache,
                "adaptive_admission_deferred_for_first_decode_step": mapped_q4_defer_admission,
            },
            "prompt_prefill_chunk_count": prompt_chunk_count,
            "prompt_layer_major_enabled": layer_major_slab_rows.is_some(),
            "prompt_layer_major_slab_rows": layer_major_slab_rows,
            "prompt_layer_major_slab_count": layer_major_slab_rows.map(|rows| input_token_ids.len().div_ceil(rows)),
            "prompt_prefill_chunked": prompt_chunk_count > 1,
            "prompt_workspace_release_before_decode": {
                "enabled": release_prompt_workspaces_before_decode_enabled(),
                "released_bytes": released_prompt_workspace_bytes,
                "physical_gpu_bytes_released": state.bridge.last_prompt_gpu_workspace_released_bytes(),
            },
            "decode_stream_bf16_projection_prewarm": {
                "enabled": decode_stream_bf16_projection_prewarm_enabled(),
                "rows": if decode_stream_bf16_projection_prewarm_enabled() { 1 } else { 0 },
                "hidden_size": state.executor.topology().hidden_size,
            },
            "prompt_prefill_execution_geometry": prompt_prefill_mode,
            "prompt_wide_prefill_requested": !pb1_sequential_prompt,
            "prefill_engine": {
                "qsa_online_attention_requested": environment_enabled("LOKAI_QWEN4EXP_CUDA_QSA_ONLINE_ATTENTION_CANARY"),
                "schema_version": "lokai.qwen4exp.prefill-engine-path.v1",
                "provider_id": state.executor.packed_linear_provider_id(),
                "shared_dense_qwen_prefill_crate_bound": false,
                "dedicated_context_kernel_bound": false,
                "pb1_decode_geometry_reused": pb1_sequential_prompt,
                "row_exact_provider_bound": row_exact_provider_bound,
                "row_exact_prompt_geometry": row_exact_prompt_geometry,
                "pb1_delegate_through_row_exact_provider": pb1_sequential_prompt
                    && row_exact_provider_bound,
                "fully_batched_row_major": row_exact_prompt_geometry
                    && state.prefill_configuration.batched_linear_body_enabled
                    && state.prefill_configuration.batched_projection_enabled,
                "batched_linear_body": state.prefill_configuration.batched_linear_body_enabled,
                "batched_projections": state.prefill_configuration.batched_projection_enabled,
                "wide_bf16_projections": state.prefill_configuration.wide_bf16_projection_enabled,
                "wide_bf16_gated_residual": state.prefill_configuration.wide_bf16_gated_residual_enabled,
                "device_resident_linear_rows": state.prefill_configuration.device_resident_linear_rows_enabled,
                "device_resident_linear_pb1_rows": state.prefill_configuration.device_resident_linear_pb1_rows_enabled,
                "device_resident_linear_parallel_state_rows": state.prefill_configuration.device_resident_linear_parallel_state_rows_enabled,
                "device_resident_linear_tiled_rows": state.prefill_configuration.device_resident_linear_tiled_rows_enabled,
                "prompt_k_rows_projection": state.prefill_configuration.prompt_k_rows_projection_enabled,
                "prompt_batch_lease_rows": state.prefill_configuration.prompt_batch_lease_rows_enabled,
                "full_attention_prompt_batch_lease": environment_enabled("LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_PROMPT_BATCH_LEASE"),
                "attention_ffn_entry_wide_rows": environment_enabled("LOKAI_QWEN4EXP_CUDA_ATTENTION_FFN_ENTRY_WIDE_ROWS"),
                "attention_ffn_batch_contiguous_scatter": environment_enabled("LOKAI_QWEN4EXP_CUDA_ATTENTION_FFN_BATCH_CONTIGUOUS_SCATTER_CANARY"),
                "moe_row_batch_staging": environment_enabled("LOKAI_QWEN4EXP_CUDA_MOE_ROW_BATCH_STAGING"),
                "moe_row_batch_packed_staging": environment_enabled("LOKAI_QWEN4EXP_CUDA_MOE_ROW_BATCH_PACKED_STAGING"),
                "batched_moe": state.prefill_configuration.batched_moe_enabled,
                "batched_moe_requested": state.prefill_configuration.batched_moe_enabled,
                "batched_moe_max_rows": state.prefill_configuration.batched_moe_max_rows,
                "batched_moe_executed": prompt_moe_row_batch_calls > 0,
                "batched_moe_calls": prompt_moe_row_batch_calls,
                "batched_moe_unavailable_attempts": prompt_moe_row_batch_unavailable,
                "batched_moe_fell_back_to_pb1_only": state.prefill_configuration.batched_moe_enabled
                    && prompt_moe_row_batch_calls == 0,
                "ple_device_state": environment_enabled("LOKAI_QWEN4EXP_CUDA_PLE_DEVICE_STATE"),
                "ple_prompt_device_state": environment_enabled("LOKAI_QWEN4EXP_CUDA_PLE_PROMPT_DEVICE_STATE_CANARY"),
                "ple_prompt_host_exact_transforms": environment_enabled("LOKAI_QWEN4EXP_CUDA_PLE_PROMPT_HOST_EXACT_TRANSFORMS_CANARY"),
                "ple_prompt_device_rms_finalize": environment_enabled("LOKAI_QWEN4EXP_CUDA_PLE_PROMPT_DEVICE_RMS_FINALIZE_CANARY"),
                "ple_prompt_device_silu": environment_enabled("LOKAI_QWEN4EXP_CUDA_PLE_PROMPT_DEVICE_SILU_CANARY"),
                "ple_device_resident_history": environment_enabled("LOKAI_QWEN4EXP_CUDA_PLE_DEVICE_RESIDENT_HISTORY"),
            },
            "prompt_body_summary": prompt_body_summary,
            "prompt_expert_stream": state.bridge.take_prompt_stream_receipt().map_err(|error| {
                diagnostic("prompt_expert_stream_receipt_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?,
            "decode_body_summary": decode_body_summary,
            "prompt_wall_attribution": {
                "module_prompt_execution_us": prompt_wall_us,
                "unattributed_us": 0,
            },
            "prompt_phase_wall_us": {
                "semantics": "sequential_host_wall_envelopes_not_exclusive_gpu_time",
                "execute_prompt": prompt_execute_us,
                "workspace_retirement": prompt_retirement_us,
                "decode_stream_preparation": decode_prewarm_us,
                "other": prompt_wall_us.saturating_sub(prompt_execute_us)
                    .saturating_sub(prompt_retirement_us).saturating_sub(decode_prewarm_us),
            },
            "decode_wall_attribution": {
                "module_decode_execution_us": decode_wall_us,
                "unattributed_us": 0,
            },
            "timing": {
                "preparation_before_module_timer_us": preparation_us,
                "preparation_phase_us": {
                    "contract_and_input": contract_ready_us,
                    "workspace_transition": workspace_ready_us.saturating_sub(contract_ready_us),
                    "index_growth_and_admission": index_ready_us.saturating_sub(workspace_ready_us),
                    "expert_admission_and_sampler": preparation_us.saturating_sub(index_ready_us),
                },
                "execution_accounted_us": prompt_wall_us.saturating_add(prompt_route_evidence_us)
                    .saturating_add(decode_wall_us).saturating_add(routing_sidecar_pack_us)
                    .saturating_add(routing_sidecar_hash_us),
                "prompt_route_evidence_us": prompt_route_evidence_us,
                "routing_sidecar_pack_us": routing_sidecar_pack_us,
                "routing_sidecar_hash_us": routing_sidecar_hash_us,
                "routing_pipeline_join_us": routing_pipeline_join_us,
                "routing_pipeline_cpu_work": routing_pipeline_timing,
                "prefill_or_append_us": prompt_wall_us,
                "decode_step_sum_us": decode_wall_us,
                "decode_step_count": decode_step_count,
                "decode_steps_per_second": decode_steps_per_second,
                "decode_control_us": decode_control_us,
                "decode_executor_us": decode_executor_us,
                "decode_route_evidence_us": decode_route_evidence_us,
            },
        },
        "generated_token_count": generated.len(),
        "model_block_count": state.executor.topology().layer_kinds.len(),
        "monolith_dependency": false,
        "python_hot_callback": false,
        "torch_used": false,
        "prefill_profile": {
            "profile_id": prompt_profile.effective_profile_id,
            "qualification_sha256": prompt_profile.effective_qualification_sha256,
            "configured_profile_id": prompt_profile.configured_profile_id,
            "configured_qualification_sha256": prompt_profile.configured_qualification_sha256,
            "fallback_applied": prompt_profile.fallback_applied,
            "selection_reason": prompt_profile.reason,
            "shape_scoped": row_exact_prompt_geometry,
            "prompt_rows": input_token_ids.len(),
        },
        "input": {
            "token_count": input_token_ids.len(),
            "token_ids_sha256": hex_digest(&input_token_ids_sha256),
        },
        "output": {
            "token_count": generated.len(),
            "token_ids_sha256": hex_digest(&generated_token_ids_sha256),
        },
        "routing_trace": {
            "record_count": route_record_count,
            "sha256": hex_digest(&route_digest),
            "binary_trace_kind": LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING,
            "binary_sidecar_schema": "lokai.qwen4exp.routing-trace-sidecar.v1",
            "binary_sidecar_bytes": expert_routing_trace.len(),
            "binary_sidecar_sha256": hex_digest(&expert_routing_trace_sha256),
            "dropped_records": dropped_routing_records,
            "materialization_disabled_canary": routing_trace_materialization_disabled,
            "capture_disabled_canary": routing_trace_capture_disabled,
            "batched_digest_and_direct_sidecar": batched_route_evidence,
            "asynchronous_evidence_pipeline": routing_pipeline_timing.is_some(),
            "sha256_backend": if cfg!(feature = "fast-sha256") {
                "sha2_asm_runtime_cpu_dispatch"
            } else {
                "sha2_rust_runtime_cpu_dispatch"
            },
            "authoritative_router_unchanged": true,
            "prediction_changes_model_math": false,
        },
        "topk_trace": topk_summary,
        "native_warden": {
            "required": true,
            "adaptive_steps": allow_adaptive,
            "requested_steps": request.requested_steps,
            "maximum_steps": request.maximum_steps,
            "effective_generation_bound": maximum_steps,
            "context_capacity_limit_applied": context_limited_generation,
            "minimum_decode_steps": contract.min_decode_steps,
            "initial_decode_steps": contract.initial_decode_steps,
            "continuation_enabled": contract.continuation_enabled,
            "actual_decode_steps": generated.len(),
            "native_continuation_enabled": contract.continuation_enabled,
            "native_continued": native_continued,
            "continuation_reused_live_state": native_continued,
            "continuation_decode_steps": continuation_decode_steps,
            "ignored_stop_tokens": completion_state.as_json(&contract, generated.len())
                .get("ignored_stop_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            "stop_reason": stop_reason,
            "completion_channel_reused": prior_channel.is_some(),
            "adaptive_completion": completion_state.as_json(&contract, generated.len()),
            "nonfinite_output_accepted": false,
        },
        "work_unit_contract_sha256": hex_digest(&work_contract_sha256),
        "activation_authority_sha256": hex_digest(&state.activation_authority.contract_sha256),
        "work_unit_ordinal": work_unit_ordinal,
        "activation_amortized": work_unit_ordinal > 1,
        "single_work_unit_per_activated_owner": false,
        "reusable_sequential_owner": true,
        "independent_work_state_rearmed": rearmed,
        "result_release_required_before_next_work_unit": true,
        "cross_request_kv_continuation": transition.conversation_after.is_some(),
        "same_response_parent_continuation": same_response_parent,
        "transport_input_token_count": transport_input_tokens,
        "transport_input_tokens_ignored": if same_response_parent { transport_input_tokens } else { 0 },
        "model_input_token_count": if same_response_parent { 0 } else { transport_input_tokens },
        "effective_input_token_count": input_token_ids.len(),
        "prompt_token_count": input_token_ids.len(),
        "continuation_append": transition.continuation_append,
        "pending_token_injected": transition.pending_token.is_some(),
        "cache_rows_before": transition.cache_rows_before,
        "cache_rows_after": state.sequence.tokens_seen,
        "maximum_context_rows": state.payload.context_capacity_rows,
        "prefill_workspace_calibration": {
            "admission": state.prompt_workspace_calibration,
            "observed_samples": state.prompt_workspace_samples,
        },
        "conversation_session": transition.conversation_after.as_ref().map(|session| json!({
            "mode": if transition.continuation_append { "append" } else { "start" },
            "iteration": session.iteration,
            "session_id_sha256": hex_digest(&Sha256::digest(session.session_id.as_bytes()).into()),
            "cache_rows": state.sequence.tokens_seen,
            "reused_rows": transition.cache_rows_before,
            "appended_rows": input_token_ids.len(),
            "avoided_cold_prefill_rows": transition.cache_rows_before,
            "carried_terminal_rows": usize::from(transition.pending_token.is_some()),
            // The lifecycle commits the last prediction, not a KV row for it.
            "next_append_pending_rows": 1,
            "stored_for_next_turn": true,
            "status": "retained_exact_native_state",
        })),
        "context": {
            "capacity_rows": state.payload.context_capacity_rows,
            "tokens_seen": state.sequence.tokens_seen,
            "cross_request_continuation_qualified": transition.conversation_after.is_some(),
        },
        "assurance": {
            "stable_abi_coordinator": true,
            "exact_lifecycle_receipt": true,
            "tensor_touch_trace_qualified": false,
            "predictive_expert_prefetch_qualified": false,
            "multimodal_qualified": false,
            "production_admission": false,
        },
        "module_elapsed_ns": module_elapsed_ns,
    });
    receipt_value["session_open_timing"] = state.session_open_timing.clone();
    #[cfg(feature = "vision-rows")]
    if let Some(layout) = state.sequence.image_layout() {
        receipt_value["image_context"] = json!({
            "merged_shape": layout.merged_shape(), "rows": layout.rows(),
            "rotary_row_delta": layout.row_delta(), "retained": image_receipt.is_none(),
            "projection": image_receipt,
        });
    }
    if let Some(drained) = progress_drained {
        receipt_value["async_progress_drained"] = json!(drained);
    }
    receipt_value["prompt_workspace_allocation_recovery"] = state.bridge.prompt_workspace_pressure_recovery()
        .map_err(|error| {
            diagnostic("prompt_workspace_pressure_receipt_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
    if let Some(authority) = work_authority {
        receipt_value["phase_a_work_authority"] = json!({
            "request_id": authority.request_id,
            "phase_a_epoch": authority.phase_a_epoch,
            "authority_sha256": hex_digest(&authority.authority_sha256),
            "capability_route_receipt_sha256": authority.capability_route_receipt_sha256,
            "per_work_phase_a_authority_reseal": true,
        });
    }
    let tensor_touch = if capture_tensor_touch {
        let mut capture = state.tensor_touch_plan.as_ref().ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?
            .capture(input_token_ids.len(), generated.len(), transition.cache_rows_before as usize,
                state.sequence.tokens_seen)
            .map_err(|error| {
                diagnostic("tensor_touch_capture_failed", error);
                LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
            })?;
        capture.emit();
        receipt_value["tensor_touch_trace"] = capture.receipt();
        Some(capture)
    } else {
        receipt_value["tensor_touch_trace"] = json!({"captured": false, "record_count": 0,
            "byte_count": 0, "transport": "none"});
        None
    };
    let executed_cache_rows = state.sequence.tokens_seen;
    let retain_work_state = completion_retains_work_state(&completion_state.terminated_by);
    let discard_wall_us = if retain_work_state {
        state.lifecycle.commit(
            &transition,
            executed_cache_rows as u64,
            *generated.last().ok_or(LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?,
        ).map_err(|error| {
            diagnostic("work_session_commit_failed", error);
            LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
        })?;
        state.sampler = sampler;
        state.completion_channel = completion_state.channel(&contract);
        receipt_value["committed"] = json!(true);
        0
    } else {
        let discard_started = Instant::now();
        // Reset even on the first work unit; its rejected rows are already live.
        // execute_session keeps the owner poisoned if any device reset fails.
        reset_work_state(state)?;
        mark_discarded_work_receipt(&mut receipt_value);
        elapsed_us(discard_started)
    };
    receipt_value["native_device_token_state"] = json!({
        "schema_version": "lokai.qwen4exp.native_device_token_state.v1",
        "owner": "native_model_session",
        "sequence_state_owner": "Qwen4ExpSequenceState",
        "cuda_state_owner": "Qwen4ExpCudaPackedHostBridge",
        "feedback_owner": "Qwen35SessionLifecycle",
        "cache_rows_before": transition.cache_rows_before,
        "cache_rows_after": executed_cache_rows,
        "retained_rows": state.sequence.tokens_seen,
        "model_owner_reset": !retain_work_state,
        "discard_wall_us": discard_wall_us,
        "rearmed": rearmed,
        "pending_token_injected": transition.pending_token.is_some(),
        "next_append_pending_rows": usize::from(state.lifecycle.pending_token().is_some()),
        "terminal_prediction_has_kv_row": false,
        "token_selection": "native_host",
        "python_token_loop": false,
        "linear_device_state_enabled": bridge_after_decode.cuda_linear_attention_device_state_enabled,
        "linear_device_state_resident_bytes": bridge_after_decode.cuda_linear_attention_device_state_resident_bytes,
        "linear_device_state_initializations": bridge_after_decode.cuda_linear_attention_device_state_initializations,
        "linear_device_state_reuses": bridge_after_decode.cuda_linear_attention_device_state_reuses,
        "device_counter_scope": "native_owner_lifetime",
        "sparse_indexed_cache_rows_after": bridge_after_decode.cuda_sparse_indexed_last_cache_rows_after,
    });
    let receipt =
        serde_json::to_vec(&receipt_value).map_err(|_| LOKAI_RUNTIME_STATUS_EXECUTION_FAILED)?;
    let receipt_sha256 = Sha256::digest(&receipt).into();
    let mut buffers = ExecutionBuffers {
        output_token_ids: generated,
        receipt,
        topk_trace,
        topk_trace_sha256,
        expert_routing_trace,
        expert_routing_trace_sha256,
        expert_routing_record_count,
        tensor_touch,
        traces: Vec::new(),
        generated_token_ids_sha256,
        receipt_sha256,
        module_elapsed_ns,
    };
    if !buffers.topk_trace.is_empty() {
        buffers.traces.push(LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_TOPK,
            record_count: buffers.output_token_ids.len() as u64,
            payload: LokaiBytesV1 {
                ptr: buffers.topk_trace.as_ptr(),
                len: buffers.topk_trace.len() as u64,
            },
            payload_sha256: buffers.topk_trace_sha256,
            reserved: [0; 4],
        });
    }
    if let Some(capture) = &buffers.tensor_touch {
        buffers.traces.push(capture.descriptor());
    }
    if expert_routing_descriptor_admitted(
        &buffers.expert_routing_trace,
        buffers.expert_routing_record_count,
    ) {
        buffers.traces.push(LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING,
            record_count: buffers.expert_routing_record_count,
            payload: LokaiBytesV1 {
                ptr: buffers.expert_routing_trace.as_ptr(),
                len: buffers.expert_routing_trace.len() as u64,
            },
            payload_sha256: buffers.expert_routing_trace_sha256,
            reserved: [0; 4],
        });
    }
    Ok(buffers)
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
    if !independent_work_ready(state.poisoned, state.active_result.is_some()) {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    let request = unsafe { &*request };
    let capture_topk = request.execution_flags & LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE != 0;
    let expects_image = request.execution_flags & LOKAI_EXECUTION_FLAG_REQUIRE_MULTIMODAL_WORK_UNIT != 0;
    if request.input.row_count != 1
        || request.input.token_count == 0
        || request.requested_steps == 0
        || request.maximum_steps < request.requested_steps
        || request.execution_flags & LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN == 0
        || (expects_image && !cfg!(all(feature = "vision-rows", target_os = "linux")))
        || (capture_topk && !(1..=MAXIMUM_TOPK_TRACE_WIDTH).contains(&request.topk_trace_width))
        || (!capture_topk && request.topk_trace_width != 0)
    {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let offsets = unsafe {
        slice::from_raw_parts(request.input.row_offsets, request.input.row_count as usize)
    };
    if offsets != [0] {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    }
    let input_token_ids = unsafe {
        slice::from_raw_parts(request.input.token_ids, request.input.token_count as usize)
    }
    .to_vec();
    let byte_limit = MAX_CONTRACT_BYTES;
    #[cfg(all(feature = "vision-rows", target_os = "linux"))]
    let byte_limit = if expects_image {
        let Some(n) = image_work::byte_limit(&state.payload, input_token_ids.len()) else {
            return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
        };
        n
    } else { byte_limit };
    let Some(work_contract) = (unsafe { abi_bytes(request.work_unit_contract, byte_limit) })
    else {
        return LOKAI_RUNTIME_STATUS_INVALID_ARGUMENT;
    };
    let work_contract_sha256: [u8; 32] = Sha256::digest(work_contract).into();
    if work_contract_sha256 != request.work_unit_contract_sha256 {
        return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
    }
    #[cfg(all(feature = "vision-rows", target_os = "linux"))]
    let (work_contract, image) = if expects_image {
        match image_work::parse(work_contract, &input_token_ids, &state.payload) {
            Ok((json, projection)) => (json, Some(projection)),
            Err(error) => {
                diagnostic("image_work_rejected", error);
                return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED;
            }
        }
    } else { (work_contract, None) };
    let work_authority = match validate_work_authority(
        work_contract,
        &state.activation_authority,
        &state.model_id,
        state.last_phase_a_epoch,
        expects_image,
    ) {
        Ok(value) => value,
        Err(_) => return LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED,
    };
    #[cfg(target_os = "linux")]
    {
        state.poisoned = true;
        let work_unit_ordinal = next_work_unit_ordinal(state.completed_work_units);
        let buffers = match execute_work(
            state,
            request,
            work_contract,
            work_contract_sha256,
            work_authority.clone(),
            input_token_ids,
            work_unit_ordinal,
            #[cfg(feature = "vision-rows")]
            image,
        ) {
            Ok(value) => value,
            Err(status) => {
                diagnostic(
                    "execute_work_failed",
                    format!(
                        "status={} work_unit_ordinal={} requested_steps={} maximum_steps={}",
                        status, work_unit_ordinal, request.requested_steps, request.maximum_steps,
                    ),
                );
                return status;
            }
        };
        if let Some(authority) = work_authority {
            state.last_phase_a_epoch = authority.phase_a_epoch;
        }
        state.active_result = Some(buffers);
        let dropped_trace_count = retain_well_formed_execution_traces(
            &mut state.active_result.as_mut().expect("stored above").traces,
        );
        if dropped_trace_count != 0 {
            eprintln!("lokai_qwen4_exp_execution_trace_dropped:count={dropped_trace_count}");
        }
        state.completed_work_units = work_unit_ordinal;
        state.poisoned = false;
        let active = state.active_result.as_ref().expect("stored above");
        let mut reserved = [0u64; 8];
        if !active.traces.is_empty() {
            reserved[0] = LOKAI_EXECUTION_RESULT_EXT_TRACE_TABLE_V1;
            reserved[1] = active.traces.as_ptr() as usize as u64;
            reserved[2] = active.traces.len() as u64;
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
                reserved,
            }
        };
        LOKAI_RUNTIME_STATUS_OK
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (work_authority, input_token_ids);
        LOKAI_RUNTIME_STATUS_EXECUTION_FAILED
    }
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
            ptr: MODULE_MANIFEST.as_ptr(),
            len: MODULE_MANIFEST.len() as u64,
        }
    };
    LOKAI_RUNTIME_STATUS_OK
}

#[cfg(target_os = "linux")]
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

#[cfg(any(target_os = "linux", test))]
fn topk_trace_summary(
    captured: bool,
    record_count: usize,
    width: usize,
    sha256: &[u8; 32],
) -> Value {
    serde_json::json!({
        "captured": captured,
        "schema_version": "lokai.topk_trace.v1",
        "payload_encoding": "binary_lktopk1",
        "record_count": if captured { record_count } else { 0 },
        "width": if captured { width } else { 0 },
        "sha256": if captured {
            Some(hex_digest(sha256))
        } else {
            None
        },
    })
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
        | LOKAI_MODULE_CAP_LIVE_REPAIR_CONTROL
        | LOKAI_MODULE_CAP_NATIVE_DEVICE_TOKEN_STATE
        | if cfg!(all(feature = "vision-rows", target_os = "linux")) {
            LOKAI_MODULE_CAP_MULTIMODAL_WORK_UNIT
        } else { 0 },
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
    fn receipt_route_digest_is_bound_to_each_work_unit() {
        let activation = ActivationAuthority {
            contract_sha256: [7; 32],
            runtime_payload_sha256: "a".repeat(64),
            route_binding_sha256: "b".repeat(64),
            hardware_snapshot_sha256: "c".repeat(64),
            device_identity_sha256: None,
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
                validate_work_authority(&serde_json::to_vec(value).unwrap(), &activation, MODEL_ID, epoch - 1, false)
            };
            let authority = validate(&work).unwrap().unwrap();
            assert_eq!(authority.capability_route_receipt_sha256, digest);
            work["phase_a_work_authority"]["capability_route_receipt_sha256"] = Value::Null;
            assert!(validate(&work).is_err());
        }
    }

    #[test]
    fn only_accepted_or_bounded_completions_retain_native_work_state() {
        for termination in ["accepted_stop_token", "max_decode_steps", "fixed_decode_steps"] {
            assert!(completion_retains_work_state(termination), "{termination}");
        }
        for termination in [
            "invalid_completion_control_token", "repeat_token_run", "repeat_bigram_run",
            "approximate_periodic_repeat", "recurrent_span_repeat", "invalid_history_regression",
            "invalid_history_divergence", "running", "unknown", "",
        ] {
            assert!(!completion_retains_work_state(termination), "{termination}");
        }
    }

    #[test]
    fn rejected_work_receipt_preserves_execution_but_retires_conversation() {
        let mut receipt = json!({
            "committed": true, "cross_request_kv_continuation": true,
            "cache_rows_before": 20, "cache_rows_after": 30,
            "generated_token_count": 5, "context": {"tokens_seen": 30, "capacity_rows": 4096},
            "conversation_session": {"status": "retained_exact_native_state",
                "stored_for_next_turn": true, "cache_rows": 30, "next_append_pending_rows": 1},
        });
        mark_discarded_work_receipt(&mut receipt);
        assert_eq!(receipt["committed"], false);
        assert_eq!(receipt["cross_request_kv_continuation"], false);
        assert_eq!(receipt["cache_rows_before"], 20);
        assert_eq!(receipt["cache_rows_after"], 30);
        assert_eq!(receipt["generated_token_count"], 5);
        assert_eq!(receipt["context"]["tokens_seen"], 0);
        assert_eq!(receipt["context"]["capacity_rows"], 4096);
        assert_eq!(receipt["conversation_session"]["status"], "discarded_for_warden_repair");
        assert_eq!(receipt["conversation_session"]["stored_for_next_turn"], false);
        assert_eq!(receipt["conversation_session"]["cache_rows"], 0);
        assert_eq!(receipt["conversation_session"]["next_append_pending_rows"], 0);
    }

    #[test]
    fn rejected_stateless_receipt_does_not_invent_a_conversation() {
        let mut receipt = json!({"conversation_session": null, "context": {"tokens_seen": 4}});
        mark_discarded_work_receipt(&mut receipt);
        assert!(receipt["conversation_session"].is_null());
        assert_eq!(receipt["context"]["tokens_seen"], 0);
    }

    #[test]
    fn terminal_phase_receipt_distinguishes_enablement_from_execution() {
        let idle = terminal_device_phase_summary(true, 5, 5, 100, 100);
        assert_eq!(idle["enabled"], true);
        assert_eq!(idle["calls"], 0);
        let used = terminal_device_phase_summary(true, 5, 12, 100, 900);
        assert_eq!(used["calls"], 7);
        assert_eq!(used["logical_host_bytes_avoided"], 800);
        assert_eq!(used["logical_bytes_are_not_wall_time_savings"], true);
        let reset = terminal_device_phase_summary(false, 12, 0, 900, 0);
        assert_eq!(reset["enabled"], false);
        assert_eq!(reset["calls"], 0);
        assert_eq!(reset["logical_host_bytes_avoided"], 0);
    }

    #[test]
    fn optional_sampling_policy_is_validated_without_changing_greedy_defaults() {
        assert_eq!(sampling_policy("0", "0.95", "20", "0").unwrap().required_candidates(), 1);
        let sampled = sampling_policy("1", "0.95", "20", "42").unwrap();
        assert_eq!(sampled.required_candidates(), 20);
        assert_eq!(sampled.seed, 42);
        for (temp, p, k, seed) in [("NaN", "0.95", "20", "0"), ("1", "0", "20", "0"),
            ("1", "0.95", "0", "0"), ("1", "0.95", "20", "-1")] {
            assert!(sampling_policy(temp, p, k, seed).is_err());
        }
    }

    #[test]
    fn index_reservation_excludes_the_prefill_produced_token() {
        let prefix = 4_236;
        let maximum = context_bounded_generation_steps(0, prefix, 131_072, usize::MAX, true).unwrap();
        assert_eq!(prefix + index_generation_rows(maximum), 131_072);
        assert_eq!(index_generation_rows(1), 0);
        assert_eq!(index_generation_rows(128), 127);
    }

    pub(super) fn routing_records(rows: usize, layers: usize) -> Vec<Qwen4ExpRoutingTraceRecord> {
        (0..rows).flat_map(|token_offset| (0..layers).map(move |layer_index| {
            Qwen4ExpRoutingTraceRecord {
                token_offset,
                layer_index,
                expert_indices: (0..10).map(|i| (token_offset + layer_index + i) % 512).collect(),
                scores: (0..10).map(|i| (i + 1) as f32 / 55.0).collect(),
            }
        })).collect()
    }

    #[test]
    fn batched_routing_digest_preserves_order_bytes_and_incremental_updates() {
        let mut records = routing_records(70, 48);
        records.reverse();
        // Exercise comparator tie-breaks, including distinct floating-point bits.
        let mut tied = records[17].clone();
        tied.scores[0] = -0.0;
        records.push(tied);
        let mut scalar = Sha256::new();
        let mut batched = Sha256::new();
        scalar.update(b"lokai.qwen4exp.routing-trace-digest.v1");
        batched.update(b"lokai.qwen4exp.routing-trace-digest.v1");
        let mut scalar_count = 0;
        let mut batched_count = 0;
        update_route_digest(&mut scalar, &mut scalar_count, &mut records.clone(), false);
        update_route_digest(&mut batched, &mut batched_count, &mut records, true);
        assert_eq!(scalar_count, records.len() as u64);
        assert_eq!(scalar_count, batched_count);
        assert_eq!(scalar.clone().finalize(), batched.clone().finalize());
        let mut next = routing_records(1, 48);
        for record in &mut next { record.token_offset += 70; }
        update_route_digest(&mut scalar, &mut scalar_count, &mut next.clone(), false);
        update_route_digest(&mut batched, &mut batched_count, &mut next, true);
        update_route_digest(&mut scalar, &mut scalar_count, &mut [], false);
        update_route_digest(&mut batched, &mut batched_count, &mut [], true);
        assert_eq!(scalar_count, batched_count);
        assert_eq!(scalar.finalize(), batched.finalize());
    }

    #[test]
    fn direct_routing_sidecar_matches_legacy_at_offset_version_boundary() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        for offset in [0, 65_534, 65_535, 65_536, 258_047] {
            let mut routes = routing_records(2, 3);
            for route in &mut routes { route.token_offset += offset; }
            routes.reverse();
            let fed: Vec<u32> = (0..offset + 2).map(|i| (i % 248_320) as u32).collect();
            let legacy = build_expert_routing_trace(&topology, &"a".repeat(64), &fed, &mut routes.clone(), false).unwrap();
            let direct = build_expert_routing_trace(&topology, &"a".repeat(64), &fed, &mut routes, true).unwrap();
            assert_eq!(direct, legacy);
            assert_eq!(Sha256::digest(&direct), Sha256::digest(&legacy));
            let wide = offset + 1 > u16::MAX as usize;
            assert_eq!(&direct[..8], if wide { b"LKQ4RT02" } else { b"LKQ4RT01" });
            assert_eq!(direct.len(), 96 + 6 * (if wide { 20 } else { 16 } + 10 * 6));
            assert_eq!(u64::from_le_bytes(direct[40..48].try_into().unwrap()), 6);
        }
    }

    #[test]
    fn direct_routing_sidecar_retains_malformed_record_rejection() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let valid = routing_records(1, 1)[0].clone();
        let mut bad_records = vec![];
        let mut bad = valid.clone(); bad.layer_index = 48; bad_records.push(bad);
        let mut bad = valid.clone(); bad.token_offset = 1; bad_records.push(bad);
        let mut bad = valid.clone(); bad.expert_indices[0] = 512; bad_records.push(bad);
        let mut bad = valid.clone(); bad.expert_indices.pop(); bad_records.push(bad);
        let mut bad = valid.clone(); bad.scores.pop(); bad_records.push(bad);
        for value in [-0.1, f32::NAN, f32::INFINITY] {
            let mut bad = valid.clone(); bad.scores[0] = value; bad_records.push(bad);
        }
        for bad in bad_records {
            for direct in [false, true] {
                assert!(build_expert_routing_trace(&topology, &"a".repeat(64), &[1], &mut [bad.clone()], direct).is_err());
            }
        }
        for direct in [false, true] {
            assert!(build_expert_routing_trace(&topology, &"a".repeat(64), &[1], &mut [], direct).is_err());
            assert!(build_expert_routing_trace(&topology, &"x".repeat(64), &[1], &mut [valid.clone()], direct).is_err());
        }
    }

    #[test]
    #[ignore = "CPU cost probe; explicit full-corpus scale, not inference throughput"]
    fn routing_evidence_cost_probe() {
        let rows: usize = std::env::var("LOKAI_ROUTING_EVIDENCE_BENCH_ROWS")
            .unwrap_or_else(|_| "16384".into()).parse().unwrap();
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let mut routes = routing_records(rows, topology.layer_kinds.len());
        let fed = vec![1; rows];
        let mut reference_digest = None;
        let mut reference_sidecar_hash = None;
        for batched in [false, true] {
            let mut digest = Sha256::new();
            digest.update(b"lokai.qwen4exp.routing-trace-digest.v1");
            let mut count = 0;
            let start = std::time::Instant::now();
            update_route_digest(&mut digest, &mut count, &mut routes, batched);
            let digest_us = start.elapsed().as_micros();
            let digest = format!("{:x}", digest.finalize());
            let start = std::time::Instant::now();
            let sidecar = build_expert_routing_trace(&topology, &"a".repeat(64), &fed, &mut routes, batched).unwrap();
            let pack_us = start.elapsed().as_micros();
            let start = std::time::Instant::now();
            let sidecar_hash = format!("{:x}", Sha256::digest(&sidecar));
            let hash_us = start.elapsed().as_micros();
            if batched {
                assert_eq!(reference_digest.as_ref(), Some(&digest));
                assert_eq!(reference_sidecar_hash.as_ref(), Some(&sidecar_hash));
            } else {
                reference_digest = Some(digest.clone());
                reference_sidecar_hash = Some(sidecar_hash.clone());
            }
            println!("{}", json!({"schema": "lokai.routing-evidence-cpu-probe.v1",
                "rows": rows, "records": count, "batched": batched,
                "asm_feature": cfg!(feature = "fast-sha256"),
                "digest_us": digest_us, "pack_us": pack_us, "hash_us": hash_us,
                "bytes": sidecar.len(), "digest": digest, "sidecar_sha256": sidecar_hash}));
        }
    }

    #[test]
    fn bf16_host_storage_does_not_claim_lossless_f32_archive() {
        assert_eq!(host_kv_storage_semantics(Some("f32")), Some("lossless_f32"));
        assert_eq!(host_kv_storage_semantics(Some("bf16")), Some("bf16_qsa_operands_not_lossless_f32"));
        assert_eq!(host_kv_storage_semantics(None), None);
        assert_eq!(host_kv_storage_semantics(Some("q4")), None);
    }

    fn digest(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn payload(profile: &str) -> Vec<u8> {
        payload_for_model(profile, MODEL_ID)
    }

    fn payload_for_model(profile: &str, model_id: &str) -> Vec<u8> {
        let qualification_sha256 = if profile == PB1_PROFILE_ID {
            PB1_PROFILE_QUALIFICATION_SHA256.to_owned()
        } else {
            digest('1')
        };
        serde_json::to_vec(&json!({
            "schema_version": RUNTIME_PAYLOAD_SCHEMA,
            "model_id": model_id,
            "backend_id": BACKEND_ID,
            "runtime_path_id": RUNTIME_PATH_ID,
            "pack_root": if cfg!(windows) { "C:\\pack" } else { "/pack" },
            "authoring_receipt_path": if cfg!(windows) { "C:\\pack\\receipt.json" } else { "/pack/receipt.json" },
            "context_capacity_rows": 65536,
            "cuda_architecture": 86,
            "prefill_profile_id": profile,
            "profile_qualification_sha256": qualification_sha256,
            "expected_source_identity_sha256": digest('2'),
            "expected_authoring_receipt_sha256": digest('3'),
        }))
        .unwrap()
    }

    #[cfg(feature = "vision-rows")]
    #[test]
    fn image_envelope_binds_the_model_question_and_float_payload() {
        use lokai_model_qwen4_exp_core::image_prompt::{START, END, IMAGE};
        let ids = [42u32, START, IMAGE, END, 91];
        let mut payload = parse_runtime_payload(
            &payload_for_model(NATIVE_SM80_DIRECT_PROFILE_ID, QWEN4_SOURCE_Q4_MODEL_ID)).unwrap();
        let data = vec![0x12u8; 2048 * 4];
        let bytes = ids.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>();
        let mut meta = json!({
            "schema": "lokai.qwen_moe_vision_candidate.v1", "model_type": "qwen4_moe",
            "rows": 1, "width": 2048, "image_grid_thw": [1, 2, 2],
            "format": "f32_le", "promotion_allowed": false, "text_source_sha256": digest('2'),
            "media_sha256": digest('3'), "encoding_receipt_sha256": digest('4'),
            "text_config_sha256": digest('5'), "source_config_sha256": digest('5'),
            "encoder_sha256": digest('6'), "preprocessor_sha256": digest('7'),
            "vision_identity_sha256": digest('8'),
            "components": {"projection_component": digest('9'), "attention_component": digest('a'),
                           "tensor_ops_component": digest('b')},
            "input_token_sha256": hex_digest(&Sha256::digest(&bytes).into()),
            "embedding_sha256": hex_digest(&Sha256::digest(&data).into()),
        });
        let envelope = |image: &Value, values: &[u8]| {
            let json = serde_json::to_vec(&json!({"phase_a_work_authority": {"image_projection": image}})).unwrap();
            [b"LKIMG01\0".as_slice(), &(json.len() as u64).to_le_bytes(), &json, values].concat()
        };
        let packet = envelope(&meta, &data);
        assert!(image_work::parse(&packet, &ids, &payload).is_err());
        payload.image_binding = Some(meta.clone());
        let (_, projection) = image_work::parse(&packet, &ids, &payload).unwrap();
        assert_eq!(projection.values.len(), 2048);
        let mut changed = ids;
        changed[4] += 1;
        assert!(image_work::parse(&packet, &changed, &payload).is_err());
        payload.model_id = NATIVE_FAST_K_MODEL_ID.into();
        assert!(image_work::parse(&packet, &ids, &payload).is_err());
        payload.model_id = QWEN4_SOURCE_Q4_MODEL_ID.into();
        for n in [0, 7, 8, 15, 16, packet.len() - 1] {
            assert!(image_work::parse(&packet[..n], &ids, &payload).is_err());
        }
        let mut substituted = packet.clone();
        *substituted.last_mut().unwrap() ^= 1;
        assert!(image_work::parse(&substituted, &ids, &payload).is_err());
        let nan = vec![255u8; 2048 * 4];
        meta["embedding_sha256"] = json!(hex_digest(&Sha256::digest(&nan).into()));
        assert!(image_work::parse(&envelope(&meta, &nan), &ids, &payload).is_err());
    }

    #[test]
    fn manifest_is_explicitly_candidate_only() {
        let value: Value = serde_json::from_slice(MODULE_MANIFEST).unwrap();
        assert_eq!(value["module_id"], QWEN4_EXP_CUDA_RUNTIME_MODULE_IDENTITY);
        assert_eq!(value["production_admission"], false);
        assert_eq!(
            value["model_ids"],
            json!([
                MODEL_ID,
                NATIVE_MIXED_MODEL_ID,
                NATIVE_FAST_K_MODEL_ID,
                NATIVE_FAST_K_Q8_DENSE_MODEL_ID,
                NATIVE_ROLE_Q3_MODEL_ID,
                NATIVE_SHARED_Q2_MODEL_ID,
                QWEN4_SOURCE_Q4_MODEL_ID
            ])
        );
        assert_eq!(
            value["qtypes"],
            json!(["Q2_0", "Q3_K", "Q4_0", "Q4_K", "Q5_K", "Q8_0", "BF16", "F32", "I64"])
        );
        assert_eq!(
            value["runtime_payload_contract"]["schema_version"],
            RUNTIME_PAYLOAD_SCHEMA
        );
        assert_eq!(
            value["runtime_payload_contract"]["path_hash_pairs"][0]["path_field"],
            "authoring_receipt_path"
        );
        assert_eq!(
            value["phase_path_ids"],
            json!(["phase.qwen4exp.flash_next.native_session"])
        );
        assert_eq!(
            value["execution_assurance"]["grouped_moe_qualified_prompt_rows"],
            json!([30, 64])
        );
        assert_eq!(
            value["execution_assurance"]["pack_cache_misses_profile_id"],
            PACK_CACHE_MISSES_PROFILE_ID
        );
        assert_eq!(
            value["execution_assurance"]["pack_cache_misses_qualified_prompt_rows"],
            json!([79, 194, 632])
        );
        assert_eq!(
            value["execution_assurance"]["pack_cache_misses_aggregate_lease_enabled"],
            false
        );
        assert_eq!(
            value["execution_assurance"]["native_sm80_direct_profile_id"],
            NATIVE_SM80_DIRECT_PROFILE_ID
        );
        assert_eq!(
            value["execution_assurance"]["native_sm80_direct_minimum_cuda_architecture"],
            80
        );
        assert_eq!(
            value["execution_assurance"]["native_sm80_direct_qualified_prompt_rows"],
            json!([194])
        );
        assert_eq!(
            value["execution_assurance"]["rolling_grouped_moe_prefill_chunk_rows"],
            24
        );
        assert_eq!(
            value["execution_assurance"]["rolling_grouped_moe_qualified_prompt_rows"],
            json!([30])
        );
        assert_eq!(
            value["execution_assurance"]["pb1_qualified_prompt_rows"],
            json!([30, 64, 128])
        );
        assert_eq!(
            value["execution_assurance"]["pb1_sequential_prompt_execution"],
            true
        );
        assert_eq!(
            value["execution_assurance"]["fallback_profile"]["profile_id"],
            PB1_PROFILE_ID
        );
        assert_eq!(
            value["execution_assurance"]["fallback_profile"]["qualification_sha256"],
            PB1_PROFILE_QUALIFICATION_SHA256
        );
        assert_eq!(
            value["execution_assurance"]["rolling_grouped_moe_revoked_prompt_rows"],
            json!([64, 92, 128])
        );
        assert_eq!(
            value["execution_assurance"]["rolling_grouped_moe_revocation_evidence"][0]["sha256"],
            ROLLING_GROUPED_MOE_64_REVOCATION_EVIDENCE_SHA256
        );
        assert_eq!(
            value["execution_assurance"]["rolling_grouped_moe_revocation_evidence"][1]["sha256"],
            ROLLING_GROUPED_MOE_92_REVOCATION_EVIDENCE_SHA256
        );
        assert_eq!(
            value["execution_assurance"]["rolling_grouped_moe_revocation_evidence"][2]["sha256"],
            ROLLING_GROUPED_MOE_128_REVOCATION_EVIDENCE_SHA256
        );
        assert_eq!(value["ownership"]["reusable_sequential_owner"], true);
        assert_eq!(value["ownership"]["native_device_token_state"], true);
        assert_eq!(value["ownership"]["tensor_touch_trace"], true);
        assert_eq!(value["trace"]["tensor_touch"]["safe_drop_evidence"], false);
        assert_eq!(value["production_admission"], false);
        let module = unsafe { &*std::ptr::addr_of!(RUNTIME_MODULE) };
        assert_eq!(module.module_kind_flags & LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
            LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK);
        assert_ne!(module.module_kind_flags & LOKAI_MODULE_TRUST_REQUIRES_SANDBOX, 0);
        assert_eq!(module.module_kind_flags & LOKAI_MODULE_TRUST_SIGNED_IN_PROCESS, 0);
        assert_eq!(value["ownership"]["independent_work_state_rearm"], true);
        assert_eq!(
            value["execution_assurance"]["single_work_unit_per_activated_owner"],
            false
        );
        assert_eq!(
            value["execution_assurance"]["sequential_work_units_require_result_release"],
            true
        );
        assert_eq!(
            value["execution_assurance"]["tensor_touch_trace_qualified"],
            false
        );
    }

    #[test]
    fn retained_input_carries_pending_once_and_preserves_ordered_identity() {
        let start = serde_json::to_vec(&json!({"harness_session": {
            "schema_version": "lokai.qwen35_hybrid_session.v1",
            "enabled": true, "mode": "start", "session_id": "flash_session_01",
            "iteration": 1, "reset": true
        }})).unwrap();
        let mut lifecycle = Qwen35SessionLifecycle::new();
        let contract = work_session_contract(&start).unwrap();
        let first = lifecycle.prepare(&contract).unwrap();
        assert_eq!(retained_work_input(&start, &first, &[10, 11]).unwrap(),
                   (vec![10, 11], false));
        lifecycle.commit(&first, 4, 99).unwrap();
        let mut append: Value = serde_json::from_slice(&start).unwrap();
        append["harness_session"]["mode"] = json!("append");
        append["harness_session"]["iteration"] = json!(2);
        append["harness_session"]["reset"] = json!(false);
        let bytes = serde_json::to_vec(&append).unwrap();
        let next = work_session_contract(&bytes).unwrap();
        assert!(!lifecycle.owner_rearm_required(&next).unwrap());
        let transition = lifecycle.prepare(&next).unwrap();
        assert_eq!(transition.cache_rows_before, 4);
        assert_eq!(retained_work_input(&bytes, &transition, &[12, 13]).unwrap(),
                   (vec![99, 12, 13], false));
        lifecycle.commit(&transition, 8, 100).unwrap();
        assert!(lifecycle.prepare(&next).is_err());
        append["harness_session"]["iteration"] = json!(3);
        append["harness_session"]["session_id"] = json!("flash_other_01");
        let wrong = work_session_contract(&serde_json::to_vec(&append).unwrap()).unwrap();
        assert!(lifecycle.prepare(&wrong).is_err());
    }

    #[test]
    fn same_response_uses_only_pending_and_rotation_discards_old_state() {
        use lokai_model_qwen36_session::WorkSessionContract;
        let mut lifecycle = Qwen35SessionLifecycle::new();
        let first = lifecycle.prepare(&WorkSessionContract::Start {
            session_id: "flash_session_02".into(), iteration: 1,
        }).unwrap();
        lifecycle.commit(&first, 8192, 42).unwrap();
        let append = lifecycle.prepare(&WorkSessionContract::Append {
            session_id: "flash_session_02".into(), iteration: 2,
        }).unwrap();
        let contract = br#"{"harness_session":{"continuation_scope":"same_response_parent"}}"#;
        assert_eq!(retained_work_input(contract, &append, &[999]).unwrap(),
                   (vec![42], true));
        assert!(retained_work_input(contract, &first, &[999]).is_err());
        assert!(retained_work_input(br#"{"harness_session":{"continuation_scope":3}}"#,
                                    &append, &[999]).is_err());
        let rotation = WorkSessionContract::Rotate {
            session_id: "flash_session_02".into(), prior_iteration: 1,
        };
        assert!(lifecycle.owner_rearm_required(&rotation).unwrap());
        let fresh = Qwen35SessionLifecycle::new().prepare(&rotation.after_owner_rearm()).unwrap();
        assert_eq!(fresh.cache_rows_before, 0);
        assert_eq!(fresh.pending_token, None);
        assert_eq!(retained_work_input(b"{}", &fresh, &[7, 8]).unwrap(), (vec![7, 8], false));
    }

    #[test]
    fn unknown_continuation_scope_is_rejected() {
        use lokai_model_qwen36_session::WorkSessionContract;
        let lifecycle = Qwen35SessionLifecycle::new();
        let transition = lifecycle
            .prepare(&WorkSessionContract::Start {
                session_id: "flash_scope_test".into(),
                iteration: 1,
            })
            .unwrap();
        assert!(retained_work_input(
            br#"{"harness_session":{"continuation_scope":"unknown_scope"}}"#,
            &transition,
            &[1, 2],
        )
        .is_err());
    }

    #[test]
    fn empty_input_on_fresh_session_is_rejected() {
        use lokai_model_qwen36_session::WorkSessionContract;
        let lifecycle = Qwen35SessionLifecycle::new();
        let transition = lifecycle
            .prepare(&WorkSessionContract::Start {
                session_id: "flash_empty_test".into(),
                iteration: 1,
            })
            .unwrap();
        assert!(retained_work_input(b"{}", &transition, &[]).is_err());
    }

    #[test]
    fn native_mixed_source_identity_is_admitted_without_aliasing() {
        let parsed = parse_runtime_payload(&payload_for_model(
            NATIVE_SM80_DIRECT_PROFILE_ID,
            NATIVE_MIXED_MODEL_ID,
        ))
        .unwrap();
        assert_eq!(parsed.model_id, NATIVE_MIXED_MODEL_ID);
        assert_ne!(parsed.model_id, MODEL_ID);
    }

    #[test]
    fn native_q8_dense_candidate_is_admitted_without_aliasing() {
        let parsed = parse_runtime_payload(&payload_for_model(
            NATIVE_SM80_DIRECT_PROFILE_ID,
            NATIVE_FAST_K_Q8_DENSE_MODEL_ID,
        ))
        .unwrap();
        assert_eq!(parsed.model_id, NATIVE_FAST_K_Q8_DENSE_MODEL_ID);
        assert_ne!(parsed.model_id, NATIVE_FAST_K_MODEL_ID);
    }

    #[test]
    fn native_role_q3_candidate_is_admitted_without_aliasing() {
        let parsed = parse_runtime_payload(&payload_for_model(
            NATIVE_SM80_DIRECT_PROFILE_ID,
            NATIVE_ROLE_Q3_MODEL_ID,
        ))
        .unwrap();
        assert_eq!(parsed.model_id, NATIVE_ROLE_Q3_MODEL_ID);
        assert_ne!(parsed.model_id, NATIVE_FAST_K_MODEL_ID);
    }

    #[test]
    fn qwen4_source_candidate_keeps_its_own_bound_model_identity() {
        let parsed = parse_runtime_payload(&payload_for_model(
            NATIVE_SM80_DIRECT_PROFILE_ID, QWEN4_SOURCE_Q4_MODEL_ID,
        )).unwrap();
        assert_eq!(parsed.model_id, QWEN4_SOURCE_Q4_MODEL_ID);
        assert_ne!(parsed.model_id, NATIVE_FAST_K_MODEL_ID);
    }

    #[test]
    fn only_pending_token_continuation_reuses_decode_workspace() {
        assert!(reuse_decode_workspace(true, true, 1));
        for (append, same_response, rows) in [
            (false, false, 1), (false, true, 1), (true, false, 1),
            (true, true, 0), (true, true, 2), (true, false, 8192),
        ] {
            assert!(!reuse_decode_workspace(append, same_response, rows));
        }
    }

    #[test]
    fn live_slab_credit_requires_owner_lease_and_charges_index_growth() {
        let mut topology = Qwen4ExpTopology::qwen38_flash_next();
        topology.hidden_size = 2048;
        topology.hc_count = 4;
        topology.index_compression_ratio = 4;
        let rows = 131072;
        let bytes = 7_438_598_144;
        let lease = rows * 32768;
        let sample = [(4096, bytes)];
        let measured = |n| SlabObservation::measured(&topology, 262144, 4096, rows,
            270336, bytes, n, (512, 0), 262144);
        assert!(measured(lease - 1).is_none());
        let slab = measured(lease).unwrap();
        let forecast = |n, cap| slab.for_append(&topology, &sample, n, cap, 1048576);
        let adjusted = forecast(1154, 270336).unwrap();
        assert!(adjusted >= bytes - lease + 1154 * 32768);
        assert!(adjusted < 5_575_147_520);
        assert!(forecast(1154, 552960).unwrap() > adjusted);
        assert!(forecast(1154, 262144).is_none());
        assert!(forecast(1154, 1048577).is_none());
        assert!(forecast(4097, 270336).is_none());
        assert!(slab.for_append(&topology, &[(4096, bytes + 1)], 1154, 270336, 1048576).is_none());
        assert!(slab.for_append(&topology, &[(4096, bytes), (512, 25)], 1154, 270336, 1048576).is_none());
    }

    #[test]
    fn first_narrow_append_credits_only_measured_row_storage() {
        let mut topology = Qwen4ExpTopology::qwen38_flash_next();
        topology.hidden_size = 2048;
        topology.hc_count = 4;
        topology.index_compression_ratio = 4;
        let bytes = 9_275_703_296;
        let lease = 1usize << 32;
        let sample = [(4096, bytes)];
        let measured = |n| SlabObservation::measured(&topology, 509514, 4096, 131072,
            1015808, bytes, lease, (512, n), 1007724);
        assert!(measured(4097).is_none());
        assert!(measured(bytes).is_none());
        let row_bytes = 53248;
        let slab = measured(row_bytes * 4096).unwrap();
        assert_eq!(slab.attention_credit(4096), Some(0));
        assert_eq!(slab.attention_credit(4097), None);
        let forecast = |s: SlabObservation| s.for_append(&topology, &sample, 324, 1015808, 1048576).unwrap();
        let prior = forecast(measured(0).unwrap());
        assert_eq!(prior - forecast(slab), (4096 - 324) * row_bytes);
        assert!(prior > 4_620_943_360);
        assert!(forecast(slab) < 4_620_943_360);
    }

    #[test]
    fn retained_prompt_workspace_forecast_no_samples_returns_none() {
        assert_eq!(retained_prompt_workspace_forecast(&[], 100), None);
    }

    #[test]
    fn retained_prompt_workspace_forecast_single_sample_conservative_for_smaller() {
        // Single sample: 32768 rows at 4000 bytes
        // Smaller packet (5180 rows) gets the full conservative bound (4000), not proportional (633)
        let samples = [(32768usize, 4000usize)];
        assert_eq!(retained_prompt_workspace_forecast(&samples, 5180), Some(4000));
        // Same rows: proportional
        assert_eq!(retained_prompt_workspace_forecast(&samples, 32768), Some(4000));
        // Larger packet: scales up
        assert_eq!(retained_prompt_workspace_forecast(&samples, 65536), Some(8000));
    }

    #[test]
    fn retained_prompt_workspace_forecast_single_sample_scales_up() {
        // 718 rows at 700 bytes; 6221 rows scales up proportionally
        let samples = [(718usize, 700usize)];
        assert_eq!(retained_prompt_workspace_forecast(&samples, 6221), Some(6066));
    }

    #[test]
    fn retained_prompt_workspace_forecast_two_samples_linear_fit() {
        // Two samples: (1000, 10000) and (500, 5000)
        // per_row = (10000-5000)/(1000-500) = 5000/500 = 10
        // fixed = 5000 - 10*500 = 0
        // forecast for 2000 = 0 + 10*2000 = 20000
        let samples = [(1000usize, 10000usize), (500usize, 5000usize)];
        assert_eq!(retained_prompt_workspace_forecast(&samples, 2000), Some(20000));
        // Below all observations: physical floor is the minimum observed (5000)
        assert_eq!(retained_prompt_workspace_forecast(&samples, 100), Some(5000));
    }

    #[test]
    fn retained_prompt_workspace_forecast_measured_counterexample() {
        let samples = [(32768usize, 3873439744usize), (1154usize, 1480589312usize)];
        for &(rows, bytes) in &samples {
            assert_eq!(retained_prompt_workspace_forecast(&samples, rows), Some(bytes));
        }
        assert!(retained_prompt_workspace_forecast(&samples, 5180).unwrap() < 3873439744);
        assert_eq!(retained_prompt_workspace_forecast(&samples, 1), Some(1480589312));
        let observed = [samples[0], samples[1], (5180, 2657091584)];
        assert_eq!(retained_prompt_workspace_forecast(&observed, 5180), Some(2657091584));
    }

    #[test]
    fn retained_prompt_workspace_forecast_rounds_up_and_checks_multi_sample_arithmetic() {
        assert_eq!(retained_prompt_workspace_forecast(&[(1, 10), (3, 11)], 2), Some(11));
        assert_eq!(retained_prompt_workspace_forecast(&[(1, 10), (3, 11)], 4), Some(12));
        let floor = usize::MAX / 2;
        for (samples, rows, minimum) in [
            ([(1, floor), (3, floor + 4)], 2, floor + 2),
            ([(1, floor), (3, floor + 2)], 4, floor + 3),
        ] {
            assert!(retained_prompt_workspace_forecast(&samples, rows)
                .is_none_or(|bytes| bytes >= minimum));
        }
    }

    #[test]
    fn prompt_workspace_observations_preserve_interior_peaks_beyond_four_shapes() {
        let mut samples = Vec::new();
        for (rows, bytes) in [(100, 1000), (150, 9000), (200, 2000),
            (250, 2500), (300, 3000), (350, 3500), (150, 8000), (150, 9500),
            (0, 10000), (400, 0)] {
            observe_prompt_workspace(&mut samples, rows, bytes);
        }
        assert_eq!(samples.len(), 6);
        assert!(samples.contains(&(150, 9500)));
        for rows in [150, 175, 200, 350, 400] {
            assert!(retained_prompt_workspace_forecast(&samples, rows).unwrap() >= 9500);
        }
    }

    #[test]
    fn retained_prompt_workspace_forecast_single_sample_counterexample_conservative() {
        // With only the 32768-row sample, forecasting 1154 rows must be conservative
        // (full 3,873,439,744 bytes, not proportional ~136 MB)
        let samples = [(32768usize, 3873439744usize)];
        let f = retained_prompt_workspace_forecast(&samples, 1154).unwrap();
        assert_eq!(f, 3873439744, "single-sample conservative bound must use full observed bytes");
    }

    #[test]
    fn retained_prompt_workspace_forecast_zero_values_filtered() {
        // Zero rows or zero bytes are filtered out
        assert_eq!(retained_prompt_workspace_forecast(&[(0, 700)], 100), None);
        assert_eq!(retained_prompt_workspace_forecast(&[(100, 0)], 100), None);
        // Mixed: valid sample survives
        let samples = [(0, 700), (100, 5000)];
        assert_eq!(retained_prompt_workspace_forecast(&samples, 200), Some(10000));
    }

    #[test]
    fn retained_prompt_workspace_forecast_overflow_returns_none() {
        // Overflow in proportional scaling
        let samples = [(1usize, usize::MAX)];
        assert_eq!(retained_prompt_workspace_forecast(&samples, 2), None);
    }

    #[test]
    fn retained_prompt_workspace_forecast_non_monotonic_observations() {
        // Non-monotonic: more rows but fewer bytes (contradictory)
        // saturating_sub makes delta_bytes = 0, so per_row = 0, fixed = bytes_lo
        let samples = [(100usize, 5000usize), (200usize, 3000usize)];
        // per_row = (3000-5000).saturating=0 / 100 = 0; fixed = 5000 - 0 = 5000
        // forecast = 5000 for any rows
        assert_eq!(retained_prompt_workspace_forecast(&samples, 150), Some(5000));
    }

    #[test]
    fn retained_prompt_workspace_forecast_same_row_count() {
        // Multiple samples at the same row count: use max bytes
        let samples = [(100usize, 5000usize), (100usize, 7000usize)];
        assert_eq!(retained_prompt_workspace_forecast(&samples, 100), Some(7000));
    }

    #[test]
    fn retained_prompt_workspace_forecast_zero_rows_returns_none() {
        let samples = [(100usize, 5000usize)];
        assert_eq!(retained_prompt_workspace_forecast(&samples, 0), None);
    }

    #[test]
    fn retained_expert_counters_include_partial_refill_without_recounting_initial_upload() {
        let before = json!({"misses": 40, "mapped_payload_bytes_fetched": 400,
            "static_resident": {"descriptor_gathers": 10, "upload_us": 100,
                "upload_copies": 5, "uploaded_payload_bytes": 1000}});
        let mut after = json!({"misses": 43, "mapped_payload_bytes_fetched": 430,
            "static_resident": {"descriptor_gathers": 13, "upload_us": 112,
                "upload_copies": 7, "uploaded_payload_bytes": 1200}});
        subtract_retained_expert_counters(&before, &mut after);
        assert_eq!(after["misses"], 3);
        assert_eq!(after["mapped_payload_bytes_fetched"], 30);
        assert_eq!(after["static_resident"]["descriptor_gathers"], 3);
        assert_eq!(after["static_resident"]["upload_us"], 12);
        assert_eq!(after["static_resident"]["upload_copies"], 2);
        assert_eq!(after["static_resident"]["uploaded_payload_bytes"], 200);
    }

    #[test]
    fn prompt_expert_tier_reuse_requires_retained_owner_and_explicit_policy() {
        for append in [false, true] {
            for same_response in [false, true] {
                for enabled in [false, true] {
                    assert_eq!(reuse_prompt_expert_tier(append, same_response, enabled),
                        append && !same_response && enabled);
                }
            }
        }
    }

    #[test]
    fn released_owner_accepts_sequential_independent_work_units() {
        assert!(independent_work_ready(false, false));
        assert!(!independent_work_ready(true, false));
        assert!(!independent_work_ready(false, true));
        assert_eq!(next_work_unit_ordinal(0), 1);
        assert_eq!(next_work_unit_ordinal(1), 2);
        assert_eq!(next_work_unit_ordinal(u64::MAX), u64::MAX);
    }

    #[test]
    fn runtime_module_contract_is_complete() {
        let module = unsafe { &*lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1) };
        assert!(module.is_well_formed());
        assert_ne!(module.module_build_sha256, [0; 32]);
        assert!(lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1 + 1).is_null());
    }

    #[test]
    fn payload_accepts_only_qualified_or_rollback_profiles() {
        assert_eq!(
            parse_runtime_payload(&payload(GROUPED_MOE_PROFILE_ID))
                .unwrap()
                .prefill_profile_id,
            GROUPED_MOE_PROFILE_ID
        );
        assert_eq!(
            parse_runtime_payload(&payload(PB1_PROFILE_ID))
                .unwrap()
                .prefill_profile_id,
            PB1_PROFILE_ID
        );
        assert_eq!(
            parse_runtime_payload(&payload(ROLLING_GROUPED_MOE_PROFILE_ID))
                .unwrap()
                .prefill_profile_id,
            ROLLING_GROUPED_MOE_PROFILE_ID
        );
        assert_eq!(
            parse_runtime_payload(&payload(PACK_CACHE_MISSES_PROFILE_ID))
                .unwrap()
                .prefill_profile_id,
            PACK_CACHE_MISSES_PROFILE_ID
        );
        assert_eq!(
            parse_runtime_payload(&payload(NATIVE_SM80_DIRECT_PROFILE_ID))
                .unwrap()
                .prefill_profile_id,
            NATIVE_SM80_DIRECT_PROFILE_ID
        );
        assert!(parse_runtime_payload(&payload("unqualified")).is_err());
    }

    #[test]
    fn calibration_device_identity_survives_live_capacity_changes_only_when_hash_bound() {
        use lokai_runtime_core::HardwareCapabilitySnapshot;
        for available in [1_000_000, 2_000_000] {
            let hardware = HardwareCapabilitySnapshot { backend_id: "cuda".into(),
                device_identity_sha256: [7; 32], available_device_bytes: available,
                available_host_bytes: 9000000, feature_ids: vec![] };
            let mut contract = json!({"hardware_snapshot_sha256": hex_digest(&hardware.snapshot_sha256()),
                "hardware_snapshot": {"backend_id": "cuda", "device_identity_sha256": hex_digest(&[7; 32]),
                    "available_device_bytes": available, "available_host_bytes": 9000000, "feature_ids": []}});
            assert_eq!(verified_calibration_device_identity(&contract), Some(hex_digest(&[7; 32])));
            contract["hardware_snapshot"]["available_device_bytes"] = json!(available + 1);
            assert_eq!(verified_calibration_device_identity(&contract), None);
        }
        assert_eq!(verified_calibration_device_identity(&json!({})), None);
    }

    #[test]
    fn workspace_configuration_ignores_residency_budgets_but_not_execution_controls() {
        let base = vec![("LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_MOE".into(), "1".into())];
        let mut tuned = base.clone();
        tuned.push(("LOKAI_QWEN4EXP_CUDA_Q4_MAPPED_DECODE_HOT_BYTES".into(), "13200000000".into()));
        tuned.push(("LOKAI_QWEN4EXP_ABI_CANARY_WORKSPACE_CALIBRATION_PATH".into(), "fixture.json".into()));
        let blas = Some([13, 4, 1]);
        let original = workspace_configuration_digest(base.clone(), blas);
        assert_eq!(original, workspace_configuration_digest(tuned, blas));
        assert_ne!(original, workspace_configuration_digest(base.clone(), Some([12, 8, 0])));
        let mut workspace = base.clone();
        workspace.push(("CUBLAS_WORKSPACE_CONFIG".into(), ":4096:8".into()));
        assert_ne!(original, workspace_configuration_digest(workspace, blas));
        let changed = vec![(base[0].0.clone(), "0".into())];
        assert_ne!(original, workspace_configuration_digest(changed, blas));
    }

    #[test]
    fn sealed_workspace_calibration_seeds_known_shapes_and_stale_data_falls_back() {
        let mut parsed = parse_runtime_payload(&payload(NATIVE_SM80_DIRECT_PROFILE_ID)).unwrap();
        let authority = ActivationAuthority {
            contract_sha256: [1; 32], runtime_payload_sha256: digest('1'),
            route_binding_sha256: digest('2'), hardware_snapshot_sha256: digest('3'),
            device_identity_sha256: None,
            runtime_path_admission_sha256: digest('4'),
        };
        let blas = Some([13, 4, 1]);
        let (empty, initial) = initial_workspace_calibration(&parsed, &authority, blas);
        assert!(empty.is_empty());
        assert_eq!(initial["status"], "not_configured");
        parsed.prompt_workspace_calibration = Some(json!({
            "schema_version": "lokai.prefill.workspace_calibration.v1",
            "identity": initial["identity"], "source_receipt_sha256": digest('5'),
            "samples": [[1154, 2000000000u64], [4096, 3873439744u64]],
        }));
        let (samples, admitted) = initial_workspace_calibration(&parsed, &authority, blas);
        assert_eq!(samples.len(), 2);
        assert_eq!(admitted["status"], "admitted");
        let (samples, other) = initial_workspace_calibration(&parsed, &authority, Some([12, 8, 0]));
        assert!(samples.is_empty());
        assert_eq!(other["status"], "calibration_execution_identity_mismatch");
        let (samples, unknown) = initial_workspace_calibration(&parsed, &authority, None);
        assert!(samples.is_empty());
        assert_eq!(unknown["status"], "projection_library_unverified");
        assert_eq!(unknown["stale_calibration_blocks_execution"], false);
        parsed.prompt_workspace_calibration.as_mut().unwrap()["identity"]["module_build_sha256"] = json!(digest('6'));
        let (samples, stale) = initial_workspace_calibration(&parsed, &authority, blas);
        assert!(samples.is_empty());
        assert_eq!(stale["status"], "calibration_execution_identity_mismatch");
        assert_eq!(stale["stale_calibration_blocks_execution"], false);
    }

    #[test]
    fn balanced_tiles_hold_boundaries_without_capping_larger_inputs() {
        for limit in [2370, 2388] {
            assert_eq!(balanced_prompt_tile(5180, limit), 1792);
        }
        for limit in [2921, 2938] {
            assert_eq!(balanced_prompt_tile(5180, limit), 2688);
        }
        assert_eq!(balanced_prompt_tile(32768, 8192), 8192);
        assert_eq!(balanced_prompt_tile(1154, 1154), 1154);
        for rows in [3usize, 17, 129, 5180, 65536, 1_000_000, usize::MAX] {
            for available in [2usize, 15, 127, 129, 257, 2370, 2938, 4096, 8192, usize::MAX / 2] {
                let tile = balanced_prompt_tile(rows, available);
                assert!(tile <= available);
                assert_eq!(rows.div_ceil(tile), rows.div_ceil(available));
                assert!(tile == available || rows % tile != 1);
            }
        }
    }

    #[test]
    fn workspace_tiles_follow_measured_headroom_not_total_context() {
        assert_eq!(prompt_tile_for_workspace(&[(1024, 1024), (8192, 8192)], 8192, 3072), Some(3072));
        assert_eq!(prompt_tile_for_workspace(&[(1024, 1024), (8192, 8192)], 1154, 8192), Some(1154));
        assert_eq!(prompt_tile_for_workspace(&[], 8192, 8192), None);
        assert_eq!(prompt_tile_for_workspace(&[(1024, 1024)], 8192, 0), None);
        assert_eq!(prompt_tile_for_workspace(&[(1024, 1024)], 1, 8192), None);
        assert_eq!(prompt_workspace_sample_rows(32768, 8192), 8192);
        assert_eq!(prompt_workspace_sample_rows(1154, 4096), 1154);
        assert_eq!(prompt_workspace_sample_rows(4097, 4096), 4095);
        assert_eq!(prompt_workspace_sample_rows(8193, 4096), 4096);
    }

    #[test]
    fn layer_major_single_tile_does_not_fall_back_to_row_execution() {
        for rows in [2, 194, 1154, 4096, 5180, 8192] {
            assert!(layer_major_prompt_geometry(rows, rows, true));
            assert!(!layer_major_prompt_geometry(rows, rows, false));
        }
        assert!(!layer_major_prompt_geometry(1, 1, true));
        assert!(layer_major_prompt_geometry(4097, 4096, true));
        assert!(!layer_major_prompt_geometry(4097, 4096, false));
        assert!(!layer_major_prompt_geometry(3, 2, true));
        assert!(layer_major_prompt_geometry(5180, 4096, false));
        assert!(layer_major_prompt_geometry(5180, 4096, true));
    }

    #[test]
    fn prompt_chunk_geometry_is_profile_bound() {
        assert!(!grouped_moe_profile(PB1_PROFILE_ID));
        assert!(grouped_moe_profile(GROUPED_MOE_PROFILE_ID));
        assert!(grouped_moe_profile(ROLLING_GROUPED_MOE_PROFILE_ID));
        assert!(grouped_moe_profile(PACK_CACHE_MISSES_PROFILE_ID));
        assert!(grouped_moe_profile(NATIVE_SM80_DIRECT_PROFILE_ID));
        assert_eq!(prompt_chunk_rows(PB1_PROFILE_ID, 92).unwrap(), 1);
        assert_eq!(prompt_chunk_rows(GROUPED_MOE_PROFILE_ID, 92).unwrap(), 92);
        assert_eq!(prompt_chunk_rows(ROLLING_GROUPED_MOE_PROFILE_ID, 12).unwrap(), 12);
        assert_eq!(prompt_chunk_rows(ROLLING_GROUPED_MOE_PROFILE_ID, 92).unwrap(), 24);
        assert_eq!(prompt_chunk_rows(PACK_CACHE_MISSES_PROFILE_ID, 194).unwrap(), 194);
        assert_eq!(prompt_chunk_rows(NATIVE_SM80_DIRECT_PROFILE_ID, 194).unwrap(), 194);
        assert_eq!(parse_native_sm80_diagnostic_chunk_rows(None, 1_790).unwrap(), 194);
        assert_eq!(
            parse_native_sm80_diagnostic_chunk_rows(Some("1790"), 1_790).unwrap(),
            1_790
        );
        assert_eq!(
            parse_native_sm80_diagnostic_chunk_rows(Some("2048"), 5_943).unwrap(),
            2_048
        );
        assert_eq!(
            parse_native_sm80_diagnostic_chunk_rows(Some("4096"), 5_943).unwrap(),
            4_096
        );
        assert_eq!(
            parse_native_sm80_diagnostic_chunk_rows(Some("8192"), 16_384).unwrap(),
            8_192
        );
        assert_eq!(
            parse_native_sm80_diagnostic_chunk_rows(Some("8193"), 16_384).unwrap(),
            8_193
        );
        for rows in [16_384, 32_768, 65_536] {
            assert_eq!(parse_native_sm80_diagnostic_chunk_rows(Some(&rows.to_string()), rows).unwrap(), rows);
        }
        assert_eq!(parse_native_sm80_diagnostic_chunk_rows(Some("32768"), 24_576).unwrap(), 24_576);
        for invalid in ["", "0", "-1", "invalid", "184467440737095516160"] {
            assert!(parse_native_sm80_diagnostic_chunk_rows(Some(invalid), 24_576).is_err());
        }
        assert_eq!(
            prompt_prefill_mode(ROLLING_GROUPED_MOE_PROFILE_ID),
            "grouped_moe_rolling_chunk24_exact"
        );
        assert_eq!(
            prompt_prefill_mode(PACK_CACHE_MISSES_PROFILE_ID),
            "pack_cache_misses_shape_scoped_exact"
        );
        assert_eq!(
            prompt_prefill_mode(NATIVE_SM80_DIRECT_PROFILE_ID),
            "native_sm80_direct_shape_scoped_exact"
        );
    }

    #[test]
    fn prompt_profile_selection_uses_only_qualified_shapes() {
        let grouped = parse_runtime_payload(&payload(GROUPED_MOE_PROFILE_ID)).unwrap();
        for prompt_rows in GROUPED_MOE_QUALIFIED_PROMPT_ROWS {
            let selected = select_prompt_profile(&grouped, *prompt_rows);
            assert_eq!(selected.effective_profile_id, GROUPED_MOE_PROFILE_ID);
            assert!(!selected.fallback_applied);
        }
        for prompt_rows in [31, 92, 128, 386] {
            let selected = select_prompt_profile(&grouped, prompt_rows);
            assert_eq!(selected.effective_profile_id, PB1_PROFILE_ID);
            assert_eq!(
                selected.effective_qualification_sha256,
                PB1_PROFILE_QUALIFICATION_SHA256
            );
            assert!(selected.fallback_applied);
        }

        let rolling = parse_runtime_payload(&payload(ROLLING_GROUPED_MOE_PROFILE_ID)).unwrap();
        for prompt_rows in ROLLING_GROUPED_MOE_QUALIFIED_PROMPT_ROWS {
            let selected = select_prompt_profile(&rolling, *prompt_rows);
            assert_eq!(
                selected.effective_profile_id,
                ROLLING_GROUPED_MOE_PROFILE_ID
            );
            assert!(!selected.fallback_applied);
        }
        for prompt_rows in [29, 102, 386] {
            let selected = select_prompt_profile(&rolling, prompt_rows);
            assert_eq!(selected.effective_profile_id, PB1_PROFILE_ID);
            assert!(selected.fallback_applied);
            assert_eq!(selected.reason, "prompt_rows_outside_profile_qualification");
        }
        for prompt_rows in ROLLING_GROUPED_MOE_REVOKED_PROMPT_ROWS {
            let revoked = select_prompt_profile(&rolling, *prompt_rows);
            assert_eq!(revoked.effective_profile_id, PB1_PROFILE_ID);
            assert_eq!(
                revoked.effective_qualification_sha256,
                PB1_PROFILE_QUALIFICATION_SHA256
            );
            assert!(revoked.fallback_applied);
            assert_eq!(
                revoked.reason,
                "prompt_shape_revoked_by_natural_work_regression"
            );
        }

        let pack_misses = parse_runtime_payload(&payload(PACK_CACHE_MISSES_PROFILE_ID)).unwrap();
        for prompt_rows in PACK_CACHE_MISSES_QUALIFIED_PROMPT_ROWS {
            let selected = select_prompt_profile(&pack_misses, *prompt_rows);
            assert_eq!(selected.effective_profile_id, PACK_CACHE_MISSES_PROFILE_ID);
            assert!(!selected.fallback_applied);
        }
        for prompt_rows in [30, 64, 193, 633] {
            let selected = select_prompt_profile(&pack_misses, prompt_rows);
            assert_eq!(selected.effective_profile_id, PB1_PROFILE_ID);
            assert!(selected.fallback_applied);
        }

        let native_sm80 = parse_runtime_payload(&payload(NATIVE_SM80_DIRECT_PROFILE_ID)).unwrap();
        let selected = select_prompt_profile(&native_sm80, 194);
        assert_eq!(selected.effective_profile_id, NATIVE_SM80_DIRECT_PROFILE_ID);
        assert!(!selected.fallback_applied);
        for prompt_rows in [79, 193, 195, 632] {
            let selected = select_prompt_profile(&native_sm80, prompt_rows);
            assert_eq!(selected.effective_profile_id, PB1_PROFILE_ID);
            assert!(selected.fallback_applied);
        }
    }

    #[test]
    fn native_sm80_profile_rejects_older_cuda_architectures() {
        let mut value: Value =
            serde_json::from_slice(&payload(NATIVE_SM80_DIRECT_PROFILE_ID)).unwrap();
        value["cuda_architecture"] = json!(75);
        assert!(matches!(
            parse_runtime_payload(&serde_json::to_vec(&value).unwrap()),
            Err(error)
                if error == "qwen4exp_runtime_payload_native_sm80_architecture_unsupported"
        ));
    }

    #[test]
    fn pb1_profile_accepts_any_prompt_shape_without_fallback() {
        let pb1 = parse_runtime_payload(&payload(PB1_PROFILE_ID)).unwrap();
        for prompt_rows in [1, 30, 64, 102, 128, 386, 16_384] {
            let selected = select_prompt_profile(&pb1, prompt_rows);
            assert_eq!(selected.effective_profile_id, PB1_PROFILE_ID);
            assert_eq!(
                selected.effective_qualification_sha256,
                PB1_PROFILE_QUALIFICATION_SHA256
            );
            assert!(!selected.fallback_applied);
        }
    }

    #[test]
    fn pb1_payload_rejects_a_different_qualification_identity() {
        let mut value: Value = serde_json::from_slice(&payload(PB1_PROFILE_ID)).unwrap();
        value["profile_qualification_sha256"] = json!(digest('9'));
        assert!(matches!(
            parse_runtime_payload(&serde_json::to_vec(&value).unwrap()),
            Err(error) if error == "qwen4exp_runtime_payload_pb1_qualification_mismatch"
        ));
    }

    #[test]
    fn payload_rejects_relative_paths_and_zero_digests() {
        let mut value: Value = serde_json::from_slice(&payload(PB1_PROFILE_ID)).unwrap();
        value["pack_root"] = json!("relative");
        assert!(parse_runtime_payload(&serde_json::to_vec(&value).unwrap()).is_err());
        value["pack_root"] = json!(if cfg!(windows) { "C:\\pack" } else { "/pack" });
        value["expected_source_identity_sha256"] = json!("0".repeat(64));
        assert!(parse_runtime_payload(&serde_json::to_vec(&value).unwrap()).is_err());
    }

    #[test]
    fn completion_contract_binds_adaptive_window() {
        let work = serde_json::to_vec(&json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": true,
            "min_decode_steps": 2,
            "initial_decode_steps": 4,
            "continuation_enabled": true,
            "stop_token_ids": [151645],
        }))
        .unwrap();
        let contract = completion_contract(&work, 4, 32, 248_320).unwrap();
        assert!(contract.enabled);
        assert_eq!(contract.min_decode_steps, 2);
        assert_eq!(contract.initial_decode_steps, 4);
        assert!(contract.continuation_enabled);
        assert_eq!(contract.stop_token_ids, vec![151645]);
        assert!(completion_contract(&work, 5, 32, 248_320).is_err());
    }

    #[test]
    fn completion_contract_preserves_shared_repetition_controls() {
        let work = serde_json::to_vec(&json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": true,
            "min_decode_steps": 1,
            "initial_decode_steps": 4,
            "continuation_enabled": true,
            "stop_token_ids": [151645],
            "repeat_bigram_run_limit": 4,
            "structural_repeat_min_steps": 32,
        }))
        .unwrap();
        let contract = completion_contract(&work, 4, 32, 248_320).unwrap();
        assert_eq!(contract.repeat_bigram_run_limit, 4);
        assert_eq!(contract.structural_repeat_min_steps, 32);
        let mut state = AdaptiveCompletionState::new(&contract);
        for token in [4, 5, 4, 5, 4] {
            assert!(!state.observe_next(&contract, token));
        }
        assert!(state.observe_next(&contract, 5));
        assert_eq!(state.terminated_by, "repeat_bigram_run");
    }

    #[test]
    fn topk_summary_binds_the_binary_sidecar_identity() {
        let summary = topk_trace_summary(true, 3, 4, &[0xab; 32]);
        assert_eq!(summary["captured"], true);
        assert_eq!(summary["record_count"], 3);
        assert_eq!(summary["width"], 4);
        assert_eq!(summary["payload_encoding"], "binary_lktopk1");
        assert_eq!(summary["sha256"], "ab".repeat(32));

        let absent = topk_trace_summary(false, 3, 4, &[0; 32]);
        assert_eq!(absent["captured"], false);
        assert_eq!(absent["record_count"], 0);
        assert_eq!(absent["width"], 0);
        assert!(absent["sha256"].is_null());
    }

    #[test]
    fn binary_topk_trace_uses_shared_layout_and_preserves_sampled_scores() {
        let rows = [TopKTraceRow { step: 0, selected_token_id: 8,
            token_ids: vec![7, 8], logit_values: vec![3.0, 2.0] }];
        let bytes = build_binary_topk_trace(2, [9; 32], &rows).unwrap();
        assert_eq!(bytes.len(), 96);
        assert_eq!(&bytes[..8], b"LKTOPK1\0");
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 2);
        assert_eq!(&bytes[24..56], &[9; 32]);
        assert_eq!(u64::from_le_bytes(bytes[56..64].try_into().unwrap()), 32);
        assert_eq!(u32::from_le_bytes(bytes[68..72].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(bytes[80..84].try_into().unwrap()), 8);
        assert_eq!(f32::from_le_bytes(bytes[84..88].try_into().unwrap()), 2.0);
        assert_eq!(u32::from_le_bytes(bytes[88..92].try_into().unwrap()), 7);
        assert_eq!(f32::from_le_bytes(bytes[92..96].try_into().unwrap()), 3.0);
        if let Some(path) = std::env::var_os("LOKAI_TEST_BINARY_TOPK_PATH") {
            use std::io::Write;
            std::fs::OpenOptions::new().write(true).create_new(true).open(path)
                .unwrap().write_all(&bytes).unwrap();
        }
    }

    #[test]
    fn binary_topk_trace_rejects_unaligned_or_nonfinite_records() {
        let mut row = TopKTraceRow { step: 0, selected_token_id: 8,
            token_ids: vec![7, 8], logit_values: vec![3.0, 2.0] };
        assert!(build_binary_topk_trace(0, [9; 32], std::slice::from_ref(&row)).is_err());
        assert!(build_binary_topk_trace(2, [0; 32], std::slice::from_ref(&row)).is_err());
        row.step = 1;
        assert!(build_binary_topk_trace(2, [9; 32], std::slice::from_ref(&row)).is_err());
        row.step = 0;
        row.selected_token_id = 9;
        assert!(build_binary_topk_trace(2, [9; 32], std::slice::from_ref(&row)).is_err());
        row.selected_token_id = 8;
        row.logit_values[0] = f32::NAN;
        assert!(build_binary_topk_trace(2, [9; 32], std::slice::from_ref(&row)).is_err());
    }

    #[test]
    fn expert_routing_descriptor_omits_empty_or_zero_record_sidecars() {
        assert!(!expert_routing_descriptor_admitted(&[], 0));
        assert!(!expert_routing_descriptor_admitted(&[0; 96], 0));
        assert!(!expert_routing_descriptor_admitted(&[], 1));
        assert!(expert_routing_descriptor_admitted(&[0; 97], 1));
    }

    #[test]
    fn execution_trace_publication_drops_malformed_optional_descriptors() {
        let payload = [0x5au8; 96];
        let payload_sha256: [u8; 32] = Sha256::digest(payload).into();
        let valid = LokaiExecutionTraceV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecutionTraceV1>(),
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING,
            record_count: 1,
            payload: LokaiBytesV1 {
                ptr: payload.as_ptr(),
                len: payload.len() as u64,
            },
            payload_sha256,
            reserved: [0; 4],
        };
        let mut malformed = valid;
        malformed.record_count = 0;
        let mut traces = vec![malformed, valid];

        assert_eq!(retain_well_formed_execution_traces(&mut traces), 1);
        assert_eq!(traces.len(), 1);
        assert!(traces[0].is_well_formed());
    }
}
