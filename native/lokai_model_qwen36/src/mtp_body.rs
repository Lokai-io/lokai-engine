//! Exact one-layer Qwen3.6 MTP drafter body qualification.

use crate::{execute_qwen35_mtp_prefc_batch, Qwen35MtpPreFcConfig, Qwen35MtpSidecar};
use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
use lokai_backend_cuda::qwen36_output_runtime::{
    execute_resident_bf16_attention_device, execute_resident_bf16_ffn_device,
    execute_resident_bf16_projection, execute_resident_bf16_prompt_body_device,
    prewarm_resident_bf16_projections, Qwen36Bf16AttentionDeviceRequest,
    Qwen36Bf16FfnDeviceRequest, Qwen36Bf16ProjectionRequest, Qwen36Bf16PromptBodyDeviceRequest,
    Qwen36Bf16PromptBodyWorkspace,
};
use lokai_runtime_core::MlfTensorCoordinate;
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const HIDDEN: usize = 5_120;
const INTERMEDIATE: usize = 17_408;
const HEADS: usize = 24;
const KV_HEADS: usize = 4;
const HEAD_DIM: usize = 256;
const VALUE_DIM: usize = HEADS * HEAD_DIM;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const QUERY_GATE_DIM: usize = VALUE_DIM * 2;
const ROPE_DIM: usize = 64;
const ROPE_THETA: f32 = 10_000_000.0;

#[derive(Clone, Debug)]
pub struct Qwen35MtpBodyExecution {
    pub final_norm: Vec<f32>,
    pub receipt: Value,
}

#[derive(Clone, Debug)]
pub struct Qwen35MtpPromptBodyExecution {
    pub final_norm_rows: Vec<Vec<f32>>,
    pub receipt: Value,
}

/// Validation-only access to the CUDA stream and exact activation primitive
/// already owned by the live Q4 target. It does not expose target KV or model
/// body scratch and cannot mutate the target decoder state.
pub struct Qwen35MtpDeviceFfnContext {
    stream: Arc<CudaSessionStream>,
    activation_function_handle: u64,
    prefc_norm_concat_function_handle: u64,
    input_norm_function_handle: u64,
    residual_norm_bf16_function_handle: u64,
    residual_norm_f32_function_handle: u64,
    attention_append_function_handle: u64,
    attention_function_handle: u64,
    prompt_workspace: Option<Mutex<Qwen36Bf16PromptBodyWorkspace>>,
}

impl Qwen35MtpDeviceFfnContext {
    pub(crate) fn new(
        stream: Arc<CudaSessionStream>,
        activation_function_handle: u64,
        prefc_norm_concat_function_handle: u64,
        input_norm_function_handle: u64,
        residual_norm_bf16_function_handle: u64,
        residual_norm_f32_function_handle: u64,
        attention_append_function_handle: u64,
        attention_function_handle: u64,
        prompt_workspace_shape: Option<(usize, usize)>,
    ) -> Result<Self, String> {
        if stream.address() == 0
            || activation_function_handle == 0
            || prefc_norm_concat_function_handle == 0
            || input_norm_function_handle == 0
            || residual_norm_bf16_function_handle == 0
            || residual_norm_f32_function_handle == 0
            || attention_append_function_handle == 0
            || attention_function_handle == 0
        {
            return Err("qwen35_mtp_device_ffn_context_incomplete".into());
        }
        let prompt_workspace = prompt_workspace_shape
            .map(|(rows, cache_rows)| {
                Qwen36Bf16PromptBodyWorkspace::new(
                    rows,
                    cache_rows,
                    HIDDEN,
                    QUERY_GATE_DIM,
                    KV_DIM,
                    VALUE_DIM,
                    INTERMEDIATE,
                    ROPE_DIM / 2,
                )
                .map(Mutex::new)
            })
            .transpose()?;
        Ok(Self {
            stream,
            activation_function_handle,
            prefc_norm_concat_function_handle,
            input_norm_function_handle,
            residual_norm_bf16_function_handle,
            residual_norm_f32_function_handle,
            attention_append_function_handle,
            attention_function_handle,
            prompt_workspace,
        })
    }

    pub(crate) fn stream_address(&self) -> u64 {
        self.stream.address()
    }

    pub(crate) fn prefc_norm_concat_function_handle(&self) -> u64 {
        self.prefc_norm_concat_function_handle
    }
}

#[derive(Clone, Debug, Default)]
pub struct Qwen35MtpTemporaryKv {
    first_position: Option<usize>,
    key_rows: Vec<f32>,
    value_rows: Vec<f32>,
}

impl Qwen35MtpTemporaryKv {
    pub fn rows(&self) -> usize {
        self.key_rows.len() / KV_DIM
    }

    /// Remove a speculative suffix while preserving the committed prefix.
    /// This is validation-only state; target-model KV remains independently
    /// owned by the transactional Q4 session.
    pub fn truncate_rows_for_validation(&mut self, rows: usize) -> Result<(), String> {
        let current_rows = self.rows();
        if self.key_rows.len() != self.value_rows.len() || self.key_rows.len() % KV_DIM != 0 {
            return Err("qwen35_mtp_temporary_kv_shape_invalid".into());
        }
        if rows > current_rows {
            return Err(format!(
                "qwen35_mtp_temporary_kv_truncate_growth:{rows}>{current_rows}"
            ));
        }
        let retained_values = rows
            .checked_mul(KV_DIM)
            .ok_or_else(|| "qwen35_mtp_temporary_kv_truncate_overflow".to_string())?;
        self.key_rows.truncate(retained_values);
        self.value_rows.truncate(retained_values);
        if rows == 0 {
            self.first_position = None;
        }
        Ok(())
    }

    fn validate_next_position(&self, position: usize) -> Result<(), String> {
        if self.key_rows.len() != self.value_rows.len() || self.key_rows.len() % KV_DIM != 0 {
            return Err("qwen35_mtp_temporary_kv_shape_invalid".into());
        }
        if let Some(first_position) = self.first_position {
            let expected = first_position
                .checked_add(self.rows())
                .ok_or_else(|| "qwen35_mtp_temporary_kv_position_overflow".to_string())?;
            if position != expected {
                return Err(format!(
                    "qwen35_mtp_temporary_kv_position:{position}!={expected}"
                ));
            }
        }
        Ok(())
    }

    fn append(&mut self, position: usize, key: &[f32], value: &[f32]) -> Result<(), String> {
        self.validate_next_position(position)?;
        if key.len() != KV_DIM || value.len() != KV_DIM {
            return Err(format!(
                "qwen35_mtp_temporary_kv_append:key={}:value={}:expected={KV_DIM}",
                key.len(),
                value.len()
            ));
        }
        if self.first_position.is_none() {
            self.first_position = Some(position);
        }
        self.key_rows.extend_from_slice(key);
        self.value_rows.extend_from_slice(value);
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct ProjectionExecution {
    output: Vec<f32>,
    receipt: Value,
    reference_qualified: bool,
    cache_hit: bool,
}

/// Execute the exact one-layer MTP body with an empty, temporary one-row KV
/// cache. The target model's committed KV state is neither accepted nor
/// mutated by this qualification rung.
pub fn execute_qwen35_mtp_body_for_validation(
    sidecar: &Qwen35MtpSidecar,
    pre_fc_hidden: &[f32],
    local_position: usize,
    config: &Qwen35MtpPreFcConfig,
    compare_cpu_projections: bool,
) -> Result<Qwen35MtpBodyExecution, String> {
    let mut temporary_kv = Qwen35MtpTemporaryKv::default();
    execute_qwen35_mtp_body_step_for_validation(
        sidecar,
        pre_fc_hidden,
        local_position,
        config,
        compare_cpu_projections,
        &mut temporary_kv,
    )
}

/// Advance one exact MTP row while retaining only the drafter's temporary KV.
/// Target KV remains separately owned and is never mutated by this path.
pub fn execute_qwen35_mtp_body_step_for_validation(
    sidecar: &Qwen35MtpSidecar,
    pre_fc_hidden: &[f32],
    local_position: usize,
    config: &Qwen35MtpPreFcConfig,
    compare_cpu_projections: bool,
    temporary_kv: &mut Qwen35MtpTemporaryKv,
) -> Result<Qwen35MtpBodyExecution, String> {
    if pre_fc_hidden.len() != HIDDEN {
        return Err(format!(
            "qwen35_mtp_body_input_shape:{}!={HIDDEN}",
            pre_fc_hidden.len()
        ));
    }
    temporary_kv.validate_next_position(local_position)?;
    let temporary_kv_rows_before = temporary_kv.rows();
    let started = Instant::now();
    let input_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.input_layernorm.weight")?;
    let post_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.post_attention_layernorm.weight")?;
    let q_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.self_attn.q_norm.weight")?;
    let k_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.self_attn.k_norm.weight")?;
    let final_norm_weight = sidecar.read_bf16_values_for_validation("mtp.norm.weight")?;

    let attention_input = rms_norm(pre_fc_hidden, &input_norm_weight, config.rms_epsilon)?;
    let q = project(
        sidecar,
        "mtp.layers.0.self_attn.q_proj.weight",
        &attention_input,
        HIDDEN,
        QUERY_GATE_DIM,
        config,
        compare_cpu_projections,
    )?;
    let k = project(
        sidecar,
        "mtp.layers.0.self_attn.k_proj.weight",
        &attention_input,
        HIDDEN,
        KV_DIM,
        config,
        compare_cpu_projections,
    )?;
    let v = project(
        sidecar,
        "mtp.layers.0.self_attn.v_proj.weight",
        &attention_input,
        HIDDEN,
        KV_DIM,
        config,
        compare_cpu_projections,
    )?;
    let attention_core_started = Instant::now();
    let attention_core = gated_attention_with_temporary_kv(
        &q.output,
        &k.output,
        &v.output,
        &q_norm_weight,
        &k_norm_weight,
        config.rms_epsilon,
        local_position,
        temporary_kv,
        true,
    )?;
    let attention_core_us = elapsed_us(attention_core_started);
    let o = project(
        sidecar,
        "mtp.layers.0.self_attn.o_proj.weight",
        &attention_core.output,
        VALUE_DIM,
        HIDDEN,
        config,
        compare_cpu_projections,
    )?;
    let after_attention = add_exact(pre_fc_hidden, &o.output, "after_attention")?;
    let ffn_input = rms_norm(&after_attention, &post_norm_weight, config.rms_epsilon)?;
    let gate = project(
        sidecar,
        "mtp.layers.0.mlp.gate_proj.weight",
        &ffn_input,
        HIDDEN,
        INTERMEDIATE,
        config,
        compare_cpu_projections,
    )?;
    let up = project(
        sidecar,
        "mtp.layers.0.mlp.up_proj.weight",
        &ffn_input,
        HIDDEN,
        INTERMEDIATE,
        config,
        compare_cpu_projections,
    )?;
    let activation_started = Instant::now();
    let ffn_mid = gate
        .output
        .par_iter()
        .zip(up.output.par_iter())
        .map(|(gate, up)| silu(*gate) * *up)
        .collect::<Vec<_>>();
    require_finite("ffn_mid", &ffn_mid)?;
    let activation_us = elapsed_us(activation_started);
    let down = project(
        sidecar,
        "mtp.layers.0.mlp.down_proj.weight",
        &ffn_mid,
        INTERMEDIATE,
        HIDDEN,
        config,
        compare_cpu_projections,
    )?;
    let layer_hidden = add_exact(&after_attention, &down.output, "layer_hidden")?;
    let final_norm = rms_norm(&layer_hidden, &final_norm_weight, config.rms_epsilon)?;
    temporary_kv.append(
        local_position,
        &attention_core.current_key,
        &attention_core.current_value,
    )?;

    let projections = [&q, &k, &v, &o, &gate, &up, &down];
    let cpu_references_qualified = projections.iter().all(|item| item.reference_qualified);
    let resident_cache_hits = projections.iter().filter(|item| item.cache_hit).count();
    let ok = cpu_references_qualified && final_norm.iter().all(|value| value.is_finite());
    let receipt = json!({
        "schema_version": "lokai.qwen35.mtp_body_validation.v1",
        "ok": ok,
        "status": if ok { "passed_fail_closed" } else { "failed" },
        "promotion_allowed": false,
        "route_allowed": false,
        "execution_ready": false,
        "rung": "mtp_one_layer_body_with_temporary_kv",
        "owner": "lokai_model_qwen36::mtp_body",
        "architecture": {
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "heads": HEADS,
            "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "rope_dim": ROPE_DIM,
            "rope_theta": ROPE_THETA,
            "local_position": local_position,
            "temporary_kv_rows_before": temporary_kv_rows_before,
            "temporary_kv_rows_after": temporary_kv.rows(),
        },
        "no_commit_contract": {
            "temporary_mtp_kv_owned_locally": true,
            "target_kv_mutated": false,
            "accepted_prefix_committed": false,
        },
        "qualification": {
            "cpu_projection_comparison_requested": compare_cpu_projections,
            "all_projection_references_qualified": cpu_references_qualified,
            "resident_cache_hits": resident_cache_hits,
            "projection_count": projections.len(),
        },
        "stages": {
            "pre_fc_hidden": vector_stats(pre_fc_hidden),
            "attention_input": vector_stats(&attention_input),
            "query_normalized_rotary": attention_core.query_receipt,
            "key_normalized_rotary": attention_core.key_receipt,
            "attention_gated_value": vector_stats(&attention_core.output),
            "after_attention": vector_stats(&after_attention),
            "ffn_input": vector_stats(&ffn_input),
            "ffn_mid": vector_stats(&ffn_mid),
            "layer_hidden": vector_stats(&layer_hidden),
            "final_norm": vector_stats(&final_norm),
        },
        "projections": {
            "q": q.receipt,
            "k": k.receipt,
            "v": v.receipt,
            "o": o.receipt,
            "gate": gate.receipt,
            "up": up.receipt,
            "down": down.receipt,
        },
        "timing_us": {
            "attention_core_host_validation": attention_core_us,
            "activation_host_validation": activation_us,
            "total": elapsed_us(started),
        },
        "torch_used": false,
        "python_used": false,
        "monolith_callback": false,
        "remaining_boundary": "shared_q4_output_projection_and_multi_token_controller",
    });
    Ok(Qwen35MtpBodyExecution {
        final_norm,
        receipt,
    })
}

/// Execute the MTP prompt pass with row-batched resident projections while
/// retaining exact causal attention and KV append order. The temporary cache
/// is published only after every downstream projection succeeds.
pub fn execute_qwen35_mtp_prompt_body_for_validation(
    sidecar: &Qwen35MtpSidecar,
    pre_fc_hidden_rows: &[Vec<f32>],
    first_position: usize,
    config: &Qwen35MtpPreFcConfig,
    temporary_kv: &mut Qwen35MtpTemporaryKv,
) -> Result<Qwen35MtpPromptBodyExecution, String> {
    execute_qwen35_mtp_prompt_body_internal(
        sidecar,
        pre_fc_hidden_rows,
        first_position,
        config,
        temporary_kv,
        None,
        false,
        false,
    )
}

pub fn execute_qwen35_mtp_prompt_body_device_ffn_for_validation(
    sidecar: &Qwen35MtpSidecar,
    pre_fc_hidden_rows: &[Vec<f32>],
    first_position: usize,
    config: &Qwen35MtpPreFcConfig,
    temporary_kv: &mut Qwen35MtpTemporaryKv,
    device_context: &Qwen35MtpDeviceFfnContext,
    compare_host_reference: bool,
    device_attention: bool,
) -> Result<Qwen35MtpPromptBodyExecution, String> {
    execute_qwen35_mtp_prompt_body_internal(
        sidecar,
        pre_fc_hidden_rows,
        first_position,
        config,
        temporary_kv,
        Some(device_context),
        compare_host_reference,
        device_attention,
    )
}

/// Execute a complete prompt or recurrence MTP layer under one device
/// lifecycle. The split device path remains the qualification oracle.
#[allow(clippy::too_many_arguments)]
pub fn execute_qwen35_mtp_prompt_body_fused_device_for_validation(
    sidecar: &Qwen35MtpSidecar,
    selected_token_ids: &[u32],
    input_embedding_rows: &[Vec<f32>],
    target_hidden_rows: &[Vec<f32>],
    first_position: usize,
    config: &Qwen35MtpPreFcConfig,
    temporary_kv: &mut Qwen35MtpTemporaryKv,
    device_context: &Qwen35MtpDeviceFfnContext,
    compare_split_reference: bool,
) -> Result<Qwen35MtpPromptBodyExecution, String> {
    let rows = selected_token_ids.len();
    let prior_rows = temporary_kv.rows();
    if rows == 0
        || rows > 256
        || prior_rows.saturating_add(rows) > 256
        || input_embedding_rows.len() != rows
        || target_hidden_rows.len() != rows
        || input_embedding_rows
            .iter()
            .any(|values| values.len() != HIDDEN)
        || target_hidden_rows
            .iter()
            .any(|values| values.len() != HIDDEN)
    {
        return Err(format!(
            "qwen35_mtp_fused_prompt_body_contract:rows={rows}:first={first_position}:prior={}",
            temporary_kv.rows()
        ));
    }
    temporary_kv.validate_next_position(first_position)?;
    let started = Instant::now();
    let input_embedding = input_embedding_rows
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let target_hidden = target_hidden_rows
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let prefc_embedding_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.pre_fc_norm_embedding.weight")?;
    let prefc_hidden_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.pre_fc_norm_hidden.weight")?;
    let input_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.input_layernorm.weight")?;
    let post_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.post_attention_layernorm.weight")?;
    let final_norm_weight = sidecar.read_bf16_values_for_validation("mtp.norm.weight")?;
    let q_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.self_attn.q_norm.weight")?;
    let k_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.self_attn.k_norm.weight")?;
    let (rotary_cos, rotary_sin) = prompt_rotary_coefficients(rows, first_position)?;
    let workspace = device_context
        .prompt_workspace
        .as_ref()
        .ok_or_else(|| "qwen35_mtp_fused_prompt_workspace_missing".to_string())?;
    let mut workspace = workspace
        .lock()
        .map_err(|_| "qwen35_mtp_fused_prompt_workspace_lock_failed".to_string())?;
    let device = execute_resident_bf16_prompt_body_device(
        &Qwen36Bf16PromptBodyDeviceRequest {
            pre_fc: projection_request(sidecar, "mtp.fc.weight", rows, HIDDEN * 2, HIDDEN, config)?,
            q: projection_request(
                sidecar,
                "mtp.layers.0.self_attn.q_proj.weight",
                rows,
                HIDDEN,
                QUERY_GATE_DIM,
                config,
            )?,
            k: projection_request(
                sidecar,
                "mtp.layers.0.self_attn.k_proj.weight",
                rows,
                HIDDEN,
                KV_DIM,
                config,
            )?,
            v: projection_request(
                sidecar,
                "mtp.layers.0.self_attn.v_proj.weight",
                rows,
                HIDDEN,
                KV_DIM,
                config,
            )?,
            o: projection_request(
                sidecar,
                "mtp.layers.0.self_attn.o_proj.weight",
                rows,
                VALUE_DIM,
                HIDDEN,
                config,
            )?,
            gate: projection_request(
                sidecar,
                "mtp.layers.0.mlp.gate_proj.weight",
                rows,
                HIDDEN,
                INTERMEDIATE,
                config,
            )?,
            up: projection_request(
                sidecar,
                "mtp.layers.0.mlp.up_proj.weight",
                rows,
                HIDDEN,
                INTERMEDIATE,
                config,
            )?,
            down: projection_request(
                sidecar,
                "mtp.layers.0.mlp.down_proj.weight",
                rows,
                INTERMEDIATE,
                HIDDEN,
                config,
            )?,
            input_norm_function_handle: device_context.input_norm_function_handle,
            prefc_norm_concat_function_handle: device_context.prefc_norm_concat_function_handle,
            append_function_handle: device_context.attention_append_function_handle,
            attention_function_handle: device_context.attention_function_handle,
            residual_norm_bf16_function_handle: device_context.residual_norm_bf16_function_handle,
            activation_function_handle: device_context.activation_function_handle,
            residual_norm_f32_function_handle: device_context.residual_norm_f32_function_handle,
            stream_address: device_context.stream_address(),
            prior_rows,
            heads: HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            rope_dim: ROPE_DIM,
            intermediate_size: INTERMEDIATE,
            epsilon_bits: config.rms_epsilon.to_bits(),
        },
        &mut workspace,
        &input_embedding,
        &target_hidden,
        &temporary_kv.key_rows,
        &temporary_kv.value_rows,
        &prefc_embedding_norm_weight,
        &prefc_hidden_norm_weight,
        &input_norm_weight,
        &post_norm_weight,
        &final_norm_weight,
        &q_norm_weight,
        &k_norm_weight,
        &rotary_cos,
        &rotary_sin,
    )?;
    drop(workspace);

    let comparison = if compare_split_reference {
        let reference_pre_fc = execute_qwen35_mtp_prefc_batch(
            sidecar,
            selected_token_ids,
            input_embedding_rows,
            target_hidden_rows,
            config,
        )?;
        let reference_pre_fc_rows = reference_pre_fc
            .output
            .chunks_exact(HIDDEN)
            .map(|row| row.to_vec())
            .collect::<Vec<_>>();
        let mut reference_kv = temporary_kv.clone();
        let reference = execute_qwen35_mtp_prompt_body_internal(
            sidecar,
            &reference_pre_fc_rows,
            first_position,
            config,
            &mut reference_kv,
            Some(device_context),
            false,
            prior_rows == 0,
        )?;
        let reference_final = reference
            .final_norm_rows
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let reference_kv_offset = prior_rows.saturating_mul(KV_DIM);
        let reference_keys = reference_kv
            .key_rows
            .get(reference_kv_offset..)
            .ok_or_else(|| "qwen35_mtp_reference_key_tail_missing".to_string())?;
        let reference_values = reference_kv
            .value_rows
            .get(reference_kv_offset..)
            .ok_or_else(|| "qwen35_mtp_reference_value_tail_missing".to_string())?;
        let final_mismatches = bitwise_mismatch_count(&device.final_norm, &reference_final)?;
        let key_mismatches = bitwise_mismatch_count(&device.current_keys, reference_keys)?;
        let value_mismatches = bitwise_mismatch_count(&device.current_values, reference_values)?;
        json!({
            "requested": true,
            "bitwise_exact": final_mismatches == 0 && key_mismatches == 0 && value_mismatches == 0,
            "final_norm_mismatches": final_mismatches,
            "key_mismatches": key_mismatches,
            "value_mismatches": value_mismatches,
            "final_norm_values": device.final_norm.len(),
            "key_values": device.current_keys.len(),
            "value_values": device.current_values.len(),
            "reference_attention": if prior_rows == 0 { "split_device" } else { "host_exact_with_prior_kv" },
            "reference_pre_fc_receipt": reference_pre_fc.receipt,
            "reference_receipt": reference.receipt,
        })
    } else {
        json!({
            "requested": false,
            "qualified_by_prior_exact_canary": true,
        })
    };
    let comparison_ok = comparison
        .get("bitwise_exact")
        .and_then(Value::as_bool)
        .unwrap_or(!compare_split_reference);
    let mut staged_kv = temporary_kv.clone();
    for row in 0..rows {
        staged_kv.append(
            first_position + row,
            &device.current_keys[row * KV_DIM..(row + 1) * KV_DIM],
            &device.current_values[row * KV_DIM..(row + 1) * KV_DIM],
        )?;
    }
    let final_norm_rows = device
        .final_norm
        .chunks_exact(HIDDEN)
        .map(|row| row.to_vec())
        .collect::<Vec<_>>();
    let finite = device.final_norm.iter().all(|value| value.is_finite());
    let expected_kv_rows = prior_rows.saturating_add(rows);
    let ok = comparison_ok
        && finite
        && final_norm_rows.len() == rows
        && staged_kv.rows() == expected_kv_rows;
    *temporary_kv = staged_kv;
    Ok(Qwen35MtpPromptBodyExecution {
        final_norm_rows,
        receipt: json!({
            "schema_version": "lokai.qwen35.mtp_prompt_chain_fused_device_validation.v1",
            "ok": ok,
            "status": if ok { "passed_fail_closed" } else { "failed" },
            "promotion_allowed": false,
            "route_allowed": false,
            "execution_ready": false,
            "owner": "lokai_model_qwen36::mtp_body",
            "rows": rows,
            "first_position": first_position,
            "temporary_kv_rows_before": prior_rows,
            "temporary_kv_rows_after": temporary_kv.rows(),
            "projection_launches": 8,
            "device": device.receipt,
            "split_reference_comparison": comparison,
            "outputs_finite": finite,
            "timing_us": { "execution_without_receipt": elapsed_us(started) },
            "torch_used": false,
            "python_used": false,
            "monolith_callback": false,
            "remaining_boundary": "adaptive_draft_cap_and_end_to_end_speed_quality_gate",
        }),
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_qwen35_mtp_prompt_body_internal(
    sidecar: &Qwen35MtpSidecar,
    pre_fc_hidden_rows: &[Vec<f32>],
    first_position: usize,
    config: &Qwen35MtpPreFcConfig,
    temporary_kv: &mut Qwen35MtpTemporaryKv,
    device_context: Option<&Qwen35MtpDeviceFfnContext>,
    compare_host_reference: bool,
    device_attention: bool,
) -> Result<Qwen35MtpPromptBodyExecution, String> {
    let rows = pre_fc_hidden_rows.len();
    if rows == 0
        || rows > 4096
        || pre_fc_hidden_rows
            .iter()
            .any(|values| values.len() != HIDDEN)
    {
        return Err(format!("qwen35_mtp_prompt_body_shape:rows={rows}"));
    }
    temporary_kv.validate_next_position(first_position)?;
    let temporary_kv_rows_before = temporary_kv.rows();
    let started = Instant::now();
    let input_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.input_layernorm.weight")?;
    let post_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.post_attention_layernorm.weight")?;
    let q_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.self_attn.q_norm.weight")?;
    let k_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.layers.0.self_attn.k_norm.weight")?;
    let final_norm_weight = sidecar.read_bf16_values_for_validation("mtp.norm.weight")?;
    let pre_fc_hidden = pre_fc_hidden_rows
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect::<Vec<_>>();
    let attention_input = rms_norm_rows(
        &pre_fc_hidden,
        rows,
        HIDDEN,
        &input_norm_weight,
        config.rms_epsilon,
    )?;
    let attention = match (device_context, device_attention) {
        (Some(context), true) => execute_device_prompt_attention(
            sidecar,
            &attention_input,
            rows,
            first_position,
            &q_norm_weight,
            &k_norm_weight,
            config,
            temporary_kv,
            context,
            compare_host_reference,
        )?,
        _ => execute_host_prompt_attention(
            sidecar,
            &attention_input,
            rows,
            first_position,
            &q_norm_weight,
            &k_norm_weight,
            config,
            temporary_kv,
        )?,
    };
    let mut staged_kv = temporary_kv.clone();
    for row in 0..rows {
        let position = first_position
            .checked_add(row)
            .ok_or_else(|| "qwen35_mtp_prompt_body_position_overflow".to_string())?;
        staged_kv.append(
            position,
            &attention.current_keys[row * KV_DIM..(row + 1) * KV_DIM],
            &attention.current_values[row * KV_DIM..(row + 1) * KV_DIM],
        )?;
    }
    let after_attention = add_exact(&pre_fc_hidden, &attention.output, "prompt_after_attention")?;
    let ffn_input = rms_norm_rows(
        &after_attention,
        rows,
        HIDDEN,
        &post_norm_weight,
        config.rms_epsilon,
    )?;
    let ffn = match device_context {
        Some(context) => execute_device_prompt_ffn(
            sidecar,
            &ffn_input,
            rows,
            config,
            context,
            compare_host_reference,
        )?,
        None => execute_host_prompt_ffn(sidecar, &ffn_input, rows, config)?,
    };
    let layer_hidden = add_exact(&after_attention, &ffn.output, "prompt_layer_hidden")?;
    let final_norm = rms_norm_rows(
        &layer_hidden,
        rows,
        HIDDEN,
        &final_norm_weight,
        config.rms_epsilon,
    )?;
    let final_norm_rows = final_norm
        .chunks_exact(HIDDEN)
        .map(|row| row.to_vec())
        .collect::<Vec<_>>();
    if final_norm_rows.len() != rows {
        return Err(format!(
            "qwen35_mtp_prompt_body_output_rows:{}!={rows}",
            final_norm_rows.len()
        ));
    }
    *temporary_kv = staged_kv;

    let resident_cache_hits = attention.resident_cache_hits + ffn.resident_cache_hits;
    let ok = attention.reference_qualified
        && ffn.reference_qualified
        && final_norm.iter().all(|value| value.is_finite())
        && temporary_kv.rows() == temporary_kv_rows_before.saturating_add(rows);
    let execution_without_receipt_us = elapsed_us(started);
    Ok(Qwen35MtpPromptBodyExecution {
        final_norm_rows,
        receipt: json!({
            "schema_version": "lokai.qwen35.mtp_prompt_body_validation.v1",
            "ok": ok,
            "status": if ok { "passed_fail_closed" } else { "failed" },
            "promotion_allowed": false,
            "route_allowed": false,
            "execution_ready": false,
            "owner": "lokai_model_qwen36::mtp_body",
            "rows": rows,
            "first_position": first_position,
            "temporary_kv_rows_before": temporary_kv_rows_before,
            "temporary_kv_rows_after": temporary_kv.rows(),
            "projection_launches": 7,
            "resident_cache_hits": resident_cache_hits,
            "attention_rows": attention.row_receipts,
            "stage_value_counts": {
                "pre_fc_hidden": pre_fc_hidden.len(),
                "attention_input": attention_input.len(),
                "attention_output": attention.core_values,
                "after_attention": after_attention.len(),
                "ffn_input": ffn_input.len(),
                "ffn_mid": rows.saturating_mul(INTERMEDIATE),
                "layer_hidden": layer_hidden.len(),
                "final_norm": final_norm.len(),
            },
            "projections": {
                "attention": attention.receipt,
                "ffn": ffn.receipt,
            },
            "timing_us": {
                "attention_core_host_validation": attention.attention_host_us,
                "activation_host_validation": ffn.activation_host_us,
                "execution_without_receipt": execution_without_receipt_us,
            },
            "torch_used": false,
            "python_used": false,
            "monolith_callback": false,
            "remaining_boundary": if device_context.is_some() {
                "device_resident_prompt_attention_and_final_norm_lifecycle"
            } else {
                "device_resident_prompt_attention_and_pointwise_lifecycle"
            },
        }),
    })
}

struct PromptAttentionProjectionExecution {
    output: Vec<f32>,
    current_keys: Vec<f32>,
    current_values: Vec<f32>,
    row_receipts: Vec<Value>,
    receipt: Value,
    resident_cache_hits: usize,
    reference_qualified: bool,
    attention_host_us: u64,
    core_values: usize,
}

#[allow(clippy::too_many_arguments)]
fn execute_host_prompt_attention(
    sidecar: &Qwen35MtpSidecar,
    attention_input: &[f32],
    rows: usize,
    first_position: usize,
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    config: &Qwen35MtpPreFcConfig,
    temporary_kv: &Qwen35MtpTemporaryKv,
) -> Result<PromptAttentionProjectionExecution, String> {
    let q = project_rows(
        sidecar,
        "mtp.layers.0.self_attn.q_proj.weight",
        attention_input,
        rows,
        HIDDEN,
        QUERY_GATE_DIM,
        config,
        false,
    )?;
    let k = project_rows(
        sidecar,
        "mtp.layers.0.self_attn.k_proj.weight",
        attention_input,
        rows,
        HIDDEN,
        KV_DIM,
        config,
        false,
    )?;
    let v = project_rows(
        sidecar,
        "mtp.layers.0.self_attn.v_proj.weight",
        attention_input,
        rows,
        HIDDEN,
        KV_DIM,
        config,
        false,
    )?;
    let attention_started = Instant::now();
    let attention = gated_prompt_attention_with_temporary_kv(
        &q.output,
        &k.output,
        &v.output,
        rows,
        q_norm_weight,
        k_norm_weight,
        config.rms_epsilon,
        first_position,
        temporary_kv,
    )?;
    let attention_host_us = elapsed_us(attention_started);
    let o = project_rows(
        sidecar,
        "mtp.layers.0.self_attn.o_proj.weight",
        &attention.output,
        rows,
        VALUE_DIM,
        HIDDEN,
        config,
        false,
    )?;
    let resident_cache_hits = [&q, &k, &v, &o]
        .into_iter()
        .filter(|item| item.cache_hit)
        .count();
    let reference_qualified = [&q, &k, &v, &o]
        .into_iter()
        .all(|item| item.reference_qualified);
    Ok(PromptAttentionProjectionExecution {
        output: o.output,
        current_keys: attention.current_keys,
        current_values: attention.current_values,
        row_receipts: attention.row_receipts,
        receipt: json!({
            "mode": "host_materialized_attention_projection_sequence",
            "q": q.receipt,
            "k": k.receipt,
            "v": v.receipt,
            "o": o.receipt,
            "attention_host_us": attention_host_us,
        }),
        resident_cache_hits,
        reference_qualified,
        attention_host_us,
        core_values: rows.saturating_mul(VALUE_DIM),
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_device_prompt_attention(
    sidecar: &Qwen35MtpSidecar,
    attention_input: &[f32],
    rows: usize,
    first_position: usize,
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    config: &Qwen35MtpPreFcConfig,
    temporary_kv: &Qwen35MtpTemporaryKv,
    context: &Qwen35MtpDeviceFfnContext,
    compare_host_reference: bool,
) -> Result<PromptAttentionProjectionExecution, String> {
    if first_position != 0 || temporary_kv.rows() != 0 || rows > 256 {
        return Err(format!(
            "qwen35_mtp_device_attention_requires_fresh_prompt:first={first_position}:prior={}:rows={rows}",
            temporary_kv.rows()
        ));
    }
    let (rotary_cos, rotary_sin) = prompt_rotary_coefficients(rows, first_position)?;
    let device = execute_resident_bf16_attention_device(
        &Qwen36Bf16AttentionDeviceRequest {
            q: projection_request(
                sidecar,
                "mtp.layers.0.self_attn.q_proj.weight",
                rows,
                HIDDEN,
                QUERY_GATE_DIM,
                config,
            )?,
            k: projection_request(
                sidecar,
                "mtp.layers.0.self_attn.k_proj.weight",
                rows,
                HIDDEN,
                KV_DIM,
                config,
            )?,
            v: projection_request(
                sidecar,
                "mtp.layers.0.self_attn.v_proj.weight",
                rows,
                HIDDEN,
                KV_DIM,
                config,
            )?,
            o: projection_request(
                sidecar,
                "mtp.layers.0.self_attn.o_proj.weight",
                rows,
                VALUE_DIM,
                HIDDEN,
                config,
            )?,
            append_function_handle: context.attention_append_function_handle,
            attention_function_handle: context.attention_function_handle,
            stream_address: context.stream_address(),
            heads: HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            rope_dim: ROPE_DIM,
            epsilon_bits: config.rms_epsilon.to_bits(),
        },
        attention_input,
        q_norm_weight,
        k_norm_weight,
        &rotary_cos,
        &rotary_sin,
    )?;
    let resident_cache_hits = device
        .receipt
        .pointer("/residency/cache_hits")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let (comparison, host_reference) = if compare_host_reference {
        let host = execute_host_prompt_attention(
            sidecar,
            attention_input,
            rows,
            first_position,
            q_norm_weight,
            k_norm_weight,
            config,
            temporary_kv,
        )?;
        let output = compare_projection_bits(&device.output, &host.output)?;
        let keys = compare_projection_bits(&device.current_keys, &host.current_keys)?;
        let values = compare_projection_bits(&device.current_values, &host.current_values)?;
        let qualified = [&output, &keys, &values]
            .into_iter()
            .all(|value| value.get("qualified").and_then(Value::as_bool) == Some(true));
        (
            json!({
                "qualified": qualified,
                "output": output,
                "current_keys": keys,
                "current_values": values,
            }),
            Some(host.receipt),
        )
    } else {
        (
            json!({
                "qualified": true,
                "mode": "separate_exact_qualification_required_before_speed_claim",
            }),
            None,
        )
    };
    let reference_qualified = comparison
        .get("qualified")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let row_receipts = (0..rows)
        .map(|row| {
            json!({
                "row": row,
                "position": first_position + row,
                "temporary_kv_rows_after": row + 1,
                "device_authoritative": true,
            })
        })
        .collect::<Vec<_>>();
    Ok(PromptAttentionProjectionExecution {
        output: device.output,
        current_keys: device.current_keys,
        current_values: device.current_values,
        row_receipts,
        receipt: json!({
            "mode": "single_stream_device_authoritative_attention",
            "device": device.receipt,
            "comparison": comparison,
            "host_reference": host_reference,
        }),
        resident_cache_hits,
        reference_qualified,
        attention_host_us: 0,
        core_values: rows.saturating_mul(VALUE_DIM),
    })
}

fn prompt_rotary_coefficients(
    rows: usize,
    first_position: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let half = ROPE_DIM / 2;
    let mut cosine = Vec::with_capacity(rows.saturating_mul(half));
    let mut sine = Vec::with_capacity(rows.saturating_mul(half));
    for row in 0..rows {
        let position = first_position
            .checked_add(row)
            .ok_or_else(|| "qwen35_mtp_rotary_position_overflow".to_string())?;
        for index in 0..half {
            let inverse_frequency = 1.0 / ROPE_THETA.powf((2 * index) as f32 / ROPE_DIM as f32);
            let angle = position as f32 * inverse_frequency;
            let (sin_value, cos_value) = angle.sin_cos();
            cosine.push(cos_value);
            sine.push(sin_value);
        }
    }
    Ok((cosine, sine))
}

struct PromptFfnExecution {
    output: Vec<f32>,
    receipt: Value,
    resident_cache_hits: usize,
    reference_qualified: bool,
    activation_host_us: u64,
}

fn execute_host_prompt_ffn(
    sidecar: &Qwen35MtpSidecar,
    ffn_input: &[f32],
    rows: usize,
    config: &Qwen35MtpPreFcConfig,
) -> Result<PromptFfnExecution, String> {
    let gate = project_rows(
        sidecar,
        "mtp.layers.0.mlp.gate_proj.weight",
        ffn_input,
        rows,
        HIDDEN,
        INTERMEDIATE,
        config,
        false,
    )?;
    let up = project_rows(
        sidecar,
        "mtp.layers.0.mlp.up_proj.weight",
        ffn_input,
        rows,
        HIDDEN,
        INTERMEDIATE,
        config,
        false,
    )?;
    let activation_started = Instant::now();
    let ffn_mid = gate
        .output
        .par_iter()
        .zip(up.output.par_iter())
        .map(|(gate, up)| silu(*gate) * *up)
        .collect::<Vec<_>>();
    require_finite("prompt_ffn_mid", &ffn_mid)?;
    let activation_host_us = elapsed_us(activation_started);
    let down = project_rows(
        sidecar,
        "mtp.layers.0.mlp.down_proj.weight",
        &ffn_mid,
        rows,
        INTERMEDIATE,
        HIDDEN,
        config,
        false,
    )?;
    let resident_cache_hits = [&gate, &up, &down]
        .into_iter()
        .filter(|item| item.cache_hit)
        .count();
    let reference_qualified = [&gate, &up, &down]
        .into_iter()
        .all(|item| item.reference_qualified);
    Ok(PromptFfnExecution {
        output: down.output,
        receipt: json!({
            "mode": "host_materialized_projection_sequence",
            "gate": gate.receipt,
            "up": up.receipt,
            "down": down.receipt,
            "activation_host_us": activation_host_us,
        }),
        resident_cache_hits,
        reference_qualified,
        activation_host_us,
    })
}

fn execute_device_prompt_ffn(
    sidecar: &Qwen35MtpSidecar,
    ffn_input: &[f32],
    rows: usize,
    config: &Qwen35MtpPreFcConfig,
    context: &Qwen35MtpDeviceFfnContext,
    compare_host_reference: bool,
) -> Result<PromptFfnExecution, String> {
    let device = execute_resident_bf16_ffn_device(
        &Qwen36Bf16FfnDeviceRequest {
            gate: projection_request(
                sidecar,
                "mtp.layers.0.mlp.gate_proj.weight",
                rows,
                HIDDEN,
                INTERMEDIATE,
                config,
            )?,
            up: projection_request(
                sidecar,
                "mtp.layers.0.mlp.up_proj.weight",
                rows,
                HIDDEN,
                INTERMEDIATE,
                config,
            )?,
            down: projection_request(
                sidecar,
                "mtp.layers.0.mlp.down_proj.weight",
                rows,
                INTERMEDIATE,
                HIDDEN,
                config,
            )?,
            activation_function_handle: context.activation_function_handle,
            stream_address: context.stream_address(),
        },
        ffn_input,
    )?;
    let resident_cache_hits = device
        .receipt
        .pointer("/residency/cache_hits")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let (comparison, host_reference) = if compare_host_reference {
        let host = execute_host_prompt_ffn(sidecar, ffn_input, rows, config)?;
        let comparison = compare_projection_bits(&device.output, &host.output)?;
        (comparison, Some(host.receipt))
    } else {
        (
            json!({
                "qualified": true,
                "mode": "separate_exact_qualification_required_before_speed_claim",
            }),
            None,
        )
    };
    let reference_qualified = comparison
        .get("qualified")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(PromptFfnExecution {
        output: device.output,
        receipt: json!({
            "mode": "single_stream_device_authoritative_ffn",
            "device": device.receipt,
            "comparison": comparison,
            "host_reference": host_reference,
        }),
        resident_cache_hits,
        reference_qualified,
        activation_host_us: 0,
    })
}

fn projection_request(
    sidecar: &Qwen35MtpSidecar,
    tensor_name: &str,
    rows: usize,
    input_size: usize,
    output_size: usize,
    config: &Qwen35MtpPreFcConfig,
) -> Result<Qwen36Bf16ProjectionRequest, String> {
    let source = sidecar.source(tensor_name)?;
    Ok(Qwen36Bf16ProjectionRequest {
        source_path: source.path.to_string_lossy().into_owned(),
        payload_start: source.source_offset,
        payload_bytes: source.header.payload_bytes,
        tensor_identity: hex_digest(&source.identity_sha256),
        rows,
        input_size,
        output_size,
        explicit_residency: true,
        automatic_residency: false,
        maximum_resident_bytes: config.maximum_resident_bytes,
        reserve_bytes: config.reserve_bytes,
        source_chunk_bytes: config.source_chunk_bytes,
    })
}

/// Preload the complete one-layer MTP projection set during sealed model-lane
/// activation. This admits only the exact sidecar identities used later by
/// the prompt and recurrence body and performs no synthetic model work.
pub fn prewarm_qwen35_mtp_device_weights(
    sidecar: &Qwen35MtpSidecar,
    config: &Qwen35MtpPreFcConfig,
) -> Result<Value, String> {
    let requests = [
        projection_request(sidecar, "mtp.fc.weight", 1, HIDDEN * 2, HIDDEN, config)?,
        projection_request(
            sidecar,
            "mtp.layers.0.self_attn.q_proj.weight",
            1,
            HIDDEN,
            QUERY_GATE_DIM,
            config,
        )?,
        projection_request(
            sidecar,
            "mtp.layers.0.self_attn.k_proj.weight",
            1,
            HIDDEN,
            KV_DIM,
            config,
        )?,
        projection_request(
            sidecar,
            "mtp.layers.0.self_attn.v_proj.weight",
            1,
            HIDDEN,
            KV_DIM,
            config,
        )?,
        projection_request(
            sidecar,
            "mtp.layers.0.self_attn.o_proj.weight",
            1,
            VALUE_DIM,
            HIDDEN,
            config,
        )?,
        projection_request(
            sidecar,
            "mtp.layers.0.mlp.gate_proj.weight",
            1,
            HIDDEN,
            INTERMEDIATE,
            config,
        )?,
        projection_request(
            sidecar,
            "mtp.layers.0.mlp.up_proj.weight",
            1,
            HIDDEN,
            INTERMEDIATE,
            config,
        )?,
        projection_request(
            sidecar,
            "mtp.layers.0.mlp.down_proj.weight",
            1,
            INTERMEDIATE,
            HIDDEN,
            config,
        )?,
    ];
    let mut receipt = prewarm_resident_bf16_projections(&requests)?;
    let gemm_started = Instant::now();
    let mut gemm_receipts = Vec::with_capacity(requests.len());
    for request in &requests {
        let input = vec![0.0f32; request.input_size];
        let execution = execute_resident_bf16_projection(request, &input)?;
        if execution.output.len() != request.output_size
            || execution.output.iter().any(|value| !value.is_finite())
        {
            return Err(format!(
                "qwen35_mtp_activation_gemm_prewarm_invalid:{}x{}",
                request.input_size, request.output_size
            ));
        }
        gemm_receipts.push(execution.receipt);
    }
    receipt["synthetic_gemm_launches"] = json!(requests.len());
    receipt["synthetic_gemm_prewarm_us"] =
        json!(gemm_started.elapsed().as_micros().min(u64::MAX as u128) as u64);
    receipt["synthetic_gemm_receipts"] = json!(gemm_receipts);
    receipt["activation_scope"] = json!("model_lane_before_first_request");
    Ok(receipt)
}

fn compare_projection_bits(candidate: &[f32], reference: &[f32]) -> Result<Value, String> {
    if candidate.len() != reference.len() || candidate.is_empty() {
        return Err(format!(
            "qwen35_mtp_device_ffn_compare_shape:{}!={}",
            candidate.len(),
            reference.len()
        ));
    }
    let mut mismatch_count = 0usize;
    let mut first_mismatch = None;
    let mut maximum_absolute = 0.0f32;
    for (index, (candidate, reference)) in candidate.iter().zip(reference).enumerate() {
        if candidate.to_bits() != reference.to_bits() {
            mismatch_count = mismatch_count.saturating_add(1);
            first_mismatch.get_or_insert(index);
        }
        maximum_absolute = maximum_absolute.max((*candidate - *reference).abs());
    }
    Ok(json!({
        "qualified": mismatch_count == 0,
        "f32_bits_exact": mismatch_count == 0,
        "mismatch_count": mismatch_count,
        "first_mismatch": first_mismatch,
        "maximum_absolute": maximum_absolute,
        "values": candidate.len(),
    }))
}

struct AttentionCoreExecution {
    output: Vec<f32>,
    current_key: Vec<f32>,
    current_value: Vec<f32>,
    query_receipt: Value,
    key_receipt: Value,
}

struct PromptAttentionExecution {
    output: Vec<f32>,
    current_keys: Vec<f32>,
    current_values: Vec<f32>,
    row_receipts: Vec<Value>,
}

#[allow(clippy::too_many_arguments)]
fn gated_prompt_attention_with_temporary_kv(
    projected_q: &[f32],
    projected_k: &[f32],
    projected_v: &[f32],
    rows: usize,
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    epsilon: f32,
    first_position: usize,
    temporary_kv: &Qwen35MtpTemporaryKv,
) -> Result<PromptAttentionExecution, String> {
    if rows == 0
        || projected_q.len() != rows.saturating_mul(QUERY_GATE_DIM)
        || projected_k.len() != rows.saturating_mul(KV_DIM)
        || projected_v.len() != rows.saturating_mul(KV_DIM)
        || q_norm_weight.len() != HEAD_DIM
        || k_norm_weight.len() != HEAD_DIM
    {
        return Err(format!(
            "qwen35_mtp_prompt_attention_shape:rows={rows}:q={}:k={}:v={}:qn={}:kn={}",
            projected_q.len(),
            projected_k.len(),
            projected_v.len(),
            q_norm_weight.len(),
            k_norm_weight.len()
        ));
    }
    temporary_kv.validate_next_position(first_position)?;

    let mut query = vec![0.0f32; rows.saturating_mul(VALUE_DIM)];
    let mut gate = vec![0.0f32; rows.saturating_mul(VALUE_DIM)];
    query
        .par_chunks_mut(VALUE_DIM)
        .zip(gate.par_chunks_mut(VALUE_DIM))
        .zip(projected_q.par_chunks(QUERY_GATE_DIM))
        .for_each(|((query_row, gate_row), source_row)| {
            for head in 0..HEADS {
                let source = head * HEAD_DIM * 2;
                let destination = head * HEAD_DIM;
                query_row[destination..destination + HEAD_DIM]
                    .copy_from_slice(&source_row[source..source + HEAD_DIM]);
                gate_row[destination..destination + HEAD_DIM]
                    .copy_from_slice(&source_row[source + HEAD_DIM..source + 2 * HEAD_DIM]);
            }
        });
    query = rms_norm_rows(
        &query,
        rows.saturating_mul(HEADS),
        HEAD_DIM,
        q_norm_weight,
        epsilon,
    )?;
    let mut key = rms_norm_rows(
        projected_k,
        rows.saturating_mul(KV_HEADS),
        HEAD_DIM,
        k_norm_weight,
        epsilon,
    )?;
    query
        .par_chunks_mut(HEAD_DIM)
        .enumerate()
        .try_for_each(|(head_row, values)| {
            let position = first_position
                .checked_add(head_row / HEADS)
                .ok_or_else(|| "qwen35_mtp_prompt_query_position_overflow".to_string())?;
            apply_rotary(values, position)
        })?;
    key.par_chunks_mut(HEAD_DIM)
        .enumerate()
        .try_for_each(|(head_row, values)| {
            let position = first_position
                .checked_add(head_row / KV_HEADS)
                .ok_or_else(|| "qwen35_mtp_prompt_key_position_overflow".to_string())?;
            apply_rotary(values, position)
        })?;
    require_finite("prompt_query_rotary", &query)?;
    require_finite("prompt_key_rotary", &key)?;

    let repeats = HEADS / KV_HEADS;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let previous_rows = temporary_kv.rows();
    let head_outputs = (0..rows.saturating_mul(HEADS))
        .into_par_iter()
        .map(|row_head| {
            let row = row_head / HEADS;
            let head = row_head % HEADS;
            let kv_head = head / repeats;
            let q_base = row * VALUE_DIM + head * HEAD_DIM;
            let kv_base = kv_head * HEAD_DIM;
            let total_kv_rows = previous_rows.saturating_add(row).saturating_add(1);
            let mut scores = Vec::with_capacity(total_kv_rows);
            for source in 0..total_kv_rows {
                let row_key = if source < previous_rows {
                    let source_base = source * KV_DIM + kv_base;
                    &temporary_kv.key_rows[source_base..source_base + HEAD_DIM]
                } else {
                    let prompt_row = source - previous_rows;
                    let source_base = prompt_row * KV_DIM + kv_base;
                    &key[source_base..source_base + HEAD_DIM]
                };
                let score = query[q_base..q_base + HEAD_DIM]
                    .iter()
                    .zip(row_key)
                    .fold(0.0f32, |sum, (q, k)| sum + *q * *k)
                    * scale;
                if !score.is_finite() {
                    return Err(format!(
                        "qwen35_mtp_prompt_attention_score_nonfinite:row={row}:head={head}:source={source}"
                    ));
                }
                scores.push(score);
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut weights = scores
                .iter()
                .map(|score| (*score - maximum).exp())
                .collect::<Vec<_>>();
            let denominator = weights.iter().copied().sum::<f32>();
            if !denominator.is_finite() || denominator <= 0.0 {
                return Err(format!(
                    "qwen35_mtp_prompt_attention_softmax_invalid:row={row}:head={head}:denominator={denominator}"
                ));
            }
            for weight in &mut weights {
                *weight /= denominator;
            }
            let mut output = vec![0.0f32; HEAD_DIM];
            for dimension in 0..HEAD_DIM {
                let mut attended = 0.0f32;
                for (source, weight) in weights.iter().enumerate() {
                    let value = if source < previous_rows {
                        temporary_kv.value_rows[source * KV_DIM + kv_base + dimension]
                    } else {
                        let prompt_row = source - previous_rows;
                        projected_v[prompt_row * KV_DIM + kv_base + dimension]
                    };
                    attended += *weight * value;
                }
                output[dimension] = attended * sigmoid(gate[q_base + dimension]);
            }
            Ok(output)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let output = head_outputs.into_iter().flatten().collect::<Vec<_>>();
    require_finite("prompt_attention_output", &output)?;
    let row_receipts = (0..rows)
        .map(|row| {
            let position = first_position
                .checked_add(row)
                .ok_or_else(|| "qwen35_mtp_prompt_receipt_position_overflow".to_string())?;
            Ok(json!({
                "row": row,
                "position": position,
                "temporary_kv_rows_after": previous_rows.saturating_add(row).saturating_add(1),
                "query": {
                    "trace_mode": "compact_parallel_rows_heads",
                    "query_values": VALUE_DIM,
                    "kv_rows": previous_rows.saturating_add(row).saturating_add(1),
                    "position": position,
                    "rope_dim": ROPE_DIM,
                    "parallel_heads": HEADS,
                },
                "key": { "trace_mode": "compact", "key_values": KV_DIM },
            }))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(PromptAttentionExecution {
        output,
        current_keys: key,
        current_values: projected_v.to_vec(),
        row_receipts,
    })
}

#[allow(clippy::too_many_arguments)]
fn gated_attention_with_temporary_kv(
    projected_q: &[f32],
    projected_k: &[f32],
    projected_v: &[f32],
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    epsilon: f32,
    position: usize,
    temporary_kv: &Qwen35MtpTemporaryKv,
    emit_detailed_trace: bool,
) -> Result<AttentionCoreExecution, String> {
    if projected_q.len() != QUERY_GATE_DIM
        || projected_k.len() != KV_DIM
        || projected_v.len() != KV_DIM
        || q_norm_weight.len() != HEAD_DIM
        || k_norm_weight.len() != HEAD_DIM
    {
        return Err(format!(
            "qwen35_mtp_attention_shape:q={}:k={}:v={}:qn={}:kn={}",
            projected_q.len(),
            projected_k.len(),
            projected_v.len(),
            q_norm_weight.len(),
            k_norm_weight.len()
        ));
    }
    temporary_kv.validate_next_position(position)?;
    let mut query = vec![0.0f32; VALUE_DIM];
    let mut gate = vec![0.0f32; VALUE_DIM];
    for head in 0..HEADS {
        let source = head * HEAD_DIM * 2;
        let destination = head * HEAD_DIM;
        query[destination..destination + HEAD_DIM]
            .copy_from_slice(&projected_q[source..source + HEAD_DIM]);
        gate[destination..destination + HEAD_DIM]
            .copy_from_slice(&projected_q[source + HEAD_DIM..source + 2 * HEAD_DIM]);
    }
    query = rms_norm_rows(&query, HEADS, HEAD_DIM, q_norm_weight, epsilon)?;
    let mut key = rms_norm_rows(projected_k, KV_HEADS, HEAD_DIM, k_norm_weight, epsilon)?;
    for head in 0..HEADS {
        apply_rotary(&mut query[head * HEAD_DIM..(head + 1) * HEAD_DIM], position)?;
    }
    for head in 0..KV_HEADS {
        apply_rotary(&mut key[head * HEAD_DIM..(head + 1) * HEAD_DIM], position)?;
    }
    require_finite("query_rotary", &query)?;
    require_finite("key_rotary", &key)?;

    let repeats = HEADS / KV_HEADS;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    if !emit_detailed_trace {
        let head_outputs = (0..HEADS)
            .into_par_iter()
            .map(|head| {
                let kv_head = head / repeats;
                let q_base = head * HEAD_DIM;
                let kv_base = kv_head * HEAD_DIM;
                let kv_rows_before = temporary_kv.rows();
                let total_kv_rows = kv_rows_before.saturating_add(1);
                let mut scores = Vec::with_capacity(total_kv_rows);
                for row in 0..total_kv_rows {
                    let row_key = if row == kv_rows_before {
                        &key[kv_base..kv_base + HEAD_DIM]
                    } else {
                        let row_base = row * KV_DIM + kv_base;
                        &temporary_kv.key_rows[row_base..row_base + HEAD_DIM]
                    };
                    let score = query[q_base..q_base + HEAD_DIM]
                        .iter()
                        .zip(row_key)
                        .fold(0.0f32, |sum, (q, k)| sum + *q * *k)
                        * scale;
                    if !score.is_finite() {
                        return Err(format!(
                            "qwen35_mtp_attention_score_nonfinite:head={head}:row={row}"
                        ));
                    }
                    scores.push(score);
                }
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut weights = scores
                    .iter()
                    .map(|score| (*score - maximum).exp())
                    .collect::<Vec<_>>();
                let denominator = weights.iter().copied().sum::<f32>();
                if !denominator.is_finite() || denominator <= 0.0 {
                    return Err(format!(
                        "qwen35_mtp_attention_softmax_invalid:head={head}:denominator={denominator}"
                    ));
                }
                for weight in &mut weights {
                    *weight /= denominator;
                }
                let mut output = vec![0.0f32; HEAD_DIM];
                for dimension in 0..HEAD_DIM {
                    let mut attended = 0.0f32;
                    for (row, weight) in weights.iter().enumerate() {
                        let value = if row == kv_rows_before {
                            projected_v[kv_base + dimension]
                        } else {
                            temporary_kv.value_rows[row * KV_DIM + kv_base + dimension]
                        };
                        attended += *weight * value;
                    }
                    output[dimension] = attended * sigmoid(gate[q_base + dimension]);
                }
                Ok(output)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let output = head_outputs.into_iter().flatten().collect::<Vec<_>>();
        require_finite("attention_output", &output)?;
        return Ok(AttentionCoreExecution {
            output,
            current_key: key,
            current_value: projected_v.to_vec(),
            query_receipt: json!({
                "trace_mode": "compact_parallel_heads",
                "query_values": query.len(),
                "kv_rows": temporary_kv.rows().saturating_add(1),
                "position": position,
                "rope_dim": ROPE_DIM,
                "parallel_heads": HEADS,
            }),
            key_receipt: json!({ "trace_mode": "compact", "key_values": KV_DIM }),
        });
    }
    let mut output = vec![0.0f32; VALUE_DIM];
    let kv_rows_before = temporary_kv.rows();
    let total_kv_rows = kv_rows_before.saturating_add(1);
    let mut all_scores =
        emit_detailed_trace.then(|| Vec::with_capacity(HEADS.saturating_mul(total_kv_rows)));
    let mut all_weights =
        emit_detailed_trace.then(|| Vec::with_capacity(HEADS.saturating_mul(total_kv_rows)));
    for head in 0..HEADS {
        let kv_head = head / repeats;
        let q_base = head * HEAD_DIM;
        let kv_base = kv_head * HEAD_DIM;
        let mut scores = Vec::with_capacity(total_kv_rows);
        for row in 0..total_kv_rows {
            let row_key = if row == kv_rows_before {
                &key[kv_base..kv_base + HEAD_DIM]
            } else {
                let row_base = row * KV_DIM + kv_base;
                &temporary_kv.key_rows[row_base..row_base + HEAD_DIM]
            };
            let score = query[q_base..q_base + HEAD_DIM]
                .iter()
                .zip(row_key)
                .fold(0.0f32, |sum, (q, k)| sum + *q * *k)
                * scale;
            if !score.is_finite() {
                return Err(format!(
                    "qwen35_mtp_attention_score_nonfinite:head={head}:row={row}"
                ));
            }
            scores.push(score);
        }
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = scores
            .iter()
            .map(|score| (*score - maximum).exp())
            .collect::<Vec<_>>();
        let denominator = weights.iter().copied().sum::<f32>();
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(format!(
                "qwen35_mtp_attention_softmax_invalid:head={head}:denominator={denominator}"
            ));
        }
        for weight in &mut weights {
            *weight /= denominator;
        }
        for dimension in 0..HEAD_DIM {
            let index = q_base + dimension;
            let mut attended = 0.0f32;
            for (row, weight) in weights.iter().enumerate() {
                let value = if row == kv_rows_before {
                    projected_v[kv_base + dimension]
                } else {
                    temporary_kv.value_rows[row * KV_DIM + kv_base + dimension]
                };
                attended += *weight * value;
            }
            output[index] = attended * sigmoid(gate[index]);
        }
        if let Some(all_scores) = &mut all_scores {
            all_scores.extend_from_slice(&scores);
        }
        if let Some(all_weights) = &mut all_weights {
            all_weights.extend_from_slice(&weights);
        }
    }
    require_finite("attention_output", &output)?;
    Ok(AttentionCoreExecution {
        output,
        current_key: key.clone(),
        current_value: projected_v.to_vec(),
        query_receipt: if emit_detailed_trace {
            json!({
                "values": vector_stats(&query),
                "scores": vector_stats(all_scores.as_deref().unwrap_or_default()),
                "softmax_weights": vector_stats(all_weights.as_deref().unwrap_or_default()),
                "kv_rows": total_kv_rows,
                "position": position,
                "rope_dim": ROPE_DIM,
            })
        } else {
            json!({
                "trace_mode": "compact",
                "query_values": query.len(),
                "kv_rows": total_kv_rows,
                "position": position,
                "rope_dim": ROPE_DIM,
            })
        },
        key_receipt: if emit_detailed_trace {
            vector_stats(&key)
        } else {
            json!({ "trace_mode": "compact", "key_values": key.len() })
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn project(
    sidecar: &Qwen35MtpSidecar,
    tensor_name: &str,
    input: &[f32],
    input_size: usize,
    output_size: usize,
    config: &Qwen35MtpPreFcConfig,
    compare_cpu: bool,
) -> Result<ProjectionExecution, String> {
    project_rows(
        sidecar,
        tensor_name,
        input,
        1,
        input_size,
        output_size,
        config,
        compare_cpu,
    )
}

#[allow(clippy::too_many_arguments)]
fn project_rows(
    sidecar: &Qwen35MtpSidecar,
    tensor_name: &str,
    input: &[f32],
    rows: usize,
    input_size: usize,
    output_size: usize,
    config: &Qwen35MtpPreFcConfig,
    compare_cpu: bool,
) -> Result<ProjectionExecution, String> {
    let expected_input = rows
        .checked_mul(input_size)
        .ok_or_else(|| format!("qwen35_mtp_projection_input_overflow:{tensor_name}"))?;
    if rows == 0 || input.len() != expected_input {
        return Err(format!(
            "qwen35_mtp_projection_input:{tensor_name}:{}!={expected_input}:rows={rows}",
            input.len()
        ));
    }
    if compare_cpu && rows != 1 {
        return Err(format!(
            "qwen35_mtp_projection_batch_cpu_reference_unsupported:{tensor_name}:rows={rows}"
        ));
    }
    let source = sidecar.source(tensor_name)?;
    let projection = execute_resident_bf16_projection(
        &Qwen36Bf16ProjectionRequest {
            source_path: source.path.to_string_lossy().into_owned(),
            payload_start: source.source_offset,
            payload_bytes: source.header.payload_bytes,
            tensor_identity: hex_digest(&source.identity_sha256),
            rows,
            input_size,
            output_size,
            explicit_residency: true,
            automatic_residency: false,
            maximum_resident_bytes: config.maximum_resident_bytes,
            reserve_bytes: config.reserve_bytes,
            source_chunk_bytes: config.source_chunk_bytes,
        },
        input,
    )?;
    let cache_hit = projection
        .receipt
        .pointer("/residency/cache_hit")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let comparison = if compare_cpu {
        let started = Instant::now();
        let reference = cpu_reference_projection(source, input, input_size, output_size)?;
        let mut value = compare_projection(&projection.output, &reference)?;
        value["cpu_reference_us"] = json!(elapsed_us(started));
        value
    } else {
        json!({
            "qualified": true,
            "mode": "primitive_already_qualified_warm_repeat",
        })
    };
    let reference_qualified = comparison
        .get("qualified")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(ProjectionExecution {
        output: projection.output,
        receipt: json!({
            "tensor_name": tensor_name,
            "rows": rows,
            "projection": projection.receipt,
            "comparison": comparison,
        }),
        reference_qualified,
        cache_hit,
    })
}

fn cpu_reference_projection(
    source: &MlfTensorCoordinate,
    input: &[f32],
    input_size: usize,
    output_size: usize,
) -> Result<Vec<f32>, String> {
    let expected_bytes = output_size
        .checked_mul(input_size)
        .and_then(|values| values.checked_mul(2))
        .ok_or_else(|| "qwen35_mtp_body_reference_bytes_overflow".to_string())?;
    if source.header.payload_bytes != expected_bytes as u64 {
        return Err(format!(
            "qwen35_mtp_body_reference_payload:{}!={expected_bytes}",
            source.header.payload_bytes
        ));
    }
    let mut bytes = vec![0u8; expected_bytes];
    let mut file = File::open(&source.path)
        .map_err(|error| format!("qwen35_mtp_body_reference_open:{error}"))?;
    file.seek(SeekFrom::Start(source.source_offset))
        .map_err(|error| format!("qwen35_mtp_body_reference_seek:{error}"))?;
    file.read_exact(&mut bytes)
        .map_err(|error| format!("qwen35_mtp_body_reference_read:{error}"))?;
    let input = input.iter().copied().map(round_bf16).collect::<Vec<_>>();
    Ok(bytes
        .par_chunks_exact(input_size * 2)
        .map(|row| {
            row.chunks_exact(2)
                .zip(&input)
                .fold(0.0f32, |sum, (encoded, input)| {
                    let weight =
                        f32::from_bits((u16::from_le_bytes([encoded[0], encoded[1]]) as u32) << 16);
                    sum + weight * *input
                })
        })
        .collect())
}

fn compare_projection(candidate: &[f32], reference: &[f32]) -> Result<Value, String> {
    if candidate.len() != reference.len() || candidate.is_empty() {
        return Err(format!(
            "qwen35_mtp_body_compare_shape:{}!={}",
            candidate.len(),
            reference.len()
        ));
    }
    let mut square_error = 0.0f64;
    let mut square_reference = 0.0f64;
    let mut maximum_absolute = 0.0f32;
    for (candidate, reference) in candidate.iter().zip(reference) {
        let delta = *candidate - *reference;
        maximum_absolute = maximum_absolute.max(delta.abs());
        square_error += (delta as f64) * (delta as f64);
        square_reference += (*reference as f64) * (*reference as f64);
    }
    let normalized_rms = (square_error / square_reference.max(f64::MIN_POSITIVE)).sqrt();
    let candidate_top = ordered_top_indices(candidate, 16);
    let reference_top = ordered_top_indices(reference, 16);
    let ordered_top16_exact = candidate_top == reference_top;
    Ok(json!({
        "qualified": normalized_rms <= 0.0005 && ordered_top16_exact,
        "normalized_rms": normalized_rms,
        "maximum_absolute": maximum_absolute,
        "ordered_top16_exact": ordered_top16_exact,
        "candidate_top16": candidate_top,
        "reference_top16": reference_top,
    }))
}

fn rms_norm(values: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>, String> {
    rms_norm_rows(values, 1, values.len(), weight, epsilon)
}

fn rms_norm_rows(
    values: &[f32],
    rows: usize,
    columns: usize,
    weight: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    if rows == 0
        || columns == 0
        || values.len() != rows.saturating_mul(columns)
        || weight.len() != columns
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(format!(
            "qwen35_mtp_body_norm_shape:values={}:rows={rows}:columns={columns}:weight={}:epsilon={epsilon}",
            values.len(),
            weight.len()
        ));
    }
    let mut output = vec![0.0f32; values.len()];
    output
        .par_chunks_mut(columns)
        .zip(values.par_chunks(columns))
        .for_each(|(output_row, input_row)| {
            let square_sum = input_row.iter().fold(0.0f64, |sum, value| {
                let value = *value as f64;
                sum + value * value
            });
            let inverse = 1.0f64 / (square_sum / columns as f64 + epsilon as f64).sqrt();
            for column in 0..columns {
                output_row[column] =
                    (input_row[column] as f64 * inverse * (1.0 + weight[column] as f64)) as f32;
            }
        });
    require_finite("rms_norm", &output)?;
    Ok(output)
}

fn apply_rotary(values: &mut [f32], position: usize) -> Result<(), String> {
    if values.len() != HEAD_DIM {
        return Err(format!(
            "qwen35_mtp_body_rotary_shape:{}!={HEAD_DIM}",
            values.len()
        ));
    }
    let half = ROPE_DIM / 2;
    for index in 0..half {
        let inverse_frequency = 1.0 / ROPE_THETA.powf((2 * index) as f32 / ROPE_DIM as f32);
        let angle = position as f32 * inverse_frequency;
        let (sine, cosine) = angle.sin_cos();
        let left = values[index];
        let right = values[index + half];
        values[index] = left * cosine - right * sine;
        values[index + half] = right * cosine + left * sine;
    }
    Ok(())
}

fn add_exact(left: &[f32], right: &[f32], label: &str) -> Result<Vec<f32>, String> {
    if left.len() != right.len() {
        return Err(format!(
            "qwen35_mtp_body_add_shape:{label}:{}!={}",
            left.len(),
            right.len()
        ));
    }
    let output = left
        .par_iter()
        .zip(right.par_iter())
        .map(|(left, right)| *left + *right)
        .collect::<Vec<_>>();
    require_finite(label, &output)?;
    Ok(output)
}

fn bitwise_mismatch_count(left: &[f32], right: &[f32]) -> Result<usize, String> {
    if left.len() != right.len() {
        return Err(format!(
            "qwen35_mtp_body_bitwise_shape:{}!={}",
            left.len(),
            right.len()
        ));
    }
    Ok(left
        .iter()
        .zip(right)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count())
}

fn require_finite(label: &str, values: &[f32]) -> Result<(), String> {
    if let Some((index, _)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!("qwen35_mtp_body_nonfinite:{label}:index={index}"));
    }
    Ok(())
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value.clamp(-60.0, 60.0)).exp())
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let absolute = bits & 0x7fff_ffff;
    let rounded = if absolute > 0x7f80_0000 {
        (bits >> 16) | 0x0040
    } else {
        (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    };
    f32::from_bits(rounded << 16)
}

fn ordered_top_indices(values: &[f32], count: usize) -> Vec<usize> {
    let mut indices = (0..values.len()).collect::<Vec<_>>();
    indices.sort_unstable_by(|left, right| {
        values[*right]
            .total_cmp(&values[*left])
            .then_with(|| left.cmp(right))
    });
    indices.truncate(count.min(indices.len()));
    indices
}

fn vector_stats(values: &[f32]) -> Value {
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut square_sum = 0.0f64;
    let mut hash = Sha256::new();
    for value in values {
        minimum = minimum.min(*value);
        maximum = maximum.max(*value);
        sum += *value as f64;
        square_sum += (*value as f64) * (*value as f64);
        hash.update(value.to_bits().to_le_bytes());
    }
    json!({
        "values": values.len(),
        "minimum": minimum,
        "maximum": maximum,
        "mean": sum / values.len().max(1) as f64,
        "rms": (square_sum / values.len().max(1) as f64).sqrt(),
        "f32_le_sha256": hex_digest(&hash.finalize().into()),
    })
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().try_into().unwrap_or(u64::MAX)
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_row_attention_maps_grouped_values_and_gate() {
        let mut q = vec![0.0f32; QUERY_GATE_DIM];
        for head in 0..HEADS {
            let base = head * HEAD_DIM * 2;
            q[base] = 1.0;
        }
        let k = vec![1.0f32; KV_DIM];
        let mut v = vec![0.0f32; KV_DIM];
        for head in 0..KV_HEADS {
            v[head * HEAD_DIM] = head as f32 + 1.0;
        }
        let norm = vec![0.0f32; HEAD_DIM];
        let temporary_kv = Qwen35MtpTemporaryKv::default();
        let output = gated_attention_with_temporary_kv(
            &q,
            &k,
            &v,
            &norm,
            &norm,
            1e-6,
            3,
            &temporary_kv,
            true,
        )
        .unwrap();
        for head in 0..HEADS {
            let expected = (head / (HEADS / KV_HEADS)) as f32 + 1.0;
            assert!((output.output[head * HEAD_DIM] - expected * 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn temporary_kv_attention_includes_prior_rows_and_enforces_position_order() {
        let q = vec![0.0f32; QUERY_GATE_DIM];
        let k = vec![0.0f32; KV_DIM];
        let current_v = vec![3.0f32; KV_DIM];
        let norm = vec![1.0f32; HEAD_DIM];
        let mut temporary_kv = Qwen35MtpTemporaryKv::default();
        temporary_kv
            .append(7, &vec![0.0f32; KV_DIM], &vec![1.0f32; KV_DIM])
            .unwrap();
        let output = gated_attention_with_temporary_kv(
            &q,
            &k,
            &current_v,
            &norm,
            &norm,
            1e-6,
            8,
            &temporary_kv,
            true,
        )
        .unwrap();
        assert!(output
            .output
            .iter()
            .all(|value| (*value - 1.0).abs() < 1e-6));
        assert!(temporary_kv.validate_next_position(9).is_err());
        assert!(temporary_kv.validate_next_position(8).is_ok());
    }

    #[test]
    fn temporary_kv_truncates_only_speculative_suffixes() {
        let mut temporary_kv = Qwen35MtpTemporaryKv::default();
        let key = vec![1.0; KV_DIM];
        let value = vec![2.0; KV_DIM];
        temporary_kv.append(7, &key, &value).unwrap();
        temporary_kv.append(8, &key, &value).unwrap();
        temporary_kv.append(9, &key, &value).unwrap();

        temporary_kv.truncate_rows_for_validation(2).unwrap();
        assert_eq!(temporary_kv.rows(), 2);
        assert!(temporary_kv.validate_next_position(9).is_ok());
        assert!(temporary_kv.truncate_rows_for_validation(3).is_err());

        temporary_kv.truncate_rows_for_validation(0).unwrap();
        assert_eq!(temporary_kv.rows(), 0);
        assert!(temporary_kv.validate_next_position(42).is_ok());
    }

    #[test]
    fn prompt_attention_wave_is_bitwise_equal_to_row_ordered_reference() {
        let rows = 3usize;
        let first_position = 7usize;
        let q = (0..rows * QUERY_GATE_DIM)
            .map(|index| ((index % 37) as f32 - 18.0) / 37.0)
            .collect::<Vec<_>>();
        let k = (0..rows * KV_DIM)
            .map(|index| ((index % 29) as f32 - 14.0) / 29.0)
            .collect::<Vec<_>>();
        let v = (0..rows * KV_DIM)
            .map(|index| ((index % 31) as f32 - 15.0) / 31.0)
            .collect::<Vec<_>>();
        let q_norm = (0..HEAD_DIM)
            .map(|index| (index % 11) as f32 / 1000.0)
            .collect::<Vec<_>>();
        let k_norm = (0..HEAD_DIM)
            .map(|index| (index % 13) as f32 / 1000.0)
            .collect::<Vec<_>>();
        let mut initial = Qwen35MtpTemporaryKv::default();
        for position in 5..first_position {
            initial
                .append(
                    position,
                    &vec![position as f32 / 100.0; KV_DIM],
                    &vec![position as f32 / 10.0; KV_DIM],
                )
                .unwrap();
        }

        let mut reference_kv = initial.clone();
        let mut reference_output = Vec::with_capacity(rows * VALUE_DIM);
        let mut reference_keys = Vec::with_capacity(rows * KV_DIM);
        let mut reference_values = Vec::with_capacity(rows * KV_DIM);
        for row in 0..rows {
            let position = first_position + row;
            let execution = gated_attention_with_temporary_kv(
                &q[row * QUERY_GATE_DIM..(row + 1) * QUERY_GATE_DIM],
                &k[row * KV_DIM..(row + 1) * KV_DIM],
                &v[row * KV_DIM..(row + 1) * KV_DIM],
                &q_norm,
                &k_norm,
                1e-6,
                position,
                &reference_kv,
                false,
            )
            .unwrap();
            reference_output.extend_from_slice(&execution.output);
            reference_keys.extend_from_slice(&execution.current_key);
            reference_values.extend_from_slice(&execution.current_value);
            reference_kv
                .append(position, &execution.current_key, &execution.current_value)
                .unwrap();
        }

        let wave = gated_prompt_attention_with_temporary_kv(
            &q,
            &k,
            &v,
            rows,
            &q_norm,
            &k_norm,
            1e-6,
            first_position,
            &initial,
        )
        .unwrap();
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&wave.output), bits(&reference_output));
        assert_eq!(bits(&wave.current_keys), bits(&reference_keys));
        assert_eq!(bits(&wave.current_values), bits(&reference_values));
        assert_eq!(wave.row_receipts.len(), rows);
    }

    #[test]
    fn rotary_preserves_unrotated_tail() {
        let mut values = (0..HEAD_DIM).map(|value| value as f32).collect::<Vec<_>>();
        let tail = values[ROPE_DIM..].to_vec();
        apply_rotary(&mut values, 17).unwrap();
        assert_eq!(&values[ROPE_DIM..], tail.as_slice());
    }
}
