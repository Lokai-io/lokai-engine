//! First executable rung of the modular Qwen3.6 MTP drafter.

use crate::{Qwen35MtpDeviceFfnContext, Qwen35MtpSidecar};
use lokai_backend_cuda::qwen36_output_runtime::{
    execute_resident_bf16_prefc_device, execute_resident_bf16_projection,
    Qwen36Bf16PreFcDeviceRequest, Qwen36Bf16ProjectionRequest,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

const HIDDEN_SIZE: usize = 5_120;
const PRE_FC_INPUT_SIZE: usize = HIDDEN_SIZE * 2;

#[derive(Clone, Debug)]
pub struct Qwen35MtpPreFcConfig {
    pub rms_epsilon: f32,
    pub maximum_resident_bytes: u64,
    pub reserve_bytes: u64,
    pub source_chunk_bytes: usize,
}

impl Qwen35MtpPreFcConfig {
    fn validate(&self) -> Result<(), String> {
        if !self.rms_epsilon.is_finite() || self.rms_epsilon <= 0.0 {
            return Err(format!(
                "qwen35_mtp_prefc_rms_epsilon_invalid:{}",
                self.rms_epsilon
            ));
        }
        if self.maximum_resident_bytes < 104_857_600 {
            return Err(format!(
                "qwen35_mtp_prefc_resident_cap_too_small:{}",
                self.maximum_resident_bytes
            ));
        }
        if self.source_chunk_bytes == 0 {
            return Err("qwen35_mtp_prefc_source_chunk_zero".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Qwen35MtpPreFcExecution {
    pub output: Vec<f32>,
    pub receipt: Value,
}

struct Qwen35MtpPreFcCoreExecution {
    input: Vec<f32>,
    output: Vec<f32>,
    projection_receipt: Value,
    elapsed_us: u64,
}

/// Execute the MTP pre-FC path without the qualification-only CPU oracle.
/// The sidecar must already have passed its hash, shape, dtype, and numeric
/// gates before this entry point is admitted by the owning model session.
pub fn execute_qwen35_mtp_prefc(
    sidecar: &Qwen35MtpSidecar,
    selected_token_id: u32,
    input_embedding: &[f32],
    target_hidden: &[f32],
    config: &Qwen35MtpPreFcConfig,
) -> Result<Qwen35MtpPreFcExecution, String> {
    let core = execute_prefc_core(sidecar, input_embedding, target_hidden, config)?;
    let finite = core.output.iter().all(|value| value.is_finite());
    let receipt = json!({
        "schema_version": "lokai.qwen35.mtp_prefc_execution.v1",
        "ok": finite,
        "status": if finite { "passed" } else { "failed_nonfinite" },
        "owner": "lokai_model_qwen36::mtp_prefc",
        "selected_token_id": selected_token_id,
        "semantic_order": [
            "target_selected_token_embedding",
            "mtp_pre_fc_norm_embedding",
            "target_hidden_after_final_lm_norm",
            "mtp_pre_fc_norm_hidden",
            "concat_embedding_then_hidden",
            "mtp_fc_bf16_projection"
        ],
        "sidecar_binding_sha256": sidecar.receipt()["binding_sha256"],
        "input": vector_stats(&core.input),
        "output": vector_stats(&core.output),
        "projection": core.projection_receipt,
        "timing_us": {
            "total": core.elapsed_us,
            "cpu_reference": 0,
        },
        "qualification_oracle_executed": false,
        "torch_used": false,
        "python_used": false,
        "monolith_callback": false,
    });
    Ok(Qwen35MtpPreFcExecution {
        output: core.output,
        receipt,
    })
}

/// Execute the architecture-identical MTP pre-FC transform for a prompt row
/// batch. Normalization remains row-local; only the resident BF16 projection
/// is widened so prompt synchronization does not pay one GEMM lifecycle per
/// token.
pub fn execute_qwen35_mtp_prefc_batch(
    sidecar: &Qwen35MtpSidecar,
    selected_token_ids: &[u32],
    input_embeddings: &[Vec<f32>],
    target_hidden_rows: &[Vec<f32>],
    config: &Qwen35MtpPreFcConfig,
) -> Result<Qwen35MtpPreFcExecution, String> {
    config.validate()?;
    let rows = selected_token_ids.len();
    if rows == 0
        || input_embeddings.len() != rows
        || target_hidden_rows.len() != rows
        || input_embeddings
            .iter()
            .any(|values| values.len() != HIDDEN_SIZE)
        || target_hidden_rows
            .iter()
            .any(|values| values.len() != HIDDEN_SIZE)
    {
        return Err(format!(
            "qwen35_mtp_prefc_batch_shape:tokens={rows}:embeddings={}:hidden={}",
            input_embeddings.len(),
            target_hidden_rows.len()
        ));
    }
    if rows > 4096 {
        return Err(format!("qwen35_mtp_prefc_batch_rows_too_large:{rows}"));
    }
    let started = Instant::now();
    let embedding_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.pre_fc_norm_embedding.weight")?;
    let hidden_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.pre_fc_norm_hidden.weight")?;
    let input_rows = input_embeddings
        .par_iter()
        .zip(target_hidden_rows.par_iter())
        .map(|(embedding, target_hidden)| {
            let normalized_embedding =
                rms_norm(embedding, &embedding_norm_weight, config.rms_epsilon)?;
            let normalized_hidden =
                rms_norm(target_hidden, &hidden_norm_weight, config.rms_epsilon)?;
            let mut row = Vec::with_capacity(PRE_FC_INPUT_SIZE);
            row.extend_from_slice(&normalized_embedding);
            row.extend_from_slice(&normalized_hidden);
            Ok(row)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let input = input_rows.into_iter().flatten().collect::<Vec<_>>();
    let source = sidecar.source("mtp.fc.weight")?;
    let projection = execute_resident_bf16_projection(
        &Qwen36Bf16ProjectionRequest {
            source_path: source.path.to_string_lossy().into_owned(),
            payload_start: source.source_offset,
            payload_bytes: source.header.payload_bytes,
            tensor_identity: hex_digest(&source.identity_sha256),
            rows,
            input_size: PRE_FC_INPUT_SIZE,
            output_size: HIDDEN_SIZE,
            explicit_residency: true,
            automatic_residency: false,
            maximum_resident_bytes: config.maximum_resident_bytes,
            reserve_bytes: config.reserve_bytes,
            source_chunk_bytes: config.source_chunk_bytes,
        },
        &input,
    )?;
    let expected_output = rows.saturating_mul(HIDDEN_SIZE);
    if projection.output.len() != expected_output {
        return Err(format!(
            "qwen35_mtp_prefc_batch_output:{}!={expected_output}",
            projection.output.len()
        ));
    }
    let finite = projection.output.iter().all(|value| value.is_finite());
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let output_values = projection.output.len();
    let projection_receipt = projection.receipt;
    Ok(Qwen35MtpPreFcExecution {
        output: projection.output,
        receipt: json!({
            "schema_version": "lokai.qwen35.mtp_prefc_batch_execution.v1",
            "ok": finite,
            "status": if finite { "passed" } else { "failed_nonfinite" },
            "owner": "lokai_model_qwen36::mtp_prefc",
            "rows": rows,
            "selected_token_ids": selected_token_ids,
            "semantic_order": [
                "row_local_token_embedding_norm",
                "row_local_target_hidden_norm",
                "row_local_concat_embedding_then_hidden",
                "one_batched_mtp_fc_bf16_projection"
            ],
            "sidecar_binding_sha256": sidecar.receipt()["binding_sha256"],
            "input_values": input.len(),
            "output_values": output_values,
            "outputs_finite": finite,
            "projection": projection_receipt,
            "timing_us": { "total": elapsed_us },
            "qualification_oracle_executed": false,
            "torch_used": false,
            "python_used": false,
            "monolith_callback": false,
        }),
    })
}

/// Execute the prompt-wide MTP pre-FC transform on the live target CUDA
/// stream. The optional host comparison is qualification-only and never part
/// of the candidate speed path.
pub fn execute_qwen35_mtp_prefc_batch_device_for_validation(
    sidecar: &Qwen35MtpSidecar,
    selected_token_ids: &[u32],
    input_embeddings: &[Vec<f32>],
    target_hidden_rows: &[Vec<f32>],
    config: &Qwen35MtpPreFcConfig,
    device_context: &Qwen35MtpDeviceFfnContext,
    compare_host: bool,
) -> Result<Qwen35MtpPreFcExecution, String> {
    config.validate()?;
    let rows = selected_token_ids.len();
    if rows == 0
        || rows > 4096
        || input_embeddings.len() != rows
        || target_hidden_rows.len() != rows
        || input_embeddings
            .iter()
            .any(|values| values.len() != HIDDEN_SIZE)
        || target_hidden_rows
            .iter()
            .any(|values| values.len() != HIDDEN_SIZE)
    {
        return Err(format!(
            "qwen35_mtp_prefc_device_batch_shape:tokens={rows}:embeddings={}:hidden={}",
            input_embeddings.len(),
            target_hidden_rows.len()
        ));
    }

    let started = Instant::now();
    let input_embedding = input_embeddings
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let target_hidden = target_hidden_rows
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let embedding_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.pre_fc_norm_embedding.weight")?;
    let hidden_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.pre_fc_norm_hidden.weight")?;
    let source = sidecar.source("mtp.fc.weight")?;
    let device = execute_resident_bf16_prefc_device(
        &Qwen36Bf16PreFcDeviceRequest {
            fc: Qwen36Bf16ProjectionRequest {
                source_path: source.path.to_string_lossy().into_owned(),
                payload_start: source.source_offset,
                payload_bytes: source.header.payload_bytes,
                tensor_identity: hex_digest(&source.identity_sha256),
                rows,
                input_size: PRE_FC_INPUT_SIZE,
                output_size: HIDDEN_SIZE,
                explicit_residency: true,
                automatic_residency: false,
                maximum_resident_bytes: config.maximum_resident_bytes,
                reserve_bytes: config.reserve_bytes,
                source_chunk_bytes: config.source_chunk_bytes,
            },
            norm_concat_function_handle: device_context.prefc_norm_concat_function_handle(),
            stream_address: device_context.stream_address(),
            epsilon_bits: config.rms_epsilon.to_bits(),
        },
        &input_embedding,
        &target_hidden,
        &embedding_norm_weight,
        &hidden_norm_weight,
    )?;
    let comparison = if compare_host {
        let host = execute_qwen35_mtp_prefc_batch(
            sidecar,
            selected_token_ids,
            input_embeddings,
            target_hidden_rows,
            config,
        )?;
        if host.output.len() != device.output.len() {
            return Err(format!(
                "qwen35_mtp_prefc_device_compare_shape:{}!={}",
                device.output.len(),
                host.output.len()
            ));
        }
        let mismatch_count = device
            .output
            .iter()
            .zip(&host.output)
            .filter(|(candidate, reference)| candidate.to_bits() != reference.to_bits())
            .count();
        let maximum_absolute = device
            .output
            .iter()
            .zip(&host.output)
            .map(|(candidate, reference)| (*candidate - *reference).abs())
            .fold(0.0f32, f32::max);
        json!({
            "requested": true,
            "bitwise_exact": mismatch_count == 0,
            "mismatch_count": mismatch_count,
            "compared_values": device.output.len(),
            "maximum_absolute": maximum_absolute,
            "host_receipt": host.receipt,
        })
    } else {
        json!({"requested": false})
    };
    let comparison_ok =
        !compare_host || comparison.get("bitwise_exact").and_then(Value::as_bool) == Some(true);
    let finite = device.output.iter().all(|value| value.is_finite());
    let output_values = device.output.len();
    Ok(Qwen35MtpPreFcExecution {
        output: device.output,
        receipt: json!({
            "schema_version": "lokai.qwen35.mtp_prefc_device_batch_validation.v1",
            "ok": finite && comparison_ok,
            "status": if finite && comparison_ok { "passed" } else { "failed" },
            "owner": "lokai_model_qwen36::mtp_prefc",
            "rows": rows,
            "selected_token_ids": selected_token_ids,
            "sidecar_binding_sha256": sidecar.receipt()["binding_sha256"],
            "outputs_finite": finite,
            "output_values": output_values,
            "device": device.receipt,
            "device_host_comparison": comparison,
            "qualification_oracle_executed": compare_host,
            "timing_us": { "total": started.elapsed().as_micros() as u64 },
            "torch_used": false,
            "python_used": false,
            "monolith_callback": false,
        }),
    })
}

/// Normalize the selected-token embedding and target hidden row, concatenate
/// them in architecture order, and execute the MTP FC projection on CUDA.
/// A CPU projection over the same BF16 bytes remains a qualification oracle;
/// it is never part of the promoted token path.
pub fn execute_qwen35_mtp_prefc_for_validation(
    sidecar: &Qwen35MtpSidecar,
    selected_token_id: u32,
    input_embedding: &[f32],
    target_hidden: &[f32],
    config: &Qwen35MtpPreFcConfig,
) -> Result<Qwen35MtpPreFcExecution, String> {
    let core = execute_prefc_core(sidecar, input_embedding, target_hidden, config)?;
    let source = sidecar.source("mtp.fc.weight")?;
    let reference_started = Instant::now();
    let reference = cpu_reference_projection(source, &core.input)?;
    let reference_us = reference_started.elapsed().as_micros() as u64;
    let comparison = compare_projection(&core.output, &reference)?;
    let receipt = json!({
        "schema_version": "lokai.qwen35.mtp_prefc_validation.v1",
        "ok": comparison.get("qualified").and_then(Value::as_bool).unwrap_or(false),
        "status": "passed_fail_closed",
        "promotion_allowed": false,
        "route_allowed": false,
        "execution_ready": false,
        "rung": "mtp_pre_fc_projection",
        "owner": "lokai_model_qwen36::mtp_prefc",
        "selected_token_id": selected_token_id,
        "semantic_order": [
            "target_selected_token_embedding",
            "mtp_pre_fc_norm_embedding",
            "target_hidden_after_final_lm_norm",
            "mtp_pre_fc_norm_hidden",
            "concat_embedding_then_hidden",
            "mtp_fc_bf16_projection"
        ],
        "sidecar": sidecar.receipt(),
        "input": vector_stats(&core.input),
        "cuda_output": vector_stats(&core.output),
        "cpu_reference": vector_stats(&reference),
        "comparison": comparison,
        "projection": core.projection_receipt,
        "timing_us": {
            "cpu_reference": reference_us,
            "execution_without_oracle": core.elapsed_us,
            "total": core.elapsed_us.saturating_add(reference_us),
        },
        "torch_used": false,
        "python_used": false,
        "monolith_callback": false,
        "remaining_boundary": "mtp_full_attention_layer_body_with_temporary_kv",
    });
    Ok(Qwen35MtpPreFcExecution {
        output: core.output,
        receipt,
    })
}

fn execute_prefc_core(
    sidecar: &Qwen35MtpSidecar,
    input_embedding: &[f32],
    target_hidden: &[f32],
    config: &Qwen35MtpPreFcConfig,
) -> Result<Qwen35MtpPreFcCoreExecution, String> {
    config.validate()?;
    if input_embedding.len() != HIDDEN_SIZE || target_hidden.len() != HIDDEN_SIZE {
        return Err(format!(
            "qwen35_mtp_prefc_input_shape:embedding={}:hidden={}:expected={HIDDEN_SIZE}",
            input_embedding.len(),
            target_hidden.len()
        ));
    }
    let started = Instant::now();
    let embedding_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.pre_fc_norm_embedding.weight")?;
    let hidden_norm_weight =
        sidecar.read_bf16_values_for_validation("mtp.pre_fc_norm_hidden.weight")?;
    let normalized_embedding =
        rms_norm(input_embedding, &embedding_norm_weight, config.rms_epsilon)?;
    let normalized_hidden = rms_norm(target_hidden, &hidden_norm_weight, config.rms_epsilon)?;
    let mut input = Vec::with_capacity(PRE_FC_INPUT_SIZE);
    input.extend_from_slice(&normalized_embedding);
    input.extend_from_slice(&normalized_hidden);

    let source = sidecar.source("mtp.fc.weight")?;
    let projection = execute_resident_bf16_projection(
        &Qwen36Bf16ProjectionRequest {
            source_path: source.path.to_string_lossy().into_owned(),
            payload_start: source.source_offset,
            payload_bytes: source.header.payload_bytes,
            tensor_identity: hex_digest(&source.identity_sha256),
            rows: 1,
            input_size: PRE_FC_INPUT_SIZE,
            output_size: HIDDEN_SIZE,
            explicit_residency: true,
            automatic_residency: false,
            maximum_resident_bytes: config.maximum_resident_bytes,
            reserve_bytes: config.reserve_bytes,
            source_chunk_bytes: config.source_chunk_bytes,
        },
        &input,
    )?;
    Ok(Qwen35MtpPreFcCoreExecution {
        input,
        output: projection.output,
        projection_receipt: projection.receipt,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
    })
}

fn rms_norm(values: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>, String> {
    if values.len() != HIDDEN_SIZE || weight.len() != HIDDEN_SIZE {
        return Err(format!(
            "qwen35_mtp_prefc_norm_shape:values={}:weight={}:expected={HIDDEN_SIZE}",
            values.len(),
            weight.len()
        ));
    }
    let square_sum = values.iter().fold(0.0f64, |sum, value| {
        let value = *value as f64;
        sum + value * value
    });
    let inverse = 1.0f64 / (square_sum / HIDDEN_SIZE as f64 + epsilon as f64).sqrt();
    Ok(values
        .iter()
        .zip(weight)
        .map(|(value, scale)| (*value as f64 * inverse * (1.0 + *scale as f64)) as f32)
        .collect())
}

fn cpu_reference_projection(
    source: &lokai_runtime_core::MlfTensorCoordinate,
    input: &[f32],
) -> Result<Vec<f32>, String> {
    let expected_bytes = HIDDEN_SIZE
        .checked_mul(PRE_FC_INPUT_SIZE)
        .and_then(|values| values.checked_mul(2))
        .ok_or_else(|| "qwen35_mtp_prefc_reference_bytes_overflow".to_string())?;
    if source.header.payload_bytes != expected_bytes as u64 {
        return Err(format!(
            "qwen35_mtp_prefc_reference_payload:{}!={expected_bytes}",
            source.header.payload_bytes
        ));
    }
    let mut bytes = vec![0u8; expected_bytes];
    let mut file = File::open(&source.path)
        .map_err(|error| format!("qwen35_mtp_prefc_reference_open:{error}"))?;
    file.seek(SeekFrom::Start(source.source_offset))
        .map_err(|error| format!("qwen35_mtp_prefc_reference_seek:{error}"))?;
    file.read_exact(&mut bytes)
        .map_err(|error| format!("qwen35_mtp_prefc_reference_read:{error}"))?;
    let input = input.iter().copied().map(round_bf16).collect::<Vec<_>>();
    let row_bytes = PRE_FC_INPUT_SIZE * 2;
    Ok(bytes
        .par_chunks_exact(row_bytes)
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
            "qwen35_mtp_prefc_compare_shape:{}!={}",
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
    let qualified = normalized_rms <= 0.000_5 && ordered_top16_exact;
    Ok(json!({
        "qualified": qualified,
        "normalized_rms": normalized_rms,
        "maximum_absolute": maximum_absolute,
        "ordered_top16_exact": ordered_top16_exact,
        "candidate_top16": candidate_top,
        "reference_top16": reference_top,
        "gate": {
            "normalized_rms_maximum": 0.0005,
            "ordered_top16_exact_required": true,
        }
    }))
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

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding_matches_ties_to_even() {
        assert_eq!(round_bf16(1.0).to_bits(), 1.0f32.to_bits());
        assert!(round_bf16(f32::NAN).is_nan());
    }

    #[test]
    fn comparison_requires_rank_and_numeric_agreement() {
        let exact = compare_projection(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(exact["qualified"], true);
        let reordered = compare_projection(&[3.0, 2.0, 1.0], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(reordered["qualified"], false);
    }
}
