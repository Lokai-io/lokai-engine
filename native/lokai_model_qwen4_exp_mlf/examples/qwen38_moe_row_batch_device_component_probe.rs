#[cfg(target_os = "linux")]
mod probe {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        plan_packed_linear, CudaPackedLinearBinding, CudaPackedLinearFormat,
        CudaPackedQ2GatedFfnSource, CudaPackedSharedExpertSource,
    };
    use lokai_backend_cuda::qwen4exp_moe_row_batch::plan_qwen4exp_moe_row_batch;
    use lokai_model_qwen4_exp_core::executor::{Qwen4ExpRuntimeSource, Qwen4ExpTopology};
    use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
    use lokai_quant_dispatch::PackedFormat;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeSet;
    use std::env;
    use std::error::Error;
    use std::path::PathBuf;

    fn cuda_format(format: PackedFormat) -> Result<CudaPackedLinearFormat, Box<dyn Error>> {
        Ok(match format {
            PackedFormat::Q2_0 => CudaPackedLinearFormat::Q2_0,
            PackedFormat::Q3K => CudaPackedLinearFormat::Q3K,
            PackedFormat::Q4K => CudaPackedLinearFormat::Q4K,
            PackedFormat::Q5K => CudaPackedLinearFormat::Q5K,
            PackedFormat::Q6K => CudaPackedLinearFormat::Q6K,
            PackedFormat::Iq4Xs => CudaPackedLinearFormat::Iq4Xs,
            PackedFormat::Iq4Nl => CudaPackedLinearFormat::Iq4Nl,
            PackedFormat::Q4_0 => CudaPackedLinearFormat::Q4_0,
            PackedFormat::Q5_0 => CudaPackedLinearFormat::Q5_0,
            PackedFormat::Q8_0 => CudaPackedLinearFormat::Q8_0,
            PackedFormat::Bf16 => CudaPackedLinearFormat::Bf16,
            other => return Err(format!("unsupported component format: {other:?}").into()),
        })
    }

    fn f32_sha256(values: &[f32]) -> String {
        let mut hasher = Sha256::new();
        for value in values {
            hasher.update(value.to_bits().to_le_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let args = env::args_os().skip(1).collect::<Vec<_>>();
        if args.len() != 4 {
            return Err(
                "usage: qwen38_moe_row_batch_device_component_probe PACK RECEIPT LAYER ROWS".into(),
            );
        }
        let source = Qwen4ExpMlfSource::open(PathBuf::from(&args[0]), PathBuf::from(&args[1]))?;
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let layer_index = args[2].to_string_lossy().parse::<usize>()?;
        let token_count = args[3].to_string_lossy().parse::<usize>()?;
        let q2_q8 = matches!(
            env::var("LOKAI_QWEN4EXP_COMPONENT_Q2_Q8"),
            Ok(value) if matches!(value.trim(), "1" | "true" | "on")
        );
        let packed_staging = matches!(
            env::var("LOKAI_QWEN4EXP_COMPONENT_PACKED_STAGING"),
            Ok(value) if matches!(value.trim(), "1" | "true" | "on")
        );
        let expert_spread = env::var("LOKAI_QWEN4EXP_COMPONENT_EXPERT_SPREAD")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(31);
        let weight_cache_bytes = env::var("LOKAI_QWEN4EXP_COMPONENT_WEIGHT_CACHE_BYTES")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(512 * 1024 * 1024);
        if token_count < 2 || layer_index >= topology.layer_kinds.len() {
            return Err("invalid layer or row count".into());
        }
        if expert_spread == 0 || expert_spread > topology.expert_count {
            return Err("invalid expert spread".into());
        }
        let top_k = topology.experts_per_token;
        let expert_indices = (0..token_count)
            .flat_map(|row| (0..top_k).map(move |route| (row * 17 + route * 13) % expert_spread))
            .collect::<Vec<_>>();
        let routing_scores = (0..token_count)
            .flat_map(|row| {
                let denominator = (1..=top_k).sum::<usize>() as f32;
                (0..top_k).map(move |route| {
                    let rank = if row % 2 == 0 {
                        route + 1
                    } else {
                        top_k - route
                    };
                    rank as f32 / denominator
                })
            })
            .collect::<Vec<_>>();
        let requested = expert_indices
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let experts = source.selected_experts(layer_index, &requested)?;
        if experts.len() != requested.len()
            || experts.iter().any(|expert| {
                expert.gate.format != PackedFormat::Q2_0
                    || expert.up.format != PackedFormat::Q2_0
                    || expert.down.format != PackedFormat::Q2_0
            })
        {
            return Err("component probe requires Q2 routed experts".into());
        }
        let source_for = |expert_index: usize| -> Result<CudaPackedQ2GatedFfnSource<'_>, String> {
            let expert = experts
                .iter()
                .find(|candidate| candidate.expert_index == expert_index)
                .ok_or_else(|| format!("missing expert source: {expert_index}"))?;
            Ok(CudaPackedQ2GatedFfnSource {
                gate_packed_weight: expert.gate.payload,
                up_packed_weight: expert.up.payload,
                down_packed_weight: expert.down.payload,
            })
        };
        let plan = plan_qwen4exp_moe_row_batch(
            token_count,
            topology.expert_count,
            top_k,
            &routing_scores,
            &expert_indices,
        )?;
        let grouped_sources = plan
            .grouped_expert_indices
            .iter()
            .map(|expert| source_for(*expert))
            .collect::<Result<Vec<_>, _>>()?;
        let input = (0..token_count * topology.hidden_size)
            .map(|index| {
                let row = index / topology.hidden_size;
                let column = index % topology.hidden_size;
                let sign = if (column + row) % 3 == 0 { -1.0 } else { 1.0 };
                sign * ((column % 29) as f32 + 1.0) / 1024.0
            })
            .collect::<Vec<_>>();
        let gate_plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            1,
            topology.hidden_size,
            topology.expert_intermediate_size,
            1.0,
            0.0,
        )?;
        let down_plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            1,
            topology.expert_intermediate_size,
            topology.hidden_size,
            1.0,
            0.0,
        )?;
        let shared = source.shared_expert(layer_index)?;
        let shared_source = CudaPackedSharedExpertSource {
            gate_plan: plan_packed_linear(
                cuda_format(shared.gate.format)?,
                1,
                topology.hidden_size,
                topology.expert_intermediate_size,
                1.0,
                0.0,
            )?,
            gate_packed_weight: shared.gate.payload,
            up_plan: plan_packed_linear(
                cuda_format(shared.up.format)?,
                1,
                topology.hidden_size,
                topology.expert_intermediate_size,
                1.0,
                0.0,
            )?,
            up_packed_weight: shared.up.payload,
            down_plan: plan_packed_linear(
                cuda_format(shared.down.format)?,
                1,
                topology.expert_intermediate_size,
                topology.hidden_size,
                1.0,
                0.0,
            )?,
            down_packed_weight: shared.down.payload,
            output_gate_plan: plan_packed_linear(
                cuda_format(shared.output_gate.format)?,
                1,
                topology.hidden_size,
                1,
                1.0,
                0.0,
            )?,
            output_gate_packed_weight: shared.output_gate.payload,
        };
        let binding = CudaPackedLinearBinding::bind_with_device_weight_cache(
            "compute_86",
            weight_cache_bytes,
        )?;
        let (_, _, candidate, receipt, _) = binding
            .execute_complete_sparse_moe_row_batch_host_with_components(
                gate_plan,
                down_plan,
                &grouped_sources,
                &input,
                &plan,
                q2_q8,
                packed_staging,
                packed_staging,
                shared_source,
            )?
            .ok_or("device component candidate unavailable")?;
        let (device_rows_candidate, device_rows_receipt) = binding
            .execute_complete_sparse_moe_row_batch_host_for_validation(
                gate_plan,
                down_plan,
                &grouped_sources,
                &input,
                &plan,
                q2_q8,
                packed_staging,
                packed_staging,
                shared_source,
            )?
            .ok_or("device-row component candidate unavailable")?;
        let mut oracle = Vec::with_capacity(candidate.len());
        for row in 0..token_count {
            let route = row * top_k..(row + 1) * top_k;
            let row_sources = expert_indices[route.clone()]
                .iter()
                .map(|expert| source_for(*expert))
                .collect::<Result<Vec<_>, _>>()?;
            let (routed, shared_down, shared_gate, _) = binding
                .execute_complete_sparse_moe_pb1_host_for_validation(
                    gate_plan,
                    down_plan,
                    &row_sources,
                    &input[row * topology.hidden_size..(row + 1) * topology.hidden_size],
                    &routing_scores[route],
                    true,
                    false,
                    false,
                    q2_q8,
                    shared_source,
                )?
                .ok_or("PB1 component oracle unavailable")?;
            let scale = 1.0 / (1.0 + (-shared_gate[0].clamp(-60.0, 60.0)).exp());
            oracle.extend(
                routed
                    .iter()
                    .zip(&shared_down)
                    .map(|(routed, shared)| routed + scale * shared),
            );
        }
        let max_abs_error = candidate
            .iter()
            .zip(&oracle)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max);
        let candidate_sha256 = f32_sha256(&candidate);
        let device_rows_candidate_sha256 = f32_sha256(&device_rows_candidate);
        let oracle_sha256 = f32_sha256(&oracle);
        let device_rows_max_abs_error = device_rows_candidate
            .iter()
            .zip(&oracle)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max);
        let host_candidate_exact = candidate_sha256 == oracle_sha256 && max_abs_error == 0.0;
        let device_rows_exact =
            device_rows_candidate_sha256 == oracle_sha256 && device_rows_max_abs_error == 0.0;
        let exact = host_candidate_exact && device_rows_exact;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen4exp.moe-row-batch-device-component.v1",
                "status": if exact { "passed" } else { "failed" },
                "production_admission": false,
                "layer_index": layer_index,
                "token_count": token_count,
                "top_k": top_k,
                "task_count": plan.task_count,
                "q2_q8_requested": q2_q8,
                "packed_staging_requested": packed_staging,
                "expert_spread": expert_spread,
                "selected_expert_count": requested.len(),
                "weight_cache_bytes": weight_cache_bytes,
                "shared_formats": {
                    "gate": format!("{:?}", shared.gate.format),
                    "up": format!("{:?}", shared.up.format),
                    "down": format!("{:?}", shared.down.format),
                    "output_gate": format!("{:?}", shared.output_gate.format),
                },
                "candidate_sha256": candidate_sha256,
                "device_rows_candidate_sha256": device_rows_candidate_sha256,
                "pb1_oracle_sha256": oracle_sha256,
                "exact_match": exact,
                "host_candidate_exact_match": host_candidate_exact,
                "device_rows_exact_match": device_rows_exact,
                "max_abs_error": max_abs_error,
                "device_rows_max_abs_error": device_rows_max_abs_error,
                "receipt": {
                    "input_bytes_uploaded": receipt.input_bytes_uploaded,
                    "device_input_bytes_gathered": receipt.device_input_bytes_gathered,
                    "metadata_bytes_uploaded": receipt.metadata_bytes_uploaded,
                    "output_bytes_read": receipt.output_bytes_read,
                    "q2_q8": receipt.q2_q8,
                    "q8_quantize_calls": receipt.q8_quantize_calls,
                    "weight_staging_sources": receipt.weight_staging_sources,
                    "weight_staging_bytes_uploaded": receipt.weight_staging_bytes_uploaded,
                    "weight_staging_packed_batches": receipt.weight_staging_packed_batches,
                    "weight_staging_copy_calls": receipt.weight_staging_copy_calls,
                    "resident_weight_fast_hits": receipt.resident_weight_fast_hits,
                    "production_admission": receipt.production_admission,
                },
                "device_rows_receipt": {
                    "input_bytes_uploaded": device_rows_receipt.input_bytes_uploaded,
                    "device_input_bytes_gathered": device_rows_receipt.device_input_bytes_gathered,
                    "metadata_bytes_uploaded": device_rows_receipt.metadata_bytes_uploaded,
                    "output_bytes_read": device_rows_receipt.output_bytes_read,
                    "q2_q8": device_rows_receipt.q2_q8,
                    "q8_quantize_calls": device_rows_receipt.q8_quantize_calls,
                    "weight_staging_sources": device_rows_receipt.weight_staging_sources,
                    "weight_staging_bytes_uploaded": device_rows_receipt.weight_staging_bytes_uploaded,
                    "weight_staging_packed_batches": device_rows_receipt.weight_staging_packed_batches,
                    "weight_staging_copy_calls": device_rows_receipt.weight_staging_copy_calls,
                    "resident_weight_fast_hits": device_rows_receipt.resident_weight_fast_hits,
                    "production_admission": device_rows_receipt.production_admission,
                },
            }))?
        );
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    probe::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen38_moe_row_batch_device_component_probe requires Linux CUDA");
}
