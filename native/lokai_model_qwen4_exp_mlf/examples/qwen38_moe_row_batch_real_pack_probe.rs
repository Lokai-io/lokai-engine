#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod probe {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        packed_linear_source_identity, plan_packed_linear, CudaPackedLinearBinding,
        CudaPackedLinearFormat, CudaPackedQ2GatedFfnSource, CudaPackedSharedExpertSource,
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
    use std::time::Instant;

    fn f32_sha256(values: &[f32]) -> String {
        let mut hasher = Sha256::new();
        for value in values {
            hasher.update(value.to_bits().to_le_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let args = env::args_os().skip(1).collect::<Vec<_>>();
        if !(2..=3).contains(&args.len()) {
            return Err(
                "usage: qwen38_moe_row_batch_real_pack_probe PACK_ROOT AUTHORING_RECEIPT [TOKEN_COUNT]"
                    .into(),
            );
        }
        let pack_root = PathBuf::from(&args[0]);
        let authoring_receipt = PathBuf::from(&args[1]);
        let source = Qwen4ExpMlfSource::open(&pack_root, &authoring_receipt)?;
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let layer_index = 1usize;
        let token_count = args
            .get(2)
            .map(|value| value.to_string_lossy().parse::<usize>())
            .transpose()?
            .unwrap_or(2);
        if token_count < 2 {
            return Err("TOKEN_COUNT must be at least 2".into());
        }
        let top_k = topology.experts_per_token;
        let expert_indices = (0..token_count)
            .flat_map(|row| (0..top_k).map(move |route| (row * 5 + route) % 15))
            .collect::<Vec<_>>();
        let routing_scores = (0..token_count)
            .flat_map(|row| {
                let denominator = (1..=top_k).sum::<usize>() as f32;
                (0..top_k).map(move |route| {
                    let rank = if row == 0 { route + 1 } else { top_k - route };
                    rank as f32 / denominator
                })
            })
            .collect::<Vec<_>>();
        let requested_experts = expert_indices
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let experts = source.selected_experts(layer_index, &requested_experts)?;
        if experts.len() != requested_experts.len()
            || experts.iter().any(|expert| {
                expert.gate.format != PackedFormat::Q2_0
                    || expert.up.format != PackedFormat::Q2_0
                    || expert.down.format != PackedFormat::Q2_0
            })
        {
            return Err("real-pack probe requires complete Q2_0 expert sources".into());
        }
        let source_for = |expert_index: usize| -> Result<CudaPackedQ2GatedFfnSource<'_>, String> {
            let expert = experts
                .iter()
                .find(|candidate| candidate.expert_index == expert_index)
                .ok_or_else(|| format!("real-pack expert source missing: {expert_index}"))?;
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
        if shared.gate.format != PackedFormat::Q2_0
            || shared.up.format != PackedFormat::Q2_0
            || shared.down.format != PackedFormat::Q2_0
            || shared.output_gate.format != PackedFormat::Bf16
        {
            return Err("real-pack probe requires Q2_0 shared FFN and BF16 output gate".into());
        }
        let shared_gate_rows_plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            token_count,
            topology.hidden_size,
            topology.expert_intermediate_size,
            1.0,
            0.0,
        )?;
        let shared_down_rows_plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            token_count,
            topology.expert_intermediate_size,
            topology.hidden_size,
            1.0,
            0.0,
        )?;
        let shared_gate_output_rows_plan = plan_packed_linear(
            CudaPackedLinearFormat::Bf16,
            token_count,
            topology.hidden_size,
            1,
            1.0,
            0.0,
        )?;
        let shared_gate_pb1_plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            1,
            topology.hidden_size,
            topology.expert_intermediate_size,
            1.0,
            0.0,
        )?;
        let shared_down_pb1_plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            1,
            topology.expert_intermediate_size,
            topology.hidden_size,
            1.0,
            0.0,
        )?;
        let shared_gate_output_pb1_plan = plan_packed_linear(
            CudaPackedLinearFormat::Bf16,
            1,
            topology.hidden_size,
            1,
            1.0,
            0.0,
        )?;
        let binding = CudaPackedLinearBinding::bind_with_device_weight_cache(
            "compute_86",
            512 * 1024 * 1024,
        )?;
        let (candidate, candidate_receipt) = binding
            .execute_sparse_moe_row_tasks_host_for_validation(
                gate_plan,
                down_plan,
                &grouped_sources,
                &input,
                &plan,
            )?
            .ok_or("real-pack row-task CUDA candidate was unavailable")?;
        let (shared_down_candidate, shared_gate_candidate, shared_candidate_receipt) = binding
            .execute_shared_expert_rows_host_for_validation(
                shared_gate_rows_plan,
                shared.gate.payload,
                shared_gate_rows_plan,
                shared.up.payload,
                shared_down_rows_plan,
                shared.down.payload,
                shared_gate_output_rows_plan,
                shared.output_gate.payload,
                &input,
            )?;
        let shared_source = CudaPackedSharedExpertSource {
            gate_plan: shared_gate_pb1_plan,
            gate_packed_weight: shared.gate.payload,
            up_plan: shared_gate_pb1_plan,
            up_packed_weight: shared.up.payload,
            down_plan: shared_down_pb1_plan,
            down_packed_weight: shared.down.payload,
            output_gate_plan: shared_gate_output_pb1_plan,
            output_gate_packed_weight: shared.output_gate.payload,
        };
        let (complete_candidate, complete_candidate_receipt) = binding
            .execute_complete_sparse_moe_row_batch_host_for_validation(
                gate_plan,
                down_plan,
                &grouped_sources,
                &input,
                &plan,
                false,
                false,
                false,
                shared_source,
            )?
            .ok_or("real-pack complete row-task CUDA candidate was unavailable")?;

        let mut oracle = Vec::with_capacity(candidate.len());
        let mut shared_down_oracle = Vec::with_capacity(shared_down_candidate.len());
        let mut shared_gate_oracle = Vec::with_capacity(shared_gate_candidate.len());
        let mut complete_oracle = Vec::with_capacity(complete_candidate.len());
        let mut pb1_routed_elapsed_us = 0u64;
        let mut pb1_shared_elapsed_us = 0u64;
        for row in 0..token_count {
            let route = row * top_k..(row + 1) * top_k;
            let row_sources = expert_indices[route.clone()]
                .iter()
                .map(|expert| source_for(*expert))
                .collect::<Result<Vec<_>, _>>()?;
            let routed_started = Instant::now();
            let (row_output, _) = binding
                .execute_q2_grouped_gated_ffn_pb1_host_for_validation(
                    gate_plan,
                    down_plan,
                    &row_sources,
                    &input[row * topology.hidden_size..(row + 1) * topology.hidden_size],
                    Some(&routing_scores[route]),
                    false,
                    true,
                    false,
                )?
                .ok_or("real-pack PB1 CUDA oracle was unavailable")?;
            pb1_routed_elapsed_us = pb1_routed_elapsed_us.saturating_add(
                routed_started
                    .elapsed()
                    .as_micros()
                    .min(u128::from(u64::MAX)) as u64,
            );
            let shared_started = Instant::now();
            let (shared_down, shared_gate, _) = binding
                .execute_shared_expert_pb1_host_for_validation(
                    shared_gate_pb1_plan,
                    shared.gate.payload,
                    shared_gate_pb1_plan,
                    shared.up.payload,
                    shared_down_pb1_plan,
                    shared.down.payload,
                    shared_gate_output_pb1_plan,
                    shared.output_gate.payload,
                    &input[row * topology.hidden_size..(row + 1) * topology.hidden_size],
                )?;
            pb1_shared_elapsed_us = pb1_shared_elapsed_us.saturating_add(
                shared_started
                    .elapsed()
                    .as_micros()
                    .min(u128::from(u64::MAX)) as u64,
            );
            let shared_scale = 1.0 / (1.0 + (-shared_gate[0].clamp(-60.0, 60.0)).exp());
            complete_oracle.extend(
                row_output
                    .iter()
                    .zip(&shared_down)
                    .map(|(routed, shared)| routed + shared_scale * shared),
            );
            oracle.extend(row_output);
            shared_down_oracle.extend(shared_down);
            shared_gate_oracle.extend(shared_gate);
        }
        let (warm_candidate, warm_candidate_receipt) = binding
            .execute_sparse_moe_row_tasks_host_for_validation(
                gate_plan,
                down_plan,
                &grouped_sources,
                &input,
                &plan,
            )?
            .ok_or("warm real-pack row-task CUDA candidate was unavailable")?;
        let shared_warm_started = Instant::now();
        let (shared_down_warm, shared_gate_warm, shared_warm_receipt) = binding
            .execute_shared_expert_rows_host_for_validation(
                shared_gate_rows_plan,
                shared.gate.payload,
                shared_gate_rows_plan,
                shared.up.payload,
                shared_down_rows_plan,
                shared.down.payload,
                shared_gate_output_rows_plan,
                shared.output_gate.payload,
                &input,
            )?;
        let shared_warm_elapsed_us = shared_warm_started
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;
        let max_abs_error = candidate
            .iter()
            .zip(&oracle)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max);
        let candidate_sha256 = f32_sha256(&candidate);
        let warm_candidate_sha256 = f32_sha256(&warm_candidate);
        let oracle_sha256 = f32_sha256(&oracle);
        let exact_match =
            candidate_sha256 == oracle_sha256 && warm_candidate_sha256 == oracle_sha256;
        let shared_down_max_abs_error = shared_down_candidate
            .iter()
            .zip(&shared_down_oracle)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max);
        let shared_gate_max_abs_error = shared_gate_candidate
            .iter()
            .zip(&shared_gate_oracle)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max);
        let shared_down_candidate_sha256 = f32_sha256(&shared_down_candidate);
        let shared_down_warm_sha256 = f32_sha256(&shared_down_warm);
        let shared_down_oracle_sha256 = f32_sha256(&shared_down_oracle);
        let shared_gate_candidate_sha256 = f32_sha256(&shared_gate_candidate);
        let shared_gate_warm_sha256 = f32_sha256(&shared_gate_warm);
        let shared_gate_oracle_sha256 = f32_sha256(&shared_gate_oracle);
        let shared_exact_match = shared_down_candidate_sha256 == shared_down_oracle_sha256
            && shared_down_warm_sha256 == shared_down_oracle_sha256
            && shared_gate_candidate_sha256 == shared_gate_oracle_sha256
            && shared_gate_warm_sha256 == shared_gate_oracle_sha256;
        let complete_candidate_sha256 = f32_sha256(&complete_candidate);
        let complete_oracle_sha256 = f32_sha256(&complete_oracle);
        let complete_max_abs_error = complete_candidate
            .iter()
            .zip(&complete_oracle)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f32, f32::max);
        let complete_exact_match = complete_candidate_sha256 == complete_oracle_sha256;
        let passed = exact_match
            && max_abs_error == 0.0
            && shared_exact_match
            && shared_down_max_abs_error == 0.0
            && shared_gate_max_abs_error == 0.0
            && complete_exact_match
            && complete_max_abs_error == 0.0;
        let kernel_identity = packed_linear_source_identity("compute_86")?;
        let kernel_source_sha256 = kernel_identity
            .source_sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();

        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen4exp.moe-row-batch-real-pack-probe.v1",
                "status": if passed { "passed" } else { "failed" },
                "production_admission": false,
                "shared_expert_composed": false,
                "device_input_shared_expert_composed": true,
                "shared_expert_rows_proven": shared_exact_match,
                "source_admission": source.admission_receipt(),
                "kernel_identity": {
                    "architecture": kernel_identity.architecture,
                    "source_sha256": kernel_source_sha256,
                    "source_bytes": kernel_identity.source_bytes,
                    "cache_label": kernel_identity.cache_label,
                },
                "layer_index": layer_index,
                "token_count": token_count,
                "top_k": top_k,
                "requested_experts": requested_experts,
                "task_count": plan.task_count,
                "candidate_sha256": candidate_sha256,
                "warm_candidate_sha256": warm_candidate_sha256,
                "pb1_oracle_sha256": oracle_sha256,
                "exact_match": exact_match,
                "max_abs_error": max_abs_error,
                "shared_down_candidate_sha256": shared_down_candidate_sha256,
                "shared_down_warm_sha256": shared_down_warm_sha256,
                "shared_down_pb1_oracle_sha256": shared_down_oracle_sha256,
                "shared_gate_candidate_sha256": shared_gate_candidate_sha256,
                "shared_gate_warm_sha256": shared_gate_warm_sha256,
                "shared_gate_pb1_oracle_sha256": shared_gate_oracle_sha256,
                "shared_exact_match": shared_exact_match,
                "shared_down_max_abs_error": shared_down_max_abs_error,
                "shared_gate_max_abs_error": shared_gate_max_abs_error,
                "complete_candidate_sha256": complete_candidate_sha256,
                "complete_pb1_oracle_sha256": complete_oracle_sha256,
                "complete_exact_match": complete_exact_match,
                "complete_max_abs_error": complete_max_abs_error,
                "complete_candidate_receipt": {
                    "token_count": complete_candidate_receipt.token_count,
                    "top_k": complete_candidate_receipt.top_k,
                    "task_count": complete_candidate_receipt.task_count,
                    "launches": complete_candidate_receipt.launches,
                    "input_bytes_uploaded": complete_candidate_receipt.input_bytes_uploaded,
                    "device_input_bytes_gathered": complete_candidate_receipt.device_input_bytes_gathered,
                    "metadata_bytes_uploaded": complete_candidate_receipt.metadata_bytes_uploaded,
                    "output_bytes_read": complete_candidate_receipt.output_bytes_read,
                    "q2_q8": complete_candidate_receipt.q2_q8,
                    "q8_quantize_calls": complete_candidate_receipt.q8_quantize_calls,
                    "production_admission": complete_candidate_receipt.production_admission,
                },
                "routed_receipt": {
                    "launches": candidate_receipt.launches,
                    "packed_weight_bytes_uploaded": candidate_receipt.packed_weight_bytes_uploaded,
                    "packed_weight_cache_hits": candidate_receipt.packed_weight_cache_hits,
                    "input_bytes_uploaded": candidate_receipt.input_bytes_uploaded,
                    "metadata_bytes_uploaded": candidate_receipt.metadata_bytes_uploaded,
                    "output_bytes_read": candidate_receipt.output_bytes_read,
                    "elapsed_us": candidate_receipt.elapsed_us,
                    "shared_expert_composed": candidate_receipt.shared_expert_composed,
                    "production_admission": candidate_receipt.production_admission,
                },
                "shared_receipt": {
                    "launches": shared_candidate_receipt.launches,
                    "packed_weight_bytes_uploaded": shared_candidate_receipt.packed_weight_bytes_uploaded,
                    "packed_weight_cache_hits": shared_candidate_receipt.packed_weight_cache_hits,
                    "weight_staging_reuses": shared_candidate_receipt.weight_staging_reuses,
                    "scratch_reused": shared_candidate_receipt.scratch_reused,
                },
                "warm_timing_us": {
                    "routed_candidate": warm_candidate_receipt.elapsed_us,
                    "routed_pb1_loop": pb1_routed_elapsed_us,
                    "shared_candidate": shared_warm_elapsed_us,
                    "shared_pb1_loop": pb1_shared_elapsed_us,
                },
                "warm_receipts": {
                    "routed_weight_bytes_uploaded": warm_candidate_receipt.packed_weight_bytes_uploaded,
                    "routed_weight_cache_hits": warm_candidate_receipt.packed_weight_cache_hits,
                    "shared_weight_bytes_uploaded": shared_warm_receipt.packed_weight_bytes_uploaded,
                    "shared_weight_cache_hits": shared_warm_receipt.packed_weight_cache_hits,
                    "shared_scratch_reused": shared_warm_receipt.scratch_reused,
                },
            }))?
        );
        if !passed {
            return Err("real-pack row-batch CUDA candidates did not preserve PB1 output".into());
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    probe::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen38_moe_row_batch_real_pack_probe requires Linux CUDA");
}
