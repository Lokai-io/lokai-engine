#[cfg(target_os = "linux")]
mod probe {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        packed_linear_source_identity, plan_packed_linear, CudaPackedLinearBinding,
        CudaPackedLinearFormat, CudaPackedQ2GatedFfnSource,
    };
    use lokai_backend_cuda::qwen4exp_moe_row_batch::plan_qwen4exp_moe_row_batch;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::error::Error;

    const HIDDEN: usize = 128;
    const INTERMEDIATE: usize = 128;

    struct ExpertWeights {
        gate: Vec<u8>,
        up: Vec<u8>,
        down: Vec<u8>,
    }

    fn q2_matrix(rows: usize, cols: usize, scale_f16: u16, code: u8) -> Vec<u8> {
        assert_eq!(cols % 64, 0);
        assert!(code < 4);
        let packed = code | (code << 2) | (code << 4) | (code << 6);
        let mut output = Vec::with_capacity(rows * (cols / 64) * 18);
        for _ in 0..rows * (cols / 64) {
            output.extend_from_slice(&scale_f16.to_le_bytes());
            output.extend(std::iter::repeat_n(packed, 16));
        }
        output
    }

    fn source(weights: &ExpertWeights) -> CudaPackedQ2GatedFfnSource<'_> {
        CudaPackedQ2GatedFfnSource {
            gate_packed_weight: &weights.gate,
            up_packed_weight: &weights.up,
            down_packed_weight: &weights.down,
        }
    }

    fn f32_sha256(values: &[f32]) -> String {
        let mut hasher = Sha256::new();
        for value in values {
            hasher.update(value.to_bits().to_le_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let experts = [
            ExpertWeights {
                gate: q2_matrix(INTERMEDIATE, HIDDEN, 0x3c00, 2),
                up: q2_matrix(INTERMEDIATE, HIDDEN, 0x3800, 2),
                down: q2_matrix(HIDDEN, INTERMEDIATE, 0x3400, 2),
            },
            ExpertWeights {
                gate: q2_matrix(INTERMEDIATE, HIDDEN, 0x3800, 2),
                up: q2_matrix(INTERMEDIATE, HIDDEN, 0x3c00, 2),
                down: q2_matrix(HIDDEN, INTERMEDIATE, 0x3800, 0),
            },
            ExpertWeights {
                gate: q2_matrix(INTERMEDIATE, HIDDEN, 0x3400, 0),
                up: q2_matrix(INTERMEDIATE, HIDDEN, 0x3800, 2),
                down: q2_matrix(HIDDEN, INTERMEDIATE, 0x3c00, 2),
            },
        ];
        let routing_scores = [0.7f32, 0.3, 0.4, 0.6];
        let expert_indices = [0usize, 1, 1, 2];
        let plan =
            plan_qwen4exp_moe_row_batch(2, experts.len(), 2, &routing_scores, &expert_indices)?;
        let grouped_sources = plan
            .grouped_expert_indices
            .iter()
            .map(|expert| source(&experts[*expert]))
            .collect::<Vec<_>>();
        let mut input = vec![0.01f32; HIDDEN];
        input.extend((0..HIDDEN).map(|index| if index % 2 == 0 { 0.02 } else { -0.005 }));

        let gate_plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            1,
            HIDDEN,
            INTERMEDIATE,
            1.0,
            0.0,
        )?;
        let down_plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            1,
            INTERMEDIATE,
            HIDDEN,
            1.0,
            0.0,
        )?;
        let binding =
            CudaPackedLinearBinding::bind_with_device_weight_cache("compute_86", 64 * 1024 * 1024)?;
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_MOE_WMMA16_EXPERT_ROWS", "0");
        let (task_output, task_receipt) = binding
            .execute_sparse_moe_row_tasks_host_q2_q8_for_validation(
                gate_plan,
                down_plan,
                &grouped_sources,
                &input,
                &plan,
            )?
            .ok_or("row-task CUDA candidate was unavailable")?;
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_MOE_WMMA16_EXPERT_ROWS", "1");
        let (wmma_output, wmma_receipt) = binding
            .execute_sparse_moe_row_tasks_host_q2_q8_for_validation(
                gate_plan,
                down_plan,
                &grouped_sources,
                &input,
                &plan,
            )?
            .ok_or("WMMA16 row-task CUDA candidate was unavailable")?;
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_MOE_WMMA16_EXPERT_ROWS", "0");
        let wmma_max_abs_error = wmma_output
            .iter()
            .zip(&task_output)
            .map(|(candidate, control)| (candidate - control).abs())
            .fold(0.0f32, f32::max);
        let wmma_sha256 = f32_sha256(&wmma_output);
        let q2_q8_control_sha256 = f32_sha256(&task_output);
        let wmma_exact = wmma_sha256 == q2_q8_control_sha256 && wmma_max_abs_error == 0.0;

        let mut pb1_output = Vec::with_capacity(task_output.len());
        for row in 0..plan.token_count {
            let route = row * plan.top_k..(row + 1) * plan.top_k;
            let row_sources = expert_indices[route.clone()]
                .iter()
                .map(|expert| source(&experts[*expert]))
                .collect::<Vec<_>>();
            let (row_output, _) = binding
                .execute_q2_grouped_gated_ffn_pb1_host_for_validation(
                    gate_plan,
                    down_plan,
                    &row_sources,
                    &input[row * HIDDEN..(row + 1) * HIDDEN],
                    Some(&routing_scores[route]),
                    false,
                    true,
                    false,
                )?
                .ok_or("PB1 CUDA oracle was unavailable")?;
            pb1_output.extend(row_output);
        }
        let max_abs_error = task_output
            .iter()
            .zip(&pb1_output)
            .map(|(candidate, oracle)| (candidate - oracle).abs())
            .fold(0.0f32, f32::max);
        let candidate_sha256 = f32_sha256(&task_output);
        let oracle_sha256 = f32_sha256(&pb1_output);
        let exact_match = candidate_sha256 == oracle_sha256;
        let passed = wmma_exact;
        let source_identity = packed_linear_source_identity("compute_86")?;
        let source_sha256 = source_identity
            .source_sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();

        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen4exp.moe-row-batch-cuda-probe.v1",
                "status": if passed { "passed" } else { "failed" },
                "production_admission": false,
                "shared_expert_composed": task_receipt.shared_expert_composed,
                "source_identity": {
                    "architecture": source_identity.architecture,
                    "source_sha256": source_sha256,
                    "source_bytes": source_identity.source_bytes,
                    "cache_label": source_identity.cache_label,
                },
                "row_batch_plan": plan,
                "candidate_sha256": candidate_sha256,
                "q2_q8_control_sha256": q2_q8_control_sha256,
                "wmma_sha256": wmma_sha256,
                "wmma_exact": wmma_exact,
                "wmma_max_abs_error": wmma_max_abs_error,
                "pb1_oracle_sha256": oracle_sha256,
                "exact_match": exact_match,
                "max_abs_error": max_abs_error,
                "receipt": {
                    "token_count": task_receipt.token_count,
                    "top_k": task_receipt.top_k,
                    "task_count": task_receipt.task_count,
                    "launches": task_receipt.launches,
                    "packed_weight_bytes_uploaded": task_receipt.packed_weight_bytes_uploaded,
                    "packed_weight_cache_hits": task_receipt.packed_weight_cache_hits,
                    "input_bytes_uploaded": task_receipt.input_bytes_uploaded,
                    "metadata_bytes_uploaded": task_receipt.metadata_bytes_uploaded,
                    "output_bytes_read": task_receipt.output_bytes_read,
                    "elapsed_us": task_receipt.elapsed_us,
                    "q2_q8": task_receipt.q2_q8,
                    "wmma_elapsed_us": wmma_receipt.elapsed_us,
                    "shared_expert_composed": task_receipt.shared_expert_composed,
                    "production_admission": task_receipt.production_admission,
                },
            }))?
        );
        if !passed {
            return Err(
                "WMMA16 row-task CUDA candidate did not preserve Q2/Q8 control output".into(),
            );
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
    eprintln!("qwen4exp_moe_row_batch_cuda_probe requires Linux and CUDA");
}
