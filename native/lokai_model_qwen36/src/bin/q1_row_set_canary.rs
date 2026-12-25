//! Exact PB1-control versus capability-bounded block-major Bonsai Q1 body canary.

#[cfg(target_os = "linux")]
use lokai_backend_cuda::q1_token_body_contract::{
    Q1_TOKEN_BODY_BLOCK_COUNT, Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
};
#[cfg(target_os = "linux")]
use lokai_backend_cuda::q1_token_body_session::Q1TokenBodyExecutionReceipt;
#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    open_qwen35_q1_row_set_body_for_validation, Qwen35Q1RowSetBodyRuntime,
    Qwen35Q1RowSetExecutionReceipt, Qwen35RuntimeActivation,
    QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
};
#[cfg(target_os = "linux")]
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use sha2::{Digest, Sha256};
#[cfg(target_os = "linux")]
use std::env;
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(target_os = "linux")]
const MODEL_ID: &str = "prism_bonsai_27b_q1_0_g128";
#[cfg(target_os = "linux")]
const BACKEND_ID: &str = "cuda";
#[cfg(target_os = "linux")]
const RUNTIME_PATH_ID: &str = "qwen3_5_hybrid.q1.cuda";
#[cfg(target_os = "linux")]
const HIDDEN_SIZE: usize = 5_120;

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q1_row_set_canary_requires_linux_cuda");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
fn main() {
    match run() {
        Ok(receipt) => {
            let encoded = serde_json::to_string_pretty(&receipt).expect("serialize receipt");
            if let Some(path) = optional_arg("--out") {
                fs::write(path, format!("{encoded}\n")).expect("write receipt");
            }
            println!("{encoded}");
            if !receipt.get("ok").and_then(Value::as_bool).unwrap_or(false) {
                std::process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("q1_row_set_canary_failed:{error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<Value, String> {
    let qualified_profile = optional_arg("--qualified-profile")
        .map(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(true);
    if qualified_profile {
        apply_qualified_q1_body_profile();
    }
    let paired_ffn = optional_arg("--paired-ffn")
        .map(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);
    if paired_ffn {
        std::env::set_var("LOKAI_Q1_ROW_SET_PAIRED_FFN", "1");
    }
    let runtime_payload_path = PathBuf::from(required_arg("--runtime-payload")?);
    let runtime_payload =
        fs::read(&runtime_payload_path).map_err(|error| format!("runtime_payload_read:{error}"))?;
    let row_count = optional_arg("--rows")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("row_count_invalid:{value}:{error}"))
        })
        .transpose()?
        .unwrap_or(2);
    let steps = optional_arg("--steps")
        .map(|value| {
            value
                .parse::<u64>()
                .map_err(|error| format!("step_count_invalid:{value}:{error}"))
        })
        .transpose()?
        .unwrap_or(1);
    if steps == 0 {
        return Err("step_count_zero".into());
    }
    let execution_order =
        optional_arg("--order").unwrap_or_else(|| "control-candidate".to_string());
    if !matches!(
        execution_order.as_str(),
        "control-candidate" | "candidate-control"
    ) {
        return Err(format!("execution_order_invalid:{execution_order}"));
    }
    let hidden_rows = (0..row_count).map(deterministic_hidden).collect::<Vec<_>>();
    let warmup = run_candidate(&runtime_payload, row_count, 1, &hidden_rows)?;
    let warmup_wall_us = warmup.0;
    drop(warmup);

    let (control, candidate) = if execution_order == "control-candidate" {
        let control = run_control(&runtime_payload, row_count, steps, &hidden_rows)?;
        let candidate = run_candidate(&runtime_payload, row_count, steps, &hidden_rows)?;
        (control, candidate)
    } else {
        let candidate = run_candidate(&runtime_payload, row_count, steps, &hidden_rows)?;
        let control = run_control(&runtime_payload, row_count, steps, &hidden_rows)?;
        (control, candidate)
    };
    let (control_wall_us, control_receipts, control_outputs, control_receipt) = control;
    let (candidate_wall_us, candidate_execution, candidate_outputs, candidate_receipt) = candidate;

    let row_checks = control_outputs
        .iter()
        .zip(&candidate_outputs)
        .enumerate()
        .map(|(row, (control, candidate))| {
            let bitwise_exact = control
                .iter()
                .zip(candidate)
                .all(|(left, right)| left.to_bits() == right.to_bits());
            let max_abs_error = control
                .iter()
                .zip(candidate)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            json!({
                "row": row,
                "bitwise_exact": bitwise_exact,
                "max_abs_error": max_abs_error,
                "control_sha256": f32_sha256(control),
                "candidate_sha256": f32_sha256(candidate),
            })
        })
        .collect::<Vec<_>>();
    let bitwise_exact = row_checks
        .iter()
        .all(|row| row["bitwise_exact"].as_bool() == Some(true));
    let aggregate = candidate_execution.aggregate;
    let group4_ffn = candidate_receipt["q1_q8_backend"]["row_set_group4_ffn"]["enabled"]
        .as_bool()
        .unwrap_or(false);
    let expected_kernel_launches = expected_launches(row_count as u64, paired_ffn, group4_ffn);
    let aggregate_contract = aggregate.rows_executed == row_count as u64
        && aggregate.component_entry_count == 1
        && aggregate.completion_count == 1
        && aggregate.sequential_pb1_fallback_count == 0
        && aggregate.kernel_launch_count == expected_kernel_launches
        && aggregate.host_submission_count == expected_kernel_launches
        && candidate_execution.executions == steps
        && aggregate.shared_weight_row_reuses > 0
        && aggregate.shared_weight_row_reuses == aggregate.host_stage_returns_avoided
        && aggregate.static_plan_reuses == (row_count as u64 - 1).saturating_mul(64);
    let ok = bitwise_exact && aggregate_contract;

    Ok(json!({
        "schema_version": "lokai.qwen35.q1_row_set_canary.v1",
        "ok": ok,
        "row_count": row_count,
        "steps": steps,
        "leg_order": execution_order,
        "qualified_q1_body_profile": qualified_profile,
        "paired_ffn_requested": paired_ffn,
        "group4_ffn_effective": group4_ffn,
        "expected_kernel_launches": expected_kernel_launches,
        "unmeasured_activation_warmup": {
            "schedule": "block_major_row_set",
            "wall_us": warmup_wall_us,
        },
        "control_execution_order": "row_major_sequential_pb1",
        "candidate_execution_order": "block_major_row_set",
        "control_wall_us": control_wall_us,
        "candidate_wall_us": candidate_wall_us,
        "wall_speedup": if candidate_wall_us == 0 { 0.0 } else { control_wall_us as f64 / candidate_wall_us as f64 },
        "wall_reduction_percent": if control_wall_us == 0 { 0.0 } else { 100.0 * (control_wall_us as f64 - candidate_wall_us as f64) / control_wall_us as f64 },
        "bitwise_exact": bitwise_exact,
        "aggregate_contract": aggregate_contract,
        "aggregate": {
            "rows_executed": aggregate.rows_executed,
            "blocks_executed": aggregate.blocks_executed,
            "kernel_launch_count": aggregate.kernel_launch_count,
            "host_submission_count": aggregate.host_submission_count,
            "component_entry_count": aggregate.component_entry_count,
            "completion_count": aggregate.completion_count,
            "sequential_pb1_fallback_count": aggregate.sequential_pb1_fallback_count,
            "shared_weight_row_reuses": aggregate.shared_weight_row_reuses,
            "static_plan_reuses": aggregate.static_plan_reuses,
            "host_stage_returns_avoided": aggregate.host_stage_returns_avoided,
            "elapsed_us": aggregate.elapsed_us,
        },
        "control_row_elapsed_us": control_receipts.iter().map(|receipt| receipt.elapsed_us).collect::<Vec<_>>(),
        "candidate_row_elapsed_us": candidate_execution.rows.iter().map(|receipt| receipt.elapsed_us).collect::<Vec<_>>(),
        "row_checks": row_checks,
        "control_runtime": control_receipt,
        "candidate_runtime": candidate_receipt,
        "runtime_payload_path": runtime_payload_path,
        "runtime_payload_sha256": hex_sha256(Sha256::digest(&runtime_payload).into()),
    }))
}

#[cfg(target_os = "linux")]
fn expected_launches(rows: u64, paired_ffn: bool, group4_ffn: bool) -> u64 {
    let ungrouped = rows * Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT;
    if !paired_ffn {
        return ungrouped;
    }
    let paired = ungrouped - Q1_TOKEN_BODY_BLOCK_COUNT * rows;
    if group4_ffn {
        paired - Q1_TOKEN_BODY_BLOCK_COUNT * 5 * (rows / 4)
    } else {
        paired
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn launch_contract_counts_group4_and_pair_tails() {
        assert_eq!(expected_launches(4, false, false), 2560);
        assert_eq!(expected_launches(4, true, false), 2304);
        assert_eq!(expected_launches(2, true, true), 1152);
        assert_eq!(expected_launches(4, true, true), 1984);
        assert_eq!(expected_launches(6, true, true), 3136);
        assert_eq!(expected_launches(12, true, true), 5952);
    }
}

#[cfg(target_os = "linux")]
fn apply_qualified_q1_body_profile() {
    for key in [
        "LOKAI_Q1_DECODE_FLAT_ROW_PAIR_F32_PROJECTION",
        "LOKAI_Q1_FULL_APPEND_KV_PARALLEL",
        "LOKAI_Q1_FULL_QUERY_PARALLEL",
        "LOKAI_Q1_Q8_FFN_SPLIT_K4_PAIR",
        "LOKAI_Q1_Q8_FFN_SPLIT_K4_DOWN",
        "LOKAI_Q1_Q8_FFN_SPLIT_K4_PACKED_FACTORS",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_INPUT",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OUTPUT",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_PACKED_FACTORS",
        "LOKAI_Q1_DECODE_FUSED_FFN_NORM_Q8",
        "LOKAI_Q1_Q8_FFN_SPLIT_K4_VECTOR_ACTIVATION",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_VECTOR_ACTIVATION",
        "LOKAI_Q1_DECODE_FUSED_ATTENTION_NORM_Q8",
        "LOKAI_Q1_LINEAR_RECURRENT_SHARED_QK_UPDATE_OUTPUT",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OCCUPANCY10",
        "LOKAI_Q1_Q8_FFN_PAIR_OCCUPANCY12",
        "LOKAI_Q1_LINEAR_RECURRENT_PARALLEL_STATE",
        "LOKAI_Q1_DECODE_STATIC_ATTENTION_INPUT",
    ] {
        std::env::set_var(key, "1");
    }
}

#[cfg(target_os = "linux")]
type ControlLeg = (u64, Vec<Q1TokenBodyExecutionReceipt>, Vec<Vec<f32>>, Value);

#[cfg(target_os = "linux")]
fn run_control(
    runtime_payload: &[u8],
    row_count: usize,
    steps: u64,
    hidden_rows: &[Vec<f32>],
) -> Result<ControlLeg, String> {
    let mut runtime = open_row_set(runtime_payload, row_count, "q1_row_set_control")?;
    seed_rows(&mut runtime, hidden_rows)?;
    let started = Instant::now();
    let mut receipts = Vec::with_capacity(row_count.saturating_mul(steps as usize));
    for step in 0..steps {
        receipts.extend(runtime.execute_sequential_control_for_validation(&vec![step; row_count])?);
    }
    runtime.synchronize("q1_row_set_control_complete")?;
    let wall_us = elapsed_us(started);
    let outputs = materialize_rows(&runtime, row_count)?;
    let receipt = runtime.receipt();
    Ok((wall_us, receipts, outputs, receipt))
}

#[cfg(target_os = "linux")]
type CandidateLeg = (u64, Qwen35Q1RowSetExecutionReceipt, Vec<Vec<f32>>, Value);

#[cfg(target_os = "linux")]
fn run_candidate(
    runtime_payload: &[u8],
    row_count: usize,
    steps: u64,
    hidden_rows: &[Vec<f32>],
) -> Result<CandidateLeg, String> {
    let mut runtime = open_row_set(runtime_payload, row_count, "q1_row_set_candidate")?;
    seed_rows(&mut runtime, hidden_rows)?;
    let started = Instant::now();
    let mut execution = None;
    for step in 0..steps {
        execution = Some(runtime.execute_cached(&vec![step; row_count])?);
    }
    let execution = execution.ok_or_else(|| "q1_row_set_candidate_no_execution".to_string())?;
    runtime.synchronize("q1_row_set_candidate_complete")?;
    let wall_us = elapsed_us(started);
    let outputs = materialize_rows(&runtime, row_count)?;
    let receipt = runtime.receipt();
    Ok((wall_us, execution, outputs, receipt))
}

#[cfg(target_os = "linux")]
fn open_row_set(
    runtime_payload: &[u8],
    row_count: usize,
    stream_label: &str,
) -> Result<Qwen35Q1RowSetBodyRuntime, String> {
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "runtime_payload_sha256": hex_sha256(payload_sha256),
    }))
    .map_err(|error| format!("phase_a_contract_serialize:{error}"))?;
    let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
    let activation = Qwen35RuntimeActivation::open(
        MODEL_ID,
        BACKEND_ID,
        1,
        &phase_a,
        phase_a_sha256,
        runtime_payload,
    )
    .map_err(|error| format!("runtime_activation:{error}"))?;
    open_qwen35_q1_row_set_body_for_validation(activation, row_count, stream_label)
}

#[cfg(target_os = "linux")]
fn deterministic_hidden(row: usize) -> Vec<f32> {
    (0..HIDDEN_SIZE)
        .map(|column| {
            let value = ((row + 1) * 17 + column * 13) % 257;
            (value as f32 - 128.0) / 257.0
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn seed_rows(
    runtime: &mut Qwen35Q1RowSetBodyRuntime,
    hidden_rows: &[Vec<f32>],
) -> Result<(), String> {
    for (row, hidden) in hidden_rows.iter().enumerate() {
        runtime.seed_hidden(row, hidden)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn materialize_rows(
    runtime: &Qwen35Q1RowSetBodyRuntime,
    row_count: usize,
) -> Result<Vec<Vec<f32>>, String> {
    (0..row_count)
        .map(|row| runtime.materialize_final_hidden_for_validation(row))
        .collect()
}

#[cfg(target_os = "linux")]
fn f32_sha256(values: &[f32]) -> String {
    let mut digest = Sha256::new();
    for value in values {
        digest.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

#[cfg(target_os = "linux")]
fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

#[cfg(target_os = "linux")]
fn hex_sha256(value: [u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(target_os = "linux")]
fn required_arg(name: &str) -> Result<String, String> {
    optional_arg(name).ok_or_else(|| format!("required_argument_missing:{name}"))
}

#[cfg(target_os = "linux")]
fn optional_arg(name: &str) -> Option<String> {
    let mut arguments = env::args();
    while let Some(argument) = arguments.next() {
        if argument == name {
            return arguments.next();
        }
    }
    None
}
