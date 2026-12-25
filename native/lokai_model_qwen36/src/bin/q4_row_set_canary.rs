//! Exact PB1-control versus block-major PB2-PB8 scheduling canary.

#[cfg(target_os = "linux")]
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    open_qwen35_q4_row_set_body_for_validation, Qwen35Q4NativeOwnerConfig,
    Qwen35Q4RowSetBodyRuntime, Qwen35RuntimeActivation, QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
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
const DEFAULT_MODEL_ID: &str = "qwen3_6_27b_q4_k_pure";
#[cfg(target_os = "linux")]
const BACKEND_ID: &str = "cuda";
#[cfg(target_os = "linux")]
const HIDDEN_SIZE: usize = 5_120;

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q4_row_set_canary_requires_linux_cuda");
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
            eprintln!("q4_row_set_canary_failed:{error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<Value, String> {
    let runtime_payload_path = PathBuf::from(required_arg("--runtime-payload")?);
    let model_id = optional_arg("--model-id").unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
    if !matches!(
        model_id.as_str(),
        "qwen3_6_27b_q4_k_pure" | "qwen3_8_27b_q4_k_pure"
    ) {
        return Err(format!("model_id_unsupported:{model_id}"));
    }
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
    let cache_capacity_rows = optional_arg("--cache-capacity-rows")
        .map(|value| {
            value
                .parse::<u64>()
                .map_err(|error| format!("cache_capacity_rows_invalid:{value}:{error}"))
        })
        .transpose()?;
    let execution_mode =
        optional_arg("--execution-mode").unwrap_or_else(|| "exact_cached_f32".to_string());
    let exact_f32 = match execution_mode.as_str() {
        "exact_cached_f32" => true,
        "cached_q8" => false,
        other => return Err(format!("execution_mode_invalid:{other}")),
    };
    let physical_tail = optional_arg("--physical-tail")
        .map(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);
    let hidden_rows = (0..row_count).map(deterministic_hidden).collect::<Vec<_>>();

    let mut control = open_row_set(
        &runtime_payload,
        &model_id,
        row_count,
        cache_capacity_rows,
        "q4_row_set_control",
    )?;
    seed_rows(&mut control, &hidden_rows)?;
    let control_started = Instant::now();
    let control_receipts =
        control.execute_sequential_control_for_validation(&vec![0; row_count], exact_f32)?;
    control.synchronize("q4_row_set_control_complete")?;
    let control_wall_us = elapsed_us(control_started);
    let control_outputs = materialize_rows(&control, row_count)?;
    let control_receipt = control.receipt();
    drop(control);

    let mut candidate = open_row_set(
        &runtime_payload,
        &model_id,
        row_count,
        cache_capacity_rows,
        "q4_row_set_candidate",
    )?;
    seed_rows(&mut candidate, &hidden_rows)?;
    let candidate_started = Instant::now();
    let candidate_execution =
        candidate.execute_cached(&vec![0; row_count], exact_f32, physical_tail)?;
    candidate.synchronize("q4_row_set_candidate_complete")?;
    let candidate_wall_us = elapsed_us(candidate_started);
    let candidate_outputs = materialize_rows(&candidate, row_count)?;
    let candidate_receipt = candidate.receipt();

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
    let aggregate_contract = aggregate.rows_executed == row_count as u64
        && aggregate.component_entry_count == 1
        && aggregate.completion_count == 1
        && aggregate.sequential_pb1_fallback_count == 0;
    let ok = bitwise_exact && aggregate_contract;

    Ok(json!({
        "schema_version": "lokai.qwen35.q4_row_set_canary.v1",
        "ok": ok,
        "model_id": model_id,
        "row_count": row_count,
        "cache_capacity_rows_override": cache_capacity_rows,
        "execution_mode": execution_mode,
        "physical_tail_requested": physical_tail,
        "control_execution_order": "row_major_sequential_pb1",
        "candidate_execution_order": "block_major_row_set",
        "control_wall_us": control_wall_us,
        "candidate_wall_us": candidate_wall_us,
        "wall_speedup": if candidate_wall_us == 0 { 0.0 } else { control_wall_us as f64 / candidate_wall_us as f64 },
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
            "device_copy_submission_count": aggregate.device_copy_submission_count,
            "physical_tail_blocks_executed": aggregate.physical_tail_blocks_executed,
            "shared_tail_launch_count": aggregate.shared_tail_launch_count,
            "shared_weight_row_reuses": aggregate.shared_weight_row_reuses,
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
fn open_row_set(
    runtime_payload: &[u8],
    model_id: &str,
    row_count: usize,
    cache_capacity_rows: Option<u64>,
    stream_label: &str,
) -> Result<Qwen35Q4RowSetBodyRuntime, String> {
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
        "model_id": model_id,
        "backend_id": BACKEND_ID,
        "runtime_path_id": "qwen3_5_hybrid.q4.cuda.row_set_canary",
        "runtime_payload_sha256": hex_sha256(payload_sha256),
    }))
    .map_err(|error| format!("phase_a_contract_serialize:{error}"))?;
    let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
    let activation = Qwen35RuntimeActivation::open(
        model_id,
        BACKEND_ID,
        1,
        &phase_a,
        phase_a_sha256,
        runtime_payload,
    )
    .map_err(|error| format!("runtime_activation:{error}"))?;
    let binding = activation
        .q4_runtime()
        .cloned()
        .ok_or_else(|| "q4_runtime_binding_missing".to_string())?;
    let body_variant = CudaQ4Q8BodyVariant::from_name(&binding.body_variant)?;
    open_qwen35_q4_row_set_body_for_validation(
        activation,
        Qwen35Q4NativeOwnerConfig {
            cuda_architecture: binding.cuda_architecture,
            component_artifact: binding.component_artifact,
            component_sha256: hex_sha256(binding.component_sha256),
            body_variant,
            cache_capacity_rows: cache_capacity_rows.unwrap_or(binding.cache_capacity_rows),
            primary_kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32,
            projection_threads: binding.projection_threads,
            rope_theta: binding.rope_theta,
            top_k: binding.top_k,
            rms_epsilon: binding.rms_epsilon,
            prompt_prefill_mode: binding.prompt_prefill_mode,
            input_rms_norm_mode: binding.input_rms_norm_mode,
            attention_input_mode: binding.attention_input_mode,
            output_head_mode: binding.output_head_mode,
            stream_label: stream_label.into(),
        },
        row_count,
    )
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
    runtime: &mut Qwen35Q4RowSetBodyRuntime,
    hidden_rows: &[Vec<f32>],
) -> Result<(), String> {
    for (row, hidden) in hidden_rows.iter().enumerate() {
        runtime.seed_hidden(row, hidden)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn materialize_rows(
    runtime: &Qwen35Q4RowSetBodyRuntime,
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
