//! Exact serial-control versus tiled PB4 prompt-prefill canary.

#[cfg(target_os = "linux")]
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    open_qwen35_q4_native_row_set_owner, Qwen35AdaptiveCompletionContract,
    Qwen35Q4CachedDecodeMode, Qwen35Q4NativeOwnerConfig, Qwen35Q4RowSetSessionExecution,
    Qwen35RuntimeActivation, QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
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
const MODEL_ID: &str = "qwen3_6_27b_q4_k_pure";
#[cfg(target_os = "linux")]
const BACKEND_ID: &str = "cuda";
#[cfg(target_os = "linux")]
const VOCAB_SIZE: usize = 248_320;
#[cfg(target_os = "linux")]
const PHYSICAL_WIDTH: usize = 4;
#[cfg(target_os = "linux")]
const DEFAULT_PREFIX_ROWS: usize = 32;
#[cfg(target_os = "linux")]
const DEFAULT_SUFFIX_ROWS: usize = 257;

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q4_tiled_prompt_batch_canary_requires_linux_cuda");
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
            if receipt["ok"].as_bool() != Some(true) {
                std::process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("q4_tiled_prompt_batch_canary_failed:{error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<Value, String> {
    let runtime_payload_path = PathBuf::from(required_arg("--runtime-payload")?);
    let model_id = optional_arg("--model-id").unwrap_or_else(|| MODEL_ID.to_string());
    let prefix_rows = parse_usize_arg("--prefix-rows", DEFAULT_PREFIX_ROWS)?;
    let suffix_rows = parse_usize_arg("--suffix-rows", DEFAULT_SUFFIX_ROWS)?;
    if prefix_rows == 0 || suffix_rows == 0 {
        return Err(format!(
            "prompt_shape_invalid:prefix={prefix_rows}:suffix={suffix_rows}"
        ));
    }
    let runtime_payload = fs::read(&runtime_payload_path).map_err(|error| {
        format!(
            "runtime_payload_read:{}:{error}",
            runtime_payload_path.display()
        )
    })?;
    let prompts = deterministic_prompts(prefix_rows, suffix_rows);
    let completion = Qwen35AdaptiveCompletionContract::from_json("{}", 1, VOCAB_SIZE)?;

    env::remove_var("LOKAI_Q4_ROW_SET_BATCHED_PROMPT");
    env::remove_var("LOKAI_Q4_ROW_SET_BATCHED_PROMPT_FULL_ATTENTION_ROWS4");
    let control_open_started = Instant::now();
    let control_owner = open_owner(&runtime_payload, &model_id, "q4_tiled_prompt_control")?;
    let control_open_us = elapsed_us(control_open_started);
    let mut control_worker = control_owner.into_bounded_worker();
    let control_started = Instant::now();
    let control = control_worker.execute(
        &prompts,
        completion.clone(),
        1,
        Qwen35Q4CachedDecodeMode::ExactF32,
    )?;
    let control_wall_us = elapsed_us(control_started);
    drop(control_worker);

    env::set_var("LOKAI_Q4_ROW_SET_BATCHED_PROMPT", "1");
    env::set_var("LOKAI_Q4_ROW_SET_BATCHED_PROMPT_FULL_ATTENTION_ROWS4", "1");
    let candidate_open_started = Instant::now();
    let candidate_owner = open_owner(&runtime_payload, &model_id, "q4_tiled_prompt_candidate")?;
    let candidate_open_us = elapsed_us(candidate_open_started);
    let mut candidate_worker = candidate_owner.into_bounded_worker();
    let candidate_started = Instant::now();
    let candidate =
        candidate_worker.execute(&prompts, completion, 1, Qwen35Q4CachedDecodeMode::ExactF32)?;
    let candidate_wall_us = elapsed_us(candidate_started);

    let row_checks = compare_rows(&control, &candidate);
    let exact = row_checks
        .iter()
        .all(|row| row["exact"].as_bool() == Some(true));
    let batch = candidate.receipt["waves"][0]["execution"]["independent_prompt_batch"].clone();
    let tile_count = batch["tile_count"].as_u64().unwrap_or(0);
    let tiled = batch["tiled"].as_bool() == Some(true);
    let applied = batch["applied"].as_bool() == Some(true);
    let residual_rows = batch["residual_sequence_prompt_rows"]
        .as_array()
        .map(|rows| rows.iter().filter_map(Value::as_u64).sum::<u64>())
        .unwrap_or(u64::MAX);
    let suffix_lengths = prompts
        .iter()
        .map(|prompt| prompt.len() - prefix_rows)
        .collect::<Vec<_>>();
    let expected_tiles = suffix_lengths.iter().copied().min().unwrap_or(0) / 256;
    let expected_tiled = expected_tiles > 1;
    let expected_residual_rows = suffix_lengths
        .iter()
        .map(|rows| rows.saturating_sub(expected_tiles * 256))
        .sum::<usize>();
    let batch_contract = applied
        && tiled == expected_tiled
        && tile_count == expected_tiles as u64
        && residual_rows == expected_residual_rows as u64
        && batch["sequence_count"].as_u64() == Some(PHYSICAL_WIDTH as u64);
    let faster = candidate_wall_us < control_wall_us;
    let ok = exact && batch_contract && faster;

    Ok(json!({
        "schema_version": "lokai.qwen35.q4_tiled_prompt_batch_canary.v1",
        "ok": ok,
        "model_id": model_id,
        "backend_id": BACKEND_ID,
        "prompt_shape": {
            "physical_width": PHYSICAL_WIDTH,
            "shared_prefix_rows": prefix_rows,
            "suffix_rows": suffix_lengths,
            "total_physical_prompt_rows": prompts.iter().map(Vec::len).sum::<usize>(),
        },
        "control": {
            "mode": "shared_prefix_then_serial_suffixes",
            "open_us": control_open_us,
            "wall_us": control_wall_us,
            "receipt": control.receipt,
        },
        "candidate": {
            "mode": "shared_prefix_then_tiled_pb4_suffixes",
            "open_us": candidate_open_us,
            "wall_us": candidate_wall_us,
            "receipt": candidate.receipt,
        },
        "exact": exact,
        "batch_contract": batch_contract,
        "candidate_faster": faster,
        "wall_speedup": if candidate_wall_us == 0 {
            0.0
        } else {
            control_wall_us as f64 / candidate_wall_us as f64
        },
        "independent_prompt_batch": batch,
        "row_checks": row_checks,
        "runtime_payload_path": runtime_payload_path,
        "runtime_payload_sha256": sha256_hex(&runtime_payload),
        "python_used": false,
        "torch_used": false,
        "monolith_callback": false,
        "production_admission": false,
    }))
}

#[cfg(target_os = "linux")]
fn open_owner(
    runtime_payload: &[u8],
    model_id: &str,
    stream_label: &str,
) -> Result<lokai_model_qwen36::Qwen35Q4NativeRowSetOwner, String> {
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
        "model_id": model_id,
        "backend_id": BACKEND_ID,
        "runtime_path_id": "qwen3_5_hybrid.q4.cuda.tiled_prompt_batch_canary",
        "runtime_payload_sha256": hex_digest(&payload_sha256),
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
    open_qwen35_q4_native_row_set_owner(
        activation,
        Qwen35Q4NativeOwnerConfig {
            cuda_architecture: binding.cuda_architecture,
            component_artifact: binding.component_artifact,
            component_sha256: hex_digest(&binding.component_sha256),
            body_variant,
            cache_capacity_rows: binding.cache_capacity_rows,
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
    )
}

#[cfg(target_os = "linux")]
fn deterministic_prompts(prefix_rows: usize, suffix_rows: usize) -> Vec<Vec<u32>> {
    let prefix = (0..prefix_rows)
        .map(|index| 1000 + (index as u32 % 97))
        .collect::<Vec<_>>();
    (0..PHYSICAL_WIDTH)
        .map(|row| {
            let mut prompt = prefix.clone();
            prompt.extend(
                (0..suffix_rows + row).map(|index| {
                    10_000 + ((row * 997 + index * 31) % (VOCAB_SIZE - 10_000)) as u32
                }),
            );
            prompt
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn compare_rows(
    control: &Qwen35Q4RowSetSessionExecution,
    candidate: &Qwen35Q4RowSetSessionExecution,
) -> Vec<Value> {
    control
        .rows
        .iter()
        .zip(&candidate.rows)
        .map(|(left, right)| {
            let token_ids_exact = left.generated_token_ids == right.generated_token_ids;
            let topk_ids_exact = left.token_trace.len() == right.token_trace.len()
                && left
                    .token_trace
                    .iter()
                    .zip(&right.token_trace)
                    .all(|(a, b)| a.topk_ids == b.topk_ids);
            let max_abs_topk_error = left
                .token_trace
                .iter()
                .zip(&right.token_trace)
                .flat_map(|(a, b)| a.topk_values.iter().zip(&b.topk_values))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let trace_exact = left.token_trace.len() == right.token_trace.len()
                && left
                    .token_trace
                    .iter()
                    .zip(&right.token_trace)
                    .all(|(a, b)| {
                        a.token_id == b.token_id
                            && a.topk_ids == b.topk_ids
                            && a.nonfinite_count == b.nonfinite_count
                            && a.topk_values.len() == b.topk_values.len()
                            && a.topk_values
                                .iter()
                                .zip(&b.topk_values)
                                .all(|(x, y)| x.to_bits() == y.to_bits())
                    });
            json!({
                "row": left.row,
                "token_ids_exact": token_ids_exact,
                "topk_ids_exact": topk_ids_exact,
                "topk_trace_exact_bits": trace_exact,
                "max_abs_topk_error": max_abs_topk_error,
                "exact": token_ids_exact && trace_exact,
                "control_token_ids": left.generated_token_ids,
                "candidate_token_ids": right.generated_token_ids,
                "control_topk_ids": left.token_trace.iter().map(|trace| &trace.topk_ids).collect::<Vec<_>>(),
                "candidate_topk_ids": right.token_trace.iter().map(|trace| &trace.topk_ids).collect::<Vec<_>>(),
                "control_topk_value_bits": left.token_trace.iter().map(|trace| trace.topk_values.iter().map(|value| format!("{:08x}", value.to_bits())).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "candidate_topk_value_bits": right.token_trace.iter().map(|trace| trace.topk_values.iter().map(|value| format!("{:08x}", value.to_bits())).collect::<Vec<_>>()).collect::<Vec<_>>(),
            })
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn parse_usize_arg(name: &str, default: usize) -> Result<usize, String> {
    optional_arg(name)
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("argument_invalid:{name}:{value}:{error}"))
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

#[cfg(target_os = "linux")]
fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

#[cfg(target_os = "linux")]
fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(target_os = "linux")]
fn hex_digest(value: &[u8]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(target_os = "linux")]
fn required_arg(name: &str) -> Result<String, String> {
    optional_arg(name).ok_or_else(|| format!("missing_argument:{name}"))
}

#[cfg(target_os = "linux")]
fn optional_arg(name: &str) -> Option<String> {
    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == name {
            return args.next();
        }
    }
    None
}
