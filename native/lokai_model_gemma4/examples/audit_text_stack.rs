use lokai_model_gemma4::Gemma4CpuTextStack;
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn f32_array(value: Option<&Value>, label: &str) -> Result<Vec<f32>, String> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{label}:missing_array"))?
        .iter()
        .map(|item| {
            let value =
                item.as_f64()
                    .ok_or_else(|| format!("{label}:non_numeric_value"))? as f32;
            if !value.is_finite() {
                return Err(format!("{label}:non_finite_value"));
            }
            Ok(value)
        })
        .collect()
}

fn usize_field(value: &Value, key: &str) -> Result<usize, String> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .ok_or_else(|| format!("{key}:missing_u64"))
}

fn usize_array(value: Option<&Value>, label: &str) -> Result<Vec<usize>, String> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{label}:missing_array"))?
        .iter()
        .map(|item| {
            item.as_u64()
                .map(|value| value as usize)
                .ok_or_else(|| format!("{label}:non_u64_value"))
        })
        .collect()
}

fn run() -> Result<Value, String> {
    let mut args = env::args().skip(1);
    let bindings = args.next().ok_or(
        "usage:audit_text_stack <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let bridge_plan = args.next().ok_or(
        "usage:audit_text_stack <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let pack_dir = args.next().ok_or(
        "usage:audit_text_stack <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let request_path = args.next().ok_or(
        "usage:audit_text_stack <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let repeat = args
        .next()
        .map(|value| value.parse::<usize>().map_err(|error| error.to_string()))
        .transpose()?
        .unwrap_or(2);
    if repeat == 0 || args.next().is_some() {
        return Err("repeat_must_be_positive_and_no_extra_arguments_allowed".to_string());
    }
    let request: Value = serde_json::from_slice(
        &fs::read(Path::new(&request_path)).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let layer_sequence = usize_array(request.get("layer_sequence"), "layer_sequence")?;
    let hidden = f32_array(request.get("hidden"), "hidden")?;
    let per_layer_inputs = f32_array(
        request.get("per_layer_inputs_flat"),
        "per_layer_inputs_flat",
    )?;
    let seq_len = usize_field(&request, "seq_len")?;
    let layer_count = usize_field(&request, "layer_count")?;
    let layer_width = usize_field(&request, "layer_width")?;
    let rms_eps = request
        .get("rms_eps")
        .and_then(Value::as_f64)
        .unwrap_or(1e-6) as f32;
    let expected = request
        .get("expected_output_flat")
        .map(|value| f32_array(Some(value), "expected_output_flat"))
        .transpose()?;
    let tolerance = request
        .get("tolerance")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;

    let open_started = Instant::now();
    let stack = Gemma4CpuTextStack::open(&bindings, &bridge_plan, &pack_dir, &layer_sequence)
        .map_err(|error| error.to_string())?;
    let open_elapsed_ms = open_started.elapsed().as_secs_f64() * 1000.0;
    let mut executions = Vec::with_capacity(repeat);
    let mut first_output: Option<Vec<f32>> = None;
    let mut repeated_exact = true;
    let mut max_abs_diff = 0.0f32;
    for ordinal in 0..repeat {
        let receipt = stack
            .forward(
                &hidden,
                &per_layer_inputs,
                seq_len,
                layer_count,
                layer_width,
                rms_eps,
            )
            .map_err(|error| error.to_string())?;
        if let Some(first) = &first_output {
            repeated_exact &= *first == receipt.output_flat;
        } else {
            first_output = Some(receipt.output_flat.clone());
        }
        if let Some(expected) = &expected {
            if expected.len() != receipt.output_flat.len() {
                return Err(format!(
                    "expected_output_len_mismatch:{}!={}",
                    expected.len(),
                    receipt.output_flat.len()
                ));
            }
            max_abs_diff = expected
                .iter()
                .zip(receipt.output_flat.iter())
                .map(|(left, right)| (*left - *right).abs())
                .fold(max_abs_diff, f32::max);
        }
        executions.push(json!({
            "ordinal": ordinal,
            "elapsed_ms": receipt.elapsed_ms,
            "output_flat": receipt.output_flat,
            "shared_kv_store_layers": receipt.shared_kv_store_layers,
            "shared_kv_reuse_events": receipt.shared_kv_reuse_events,
            "stage_summaries": receipt.stage_summaries,
        }));
    }
    let oracle_match = expected.is_none() || max_abs_diff <= tolerance;
    Ok(json!({
        "schema_version": "lokai.gemma4.model-owned-cpu-text-stack-audit.v1",
        "ok": repeated_exact && oracle_match,
        "status": if repeated_exact && oracle_match { "passed_fail_closed" } else { "failed" },
        "execution_owner": "lokai_model_gemma4",
        "monolith_loaded": false,
        "python_loaded": false,
        "torch_loaded": false,
        "bindings_json_path": bindings,
        "bridge_plan_path": bridge_plan,
        "pack_dir": pack_dir,
        "request_path": request_path,
        "layer_sequence": stack.layer_sequence(),
        "repeat": repeat,
        "open_elapsed_ms": open_elapsed_ms,
        "repeated_exact": repeated_exact,
        "oracle_present": expected.is_some(),
        "oracle_max_abs_diff": max_abs_diff,
        "oracle_tolerance": tolerance,
        "oracle_match": oracle_match,
        "retained_source_bytes": stack.retained_source_bytes(),
        "executions": executions,
        "execution_ready": false,
        "route_allowed": false,
        "promotion_allowed": false,
        "remaining_boundary": "full_text_session_final_norm_output_head_and_cached_decode_not_yet_single_owner",
    }))
}

fn main() {
    match run() {
        Ok(receipt) => {
            println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
            if receipt.get("ok").and_then(Value::as_bool) != Some(true) {
                std::process::exit(2);
            }
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
