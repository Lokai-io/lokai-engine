use lokai_model_gemma4::Gemma4CpuTokenTextSession;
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
            let parsed =
                item.as_f64()
                    .ok_or_else(|| format!("{label}:non_numeric_value"))? as f32;
            if !parsed.is_finite() {
                return Err(format!("{label}:non_finite_value"));
            }
            Ok(parsed)
        })
        .collect()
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

fn usize_field(value: &Value, key: &str) -> Result<usize, String> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .ok_or_else(|| format!("{key}:missing_u64"))
}

fn f32_field(value: &Value, key: &str, default: f32) -> Result<f32, String> {
    let parsed = value
        .get(key)
        .and_then(Value::as_f64)
        .map(|value| value as f32)
        .unwrap_or(default);
    if !parsed.is_finite() {
        return Err(format!("{key}:non_finite"));
    }
    Ok(parsed)
}

fn max_abs_diff(left: &[f32], right: &[f32], label: &str) -> Result<f32, String> {
    if left.len() != right.len() {
        return Err(format!(
            "{label}:length_mismatch:{}!={}",
            left.len(),
            right.len()
        ));
    }
    Ok(left
        .iter()
        .zip(right.iter())
        .map(|(left, right)| (*left - *right).abs())
        .fold(0.0f32, f32::max))
}

fn run() -> Result<Value, String> {
    let mut args = env::args().skip(1);
    let bindings = args.next().ok_or(
        "usage:audit_token_text_session <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let bridge_plan = args.next().ok_or(
        "usage:audit_token_text_session <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let pack_dir = args.next().ok_or(
        "usage:audit_token_text_session <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let request_path = args.next().ok_or(
        "usage:audit_token_text_session <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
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
    let token_ids = usize_array(request.get("token_ids"), "token_ids")?;
    let layer_sequence = usize_array(request.get("layer_sequence"), "layer_sequence")?;
    let expected_inputs = f32_array(request.get("hidden"), "hidden")?;
    let expected_per_layer = f32_array(
        request.get("per_layer_inputs_flat"),
        "per_layer_inputs_flat",
    )?;
    let expected_ids = usize_array(request.get("expected_topk_ids"), "expected_topk_ids")?;
    let expected_values = f32_array(request.get("expected_topk_values"), "expected_topk_values")?;
    let expected_final_hidden = f32_array(
        request.get("expected_final_hidden_summary"),
        "expected_final_hidden_summary",
    )?;
    let top_k = usize_field(&request, "top_k")?;
    let chunk_rows = usize_field(&request, "chunk_rows")?;
    let rms_eps = f32_field(&request, "rms_eps", 1e-6)?;
    let softcap = f32_field(&request, "softcap", 30.0)?;
    let input_tolerance = f32_field(&request, "tolerance", 0.0)?;
    let topk_tolerance = f32_field(&request, "topk_value_tolerance", 0.0)?;

    let open_started = Instant::now();
    let session =
        Gemma4CpuTokenTextSession::open(&bindings, &bridge_plan, &pack_dir, &layer_sequence)
            .map_err(|error| error.to_string())?;
    let open_elapsed_ms = open_started.elapsed().as_secs_f64() * 1000.0;
    let retained_source_bytes = session.retained_source_bytes();
    let prepared_inputs = session
        .prepare_token_ids(&token_ids, rms_eps)
        .map_err(|error| error.to_string())?;
    let input_max_abs_diff = max_abs_diff(
        &prepared_inputs.inputs_flat,
        &expected_inputs,
        "prepared_inputs",
    )?;
    let per_layer_input_max_abs_diff = max_abs_diff(
        &prepared_inputs.per_layer_inputs_flat,
        &expected_per_layer,
        "prepared_per_layer_inputs",
    )?;

    let mut executions = Vec::with_capacity(repeat);
    let mut first_ids: Option<Vec<usize>> = None;
    let mut first_values: Option<Vec<f32>> = None;
    let mut repeated_exact = true;
    let mut oracle_ids_match = true;
    let mut oracle_values_max_abs_diff = 0.0f32;
    let mut final_hidden_max_abs_diff = 0.0f32;
    for ordinal in 0..repeat {
        let receipt = session
            .forward_token_ids_topk(&token_ids, rms_eps, top_k, chunk_rows, softcap)
            .map_err(|error| error.to_string())?;
        if let (Some(ids), Some(values)) = (&first_ids, &first_values) {
            repeated_exact &= *ids == receipt.prepared.ids && *values == receipt.prepared.values;
        } else {
            first_ids = Some(receipt.prepared.ids.clone());
            first_values = Some(receipt.prepared.values.clone());
        }
        oracle_ids_match &= receipt.prepared.ids == expected_ids;
        oracle_values_max_abs_diff = oracle_values_max_abs_diff.max(max_abs_diff(
            &receipt.prepared.values,
            &expected_values,
            "topk_values",
        )?);
        final_hidden_max_abs_diff = final_hidden_max_abs_diff.max(max_abs_diff(
            &receipt.prepared.final_hidden_summary,
            &expected_final_hidden,
            "final_hidden_summary",
        )?);
        executions.push(json!({
            "ordinal": ordinal,
            "elapsed_ms": receipt.elapsed_ms,
            "input_prepare_elapsed_ms": receipt.input_prepare_elapsed_ms,
            "ids": receipt.prepared.ids,
            "values": receipt.prepared.values,
            "final_hidden_summary": receipt.prepared.final_hidden_summary,
            "stage_timings_ms": receipt.prepared.stage_timings_ms,
            "shared_kv_store_layers": receipt.prepared.shared_kv_store_layers,
            "shared_kv_reuse_event_count": receipt.prepared.shared_kv_reuse_events.len(),
        }));
    }

    let input_oracle_match =
        input_max_abs_diff <= input_tolerance && per_layer_input_max_abs_diff <= input_tolerance;
    let output_oracle_match = oracle_ids_match
        && oracle_values_max_abs_diff <= topk_tolerance
        && final_hidden_max_abs_diff <= topk_tolerance;
    let ok = input_oracle_match && output_oracle_match && repeated_exact;
    Ok(json!({
        "schema_version": "lokai.gemma4.model-owned-cpu-token-text-session-audit.v1",
        "ok": ok,
        "status": if ok { "passed_fail_closed" } else { "failed" },
        "execution_owner": "lokai_model_gemma4",
        "monolith_loaded": false,
        "python_loaded": false,
        "torch_loaded": false,
        "bindings_json_path": bindings,
        "bridge_plan_path": bridge_plan,
        "pack_dir": pack_dir,
        "request_path": request_path,
        "token_ids": token_ids,
        "layer_sequence": layer_sequence,
        "repeat": repeat,
        "open_elapsed_ms": open_elapsed_ms,
        "input_prepare_probe_elapsed_ms": prepared_inputs.elapsed_ms,
        "input_max_abs_diff": input_max_abs_diff,
        "per_layer_input_max_abs_diff": per_layer_input_max_abs_diff,
        "input_oracle_tolerance": input_tolerance,
        "input_oracle_match": input_oracle_match,
        "repeated_exact": repeated_exact,
        "oracle_ids_match": oracle_ids_match,
        "oracle_values_max_abs_diff": oracle_values_max_abs_diff,
        "final_hidden_max_abs_diff": final_hidden_max_abs_diff,
        "topk_oracle_tolerance": topk_tolerance,
        "output_oracle_match": output_oracle_match,
        "retained_source_bytes": retained_source_bytes,
        "executions": executions,
        "execution_ready": false,
        "route_allowed": false,
        "promotion_allowed": false,
        "remaining_boundary": "incremental_kv_cache_and_decode_session_not_yet_model_owned",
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
