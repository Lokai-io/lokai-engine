use lokai_model_gemma4::Gemma4CpuPreparedTextSession;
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
        "usage:audit_prepared_text_session <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let bridge_plan = args.next().ok_or(
        "usage:audit_prepared_text_session <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let pack_dir = args.next().ok_or(
        "usage:audit_prepared_text_session <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let request_path = args.next().ok_or(
        "usage:audit_prepared_text_session <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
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
    let expected_ids = usize_array(request.get("expected_topk_ids"), "expected_topk_ids")?;
    let expected_values = f32_array(request.get("expected_topk_values"), "expected_topk_values")?;
    let expected_final_hidden = f32_array(
        request.get("expected_final_hidden_summary"),
        "expected_final_hidden_summary",
    )?;
    let seq_len = usize_field(&request, "seq_len")?;
    let layer_count = usize_field(&request, "layer_count")?;
    let layer_width = usize_field(&request, "layer_width")?;
    let top_k = usize_field(&request, "top_k")?;
    let chunk_rows = usize_field(&request, "chunk_rows")?;
    let rms_eps = f32_field(&request, "rms_eps", 1e-6)?;
    let softcap = f32_field(&request, "softcap", 30.0)?;
    let tolerance = f32_field(&request, "topk_value_tolerance", 0.0)?;

    let open_started = Instant::now();
    let session =
        Gemma4CpuPreparedTextSession::open(&bindings, &bridge_plan, &pack_dir, &layer_sequence)
            .map_err(|error| error.to_string())?;
    let open_elapsed_ms = open_started.elapsed().as_secs_f64() * 1000.0;
    let retained_source_bytes = session.retained_source_bytes();
    let mut executions = Vec::with_capacity(repeat);
    let mut first_ids: Option<Vec<usize>> = None;
    let mut first_values: Option<Vec<f32>> = None;
    let mut repeated_exact = true;
    let mut oracle_ids_match = true;
    let mut oracle_values_max_abs_diff = 0.0f32;
    let mut final_hidden_max_abs_diff = 0.0f32;

    for ordinal in 0..repeat {
        let receipt = session
            .forward_topk(
                &hidden,
                &per_layer_inputs,
                seq_len,
                layer_count,
                layer_width,
                rms_eps,
                top_k,
                chunk_rows,
                softcap,
            )
            .map_err(|error| error.to_string())?;
        if let (Some(ids), Some(values)) = (&first_ids, &first_values) {
            repeated_exact &= *ids == receipt.ids && *values == receipt.values;
        } else {
            first_ids = Some(receipt.ids.clone());
            first_values = Some(receipt.values.clone());
        }
        oracle_ids_match &= receipt.ids == expected_ids;
        oracle_values_max_abs_diff = oracle_values_max_abs_diff.max(max_abs_diff(
            &receipt.values,
            &expected_values,
            "topk_values",
        )?);
        final_hidden_max_abs_diff = final_hidden_max_abs_diff.max(max_abs_diff(
            &receipt.final_hidden_summary,
            &expected_final_hidden,
            "final_hidden_summary",
        )?);
        executions.push(json!({
            "ordinal": ordinal,
            "elapsed_ms": receipt.elapsed_ms,
            "ids": receipt.ids,
            "values": receipt.values,
            "final_hidden_summary": receipt.final_hidden_summary,
            "stage_timings_ms": receipt.stage_timings_ms,
            "shared_kv_store_layers": receipt.shared_kv_store_layers,
            "shared_kv_reuse_event_count": receipt.shared_kv_reuse_events.len(),
        }));
    }

    let oracle_match = oracle_ids_match
        && oracle_values_max_abs_diff <= tolerance
        && final_hidden_max_abs_diff <= tolerance;
    let ok = repeated_exact && oracle_match;
    Ok(json!({
        "schema_version": "lokai.gemma4.model-owned-cpu-prepared-text-session-audit.v1",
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
        "layer_sequence": layer_sequence,
        "repeat": repeat,
        "open_elapsed_ms": open_elapsed_ms,
        "repeated_exact": repeated_exact,
        "oracle_ids_match": oracle_ids_match,
        "oracle_values_max_abs_diff": oracle_values_max_abs_diff,
        "final_hidden_max_abs_diff": final_hidden_max_abs_diff,
        "oracle_tolerance": tolerance,
        "oracle_match": oracle_match,
        "retained_source_bytes": retained_source_bytes,
        "executions": executions,
        "execution_ready": false,
        "route_allowed": false,
        "promotion_allowed": false,
        "remaining_boundary": "incremental_input_preparation_kv_cache_and_decode_session_not_yet_single_owner",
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
