use lokai_model_gemma4::Gemma4CpuTokenTextSession;
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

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
        "usage:audit_cached_decode <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let bridge_plan = args.next().ok_or(
        "usage:audit_cached_decode <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let pack_dir = args.next().ok_or(
        "usage:audit_cached_decode <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
    )?;
    let request_path = args.next().ok_or(
        "usage:audit_cached_decode <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [repeat]",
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
    let expected_generated = usize_array(
        request.get("expected_generated_ids"),
        "expected_generated_ids",
    )?;
    let expected_final = usize_array(
        request.get("expected_final_token_ids"),
        "expected_final_token_ids",
    )?;
    let expected_steps = request
        .get("expected_decode_steps")
        .and_then(Value::as_array)
        .ok_or_else(|| "expected_decode_steps:missing_array".to_string())?;
    let steps = usize_field(&request, "decode_steps_requested")?;
    let top_k = usize_field(&request, "decode_top_k")?;
    let chunk_rows = usize_field(&request, "decode_chunk_rows")?;
    let rms_eps = f32_field(&request, "rms_eps", 1e-6)?;
    let softcap = f32_field(&request, "decode_softcap", 30.0)?;
    let tolerance = f32_field(&request, "decode_value_tolerance", 0.0)?;
    if expected_steps.len() != steps {
        return Err(format!(
            "expected_decode_step_count_mismatch:{}!={steps}",
            expected_steps.len()
        ));
    }

    let open_started = Instant::now();
    let session =
        Gemma4CpuTokenTextSession::open(&bindings, &bridge_plan, &pack_dir, &layer_sequence)
            .map_err(|error| error.to_string())?;
    let open_elapsed_ms = open_started.elapsed().as_secs_f64() * 1000.0;
    let retained_source_bytes = session.retained_source_bytes();
    let mut executions = Vec::with_capacity(repeat);
    let mut first_signature: Option<Value> = None;
    let mut repeated_exact = true;
    let mut oracle_ids_match = true;
    let mut oracle_values_max_abs_diff = 0.0f32;
    let mut oracle_hidden_max_abs_diff = 0.0f32;
    let mut cache_shape_match = true;

    for ordinal in 0..repeat {
        let receipt = session
            .generate_greedy(&token_ids, steps, top_k, chunk_rows, rms_eps, softcap, &[])
            .map_err(|error| error.to_string())?;
        oracle_ids_match &= receipt.generated_ids == expected_generated;
        oracle_ids_match &= receipt.final_token_ids == expected_final;
        let mut compact_steps = Vec::with_capacity(receipt.decode_steps.len());
        for (index, (actual, expected)) in receipt
            .decode_steps
            .iter()
            .zip(expected_steps.iter())
            .enumerate()
        {
            let actual_ids = usize_array(actual.get("topk_ids"), "actual_topk_ids")?;
            let expected_ids = usize_array(expected.get("topk_ids"), "expected_topk_ids")?;
            let actual_values = f32_array(actual.get("topk_values"), "actual_topk_values")?;
            let expected_values = f32_array(expected.get("topk_values"), "expected_topk_values")?;
            let actual_hidden = f32_array(actual.get("final_hidden"), "actual_final_hidden")?;
            let expected_hidden = f32_array(expected.get("final_hidden"), "expected_final_hidden")?;
            let next_id = actual
                .get("next_token_id")
                .and_then(Value::as_u64)
                .unwrap_or(u64::MAX) as usize;
            let expected_next = expected
                .get("next_token_id")
                .and_then(Value::as_u64)
                .unwrap_or(u64::MAX) as usize;
            oracle_ids_match &= actual_ids == expected_ids && next_id == expected_next;
            oracle_values_max_abs_diff = oracle_values_max_abs_diff.max(max_abs_diff(
                &actual_values,
                &expected_values,
                &format!("topk_values_step_{index}"),
            )?);
            oracle_hidden_max_abs_diff = oracle_hidden_max_abs_diff.max(max_abs_diff(
                &actual_hidden,
                &expected_hidden,
                &format!("final_hidden_step_{index}"),
            )?);
            let reuse_count = actual
                .get("shared_kv_reuse_event_count")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let expected_reuse = expected
                .get("shared_reuse_event_count")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            cache_shape_match &= reuse_count == expected_reuse;
            compact_steps.push(json!({
                "step": index,
                "next_token_id": next_id,
                "topk_ids": actual_ids,
                "topk_values": actual_values,
                "final_hidden": actual_hidden,
                "shared_kv_reuse_event_count": reuse_count,
                "timings_ms": actual.get("timings_ms").cloned().unwrap_or(Value::Null),
            }));
        }
        cache_shape_match &= receipt.layer_kv_cache_entries == 15;
        cache_shape_match &= receipt.shared_kv_cache_entries == 2;
        let signature = json!({
            "generated_ids": receipt.generated_ids,
            "final_token_ids": receipt.final_token_ids,
            "steps": compact_steps.iter().map(|step| json!({
                "next_token_id": step.get("next_token_id"),
                "topk_ids": step.get("topk_ids"),
                "topk_values": step.get("topk_values"),
                "final_hidden": step.get("final_hidden"),
            })).collect::<Vec<_>>(),
        });
        if let Some(first) = &first_signature {
            repeated_exact &= *first == signature;
        } else {
            first_signature = Some(signature);
        }
        executions.push(json!({
            "ordinal": ordinal,
            "elapsed_ms": receipt.elapsed_ms,
            "generated_ids": receipt.generated_ids,
            "final_token_ids": receipt.final_token_ids,
            "prefill": receipt.prefill,
            "steps": compact_steps,
            "layer_kv_cache_entries": receipt.layer_kv_cache_entries,
            "shared_kv_cache_entries": receipt.shared_kv_cache_entries,
        }));
    }

    let oracle_match = oracle_ids_match
        && oracle_values_max_abs_diff <= tolerance
        && oracle_hidden_max_abs_diff <= tolerance
        && cache_shape_match;
    let ok = oracle_match && repeated_exact;
    Ok(json!({
        "schema_version": "lokai.gemma4.model-owned-cpu-cached-decode-audit.v1",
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
        "initial_token_ids": token_ids,
        "layer_sequence": layer_sequence,
        "repeat": repeat,
        "open_elapsed_ms": open_elapsed_ms,
        "repeated_exact": repeated_exact,
        "oracle_ids_match": oracle_ids_match,
        "oracle_values_max_abs_diff": oracle_values_max_abs_diff,
        "oracle_hidden_max_abs_diff": oracle_hidden_max_abs_diff,
        "cache_shape_match": cache_shape_match,
        "oracle_tolerance": tolerance,
        "oracle_match": oracle_match,
        "retained_source_bytes": retained_source_bytes,
        "executions": executions,
        "execution_ready": false,
        "route_allowed": false,
        "promotion_allowed": false,
        "remaining_boundary": "compatibility_entrypoint_delegation_and_hardware_backend_adapters_not_yet_model_owned",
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
