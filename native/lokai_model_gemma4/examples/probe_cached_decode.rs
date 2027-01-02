use lokai_model_gemma4::{
    gemma4_q8_projection_provider_id, Gemma4CpuTokenTextSession, Gemma4Image,
};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

fn usize_array(value: Option<&Value>, label: &str) -> Result<Vec<usize>, String> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{label}:missing_array"))?
        .iter()
        .map(|item| {
            item.as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("{label}:non_u64_value"))
        })
        .collect()
}

fn usize_field(value: &Value, key: &str) -> Result<usize, String> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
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

fn signature(receipt: &Value) -> Value {
    json!({
        "generated_ids": receipt.get("generated_ids"),
        "decode_steps": receipt
            .get("decode_steps")
            .and_then(Value::as_array)
            .map(|steps| steps
                .iter()
                .map(|step| json!({
                    "next_token_id": step.get("next_token_id"),
                    "topk_ids": step.get("topk_ids"),
                    "topk_values": step.get("topk_values"),
                    "final_hidden": step.get("final_hidden"),
                }))
                .collect::<Vec<_>>())
            .unwrap_or_default(),
    })
}

fn run() -> Result<Value, String> {
    let mut args = env::args().skip(1);
    let bindings = args.next().ok_or(
        "usage:probe_cached_decode <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [steps] [repeat]",
    )?;
    let bridge_plan = args.next().ok_or(
        "usage:probe_cached_decode <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [steps] [repeat]",
    )?;
    let pack_dir = args.next().ok_or(
        "usage:probe_cached_decode <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [steps] [repeat]",
    )?;
    let request_path = args.next().ok_or(
        "usage:probe_cached_decode <bindings.json> <bridge-plan.json> <pack-dir> <request.json> [steps] [repeat]",
    )?;
    let steps_override = args
        .next()
        .map(|value| value.parse::<usize>().map_err(|error| error.to_string()))
        .transpose()?;
    let repeat = args
        .next()
        .map(|value| value.parse::<usize>().map_err(|error| error.to_string()))
        .transpose()?
        .unwrap_or(2);
    if repeat == 0 || args.next().is_some() {
        return Err("repeat_must_be_positive_and_no_extra_arguments_allowed".to_string());
    }

    let request: Value = if request_path == "-" {
        serde_json::from_reader(std::io::stdin().lock().take(12 * 1024 * 1024))
    } else {
        serde_json::from_slice(
            &fs::read(Path::new(&request_path)).map_err(|error| error.to_string())?,
        )
    }
    .map_err(|error| error.to_string())?;
    let rgb: Option<Vec<u8>> = request
        .get("rgb8")
        .map(|raw| serde_json::from_value(raw.clone()))
        .transpose()
        .map_err(|e| e.to_string())?;
    let image = match rgb.as_deref() {
        Some(pixels) => Some(
            Gemma4Image::from_rgb8(
                pixels,
                usize_field(&request, "width")?,
                usize_field(&request, "height")?,
            )
            .map_err(|e| e.to_string())?,
        ),
        None => None,
    };
    let token_ids = usize_array(request.get("token_ids"), "token_ids")?;
    let layer_sequence = usize_array(request.get("layer_sequence"), "layer_sequence")?;
    let stop_token_ids = if request.get("stop_token_ids").is_some() {
        usize_array(request.get("stop_token_ids"), "stop_token_ids")?
    } else {
        Vec::new()
    };
    let steps = steps_override.unwrap_or(usize_field(&request, "decode_steps_requested")?);
    let top_k = usize_field(&request, "decode_top_k")?;
    let chunk_rows = usize_field(&request, "decode_chunk_rows")?;
    let rms_eps = f32_field(&request, "rms_eps", 1e-6)?;
    let softcap = f32_field(&request, "decode_softcap", 30.0)?;
    if steps == 0 {
        return Err("steps_must_be_positive".to_string());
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

    for ordinal in 0..repeat {
        let receipt = if let Some(img) = &image {
            session.generate_image_greedy(
                &token_ids,
                img,
                steps,
                top_k,
                chunk_rows,
                rms_eps,
                softcap,
                &stop_token_ids,
            )
        } else {
            session.generate_greedy(
                &token_ids,
                steps,
                top_k,
                chunk_rows,
                rms_eps,
                softcap,
                &stop_token_ids,
            )
        }
        .map_err(|error| error.to_string())?;
        let value = serde_json::to_value(&receipt).map_err(|error| error.to_string())?;
        let current_signature = signature(&value);
        if let Some(first) = &first_signature {
            repeated_exact &= *first == current_signature;
        } else {
            first_signature = Some(current_signature);
        }
        executions.push(json!({
            "ordinal": ordinal,
            "receipt": value,
        }));
    }

    Ok(json!({
        "schema_version": "lokai.gemma4.model-owned-cpu-cached-decode-probe.v1",
        "ok": repeated_exact,
        "status": if repeated_exact { "passed_execution_probe" } else { "failed" },
        "execution_owner": "lokai_model_gemma4",
        "q8_projection_provider": gemma4_q8_projection_provider_id(),
        "monolith_loaded": false,
        "python_loaded": false,
        "torch_loaded": false,
        "bindings_json_path": bindings,
        "bridge_plan_path": bridge_plan,
        "pack_dir": pack_dir,
        "request_path": request_path,
        "initial_token_ids": token_ids,
        "image_tokens": image.as_ref().map(Gemma4Image::token_count),
        "stop_token_ids": stop_token_ids,
        "layer_sequence": layer_sequence,
        "requested_steps": steps,
        "repeat": repeat,
        "open_elapsed_ms": open_elapsed_ms,
        "retained_source_bytes": retained_source_bytes,
        "repeated_exact": repeated_exact,
        "executions": executions,
        "semantic_qualified": false,
        "runtime_qualified": false,
        "execution_ready": false,
        "route_allowed": false,
        "promotion_allowed": false,
        "required_next_evidence": [
            "decoded_text_coherence_and_task_quality",
            "matched_bf16_and_q4_heldout_semantic_comparison",
            "backend_specific_wall_and_resource_receipts",
        ],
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
