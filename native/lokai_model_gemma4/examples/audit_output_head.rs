use lokai_model_gemma4::Gemma4OutputHead;
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::Path;

fn parse_usize(value: Option<String>, default: usize, label: &str) -> Result<usize, String> {
    value
        .map(|raw| {
            raw.parse::<usize>()
                .map_err(|error| format!("{label}_invalid:{error}"))
        })
        .transpose()
        .map(|parsed| parsed.unwrap_or(default))
}

fn parse_f32(value: Option<String>, default: f32, label: &str) -> Result<f32, String> {
    value
        .map(|raw| {
            raw.parse::<f32>()
                .map_err(|error| format!("{label}_invalid:{error}"))
        })
        .transpose()
        .map(|parsed| parsed.unwrap_or(default))
}

fn parse_hidden(source: &str, hidden_size: usize) -> Result<Vec<f32>, String> {
    if source == "synthetic" {
        return Ok((0..hidden_size)
            .map(|index| (((index * 37) % 257) as f32 - 128.0) / 128.0)
            .collect());
    }
    let raw = fs::read_to_string(Path::new(source))
        .map_err(|error| format!("hidden_read_failed:{source}:{error}"))?;
    lokai_model_gemma4::parse_hidden_json(&raw).map_err(|error| error.to_string())
}

fn run() -> Result<Value, String> {
    let mut args = env::args().skip(1);
    let bindings = args.next().ok_or(
        "usage:audit_output_head <bindings.json> <pack-dir> [hidden.json|synthetic] [top-k] [chunk-rows] [softcap] [repeat]",
    )?;
    let pack_dir = args.next().ok_or(
        "usage:audit_output_head <bindings.json> <pack-dir> [hidden.json|synthetic] [top-k] [chunk-rows] [softcap] [repeat]",
    )?;
    let hidden_source = args.next().unwrap_or_else(|| "synthetic".to_string());
    let top_k = parse_usize(args.next(), 16, "top_k")?;
    let chunk_rows = parse_usize(args.next(), 4096, "chunk_rows")?;
    let softcap = parse_f32(args.next(), 30.0, "softcap")?;
    let repeat = parse_usize(args.next(), 2, "repeat")?;
    if args.next().is_some() {
        return Err("unexpected_extra_argument".to_string());
    }
    if repeat == 0 {
        return Err("repeat_must_be_positive".to_string());
    }

    let output_head =
        Gemma4OutputHead::open(&bindings, &pack_dir).map_err(|error| error.to_string())?;
    let hidden = parse_hidden(&hidden_source, output_head.hidden_size())?;
    let mut executions = Vec::with_capacity(repeat);
    for ordinal in 0..repeat {
        let receipt = output_head
            .topk(&hidden, top_k, chunk_rows, softcap)
            .map_err(|error| error.to_string())?;
        executions.push(json!({
            "ordinal": ordinal,
            "ids": receipt.ids,
            "values": receipt.values,
            "elapsed_ms": receipt.elapsed_ms,
            "execution_owner": receipt.execution_owner,
            "persistent_mmap_source": receipt.persistent_mmap_source,
        }));
    }
    let first_ids = executions[0]["ids"].clone();
    let first_values = executions[0]["values"].clone();
    let repeated_exact = executions
        .iter()
        .all(|row| row["ids"] == first_ids && row["values"] == first_values);

    Ok(json!({
        "schema_version": "lokai.gemma4.model-output-head-audit.v1",
        "ok": repeated_exact,
        "status": if repeated_exact { "passed_fail_closed" } else { "failed" },
        "execution_owner": "lokai_model_gemma4",
        "monolith_loaded": false,
        "python_loaded": false,
        "torch_loaded": false,
        "bindings_json_path": bindings,
        "pack_dir": pack_dir,
        "hidden_source": hidden_source,
        "hidden_size": output_head.hidden_size(),
        "vocab_size": output_head.vocab_size(),
        "repeat": repeat,
        "repeated_exact": repeated_exact,
        "executions": executions,
        "execution_ready": false,
        "route_allowed": false,
        "promotion_allowed": false,
        "remaining_boundary": "decoder_stack_and_kv_session_not_yet_model_owned"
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
