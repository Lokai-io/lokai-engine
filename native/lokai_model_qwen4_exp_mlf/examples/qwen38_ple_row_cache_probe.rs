use lokai_model_qwen4_exp_core::executor::Qwen4ExpRuntimeSource;
use lokai_model_qwen4_exp_mlf::{Qwen4ExpMlfSource, Qwen4ExpMlfTelemetry};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

fn parse_ids(raw: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    if raw == "-" {
        return Ok(Vec::new());
    }
    let ids = raw
        .split(',')
        .map(|value| value.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err("token ID list must not be empty".into());
    }
    Ok(ids)
}

fn f32_sha256(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn telemetry_delta(
    after: &Qwen4ExpMlfTelemetry,
    before: &Qwen4ExpMlfTelemetry,
) -> serde_json::Value {
    json!({
        "ple_gather_calls": after.ple_gather_calls.saturating_sub(before.ple_gather_calls),
        "ple_rows_requested": after.ple_rows_requested.saturating_sub(before.ple_rows_requested),
        "ple_unique_rows_read": after.ple_unique_rows_read.saturating_sub(before.ple_unique_rows_read),
        "ple_source_bytes_read": after.ple_source_bytes_read.saturating_sub(before.ple_source_bytes_read),
        "ple_cache_hit_rows": after.ple_cache_hit_rows.saturating_sub(before.ple_cache_hit_rows),
        "ple_cache_miss_rows": after.ple_cache_miss_rows.saturating_sub(before.ple_cache_miss_rows),
        "ple_cache_evicted_rows": after.ple_cache_evicted_rows.saturating_sub(before.ple_cache_evicted_rows),
        "ple_gather_ns": after.ple_gather_ns.saturating_sub(before.ple_gather_ns),
        "ple_cache_resident_rows": after.ple_cache_resident_rows,
        "ple_cache_capacity_rows": after.ple_cache_capacity_rows,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 4 {
        return Err(
            "usage: qwen38_ple_row_cache_probe PACK_ROOT AUTHORING_RECEIPT PREVIOUS_TOKEN_IDS TOKEN_IDS"
                .into(),
        );
    }
    let pack_root = PathBuf::from(&args[0]);
    let receipt = PathBuf::from(&args[1]);
    let previous_token_ids = parse_ids(&args[2].to_string_lossy())?;
    let token_ids = parse_ids(&args[3].to_string_lossy())?;

    let open_started = Instant::now();
    let source = Qwen4ExpMlfSource::open(&pack_root, &receipt)?;
    let source_open_ms = open_started.elapsed().as_secs_f64() * 1000.0;
    let before = source.telemetry();

    let first_started = Instant::now();
    let first = source.ple_embeddings_f32(1, &previous_token_ids, &token_ids)?;
    let first_ms = first_started.elapsed().as_secs_f64() * 1000.0;
    let after_first = source.telemetry();

    let second_started = Instant::now();
    let second = source.ple_embeddings_f32(1, &previous_token_ids, &token_ids)?;
    let second_ms = second_started.elapsed().as_secs_f64() * 1000.0;
    let after_second = source.telemetry();

    let first_sha256 = f32_sha256(&first);
    let second_sha256 = f32_sha256(&second);
    let exact_match = first_sha256 == second_sha256;
    let second_source_rows = after_second
        .ple_unique_rows_read
        .saturating_sub(after_first.ple_unique_rows_read);
    let second_source_bytes = after_second
        .ple_source_bytes_read
        .saturating_sub(after_first.ple_source_bytes_read);
    let second_cache_hits = after_second
        .ple_cache_hit_rows
        .saturating_sub(after_first.ple_cache_hit_rows);
    let passed = exact_match
        && after_second.ple_cache_capacity_rows > 0
        && second_cache_hits > 0
        && second_source_rows == 0
        && second_source_bytes == 0;

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema": "lokai.qwen4exp.ple-row-cache-probe.v1",
            "status": if passed { "passed" } else { "failed" },
            "production_admission": false,
            "source_admission": source.admission_receipt(),
            "source_open_ms": source_open_ms,
            "previous_token_ids": previous_token_ids,
            "token_ids": token_ids,
            "decoded_values": first.len(),
            "first_sha256": first_sha256,
            "second_sha256": second_sha256,
            "exact_match": exact_match,
            "first_ms": first_ms,
            "second_ms": second_ms,
            "first_delta": telemetry_delta(&after_first, &before),
            "second_delta": telemetry_delta(&after_second, &after_first),
            "final_telemetry": after_second,
        }))?
    );
    if !passed {
        return Err("qwen38 PLE exact-row cache proof failed".into());
    }
    Ok(())
}
