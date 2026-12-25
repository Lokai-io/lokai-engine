use lokai_model_qwen4_exp_core::executor::Qwen4ExpRuntimeSource;
use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, error::Error, fs, path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: qwen38_ple_prompt_sweep PACK_ROOT AUTHORING_RECEIPT TOKEN_IDS_U32_LE CHUNK_ROWS".into());
    }
    let raw = fs::read(&args[2])?;
    if raw.is_empty() || raw.len() % 4 != 0 {
        return Err("fixture must contain complete little-endian u32 token IDs".into());
    }
    let ids: Vec<u32> = raw
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    let chunk_rows: usize = args[3].to_str().ok_or("invalid chunk rows")?.parse()?;
    if chunk_rows == 0 {
        return Err("chunk rows must be positive".into());
    }
    let started = Instant::now();
    let source = Qwen4ExpMlfSource::open(PathBuf::from(&args[0]), PathBuf::from(&args[1]))?;
    let open_seconds = started.elapsed().as_secs_f64();
    let mut runs = Vec::new();
    for ordinal in 1..=2 {
        let before = source.telemetry();
        let started = Instant::now();
        let mut lookup_ns = 0u128;
        let mut hash = Sha256::new();
        let mut decoded_values = 0usize;
        for (index, chunk) in ids.chunks(chunk_rows).enumerate() {
            let start = index * chunk_rows;
            let previous = &ids[start.saturating_sub(2)..start];
            let lookup_started = Instant::now();
            let values = source.ple_embeddings_f32(1, previous, chunk)?;
            lookup_ns += lookup_started.elapsed().as_nanos();
            decoded_values += values.len();
            // Hash outside the lookup timer; preserve exact F32 bit patterns.
            for value in values {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        let after = source.telemetry();
        runs.push(json!({
            "ordinal": ordinal, "lookup_seconds": lookup_ns as f64 / 1e9,
            "wall_seconds_including_hash": started.elapsed().as_secs_f64(),
            "decoded_values": decoded_values, "decoded_f32_sha256": format!("{:x}", hash.finalize()),
            "gather_seconds": (after.ple_gather_ns - before.ple_gather_ns) as f64 / 1e9,
            "source_rows_read": after.ple_unique_rows_read - before.ple_unique_rows_read,
            "source_bytes_read": after.ple_source_bytes_read - before.ple_source_bytes_read,
            "parallel_gather_calls": after.ple_parallel_gather_calls - before.ple_parallel_gather_calls,
            "cache_hit_rows": after.ple_cache_hit_rows - before.ple_cache_hit_rows,
            "telemetry_after": after,
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema": "lokai.ple-real-prompt-sweep.v1", "production_admission": false,
            "token_count": ids.len(), "chunk_rows": chunk_rows, "source_open_seconds": open_seconds,
            "source_admission": source.admission_receipt(), "runs": runs,
            "measurement_scope": "CPU_source_lookup_and_decode_only_not_model_prefill",
        }))?
    );
    Ok(())
}
