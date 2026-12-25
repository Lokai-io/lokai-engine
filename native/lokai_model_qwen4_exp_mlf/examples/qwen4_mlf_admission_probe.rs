use lokai_model_qwen4_exp_core::executor::Qwen4ExpRuntimeSource;
use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
use serde_json::json;
use sha2::{Digest, Sha256};

fn value_hash(values: &[f32]) -> String {
    let mut hash = Sha256::new();
    for value in values { hash.update(value.to_le_bytes()); }
    format!("{:x}", hash.finalize())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 { return Err("provide PACK_ROOT AUTHOR_RECEIPT".into()); }
    let started = std::time::Instant::now();
    let source = Qwen4ExpMlfSource::open(&args[0], &args[1])?;
    let topology = source.topology();
    let ids = [0, 1, 2];
    let embeddings = source.token_embeddings_f32(&ids)?;
    let ple = source.ple_embeddings_f32(topology.ple_layer_ids[0], &[], &ids)?;
    let repeat = source.ple_embeddings_f32(topology.ple_layer_ids[0], &[], &ids)?;
    if ple != repeat { return Err("cached PLE differs from first read".into()); }
    let key = source.ple_weights(topology.ple_layer_ids[0])?.key;
    println!("{}", serde_json::to_string_pretty(&json!({
        "schema": "lokai.qwen4.mlf-admission-probe.v1", "status": "passed",
        "source_admission": source.admission_receipt(),
        "source_telemetry": source.telemetry(), "hidden_size": topology.hidden_size,
        "layer_count": topology.layer_kinds.len(), "linear_value_heads": topology.linear_num_value_heads,
        "token_ids": ids, "embedding_values": embeddings.len(),
        "embedding_sha256": value_hash(&embeddings), "ple_values": ple.len(),
        "ple_sha256": value_hash(&ple), "ple_key_format": key.format.name(),
        "wall_seconds": started.elapsed().as_secs_f64(),
        "inference_executed": false, "performance_qualification_claimed": false,
    }))?);
    Ok(())
}
