//! Measure validated checkpoint ingestion against an existing full-model snapshot.

#[cfg(target_os = "linux")]
fn main() {
    use lokai_backend_cuda::q1_full_attention_kv_set::Q1FullAttentionPortableCheckpoint;
    use serde_json::json;
    use std::{path::PathBuf, time::Instant};
    let path = PathBuf::from(std::env::args_os().nth(1).expect("checkpoint file required"));
    let started = Instant::now();
    let state = Q1FullAttentionPortableCheckpoint::read_file(&path).expect("validated checkpoint");
    println!("{}", json!({
        "schema": "lokai.kv_backing_read_probe.v1",
        "path": path,
        "dtype": state.dtype().name(),
        "cache_rows": state.cache_rows(),
        "payload_bytes": state.payload_bytes(),
        "payload_sha256": state.payload_sha256_hex(),
        "elapsed_us": started.elapsed().as_micros(),
        "file_cache_state": "not_flushed",
        "production_admission": false,
    }));
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("probe_kv_backing_read_requires_linux");
    std::process::exit(2);
}
