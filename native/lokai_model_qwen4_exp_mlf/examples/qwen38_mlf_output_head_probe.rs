#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_core::executor::{Qwen4ExpRuntimeSource, Qwen4ExpTopology};
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_core::PackedLinearProvider;
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::Qwen4ExpCudaPackedHostBridge;
#[cfg(target_os = "linux")]
use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
#[cfg(target_os = "linux")]
use serde_json::json;
#[cfg(target_os = "linux")]
use std::env;
#[cfg(target_os = "linux")]
use std::error::Error;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let pack_root = PathBuf::from(
        args.next()
            .ok_or("usage: qwen38_mlf_output_head_probe PACK_ROOT AUTHORING_RECEIPT ITERATIONS")?,
    );
    let receipt = PathBuf::from(args.next().ok_or("missing authoring receipt")?);
    let iterations = args
        .next()
        .ok_or("missing iteration count")?
        .to_string_lossy()
        .parse::<usize>()?;
    if !(1..=128).contains(&iterations) || args.next().is_some() {
        return Err("iterations must be between 1 and 128".into());
    }

    let source = Qwen4ExpMlfSource::open(&pack_root, &receipt)?;
    let topology = Qwen4ExpTopology::qwen38_flash_next();
    let bridge = Qwen4ExpCudaPackedHostBridge::bind(
        &env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH").unwrap_or_else(|_| "compute_86".to_string()),
    )?;
    let output_head = source.output_head()?;
    let input = (0..topology.hidden_size)
        .map(|index| ((index % 17) as f32 - 8.0) / 17.0)
        .collect::<Vec<_>>();
    let mut iteration_ms = Vec::with_capacity(iterations);
    let mut top_token_ids = Vec::with_capacity(iterations);
    let mut bridge_stats = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let started = Instant::now();
        let logits = bridge.project(output_head, &input, 1)?;
        iteration_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        let top_token_id = logits
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1).then_with(|| right.0.cmp(&left.0)))
            .map(|(position, _)| position)
            .ok_or("empty output-head logits")?;
        top_token_ids.push(top_token_id);
        bridge_stats.push(bridge.stats());
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema": "lokai.qwen4exp.mlf-output-head-probe.v1",
            "status": "complete",
            "iterations": iterations,
            "iteration_ms": iteration_ms,
            "top_token_ids": top_token_ids,
            "bridge_stats": bridge_stats,
            "final_bridge_stats": bridge.stats(),
            "source_identity_sha256": source.admission_receipt().source_identity_sha256,
        }))?
    );
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen38_mlf_output_head_probe requires Linux CUDA");
}
