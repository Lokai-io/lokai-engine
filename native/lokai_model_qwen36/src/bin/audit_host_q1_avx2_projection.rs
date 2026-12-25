use lokai_model_qwen36::{project_host_q1_0, project_host_q1_0_avx2};
use serde_json::json;
use std::time::Instant;

const BLOCK_VALUES: usize = 128;
const BLOCK_BYTES: usize = 18;

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen36_host_q1_avx2_audit_failed:{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let rows = 1usize;
    let input_dim = 5120usize;
    let output_dim = 17408usize;
    let warmups = 1usize;
    let iterations = 5usize;
    let input = (0..rows * input_dim)
        .map(|index| ((index * 17 + 3) % 257) as f32 / 37.0 - 3.0)
        .collect::<Vec<_>>();
    let payload = deterministic_payload(input_dim, output_dim);

    let scalar = project_host_q1_0(&payload, &input, rows, input_dim, output_dim)
        .map_err(|error| error.to_string())?;
    let avx2 = project_host_q1_0_avx2(&payload, &input, rows, input_dim, output_dim)
        .map_err(|error| error.to_string())?;
    let (max_abs, rms) = error_metrics(&scalar, &avx2);

    for _ in 0..warmups {
        let _ = project_host_q1_0(&payload, &input, rows, input_dim, output_dim)
            .map_err(|error| error.to_string())?;
        let _ = project_host_q1_0_avx2(&payload, &input, rows, input_dim, output_dim)
            .map_err(|error| error.to_string())?;
    }
    let scalar_started = Instant::now();
    for _ in 0..iterations {
        let _ = project_host_q1_0(&payload, &input, rows, input_dim, output_dim)
            .map_err(|error| error.to_string())?;
    }
    let scalar_ms = scalar_started.elapsed().as_secs_f64() * 1000.0;
    let avx2_started = Instant::now();
    for _ in 0..iterations {
        let _ = project_host_q1_0_avx2(&payload, &input, rows, input_dim, output_dim)
            .map_err(|error| error.to_string())?;
    }
    let avx2_ms = avx2_started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": "lokai.qwen36_host_q1_avx2_projection_audit.v1",
            "status": "candidate_untrusted",
            "rows": rows,
            "input_dim": input_dim,
            "output_dim": output_dim,
            "iterations": iterations,
            "scalar_ms": scalar_ms,
            "avx2_ms": avx2_ms,
            "speedup": scalar_ms / avx2_ms,
            "max_abs_error": max_abs,
            "rms_error": rms,
            "finite": avx2.iter().all(|value| value.is_finite()),
            "exact_output_bits": scalar == avx2,
            "promotion_allowed": false,
            "promotion_blocker": "primitive-only accumulation-order experiment"
        }))
        .map_err(|error| error.to_string())?
    );
    Ok(())
}

fn deterministic_payload(input_dim: usize, output_dim: usize) -> Vec<u8> {
    let blocks = input_dim / BLOCK_VALUES;
    let mut payload = Vec::with_capacity(output_dim * blocks * BLOCK_BYTES);
    for output in 0..output_dim {
        for block in 0..blocks {
            payload.extend_from_slice(&(0x3800u16 + ((output + block) % 4) as u16).to_le_bytes());
            for byte in 0..16 {
                payload.push(((output * 41 + block * 23 + byte * 17 + 0x5a) & 0xff) as u8);
            }
        }
    }
    payload
}

fn error_metrics(reference: &[f32], candidate: &[f32]) -> (f32, f64) {
    let mut max_abs = 0.0f32;
    let mut squared = 0.0f64;
    for (reference, candidate) in reference.iter().zip(candidate.iter()) {
        let delta = (*reference - *candidate).abs();
        max_abs = max_abs.max(delta);
        squared += f64::from(delta) * f64::from(delta);
    }
    (max_abs, (squared / reference.len() as f64).sqrt())
}
