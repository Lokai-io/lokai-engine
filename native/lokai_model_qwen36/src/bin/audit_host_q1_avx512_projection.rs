use lokai_model_qwen36::{project_host_q1_0, project_host_q1_0_avx2, project_host_q1_0_avx512};
use serde_json::json;
use std::time::Instant;

const BLOCK_VALUES: usize = 128;
const BLOCK_BYTES: usize = 18;

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen36_host_q1_avx512_audit_failed:{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let rows = 1usize;
    let input_dim = 5120usize;
    let output_dim = 17408usize;
    let iterations = 5usize;
    let input = (0..rows * input_dim)
        .map(|index| ((index * 17 + 3) % 257) as f32 / 37.0 - 3.0)
        .collect::<Vec<_>>();
    let payload = deterministic_payload(input_dim, output_dim);

    let scalar = project_host_q1_0(&payload, &input, rows, input_dim, output_dim)
        .map_err(|error| error.to_string())?;
    let avx2 = project_host_q1_0_avx2(&payload, &input, rows, input_dim, output_dim)
        .map_err(|error| error.to_string())?;
    let avx512 = project_host_q1_0_avx512(&payload, &input, rows, input_dim, output_dim)
        .map_err(|error| error.to_string())?;
    let (avx2_max_abs, avx2_rms) = error_metrics(&scalar, &avx2);
    let (avx512_max_abs, avx512_rms) = error_metrics(&scalar, &avx512);

    let _ = project_host_q1_0(&payload, &input, rows, input_dim, output_dim)
        .map_err(|error| error.to_string())?;
    let _ = project_host_q1_0_avx2(&payload, &input, rows, input_dim, output_dim)
        .map_err(|error| error.to_string())?;
    let _ = project_host_q1_0_avx512(&payload, &input, rows, input_dim, output_dim)
        .map_err(|error| error.to_string())?;

    let scalar_ms = benchmark(iterations, || {
        project_host_q1_0(&payload, &input, rows, input_dim, output_dim)
            .map(|_| ())
            .map_err(|error| error.to_string())
    })?;
    let avx2_ms = benchmark(iterations, || {
        project_host_q1_0_avx2(&payload, &input, rows, input_dim, output_dim)
            .map(|_| ())
            .map_err(|error| error.to_string())
    })?;
    let avx512_ms = benchmark(iterations, || {
        project_host_q1_0_avx512(&payload, &input, rows, input_dim, output_dim)
            .map(|_| ())
            .map_err(|error| error.to_string())
    })?;

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": "lokai.qwen36_host_q1_avx512_projection_audit.v1",
            "status": "candidate_untrusted",
            "rows": rows,
            "input_dim": input_dim,
            "output_dim": output_dim,
            "iterations": iterations,
            "scalar_ms": scalar_ms,
            "avx2_ms": avx2_ms,
            "avx512_ms": avx512_ms,
            "avx2_speedup_over_scalar": scalar_ms / avx2_ms,
            "avx512_speedup_over_scalar": scalar_ms / avx512_ms,
            "avx512_speedup_over_avx2": avx2_ms / avx512_ms,
            "avx2_max_abs_error": avx2_max_abs,
            "avx2_rms_error": avx2_rms,
            "avx512_max_abs_error": avx512_max_abs,
            "avx512_rms_error": avx512_rms,
            "avx512_finite": avx512.iter().all(|value| value.is_finite()),
            "promotion_allowed": false,
            "promotion_blocker": "primitive-only AVX-512 experiment"
        }))
        .map_err(|error| error.to_string())?
    );
    Ok(())
}

fn benchmark<F>(iterations: usize, mut operation: F) -> Result<f64, String>
where
    F: FnMut() -> Result<(), String>,
{
    let started = Instant::now();
    for _ in 0..iterations {
        operation()?;
    }
    Ok(started.elapsed().as_secs_f64() * 1000.0)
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
