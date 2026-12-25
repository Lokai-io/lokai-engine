use lokai_model_qwen36::{project_host_q1_0_avx512, project_host_q1_0_swiglu_ffn_avx512_into};
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;

const BLOCK_VALUES: usize = 128;
const BLOCK_BYTES: usize = 18;

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen36_host_q1_avx512_ffn_audit_failed:{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let rows = 1usize;
    let hidden_dim = 5120usize;
    let ffn_dim = 17408usize;
    let iterations = 5usize;
    let input = (0..rows * hidden_dim)
        .map(|index| ((index * 17 + 3) % 257) as f32 / 37.0 - 3.0)
        .collect::<Vec<_>>();
    let gate_payload = deterministic_payload(hidden_dim, ffn_dim, 0x31);
    let up_payload = deterministic_payload(hidden_dim, ffn_dim, 0x57);
    let down_payload = deterministic_payload(ffn_dim, hidden_dim, 0x93);

    let staged = staged_ffn(
        &gate_payload,
        &up_payload,
        &down_payload,
        &input,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    let fused = fused_ffn(
        &gate_payload,
        &up_payload,
        &down_payload,
        &input,
        rows,
        hidden_dim,
        ffn_dim,
    )?;
    let bitwise_exact = staged
        .iter()
        .zip(fused.iter())
        .all(|(left, right)| left.to_bits() == right.to_bits());
    let (max_abs_error, rms_error) = error_metrics(&staged, &fused);

    let _ = black_box(staged_ffn(
        &gate_payload,
        &up_payload,
        &down_payload,
        &input,
        rows,
        hidden_dim,
        ffn_dim,
    )?);
    let _ = black_box(fused_ffn(
        &gate_payload,
        &up_payload,
        &down_payload,
        &input,
        rows,
        hidden_dim,
        ffn_dim,
    )?);

    let staged_ms = benchmark(iterations, || {
        black_box(staged_ffn(
            &gate_payload,
            &up_payload,
            &down_payload,
            &input,
            rows,
            hidden_dim,
            ffn_dim,
        )?);
        Ok(())
    })?;
    let fused_ms = benchmark(iterations, || {
        black_box(fused_ffn(
            &gate_payload,
            &up_payload,
            &down_payload,
            &input,
            rows,
            hidden_dim,
            ffn_dim,
        )?);
        Ok(())
    })?;

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": "lokai.qwen36_host_q1_avx512_ffn_audit.v1",
            "status": "candidate_untrusted",
            "rows": rows,
            "hidden_dim": hidden_dim,
            "ffn_dim": ffn_dim,
            "iterations": iterations,
            "staged_ms": staged_ms,
            "fused_ms": fused_ms,
            "speedup": staged_ms / fused_ms,
            "bitwise_exact": bitwise_exact,
            "max_abs_error": max_abs_error,
            "rms_error": rms_error,
            "finite": fused.iter().all(|value| value.is_finite()),
            "gate_up_input_loads_per_block": {"staged": 2, "fused": 1},
            "ffn_intermediate_f32_arrays": {"staged": 3, "fused": 1},
            "promotion_allowed": false,
            "promotion_blocker": "primitive-only AVX-512 FFN experiment"
        }))
        .map_err(|error| error.to_string())?
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn staged_ffn(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Vec<f32>, String> {
    let gate = project_host_q1_0_avx512(gate_payload, input, rows, hidden_dim, ffn_dim)
        .map_err(|error| error.to_string())?;
    let up = project_host_q1_0_avx512(up_payload, input, rows, hidden_dim, ffn_dim)
        .map_err(|error| error.to_string())?;
    let activated = gate
        .iter()
        .zip(up.iter())
        .map(|(gate, up)| silu(*gate) * *up)
        .collect::<Vec<_>>();
    project_host_q1_0_avx512(down_payload, &activated, rows, ffn_dim, hidden_dim)
        .map_err(|error| error.to_string())
}

#[allow(clippy::too_many_arguments)]
fn fused_ffn(
    gate_payload: &[u8],
    up_payload: &[u8],
    down_payload: &[u8],
    input: &[f32],
    rows: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Vec<f32>, String> {
    let mut output = vec![0.0f32; rows * hidden_dim];
    let mut activated = vec![0.0f32; rows * ffn_dim];
    project_host_q1_0_swiglu_ffn_avx512_into(
        gate_payload,
        up_payload,
        down_payload,
        input,
        &mut output,
        &mut activated,
        rows,
        hidden_dim,
        ffn_dim,
    )
    .map_err(|error| error.to_string())?;
    Ok(output)
}

#[inline]
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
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

fn deterministic_payload(input_dim: usize, output_dim: usize, seed: usize) -> Vec<u8> {
    let blocks = input_dim / BLOCK_VALUES;
    let mut payload = Vec::with_capacity(output_dim * blocks * BLOCK_BYTES);
    for output in 0..output_dim {
        for block in 0..blocks {
            payload.extend_from_slice(
                &(0x3800u16 + ((output + block + seed) % 4) as u16).to_le_bytes(),
            );
            for byte in 0..16 {
                payload.push(((output * 41 + block * 23 + byte * 17 + seed + 0x5a) & 0xff) as u8);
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
