use lokai_model_qwen36::{host_q1_backend_id, project_host_q1_0};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::time::Instant;

const BLOCK_VALUES: usize = 128;
const BLOCK_BYTES: usize = 18;

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen36_host_q1_projection_audit_failed:{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let rows = 2usize;
    let input_dim = 256usize;
    let output_dim = 8usize;
    let warmups = 8usize;
    let iterations = 64usize;
    let input = (0..rows * input_dim)
        .map(|index| ((index * 17 + 3) % 31) as f32 - 15.0)
        .collect::<Vec<_>>();
    let payload = deterministic_payload(input_dim, output_dim);
    let expected = scalar_reference(&payload, &input, rows, input_dim, output_dim);

    for _ in 0..warmups {
        let output = project_host_q1_0(&payload, &input, rows, input_dim, output_dim)
            .map_err(|error| error.to_string())?;
        if output != expected {
            return Err("warmup_output_mismatch".into());
        }
    }

    let started = Instant::now();
    let mut output = Vec::new();
    for _ in 0..iterations {
        output = project_host_q1_0(&payload, &input, rows, input_dim, output_dim)
            .map_err(|error| error.to_string())?;
    }
    let elapsed = started.elapsed();
    let exact = output == expected;
    let backend = host_q1_backend_id();
    let neon_expected = cfg!(target_arch = "aarch64");
    let neon_selected = backend.contains("aarch64_neon");
    let architecture_contract_passed = neon_selected == neon_expected;
    let ok = exact && architecture_contract_passed;
    let receipt = json!({
        "schema_version": "lokai.qwen36_host_q1_projection_audit.v1",
        "status": if ok { "passed_fail_closed" } else { "failed" },
        "ok": ok,
        "model_module": "lokai_model_qwen36",
        "backend": backend,
        "target_arch": std::env::consts::ARCH,
        "target_os": std::env::consts::OS,
        "torch_used": false,
        "dense_weight_materialized": false,
        "rows": rows,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "payload_bytes": payload.len(),
        "warmups": warmups,
        "iterations": iterations,
        "projection_wall_ms_total": elapsed.as_secs_f64() * 1000.0,
        "projection_wall_us_mean": elapsed.as_secs_f64() * 1_000_000.0 / iterations as f64,
        "output_bit_sha256": output_bit_sha256(&output),
        "expected_output_bit_sha256": output_bit_sha256(&expected),
        "exact_output_bits": exact,
        "neon_expected": neon_expected,
        "neon_selected": neon_selected,
        "architecture_contract_passed": architecture_contract_passed,
        "promotion_allowed": false,
        "promotion_blocker": "standalone arithmetic proof does not establish complete model lifecycle ownership"
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&receipt)
            .map_err(|error| format!("receipt_serialize:{error}"))?
    );
    if !ok {
        return Err("projection_contract_failed".into());
    }
    Ok(())
}

fn deterministic_payload(input_dim: usize, output_dim: usize) -> Vec<u8> {
    let blocks_per_output = input_dim / BLOCK_VALUES;
    let scales = [0x3400u16, 0x3800, 0x3c00, 0x4000];
    let mut payload = Vec::with_capacity(output_dim * blocks_per_output * BLOCK_BYTES);
    for output_row in 0..output_dim {
        for block in 0..blocks_per_output {
            payload.extend_from_slice(&scales[(output_row + block) % scales.len()].to_le_bytes());
            for byte_index in 0..16 {
                payload
                    .push(((output_row * 41 + block * 23 + byte_index * 17 + 0x5a) & 0xff) as u8);
            }
        }
    }
    payload
}

fn scalar_reference(
    payload: &[u8],
    input: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Vec<f32> {
    let blocks_per_output = input_dim / BLOCK_VALUES;
    let packed_output_bytes = blocks_per_output * BLOCK_BYTES;
    let mut output = vec![0.0f32; rows * output_dim];
    for input_row in 0..rows {
        for output_row in 0..output_dim {
            let mut dot = 0.0f32;
            for block in 0..blocks_per_output {
                let packed_base = output_row * packed_output_bytes + block * BLOCK_BYTES;
                let scale = f16_to_f32(u16::from_le_bytes([
                    payload[packed_base],
                    payload[packed_base + 1],
                ]));
                let mut block_dot = 0.0f32;
                for value_index in 0..BLOCK_VALUES {
                    let packed = payload[packed_base + 2 + value_index / 8];
                    let sign = if packed & (1 << (value_index % 8)) != 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    block_dot +=
                        input[input_row * input_dim + block * BLOCK_VALUES + value_index] * sign;
                }
                dot += scale * block_dot;
            }
            output[input_row * output_dim + output_row] = dot;
        }
    }
    output
}

fn output_bit_sha256(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 0x1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut exponent = -14i32;
            let mut normalized = mant;
            while normalized & 0x400 == 0 {
                normalized <<= 1;
                exponent -= 1;
            }
            normalized &= 0x3ff;
            (sign << 31) | (((exponent + 127) as u32) << 23) | (normalized << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f800000 | (mant << 13)
    } else {
        (sign << 31) | (((exp as i32 - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}
