use lokai_model_qwen36::{project_host_q1_0_avx512, project_host_q1_0_group_avx512};
use std::time::Instant;

const BLOCK_VALUES: usize = 128;
const BLOCK_BYTES: usize = 18;

fn payload(input_dim: usize, output_dim: usize, seed: usize) -> Vec<u8> {
    let blocks = input_dim / BLOCK_VALUES;
    let mut out = vec![0u8; output_dim * blocks * BLOCK_BYTES];
    for row in 0..output_dim {
        for block in 0..blocks {
            let base = (row * blocks + block) * BLOCK_BYTES;
            out[base..base + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for byte in 0..16 {
                out[base + 2 + byte] = ((row * 17 + block * 31 + byte * 13 + seed) & 0xff) as u8;
            }
        }
    }
    out
}

fn main() -> Result<(), String> {
    if !std::is_x86_feature_detected!("avx512f") {
        return Err("avx512f_unavailable".to_string());
    }
    let input_dim = 5120usize;
    let output_dims = [10240usize, 4096usize, 48usize, 48usize];
    let input = (0..input_dim)
        .map(|index| ((index * 29 + 7) % 997) as f32 / 83.0 - 6.0)
        .collect::<Vec<_>>();
    let payloads = output_dims
        .iter()
        .enumerate()
        .map(|(index, output_dim)| payload(input_dim, *output_dim, 19 + index * 23))
        .collect::<Vec<_>>();
    let payload_slices = payloads.iter().map(Vec::as_slice).collect::<Vec<_>>();

    let reference = payload_slices
        .iter()
        .zip(output_dims.iter().copied())
        .map(|(weights, output_dim)| {
            project_host_q1_0_avx512(weights, &input, 1, input_dim, output_dim)
                .map_err(|error| error.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let grouped =
        project_host_q1_0_group_avx512(&payload_slices, &input, 1, input_dim, &output_dims)
            .map_err(|error| error.to_string())?;
    if grouped != reference {
        return Err("grouped_output_not_bitwise_exact".to_string());
    }

    let iterations = 7usize;
    let independent_started = Instant::now();
    for _ in 0..iterations {
        for (weights, output_dim) in payload_slices.iter().zip(output_dims.iter().copied()) {
            std::hint::black_box(
                project_host_q1_0_avx512(weights, &input, 1, input_dim, output_dim)
                    .map_err(|error| error.to_string())?,
            );
        }
    }
    let independent_ms = independent_started.elapsed().as_secs_f64() * 1000.0 / iterations as f64;
    let grouped_started = Instant::now();
    for _ in 0..iterations {
        std::hint::black_box(
            project_host_q1_0_group_avx512(&payload_slices, &input, 1, input_dim, &output_dims)
                .map_err(|error| error.to_string())?,
        );
    }
    let grouped_ms = grouped_started.elapsed().as_secs_f64() * 1000.0 / iterations as f64;
    println!(
        "{{\"ok\":true,\"bitwise_exact\":true,\"iterations\":{iterations},\"independent_ms\":{independent_ms:.6},\"grouped_ms\":{grouped_ms:.6},\"speedup\":{:.6}}}",
        independent_ms / grouped_ms
    );
    Ok(())
}
