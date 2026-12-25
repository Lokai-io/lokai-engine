use lokai_model_qwen3::packed_ffn::{
    execute_qwen3_packed_ffn, Avx2CpuPackedFfnProvider, Qwen3PackedFfnProvider,
    Qwen3PackedFfnWeights, ReferenceCpuPackedFfnProvider,
};
use lokai_quant_dispatch::{PackedFormat, PackedMatrix};
use std::error::Error;
use std::time::Instant;

const HIDDEN_SIZE: usize = 2_560;
const INTERMEDIATE_SIZE: usize = 9_728;
const Q8_BLOCK_VALUES: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

fn q8_payload(input_dim: usize, output_dim: usize) -> Vec<u8> {
    let row_bytes = input_dim / Q8_BLOCK_VALUES * Q8_BLOCK_BYTES;
    let mut payload = vec![0u8; output_dim * row_bytes];
    for row in 0..output_dim {
        for block in 0..input_dim / Q8_BLOCK_VALUES {
            let start = row * row_bytes + block * Q8_BLOCK_BYTES;
            payload[start..start + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for index in 0..Q8_BLOCK_VALUES {
                payload[start + 2 + index] = if (row + block + index) % 2 == 0 {
                    1
                } else {
                    (-1i8) as u8
                };
            }
        }
    }
    payload
}

fn matrix(payload: &[u8], input_dim: usize, output_dim: usize) -> PackedMatrix<'_> {
    PackedMatrix {
        format: PackedFormat::Q8_0,
        payload,
        input_dim,
        output_dim,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let rows = std::env::args()
        .nth(1)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(1);
    let repetitions = std::env::args()
        .nth(2)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(3);
    let provider_name = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "reference".into());
    if rows == 0 || repetitions == 0 {
        return Err("rows and repetitions must be positive".into());
    }

    let gate = q8_payload(HIDDEN_SIZE, INTERMEDIATE_SIZE);
    let up = q8_payload(HIDDEN_SIZE, INTERMEDIATE_SIZE);
    let down = q8_payload(INTERMEDIATE_SIZE, HIDDEN_SIZE);
    let norm = vec![1.0f32; HIDDEN_SIZE];
    let input = (0..rows * HIDDEN_SIZE)
        .map(|index| ((index % 37) as f32 - 18.0) / 37.0)
        .collect::<Vec<_>>();
    let weights = || Qwen3PackedFfnWeights {
        post_attention_norm: &norm,
        gate: matrix(&gate, HIDDEN_SIZE, INTERMEDIATE_SIZE),
        up: matrix(&up, HIDDEN_SIZE, INTERMEDIATE_SIZE),
        down: matrix(&down, INTERMEDIATE_SIZE, HIDDEN_SIZE),
    };
    let reference_provider = ReferenceCpuPackedFfnProvider;
    let avx2_provider = Avx2CpuPackedFfnProvider;
    let provider: &dyn Qwen3PackedFfnProvider = match provider_name.as_str() {
        "reference" => &reference_provider,
        "avx2" => &avx2_provider,
        _ => return Err("provider must be reference or avx2".into()),
    };

    let _warm = execute_qwen3_packed_ffn(provider, &input, rows, 1.0e-6, weights())?;
    let mut elapsed_ms = Vec::with_capacity(repetitions);
    let mut output_fingerprint = 0u64;
    for _ in 0..repetitions {
        let started = Instant::now();
        let output = execute_qwen3_packed_ffn(provider, &input, rows, 1.0e-6, weights())?;
        elapsed_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
        output_fingerprint = output.hidden.iter().fold(0u64, |value, item| {
            value.rotate_left(5) ^ u64::from(item.to_bits())
        });
    }
    let mean_ms = elapsed_ms.iter().sum::<f64>() / elapsed_ms.len() as f64;
    println!(
        "{{\"schema\":\"lokai.qwen3.q8-ffn-probe.v1\",\"provider\":\"{}\",\"rows\":{rows},\"hidden_size\":{HIDDEN_SIZE},\"intermediate_size\":{INTERMEDIATE_SIZE},\"packed_source_bytes\":{},\"repetitions\":{repetitions},\"elapsed_ms\":{:?},\"mean_ms\":{mean_ms:.6},\"output_fingerprint\":\"{output_fingerprint:016x}\"}}",
        provider.provider_id(),
        gate.len() + up.len() + down.len(),
        elapsed_ms,
    );
    Ok(())
}
