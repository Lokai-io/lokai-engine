//! Layout/numeric check, not a model-throughput qualification.
#[cfg(target_os = "linux")]
fn main() -> Result<(), String> {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        plan_packed_linear, CudaPackedLinearBinding, CudaPackedLinearFormat,
    };
    let batch = 257usize;
    let cols = 256usize;
    let rows = 33usize;
    let levels = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    let input = (0..batch * cols)
        .map(|i| ((i * 7 % 33) as f32 - 16.0) / 16.0).collect::<Vec<_>>();
    let mut reports = Vec::new();
    for format in [CudaPackedLinearFormat::Q4_0, CudaPackedLinearFormat::Iq4Nl,
                   CudaPackedLinearFormat::Q5_0] {
        let plan = plan_packed_linear(format, batch, cols, rows, 1.0, 0.0)?;
        let mut packed = vec![0u8; plan.packed_weight_bytes];
        let mut decoded = vec![0.0f32; rows * cols];
        for block in 0..rows * cols / 32 {
            let stride = format.block_bytes();
            let base = block * stride;
            packed[base..base + 2].copy_from_slice(&0x3000u16.to_le_bytes());
            let mut high = 0u32;
            for index in 0..32 {
                let code = ((block * 11 + index * 7) %
                    if format == CudaPackedLinearFormat::Q5_0 { 32 } else { 16 }) as u8;
                let offset = if format == CudaPackedLinearFormat::Q5_0 { 6 } else { 2 };
                packed[base + offset + index % 16] |= (code & 15) << (4 * (index / 16));
                high |= u32::from(code >> 4) << index;
                let value = match format {
                    CudaPackedLinearFormat::Iq4Nl => levels[usize::from(code)],
                    CudaPackedLinearFormat::Q5_0 => i32::from(code) - 16,
                    _ => i32::from(code) - 8,
                };
                decoded[block * 32 + index] = value as f32 * 0.125;
            }
            if format == CudaPackedLinearFormat::Q5_0 {
                packed[base + 2..base + 6].copy_from_slice(&high.to_le_bytes());
            }
        }
        let mut expected = vec![0.0f32; batch * rows];
        for token in 0..batch {
            for row in 0..rows {
                expected[token * rows + row] = input[token * cols..(token + 1) * cols].iter()
                    .zip(&decoded[row * cols..(row + 1) * cols])
                    .map(|(x, w)| x * w).sum();
            }
        }
        let binding = CudaPackedLinearBinding::bind("compute_86")?;
        let (actual, receipt) = binding.execute_host_for_validation(plan, &packed, &input)?;
        let maximum_error = actual.iter().zip(&expected)
            .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        if actual.len() != expected.len() || actual.iter().any(|v| !v.is_finite()) || maximum_error != 0.0 {
            return Err(format!("classic_large_batch_parity_failed:{format:?}:max_error={maximum_error}"));
        }
        reports.push(serde_json::json!({"format": format.storage_format(),
            "values": actual.len(), "maximum_absolute_error": maximum_error,
            "launches": receipt.launches}));
    }
    println!("{}", serde_json::json!({"schema": "lokai.classic-large-batch-layout-check.v1",
        "model_throughput_qualified": false, "cases": reports}));
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("classic_large_batch_parity requires an isolated Linux CUDA device");
    std::process::exit(1);
}
