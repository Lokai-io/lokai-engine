#[cfg(target_os = "linux")]
fn main() -> Result<(), String> {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        plan_packed_linear, CudaPackedLinearBinding, CudaPackedLinearFormat,
    };
    use std::time::Instant;

    let mut args = std::env::args().skip(1);
    let architecture = args.next().unwrap_or_else(|| "compute_86".to_string());
    let batch = parse_arg(args.next(), 4, "batch")?;
    let input_cols = parse_arg(args.next(), 512, "input_cols")?;
    let output_rows = parse_arg(args.next(), 256, "output_rows")?;
    let plan = plan_packed_linear(
        CudaPackedLinearFormat::Q2_0,
        batch,
        input_cols,
        output_rows,
        1.0,
        0.0,
    )?;

    let blocks_per_row = input_cols / 64;
    let mut packed = vec![0u8; plan.packed_weight_bytes];
    for row in 0..output_rows {
        for block in 0..blocks_per_row {
            let base = (row * blocks_per_row + block) * 18;
            packed[base..base + 2].copy_from_slice(&0x3400u16.to_le_bytes());
            for index in 0..64 {
                let code = ((row + block + index) & 3) as u8;
                packed[base + 2 + index / 4] |= code << ((index & 3) * 2);
            }
        }
    }
    let input = (0..batch * input_cols)
        .map(|index| ((index % 257) as f32 - 128.0) / 97.0)
        .collect::<Vec<_>>();

    let cpu_started = Instant::now();
    let expected =
        lokai_quant_q2::project_q2_0_batch(&packed, &input, batch, input_cols, output_rows)
            .map_err(|error| error.to_string())?;
    let cpu_us = cpu_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;

    let bind_started = Instant::now();
    let binding = CudaPackedLinearBinding::bind(&architecture)?;
    let bind_us = bind_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
    let gpu_started = Instant::now();
    let (actual, launch) = binding.execute_host_for_validation(plan, &packed, &input)?;
    let gpu_us = gpu_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;

    let mut max_abs = 0.0f32;
    let mut squared_error = 0.0f64;
    let mut squared_reference = 0.0f64;
    for (reference, candidate) in expected.iter().zip(&actual) {
        let delta = f64::from(*candidate) - f64::from(*reference);
        max_abs = max_abs.max(delta.abs() as f32);
        squared_error += delta * delta;
        squared_reference += f64::from(*reference) * f64::from(*reference);
    }
    let normalized_rms = if squared_reference == 0.0 {
        squared_error.sqrt()
    } else {
        (squared_error / squared_reference).sqrt()
    };
    let parity = normalized_rms <= 1.0e-5;
    let receipt = serde_json::json!({
        "schema": "lokai.cuda_packed_linear_q2_component_probe.v1",
        "status": if parity { "passed" } else { "failed" },
        "provider": "lokai_backend_cuda::cuda_packed_linear_runtime",
        "primitive": "packed_linear",
        "storage_format": plan.format.storage_format(),
        "architecture": architecture,
        "shape": {
            "batch": batch,
            "input_cols": input_cols,
            "output_rows": output_rows,
            "packed_weight_bytes": plan.packed_weight_bytes,
        },
        "source": {
            "sha256": hex(&binding.identity().source_sha256),
            "bytes": binding.identity().source_bytes,
        },
        "timing": {
            "bind_us": bind_us,
            "cpu_reference_us": cpu_us,
            "gpu_host_envelope_us": gpu_us,
            "gpu_submission_us": launch.submission_us,
            "envelope_speedup": if gpu_us == 0 { 0.0 } else { cpu_us as f64 / gpu_us as f64 },
        },
        "parity": {
            "passed": parity,
            "maximum_absolute_difference": max_abs,
            "normalized_rms": normalized_rms,
            "value_count": actual.len(),
        },
        "lifecycle": {
            "launches": launch.launches,
            "completion_deferred_to_caller": launch.completion_deferred_to_caller,
            "dense_weight_materialized": false,
        },
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&receipt).map_err(|error| error.to_string())?
    );
    if parity {
        Ok(())
    } else {
        Err(format!(
            "cuda_packed_linear_q2_parity_failed:max_abs={max_abs}:normalized_rms={normalized_rms}"
        ))
    }
}

#[cfg(target_os = "linux")]
fn parse_arg(value: Option<String>, default: usize, label: &str) -> Result<usize, String> {
    value.map_or(Ok(default), |raw| {
        raw.parse::<usize>()
            .map_err(|error| format!("invalid_{label}:{raw}:{error}"))
    })
}

#[cfg(target_os = "linux")]
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("cuda_packed_linear_q2_probe requires Linux CUDA");
    std::process::exit(2);
}
