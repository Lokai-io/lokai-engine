#[cfg(target_os = "linux")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        plan_packed_linear, CudaPackedLinearBinding, CudaPackedLinearFormat,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::time::Instant;

    // A single-threaded probe owns its environment and both bindings.
    let mode = std::env::args().nth(2).unwrap_or_else(|| "q8".into());
    if !matches!(mode.as_str(), "q8" | "full" | "mmq") {
        return Err("mode must be q8, full, or mmq".into());
    }
    std::env::set_var("LOKAI_CUDA_PACKED_Q4_K_Q8_PROMPT_CANARY", "0");
    std::env::set_var("LOKAI_CUDA_PACKED_Q4_K_FULL_TILE_CANARY", "0");
    std::env::set_var("LOKAI_CUDA_PACKED_Q4_K_BLOCK_ROWS8_CANARY", "0");
    std::env::remove_var("LOKAI_QWEN4EXP_CUDA_Q4_K_MMQ_REFERENCE_LIB");
    std::env::set_var("LOKAI_QWEN4EXP_CUDA_PACKED_K_ROWS16", "1");
    std::env::set_var("LOKAI_QWEN4EXP_CUDA_PACKED_Q4_K_BLOCK_ROWS16", "1");
    let reference =
        CudaPackedLinearBinding::bind_with_device_weight_cache("compute_86", 128 * 1024 * 1024)?;
    if mode == "mmq" {
        let library = std::env::args()
            .nth(3)
            .ok_or("MMQ mode requires a reference library path")?;
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_Q4_K_MMQ_REFERENCE_LIB", library);
    } else {
        std::env::set_var(
            if mode == "q8" {
                "LOKAI_CUDA_PACKED_Q4_K_Q8_PROMPT_CANARY"
            } else {
                "LOKAI_CUDA_PACKED_Q4_K_FULL_TILE_CANARY"
            },
            "1",
        );
    }
    let candidate =
        CudaPackedLinearBinding::bind_with_device_weight_cache("compute_86", 128 * 1024 * 1024)?;
    let candidate_mmq_reference_enabled = candidate.q4_k_mmq_reference_enabled();
    let path = std::env::args().nth(1).ok_or("expected Q4_K MLF path")?;
    let bytes = std::fs::read(&path)?;
    if bytes.len() < 48 || &bytes[..4] != b"MLF1" {
        return Err("invalid MLF header".into());
    }
    let u16_at = |i| u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap());
    let u64_at = |i| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
    if u16_at(4) != 1 || u16_at(30) != 2 || u64_at(14) != 0 {
        return Err("expected unsplit version-1 matrix".into());
    }
    let rows = usize::try_from(u64_at(32))?;
    let cols = usize::try_from(u64_at(40))?;
    let start = 48 + usize::from(u16_at(8));
    let payload_bytes = usize::try_from(u64_at(22))?;
    if cols % 256 != 0
        || payload_bytes != rows * (cols / 256) * 144
        || start + payload_bytes + 8 != bytes.len()
    {
        return Err("not a complete Q4_K payload".into());
    }
    let packed = &bytes[start..start + payload_bytes];
    let mut cases = Vec::new();
    let mut passed = true;
    let batches = match std::env::var("LOKAI_PROMPT_COMPARE_BATCH") {
        Ok(value) => vec![value.parse::<usize>()?],
        Err(std::env::VarError::NotPresent) => vec![1usize, 2, 3, 4, 5, 16, 65, 194, 513],
        Err(error) => return Err(error.into()),
    };
    for batch in batches {
        for pattern in ["zero", "smooth", "outliers"] {
            let input: Vec<f32> = (0..batch * cols)
                .map(|i| {
                    if pattern == "zero" {
                        return 0.0;
                    }
                    let x = ((i * 37 % 1009) as f32 * 0.017).sin();
                    if pattern == "outliers" && i % 83 == 0 {
                        x * 12.0
                    } else {
                        x
                    }
                })
                .collect();
            let alpha = if mode == "mmq" { 1.0 } else { 0.75 };
            let plan =
                plan_packed_linear(CudaPackedLinearFormat::Q4K, batch, cols, rows, alpha, 0.0)?;
            let (expected, reference_receipt) =
                reference.execute_host_for_validation(plan, packed, &input)?;
            let (actual, candidate_receipt) =
                candidate.execute_host_for_validation(plan, packed, &input)?;
            let mut square_error = 0.0f64;
            let mut square_reference = 0.0f64;
            let mut maximum = 0.0f64;
            let mut finite = true;
            for (&x, &y) in expected.iter().zip(&actual) {
                finite &= x.is_finite() && y.is_finite();
                let delta = f64::from(x) - f64::from(y);
                square_error += delta * delta;
                square_reference += f64::from(x) * f64::from(x);
                maximum = maximum.max(delta.abs());
            }
            let nrms = (square_error / square_reference.max(f64::MIN_POSITIVE)).sqrt();
            let exact = expected == actual;
            let approximate = mode == "q8" || mode == "mmq";
            let pass = finite && nrms <= 0.02 && (approximate || exact);
            passed &= pass;
            let mut timings = Vec::new();
            // Host-envelope timings include transfers and are not pure kernel timings.
            for binding in [&reference, &candidate] {
                let begin = Instant::now();
                for _ in 0..3 {
                    let _ = binding.execute_host_for_validation(plan, packed, &input)?;
                }
                timings.push(begin.elapsed().as_secs_f64() * 1000.0 / 3.0);
            }
            cases.push(json!({"batch":batch,"pattern":pattern,"finite":finite,
                "exact":exact,"normalized_rms":nrms,"maximum_absolute_error":maximum,
                "reference_launches":reference_receipt.launches,
                "candidate_launches":candidate_receipt.launches,
                "passed":pass,"reference_host_ms":timings[0],"candidate_host_ms":timings[1]}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema":"lokai.packed-q4-q8-prompt.numeric-probe.v1",
            "mlf":path,"payload_sha256":format!("{:x}",Sha256::digest(packed)),
            "rows":rows,"cols":cols,"passed":passed,"production_admission":false,
            "candidate_mmq_reference_enabled":candidate_mmq_reference_enabled,
            "mode":mode,"nrms_bound":if mode == "q8" {0.02} else {0.0},"cases":cases
        }))?
    );
    if !passed {
        return Err("numeric qualification failed".into());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("Requires Linux CUDA");
}
