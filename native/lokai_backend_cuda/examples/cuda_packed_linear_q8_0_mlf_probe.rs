#[cfg(target_os = "linux")]
mod linux_probe {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        plan_packed_linear, CudaPackedLinearBinding, CudaPackedLinearFormat,
    };
    use lokai_quant_q4_q5_q8::{
        project_batch_q8_activations_reference, project_batch_q8_avx2, quantize_activations_q8,
        Q8_0_BLOCK_BYTES,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::fs::File;
    use std::io::Read;
    use std::path::PathBuf;
    use std::time::Instant;

    const BLOCK_VALUES: usize = 32;

    fn read_exact_array<const N: usize>(file: &mut File, label: &str) -> Result<[u8; N], String> {
        let mut value = [0u8; N];
        file.read_exact(&mut value)
            .map_err(|error| format!("read_{label}:{error}"))?;
        Ok(value)
    }

    fn read_q8_rows(
        path: &PathBuf,
        output_rows: usize,
    ) -> Result<(String, usize, Vec<u8>), String> {
        let mut file = File::open(path).map_err(|error| format!("open_mlf:{error}"))?;
        if read_exact_array::<4>(&mut file, "magic")? != *b"MLF1" {
            return Err("invalid_mlf_magic".into());
        }
        let version = u16::from_le_bytes(read_exact_array(&mut file, "version")?);
        let dtype_code = read_exact_array::<1>(&mut file, "dtype")?[0];
        let flags = read_exact_array::<1>(&mut file, "flags")?[0];
        let name_len = u16::from_le_bytes(read_exact_array(&mut file, "name_len")?) as usize;
        let shard_index = u32::from_le_bytes(read_exact_array(&mut file, "shard_index")?);
        let tensor_offset = u64::from_le_bytes(read_exact_array(&mut file, "tensor_offset")?);
        let payload_bytes = u64::from_le_bytes(read_exact_array(&mut file, "payload_bytes")?);
        let dimensions =
            u16::from_le_bytes(read_exact_array(&mut file, "dimension_count")?) as usize;
        let shape = (0..dimensions)
            .map(|_| read_exact_array(&mut file, "dimension").map(u64::from_le_bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let mut name = vec![0u8; name_len];
        file.read_exact(&mut name)
            .map_err(|error| format!("read_name:{error}"))?;
        let name = String::from_utf8(name).map_err(|error| format!("name_utf8:{error}"))?;
        if version != 1
            || dtype_code != 3
            || flags != 0
            || shard_index != 0
            || tensor_offset != 0
            || shape.len() != 2
        {
            return Err(format!(
                "q8_mlf_header_contract:{version}:{dtype_code}:{shape:?}"
            ));
        }
        let available_rows = usize::try_from(shape[0]).map_err(|_| "rows_overflow".to_string())?;
        let input_cols = usize::try_from(shape[1]).map_err(|_| "cols_overflow".to_string())?;
        if output_rows == 0
            || output_rows > available_rows
            || input_cols == 0
            || input_cols % BLOCK_VALUES != 0
        {
            return Err("q8_mlf_shape_contract".into());
        }
        let row_bytes = input_cols / BLOCK_VALUES * Q8_0_BLOCK_BYTES;
        let expected_payload = available_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| "payload_overflow".to_string())?;
        if payload_bytes != expected_payload as u64 {
            return Err(format!(
                "q8_mlf_payload:{payload_bytes}!={expected_payload}"
            ));
        }
        let selected_bytes = output_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| "selected_payload_overflow".to_string())?;
        let mut packed = vec![0u8; selected_bytes];
        file.read_exact(&mut packed)
            .map_err(|error| format!("read_payload:{error}"))?;
        Ok((name, input_cols, packed))
    }

    fn comparison(reference: &[f32], candidate: &[f32]) -> serde_json::Value {
        let mut squared_error = 0.0f64;
        let mut squared_reference = 0.0f64;
        let mut maximum_absolute_difference = 0.0f64;
        let mut finite = reference.len() == candidate.len();
        for (&expected, &actual) in reference.iter().zip(candidate) {
            finite &= expected.is_finite() && actual.is_finite();
            let delta = f64::from(actual) - f64::from(expected);
            squared_error += delta * delta;
            squared_reference += f64::from(expected) * f64::from(expected);
            maximum_absolute_difference = maximum_absolute_difference.max(delta.abs());
        }
        let normalized_rms = (squared_error / squared_reference.max(f64::MIN_POSITIVE)).sqrt();
        json!({
            "finite": finite,
            "maximum_absolute_difference": maximum_absolute_difference,
            "normalized_rms": normalized_rms,
            "value_count": candidate.len(),
        })
    }

    fn sha256(payload: &[u8]) -> String {
        format!("{:x}", Sha256::digest(payload))
    }

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let path = PathBuf::from(args.next().ok_or_else(|| {
            "usage: cuda_packed_linear_q8_0_mlf_probe MLF [BATCH] [OUTPUT_ROWS] [ARCH]".to_string()
        })?);
        let batch = args
            .next()
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|error| format!("invalid_batch:{error}"))?
            .unwrap_or(8);
        let output_rows = args
            .next()
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|error| format!("invalid_output_rows:{error}"))?
            .unwrap_or(256);
        let architecture = args.next().unwrap_or_else(|| "compute_86".to_string());
        if batch == 0 || args.next().is_some() {
            return Err("invalid_arguments".into());
        }
        let (tensor_name, input_cols, packed) = read_q8_rows(&path, output_rows)?;
        let input = (0..batch * input_cols)
            .map(|index| {
                let row = index / input_cols;
                let column = index % input_cols;
                let sign = if (row + column) % 5 < 2 { -1.0 } else { 1.0 };
                sign * ((column * 17 + row * 13) % 509 + 1) as f32 / 257.0
            })
            .collect::<Vec<_>>();
        let exact_started = Instant::now();
        let exact = project_batch_q8_avx2(&packed, &input, batch, input_cols, output_rows)
            .map_err(|error| error.to_string())?;
        let exact_us = exact_started.elapsed().as_micros();
        let activations = quantize_activations_q8(&input, batch, input_cols)
            .map_err(|error| error.to_string())?;
        let q8_reference =
            project_batch_q8_activations_reference(&packed, &activations, output_rows)
                .map_err(|error| error.to_string())?;
        let plan = plan_packed_linear(
            CudaPackedLinearFormat::Q8_0,
            batch,
            input_cols,
            output_rows,
            1.0,
            0.0,
        )?;
        let bind_started = Instant::now();
        let binding = CudaPackedLinearBinding::bind_with_device_weight_cache(
            &architecture,
            64 * 1024 * 1024,
        )?;
        let bind_us = bind_started.elapsed().as_micros();
        let cold_started = Instant::now();
        let (cold_output, cold) = binding.execute_host_for_validation(plan, &packed, &input)?;
        let cold_us = cold_started.elapsed().as_micros();
        let warm_started = Instant::now();
        let (warm_output, warm) = binding.execute_host_for_validation(plan, &packed, &input)?;
        let warm_us = warm_started.elapsed().as_micros();
        let q8_comparison = comparison(&q8_reference, &warm_output);
        let exact_comparison = comparison(&exact, &warm_output);
        let cold_warm_comparison = comparison(&cold_output, &warm_output);
        let passed = q8_comparison["finite"].as_bool() == Some(true)
            && q8_comparison["normalized_rms"]
                .as_f64()
                .unwrap_or(f64::INFINITY)
                <= 1.0e-5
            && cold_warm_comparison["normalized_rms"]
                .as_f64()
                .unwrap_or(f64::INFINITY)
                == 0.0
            && warm.packed_weight_cache_hit;
        let receipt = json!({
            "schema": "lokai.cuda.q8_0_q8_1.prompt_tile_component.v1",
            "status": if passed { "passed" } else { "failed" },
            "production_admission": false,
            "source": {
                "path": path,
                "tensor_name": tensor_name,
                "payload_bytes": packed.len(),
                "payload_sha256": sha256(&packed),
            },
            "shape": {"batch": batch, "input_cols": input_cols, "output_rows": output_rows},
            "comparison": {
                "prepared_q8_reference": q8_comparison,
                "exact_f32_activation_reference": exact_comparison,
                "cold_warm": cold_warm_comparison,
            },
            "timing_us": {
                "exact_cpu_reference": exact_us,
                "cuda_bind": bind_us,
                "cuda_cold_host_envelope": cold_us,
                "cuda_warm_host_envelope": warm_us,
            },
            "runtime": {
                "rows8_canary": std::env::var("LOKAI_QWEN4EXP_CUDA_Q8_0_Q8_1_ROWS8_CANARY").ok(),
                "prequant_rows8_canary": std::env::var(
                    "LOKAI_QWEN4EXP_CUDA_Q8_0_Q8_1_PREQUANT_ROWS8_CANARY"
                ).ok(),
                "cold_weight_cache_hit": cold.packed_weight_cache_hit,
                "warm_weight_cache_hit": warm.packed_weight_cache_hit,
                "warm_submission_us": warm.submission_us,
            },
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&receipt).map_err(|error| error.to_string())?
        );
        if passed {
            Ok(())
        } else {
            Err("q8_0_q8_1_prompt_tile_component_failed".into())
        }
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux_probe::run() {
        eprintln!("cuda_packed_linear_q8_0_mlf_probe_failed={error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("cuda_packed_linear_q8_0_mlf_probe requires Linux CUDA");
}
