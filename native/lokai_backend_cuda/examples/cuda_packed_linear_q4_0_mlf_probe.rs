#[cfg(target_os = "linux")]
mod linux_probe {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        plan_packed_linear, CudaPackedLinearBinding, CudaPackedLinearFormat,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const EXPERT_COUNT: usize = 512;
    const EXPERT_OUTPUT_ROWS: usize = 1280;
    const INPUT_COLS: usize = 2560;
    const Q4_0_BLOCK_VALUES: usize = 32;
    const Q4_0_BLOCK_BYTES: usize = 18;

    struct MlfHeader {
        version: u16,
        dtype_code: u8,
        flags: u8,
        name: String,
        shard_index: u32,
        tensor_offset: u64,
        payload_bytes: u64,
        shape: Vec<u64>,
        payload_start: u64,
    }

    fn read_exact_array<const N: usize>(file: &mut File, label: &str) -> Result<[u8; N], String> {
        let mut value = [0u8; N];
        file.read_exact(&mut value)
            .map_err(|error| format!("read_{label}:{error}"))?;
        Ok(value)
    }

    fn read_header(file: &mut File) -> Result<MlfHeader, String> {
        if read_exact_array::<4>(file, "magic")? != *b"MLF1" {
            return Err("invalid_mlf_magic".into());
        }
        let version = u16::from_le_bytes(read_exact_array(file, "version")?);
        let dtype_code = read_exact_array::<1>(file, "dtype")?[0];
        let flags = read_exact_array::<1>(file, "flags")?[0];
        let name_len = u16::from_le_bytes(read_exact_array(file, "name_len")?) as usize;
        let shard_index = u32::from_le_bytes(read_exact_array(file, "shard_index")?);
        let tensor_offset = u64::from_le_bytes(read_exact_array(file, "tensor_offset")?);
        let payload_bytes = u64::from_le_bytes(read_exact_array(file, "payload_bytes")?);
        let dimension_count =
            u16::from_le_bytes(read_exact_array(file, "dimension_count")?) as usize;
        let mut shape = Vec::with_capacity(dimension_count);
        for _ in 0..dimension_count {
            shape.push(u64::from_le_bytes(read_exact_array(file, "dimension")?));
        }
        let mut name = vec![0u8; name_len];
        file.read_exact(&mut name)
            .map_err(|error| format!("read_name:{error}"))?;
        let name = String::from_utf8(name).map_err(|error| format!("name_utf8:{error}"))?;
        let payload_start = file
            .stream_position()
            .map_err(|error| format!("payload_position:{error}"))?;
        Ok(MlfHeader {
            version,
            dtype_code,
            flags,
            name,
            shard_index,
            tensor_offset,
            payload_bytes,
            shape,
            payload_start,
        })
    }

    fn read_expert_payload(
        path: &Path,
        expert_index: usize,
    ) -> Result<(MlfHeader, Vec<u8>), String> {
        let mut file = File::open(path).map_err(|error| format!("open_mlf:{error}"))?;
        let header = read_header(&mut file)?;
        if header.version != 1
            || header.dtype_code != 3
            || header.flags != 0
            || header.shard_index != 0
            || header.tensor_offset != 0
            || header.shape
                != [
                    EXPERT_COUNT as u64,
                    EXPERT_OUTPUT_ROWS as u64,
                    INPUT_COLS as u64,
                ]
            || !header.name.ends_with(".mlp.experts.gate_up_proj")
        {
            return Err("qwen38_q4_0_gate_up_header_contract".into());
        }
        if expert_index >= EXPERT_COUNT {
            return Err(format!("expert_index_out_of_range:{expert_index}"));
        }
        let row_bytes = INPUT_COLS / Q4_0_BLOCK_VALUES * Q4_0_BLOCK_BYTES;
        let expert_bytes = EXPERT_OUTPUT_ROWS
            .checked_mul(row_bytes)
            .ok_or_else(|| "expert_payload_overflow".to_string())?;
        let expected_payload = EXPERT_COUNT
            .checked_mul(expert_bytes)
            .ok_or_else(|| "tensor_payload_overflow".to_string())?;
        if header.payload_bytes != expected_payload as u64 {
            return Err(format!(
                "qwen38_q4_0_payload_geometry:{}!={expected_payload}",
                header.payload_bytes
            ));
        }
        let expert_offset = expert_index
            .checked_mul(expert_bytes)
            .ok_or_else(|| "expert_offset_overflow".to_string())?;
        file.seek(SeekFrom::Start(header.payload_start + expert_offset as u64))
            .map_err(|error| format!("seek_expert:{error}"))?;
        let mut payload = vec![0u8; expert_bytes];
        file.read_exact(&mut payload)
            .map_err(|error| format!("read_expert:{error}"))?;
        Ok((header, payload))
    }

    fn f32_comparison(reference: &[f32], candidate: &[f32]) -> serde_json::Value {
        let mut squared_error = 0.0f64;
        let mut squared_reference = 0.0f64;
        let mut max_absolute_error = 0.0f64;
        let mut finite = true;
        for (&expected, &actual) in reference.iter().zip(candidate) {
            finite &= expected.is_finite() && actual.is_finite();
            let expected = f64::from(expected);
            let actual = f64::from(actual);
            let delta = actual - expected;
            squared_error += delta * delta;
            squared_reference += expected * expected;
            max_absolute_error = max_absolute_error.max(delta.abs());
        }
        let normalized_rms = (squared_error / squared_reference.max(f64::MIN_POSITIVE)).sqrt();
        json!({
            "finite": finite,
            "maximum_absolute_difference": max_absolute_error,
            "normalized_rms": normalized_rms,
            "value_count": candidate.len(),
            "passed": finite && normalized_rms <= 1.0e-5,
        })
    }

    fn sha256(payload: &[u8]) -> String {
        format!("{:x}", Sha256::digest(payload))
    }

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let path = PathBuf::from(args.next().ok_or_else(|| {
            "usage: cuda_packed_linear_q4_0_mlf_probe MLF [BATCH] [EXPERT] [ARCH]".to_string()
        })?);
        let batch = args
            .next()
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|error| format!("invalid_batch:{error}"))?
            .unwrap_or(16);
        let expert_index = args
            .next()
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|error| format!("invalid_expert_index:{error}"))?
            .unwrap_or(0);
        let architecture = args.next().unwrap_or_else(|| "compute_86".to_string());
        if args.next().is_some() {
            return Err("unexpected_argument".into());
        }
        let (header, packed) = read_expert_payload(&path, expert_index)?;
        let input = (0..batch * INPUT_COLS)
            .map(|index| {
                let row = index / INPUT_COLS;
                let column = index % INPUT_COLS;
                let sign = if (row + column) % 3 == 0 { -1.0 } else { 1.0 };
                sign * ((column % 127) as f32 + 1.0) / 256.0
            })
            .collect::<Vec<_>>();
        let plan = plan_packed_linear(
            CudaPackedLinearFormat::Q4_0,
            batch,
            INPUT_COLS,
            EXPERT_OUTPUT_ROWS,
            1.0,
            0.0,
        )?;
        if plan.packed_weight_bytes != packed.len() {
            return Err(format!(
                "plan_payload_mismatch:{}!={}",
                plan.packed_weight_bytes,
                packed.len()
            ));
        }

        let cpu_started = Instant::now();
        let reference = lokai_quant_q4_q5_q8::project_batch_q4_avx2(
            &packed,
            &input,
            batch,
            INPUT_COLS,
            EXPERT_OUTPUT_ROWS,
        )
        .map_err(|error| error.to_string())?;
        let cpu_us = cpu_started.elapsed().as_micros();

        let bind_started = Instant::now();
        let binding = CudaPackedLinearBinding::bind_with_device_weight_cache(
            &architecture,
            64 * 1024 * 1024,
        )?;
        let bind_us = bind_started.elapsed().as_micros();
        let cold_started = Instant::now();
        let (cold_output, cold) = binding.execute_host_for_validation(plan, &packed, &input)?;
        let cold_us = cold_started.elapsed().as_micros();
        let resident_started = Instant::now();
        let (resident_output, resident) =
            binding.execute_host_for_validation(plan, &packed, &input)?;
        let resident_us = resident_started.elapsed().as_micros();
        let cold_comparison = f32_comparison(&reference, &cold_output);
        let resident_comparison = f32_comparison(&reference, &resident_output);
        let passed = cold_comparison["passed"].as_bool() == Some(true)
            && resident_comparison["passed"].as_bool() == Some(true)
            && resident.packed_weight_cache_hit
            && resident.packed_weight_bytes_uploaded == 0;
        let receipt = json!({
            "schema": "lokai.qwen38.flash_next.q4_0_actual_mlf_component_probe.v1",
            "status": if passed { "passed" } else { "failed" },
            "production_admission": false,
            "source": {
                "mlf_name": path.file_name().and_then(|value| value.to_str()),
                "tensor_name": header.name,
                "tensor_shape": header.shape,
                "expert_index": expert_index,
                "expert_payload_bytes": packed.len(),
                "expert_payload_sha256": sha256(&packed),
            },
            "shape": {
                "batch": batch,
                "input_cols": INPUT_COLS,
                "output_rows": EXPERT_OUTPUT_ROWS,
            },
            "timing_us": {
                "cpu_avx2_reference": cpu_us,
                "cuda_bind": bind_us,
                "cuda_cold_host_envelope": cold_us,
                "cuda_resident_host_envelope": resident_us,
            },
            "cold": {
                "comparison": cold_comparison,
                "weight_cache_hit": cold.packed_weight_cache_hit,
                "weight_bytes_uploaded": cold.packed_weight_bytes_uploaded,
                "submission_us": cold.submission_us,
                "scratch_reused": cold.scratch_reused,
            },
            "resident": {
                "comparison": resident_comparison,
                "weight_cache_hit": resident.packed_weight_cache_hit,
                "weight_bytes_uploaded": resident.packed_weight_bytes_uploaded,
                "submission_us": resident.submission_us,
                "scratch_reused": resident.scratch_reused,
            },
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&receipt).map_err(|error| error.to_string())?
        );
        if passed {
            Ok(())
        } else {
            Err("qwen38_q4_0_actual_mlf_component_probe_failed".into())
        }
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux_probe::run() {
        eprintln!("cuda_packed_linear_q4_0_mlf_probe_failed={error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("cuda_packed_linear_q4_0_mlf_probe requires Linux CUDA");
}
