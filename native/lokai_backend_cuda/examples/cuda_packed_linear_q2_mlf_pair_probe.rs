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
    const OUTPUT_ROWS: usize = 640;
    const INPUT_COLS: usize = 2560;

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
        Ok(MlfHeader {
            version,
            dtype_code,
            flags,
            name: String::from_utf8(name).map_err(|error| format!("name_utf8:{error}"))?,
            shard_index,
            tensor_offset,
            payload_bytes,
            shape,
            payload_start: file
                .stream_position()
                .map_err(|error| format!("payload_position:{error}"))?,
        })
    }

    fn read_expert_payload(
        path: &Path,
        expert_index: usize,
        expected_suffix: &str,
    ) -> Result<(MlfHeader, Vec<u8>), String> {
        let mut file = File::open(path).map_err(|error| format!("open_mlf:{error}"))?;
        let header = read_header(&mut file)?;
        if header.version != 1
            || header.dtype_code != 3
            || header.flags != 0
            || header.shard_index != 0
            || header.tensor_offset != 0
            || header.shape != [INPUT_COLS as u64, OUTPUT_ROWS as u64, EXPERT_COUNT as u64]
            || !header.name.ends_with(expected_suffix)
        {
            return Err(format!("qwen38_q2_header_contract:{}", header.name));
        }
        if expert_index >= EXPERT_COUNT || header.payload_bytes % EXPERT_COUNT as u64 != 0 {
            return Err(format!("qwen38_q2_expert_geometry:{expert_index}"));
        }
        let expert_bytes = usize::try_from(header.payload_bytes / EXPERT_COUNT as u64)
            .map_err(|_| "expert_payload_overflow".to_string())?;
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

    fn comparison(reference: &[f32], candidate: &[f32]) -> serde_json::Value {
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
        let gate_path = PathBuf::from(args.next().ok_or_else(|| {
            "usage: cuda_packed_linear_q2_mlf_pair_probe GATE UP [BATCH] [EXPERT] [ARCH]"
                .to_string()
        })?);
        let up_path = PathBuf::from(
            args.next()
                .ok_or_else(|| "q2_up_mlf_path_required".to_string())?,
        );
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
        let (gate_header, gate) =
            read_expert_payload(&gate_path, expert_index, ".ffn_gate_exps.weight")?;
        let (up_header, up) = read_expert_payload(&up_path, expert_index, ".ffn_up_exps.weight")?;
        let input = (0..batch * INPUT_COLS)
            .map(|index| {
                let row = index / INPUT_COLS;
                let column = index % INPUT_COLS;
                let sign = if (row + column) % 3 == 0 { -1.0 } else { 1.0 };
                sign * ((column % 127) as f32 + 1.0) / 256.0
            })
            .collect::<Vec<_>>();
        let plan = plan_packed_linear(
            CudaPackedLinearFormat::Q2_0,
            batch,
            INPUT_COLS,
            OUTPUT_ROWS,
            1.0,
            0.0,
        )?;
        if plan.packed_weight_bytes != gate.len() || gate.len() != up.len() {
            return Err("q2_pair_plan_payload_mismatch".into());
        }

        let cpu_started = Instant::now();
        let gate_reference =
            lokai_quant_q2::project_q2_0_batch(&gate, &input, batch, INPUT_COLS, OUTPUT_ROWS)
                .map_err(|error| error.to_string())?;
        let up_reference =
            lokai_quant_q2::project_q2_0_batch(&up, &input, batch, INPUT_COLS, OUTPUT_ROWS)
                .map_err(|error| error.to_string())?;
        let cpu_us = cpu_started.elapsed().as_micros();

        let bind_started = Instant::now();
        let binding = CudaPackedLinearBinding::bind_with_device_weight_cache(
            &architecture,
            64 * 1024 * 1024,
        )?;
        let bind_us = bind_started.elapsed().as_micros();
        let cold_started = Instant::now();
        let ((cold_gate, cold_up), (cold_gate_receipt, cold_up_receipt)) =
            binding.execute_pair_host_for_validation(plan, &gate, plan, &up, &input, true)?;
        let cold_us = cold_started.elapsed().as_micros();
        let resident_started = Instant::now();
        let ((resident_gate, resident_up), (resident_gate_receipt, resident_up_receipt)) =
            binding.execute_pair_host_for_validation(plan, &gate, plan, &up, &input, true)?;
        let resident_us = resident_started.elapsed().as_micros();
        let cold_gate_comparison = comparison(&gate_reference, &cold_gate);
        let cold_up_comparison = comparison(&up_reference, &cold_up);
        let resident_gate_comparison = comparison(&gate_reference, &resident_gate);
        let resident_up_comparison = comparison(&up_reference, &resident_up);
        let passed = cold_gate_comparison["passed"].as_bool() == Some(true)
            && cold_up_comparison["passed"].as_bool() == Some(true)
            && resident_gate_comparison["passed"].as_bool() == Some(true)
            && resident_up_comparison["passed"].as_bool() == Some(true)
            && resident_gate_receipt.packed_weight_cache_hit
            && resident_up_receipt.packed_weight_cache_hit
            && resident_gate_receipt.packed_weight_bytes_uploaded == 0
            && resident_up_receipt.packed_weight_bytes_uploaded == 0;
        let receipt = json!({
            "schema": "lokai.qwen38.flash_next.q2_0_actual_mlf_pair_probe.v1",
            "status": if passed { "passed" } else { "failed" },
            "production_admission": false,
            "source": {
                "gate_mlf_name": gate_path.file_name().and_then(|value| value.to_str()),
                "up_mlf_name": up_path.file_name().and_then(|value| value.to_str()),
                "gate_tensor_name": gate_header.name,
                "up_tensor_name": up_header.name,
                "expert_index": expert_index,
                "expert_payload_bytes_each": gate.len(),
                "gate_payload_sha256": sha256(&gate),
                "up_payload_sha256": sha256(&up),
            },
            "shape": {
                "batch": batch,
                "input_cols": INPUT_COLS,
                "output_rows_each": OUTPUT_ROWS,
                "combined_output_rows": OUTPUT_ROWS * 2,
            },
            "timing_us": {
                "cpu_q2_reference_pair": cpu_us,
                "cuda_bind": bind_us,
                "cuda_cold_parallel_pair_host_envelope": cold_us,
                "cuda_resident_parallel_pair_host_envelope": resident_us,
            },
            "cold": {
                "gate_comparison": cold_gate_comparison,
                "up_comparison": cold_up_comparison,
                "gate_weight_cache_hit": cold_gate_receipt.packed_weight_cache_hit,
                "up_weight_cache_hit": cold_up_receipt.packed_weight_cache_hit,
                "weight_bytes_uploaded": cold_gate_receipt.packed_weight_bytes_uploaded
                    + cold_up_receipt.packed_weight_bytes_uploaded,
            },
            "resident": {
                "gate_comparison": resident_gate_comparison,
                "up_comparison": resident_up_comparison,
                "gate_weight_cache_hit": resident_gate_receipt.packed_weight_cache_hit,
                "up_weight_cache_hit": resident_up_receipt.packed_weight_cache_hit,
                "weight_bytes_uploaded": resident_gate_receipt.packed_weight_bytes_uploaded
                    + resident_up_receipt.packed_weight_bytes_uploaded,
            },
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&receipt).map_err(|error| error.to_string())?
        );
        if passed {
            Ok(())
        } else {
            Err("qwen38_q2_0_actual_mlf_pair_probe_failed".into())
        }
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux_probe::run() {
        eprintln!("cuda_packed_linear_q2_mlf_pair_probe_failed={error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("cuda_packed_linear_q2_mlf_pair_probe requires Linux CUDA");
}
