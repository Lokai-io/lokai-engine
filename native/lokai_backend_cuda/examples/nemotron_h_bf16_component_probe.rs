#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("nemotron_h_bf16_component_probe requires Linux CUDA");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux::run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use lokai_backend_cuda::qwen36_output_runtime::{
        execute_resident_bf16_projection, Qwen36Bf16ProjectionRequest,
    };
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::fs::{self, File};
    use std::io::{Read, Seek, SeekFrom};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const DEFAULT_TENSOR: &str = "backbone.layers.1.mixer.up_proj.weight";
    const EXPECTED_INPUT_SIZE: usize = 3136;
    const EXPECTED_OUTPUT_SIZE: usize = 12544;
    const SAMPLE_OUTPUTS: usize = 32;

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let source_path = absolute(args.next(), "source safetensors path")?;
        let tensor_identity = args.next().unwrap_or_else(|| DEFAULT_TENSOR.to_string());
        let receipt_path = args.next().map(PathBuf::from);
        if args.next().is_some() {
            return Err(
                "usage: nemotron_h_bf16_component_probe <model.safetensors> [tensor] [receipt.json]"
                    .into(),
            );
        }

        let source_started = Instant::now();
        let (header_bytes, tensor) = read_tensor_header(&source_path, &tensor_identity)?;
        let source_inspection_us = source_started.elapsed().as_micros() as u64;
        if tensor.dtype != "BF16" {
            return Err(format!(
                "nemotron_h_probe_dtype_unsupported:{}:{}",
                tensor_identity, tensor.dtype
            ));
        }
        if tensor.shape != [EXPECTED_OUTPUT_SIZE, EXPECTED_INPUT_SIZE] {
            return Err(format!(
                "nemotron_h_probe_shape_mismatch:{}:{:?}",
                tensor_identity, tensor.shape
            ));
        }

        let payload_start = 8u64
            .checked_add(header_bytes)
            .and_then(|value| value.checked_add(tensor.data_start))
            .ok_or_else(|| "nemotron_h_probe_payload_start_overflow".to_string())?;
        let payload_bytes = tensor
            .data_end
            .checked_sub(tensor.data_start)
            .ok_or_else(|| "nemotron_h_probe_payload_range_invalid".to_string())?;
        let expected_payload_bytes = EXPECTED_OUTPUT_SIZE
            .checked_mul(EXPECTED_INPUT_SIZE)
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| "nemotron_h_probe_payload_bytes_overflow".to_string())?
            as u64;
        if payload_bytes != expected_payload_bytes {
            return Err(format!(
                "nemotron_h_probe_payload_size_mismatch:{payload_bytes}:{expected_payload_bytes}"
            ));
        }

        let input: Vec<f32> = (0..EXPECTED_INPUT_SIZE)
            .map(|index| {
                let centered = ((index * 37 + 11) % 251) as f32 - 125.0;
                centered / 127.0
            })
            .collect();
        let request = Qwen36Bf16ProjectionRequest {
            source_path: source_path.to_string_lossy().into_owned(),
            payload_start,
            payload_bytes,
            tensor_identity: tensor_identity.clone(),
            rows: 1,
            input_size: EXPECTED_INPUT_SIZE,
            output_size: EXPECTED_OUTPUT_SIZE,
            explicit_residency: true,
            automatic_residency: false,
            maximum_resident_bytes: 2 * 1024 * 1024 * 1024,
            reserve_bytes: 256 * 1024 * 1024,
            source_chunk_bytes: 32 * 1024 * 1024,
        };

        let cold = execute_resident_bf16_projection(&request, &input)?;
        let warm = execute_resident_bf16_projection(&request, &input)?;
        if cold.output.len() != EXPECTED_OUTPUT_SIZE || warm.output.len() != EXPECTED_OUTPUT_SIZE {
            return Err("nemotron_h_probe_output_size_mismatch".into());
        }
        if f32_sha256(&cold.output) != f32_sha256(&warm.output) {
            return Err("nemotron_h_probe_cold_warm_output_mismatch".into());
        }

        let sample_indices = evenly_spaced_indices(EXPECTED_OUTPUT_SIZE, SAMPLE_OUTPUTS);
        let oracle_started = Instant::now();
        let oracle = cpu_bf16_projection_samples(
            &source_path,
            payload_start,
            EXPECTED_INPUT_SIZE,
            &input,
            &sample_indices,
        )?;
        let oracle_us = oracle_started.elapsed().as_micros() as u64;
        let mut max_abs_error = 0.0f32;
        let mut max_relative_error = 0.0f32;
        let mut comparisons = Vec::with_capacity(sample_indices.len());
        for (sample_index, expected) in sample_indices.iter().zip(oracle.iter()) {
            let actual = warm.output[*sample_index];
            let abs_error = (actual - *expected).abs();
            let relative_error = abs_error / expected.abs().max(1.0e-6);
            max_abs_error = max_abs_error.max(abs_error);
            max_relative_error = max_relative_error.max(relative_error);
            let tolerance = 0.05 + 0.01 * expected.abs();
            if abs_error > tolerance {
                return Err(format!(
                    "nemotron_h_probe_oracle_mismatch:index={sample_index}:actual={actual}:expected={expected}:abs_error={abs_error}:tolerance={tolerance}"
                ));
            }
            comparisons.push(json!({
                "output_index": sample_index,
                "gpu": actual,
                "cpu_oracle": expected,
                "absolute_error": abs_error,
                "relative_error": relative_error,
            }));
        }

        let receipt = json!({
            "schema_version": "lokai.nemotron_h.bf16_component_probe.v1",
            "ok": true,
            "model_id": "nvidia_nemotron_3_nano_4b_bf16",
            "architecture_family": "nemotron_h",
            "support_boundary": "single_real_tensor_projection_component_only",
            "whole_model_session_claimed": false,
            "source": {
                "path": source_path,
                "file_bytes": fs::metadata(&source_path).map_err(|error| error.to_string())?.len(),
                "safetensors_header_bytes": header_bytes,
                "tensor_identity": tensor_identity,
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "payload_start": payload_start,
                "payload_bytes": payload_bytes,
                "source_inspection_us": source_inspection_us,
            },
            "execution": {
                "backend": "shared_cuda_bf16_projection_component",
                "input_policy": "deterministic_f32_rounded_to_bf16_rne",
                "accumulator": "f32",
                "cold_receipt": cold.receipt,
                "warm_receipt": warm.receipt,
                "cold_output_sha256": f32_sha256(&cold.output),
                "warm_output_sha256": f32_sha256(&warm.output),
            },
            "oracle": {
                "sample_count": sample_indices.len(),
                "cpu_oracle_us": oracle_us,
                "maximum_absolute_error": max_abs_error,
                "maximum_relative_error": max_relative_error,
                "acceptance": "abs_error <= 0.05 + 0.01 * abs(cpu_oracle)",
                "comparisons": comparisons,
            },
            "claims": {
                "full_checkpoint_present": true,
                "real_model_tensor_executed": true,
                "cold_warm_deterministic": true,
                "cpu_oracle_passed": true,
                "native_session": false,
                "stable_abi_runtime_module": false,
                "prefill_provider": false,
                "decode_provider": false,
                "production_admission": false,
            },
        });
        let encoded = serde_json::to_vec_pretty(&receipt).map_err(|error| error.to_string())?;
        if let Some(path) = receipt_path {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            fs::write(path, &encoded).map_err(|error| error.to_string())?;
        }
        println!(
            "{}",
            String::from_utf8(encoded).map_err(|error| error.to_string())?
        );
        Ok(())
    }

    #[derive(Debug)]
    struct TensorHeader {
        dtype: String,
        shape: [usize; 2],
        data_start: u64,
        data_end: u64,
    }

    fn read_tensor_header(
        path: &Path,
        tensor_identity: &str,
    ) -> Result<(u64, TensorHeader), String> {
        let mut file = File::open(path).map_err(|error| error.to_string())?;
        let mut length_bytes = [0u8; 8];
        file.read_exact(&mut length_bytes)
            .map_err(|error| error.to_string())?;
        let header_bytes = u64::from_le_bytes(length_bytes);
        let header_len = usize::try_from(header_bytes)
            .map_err(|_| format!("safetensors_header_too_large:{header_bytes}"))?;
        let mut header = vec![0u8; header_len];
        file.read_exact(&mut header)
            .map_err(|error| error.to_string())?;
        let value: Value = serde_json::from_slice(&header).map_err(|error| error.to_string())?;
        let tensor = value
            .get(tensor_identity)
            .ok_or_else(|| format!("safetensors_tensor_missing:{tensor_identity}"))?;
        let dtype = tensor
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("safetensors_dtype_missing:{tensor_identity}"))?
            .to_string();
        let shape_values = tensor
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("safetensors_shape_missing:{tensor_identity}"))?;
        if shape_values.len() != 2 {
            return Err(format!(
                "safetensors_shape_rank_unsupported:{tensor_identity}:{}",
                shape_values.len()
            ));
        }
        let shape = [
            json_usize(&shape_values[0], "shape[0]")?,
            json_usize(&shape_values[1], "shape[1]")?,
        ];
        let offsets = tensor
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("safetensors_offsets_missing:{tensor_identity}"))?;
        if offsets.len() != 2 {
            return Err(format!("safetensors_offsets_invalid:{tensor_identity}"));
        }
        Ok((
            header_bytes,
            TensorHeader {
                dtype,
                shape,
                data_start: json_u64(&offsets[0], "data_offsets[0]")?,
                data_end: json_u64(&offsets[1], "data_offsets[1]")?,
            },
        ))
    }

    fn cpu_bf16_projection_samples(
        source_path: &Path,
        payload_start: u64,
        input_size: usize,
        input: &[f32],
        output_indices: &[usize],
    ) -> Result<Vec<f32>, String> {
        let input_bf16: Vec<f32> = input
            .iter()
            .map(|value| bf16_to_f32(f32_to_bf16(*value)))
            .collect();
        let row_bytes = input_size
            .checked_mul(2)
            .ok_or_else(|| "nemotron_h_probe_row_bytes_overflow".to_string())?;
        let mut file = File::open(source_path).map_err(|error| error.to_string())?;
        let mut encoded = vec![0u8; row_bytes];
        let mut output = Vec::with_capacity(output_indices.len());
        for output_index in output_indices {
            let offset = payload_start
                .checked_add((*output_index as u64).saturating_mul(row_bytes as u64))
                .ok_or_else(|| "nemotron_h_probe_oracle_offset_overflow".to_string())?;
            file.seek(SeekFrom::Start(offset))
                .map_err(|error| error.to_string())?;
            file.read_exact(&mut encoded)
                .map_err(|error| error.to_string())?;
            let mut sum = 0.0f32;
            for (index, input_value) in input_bf16.iter().enumerate() {
                let start = index * 2;
                let weight = bf16_to_f32(u16::from_le_bytes([encoded[start], encoded[start + 1]]));
                sum += weight * input_value;
            }
            output.push(sum);
        }
        Ok(output)
    }

    fn evenly_spaced_indices(total: usize, count: usize) -> Vec<usize> {
        (0..count)
            .map(|index| index * (total - 1) / (count - 1))
            .collect()
    }

    fn f32_to_bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounding_bias = 0x7fffu32 + ((bits >> 16) & 1);
        ((bits.wrapping_add(rounding_bias)) >> 16) as u16
    }

    fn bf16_to_f32(value: u16) -> f32 {
        f32::from_bits((value as u32) << 16)
    }

    fn f32_sha256(values: &[f32]) -> String {
        let mut hasher = Sha256::new();
        for value in values {
            hasher.update(value.to_le_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    fn json_u64(value: &Value, label: &str) -> Result<u64, String> {
        value
            .as_u64()
            .ok_or_else(|| format!("safetensors_{label}_invalid"))
    }

    fn json_usize(value: &Value, label: &str) -> Result<usize, String> {
        usize::try_from(json_u64(value, label)?)
            .map_err(|_| format!("safetensors_{label}_exceeds_usize"))
    }

    fn absolute(value: Option<String>, label: &str) -> Result<PathBuf, String> {
        let path = PathBuf::from(value.ok_or_else(|| format!("{label} required"))?);
        if !path.is_absolute() {
            return Err(format!("{label} must be absolute:{}", path.display()));
        }
        Ok(path)
    }
}
