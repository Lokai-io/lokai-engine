//! Offline calibration of identical history embeddings through PB1 and wide hyper paths.
//! Readbacks and the CPU oracle are diagnostic only, not throughput evidence.

#[cfg(target_os = "linux")]
mod probe {
    use lokai_backend_cuda::cuda_packed_linear_runtime::{
        plan_packed_linear, CudaPackedLinearBinding, CudaPackedLinearFormat,
        CudaPackedProjectionRole, CudaPackedProjectionSemantic, CudaPackedProjectionSource,
        CudaPackedQ8ProjectionScope,
    };
    use lokai_model_qwen4_exp_core::executor::Qwen4ExpRuntimeSource;
    use lokai_model_qwen4_exp_core::run_gated_residual_f32;
    use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
    use lokai_quant_dispatch::PackedFormat;
    use serde_json::{json, Value};
    use std::error::Error;
    use std::io::Write;
    use std::path::Path;

    fn write_values(path: &Path, values: &[f32]) -> Result<(), Box<dyn Error>> {
        let mut file = std::io::BufWriter::new(
            std::fs::OpenOptions::new().write(true).create_new(true).open(path)?,
        );
        for value in values {
            file.write_all(&value.to_le_bytes())?;
        }
        file.flush()?;
        Ok(())
    }

    fn metrics(actual: &[f32], expected: &[f32]) -> Result<Value, Box<dyn Error>> {
        if actual.len() != expected.len() || actual.is_empty()
            || actual.iter().chain(expected).any(|v| !v.is_finite())
        {
            return Err("invalid calibration vectors".into());
        }
        let mut squared_error = 0.0f64;
        let mut squared_reference = 0.0f64;
        let mut max_abs = 0.0f64;
        for (&a, &b) in actual.iter().zip(expected) {
            let error = f64::from(a) - f64::from(b);
            squared_error += error * error;
            squared_reference += f64::from(b).powi(2);
            max_abs = max_abs.max(error.abs());
        }
        Ok(json!({"values": actual.len(), "max_abs": max_abs,
            "nrmse": (squared_error / squared_reference.max(1e-60)).sqrt(),
            "bitwise_equal": actual.iter().zip(expected).all(|(a,b)| a.to_bits() == b.to_bits())}))
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        if args.len() != 6 {
            return Err("usage: qwen4exp_history_projection_probe PACK AUTHOR_RECEIPT REPLAY_JSON INPUT_START ROWS OUTDIR".into());
        }
        let replay: Value = serde_json::from_slice(&std::fs::read(&args[2])?)?;
        for (key, value) in replay["engine_environment"].as_object().ok_or("missing environment")? {
            if std::env::var_os(key).is_none() {
                std::env::set_var(key, value.as_str().ok_or("invalid environment value")?);
            }
        }
        // Keep BF16 sources available for the subsequent wide call. This flag
        // changes eviction, not the PB1 quantized arithmetic selected below.
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_HYPER_Q8_REPLACE_BF16_SOURCE_CANARY", "0");
        std::env::set_var("LOKAI_QWEN4EXP_CUDA_HYPER_Q8_LOW_HEADROOM_BF16_EVICTION_CANARY", "0");
        let start = args[3].parse::<usize>()?;
        let rows = args[4].parse::<usize>()?;
        if rows == 0 { return Err("empty history selection".into()); }
        let history = replay["runs"][2]["prompt_fixture"]["prompt_token_ids"]
            .as_array().ok_or("missing cold full-history fixture")?;
        let end = start.checked_add(rows).ok_or("history range overflow")?;
        let ids = history.get(start..end).ok_or("history selection outside fixture")?
            .iter().map(|v| v.as_u64().and_then(|id| u32::try_from(id).ok()).ok_or("invalid token"))
            .collect::<Result<Vec<_>, _>>()?;
        let out = Path::new(&args[5]);
        std::fs::create_dir(out)?;
        let source = Qwen4ExpMlfSource::open(&args[0], &args[1])?;
        let topology = source.topology();
        let geometry = topology.geometry();
        let width = geometry.hidden_size * geometry.hc_count;
        let embeddings = source.token_embeddings_f32(&ids)?;
        let mut input = Vec::with_capacity(rows * width);
        for embedding in embeddings.chunks_exact(geometry.hidden_size) {
            for _ in 0..geometry.hc_count { input.extend_from_slice(embedding); }
        }
        let weights = source.attention_hyper_weights(0)?;
        let binding = CudaPackedLinearBinding::bind("compute_86")?;
        let sample_rows = rows.min(16);
        let cpu = run_gated_residual_f32(&input[..sample_rows * width], sample_rows,
            topology.hc_low_rank, weights, geometry)?;
        let execute = |input: &[f32], batch: usize| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
            let down = plan_packed_linear(CudaPackedLinearFormat::Bf16, batch,
                width, topology.hc_low_rank, 1.0, 0.0)?;
            let up = plan_packed_linear(CudaPackedLinearFormat::Bf16, batch,
                topology.hc_low_rank, width, 1.0, 0.0)?;
            let inject = plan_packed_linear(CudaPackedLinearFormat::Bf16, batch,
                width, geometry.hc_count, 1.0, 0.0)?;
            // The first stage has the same hyper implementation as the fused
            // production group. A small projection keeps its consumer contract
            // intact without involving recurrent state or the MoE router.
            let linear = source.linear_projection_weights(0).map_err(|e| e.to_string())?;
            let format = match linear.beta.format {
                PackedFormat::Q2_0 => CudaPackedLinearFormat::Q2_0,
                PackedFormat::Q3K => CudaPackedLinearFormat::Q3K,
                PackedFormat::Q4K => CudaPackedLinearFormat::Q4K,
                PackedFormat::Q5K => CudaPackedLinearFormat::Q5K,
                PackedFormat::Q6K => CudaPackedLinearFormat::Q6K,
                PackedFormat::Iq4Xs => CudaPackedLinearFormat::Iq4Xs,
                PackedFormat::Iq4Nl => CudaPackedLinearFormat::Iq4Nl,
                PackedFormat::Q4_0 => CudaPackedLinearFormat::Q4_0,
                PackedFormat::Q5_0 => CudaPackedLinearFormat::Q5_0,
                PackedFormat::Q8_0 => CudaPackedLinearFormat::Q8_0,
                PackedFormat::Bf16 => CudaPackedLinearFormat::Bf16,
                _ => return Err("unsupported calibration projection format".into()),
            };
            let projection = CudaPackedProjectionSource {
                plan: plan_packed_linear(format, batch,
                    geometry.hidden_size, topology.linear_num_value_heads, 1.0, 0.0)?,
                packed_weight: linear.beta.payload,
                semantic: CudaPackedProjectionSemantic::layer(0, CudaPackedProjectionRole::LinearBeta),
            };
            let (_, result, _) = binding.execute_gated_residual_projection_group_pb1_with_device_consumer(
                down, weights.down_bf16, up, weights.up_bf16, inject, weights.inject_bf16,
                input, weights.norm_f32, geometry.hidden_size, geometry.hc_count, geometry.rms_norm_eps,
                &[projection], false, false, false, false, false,
                CudaPackedQ8ProjectionScope::DISABLED, false, false, false, false, false, false,
                |device| {
                    let read = |address, row_width| binding.materialize_device_f32_for_validation(
                        address, batch.min(sample_rows) * row_width);
                    Ok((read(device.residual_device_address, width)?,
                        read(device.mixed_device_address, geometry.hidden_size)?,
                        read(device.injection_device_address, geometry.hc_count)?))
                },
            )?;
            Ok(result)
        };
        let mut pb1_residual = Vec::new();
        let mut pb1_mixed = Vec::new();
        let mut pb1_injection = Vec::new();
        for row in input.chunks_exact(width).take(sample_rows) {
            let (residual, mixed, injection) = execute(row, 1)?;
            pb1_residual.extend(residual);
            pb1_mixed.extend(mixed);
            pb1_injection.extend(injection);
        }
        let (wide_residual, wide_mixed, wide_injection) = execute(&input, rows)?;
        for (name, values) in [
            ("input", &input[..sample_rows * width]), ("pb1_residual", &pb1_residual),
            ("wide_residual", &wide_residual), ("pb1_mixed", &pb1_mixed),
            ("wide_mixed", &wide_mixed), ("cpu_mixed", &cpu.mixed_input),
            ("pb1_injection", &pb1_injection), ("wide_injection", &wide_injection),
            ("cpu_injection", &cpu.injection_weights),
        ] { write_values(&out.join(format!("{name}.f32")), values)?; }
        let report = json!({
            "schema": "lokai.qwen4exp.history-projection-probe.v1",
            "source": source.admission_receipt(), "history_start": start, "rows": rows,
            "sample_rows": sample_rows, "token_ids": ids,
            "pb1_vs_wide": {"residual": metrics(&pb1_residual, &wide_residual)?,
                "mixed": metrics(&pb1_mixed, &wide_mixed)?,
                "injection": metrics(&pb1_injection, &wide_injection)?},
            "pb1_vs_cpu": {"mixed": metrics(&pb1_mixed, &cpu.mixed_input)?,
                "injection": metrics(&pb1_injection, &cpu.injection_weights)?},
            "wide_vs_cpu": {"mixed": metrics(&wide_mixed, &cpu.mixed_input)?,
                "injection": metrics(&wide_injection, &cpu.injection_weights)?},
            "engine_environment": std::env::vars().filter(|(k, _)| k.starts_with("LOKAI_QWEN4EXP_")).collect::<std::collections::BTreeMap<_,_>>(),
            "production_admission": false, "throughput_measurement": false,
        });
        let bytes = serde_json::to_vec_pretty(&report)?;
        std::fs::OpenOptions::new().write(true).create_new(true).open(out.join("comparison.json"))?.write_all(&bytes)?;
        println!("{}", String::from_utf8(bytes)?);
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> { probe::run() }

#[cfg(not(target_os = "linux"))]
fn main() { eprintln!("qwen4exp_history_projection_probe requires Linux CUDA"); }
