#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::flux_joint_body_component_loader::load_flux_joint_body_component;
    use lokai_backend_cuda::flux_joint_body_contract::{
        FluxJointBodySessionOpenV1, FluxJointFfnGatedResidualCallV1,
        FluxJointFfnSourceRegisterCallV1, FluxJointResidentFfnCallV1,
        FLUX_JOINT_BODY_COMPONENT_ABI_V1, FLUX_JOINT_BODY_SESSION_STREAM_BORROWED_DEFAULT,
        FLUX_JOINT_BODY_SESSION_STREAM_OWNED_NONBLOCKING, FLUX_JOINT_FFN_SOURCE_ROLE_COUNT,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::ffi::c_void;
    use std::fs;
    use std::mem::size_of;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
    type CudaDeviceSynchronize = unsafe extern "C" fn() -> i32;

    struct DeviceBuffer {
        pointer: *mut c_void,
        bytes: usize,
        free: CudaFree,
    }

    impl Drop for DeviceBuffer {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.free)(self.pointer);
            }
        }
    }

    struct CudaRuntime {
        _library: Library,
        malloc: CudaMalloc,
        free: CudaFree,
        memcpy: CudaMemcpy,
        synchronize: CudaDeviceSynchronize,
    }

    impl CudaRuntime {
        fn load() -> Result<Self, String> {
            let library = unsafe { Library::new("libcudart.so.12") }
                .or_else(|_| unsafe { Library::new("libcudart.so") })
                .map_err(|error| error.to_string())?;
            let malloc = unsafe {
                *library
                    .get::<CudaMalloc>(b"cudaMalloc\0")
                    .map_err(|error| error.to_string())?
            };
            let free = unsafe {
                *library
                    .get::<CudaFree>(b"cudaFree\0")
                    .map_err(|error| error.to_string())?
            };
            let memcpy = unsafe {
                *library
                    .get::<CudaMemcpy>(b"cudaMemcpy\0")
                    .map_err(|error| error.to_string())?
            };
            let synchronize = unsafe {
                *library
                    .get::<CudaDeviceSynchronize>(b"cudaDeviceSynchronize\0")
                    .map_err(|error| error.to_string())?
            };
            let runtime = Self {
                _library: library,
                malloc,
                free,
                memcpy,
                synchronize,
            };
            if unsafe { (runtime.free)(std::ptr::null_mut()) } != 0 {
                return Err("cuda context initialization failed".into());
            }
            Ok(runtime)
        }

        fn allocate(&self, bytes: usize) -> Result<DeviceBuffer, String> {
            let mut pointer = std::ptr::null_mut();
            let status = unsafe { (self.malloc)(&mut pointer, bytes) };
            if status != 0 || pointer.is_null() {
                return Err(format!("cudaMalloc:{status}:{bytes}"));
            }
            Ok(DeviceBuffer {
                pointer,
                bytes,
                free: self.free,
            })
        }

        fn upload<T>(&self, source: &[T]) -> Result<DeviceBuffer, String> {
            let bytes = source
                .len()
                .checked_mul(size_of::<T>())
                .ok_or("upload size overflow")?;
            let buffer = self.allocate(bytes)?;
            let status = unsafe { (self.memcpy)(buffer.pointer, source.as_ptr().cast(), bytes, 1) };
            if status != 0 {
                return Err(format!("cudaMemcpyH2D:{status}:{bytes}"));
            }
            Ok(buffer)
        }

        fn download_f32(&self, source: &DeviceBuffer, values: usize) -> Result<Vec<f32>, String> {
            let bytes = values
                .checked_mul(size_of::<f32>())
                .ok_or("download size overflow")?;
            if bytes > source.bytes {
                return Err(format!("download outside buffer:{bytes}>{}", source.bytes));
            }
            let mut output = vec![0.0f32; values];
            let status = unsafe {
                (self.memcpy)(
                    output.as_mut_ptr().cast(),
                    source.pointer.cast_const(),
                    bytes,
                    2,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}:{bytes}"));
            }
            Ok(output)
        }

        fn synchronize(&self) -> Result<(), String> {
            let status = unsafe { (self.synchronize)() };
            if status == 0 {
                Ok(())
            } else {
                Err(format!("cudaDeviceSynchronize:{status}"))
            }
        }
    }

    struct FfnDeviceBuffers {
        affine: DeviceBuffer,
        ffn_in_weight: DeviceBuffer,
        ffn_in_bias: DeviceBuffer,
        ffn_out_weight: DeviceBuffer,
        ffn_out_bias: DeviceBuffer,
        residual: DeviceBuffer,
        gate: DeviceBuffer,
        output_sync: DeviceBuffer,
        output_resident: DeviceBuffer,
        output_deferred: DeviceBuffer,
        affine_bf16: DeviceBuffer,
        hidden_f32: DeviceBuffer,
        activation_bf16: DeviceBuffer,
        ffn_out_f32: DeviceBuffer,
    }

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let artifact = PathBuf::from(args.next().ok_or("module path required")?);
        let expected_sha256 = args.next().ok_or("module sha256 required")?;
        let architecture = args.next().unwrap_or_else(|| "compute_86".to_string());
        let rows = parse_dimension(args.next(), 3, "rows")?;
        let input_size = parse_dimension(args.next(), 32, "input_size")?;
        let hidden_size = parse_dimension(args.next(), 64, "hidden_size")?;
        let mlf_pack_root = args.next().map(PathBuf::from);
        let stream_mode_label = args
            .next()
            .unwrap_or_else(|| "owned_nonblocking".to_string());
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }
        let stream_mode = match stream_mode_label.as_str() {
            "owned_nonblocking" => FLUX_JOINT_BODY_SESSION_STREAM_OWNED_NONBLOCKING,
            "borrowed_default" => FLUX_JOINT_BODY_SESSION_STREAM_BORROWED_DEFAULT,
            other => return Err(format!("unknown stream mode:{other}")),
        };
        let gate_rows = rows.min(2);
        let rows_per_gate = rows.div_ceil(gate_rows);

        let affine = deterministic_f32(rows * input_size, 17, 29, 0.03125);
        let (ffn_in_weight, ffn_in_bias, ffn_out_weight, ffn_out_bias, source_provenance) =
            if let Some(root) = mlf_pack_root.as_deref() {
                if input_size != 3072 || hidden_size != 12288 {
                    return Err(format!(
                        "Flux block-0 MLF source requires 3072/12288, received {input_size}/{hidden_size}"
                    ));
                }
                let (ffn_in_weight, in_weight_receipt) = read_mlf_bf16(
                    root,
                    "transformer.transformer_blocks.0.ff.net.0.proj.weight_s000000.mlf",
                    "transformer.transformer_blocks.0.ff.net.0.proj.weight",
                    &[hidden_size as u64, input_size as u64],
                )?;
                let (ffn_in_bias, in_bias_receipt) = read_mlf_bf16(
                    root,
                    "transformer.transformer_blocks.0.ff.net.0.proj.bias_s000000.mlf",
                    "transformer.transformer_blocks.0.ff.net.0.proj.bias",
                    &[hidden_size as u64],
                )?;
                let (ffn_out_weight, out_weight_receipt) = read_mlf_bf16(
                    root,
                    "transformer.transformer_blocks.0.ff.net.2.weight_s000000.mlf",
                    "transformer.transformer_blocks.0.ff.net.2.weight",
                    &[input_size as u64, hidden_size as u64],
                )?;
                let (ffn_out_bias, out_bias_receipt) = read_mlf_bf16(
                    root,
                    "transformer.transformer_blocks.0.ff.net.2.bias_s000000.mlf",
                    "transformer.transformer_blocks.0.ff.net.2.bias",
                    &[input_size as u64],
                )?;
                (
                    ffn_in_weight,
                    ffn_in_bias,
                    ffn_out_weight,
                    ffn_out_bias,
                    json!({
                        "mode": "mlf_block0_exact_payloads",
                        "pack_root": root,
                        "sources": [
                            in_weight_receipt,
                            in_bias_receipt,
                            out_weight_receipt,
                            out_bias_receipt,
                        ],
                    }),
                )
            } else {
                (
                    deterministic_bf16(hidden_size * input_size, 23, 101, 0.015625),
                    deterministic_bf16(hidden_size, 13, 37, 0.0078125),
                    deterministic_bf16(input_size * hidden_size, 19, 89, 0.0078125),
                    deterministic_bf16(input_size, 11, 31, 0.015625),
                    json!({"mode": "deterministic_synthetic_bf16"}),
                )
            };
        let residual = deterministic_f32(rows * input_size, 7, 43, 0.0234375);
        let gate = deterministic_f32(gate_rows * input_size, 5, 23, 0.03125);

        let cuda = CudaRuntime::load()?;
        let component = load_flux_joint_body_component(&artifact, &expected_sha256)
            .map_err(|error| error.to_string())?;
        let session_request = FluxJointBodySessionOpenV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBodySessionOpenV1>() as u32,
            architecture_ptr: architecture.as_ptr(),
            architecture_len: architecture.len() as u64,
            maximum_resident_ffn_sources: 1,
            stream_mode,
            maximum_resident_ffn_source_bytes: 512 * 1024 * 1024,
            reserved: [0; 6],
        };
        let mut session = unsafe { component.create_session(&session_request) }
            .map_err(|error| error.to_string())?;
        let buffers = FfnDeviceBuffers {
            affine: cuda.upload(&affine)?,
            ffn_in_weight: cuda.upload(&ffn_in_weight)?,
            ffn_in_bias: cuda.upload(&ffn_in_bias)?,
            ffn_out_weight: cuda.upload(&ffn_out_weight)?,
            ffn_out_bias: cuda.upload(&ffn_out_bias)?,
            residual: cuda.upload(&residual)?,
            gate: cuda.upload(&gate)?,
            output_sync: cuda.allocate(rows * input_size * 4)?,
            output_resident: cuda.allocate(rows * input_size * 4)?,
            output_deferred: cuda.allocate(rows * input_size * 4)?,
            affine_bf16: cuda.allocate(rows * input_size * 2)?,
            hidden_f32: cuda.allocate(rows * hidden_size * 4)?,
            activation_bf16: cuda.allocate(rows * hidden_size * 2)?,
            ffn_out_f32: cuda.allocate(rows * input_size * 4)?,
        };

        let mut invalid = ffn_request(
            &buffers,
            &buffers.output_sync,
            rows,
            input_size,
            hidden_size,
            gate_rows,
            rows_per_gate,
            true,
        );
        invalid.activation_bf16_scratch_device_address = 0;
        let invalid_rejected = unsafe { session.execute_ffn_gated_residual(&invalid) }.is_err();

        let sync_request = ffn_request(
            &buffers,
            &buffers.output_sync,
            rows,
            input_size,
            hidden_size,
            gate_rows,
            rows_per_gate,
            true,
        );
        let warm_started = Instant::now();
        let warm_receipt = unsafe { session.execute_ffn_gated_residual(&sync_request) }
            .map_err(|error| error.to_string())?;
        let warm_wall_us = warm_started.elapsed().as_micros() as u64;
        let sync_started = Instant::now();
        let sync_receipt = unsafe { session.execute_ffn_gated_residual(&sync_request) }
            .map_err(|error| error.to_string())?;
        let sync_wall_us = sync_started.elapsed().as_micros() as u64;

        let unknown_source_request = resident_ffn_request(
            &buffers,
            &buffers.output_resident,
            2,
            rows,
            input_size,
            hidden_size,
            gate_rows,
            rows_per_gate,
            true,
        );
        let unknown_source_rejected =
            unsafe { session.execute_resident_ffn(&unknown_source_request) }.is_err();

        let source_payloads = [
            as_bytes(&ffn_in_weight),
            as_bytes(&ffn_in_bias),
            as_bytes(&ffn_out_weight),
            as_bytes(&ffn_out_bias),
        ];
        let source_request = source_register_request(1, input_size, hidden_size, source_payloads);
        let mut bad_hash_request = source_request;
        bad_hash_request.payload_sha256[0][0] ^= 0xff;
        let bad_hash_rejected = unsafe { session.register_ffn_source(&bad_hash_request) }.is_err();
        let cold_register_started = Instant::now();
        let cold_register = unsafe { session.register_ffn_source(&source_request) }
            .map_err(|error| error.to_string())?;
        let cold_register_wall_us = cold_register_started.elapsed().as_micros() as u64;
        let warm_register_started = Instant::now();
        let warm_register = unsafe { session.register_ffn_source(&source_request) }
            .map_err(|error| error.to_string())?;
        let warm_register_wall_us = warm_register_started.elapsed().as_micros() as u64;

        let resident_request = resident_ffn_request(
            &buffers,
            &buffers.output_resident,
            1,
            rows,
            input_size,
            hidden_size,
            gate_rows,
            rows_per_gate,
            true,
        );
        let resident_started = Instant::now();
        let resident_receipt = unsafe { session.execute_resident_ffn(&resident_request) }
            .map_err(|error| error.to_string())?;
        let resident_wall_us = resident_started.elapsed().as_micros() as u64;

        let deferred_request = resident_ffn_request(
            &buffers,
            &buffers.output_deferred,
            1,
            rows,
            input_size,
            hidden_size,
            gate_rows,
            rows_per_gate,
            false,
        );
        let deferred_started = Instant::now();
        let deferred_receipt = unsafe { session.execute_resident_ffn(&deferred_request) }
            .map_err(|error| error.to_string())?;
        let deferred_enqueue_wall_us = deferred_started.elapsed().as_micros() as u64;
        let deferred_completion_started = Instant::now();
        cuda.synchronize()?;
        let deferred_completion_wall_us = deferred_completion_started.elapsed().as_micros() as u64;

        let output_values = rows * input_size;
        let sync_output = cuda.download_f32(&buffers.output_sync, output_values)?;
        let resident_output = cuda.download_f32(&buffers.output_resident, output_values)?;
        let deferred_output = cuda.download_f32(&buffers.output_deferred, output_values)?;
        let raw_and_resident_bitwise_equal = sync_output
            .iter()
            .zip(&resident_output)
            .all(|(lhs, rhs)| lhs.to_bits() == rhs.to_bits());
        let resident_outputs_bitwise_equal = resident_output
            .iter()
            .zip(&deferred_output)
            .all(|(lhs, rhs)| lhs.to_bits() == rhs.to_bits());
        let sync_output_sha256 = f32_sha256_hex(&sync_output);
        let resident_output_sha256 = f32_sha256_hex(&resident_output);
        let deferred_output_sha256 = f32_sha256_hex(&deferred_output);

        let reference_started = Instant::now();
        let sample_columns = sampled_columns(input_size);
        let mut max_abs_error = 0.0f32;
        let mut max_relative_error = 0.0f32;
        let mut sample_count = 0usize;
        for row in 0..rows {
            let activation = reference_activation_row(
                &affine,
                &ffn_in_weight,
                &ffn_in_bias,
                row,
                input_size,
                hidden_size,
            );
            for &column in &sample_columns {
                let update =
                    reference_projection_column(&activation, &ffn_out_weight, column, hidden_size)
                        + bf16_to_f32(ffn_out_bias[column]);
                let gate_row = (row / rows_per_gate).min(gate_rows - 1);
                let expected = residual[row * input_size + column]
                    + gate[gate_row * input_size + column] * update;
                let actual = sync_output[row * input_size + column];
                let abs_error = (expected - actual).abs();
                max_abs_error = max_abs_error.max(abs_error);
                max_relative_error = max_relative_error.max(abs_error / expected.abs().max(1.0e-6));
                sample_count += 1;
            }
        }
        let reference_wall_us = reference_started.elapsed().as_micros() as u64;
        let tolerance = 0.01f32.max(input_size as f32 * 2.0e-6);
        let inspection = component.inspection();
        let expected_source_bytes = source_request.payload_bytes.iter().sum::<u64>();
        let ok = invalid_rejected
            && unknown_source_rejected
            && bad_hash_rejected
            && cold_register.cache_hit == 0
            && cold_register.replaced == 0
            && cold_register.resident_source_count == 1
            && cold_register.source_bytes == expected_source_bytes
            && warm_register.cache_hit == 1
            && warm_register.upload_wall_us == 0
            && warm_register.hash_wall_us == 0
            && warm_register.resident_source_count == 1
            && raw_and_resident_bitwise_equal
            && resident_outputs_bitwise_equal
            && max_abs_error <= tolerance
            && warm_receipt.kernel_launch_count == 5
            && sync_receipt.kernel_launch_count == 5
            && resident_receipt.kernel_launch_count == 5
            && deferred_receipt.kernel_launch_count == 5
            && warm_receipt.synchronized == 1
            && sync_receipt.synchronized == 1
            && deferred_receipt.completion_deferred == 1;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.flux_ffn_component_probe.v1",
                "ok": ok,
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "capability_flags": inspection.capability_flags,
                "architecture": architecture,
                "stream_mode": stream_mode_label,
                "shape": {
                    "rows": rows,
                    "input_size": input_size,
                    "hidden_size": hidden_size,
                    "gate_rows": gate_rows,
                    "rows_per_gate": rows_per_gate,
                    "ffn_in_weight_bytes": ffn_in_weight.len() * 2,
                    "ffn_out_weight_bytes": ffn_out_weight.len() * 2,
                },
                "guards": {
                    "zero_scratch_pointer_rejected_before_launch": invalid_rejected,
                    "unknown_source_slot_rejected": unknown_source_rejected,
                    "bad_payload_hash_rejected": bad_hash_rejected,
                    "serialized_device_or_session_pointer": false,
                },
                "source_admission": {
                    "source_slot": source_request.source_slot,
                    "expected_source_bytes": expected_source_bytes,
                    "cold": source_result_json(&cold_register, cold_register_wall_us),
                    "warm": source_result_json(&warm_register, warm_register_wall_us),
                },
                "source_provenance": source_provenance,
                "warm": result_json(&warm_receipt, warm_wall_us),
                "synchronized": result_json(&sync_receipt, sync_wall_us),
                "resident_synchronized": result_json(&resident_receipt, resident_wall_us),
                "deferred": {
                    "module_elapsed_us": deferred_receipt.elapsed_us,
                    "enqueue_wall_us": deferred_enqueue_wall_us,
                    "completion_wall_us": deferred_completion_wall_us,
                    "kernel_launch_count": deferred_receipt.kernel_launch_count,
                    "completion_deferred": deferred_receipt.completion_deferred == 1,
                },
                "parity": {
                    "raw_and_resident_bitwise_equal": raw_and_resident_bitwise_equal,
                    "resident_outputs_bitwise_equal": resident_outputs_bitwise_equal,
                    "sync_output_sha256": sync_output_sha256,
                    "resident_output_sha256": resident_output_sha256,
                    "deferred_output_sha256": deferred_output_sha256,
                    "cpu_reference_sample_count": sample_count,
                    "cpu_reference_wall_us": reference_wall_us,
                    "max_abs_error": max_abs_error,
                    "max_relative_error": max_relative_error,
                    "absolute_tolerance": tolerance,
                },
                "body": {
                    "single_module_call": true,
                    "same_stream": true,
                    "launch_sequence": [
                        "f32_to_bf16",
                        "ffn_in_bf16_projection_f32",
                        "bias_gelu_tanh_f32_to_bf16",
                        "ffn_out_bf16_projection_f32",
                        "bias_gated_residual_f32"
                    ],
                    "host_visible_intermediate": false,
                    "monolith_callback": false,
                    "ffn_source_owner": "flux_cuda_module_session",
                },
                "torch_or_python_imported": false,
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err(format!(
                "Flux FFN component probe failed:max_abs_error={max_abs_error}:tolerance={tolerance}"
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ffn_request(
        buffers: &FfnDeviceBuffers,
        output: &DeviceBuffer,
        rows: usize,
        input_size: usize,
        hidden_size: usize,
        gate_rows: usize,
        rows_per_gate: usize,
        synchronize: bool,
    ) -> FluxJointFfnGatedResidualCallV1 {
        FluxJointFfnGatedResidualCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointFfnGatedResidualCallV1>() as u32,
            affine_input_f32_device_address: address(&buffers.affine),
            ffn_in_weight_bf16_device_address: address(&buffers.ffn_in_weight),
            ffn_in_bias_bf16_device_address: address(&buffers.ffn_in_bias),
            ffn_out_weight_bf16_device_address: address(&buffers.ffn_out_weight),
            ffn_out_bias_bf16_device_address: address(&buffers.ffn_out_bias),
            residual_f32_device_address: address(&buffers.residual),
            gate_f32_device_address: address(&buffers.gate),
            output_f32_device_address: address(output),
            affine_input_bf16_scratch_device_address: address(&buffers.affine_bf16),
            hidden_f32_scratch_device_address: address(&buffers.hidden_f32),
            activation_bf16_scratch_device_address: address(&buffers.activation_bf16),
            ffn_out_f32_scratch_device_address: address(&buffers.ffn_out_f32),
            rows: rows as u64,
            input_size: input_size as u64,
            hidden_size: hidden_size as u64,
            gate_rows: gate_rows as u64,
            rows_per_gate: rows_per_gate as u64,
            synchronize: u32::from(synchronize),
            reserved0: 0,
            reserved: [0; 8],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resident_ffn_request(
        buffers: &FfnDeviceBuffers,
        output: &DeviceBuffer,
        source_slot: u64,
        rows: usize,
        input_size: usize,
        hidden_size: usize,
        gate_rows: usize,
        rows_per_gate: usize,
        synchronize: bool,
    ) -> FluxJointResidentFfnCallV1 {
        FluxJointResidentFfnCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointResidentFfnCallV1>() as u32,
            source_slot,
            affine_input_f32_device_address: address(&buffers.affine),
            residual_f32_device_address: address(&buffers.residual),
            gate_f32_device_address: address(&buffers.gate),
            output_f32_device_address: address(output),
            affine_input_bf16_scratch_device_address: address(&buffers.affine_bf16),
            hidden_f32_scratch_device_address: address(&buffers.hidden_f32),
            activation_bf16_scratch_device_address: address(&buffers.activation_bf16),
            ffn_out_f32_scratch_device_address: address(&buffers.ffn_out_f32),
            rows: rows as u64,
            input_size: input_size as u64,
            hidden_size: hidden_size as u64,
            gate_rows: gate_rows as u64,
            rows_per_gate: rows_per_gate as u64,
            synchronize: u32::from(synchronize),
            reserved0: 0,
            reserved: [0; 8],
        }
    }

    fn source_register_request(
        source_slot: u64,
        input_size: usize,
        hidden_size: usize,
        payloads: [&[u8]; FLUX_JOINT_FFN_SOURCE_ROLE_COUNT],
    ) -> FluxJointFfnSourceRegisterCallV1 {
        let mut payload_host_addresses = [0u64; FLUX_JOINT_FFN_SOURCE_ROLE_COUNT];
        let mut payload_bytes = [0u64; FLUX_JOINT_FFN_SOURCE_ROLE_COUNT];
        let mut payload_sha256 = [[0u8; 32]; FLUX_JOINT_FFN_SOURCE_ROLE_COUNT];
        for (role, payload) in payloads.iter().enumerate() {
            payload_host_addresses[role] = payload.as_ptr() as usize as u64;
            payload_bytes[role] = payload.len() as u64;
            payload_sha256[role] = Sha256::digest(payload).into();
        }
        FluxJointFfnSourceRegisterCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointFfnSourceRegisterCallV1>() as u32,
            source_slot,
            input_size: input_size as u64,
            hidden_size: hidden_size as u64,
            payload_host_addresses,
            payload_bytes,
            payload_sha256,
            reserved: [0; 8],
        }
    }

    fn as_bytes<T>(values: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                values.as_ptr().cast::<u8>(),
                values.len().saturating_mul(size_of::<T>()),
            )
        }
    }

    fn read_mlf_bf16(
        root: &Path,
        file_name: &str,
        expected_tensor_name: &str,
        expected_shape: &[u64],
    ) -> Result<(Vec<u16>, serde_json::Value), String> {
        let canonical_root = root
            .canonicalize()
            .map_err(|error| format!("MLF root canonicalization failed:{error}"))?;
        let path = canonical_root.join(file_name);
        let canonical_path = path
            .canonicalize()
            .map_err(|error| format!("MLF source canonicalization failed:{file_name}:{error}"))?;
        if !canonical_path.starts_with(&canonical_root) {
            return Err(format!("MLF source escaped pack root:{file_name}"));
        }
        let bytes = fs::read(&canonical_path)
            .map_err(|error| format!("MLF source read failed:{file_name}:{error}"))?;
        if bytes.len() < 32 || &bytes[..4] != b"MLF1" {
            return Err(format!("MLF source header invalid:{file_name}"));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        let dtype = bytes[6];
        let name_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let payload_bytes = u64::from_le_bytes(
            bytes[22..30]
                .try_into()
                .map_err(|_| format!("MLF payload length invalid:{file_name}"))?,
        );
        let rank = u16::from_le_bytes([bytes[30], bytes[31]]) as usize;
        if version != 1 || dtype != 1 || name_len == 0 || rank == 0 || rank > 16 {
            return Err(format!(
                "MLF source contract mismatch:{file_name}:version={version}:dtype={dtype}:name_len={name_len}:rank={rank}"
            ));
        }
        let shape_bytes = rank
            .checked_mul(8)
            .ok_or_else(|| format!("MLF shape overflow:{file_name}"))?;
        let name_start = 32usize
            .checked_add(shape_bytes)
            .ok_or_else(|| format!("MLF name offset overflow:{file_name}"))?;
        let payload_start = name_start
            .checked_add(name_len)
            .ok_or_else(|| format!("MLF payload offset overflow:{file_name}"))?;
        let payload_len = usize::try_from(payload_bytes)
            .map_err(|_| format!("MLF payload size overflow:{file_name}"))?;
        let payload_end = payload_start
            .checked_add(payload_len)
            .ok_or_else(|| format!("MLF payload end overflow:{file_name}"))?;
        if payload_end > bytes.len() || name_start > bytes.len() {
            return Err(format!("MLF source truncated:{file_name}"));
        }
        let shape = bytes[32..name_start]
            .chunks_exact(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("exact MLF shape chunk")))
            .collect::<Vec<_>>();
        let tensor_name = std::str::from_utf8(&bytes[name_start..payload_start])
            .map_err(|_| format!("MLF tensor name is not UTF-8:{file_name}"))?;
        if tensor_name != expected_tensor_name || shape != expected_shape {
            return Err(format!(
                "MLF tensor identity mismatch:{file_name}:name={tensor_name}:shape={shape:?}"
            ));
        }
        let expected_payload_bytes = expected_shape
            .iter()
            .try_fold(2u64, |total, dim| total.checked_mul(*dim))
            .ok_or_else(|| format!("MLF expected payload overflow:{file_name}"))?;
        if payload_bytes != expected_payload_bytes || payload_len % 2 != 0 {
            return Err(format!(
                "MLF BF16 payload mismatch:{file_name}:{payload_bytes}!={expected_payload_bytes}"
            ));
        }
        let payload = &bytes[payload_start..payload_end];
        let values = payload
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
            .collect::<Vec<_>>();
        Ok((
            values,
            json!({
                "relative_path": file_name,
                "tensor_name": tensor_name,
                "version": version,
                "dtype": dtype,
                "shape": shape,
                "payload_offset": payload_start,
                "payload_bytes": payload_bytes,
                "payload_sha256": sha256_hex(payload),
                "artifact_sha256": sha256_hex(&bytes),
                "trailing_integrity_bytes": bytes.len() - payload_end,
            }),
        ))
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        let mut output = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write;
            let _ = write!(output, "{byte:02x}");
        }
        output
    }

    fn f32_sha256_hex(values: &[f32]) -> String {
        let mut hasher = Sha256::new();
        for value in values {
            hasher.update(value.to_bits().to_le_bytes());
        }
        let digest = hasher.finalize();
        let mut output = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write;
            let _ = write!(output, "{byte:02x}");
        }
        output
    }

    fn address(buffer: &DeviceBuffer) -> u64 {
        buffer.pointer as usize as u64
    }

    fn parse_dimension(
        value: Option<String>,
        default: usize,
        label: &str,
    ) -> Result<usize, String> {
        match value {
            Some(value) => value
                .parse::<usize>()
                .map_err(|error| format!("invalid {label}: {error}"))
                .and_then(|value| {
                    if value == 0 {
                        Err(format!("{label} must be positive"))
                    } else {
                        Ok(value)
                    }
                }),
            None => Ok(default),
        }
    }

    fn deterministic_f32(values: usize, multiplier: usize, modulus: usize, scale: f32) -> Vec<f32> {
        (0..values)
            .map(|index| {
                let centered = ((index.wrapping_mul(multiplier).wrapping_add(7)) % modulus) as f32
                    - (modulus / 2) as f32;
                centered * scale
            })
            .collect()
    }

    fn deterministic_bf16(
        values: usize,
        multiplier: usize,
        modulus: usize,
        scale: f32,
    ) -> Vec<u16> {
        deterministic_f32(values, multiplier, modulus, scale)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect()
    }

    fn f32_to_bf16_rne(value: f32) -> u16 {
        let bits = value.to_bits();
        let abs_bits = bits & 0x7fff_ffff;
        if abs_bits > 0x7f80_0000 {
            ((bits >> 16) | 0x0040) as u16
        } else {
            let rounding_bias = 0x7fffu32 + ((bits >> 16) & 1);
            bits.wrapping_add(rounding_bias).wrapping_shr(16) as u16
        }
    }

    fn bf16_to_f32(value: u16) -> f32 {
        f32::from_bits((value as u32) << 16)
    }

    fn reference_activation_row(
        affine: &[f32],
        weight: &[u16],
        bias: &[u16],
        row: usize,
        input_size: usize,
        hidden_size: usize,
    ) -> Vec<u16> {
        let input = affine[row * input_size..(row + 1) * input_size]
            .iter()
            .copied()
            .map(f32_to_bf16_rne)
            .collect::<Vec<_>>();
        (0..hidden_size)
            .map(|hidden| {
                let mut value = reference_projection_column(&input, weight, hidden, input_size)
                    + bf16_to_f32(bias[hidden]);
                let cubic = value * value * value;
                value = 0.5 * value * (1.0 + (0.797_884_6 * (value + 0.044_715 * cubic)).tanh());
                f32_to_bf16_rne(value)
            })
            .collect()
    }

    fn reference_projection_column(
        input: &[u16],
        weight: &[u16],
        output_column: usize,
        input_size: usize,
    ) -> f32 {
        let weight_base = output_column * input_size;
        let mut total = 0.0f32;
        for column in 0..input_size {
            total += bf16_to_f32(input[column]) * bf16_to_f32(weight[weight_base + column]);
        }
        total
    }

    fn sampled_columns(output_size: usize) -> Vec<usize> {
        let candidates = [
            0,
            1,
            output_size / 7,
            output_size / 3,
            output_size / 2,
            output_size.saturating_sub(2),
            output_size.saturating_sub(1),
        ];
        let mut output = Vec::new();
        for column in candidates {
            if column < output_size && !output.contains(&column) {
                output.push(column);
            }
        }
        output
    }

    fn result_json(
        result: &lokai_backend_cuda::flux_joint_body_contract::FluxJointBodyComponentResultV1,
        wall_us: u64,
    ) -> serde_json::Value {
        json!({
            "module_elapsed_us": result.elapsed_us,
            "call_wall_us": wall_us,
            "kernel_launch_count": result.kernel_launch_count,
            "synchronized": result.synchronized == 1,
            "completion_deferred": result.completion_deferred == 1,
        })
    }

    fn source_result_json(
        result: &lokai_backend_cuda::flux_joint_body_contract::FluxJointFfnSourceRegisterResultV1,
        wall_us: u64,
    ) -> serde_json::Value {
        json!({
            "source_slot": result.source_slot,
            "source_bytes": result.source_bytes,
            "packed_device_bytes": result.packed_device_bytes,
            "hash_wall_us": result.hash_wall_us,
            "upload_wall_us": result.upload_wall_us,
            "register_wall_us": result.register_wall_us,
            "call_wall_us": wall_us,
            "resident_source_count": result.resident_source_count,
            "cache_hit": result.cache_hit == 1,
            "replaced": result.replaced == 1,
        })
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux::run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("probe_flux_ffn_component requires Linux CUDA");
    std::process::exit(2);
}
