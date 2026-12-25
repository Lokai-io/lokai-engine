#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::flux_joint_body_component_loader::load_flux_joint_body_component;
    use lokai_backend_cuda::flux_joint_body_contract::{
        FluxJointBf16ProjectionCallV1, FluxJointBodySessionOpenV1,
        FLUX_JOINT_BODY_COMPONENT_ABI_V1, FLUX_JOINT_BODY_SESSION_STREAM_OWNED_NONBLOCKING,
    };
    use serde_json::json;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::path::PathBuf;
    use std::time::Instant;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
    type CudaDeviceSynchronize = unsafe extern "C" fn() -> i32;

    struct DeviceBuffer {
        pointer: *mut c_void,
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
                free: self.free,
            })
        }

        fn upload(&self, source: &[u16]) -> Result<DeviceBuffer, String> {
            let buffer = self.allocate(source.len() * size_of::<u16>())?;
            let status = unsafe {
                (self.memcpy)(
                    buffer.pointer,
                    source.as_ptr().cast(),
                    source.len() * size_of::<u16>(),
                    1,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyH2D:{status}:{}", source.len() * 2));
            }
            Ok(buffer)
        }

        fn download_f32(&self, source: &DeviceBuffer, values: usize) -> Result<Vec<f32>, String> {
            let mut output = vec![0.0f32; values];
            let status = unsafe {
                (self.memcpy)(
                    output.as_mut_ptr().cast(),
                    source.pointer.cast_const(),
                    values * size_of::<f32>(),
                    2,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}:{}", values * 4));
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

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let artifact = PathBuf::from(args.next().ok_or("module path required")?);
        let expected_sha256 = args.next().ok_or("module sha256 required")?;
        let architecture = args.next().unwrap_or_else(|| "compute_86".to_string());
        let rows = parse_dimension(args.next(), 8, "rows")?;
        let input_size = parse_dimension(args.next(), 3_072, "input_size")?;
        let output_size = parse_dimension(args.next(), 12_288, "output_size")?;
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }

        let cuda = CudaRuntime::load()?;
        let component = load_flux_joint_body_component(&artifact, &expected_sha256)
            .map_err(|error| error.to_string())?;
        let session_request = FluxJointBodySessionOpenV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBodySessionOpenV1>() as u32,
            architecture_ptr: architecture.as_ptr(),
            architecture_len: architecture.len() as u64,
            maximum_resident_ffn_sources: 0,
            stream_mode: FLUX_JOINT_BODY_SESSION_STREAM_OWNED_NONBLOCKING,
            maximum_resident_ffn_source_bytes: 0,
            reserved: [0; 6],
        };
        let mut session = unsafe { component.create_session(&session_request) }
            .map_err(|error| error.to_string())?;

        let input = deterministic_bf16(rows * input_size, 17, 29, 0.03125);
        let weight = deterministic_bf16(output_size * input_size, 23, 101, 0.015625);
        let input_device = cuda.upload(&input)?;
        let weight_device = cuda.upload(&weight)?;
        let output_values = rows
            .checked_mul(output_size)
            .ok_or("output shape overflow")?;
        let output_sync_device = cuda.allocate(output_values * size_of::<f32>())?;
        let output_deferred_device = cuda.allocate(output_values * size_of::<f32>())?;

        let invalid = FluxJointBf16ProjectionCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBf16ProjectionCallV1>() as u32,
            input_bf16_device_address: 0,
            weight_bf16_device_address: weight_device.pointer as usize as u64,
            output_f32_device_address: output_sync_device.pointer as usize as u64,
            rows: rows as u64,
            input_size: input_size as u64,
            output_size: output_size as u64,
            synchronize: 1,
            reserved0: 0,
            reserved: [0; 8],
        };
        let invalid_rejected = unsafe { session.execute_bf16_projection(&invalid) }.is_err();

        let warm_request = projection_request(
            &input_device,
            &weight_device,
            &output_sync_device,
            rows,
            input_size,
            output_size,
            true,
        );
        let warm_started = Instant::now();
        let warm_receipt = unsafe { session.execute_bf16_projection(&warm_request) }
            .map_err(|error| error.to_string())?;
        let warm_wall_us = warm_started.elapsed().as_micros() as u64;

        let sync_started = Instant::now();
        let sync_receipt = unsafe { session.execute_bf16_projection(&warm_request) }
            .map_err(|error| error.to_string())?;
        let sync_wall_us = sync_started.elapsed().as_micros() as u64;

        let deferred_request = projection_request(
            &input_device,
            &weight_device,
            &output_deferred_device,
            rows,
            input_size,
            output_size,
            false,
        );
        let deferred_started = Instant::now();
        let deferred_receipt = unsafe { session.execute_bf16_projection(&deferred_request) }
            .map_err(|error| error.to_string())?;
        let deferred_enqueue_wall_us = deferred_started.elapsed().as_micros() as u64;
        let deferred_completion_started = Instant::now();
        cuda.synchronize()?;
        let deferred_completion_wall_us = deferred_completion_started.elapsed().as_micros() as u64;

        let sync_output = cuda.download_f32(&output_sync_device, output_values)?;
        let deferred_output = cuda.download_f32(&output_deferred_device, output_values)?;
        let module_outputs_bitwise_equal = sync_output
            .iter()
            .zip(&deferred_output)
            .all(|(lhs, rhs)| lhs.to_bits() == rhs.to_bits());
        let sample_columns = sampled_columns(output_size);
        let mut max_abs_error = 0.0f32;
        let mut max_relative_error = 0.0f32;
        let mut sample_count = 0usize;
        for row in 0..rows {
            for &column in &sample_columns {
                let expected = reference_projection(&input, &weight, row, column, input_size);
                let actual = sync_output[row * output_size + column];
                let abs_error = (expected - actual).abs();
                max_abs_error = max_abs_error.max(abs_error);
                max_relative_error = max_relative_error.max(abs_error / expected.abs().max(1.0e-6));
                sample_count += 1;
            }
        }
        let inspection = component.inspection();
        let ok = invalid_rejected
            && module_outputs_bitwise_equal
            && max_abs_error <= 0.001
            && warm_receipt.synchronized == 1
            && sync_receipt.synchronized == 1
            && deferred_receipt.completion_deferred == 1;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.flux_bf16_projection_component_probe.v1",
                "ok": ok,
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "capability_flags": inspection.capability_flags,
                "architecture": architecture,
                "shape": {
                    "rows": rows,
                    "input_size": input_size,
                    "output_size": output_size,
                    "input_bytes": input.len() * 2,
                    "weight_bytes": weight.len() * 2,
                    "output_bytes": output_values * 4,
                },
                "guards": {
                    "zero_input_pointer_rejected_before_launch": invalid_rejected,
                    "serialized_device_or_session_pointer": false,
                },
                "warm": result_json(&warm_receipt, warm_wall_us),
                "synchronized": result_json(&sync_receipt, sync_wall_us),
                "deferred": {
                    "module_elapsed_us": deferred_receipt.elapsed_us,
                    "enqueue_wall_us": deferred_enqueue_wall_us,
                    "completion_wall_us": deferred_completion_wall_us,
                    "kernel_launch_count": deferred_receipt.kernel_launch_count,
                    "completion_deferred": deferred_receipt.completion_deferred == 1,
                },
                "parity": {
                    "module_outputs_bitwise_equal": module_outputs_bitwise_equal,
                    "cpu_reference_sample_count": sample_count,
                    "max_abs_error": max_abs_error,
                    "max_relative_error": max_relative_error,
                },
                "torch_or_python_imported": false,
                "monolith_callback": false,
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err("Flux BF16 projection component probe failed".into())
        }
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

    fn projection_request(
        input: &DeviceBuffer,
        weight: &DeviceBuffer,
        output: &DeviceBuffer,
        rows: usize,
        input_size: usize,
        output_size: usize,
        synchronize: bool,
    ) -> FluxJointBf16ProjectionCallV1 {
        FluxJointBf16ProjectionCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBf16ProjectionCallV1>() as u32,
            input_bf16_device_address: input.pointer as usize as u64,
            weight_bf16_device_address: weight.pointer as usize as u64,
            output_f32_device_address: output.pointer as usize as u64,
            rows: rows as u64,
            input_size: input_size as u64,
            output_size: output_size as u64,
            synchronize: u32::from(synchronize),
            reserved0: 0,
            reserved: [0; 8],
        }
    }

    fn deterministic_bf16(
        values: usize,
        multiplier: usize,
        modulus: usize,
        scale: f32,
    ) -> Vec<u16> {
        (0..values)
            .map(|index| {
                let centered = ((index.wrapping_mul(multiplier).wrapping_add(7)) % modulus) as f32
                    - (modulus / 2) as f32;
                f32_to_bf16_rne(centered * scale)
            })
            .collect()
    }

    fn f32_to_bf16_rne(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounding_bias = 0x7fffu32 + ((bits >> 16) & 1);
        bits.wrapping_add(rounding_bias).wrapping_shr(16) as u16
    }

    fn bf16_to_f32(value: u16) -> f32 {
        f32::from_bits((value as u32) << 16)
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

    fn reference_projection(
        input: &[u16],
        weight: &[u16],
        row: usize,
        output_column: usize,
        input_size: usize,
    ) -> f32 {
        let input_base = row * input_size;
        let weight_base = output_column * input_size;
        let mut total = 0.0f32;
        for column in 0..input_size {
            total +=
                bf16_to_f32(input[input_base + column]) * bf16_to_f32(weight[weight_base + column]);
        }
        total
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
    eprintln!("probe_flux_bf16_projection_component requires Linux CUDA");
    std::process::exit(2);
}
