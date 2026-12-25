#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::bf16_projection_component_contract::{
        Bf16ProjectionSessionCreateV1, Bf16ProjectionSessionExecuteV1,
        Bf16ProjectionWorkspaceExecuteV1, BF16_PROJECTION_SESSION_ABI_V1,
        BF16_PROJECTION_SESSION_STATUS_INVALID_ARGUMENT,
    };
    use lokai_backend_cuda::bf16_projection_component_loader::{
        load_bf16_linear_attention_step_component, load_bf16_projection_session_component,
        load_bf16_projection_workspace_component, Bf16ProjectionSessionLoadError,
        BF16_LINEAR_ATTENTION_STEP_MODULE_ID,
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
            Ok(Self {
                _library: library,
                malloc,
                free,
                memcpy,
                synchronize,
            })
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

        fn upload_bf16(&self, source: &[u16]) -> Result<DeviceBuffer, String> {
            let buffer = self.allocate(std::mem::size_of_val(source))?;
            let status = unsafe {
                (self.memcpy)(
                    buffer.pointer,
                    source.as_ptr().cast(),
                    std::mem::size_of_val(source),
                    1,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyH2D:{status}"));
            }
            Ok(buffer)
        }

        fn download_f32(&self, source: &DeviceBuffer, values: usize) -> Result<Vec<f32>, String> {
            self.download_f32_address(source.pointer as usize as u64, values)
        }

        fn download_f32_address(&self, source: u64, values: usize) -> Result<Vec<f32>, String> {
            let mut output = vec![0.0f32; values];
            let status = unsafe {
                (self.memcpy)(
                    output.as_mut_ptr().cast(),
                    source as usize as *const c_void,
                    std::mem::size_of_val(output.as_slice()),
                    2,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}"));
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
        let rows = parse_dimension(args.next(), 2, "rows")?;
        let input_size = parse_dimension(args.next(), 128, "input_size")?;
        let output_size = parse_dimension(args.next(), 96, "output_size")?;
        let warmup_iterations = parse_nonnegative_dimension(args.next(), 0, "warmup_iterations")?;
        let measured_iterations = parse_dimension(args.next(), 2, "measured_iterations")?;
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }

        let cuda = CudaRuntime::load()?;
        let component = Box::leak(Box::new(
            load_bf16_projection_session_component(&artifact, &expected_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let inspection = component.inspection().clone();
        let mut session =
            unsafe { component.create_session(&Bf16ProjectionSessionCreateV1::new(0)) }
                .map_err(|error| error.to_string())?;

        // 1.0 x 0.5 summed input_size times is exactly representable in BF16/F32.
        let input = vec![0x3f80u16; rows * input_size];
        let weight = vec![0x3f00u16; output_size * input_size];
        let input_device = cuda.upload_bf16(&input)?;
        let weight_device = cuda.upload_bf16(&weight)?;
        let output_values = rows
            .checked_mul(output_size)
            .ok_or("output shape overflow")?;
        let output_device = cuda.allocate(output_values * size_of::<f32>())?;

        let invalid = Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: 0,
            weight_bf16_device_address: weight_device.pointer as usize as u64,
            output_f32_device_address: output_device.pointer as usize as u64,
            rows: rows as u64,
            input_size: input_size as u64,
            output_size: output_size as u64,
            reserved: [0; 8],
        };
        let invalid_rejected = matches!(
            unsafe { session.execute(&invalid) },
            Err(Bf16ProjectionSessionLoadError::ExecutionFailed(
                BF16_PROJECTION_SESSION_STATUS_INVALID_ARGUMENT
            ))
        );

        let request = Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: input_device.pointer as usize as u64,
            weight_bf16_device_address: weight_device.pointer as usize as u64,
            output_f32_device_address: output_device.pointer as usize as u64,
            rows: rows as u64,
            input_size: input_size as u64,
            output_size: output_size as u64,
            reserved: [0; 8],
        };
        for _ in 0..warmup_iterations {
            unsafe { session.execute(&request) }.map_err(|error| error.to_string())?;
        }
        if warmup_iterations > 0 {
            cuda.synchronize()?;
        }
        let started = Instant::now();
        let mut measured = Vec::with_capacity(measured_iterations);
        for _ in 0..measured_iterations {
            measured.push(unsafe { session.execute(&request) }.map_err(|error| error.to_string())?);
        }
        cuda.synchronize()?;
        let wall_us = started.elapsed().as_micros() as u64;
        let first = measured.first().ok_or("missing first measured execution")?;
        let second = measured.last().ok_or("missing final measured execution")?;
        let operation_count =
            2.0 * rows as f64 * input_size as f64 * output_size as f64 * measured_iterations as f64;
        let steady_state_tflops = if wall_us == 0 {
            0.0
        } else {
            operation_count / (wall_us as f64 * 1_000_000.0)
        };
        let output = cuda.download_f32(&output_device, output_values)?;
        let expected = input_size as f32 * 0.5;
        let output_exact = output
            .iter()
            .all(|value| value.to_bits() == expected.to_bits());
        let workspace_component = Box::leak(Box::new(
            load_bf16_projection_workspace_component(&artifact, &expected_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let workspace_inspection = workspace_component.inspection().clone();
        let linear_attention_component = Box::leak(Box::new(
            load_bf16_linear_attention_step_component(&artifact, &expected_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let linear_attention_inspection = linear_attention_component.inspection().clone();
        let mut workspace_session =
            unsafe { workspace_component.create_session(&Bf16ProjectionSessionCreateV1::new(0)) }
                .map_err(|error| error.to_string())?;
        let invalid_workspace = Bf16ProjectionWorkspaceExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionWorkspaceExecuteV1>() as u32,
            input_bf16_device_address: 0,
            weight_bf16_device_address: weight_device.pointer as usize as u64,
            rows: rows as u64,
            input_size: input_size as u64,
            output_size: output_size as u64,
            reserved: [0; 8],
        };
        let invalid_workspace_rejected = matches!(
            unsafe { workspace_session.execute(&invalid_workspace) },
            Err(Bf16ProjectionSessionLoadError::ExecutionFailed(
                BF16_PROJECTION_SESSION_STATUS_INVALID_ARGUMENT
            ))
        );
        let workspace_request = Bf16ProjectionWorkspaceExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionWorkspaceExecuteV1>() as u32,
            input_bf16_device_address: input_device.pointer as usize as u64,
            weight_bf16_device_address: weight_device.pointer as usize as u64,
            rows: rows as u64,
            input_size: input_size as u64,
            output_size: output_size as u64,
            reserved: [0; 8],
        };
        let workspace_first = unsafe { workspace_session.execute(&workspace_request) }
            .map_err(|error| error.to_string())?;
        let workspace_second = unsafe { workspace_session.execute(&workspace_request) }
            .map_err(|error| error.to_string())?;
        cuda.synchronize()?;
        let workspace_output =
            cuda.download_f32_address(workspace_second.output_f32_device_address, output_values)?;
        let workspace_output_exact = workspace_output
            .iter()
            .all(|value| value.to_bits() == expected.to_bits());
        let workspace_reused = workspace_first.workspace_allocated == 1
            && workspace_second.workspace_allocated == 0
            && workspace_first.output_f32_device_address
                == workspace_second.output_f32_device_address;
        let ok = invalid_rejected
            && measured.iter().all(|receipt| receipt.launch_count == 1)
            && measured
                .iter()
                .all(|receipt| receipt.completion_deferred_to_caller == 1)
            && first.execution_ordinal == (warmup_iterations + 1) as u64
            && second.execution_ordinal == (warmup_iterations + measured_iterations) as u64
            && output_exact
            && invalid_workspace_rejected
            && workspace_first.execution_ordinal == 1
            && workspace_second.execution_ordinal == 2
            && workspace_first.output_values == output_values as u64
            && workspace_second.output_values == output_values as u64
            && workspace_reused
            && workspace_output_exact
            && linear_attention_inspection.module_id == BF16_LINEAR_ATTENTION_STEP_MODULE_ID;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.cuda_bf16_projection_session_component_probe.v1",
                "ok": ok,
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "capability_flags": inspection.capability_flags,
                "shape": {"rows": rows, "input_size": input_size, "output_size": output_size},
                "invalid_request_rejected": invalid_rejected,
                "first_execution_ordinal": first.execution_ordinal,
                "second_execution_ordinal": second.execution_ordinal,
                "warmup_iterations": warmup_iterations,
                "measured_iterations": measured_iterations,
                "launches": measured.iter().map(|receipt| receipt.launch_count as u64).sum::<u64>(),
                "completion_deferred_to_caller": measured
                    .iter()
                    .all(|receipt| receipt.completion_deferred_to_caller == 1),
                "wall_us_including_final_device_drain": wall_us,
                "mean_wall_us_per_projection": wall_us as f64 / measured_iterations as f64,
                "steady_state_tflops": steady_state_tflops,
                "output_exact": output_exact,
                "workspace_module_id": workspace_inspection.module_id,
                "workspace_invalid_request_rejected": invalid_workspace_rejected,
                "workspace_first_execution_ordinal": workspace_first.execution_ordinal,
                "workspace_second_execution_ordinal": workspace_second.execution_ordinal,
                "workspace_allocations": u32::from(workspace_first.workspace_allocated == 1)
                    + u32::from(workspace_second.workspace_allocated == 1),
                "workspace_reuses": u32::from(workspace_first.workspace_allocated == 0)
                    + u32::from(workspace_second.workspace_allocated == 0),
                "workspace_capacity_bytes": workspace_second.workspace_capacity_bytes,
                "workspace_output_exact": workspace_output_exact,
                "workspace_device_address_reused": workspace_reused,
                "linear_attention_module_id": linear_attention_inspection.module_id,
                "linear_attention_module_sha256": linear_attention_inspection.artifact_sha256,
                "linear_attention_capability_flags": linear_attention_inspection.capability_flags,
                "linear_attention_hash_first_loaded": true,
                "expected_value": expected,
                "serialized_device_or_session_pointer": false,
                "torch_or_python_imported": false,
                "monolith_callback": false,
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err("BF16 projection session component probe failed".into())
        }
    }

    fn parse_dimension(
        value: Option<String>,
        default: usize,
        label: &str,
    ) -> Result<usize, String> {
        value.map_or(Ok(default), |value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("invalid {label}: {error}"))
                .and_then(|value| {
                    if value == 0 {
                        Err(format!("{label} must be positive"))
                    } else {
                        Ok(value)
                    }
                })
        })
    }

    fn parse_nonnegative_dimension(
        value: Option<String>,
        default: usize,
        label: &str,
    ) -> Result<usize, String> {
        value.map_or(Ok(default), |value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("invalid {label}: {error}"))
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
    eprintln!("probe_bf16_projection_session_component requires Linux CUDA");
    std::process::exit(2);
}
