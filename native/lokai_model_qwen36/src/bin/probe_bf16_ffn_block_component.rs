#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::bf16_projection_component_contract::{
        Bf16ProjectionSessionExecuteV1, BF16_PROJECTION_SESSION_ABI_V1,
    };
    use lokai_backend_cuda::bf16_projection_runtime::{
        CudaBf16ProjectionRequest, CudaBf16ProjectionSession,
    };
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::pointwise_runtime::{
        launch_ffn_activation_multiply_bf16, CudaFfnActMulBf16Request,
    };
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_shared_kernel_modules;
    use lokai_model_qwen36::{
        load_qwen36_bf16_ffn_block_component, Qwen36Bf16FfnBlockCallV1,
        Qwen36Bf16FfnBlockSessionOpenV1, QWEN36_BF16_FFN_BLOCK_ABI_V1,
    };
    use serde_json::json;
    use std::ffi::c_void;
    use std::mem::{size_of, size_of_val};
    use std::path::PathBuf;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;

    struct DeviceBuffer {
        pointer: *mut c_void,
        bytes: usize,
        free: CudaFree,
    }

    impl DeviceBuffer {
        fn address(&self) -> u64 {
            self.pointer as usize as u64
        }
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
            Ok(Self {
                _library: library,
                malloc,
                free,
                memcpy,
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
                bytes,
                free: self.free,
            })
        }

        fn allocate_f32(&self, values: usize) -> Result<DeviceBuffer, String> {
            self.allocate(values.checked_mul(4).ok_or("f32 allocation overflow")?)
        }

        fn allocate_bf16(&self, values: usize) -> Result<DeviceBuffer, String> {
            self.allocate(values.checked_mul(2).ok_or("bf16 allocation overflow")?)
        }

        fn upload_bf16(&self, source: &[u16]) -> Result<DeviceBuffer, String> {
            let buffer = self.allocate(size_of_val(source))?;
            let status = unsafe {
                (self.memcpy)(
                    buffer.pointer,
                    source.as_ptr().cast(),
                    size_of_val(source),
                    1,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyH2D:{status}"));
            }
            Ok(buffer)
        }

        fn download(&self, source: &DeviceBuffer) -> Result<Vec<u8>, String> {
            let mut output = vec![0u8; source.bytes];
            let status = unsafe {
                (self.memcpy)(output.as_mut_ptr().cast(), source.pointer, source.bytes, 2)
            };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}"));
            }
            Ok(output)
        }
    }

    struct Buffers {
        gate: DeviceBuffer,
        up: DeviceBuffer,
        activated: DeviceBuffer,
        output: DeviceBuffer,
    }

    impl Buffers {
        fn allocate(
            cuda: &CudaRuntime,
            hidden: usize,
            intermediate: usize,
        ) -> Result<Self, String> {
            Ok(Self {
                gate: cuda.allocate_f32(intermediate)?,
                up: cuda.allocate_f32(intermediate)?,
                activated: cuda.allocate_bf16(intermediate)?,
                output: cuda.allocate_f32(hidden)?,
            })
        }

        fn snapshot(&self, cuda: &CudaRuntime) -> Result<Vec<Vec<u8>>, String> {
            [&self.gate, &self.up, &self.activated, &self.output]
                .into_iter()
                .map(|buffer| cuda.download(buffer))
                .collect()
        }
    }

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let artifact = PathBuf::from(args.next().ok_or("module path required")?);
        let expected_sha256 = args.next().ok_or("module sha256 required")?;
        let architecture = args.next().unwrap_or_else(|| "compute_86".into());
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }
        const ROWS: usize = 1;
        const HIDDEN: usize = 5_120;
        const INTERMEDIATE: usize = 17_408;
        const CONTRACT_SHA: [u8; 32] = [0xf6; 32];

        let stream = CudaSessionStream::create("qwen36_bf16_ffn_block_probe")?;
        let stream_address = stream.address();
        let kernel_binding = bind_qwen35_shared_kernel_modules(&architecture)?;
        let kernel_identity = kernel_binding.identity().clone();
        let activation_handle = kernel_binding.handles().ffn_silu_multiply_host_parity_bf16;
        let cuda = CudaRuntime::load()?;
        let input = cuda.upload_bf16(&patterned_bf16(HIDDEN, 0.01, 2))?;
        let gate_weight = cuda.upload_bf16(&patterned_bf16(INTERMEDIATE * HIDDEN, 0.003, 5))?;
        let up_weight = cuda.upload_bf16(&patterned_bf16(INTERMEDIATE * HIDDEN, 0.003, 6))?;
        let down_weight = cuda.upload_bf16(&patterned_bf16(HIDDEN * INTERMEDIATE, 0.003, 7))?;
        let control = Buffers::allocate(&cuda, HIDDEN, INTERMEDIATE)?;
        let candidate = Buffers::allocate(&cuda, HIDDEN, INTERMEDIATE)?;

        let mut control_projection =
            CudaBf16ProjectionSession::create(stream_address, "bf16_ffn_control")?;
        control_projection.enqueue(projection_request(
            input.address(),
            gate_weight.address(),
            control.gate.address(),
            HIDDEN,
            INTERMEDIATE,
        ))?;
        control_projection.enqueue(projection_request(
            input.address(),
            up_weight.address(),
            control.up.address(),
            HIDDEN,
            INTERMEDIATE,
        ))?;
        let control_activation = launch_ffn_activation_multiply_bf16(CudaFfnActMulBf16Request {
            function_handle: activation_handle as usize,
            gate_device_address: control.gate.address(),
            up_device_address: control.up.address(),
            output_bf16_device_address: control.activated.address(),
            rows: ROWS,
            cols: INTERMEDIATE,
            stream_address,
            label: "bf16_ffn_control",
        })
        .map_err(|error| format!("control activation:{error:?}"))?;
        control_projection.enqueue(projection_request(
            control.activated.address(),
            down_weight.address(),
            control.output.address(),
            INTERMEDIATE,
            HIDDEN,
        ))?;
        stream.synchronize("bf16_ffn_control_complete")?;
        let control_snapshot = control.snapshot(&cuda)?;

        let loaded = Box::leak(Box::new(
            load_qwen36_bf16_ffn_block_component(&artifact, &expected_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let inspection = loaded.inspection().clone();
        let mut session = unsafe {
            loaded.create_session(&Qwen36Bf16FfnBlockSessionOpenV1 {
                abi_version: QWEN36_BF16_FFN_BLOCK_ABI_V1,
                struct_size: size_of::<Qwen36Bf16FfnBlockSessionOpenV1>() as u32,
                stream_address,
                execution_contract_sha256: CONTRACT_SHA,
                reserved: [0; 8],
            })
        }
        .map_err(|error| error.to_string())?;
        let call = Qwen36Bf16FfnBlockCallV1 {
            abi_version: QWEN36_BF16_FFN_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16FfnBlockCallV1>() as u32,
            block_ordinal: 0,
            reserved_u32: 0,
            stream_address,
            gate: projection_call(
                input.address(),
                gate_weight.address(),
                candidate.gate.address(),
                HIDDEN,
                INTERMEDIATE,
            ),
            up: projection_call(
                input.address(),
                up_weight.address(),
                candidate.up.address(),
                HIDDEN,
                INTERMEDIATE,
            ),
            down: projection_call(
                candidate.activated.address(),
                down_weight.address(),
                candidate.output.address(),
                INTERMEDIATE,
                HIDDEN,
            ),
            activation_function_handle: activation_handle,
            activated_bf16_device_address: candidate.activated.address(),
            execution_contract_sha256: CONTRACT_SHA,
            reserved: [0; 8],
        };
        let receipt = unsafe { session.execute(&call) }.map_err(|error| error.to_string())?;
        stream.synchronize("bf16_ffn_candidate_complete")?;
        let candidate_snapshot = candidate.snapshot(&cuda)?;
        let bitwise_parity = control_snapshot == candidate_snapshot;
        let ok = bitwise_parity
            && control_activation.launch_count == 1
            && receipt.projection_launch_count == 3
            && receipt.activation_launch_count == 1
            && receipt.completion_deferred_to_caller == 1
            && receipt.execution_contract_sha256 == CONTRACT_SHA;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen36.bf16_ffn_block_component_probe.v1",
                "ok": ok,
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "architecture": architecture,
                "pointwise_kernel_source_sha256": kernel_identity.pointwise_source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                "shape": {"rows": ROWS, "hidden": HIDDEN, "intermediate": INTERMEDIATE},
                "bitwise_parity": bitwise_parity,
                "compared_surfaces": ["gate_f32", "up_f32", "activated_bf16", "down_f32"],
                "projection_launch_count": receipt.projection_launch_count,
                "activation_launch_count": receipt.activation_launch_count,
                "completion_deferred_to_caller": receipt.completion_deferred_to_caller == 1,
                "execution_ordinal": receipt.execution_ordinal,
                "timing_comparable": false,
                "speed_claim": false,
                "monolith_callback": false,
                "torch_or_python_imported": false
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err("Qwen BF16 FFN-block component probe failed".into())
        }
    }

    fn projection_request(
        input: u64,
        weight: u64,
        output: u64,
        input_size: usize,
        output_size: usize,
    ) -> CudaBf16ProjectionRequest {
        CudaBf16ProjectionRequest {
            input_bf16_device_address: input,
            weight_bf16_device_address: weight,
            output_f32_device_address: output,
            rows: 1,
            input_size,
            output_size,
        }
    }

    fn projection_call(
        input: u64,
        weight: u64,
        output: u64,
        input_size: usize,
        output_size: usize,
    ) -> Bf16ProjectionSessionExecuteV1 {
        Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: input,
            weight_bf16_device_address: weight,
            output_f32_device_address: output,
            rows: 1,
            input_size: input_size as u64,
            output_size: output_size as u64,
            reserved: [0; 8],
        }
    }

    fn patterned_bf16(length: usize, scale: f32, offset: usize) -> Vec<u16> {
        (0..length)
            .map(|index| {
                let centered = ((index + offset) % 17) as i32 - 8;
                let bits = (centered as f32 * scale).to_bits();
                let rounding_bias = 0x7fff + ((bits >> 16) & 1);
                (bits.wrapping_add(rounding_bias) >> 16) as u16
            })
            .collect()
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
    eprintln!("probe_bf16_ffn_block_component requires Linux CUDA");
    std::process::exit(2);
}
