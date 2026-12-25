#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::q4_projection_module_runtime::bind_bundled_projection_module;
    use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_shared_kernel_modules;
    use lokai_model_qwen36::{
        load_qwen36_bf16_terminal_component, Qwen36Bf16TerminalEmbeddingCallV1,
        Qwen36Bf16TerminalOutputCallV1, Qwen36Bf16TerminalSessionOpenV1,
        QWEN36_BF16_TERMINAL_ABI_V1, QWEN36_BF16_TERMINAL_HIDDEN_SIZE,
        QWEN36_BF16_TERMINAL_TOPK_SEGMENT_COLUMNS, QWEN36_BF16_TERMINAL_VOCAB_SIZE,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::ffi::c_void;
    use std::mem::{size_of, size_of_val};
    use std::path::PathBuf;
    use std::time::Instant;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemset = unsafe extern "C" fn(*mut c_void, i32, usize) -> i32;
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

        fn address_at(&self, offset: usize) -> Result<u64, String> {
            if offset >= self.bytes {
                return Err(format!(
                    "device offset out of bounds:{offset}>={}",
                    self.bytes
                ));
            }
            Ok(self.address() + offset as u64)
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
        memset: CudaMemset,
        memcpy: CudaMemcpy,
    }

    impl CudaRuntime {
        fn load() -> Result<Self, String> {
            let library = unsafe { Library::new("libcudart.so.12") }
                .or_else(|_| unsafe { Library::new("libcudart.so") })
                .map_err(|error| error.to_string())?;
            let malloc = unsafe { *library.get::<CudaMalloc>(b"cudaMalloc\0").map_err(text)? };
            let free = unsafe { *library.get::<CudaFree>(b"cudaFree\0").map_err(text)? };
            let memset = unsafe { *library.get::<CudaMemset>(b"cudaMemset\0").map_err(text)? };
            let memcpy = unsafe { *library.get::<CudaMemcpy>(b"cudaMemcpy\0").map_err(text)? };
            Ok(Self {
                _library: library,
                malloc,
                free,
                memset,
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

        fn zeroed(&self, bytes: usize) -> Result<DeviceBuffer, String> {
            let buffer = self.allocate(bytes)?;
            let status = unsafe { (self.memset)(buffer.pointer, 0, bytes) };
            if status != 0 {
                return Err(format!("cudaMemset:{status}:{bytes}"));
            }
            Ok(buffer)
        }

        fn upload<T>(&self, values: &[T]) -> Result<DeviceBuffer, String> {
            let buffer = self.allocate(size_of_val(values))?;
            self.copy_to_address(buffer.address(), values)?;
            Ok(buffer)
        }

        fn copy_to_address<T>(&self, address: u64, values: &[T]) -> Result<(), String> {
            let bytes = size_of_val(values);
            let status = unsafe {
                (self.memcpy)(
                    address as usize as *mut c_void,
                    values.as_ptr().cast(),
                    bytes,
                    1,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyH2D:{status}:{bytes}"));
            }
            Ok(())
        }

        fn download_address<T: Copy + Default>(
            &self,
            address: u64,
            count: usize,
        ) -> Result<Vec<T>, String> {
            let bytes = count
                .checked_mul(size_of::<T>())
                .ok_or("download bytes overflow")?;
            let mut values = vec![T::default(); count];
            let status = unsafe {
                (self.memcpy)(
                    values.as_mut_ptr().cast(),
                    address as usize as *const c_void,
                    bytes,
                    2,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}:{bytes}"));
            }
            Ok(values)
        }
    }

    fn text(error: libloading::Error) -> String {
        error.to_string()
    }

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let module_path = absolute(args.next(), "module")?;
        let module_sha256 = args.next().ok_or("module sha256 required")?;
        let receipt_path = absolute(args.next(), "receipt")?;
        let architecture = args.next().unwrap_or_else(|| "compute_86".into());
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }

        let stream = CudaSessionStream::create("qwen36_bf16_terminal_probe")?;
        let contract: [u8; 32] = Sha256::digest(b"qwen36_bf16_terminal_probe_v1").into();
        let selector_binding =
            bind_bundled_projection_module(&architecture, CudaQ4Q8BodyVariant::Pb1VectorHeaders)?;
        let token_io = selector_binding.token_io_handles();
        let shared = bind_qwen35_shared_kernel_modules(&architecture)?;
        let cuda = CudaRuntime::load()?;
        let hidden = QWEN36_BF16_TERMINAL_HIDDEN_SIZE as usize;
        let vocab = QWEN36_BF16_TERMINAL_VOCAB_SIZE as usize;
        let token_id = 7usize;
        let top_k = 8u32;

        let table_bytes = vocab
            .checked_mul(hidden)
            .and_then(|values| values.checked_mul(size_of::<u16>()))
            .ok_or("table bytes overflow")?;
        let table = cuda.zeroed(table_bytes)?;
        let one_bf16 = vec![0x3f80u16; hidden];
        cuda.copy_to_address(
            table.address_at(token_id * hidden * size_of::<u16>())?,
            &one_bf16,
        )?;
        let hidden_f32 = cuda.zeroed(hidden * size_of::<f32>())?;
        let norm = cuda.upload(&vec![1.0f32; hidden])?;
        let normalized_bf16 = cuda.zeroed(hidden * size_of::<u16>())?;
        let logits = cuda.zeroed(vocab * size_of::<f32>())?;
        let stage_capacity =
            (vocab as u64).div_ceil(QWEN36_BF16_TERMINAL_TOPK_SEGMENT_COLUMNS) * u64::from(top_k);
        let stage_values = [
            cuda.zeroed(stage_capacity as usize * size_of::<f32>())?,
            cuda.zeroed(stage_capacity as usize * size_of::<f32>())?,
        ];
        let stage_indices = [
            cuda.zeroed(stage_capacity as usize * size_of::<i64>())?,
            cuda.zeroed(stage_capacity as usize * size_of::<i64>())?,
        ];
        let nonfinite = cuda.zeroed(size_of::<u64>())?;

        let component = Box::leak(Box::new(
            load_qwen36_bf16_terminal_component(&module_path, &module_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let open = Qwen36Bf16TerminalSessionOpenV1 {
            abi_version: QWEN36_BF16_TERMINAL_ABI_V1,
            struct_size: size_of::<Qwen36Bf16TerminalSessionOpenV1>() as u32,
            stream_address: stream.address(),
            bf16_embedding_function_handle: token_io.bf16_token_embedding,
            zero_u64_function_handle: token_io.zero_u64,
            topk_function_handle: token_io.rowmajor_topk_inplace,
            execution_contract_sha256: contract,
            reserved: [0; 8],
        };
        let mut session = unsafe { component.create_session(&open) }.map_err(|e| e.to_string())?;

        let started = Instant::now();
        let embedding = unsafe {
            session.publish_embedding(&Qwen36Bf16TerminalEmbeddingCallV1 {
                abi_version: QWEN36_BF16_TERMINAL_ABI_V1,
                struct_size: size_of::<Qwen36Bf16TerminalEmbeddingCallV1>() as u32,
                token_id: token_id as u64,
                vocab_size: vocab as u64,
                hidden_size: hidden as u64,
                embedding_bf16_device_address: table.address(),
                hidden_f32_device_address: hidden_f32.address(),
                stream_address: stream.address(),
                execution_contract_sha256: contract,
                reserved: [0; 8],
            })
        }
        .map_err(|e| e.to_string())?;
        let output = unsafe {
            session.select_token(&Qwen36Bf16TerminalOutputCallV1 {
                abi_version: QWEN36_BF16_TERMINAL_ABI_V1,
                struct_size: size_of::<Qwen36Bf16TerminalOutputCallV1>() as u32,
                top_k,
                reserved_u32: 0,
                hidden_size: hidden as u64,
                vocab_size: vocab as u64,
                stage_capacity_values: stage_capacity,
                hidden_f32_device_address: hidden_f32.address(),
                final_norm_f32_device_address: norm.address(),
                normalized_hidden_bf16_device_address: normalized_bf16.address(),
                output_head_bf16_device_address: table.address(),
                logits_f32_device_address: logits.address(),
                stage_values_device_addresses: [
                    stage_values[0].address(),
                    stage_values[1].address(),
                ],
                stage_indices_device_addresses: [
                    stage_indices[0].address(),
                    stage_indices[1].address(),
                ],
                nonfinite_count_device_address: nonfinite.address(),
                rmsnorm_bf16_function_handle: shared.handles().mtp_rmsnorm_host_parity_bf16,
                stream_address: stream.address(),
                epsilon: 1.0e-6,
                reserved_f32: 0.0,
                execution_contract_sha256: contract,
                reserved: [0; 8],
            })
        }
        .map_err(|e| e.to_string())?;
        stream.synchronize("qwen36_bf16_terminal_probe")?;
        let wall_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;

        let hidden_values = cuda.download_address::<f32>(hidden_f32.address(), hidden)?;
        let selected_ids =
            cuda.download_address::<i64>(output.final_indices_device_address, top_k as usize)?;
        let selected_values =
            cuda.download_address::<f32>(output.final_values_device_address, top_k as usize)?;
        let nonfinite_count = cuda.download_address::<u64>(nonfinite.address(), 1)?[0];
        let embedding_exact = hidden_values
            .iter()
            .all(|value| value.to_bits() == 1.0f32.to_bits());
        let selected_expected_token = selected_ids.first().copied() == Some(token_id as i64);
        let selected_value_positive = selected_values.first().copied().unwrap_or_default() > 0.0;
        let passed = embedding.is_success()
            && output.is_success()
            && embedding_exact
            && selected_expected_token
            && selected_value_positive
            && nonfinite_count == 0;
        let inspection = component.inspection();
        let receipt = json!({
            "schema_version": "lokai.qwen36_bf16_terminal_component_probe.v1",
            "passed": passed,
            "module": {
                "artifact_path": inspection.artifact_path,
                "artifact_sha256": inspection.artifact_sha256,
                "module_id": inspection.module_id,
                "abi_version": inspection.abi_version,
                "capability_flags": inspection.capability_flags,
            },
            "architecture": architecture,
            "production_geometry": {"hidden_size": hidden, "vocab_size": vocab, "top_k": top_k},
            "single_session_stream": true,
            "full_logits_host_readback": false,
            "embedding": {
                "receipt_success": embedding.is_success(),
                "bitwise_exact": embedding_exact,
                "launch_count": embedding.launch_count,
            },
            "output": {
                "receipt_success": output.is_success(),
                "projection_launch_count": output.projection_launch_count,
                "pointwise_launch_count": output.pointwise_launch_count,
                "selector_launch_count": output.selector_launch_count,
                "topk_stage_count": output.topk_stage_count,
                "selected_ids": selected_ids,
                "selected_values": selected_values,
                "expected_token_selected_first": selected_expected_token,
                "nonfinite_count": nonfinite_count,
            },
            "device_completion_wall_us": wall_us,
        });
        std::fs::write(&receipt_path, serde_json::to_vec_pretty(&receipt).unwrap())
            .map_err(|error| error.to_string())?;
        println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
        if !passed {
            return Err("qwen36 BF16 terminal component probe failed".into());
        }
        Ok(())
    }

    fn absolute(value: Option<String>, label: &str) -> Result<PathBuf, String> {
        let path = PathBuf::from(value.ok_or_else(|| format!("{label} path required"))?);
        if !path.is_absolute() {
            return Err(format!("{label} path must be absolute: {}", path.display()));
        }
        Ok(path)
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
    eprintln!("probe_bf16_terminal_component requires Linux with CUDA");
    std::process::exit(2);
}
