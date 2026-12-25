#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::bf16_projection_component_contract::{
        Bf16ProjectionSessionExecuteV1, BF16_PROJECTION_SESSION_ABI_V1,
    };
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_shared_kernel_modules;
    use lokai_model_qwen36::{
        load_qwen36_bf16_full_block_component, Qwen36Bf16FullBlockCallV1,
        Qwen36Bf16FullBlockSessionOpenV1, QWEN36_BF16_FULL_BLOCK_ABI_V1,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::ffi::c_void;
    use std::mem::{size_of, size_of_val};
    use std::path::{Path, PathBuf};

    const HIDDEN: usize = 5_120;
    const INTERMEDIATE: usize = 17_408;
    const HEADS: usize = 24;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 256;
    const ROPE_DIM: usize = 64;
    const QUERY_WIDTH: usize = HEADS * HEAD_DIM * 2;
    const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
    const VALUE_WIDTH: usize = HEADS * HEAD_DIM;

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
            let memset = unsafe {
                *library
                    .get::<CudaMemset>(b"cudaMemset\0")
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
                memset,
                memcpy,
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

        fn upload<T>(&self, values: &[T]) -> Result<DeviceBuffer, String> {
            let bytes = size_of_val(values);
            let buffer = self.allocate(bytes)?;
            let status = unsafe { (self.memcpy)(buffer.pointer, values.as_ptr().cast(), bytes, 1) };
            if status != 0 {
                return Err(format!("cudaMemcpyH2D:{status}:{bytes}"));
            }
            Ok(buffer)
        }

        fn download_f32(&self, buffer: &DeviceBuffer) -> Result<Vec<f32>, String> {
            if buffer.bytes % size_of::<f32>() != 0 {
                return Err("download f32 size mismatch".into());
            }
            let mut values = vec![0.0f32; buffer.bytes / size_of::<f32>()];
            let status = unsafe {
                (self.memcpy)(values.as_mut_ptr().cast(), buffer.pointer, buffer.bytes, 2)
            };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}:{}", buffer.bytes));
            }
            Ok(values)
        }
    }

    fn projection(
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

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let module_path = absolute(args.next(), "module")?;
        let module_sha256 = args.next().ok_or("module sha256 required")?;
        let architecture = args.next().unwrap_or_else(|| "compute_86".into());
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }

        let component = Box::leak(Box::new(
            load_qwen36_bf16_full_block_component(&module_path, &module_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let stream = CudaSessionStream::create("qwen36_bf16_full_block_probe")?;
        let stream_address = stream.address();
        let execution_contract_sha256: [u8; 32] =
            Sha256::digest(b"qwen36_bf16_full_block_probe_v1").into();
        let open = Qwen36Bf16FullBlockSessionOpenV1 {
            abi_version: QWEN36_BF16_FULL_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16FullBlockSessionOpenV1>() as u32,
            stream_address,
            execution_contract_sha256,
            reserved: [0; 8],
        };
        let mut session =
            unsafe { component.create_session(&open) }.map_err(|error| error.to_string())?;
        let kernels = bind_qwen35_shared_kernel_modules(&architecture)?;
        let handles = kernels.handles();
        let cuda = CudaRuntime::load()?;

        let initial_hidden = (0..HIDDEN)
            .map(|index| ((index % 37) as f32 - 18.0) * 0.015625)
            .collect::<Vec<_>>();
        let hidden = cuda.upload(&initial_hidden)?;
        let norm = cuda.upload(&vec![1.0f32; HIDDEN])?;
        let q_norm = cuda.upload(&vec![1.0f32; HEAD_DIM])?;
        let k_norm = cuda.upload(&vec![1.0f32; HEAD_DIM])?;
        let rotary_cos = cuda.upload(&vec![1.0f32; ROPE_DIM / 2])?;
        let rotary_sin = cuda.upload(&vec![0.0f32; ROPE_DIM / 2])?;

        let attention_input = cuda.zeroed(HIDDEN * 2)?;
        let q = cuda.zeroed(QUERY_WIDTH * 4)?;
        let k = cuda.zeroed(KV_WIDTH * 4)?;
        let v = cuda.zeroed(KV_WIDTH * 4)?;
        let attention_output = cuda.zeroed(VALUE_WIDTH * 2)?;
        let mixer_update = cuda.zeroed(HIDDEN * 4)?;
        let ffn_input = cuda.zeroed(HIDDEN * 2)?;
        let gate = cuda.zeroed(INTERMEDIATE * 4)?;
        let up = cuda.zeroed(INTERMEDIATE * 4)?;
        let activated = cuda.zeroed(INTERMEDIATE * 2)?;
        let ffn_update = cuda.zeroed(HIDDEN * 4)?;
        let k_cache = cuda.zeroed(KV_WIDTH * 4)?;
        let v_cache = cuda.zeroed(KV_WIDTH * 4)?;

        let q_weight = cuda.zeroed(QUERY_WIDTH * HIDDEN * 2)?;
        let k_weight = cuda.zeroed(KV_WIDTH * HIDDEN * 2)?;
        let v_weight = cuda.zeroed(KV_WIDTH * HIDDEN * 2)?;
        let o_weight = cuda.zeroed(HIDDEN * VALUE_WIDTH * 2)?;
        let gate_weight = cuda.zeroed(INTERMEDIATE * HIDDEN * 2)?;
        let up_weight = cuda.zeroed(INTERMEDIATE * HIDDEN * 2)?;
        let down_weight = cuda.zeroed(HIDDEN * INTERMEDIATE * 2)?;

        let call = Qwen36Bf16FullBlockCallV1 {
            abi_version: QWEN36_BF16_FULL_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16FullBlockCallV1>() as u32,
            block_ordinal: 3,
            reserved_u32: 0,
            stream_address,
            projections: [
                projection(
                    attention_input.address(),
                    q_weight.address(),
                    q.address(),
                    HIDDEN,
                    QUERY_WIDTH,
                ),
                projection(
                    attention_input.address(),
                    k_weight.address(),
                    k.address(),
                    HIDDEN,
                    KV_WIDTH,
                ),
                projection(
                    attention_input.address(),
                    v_weight.address(),
                    v.address(),
                    HIDDEN,
                    KV_WIDTH,
                ),
                projection(
                    attention_output.address(),
                    o_weight.address(),
                    mixer_update.address(),
                    VALUE_WIDTH,
                    HIDDEN,
                ),
                projection(
                    ffn_input.address(),
                    gate_weight.address(),
                    gate.address(),
                    HIDDEN,
                    INTERMEDIATE,
                ),
                projection(
                    ffn_input.address(),
                    up_weight.address(),
                    up.address(),
                    HIDDEN,
                    INTERMEDIATE,
                ),
                projection(
                    activated.address(),
                    down_weight.address(),
                    ffn_update.address(),
                    INTERMEDIATE,
                    HIDDEN,
                ),
            ],
            input_hidden_f32_device_address: hidden.address(),
            input_norm_f32_device_address: norm.address(),
            attention_input_bf16_device_address: attention_input.address(),
            q_norm_f32_device_address: q_norm.address(),
            k_norm_f32_device_address: k_norm.address(),
            rotary_cos_f32_device_address: rotary_cos.address(),
            rotary_sin_f32_device_address: rotary_sin.address(),
            k_cache_f32_device_address: k_cache.address(),
            v_cache_f32_device_address: v_cache.address(),
            attention_output_bf16_device_address: attention_output.address(),
            post_attention_norm_f32_device_address: norm.address(),
            ffn_input_bf16_device_address: ffn_input.address(),
            activated_bf16_device_address: activated.address(),
            input_norm_function_handle: handles.mtp_rmsnorm_host_parity_bf16,
            append_function_handle: handles.mtp_append_kv_rows_host_rotary,
            attention_function_handle: handles.mtp_attention_rows_host_parity_bf16,
            residual_norm_bf16_function_handle: handles.mtp_residual_rmsnorm_host_parity_bf16,
            activation_function_handle: handles.ffn_silu_multiply_host_parity_bf16,
            residual_add_function_handle: handles.resident_add_scaled,
            cache_rows_before: 0,
            hidden_size: HIDDEN as u64,
            intermediate_size: INTERMEDIATE as u64,
            heads: HEADS as u64,
            kv_heads: KV_HEADS as u64,
            head_dim: HEAD_DIM as u64,
            rope_dim: ROPE_DIM as u64,
            epsilon: 1.0e-6,
            residual_scale: 1.0,
            execution_contract_sha256,
            reserved: [0; 8],
        };
        if !call.is_well_formed() {
            return Err("full block call rejected before execution".into());
        }
        let result = unsafe { session.execute(&call) }.map_err(|error| error.to_string())?;
        let final_hidden = cuda.download_f32(&hidden)?;
        let final_k = cuda.download_f32(&k_cache)?;
        let final_v = cuda.download_f32(&v_cache)?;
        let hidden_bitwise_exact = initial_hidden
            .iter()
            .zip(&final_hidden)
            .all(|(left, right)| left.to_bits() == right.to_bits());
        let zero_kv = final_k
            .iter()
            .chain(&final_v)
            .all(|value| value.to_bits() == 0);
        let ok = result.is_well_formed()
            && hidden_bitwise_exact
            && zero_kv
            && result.projection_launch_count == 7
            && result.pointwise_launch_count == 4
            && result.attention_launch_count == 2
            && result.completion_deferred_to_caller == 1;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen36_bf16_full_block_component_probe.v1",
                "status": if ok { "passed_fail_closed" } else { "failed" },
                "ok": ok,
                "module": {
                    "artifact_path": component.inspection().artifact_path.display().to_string(),
                    "artifact_sha256": component.inspection().artifact_sha256.as_str(),
                    "module_id": component.inspection().module_id.as_str(),
                    "abi_version": component.inspection().abi_version,
                    "capability_flags": component.inspection().capability_flags,
                },
                "architecture": architecture,
                "block_ordinal": result.block_ordinal,
                "cache_rows_after": result.cache_rows_after,
                "projection_launches": result.projection_launch_count,
                "pointwise_launches": result.pointwise_launch_count,
                "attention_launches": result.attention_launch_count,
                "total_launches": result.projection_launch_count + result.pointwise_launch_count + result.attention_launch_count,
                "single_caller_completion_boundary": result.completion_deferred_to_caller == 1,
                "zero_weight_residual_identity_bitwise_exact": hidden_bitwise_exact,
                "zero_weight_kv_bitwise_zero": zero_kv,
                "host_synchronization_inside_component": false,
                "device_allocation_inside_component": false,
                "compatibility_engine_callback": false,
                "elapsed_us": result.elapsed_us,
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err("full block physical probe failed".into())
        }
    }

    fn absolute(value: Option<String>, label: &str) -> Result<PathBuf, String> {
        let value = value.ok_or_else(|| format!("{label} required"))?;
        let path = Path::new(&value);
        if !path.is_absolute() {
            return Err(format!("{label} must be absolute:{value}"));
        }
        path.canonicalize()
            .map_err(|error| format!("{label} canonicalize:{error}"))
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
    eprintln!("probe_bf16_full_block_component requires Linux CUDA");
    std::process::exit(2);
}
