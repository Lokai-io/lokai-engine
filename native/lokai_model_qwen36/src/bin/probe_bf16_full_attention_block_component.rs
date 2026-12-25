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
        launch_mtp_prompt_attention, CudaMtpPromptAttentionRequest,
    };
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_shared_kernel_modules;
    use lokai_model_qwen36::{
        load_qwen36_bf16_full_attention_block_component, Qwen36Bf16FullAttentionBlockCallV1,
        Qwen36Bf16FullAttentionBlockSessionOpenV1, QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1,
    };
    use serde_json::json;
    use std::ffi::c_void;
    use std::mem::{size_of, size_of_val};
    use std::path::PathBuf;

    const ROWS: usize = 1;
    const HIDDEN: usize = 5_120;
    const HEADS: usize = 24;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 256;
    const ROPE_DIM: usize = 64;
    const QUERY_WIDTH: usize = HEADS * HEAD_DIM * 2;
    const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
    const VALUE_WIDTH: usize = HEADS * HEAD_DIM;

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
            self.upload(source, size_of_val(source))
        }

        fn upload_f32(&self, source: &[f32]) -> Result<DeviceBuffer, String> {
            self.upload(source, size_of_val(source))
        }

        fn upload<T>(&self, source: &[T], bytes: usize) -> Result<DeviceBuffer, String> {
            let buffer = self.allocate(bytes)?;
            let status = unsafe { (self.memcpy)(buffer.pointer, source.as_ptr().cast(), bytes, 1) };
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
        q: DeviceBuffer,
        k: DeviceBuffer,
        v: DeviceBuffer,
        attention: DeviceBuffer,
        output: DeviceBuffer,
        k_cache: DeviceBuffer,
        v_cache: DeviceBuffer,
    }

    impl Buffers {
        fn allocate(cuda: &CudaRuntime) -> Result<Self, String> {
            Ok(Self {
                q: cuda.allocate_f32(QUERY_WIDTH)?,
                k: cuda.allocate_f32(KV_WIDTH)?,
                v: cuda.allocate_f32(KV_WIDTH)?,
                attention: cuda.allocate_bf16(VALUE_WIDTH)?,
                output: cuda.allocate_f32(HIDDEN)?,
                k_cache: cuda.upload_f32(&vec![0.0; KV_WIDTH])?,
                v_cache: cuda.upload_f32(&vec![0.0; KV_WIDTH])?,
            })
        }

        fn snapshot(&self, cuda: &CudaRuntime) -> Result<Vec<Vec<u8>>, String> {
            [
                &self.q,
                &self.k,
                &self.v,
                &self.attention,
                &self.output,
                &self.k_cache,
                &self.v_cache,
            ]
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
        const CONTRACT_SHA: [u8; 32] = [0xfa; 32];

        let stream = CudaSessionStream::create("qwen36_bf16_full_attention_probe")?;
        let stream_address = stream.address();
        let kernel_binding = bind_qwen35_shared_kernel_modules(&architecture)?;
        let kernel_identity = kernel_binding.identity().clone();
        let append_handle = kernel_binding.handles().mtp_append_kv_rows_host_rotary;
        let attention_handle = kernel_binding.handles().mtp_attention_rows_host_parity_bf16;
        let cuda = CudaRuntime::load()?;
        let input = cuda.upload_bf16(&patterned_bf16(HIDDEN, 0.01, 2))?;
        let q_weight = cuda.upload_bf16(&patterned_bf16(QUERY_WIDTH * HIDDEN, 0.002, 3))?;
        let k_weight = cuda.upload_bf16(&patterned_bf16(KV_WIDTH * HIDDEN, 0.002, 4))?;
        let v_weight = cuda.upload_bf16(&patterned_bf16(KV_WIDTH * HIDDEN, 0.002, 5))?;
        let o_weight = cuda.upload_bf16(&patterned_bf16(HIDDEN * VALUE_WIDTH, 0.002, 6))?;
        let q_norm = cuda.upload_f32(&patterned_f32(HEAD_DIM, 0.001, 7))?;
        let k_norm = cuda.upload_f32(&patterned_f32(HEAD_DIM, 0.001, 8))?;
        let rotary_cos = cuda.upload_f32(&vec![1.0; ROPE_DIM / 2])?;
        let rotary_sin = cuda.upload_f32(&vec![0.0; ROPE_DIM / 2])?;
        let control = Buffers::allocate(&cuda)?;
        let candidate = Buffers::allocate(&cuda)?;

        let mut control_projection =
            CudaBf16ProjectionSession::create(stream_address, "bf16_full_attention_control")?;
        control_projection.enqueue(projection_request(
            input.address(),
            q_weight.address(),
            control.q.address(),
            HIDDEN,
            QUERY_WIDTH,
        ))?;
        control_projection.enqueue(projection_request(
            input.address(),
            k_weight.address(),
            control.k.address(),
            HIDDEN,
            KV_WIDTH,
        ))?;
        control_projection.enqueue(projection_request(
            input.address(),
            v_weight.address(),
            control.v.address(),
            HIDDEN,
            KV_WIDTH,
        ))?;
        let control_attention = launch_mtp_prompt_attention(attention_request(
            append_handle,
            attention_handle,
            &control,
            &q_norm,
            &k_norm,
            &rotary_cos,
            &rotary_sin,
            stream_address,
            "bf16_full_attention_control",
        ))
        .map_err(|error| format!("control attention:{error:?}"))?;
        control_projection.enqueue(projection_request(
            control.attention.address(),
            o_weight.address(),
            control.output.address(),
            VALUE_WIDTH,
            HIDDEN,
        ))?;
        stream.synchronize("bf16_full_attention_control_complete")?;
        let control_snapshot = control.snapshot(&cuda)?;

        let loaded = Box::leak(Box::new(
            load_qwen36_bf16_full_attention_block_component(&artifact, &expected_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let inspection = loaded.inspection().clone();
        let mut session = unsafe {
            loaded.create_session(&Qwen36Bf16FullAttentionBlockSessionOpenV1 {
                abi_version: QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1,
                struct_size: size_of::<Qwen36Bf16FullAttentionBlockSessionOpenV1>() as u32,
                stream_address,
                execution_contract_sha256: CONTRACT_SHA,
                reserved: [0; 8],
            })
        }
        .map_err(|error| error.to_string())?;
        let call = Qwen36Bf16FullAttentionBlockCallV1 {
            abi_version: QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16FullAttentionBlockCallV1>() as u32,
            block_ordinal: 3,
            reserved_u32: 0,
            stream_address,
            q: projection_call(
                input.address(),
                q_weight.address(),
                candidate.q.address(),
                HIDDEN,
                QUERY_WIDTH,
            ),
            k: projection_call(
                input.address(),
                k_weight.address(),
                candidate.k.address(),
                HIDDEN,
                KV_WIDTH,
            ),
            v: projection_call(
                input.address(),
                v_weight.address(),
                candidate.v.address(),
                HIDDEN,
                KV_WIDTH,
            ),
            o: projection_call(
                candidate.attention.address(),
                o_weight.address(),
                candidate.output.address(),
                VALUE_WIDTH,
                HIDDEN,
            ),
            append_function_handle: append_handle,
            attention_function_handle: attention_handle,
            q_norm_f32_device_address: q_norm.address(),
            k_norm_f32_device_address: k_norm.address(),
            rotary_cos_f32_device_address: rotary_cos.address(),
            rotary_sin_f32_device_address: rotary_sin.address(),
            k_cache_f32_device_address: candidate.k_cache.address(),
            v_cache_f32_device_address: candidate.v_cache.address(),
            attention_output_bf16_device_address: candidate.attention.address(),
            cache_rows_before: 0,
            heads: HEADS as u32,
            kv_heads: KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            rope_dim: ROPE_DIM as u32,
            epsilon: 1.0e-6,
            reserved_f32: 0.0,
            execution_contract_sha256: CONTRACT_SHA,
            reserved: [0; 8],
        };
        let receipt = unsafe { session.execute(&call) }.map_err(|error| error.to_string())?;
        stream.synchronize("bf16_full_attention_candidate_complete")?;
        let candidate_snapshot = candidate.snapshot(&cuda)?;
        let surface_names = [
            "q_f32",
            "k_f32",
            "v_f32",
            "attention_bf16",
            "o_f32",
            "k_cache_f32",
            "v_cache_f32",
        ];
        let surface_parity = surface_names
            .iter()
            .zip(control_snapshot.iter().zip(&candidate_snapshot))
            .map(|(name, (control, candidate))| (*name, control == candidate))
            .collect::<std::collections::BTreeMap<_, _>>();
        let bitwise_parity = surface_parity.values().all(|value| *value);
        let ok = bitwise_parity
            && control_attention.launch_count == 2
            && receipt.projection_launch_count == 4
            && receipt.attention_launch_count == 2
            && receipt.cache_rows_after == 1
            && receipt.completion_deferred_to_caller == 1
            && receipt.execution_contract_sha256 == CONTRACT_SHA;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen36.bf16_full_attention_block_component_probe.v1",
                "ok": ok,
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "architecture": architecture,
                "pointwise_kernel_source_sha256": kernel_identity.pointwise_source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                "shape": {
                    "rows": ROWS,
                    "hidden": HIDDEN,
                    "heads": HEADS,
                    "kv_heads": KV_HEADS,
                    "head_dim": HEAD_DIM,
                    "rope_dim": ROPE_DIM,
                    "cache_rows_before": 0,
                    "cache_rows_after": receipt.cache_rows_after,
                },
                "bitwise_parity": bitwise_parity,
                "surface_parity": surface_parity,
                "projection_launch_count": receipt.projection_launch_count,
                "attention_launch_count": receipt.attention_launch_count,
                "completion_deferred_to_caller": receipt.completion_deferred_to_caller == 1,
                "execution_ordinal": receipt.execution_ordinal,
                "caller_owned_kv": true,
                "component_device_allocation": false,
                "component_device_sync": false,
                "component_host_readback": false,
                "timing_comparable": false,
                "speed_claim": false,
                "monolith_callback": false,
                "torch_or_python_imported": false,
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err("Qwen BF16 full-attention component probe failed".into())
        }
    }

    fn attention_request<'a>(
        append_handle: u64,
        attention_handle: u64,
        buffers: &'a Buffers,
        q_norm: &'a DeviceBuffer,
        k_norm: &'a DeviceBuffer,
        rotary_cos: &'a DeviceBuffer,
        rotary_sin: &'a DeviceBuffer,
        stream_address: u64,
        label: &'a str,
    ) -> CudaMtpPromptAttentionRequest<'a> {
        CudaMtpPromptAttentionRequest {
            append_function_handle: append_handle as usize,
            attention_function_handle: attention_handle as usize,
            q_device_address: buffers.q.address(),
            k_device_address: buffers.k.address(),
            v_device_address: buffers.v.address(),
            q_norm_weight_device_address: q_norm.address(),
            k_norm_weight_device_address: k_norm.address(),
            rotary_cos_device_address: rotary_cos.address(),
            rotary_sin_device_address: rotary_sin.address(),
            k_cache_device_address: buffers.k_cache.address(),
            v_cache_device_address: buffers.v_cache.address(),
            output_bf16_device_address: buffers.attention.address(),
            rows: ROWS,
            prior_rows: 0,
            heads: HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            rope_dim: ROPE_DIM,
            epsilon: 1.0e-6,
            stream_address,
            label,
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
            rows: ROWS,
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
            rows: ROWS as u64,
            input_size: input_size as u64,
            output_size: output_size as u64,
            reserved: [0; 8],
        }
    }

    fn patterned_bf16(length: usize, scale: f32, offset: usize) -> Vec<u16> {
        patterned_f32(length, scale, offset)
            .into_iter()
            .map(|value| {
                let bits = value.to_bits();
                let rounding_bias = 0x7fff + ((bits >> 16) & 1);
                (bits.wrapping_add(rounding_bias) >> 16) as u16
            })
            .collect()
    }

    fn patterned_f32(length: usize, scale: f32, offset: usize) -> Vec<f32> {
        (0..length)
            .map(|index| {
                let centered = ((index + offset) % 17) as i32 - 8;
                centered as f32 * scale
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
    eprintln!("probe_bf16_full_attention_block_component requires Linux CUDA");
    std::process::exit(2);
}
