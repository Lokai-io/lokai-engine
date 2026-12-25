#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::bf16_linear_attention_component_contract::{
        Bf16LinearAttentionStepCallV1, BF16_LINEAR_ATTENTION_STEP_ABI_V1,
    };
    use lokai_backend_cuda::bf16_projection_component_contract::{
        Bf16ProjectionSessionExecuteV1, BF16_PROJECTION_SESSION_ABI_V1,
    };
    use lokai_backend_cuda::bf16_projection_runtime::{
        CudaBf16ProjectionRequest, CudaBf16ProjectionSession,
    };
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::qwen35_linear_attention_runtime::{
        launch_linear_attention_rows, Qwen35LinearAttentionRowsRequest,
    };
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_linear_kernel_module;
    use lokai_model_qwen36::{
        load_qwen36_bf16_linear_block_component, Qwen36Bf16LinearBlockCallV1,
        Qwen36Bf16LinearBlockSessionOpenV1, QWEN36_BF16_LINEAR_BLOCK_ABI_V1,
    };
    use serde_json::json;
    use std::ffi::c_void;
    use std::mem::{size_of, size_of_val};
    use std::path::PathBuf;
    use std::time::Instant;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
    type CudaDeviceSynchronize = unsafe extern "C" fn() -> i32;

    struct DeviceBuffer {
        pointer: *mut c_void,
        values: usize,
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
        synchronize_device: CudaDeviceSynchronize,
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
            let synchronize_device = unsafe {
                *library
                    .get::<CudaDeviceSynchronize>(b"cudaDeviceSynchronize\0")
                    .map_err(|error| error.to_string())?
            };
            Ok(Self {
                _library: library,
                malloc,
                free,
                memcpy,
                synchronize_device,
            })
        }

        fn allocate(&self, values: usize) -> Result<DeviceBuffer, String> {
            let bytes = values
                .checked_mul(size_of::<f32>())
                .ok_or("device allocation overflow")?;
            let mut pointer = std::ptr::null_mut();
            let status = unsafe { (self.malloc)(&mut pointer, bytes) };
            if status != 0 || pointer.is_null() {
                return Err(format!("cudaMalloc:{status}:{bytes}"));
            }
            Ok(DeviceBuffer {
                pointer,
                values,
                free: self.free,
            })
        }

        fn upload_f32(&self, source: &[f32]) -> Result<DeviceBuffer, String> {
            let buffer = self.allocate(source.len())?;
            self.upload_bytes(&buffer, source.as_ptr().cast(), size_of_val(source))?;
            Ok(buffer)
        }

        fn upload_bf16(&self, source: &[u16]) -> Result<DeviceBuffer, String> {
            let bytes = size_of_val(source);
            let mut pointer = std::ptr::null_mut();
            let status = unsafe { (self.malloc)(&mut pointer, bytes) };
            if status != 0 || pointer.is_null() {
                return Err(format!("cudaMalloc:{status}:{bytes}"));
            }
            let buffer = DeviceBuffer {
                pointer,
                values: source.len(),
                free: self.free,
            };
            self.upload_bytes(&buffer, source.as_ptr().cast(), bytes)?;
            Ok(buffer)
        }

        fn upload_bytes(
            &self,
            target: &DeviceBuffer,
            source: *const c_void,
            bytes: usize,
        ) -> Result<(), String> {
            let status = unsafe { (self.memcpy)(target.pointer, source, bytes, 1) };
            if status == 0 {
                Ok(())
            } else {
                Err(format!("cudaMemcpyH2D:{status}"))
            }
        }

        fn download_f32(&self, source: &DeviceBuffer) -> Result<Vec<f32>, String> {
            let mut output = vec![0.0f32; source.values];
            let status = unsafe {
                (self.memcpy)(
                    output.as_mut_ptr().cast(),
                    source.pointer,
                    size_of_val(output.as_slice()),
                    2,
                )
            };
            if status == 0 {
                Ok(output)
            } else {
                Err(format!("cudaMemcpyD2H:{status}"))
            }
        }

        fn synchronize(&self) -> Result<(), String> {
            let status = unsafe { (self.synchronize_device)() };
            if status == 0 {
                Ok(())
            } else {
                Err(format!("cudaDeviceSynchronize:{status}"))
            }
        }
    }

    struct ExecutionBuffers {
        qkv: DeviceBuffer,
        z: DeviceBuffer,
        alpha: DeviceBuffer,
        beta: DeviceBuffer,
        qkv_output: DeviceBuffer,
        conv_tail: DeviceBuffer,
        recurrent_state: DeviceBuffer,
        output: DeviceBuffer,
    }

    impl ExecutionBuffers {
        fn snapshot(&self, cuda: &CudaRuntime) -> Result<Vec<Vec<f32>>, String> {
            [
                &self.qkv,
                &self.z,
                &self.alpha,
                &self.beta,
                &self.qkv_output,
                &self.conv_tail,
                &self.recurrent_state,
                &self.output,
            ]
            .iter()
            .map(|buffer| cuda.download_f32(buffer))
            .collect()
        }
    }

    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounding_bias = 0x7fff + ((bits >> 16) & 1);
        (bits.wrapping_add(rounding_bias) >> 16) as u16
    }

    fn patterned_f32(length: usize, scale: f32, offset: usize) -> Vec<f32> {
        (0..length)
            .map(|index| {
                let centered = ((index + offset) % 17) as i32 - 8;
                centered as f32 * scale
            })
            .collect()
    }

    fn patterned_bf16(length: usize, scale: f32, offset: usize) -> Vec<u16> {
        patterned_f32(length, scale, offset)
            .into_iter()
            .map(bf16)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_execution_buffers(
        cuda: &CudaRuntime,
        qkv_dim: usize,
        value_dim: usize,
        num_v_heads: usize,
        tail_rows: usize,
        state_values: usize,
    ) -> Result<ExecutionBuffers, String> {
        Ok(ExecutionBuffers {
            qkv: cuda.allocate(qkv_dim)?,
            z: cuda.allocate(value_dim)?,
            alpha: cuda.allocate(num_v_heads)?,
            beta: cuda.allocate(num_v_heads)?,
            qkv_output: cuda.allocate(qkv_dim)?,
            conv_tail: cuda.upload_f32(&patterned_f32(tail_rows * qkv_dim, 0.002, 1))?,
            recurrent_state: cuda.upload_f32(&patterned_f32(state_values, 0.001, 3))?,
            output: cuda.allocate(value_dim)?,
        })
    }

    fn bitwise_equal(left: &[Vec<f32>], right: &[Vec<f32>]) -> bool {
        left.len() == right.len()
            && left.iter().zip(right).all(|(left, right)| {
                left.len() == right.len()
                    && left
                        .iter()
                        .zip(right)
                        .all(|(left, right)| left.to_bits() == right.to_bits())
            })
    }

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let artifact = PathBuf::from(args.next().ok_or("module path required")?);
        let expected_sha256 = args.next().ok_or("module sha256 required")?;
        let architecture = args.next().unwrap_or_else(|| "compute_86".to_owned());
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }

        const ROWS: usize = 1;
        const INPUT_SIZE: usize = 5_120;
        const NUM_K_HEADS: usize = 16;
        const NUM_V_HEADS: usize = 48;
        const HEAD_K_DIM: usize = 128;
        const HEAD_V_DIM: usize = 128;
        const CONV_KERNEL: usize = 4;
        const TAIL_ROWS: usize = CONV_KERNEL - 1;
        const KEY_DIM: usize = NUM_K_HEADS * HEAD_K_DIM;
        const VALUE_DIM: usize = NUM_V_HEADS * HEAD_V_DIM;
        const QKV_DIM: usize = 2 * KEY_DIM + VALUE_DIM;
        const STATE_VALUES: usize = NUM_V_HEADS * HEAD_K_DIM * HEAD_V_DIM;
        const CONTRACT_SHA: [u8; 32] = [0x36; 32];

        let cuda = CudaRuntime::load()?;
        let stream = CudaSessionStream::create("qwen36_bf16_linear_block_probe")?;
        let stream_address = stream.address();
        let kernel_binding = bind_qwen35_linear_kernel_module(&architecture)?;
        let kernel_identity = kernel_binding.identity().clone();
        let handles = kernel_binding.handles();
        let input = cuda.upload_bf16(&patterned_bf16(INPUT_SIZE, 0.01, 2))?;
        let weights = [QKV_DIM, VALUE_DIM, NUM_V_HEADS, NUM_V_HEADS]
            .into_iter()
            .enumerate()
            .map(|(index, output_size)| {
                cuda.upload_bf16(&patterned_bf16(output_size * INPUT_SIZE, 0.003, 5 + index))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let conv = cuda.upload_f32(&patterned_f32(QKV_DIM * CONV_KERNEL, 0.004, 7))?;
        let a_state = cuda.upload_f32(&patterned_f32(NUM_V_HEADS, 0.01, 1))?;
        let dt_bias = cuda.upload_f32(&patterned_f32(NUM_V_HEADS, 0.01, 2))?;
        let linear_norm = cuda.upload_f32(&vec![1.0f32; HEAD_V_DIM])?;
        let control = allocate_execution_buffers(
            &cuda,
            QKV_DIM,
            VALUE_DIM,
            NUM_V_HEADS,
            TAIL_ROWS,
            STATE_VALUES,
        )?;
        let candidate = allocate_execution_buffers(
            &cuda,
            QKV_DIM,
            VALUE_DIM,
            NUM_V_HEADS,
            TAIL_ROWS,
            STATE_VALUES,
        )?;

        let mut control_projection =
            CudaBf16ProjectionSession::create(stream_address, "bf16_block_control")?;
        let control_outputs = [&control.qkv, &control.z, &control.alpha, &control.beta];
        let output_sizes = [QKV_DIM, VALUE_DIM, NUM_V_HEADS, NUM_V_HEADS];
        let control_started = Instant::now();
        for index in 0..4 {
            control_projection.enqueue(CudaBf16ProjectionRequest {
                input_bf16_device_address: input.address(),
                weight_bf16_device_address: weights[index].address(),
                output_f32_device_address: control_outputs[index].address(),
                rows: ROWS,
                input_size: INPUT_SIZE,
                output_size: output_sizes[index],
            })?;
        }
        let control_body = launch_linear_attention_rows(Qwen35LinearAttentionRowsRequest {
            layer_index: None,
            conv_silu_qk_norm_rows_function_handle: handles.conv_silu_qk_norm_rows as usize,
            recurrent_rows_function_handle: handles.recurrent_rows as usize,
            qkv_input_device_address: control.qkv.address(),
            qkv_output_device_address: control.qkv_output.address(),
            z_device_address: control.z.address(),
            alpha_device_address: control.alpha.address(),
            beta_device_address: control.beta.address(),
            conv_tail_device_address: control.conv_tail.address(),
            recurrent_state_device_address: control.recurrent_state.address(),
            conv_device_address: conv.address(),
            a_state_device_address: a_state.address(),
            dt_bias_device_address: dt_bias.address(),
            linear_norm_device_address: linear_norm.address(),
            output_device_address: control.output.address(),
            rows: ROWS,
            qkv_dim: QKV_DIM,
            num_k_heads: NUM_K_HEADS,
            num_v_heads: NUM_V_HEADS,
            head_k_dim: HEAD_K_DIM,
            head_v_dim: HEAD_V_DIM,
            conv_kernel: CONV_KERNEL,
            tail_rows: TAIL_ROWS,
            direct_ssm_a: false,
            fast_silu: false,
            kv_head_modulo_mapping: false,
            parallel_state: false,
            tiled_recurrent_output: false,
            recurrent_numeric_policy: 3,
            conv_silu_numeric_policy: 2,
            epsilon: 1.0e-6,
            stream_address,
            label: "bf16_block_control",
        })
        .map_err(|error| format!("control body: {error:?}"))?;
        cuda.synchronize()?;
        let control_wall_us = control_started.elapsed().as_micros() as u64;
        let control_snapshot = control.snapshot(&cuda)?;

        let loaded = Box::leak(Box::new(
            load_qwen36_bf16_linear_block_component(&artifact, &expected_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let inspection = loaded.inspection().clone();
        let mut session = unsafe {
            loaded.create_session(&Qwen36Bf16LinearBlockSessionOpenV1 {
                abi_version: QWEN36_BF16_LINEAR_BLOCK_ABI_V1,
                struct_size: size_of::<Qwen36Bf16LinearBlockSessionOpenV1>() as u32,
                stream_address,
                execution_contract_sha256: CONTRACT_SHA,
                reserved: [0; 8],
            })
        }
        .map_err(|error| error.to_string())?;
        let candidate_outputs = [
            candidate.qkv.address(),
            candidate.z.address(),
            candidate.alpha.address(),
            candidate.beta.address(),
        ];
        let projections = std::array::from_fn(|index| Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: input.address(),
            weight_bf16_device_address: weights[index].address(),
            output_f32_device_address: candidate_outputs[index],
            rows: ROWS as u64,
            input_size: INPUT_SIZE as u64,
            output_size: output_sizes[index] as u64,
            reserved: [0; 8],
        });
        let call = Qwen36Bf16LinearBlockCallV1 {
            abi_version: QWEN36_BF16_LINEAR_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16LinearBlockCallV1>() as u32,
            stream_address,
            projections,
            linear_attention: Bf16LinearAttentionStepCallV1 {
                abi_version: BF16_LINEAR_ATTENTION_STEP_ABI_V1,
                struct_size: size_of::<Bf16LinearAttentionStepCallV1>() as u32,
                block_ordinal: 0,
                rows: ROWS as u32,
                conv_silu_qk_norm_rows_function_handle: handles.conv_silu_qk_norm_rows,
                recurrent_rows_function_handle: handles.recurrent_rows,
                qkv_input_device_address: candidate.qkv.address(),
                qkv_output_device_address: candidate.qkv_output.address(),
                z_device_address: candidate.z.address(),
                alpha_device_address: candidate.alpha.address(),
                beta_device_address: candidate.beta.address(),
                conv_tail_device_address: candidate.conv_tail.address(),
                recurrent_state_device_address: candidate.recurrent_state.address(),
                conv_device_address: conv.address(),
                a_state_device_address: a_state.address(),
                dt_bias_device_address: dt_bias.address(),
                linear_norm_device_address: linear_norm.address(),
                output_device_address: candidate.output.address(),
                qkv_dim: QKV_DIM as u64,
                num_k_heads: NUM_K_HEADS as u64,
                num_v_heads: NUM_V_HEADS as u64,
                head_k_dim: HEAD_K_DIM as u64,
                head_v_dim: HEAD_V_DIM as u64,
                conv_kernel: CONV_KERNEL as u64,
                tail_rows: TAIL_ROWS as u64,
                direct_ssm_a: 0,
                fast_silu: 0,
                kv_head_modulo_mapping: 0,
                recurrent_numeric_policy: 3,
                conv_silu_numeric_policy: 2,
                reserved_u32: 0,
                epsilon: 1.0e-6,
                reserved_f32: 0.0,
                stream_address,
                execution_contract_sha256: CONTRACT_SHA,
                reserved: [0; 8],
            },
            execution_contract_sha256: CONTRACT_SHA,
            reserved: [0; 8],
        };
        let candidate_started = Instant::now();
        let receipt = unsafe { session.execute(&call) }.map_err(|error| error.to_string())?;
        cuda.synchronize()?;
        let candidate_wall_us = candidate_started.elapsed().as_micros() as u64;
        let candidate_snapshot = candidate.snapshot(&cuda)?;
        let exact = bitwise_equal(&control_snapshot, &candidate_snapshot);
        let ok = exact
            && control_body.launch_count == 2
            && receipt.projection_launch_count == 4
            && receipt.body_launch_count == 2
            && receipt.completion_deferred_to_caller == 1
            && receipt.execution_contract_sha256 == CONTRACT_SHA;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen36_bf16_linear_block_component_probe.v1",
                "ok": ok,
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "architecture": architecture,
                "linear_kernel_source_sha256": kernel_identity.source_sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                "linear_kernel_source_bytes": kernel_identity.source_bytes,
                "shape": {
                    "rows": ROWS,
                    "input_size": INPUT_SIZE,
                    "qkv_dim": QKV_DIM,
                    "value_dim": VALUE_DIM,
                    "num_k_heads": NUM_K_HEADS,
                    "num_v_heads": NUM_V_HEADS,
                    "head_k_dim": HEAD_K_DIM,
                    "head_v_dim": HEAD_V_DIM
                },
                "control_wall_us_including_device_drain": control_wall_us,
                "candidate_wall_us_including_device_drain": candidate_wall_us,
                "timing_comparable": false,
                "speed_claim": false,
                "timing_note": "single control-first correctness order includes unequal cold launch effects",
                "bitwise_parity": exact,
                "compared_surfaces": [
                    "qkv_projection", "z_projection", "alpha_projection", "beta_projection",
                    "qkv_convolution", "convolution_tail", "recurrent_state", "body_output"
                ],
                "projection_launch_count": receipt.projection_launch_count,
                "body_launch_count": receipt.body_launch_count,
                "completion_deferred_to_caller": receipt.completion_deferred_to_caller == 1,
                "execution_ordinal": receipt.execution_ordinal,
                "monolith_callback": false,
                "torch_or_python_imported": false
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err("Qwen BF16 linear-block component probe failed".into())
        }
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
    eprintln!("probe_bf16_linear_block_component requires Linux CUDA");
    std::process::exit(2);
}
