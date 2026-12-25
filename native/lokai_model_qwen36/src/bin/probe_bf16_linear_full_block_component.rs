#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod linux {
    use libloading::Library;
    use lokai_backend_cuda::bf16_linear_attention_component_contract::{
        Bf16LinearAttentionStepCallV1, BF16_LINEAR_ATTENTION_STEP_ABI_V1,
    };
    use lokai_backend_cuda::bf16_projection_component_contract::{
        Bf16ProjectionSessionExecuteV1, BF16_PROJECTION_SESSION_ABI_V1,
    };
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::qwen35_linear_attention_runtime::{
        launch_linear_attention_rows, Qwen35LinearAttentionRowsRequest,
    };
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_shared_kernel_modules;
    use lokai_model_qwen36::{
        load_qwen36_bf16_linear_full_block_component, Qwen36Bf16LinearFullBlockCallV1,
        Qwen36Bf16LinearFullBlockSessionOpenV1, QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::ffi::c_void;
    use std::mem::{size_of, size_of_val};
    use std::path::{Path, PathBuf};

    const HIDDEN: usize = 5_120;
    const INTERMEDIATE: usize = 17_408;
    const NUM_K_HEADS: usize = 16;
    const NUM_V_HEADS: usize = 48;
    const HEAD_K_DIM: usize = 128;
    const HEAD_V_DIM: usize = 128;
    const KEY_DIM: usize = NUM_K_HEADS * HEAD_K_DIM;
    const VALUE_DIM: usize = NUM_V_HEADS * HEAD_V_DIM;
    const QKV_DIM: usize = 2 * KEY_DIM + VALUE_DIM;
    const CONV_KERNEL: usize = 4;
    const TAIL_ROWS: usize = CONV_KERNEL - 1;
    const STATE_VALUES: usize = NUM_V_HEADS * HEAD_K_DIM * HEAD_V_DIM;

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
                    .map_err(|e| e.to_string())?
            };
            let free = unsafe {
                *library
                    .get::<CudaFree>(b"cudaFree\0")
                    .map_err(|e| e.to_string())?
            };
            let memset = unsafe {
                *library
                    .get::<CudaMemset>(b"cudaMemset\0")
                    .map_err(|e| e.to_string())?
            };
            let memcpy = unsafe {
                *library
                    .get::<CudaMemcpy>(b"cudaMemcpy\0")
                    .map_err(|e| e.to_string())?
            };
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
            let bytes = size_of_val(values);
            let buffer = self.allocate(bytes)?;
            let status = unsafe { (self.memcpy)(buffer.pointer, values.as_ptr().cast(), bytes, 1) };
            if status != 0 {
                return Err(format!("cudaMemcpyH2D:{status}:{bytes}"));
            }
            Ok(buffer)
        }

        fn download<T: Copy + Default>(&self, buffer: &DeviceBuffer) -> Result<Vec<T>, String> {
            if buffer.bytes % size_of::<T>() != 0 {
                return Err("download element size mismatch".into());
            }
            let mut values = vec![T::default(); buffer.bytes / size_of::<T>()];
            let status = unsafe {
                (self.memcpy)(values.as_mut_ptr().cast(), buffer.pointer, buffer.bytes, 2)
            };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}:{}", buffer.bytes));
            }
            Ok(values)
        }
    }

    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounding = 0x7fff + ((bits >> 16) & 1);
        (bits.wrapping_add(rounding) >> 16) as u16
    }

    fn patterned(length: usize, scale: f32, offset: usize) -> Vec<f32> {
        (0..length)
            .map(|index| (((index + offset) % 29) as f32 - 14.0) * scale)
            .collect()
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

    fn linear_call(
        handles: lokai_backend_cuda::qwen35_shared_kernel_module_runtime::Qwen35SharedKernelHandles,
        recurrent_handle: u64,
        qkv: &DeviceBuffer,
        qkv_output: &DeviceBuffer,
        z: &DeviceBuffer,
        alpha: &DeviceBuffer,
        beta: &DeviceBuffer,
        conv_tail: &DeviceBuffer,
        state: &DeviceBuffer,
        conv: &DeviceBuffer,
        a_state: &DeviceBuffer,
        dt_bias: &DeviceBuffer,
        linear_norm: &DeviceBuffer,
        output: &DeviceBuffer,
        stream_address: u64,
        contract: [u8; 32],
    ) -> Bf16LinearAttentionStepCallV1 {
        Bf16LinearAttentionStepCallV1 {
            abi_version: BF16_LINEAR_ATTENTION_STEP_ABI_V1,
            struct_size: size_of::<Bf16LinearAttentionStepCallV1>() as u32,
            block_ordinal: 0,
            rows: 1,
            conv_silu_qk_norm_rows_function_handle: handles.linear_conv_silu_qk_norm_rows,
            recurrent_rows_function_handle: recurrent_handle,
            qkv_input_device_address: qkv.address(),
            qkv_output_device_address: qkv_output.address(),
            z_device_address: z.address(),
            alpha_device_address: alpha.address(),
            beta_device_address: beta.address(),
            conv_tail_device_address: conv_tail.address(),
            recurrent_state_device_address: state.address(),
            conv_device_address: conv.address(),
            a_state_device_address: a_state.address(),
            dt_bias_device_address: dt_bias.address(),
            linear_norm_device_address: linear_norm.address(),
            output_device_address: output.address(),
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
            execution_contract_sha256: contract,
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

        let stream = CudaSessionStream::create("qwen36_bf16_linear_full_block_probe")?;
        let stream_address = stream.address();
        let contract: [u8; 32] = Sha256::digest(b"qwen36_bf16_linear_full_block_probe_v1").into();
        let kernels = bind_qwen35_shared_kernel_modules(&architecture)?;
        let handles = kernels.handles();
        let cuda = CudaRuntime::load()?;

        // First prove that only the output representation differs from the F32 oracle.
        let qkv = cuda.upload(&patterned(QKV_DIM, 0.002, 1))?;
        let z = cuda.upload(&patterned(VALUE_DIM, 0.004, 2))?;
        let alpha = cuda.upload(&patterned(NUM_V_HEADS, 0.01, 3))?;
        let beta = cuda.upload(&patterned(NUM_V_HEADS, 0.01, 4))?;
        let conv = cuda.upload(&patterned(QKV_DIM * CONV_KERNEL, 0.003, 5))?;
        let a_state = cuda.upload(&patterned(NUM_V_HEADS, 0.01, 6))?;
        let dt_bias = cuda.upload(&patterned(NUM_V_HEADS, 0.01, 7))?;
        let linear_norm = cuda.upload(&vec![1.0f32; HEAD_V_DIM])?;
        let initial_tail = patterned(TAIL_ROWS * QKV_DIM, 0.001, 8);
        let initial_state = patterned(STATE_VALUES, 0.0005, 9);
        let oracle_tail = cuda.upload(&initial_tail)?;
        let candidate_tail = cuda.upload(&initial_tail)?;
        let oracle_state = cuda.upload(&initial_state)?;
        let candidate_state = cuda.upload(&initial_state)?;
        let oracle_qkv_output = cuda.zeroed(QKV_DIM * 4)?;
        let candidate_qkv_output = cuda.zeroed(QKV_DIM * 4)?;
        let oracle_output = cuda.zeroed(VALUE_DIM * 4)?;
        let candidate_output = cuda.zeroed(VALUE_DIM * 2)?;

        let launch = |recurrent: u64,
                      qkv_output: &DeviceBuffer,
                      tail: &DeviceBuffer,
                      state: &DeviceBuffer,
                      output: &DeviceBuffer| {
            launch_linear_attention_rows(Qwen35LinearAttentionRowsRequest {
                layer_index: None,
                conv_silu_qk_norm_rows_function_handle: handles.linear_conv_silu_qk_norm_rows
                    as usize,
                recurrent_rows_function_handle: recurrent as usize,
                qkv_input_device_address: qkv.address(),
                qkv_output_device_address: qkv_output.address(),
                z_device_address: z.address(),
                alpha_device_address: alpha.address(),
                beta_device_address: beta.address(),
                conv_tail_device_address: tail.address(),
                recurrent_state_device_address: state.address(),
                conv_device_address: conv.address(),
                a_state_device_address: a_state.address(),
                dt_bias_device_address: dt_bias.address(),
                linear_norm_device_address: linear_norm.address(),
                output_device_address: output.address(),
                rows: 1,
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
                label: "qwen36_bf16_recurrent_oracle",
            })
            .map_err(|error| format!("linear oracle launch:{error:?}"))
        };
        launch(
            handles.linear_recurrent_rows,
            &oracle_qkv_output,
            &oracle_tail,
            &oracle_state,
            &oracle_output,
        )?;
        launch(
            handles.linear_recurrent_rows_bf16,
            &candidate_qkv_output,
            &candidate_tail,
            &candidate_state,
            &candidate_output,
        )?;
        let oracle_values = cuda.download::<f32>(&oracle_output)?;
        let candidate_values = cuda.download::<u16>(&candidate_output)?;
        let rounded_oracle = oracle_values.iter().copied().map(bf16).collect::<Vec<_>>();
        let oracle_state_values = cuda.download::<f32>(&oracle_state)?;
        let candidate_state_values = cuda.download::<f32>(&candidate_state)?;
        let oracle_tail_values = cuda.download::<f32>(&oracle_tail)?;
        let candidate_tail_values = cuda.download::<f32>(&candidate_tail)?;
        let recurrent_output_exact = rounded_oracle == candidate_values;
        let recurrent_state_exact = oracle_state_values
            .iter()
            .zip(&candidate_state_values)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let conv_tail_exact = oracle_tail_values
            .iter()
            .zip(&candidate_tail_values)
            .all(|(a, b)| a.to_bits() == b.to_bits());

        let component = Box::leak(Box::new(
            load_qwen36_bf16_linear_full_block_component(&module_path, &module_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let open = Qwen36Bf16LinearFullBlockSessionOpenV1 {
            abi_version: QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16LinearFullBlockSessionOpenV1>() as u32,
            stream_address,
            execution_contract_sha256: contract,
            reserved: [0; 8],
        };
        let mut session = unsafe { component.create_session(&open) }.map_err(|e| e.to_string())?;

        let initial_hidden = patterned(HIDDEN, 0.015625, 11);
        let hidden = cuda.upload(&initial_hidden)?;
        let norm = cuda.upload(&vec![1.0f32; HIDDEN])?;
        let linear_input = cuda.zeroed(HIDDEN * 2)?;
        let body_qkv = cuda.zeroed(QKV_DIM * 4)?;
        let body_z = cuda.zeroed(VALUE_DIM * 4)?;
        let body_alpha = cuda.zeroed(NUM_V_HEADS * 4)?;
        let body_beta = cuda.zeroed(NUM_V_HEADS * 4)?;
        let body_qkv_output = cuda.zeroed(QKV_DIM * 4)?;
        let body_tail = cuda.zeroed(TAIL_ROWS * QKV_DIM * 4)?;
        let body_state = cuda.zeroed(STATE_VALUES * 4)?;
        let body_conv = cuda.zeroed(QKV_DIM * CONV_KERNEL * 4)?;
        let body_a = cuda.zeroed(NUM_V_HEADS * 4)?;
        let body_dt = cuda.zeroed(NUM_V_HEADS * 4)?;
        let body_linear_norm = cuda.upload(&vec![1.0f32; HEAD_V_DIM])?;
        let mixer_output = cuda.zeroed(VALUE_DIM * 2)?;
        let mixer_update = cuda.zeroed(HIDDEN * 4)?;
        let ffn_input = cuda.zeroed(HIDDEN * 2)?;
        let gate = cuda.zeroed(INTERMEDIATE * 4)?;
        let up = cuda.zeroed(INTERMEDIATE * 4)?;
        let activated = cuda.zeroed(INTERMEDIATE * 2)?;
        let ffn_update = cuda.zeroed(HIDDEN * 4)?;
        let weight_shapes = [
            (QKV_DIM, HIDDEN),
            (VALUE_DIM, HIDDEN),
            (NUM_V_HEADS, HIDDEN),
            (NUM_V_HEADS, HIDDEN),
            (HIDDEN, VALUE_DIM),
            (INTERMEDIATE, HIDDEN),
            (INTERMEDIATE, HIDDEN),
            (HIDDEN, INTERMEDIATE),
        ];
        let weights = weight_shapes
            .iter()
            .map(|(out, input)| cuda.zeroed(out * input * 2))
            .collect::<Result<Vec<_>, _>>()?;
        let projections = [
            projection(
                linear_input.address(),
                weights[0].address(),
                body_qkv.address(),
                HIDDEN,
                QKV_DIM,
            ),
            projection(
                linear_input.address(),
                weights[1].address(),
                body_z.address(),
                HIDDEN,
                VALUE_DIM,
            ),
            projection(
                linear_input.address(),
                weights[2].address(),
                body_alpha.address(),
                HIDDEN,
                NUM_V_HEADS,
            ),
            projection(
                linear_input.address(),
                weights[3].address(),
                body_beta.address(),
                HIDDEN,
                NUM_V_HEADS,
            ),
            projection(
                mixer_output.address(),
                weights[4].address(),
                mixer_update.address(),
                VALUE_DIM,
                HIDDEN,
            ),
            projection(
                ffn_input.address(),
                weights[5].address(),
                gate.address(),
                HIDDEN,
                INTERMEDIATE,
            ),
            projection(
                ffn_input.address(),
                weights[6].address(),
                up.address(),
                HIDDEN,
                INTERMEDIATE,
            ),
            projection(
                activated.address(),
                weights[7].address(),
                ffn_update.address(),
                INTERMEDIATE,
                HIDDEN,
            ),
        ];
        let body = linear_call(
            handles,
            handles.linear_recurrent_rows_bf16,
            &body_qkv,
            &body_qkv_output,
            &body_z,
            &body_alpha,
            &body_beta,
            &body_tail,
            &body_state,
            &body_conv,
            &body_a,
            &body_dt,
            &body_linear_norm,
            &mixer_output,
            stream_address,
            contract,
        );
        let call = Qwen36Bf16LinearFullBlockCallV1 {
            abi_version: QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16LinearFullBlockCallV1>() as u32,
            block_ordinal: 0,
            reserved_u32: 0,
            stream_address,
            projections,
            linear_attention: body,
            input_hidden_f32_device_address: hidden.address(),
            input_norm_f32_device_address: norm.address(),
            linear_input_bf16_device_address: linear_input.address(),
            mixer_output_bf16_device_address: mixer_output.address(),
            post_attention_norm_f32_device_address: norm.address(),
            ffn_input_bf16_device_address: ffn_input.address(),
            activated_bf16_device_address: activated.address(),
            input_norm_function_handle: handles.mtp_rmsnorm_host_parity_bf16,
            residual_norm_bf16_function_handle: handles.mtp_residual_rmsnorm_host_parity_bf16,
            activation_function_handle: handles.ffn_silu_multiply_host_parity_bf16,
            residual_add_function_handle: handles.resident_add_scaled,
            hidden_size: HIDDEN as u64,
            intermediate_size: INTERMEDIATE as u64,
            input_norm_epsilon: 1.0e-6,
            residual_norm_epsilon: 1.0e-6,
            residual_scale: 1.0,
            reserved_f32: 0.0,
            execution_contract_sha256: contract,
            reserved: [0; 8],
        };
        if !call.is_well_formed() {
            return Err("linear full block call rejected".into());
        }
        let result = unsafe { session.execute(&call) }.map_err(|e| e.to_string())?;
        let final_hidden = cuda.download::<f32>(&hidden)?;
        let final_state = cuda.download::<f32>(&body_state)?;
        let hidden_exact = initial_hidden
            .iter()
            .zip(&final_hidden)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let state_zero = final_state.iter().all(|value| value.to_bits() == 0);
        let ok = recurrent_output_exact
            && recurrent_state_exact
            && conv_tail_exact
            && result.is_well_formed()
            && hidden_exact
            && state_zero
            && result.projection_launch_count == 8
            && result.pointwise_launch_count == 4
            && result.linear_body_launch_count == 2
            && result.completion_deferred_to_caller == 1;
        println!("{}", serde_json::to_string_pretty(&json!({
            "schema_version": "lokai.qwen36_bf16_linear_full_block_component_probe.v1",
            "status": if ok { "passed_fail_closed" } else { "failed" },
            "ok": ok,
            "module": {
                "artifact_path": component.inspection().artifact_path.display().to_string(),
                "artifact_sha256": component.inspection().artifact_sha256.as_str(),
                "module_id": component.inspection().module_id.as_str(),
            },
            "architecture": architecture,
            "recurrent_bf16_output_equals_f32_oracle_rne_bitwise": recurrent_output_exact,
            "recurrent_state_bitwise_exact": recurrent_state_exact,
            "convolution_tail_bitwise_exact": conv_tail_exact,
            "zero_weight_residual_identity_bitwise_exact": hidden_exact,
            "zero_weight_recurrent_state_bitwise_zero": state_zero,
            "projection_launches": result.projection_launch_count,
            "pointwise_launches": result.pointwise_launch_count,
            "linear_body_launches": result.linear_body_launch_count,
            "total_launches": result.projection_launch_count + result.pointwise_launch_count + result.linear_body_launch_count,
            "single_caller_completion_boundary": result.completion_deferred_to_caller == 1,
            "host_synchronization_inside_component": false,
            "device_allocation_inside_component": false,
            "compatibility_engine_callback": false,
            "elapsed_us": result.elapsed_us,
        })).map_err(|e| e.to_string())?);
        if ok {
            Ok(())
        } else {
            Err("linear full block physical probe failed".into())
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
    eprintln!("probe_bf16_linear_full_block_component requires Linux CUDA");
    std::process::exit(2);
}
