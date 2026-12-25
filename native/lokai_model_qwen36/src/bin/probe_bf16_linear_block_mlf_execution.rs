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
    use lokai_backend_cuda::bf16_projection_runtime::{
        CudaBf16ProjectionRequest, CudaBf16ProjectionSession,
    };
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::exact_device_source::CudaExactDeviceSourceStage;
    use lokai_backend_cuda::exact_source_pipeline::{
        CudaExactSourcePipeline, CudaExactSourcePipelineLimits,
    };
    use lokai_backend_cuda::q1_linear_state_set::Q1LinearAttentionStateSetBuilder;
    use lokai_backend_cuda::q1_q8_ffn_runtime::Q1LinearAttentionDeviceStateView;
    use lokai_backend_cuda::qwen35_linear_attention_runtime::{
        launch_linear_attention_rows, Qwen35LinearAttentionRowsRequest,
    };
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_linear_kernel_module;
    use lokai_model_qwen36::{
        bind_qwen36_bf16_linear_block_device_sources,
        decode_qwen36_bf16_linear_attention_host_sources, load_qwen36_bf16_linear_block_component,
        qwen36_bf16_linear_block_source_island, DenseMixerRolePlan, DenseTensorRolePlan,
        Qwen36Bf16LinearBlockCallV1, Qwen36Bf16LinearBlockSessionOpenV1,
        QWEN36_BF16_LINEAR_BLOCK_ABI_V1, QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT,
    };
    use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::fs;
    use std::mem::{size_of, size_of_val};
    use std::path::PathBuf;
    use std::sync::Arc;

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

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;

    struct DeviceBuffer {
        pointer: *mut c_void,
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
            if bytes == 0 {
                return Err("device allocation bytes missing".into());
            }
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

        fn allocate_f32(&self, values: usize) -> Result<DeviceBuffer, String> {
            self.allocate(
                values
                    .checked_mul(size_of::<f32>())
                    .ok_or("f32 allocation overflow")?,
            )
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

        fn download_f32_address(&self, address: u64, values: usize) -> Result<Vec<f32>, String> {
            let mut output = vec![0.0f32; values];
            let status = unsafe {
                (self.memcpy)(
                    output.as_mut_ptr().cast(),
                    address as usize as *const c_void,
                    size_of_val(output.as_slice()),
                    2,
                )
            };
            if status != 0 {
                return Err(format!("cudaMemcpyD2H:{status}:{address}:{values}"));
            }
            Ok(output)
        }
    }

    struct ExecutionBuffers {
        qkv: DeviceBuffer,
        z: DeviceBuffer,
        alpha: DeviceBuffer,
        beta: DeviceBuffer,
        qkv_output: DeviceBuffer,
        output: DeviceBuffer,
    }

    impl ExecutionBuffers {
        fn allocate(cuda: &CudaRuntime) -> Result<Self, String> {
            Ok(Self {
                qkv: cuda.allocate_f32(QKV_DIM)?,
                z: cuda.allocate_f32(VALUE_DIM)?,
                alpha: cuda.allocate_f32(NUM_V_HEADS)?,
                beta: cuda.allocate_f32(NUM_V_HEADS)?,
                qkv_output: cuda.allocate_f32(QKV_DIM)?,
                output: cuda.allocate_f32(VALUE_DIM)?,
            })
        }

        fn snapshot(
            &self,
            cuda: &CudaRuntime,
            state: Q1LinearAttentionDeviceStateView,
        ) -> Result<Vec<Vec<f32>>, String> {
            Ok(vec![
                cuda.download_f32_address(self.qkv.address(), QKV_DIM)?,
                cuda.download_f32_address(self.z.address(), VALUE_DIM)?,
                cuda.download_f32_address(self.alpha.address(), NUM_V_HEADS)?,
                cuda.download_f32_address(self.beta.address(), NUM_V_HEADS)?,
                cuda.download_f32_address(self.qkv_output.address(), QKV_DIM)?,
                cuda.download_f32_address(state.conv_tail_device_address, TAIL_ROWS * QKV_DIM)?,
                cuda.download_f32_address(state.recurrent_state_device_address, STATE_VALUES)?,
                cuda.download_f32_address(self.output.address(), VALUE_DIM)?,
            ])
        }
    }

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let model_config_path = absolute(args.next(), "model config")?;
        let tensor_map_path = absolute(args.next(), "tensor map")?;
        let pack_root = absolute(args.next(), "pack root")?;
        let identity_manifest_path = absolute(args.next(), "identity manifest")?;
        let block_index = args
            .next()
            .ok_or("block index required")?
            .parse::<usize>()
            .map_err(|error| format!("block index invalid:{error}"))?;
        let module_path = absolute(args.next(), "module")?;
        let module_sha256 = args.next().ok_or("module sha256 required")?;
        let architecture = args.next().unwrap_or_else(|| "compute_86".into());
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }

        let model_config_bytes =
            fs::read(&model_config_path).map_err(|error| format!("model config read:{error}"))?;
        let tensor_map_bytes =
            fs::read(&tensor_map_path).map_err(|error| format!("tensor map read:{error}"))?;
        let identity_manifest_bytes = fs::read(&identity_manifest_path)
            .map_err(|error| format!("identity manifest read:{error}"))?;
        let model_config: Value = serde_json::from_slice(&model_config_bytes)
            .map_err(|error| format!("model config parse:{error}"))?;
        let tensor_map: Value = serde_json::from_slice(&tensor_map_bytes)
            .map_err(|error| format!("tensor map parse:{error}"))?;
        let identity_manifest: Value = serde_json::from_slice(&identity_manifest_bytes)
            .map_err(|error| format!("identity manifest parse:{error}"))?;
        validate_identity_manifest_contract(&identity_manifest)?;

        let role_plan = DenseTensorRolePlan::bind_json(&model_config, &tensor_map, 64)
            .map_err(|error| format!("role plan bind:{error}"))?;
        let block = role_plan
            .blocks
            .get(block_index)
            .ok_or_else(|| format!("block missing:{block_index}"))?;
        let DenseMixerRolePlan::Linear(linear) = &block.mixer else {
            return Err(format!("block is not linear:{block_index}"));
        };
        let bindings = [
            &linear.in_proj_qkv,
            &linear.in_proj_z,
            &linear.in_proj_a,
            &linear.in_proj_b,
            &linear.conv1d,
            &linear.a_log,
            &linear.dt_bias,
            &linear.norm,
        ];
        let identity_files = manifest_files(&identity_manifest)?;
        let specs = bindings
            .iter()
            .map(|binding| {
                let source_artifact_sha256 = identity_files
                    .get(&binding.mlf_relative_path)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "identity manifest source missing:{}",
                            binding.mlf_relative_path
                        )
                    })?;
                Ok(MlfSourceSpec {
                    plan_slot: binding.plan_slot,
                    relative_path: binding.mlf_relative_path.clone(),
                    expected_tensor_name: binding.name.clone(),
                    source_artifact_sha256,
                    payload_slice: None,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let identity_manifest_sha256: [u8; 32] = Sha256::digest(&identity_manifest_bytes).into();
        let catalog = MlfSourceCatalog::open(&pack_root, identity_manifest_sha256, specs)
            .map_err(|error| format!("catalog open:{error}"))?;
        let island = qwen36_bf16_linear_block_source_island(&catalog, &role_plan, block_index, 1)?;
        let declared_source_bytes = island.declared_source_bytes;
        let mut pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT,
                maximum_stage_bytes: declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: 4,
                byte_balanced_readers: true,
                automatic_read_ahead: false,
            })
            .map_err(|error| format!("pipeline open:{error}"))?;
        pipeline
            .admit_token(vec![island])
            .map_err(|error| format!("pipeline admit:{error}"))?;
        pipeline
            .prime()
            .map_err(|error| format!("pipeline prime:{error}"))?;
        let stage = pipeline
            .take_next()
            .map_err(|error| format!("pipeline take:{error}"))?
            .ok_or_else(|| "pipeline returned no source stage".to_string())?;
        let host_sources =
            decode_qwen36_bf16_linear_attention_host_sources(&catalog, &role_plan, &stage)?;

        let stream = Arc::new(CudaSessionStream::create(
            "qwen36_bf16_mlf_execution_probe",
        )?);
        let stream_address = stream.address();
        let mut device = CudaExactDeviceSourceStage::upload(
            stage,
            stream.pointer(),
            "qwen36_bf16_mlf_execution_probe",
        )?;
        let device_sources =
            bind_qwen36_bf16_linear_block_device_sources(&catalog, &role_plan, &device)?;

        let mut control_state = Q1LinearAttentionStateSetBuilder::new(
            Arc::clone(&stream),
            role_plan.fingerprint_sha256,
        )?;
        control_state.create_host_mlf_native(block_index as u32, host_sources.as_borrowed())?;
        let control_state_view = control_state.device_state_view(block_index as u32)?;
        let mut candidate_state = Q1LinearAttentionStateSetBuilder::new(
            Arc::clone(&stream),
            role_plan.fingerprint_sha256,
        )?;
        candidate_state.create_host_mlf_native(block_index as u32, host_sources.as_borrowed())?;
        let candidate_state_view = candidate_state.device_state_view(block_index as u32)?;
        device.recycle_source_after_upload(&mut pipeline, "qwen36_bf16_mlf_execution_probe")?;

        let cuda = CudaRuntime::load()?;
        let input = cuda.upload_bf16(&patterned_bf16(INPUT_SIZE, 0.01, 2))?;
        let control = ExecutionBuffers::allocate(&cuda)?;
        let candidate = ExecutionBuffers::allocate(&cuda)?;
        let kernel_binding = bind_qwen35_linear_kernel_module(&architecture)?;
        let kernel_identity = kernel_binding.identity().clone();
        let handles = kernel_binding.handles();
        let output_sizes = [QKV_DIM, VALUE_DIM, NUM_V_HEADS, NUM_V_HEADS];
        let control_outputs = [&control.qkv, &control.z, &control.alpha, &control.beta];
        let mut control_projection =
            CudaBf16ProjectionSession::create(stream_address, "bf16_real_source_control")?;
        for index in 0..4 {
            control_projection.enqueue(CudaBf16ProjectionRequest {
                input_bf16_device_address: input.address(),
                weight_bf16_device_address: device_sources.projection_weight_device_addresses
                    [index],
                output_f32_device_address: control_outputs[index].address(),
                rows: ROWS,
                input_size: INPUT_SIZE,
                output_size: output_sizes[index],
            })?;
        }
        let control_body = launch_linear_attention_rows(linear_request(
            block_index,
            handles.conv_silu_qk_norm_rows as usize,
            handles.recurrent_rows as usize,
            &control,
            control_state_view,
            stream_address,
            "bf16_real_source_control",
        ))
        .map_err(|error| format!("control body:{error:?}"))?;
        stream.synchronize("bf16_real_source_control_complete")?;
        let control_snapshot = control.snapshot(&cuda, control_state_view)?;

        let loaded = Box::leak(Box::new(
            load_qwen36_bf16_linear_block_component(&module_path, &module_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let inspection = loaded.inspection().clone();
        let mut session = unsafe {
            loaded.create_session(&Qwen36Bf16LinearBlockSessionOpenV1 {
                abi_version: QWEN36_BF16_LINEAR_BLOCK_ABI_V1,
                struct_size: size_of::<Qwen36Bf16LinearBlockSessionOpenV1>() as u32,
                stream_address,
                execution_contract_sha256: role_plan.fingerprint_sha256,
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
            weight_bf16_device_address: device_sources.projection_weight_device_addresses[index],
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
            linear_attention: linear_call(
                handles.conv_silu_qk_norm_rows,
                handles.recurrent_rows,
                &candidate,
                candidate_state_view,
                stream_address,
                role_plan.fingerprint_sha256,
                block_index as u32,
            ),
            execution_contract_sha256: role_plan.fingerprint_sha256,
            reserved: [0; 8],
        };
        let component_receipt =
            unsafe { session.execute(&call) }.map_err(|error| error.to_string())?;
        stream.synchronize("bf16_real_source_candidate_complete")?;
        let candidate_snapshot = candidate.snapshot(&cuda, candidate_state_view)?;
        let bitwise_parity = bitwise_equal(&control_snapshot, &candidate_snapshot);

        device.record_consumed(stream.pointer(), "qwen36_bf16_mlf_execution_probe")?;
        stream.synchronize("qwen36_bf16_mlf_execution_probe_retire")?;
        let device_receipt = device.retire(&mut pipeline, "qwen36_bf16_mlf_execution_probe")?;
        let pipeline_receipt = pipeline.receipt().clone();
        let ok = bitwise_parity
            && control_body.launch_count == 2
            && component_receipt.projection_launch_count == 4
            && component_receipt.body_launch_count == 2
            && component_receipt.completion_deferred_to_caller == 1
            && component_receipt.execution_contract_sha256 == role_plan.fingerprint_sha256
            && pipeline_receipt.stages_started == 1
            && pipeline_receipt.stages_completed == 1
            && pipeline_receipt.stages_released == 1
            && pipeline_receipt.live_stages == 0;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen36.bf16_linear_block_mlf_execution_probe.v1",
                "ok": ok,
                "scope": "one_exact_real_mlf_linear_block",
                "promotion_allowed": false,
                "speed_claim": false,
                "block_index": block_index,
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "architecture": architecture,
                "linear_kernel_source_sha256": hex_digest(&kernel_identity.source_sha256),
                "model_config_sha256": hex_digest(&Sha256::digest(&model_config_bytes).into()),
                "tensor_map_sha256": hex_digest(&Sha256::digest(&tensor_map_bytes).into()),
                "identity_manifest_sha256": hex_digest(&identity_manifest_sha256),
                "role_plan_sha256": hex_digest(&role_plan.fingerprint_sha256),
                "catalog_sha256": hex_digest(&catalog.catalog_sha256()),
                "declared_source_bytes": declared_source_bytes,
                "exact_source_count": device_sources.exact_source_count,
                "projection_source_identities": device_sources.projection_identity_sha256.iter().map(hex_digest).collect::<Vec<_>>(),
                "bitwise_parity": bitwise_parity,
                "compared_surfaces": [
                    "qkv_projection", "z_projection", "alpha_projection", "beta_projection",
                    "qkv_convolution", "convolution_tail", "recurrent_state", "body_output"
                ],
                "control_body_launch_count": control_body.launch_count,
                "component_projection_launch_count": component_receipt.projection_launch_count,
                "component_body_launch_count": component_receipt.body_launch_count,
                "completion_deferred_to_caller": component_receipt.completion_deferred_to_caller == 1,
                "execution_ordinal": component_receipt.execution_ordinal,
                "device_stage": device_receipt,
                "source_pipeline": {
                    "source_reads": pipeline_receipt.source_reads,
                    "source_bytes_read": pipeline_receipt.source_bytes_read,
                    "source_read_wall_ns": pipeline_receipt.source_read_wall_ns,
                    "source_read_sum_ns": pipeline_receipt.source_read_sum_ns,
                    "source_readers": pipeline_receipt.source_readers,
                    "byte_balanced_readers": pipeline_receipt.byte_balanced_readers,
                    "stages_started": pipeline_receipt.stages_started,
                    "stages_completed": pipeline_receipt.stages_completed,
                    "stages_released": pipeline_receipt.stages_released,
                    "live_stages": pipeline_receipt.live_stages,
                },
                "ownership": {
                    "model_role_binding": "lokai_model_qwen36",
                    "model_component": "lokai_model_qwen36_bf16_module",
                    "bounded_source_reader": "lokai_backend_cuda::exact_source_pipeline",
                    "device_source_owner": "lokai_backend_cuda::exact_device_source",
                    "recurrent_state_owner": "lokai_backend_cuda::q1_linear_state_set",
                    "hash_first_module_load": true,
                    "monolith_callback": false,
                    "python_hot_callbacks": false,
                    "torch_imported": false,
                },
                "remaining": [
                    "bind_full_attention_and_ffn_blocks",
                    "compose_full_depth_text_session",
                    "warden_quality_and_clean_install_qualification"
                ]
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err("real MLF linear-block execution gate failed".into())
        }
    }

    fn linear_request<'a>(
        block_index: usize,
        conv_handle: usize,
        recurrent_handle: usize,
        buffers: &'a ExecutionBuffers,
        state: Q1LinearAttentionDeviceStateView,
        stream_address: u64,
        label: &'a str,
    ) -> Qwen35LinearAttentionRowsRequest<'a> {
        Qwen35LinearAttentionRowsRequest {
            layer_index: Some(block_index),
            conv_silu_qk_norm_rows_function_handle: conv_handle,
            recurrent_rows_function_handle: recurrent_handle,
            qkv_input_device_address: buffers.qkv.address(),
            qkv_output_device_address: buffers.qkv_output.address(),
            z_device_address: buffers.z.address(),
            alpha_device_address: buffers.alpha.address(),
            beta_device_address: buffers.beta.address(),
            conv_tail_device_address: state.conv_tail_device_address,
            recurrent_state_device_address: state.recurrent_state_device_address,
            conv_device_address: state.conv_device_address,
            a_state_device_address: state.a_state_device_address,
            dt_bias_device_address: state.dt_bias_device_address,
            linear_norm_device_address: state.linear_norm_device_address,
            output_device_address: buffers.output.address(),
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
            label,
        }
    }

    fn linear_call(
        conv_handle: u64,
        recurrent_handle: u64,
        buffers: &ExecutionBuffers,
        state: Q1LinearAttentionDeviceStateView,
        stream_address: u64,
        contract_sha256: [u8; 32],
        block_ordinal: u32,
    ) -> Bf16LinearAttentionStepCallV1 {
        Bf16LinearAttentionStepCallV1 {
            abi_version: BF16_LINEAR_ATTENTION_STEP_ABI_V1,
            struct_size: size_of::<Bf16LinearAttentionStepCallV1>() as u32,
            block_ordinal,
            rows: ROWS as u32,
            conv_silu_qk_norm_rows_function_handle: conv_handle,
            recurrent_rows_function_handle: recurrent_handle,
            qkv_input_device_address: buffers.qkv.address(),
            qkv_output_device_address: buffers.qkv_output.address(),
            z_device_address: buffers.z.address(),
            alpha_device_address: buffers.alpha.address(),
            beta_device_address: buffers.beta.address(),
            conv_tail_device_address: state.conv_tail_device_address,
            recurrent_state_device_address: state.recurrent_state_device_address,
            conv_device_address: state.conv_device_address,
            a_state_device_address: state.a_state_device_address,
            dt_bias_device_address: state.dt_bias_device_address,
            linear_norm_device_address: state.linear_norm_device_address,
            output_device_address: buffers.output.address(),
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
            execution_contract_sha256: contract_sha256,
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

    fn absolute(raw: Option<String>, label: &str) -> Result<PathBuf, String> {
        let path = PathBuf::from(raw.ok_or_else(|| format!("{label} path required"))?);
        if !path.is_absolute() {
            return Err(format!("{label} path must be absolute:{}", path.display()));
        }
        Ok(path)
    }

    fn validate_identity_manifest_contract(manifest: &Value) -> Result<(), String> {
        let manifest_type = manifest.get("type").and_then(Value::as_str);
        let schema_version = manifest.get("schema_version").and_then(Value::as_u64);
        if manifest_type != Some("lokai_mlf_pack_identity_manifest") || schema_version != Some(1) {
            return Err(format!(
                "identity manifest contract mismatch:type={manifest_type:?}:schema_version={schema_version:?}"
            ));
        }
        Ok(())
    }

    fn manifest_files(manifest: &Value) -> Result<BTreeMap<String, [u8; 32]>, String> {
        let entries = manifest
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(|| "identity manifest files missing".to_string())?;
        let mut files = BTreeMap::new();
        for entry in entries {
            let path = entry
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "identity manifest path missing".to_string())?;
            let sha256 = parse_digest(
                entry
                    .get("sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("identity manifest sha missing:{path}"))?,
            )?;
            if files.insert(path.to_string(), sha256).is_some() {
                return Err(format!("identity manifest duplicate path:{path}"));
            }
        }
        Ok(files)
    }

    fn parse_digest(value: &str) -> Result<[u8; 32], String> {
        if value.len() != 64 {
            return Err(format!("digest length invalid:{}", value.len()));
        }
        let mut digest = [0u8; 32];
        for (index, target) in digest.iter_mut().enumerate() {
            *target = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
                .map_err(|error| format!("digest invalid:{error}"))?;
        }
        Ok(digest)
    }

    fn hex_digest(value: &[u8; 32]) -> String {
        let mut result = String::with_capacity(64);
        for byte in value {
            use std::fmt::Write;
            let _ = write!(result, "{byte:02x}");
        }
        result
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
    eprintln!("probe_bf16_linear_block_mlf_execution requires Linux CUDA");
    std::process::exit(2);
}
