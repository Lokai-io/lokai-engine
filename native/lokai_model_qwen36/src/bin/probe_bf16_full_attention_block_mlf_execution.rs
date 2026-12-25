#![recursion_limit = "256"]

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
    use lokai_backend_cuda::exact_device_source::CudaExactDeviceSourceStage;
    use lokai_backend_cuda::exact_source_pipeline::{
        CudaExactSourcePipeline, CudaExactSourcePipelineLimits,
    };
    use lokai_backend_cuda::pointwise_runtime::{
        launch_mtp_prompt_attention, CudaMtpPromptAttentionRequest,
    };
    use lokai_backend_cuda::qwen35_shared_kernel_module_runtime::bind_qwen35_shared_kernel_modules;
    use lokai_model_qwen36::{
        bind_qwen36_bf16_full_attention_block_device_sources,
        decode_qwen36_bf16_full_attention_host_sources,
        load_qwen36_bf16_full_attention_block_component,
        qwen36_bf16_full_attention_block_source_island, DenseMixerRolePlan, DenseTensorRolePlan,
        Qwen36Bf16FullAttentionBlockCallV1, Qwen36Bf16FullAttentionBlockSessionOpenV1,
        QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1, QWEN36_BF16_FULL_ATTENTION_BLOCK_SOURCE_COUNT,
    };
    use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::fs;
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
        let pack_root = absolute(args.next(), "pack root")?;
        let model_config_path = absolute(args.next(), "model config")?;
        let tensor_map_path = absolute(args.next(), "tensor map")?;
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
        let DenseMixerRolePlan::Full(full) = &block.mixer else {
            return Err(format!("block is not full attention:{block_index}"));
        };
        let bindings = [
            &full.q_proj,
            &full.k_proj,
            &full.v_proj,
            &full.o_proj,
            &full.q_norm,
            &full.k_norm,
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
        let island =
            qwen36_bf16_full_attention_block_source_island(&catalog, &role_plan, block_index, 1)?;
        let declared_source_bytes = island.declared_source_bytes;
        let mut pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: QWEN36_BF16_FULL_ATTENTION_BLOCK_SOURCE_COUNT,
                maximum_stage_bytes: declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: 3,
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
            decode_qwen36_bf16_full_attention_host_sources(&catalog, &role_plan, &stage)?;

        let stream = CudaSessionStream::create("qwen36_bf16_full_attention_mlf_probe")?;
        let stream_address = stream.address();
        let mut device = CudaExactDeviceSourceStage::upload(
            stage,
            stream.pointer(),
            "qwen36_bf16_full_attention_mlf_probe",
        )?;
        let device_sources =
            bind_qwen36_bf16_full_attention_block_device_sources(&catalog, &role_plan, &device)?;
        device
            .recycle_source_after_upload(&mut pipeline, "qwen36_bf16_full_attention_mlf_probe")?;

        let kernel_binding = bind_qwen35_shared_kernel_modules(&architecture)?;
        let kernel_identity = kernel_binding.identity().clone();
        let append_handle = kernel_binding.handles().mtp_append_kv_rows_host_rotary;
        let attention_handle = kernel_binding.handles().mtp_attention_rows_host_parity_bf16;
        let cuda = CudaRuntime::load()?;
        let input = cuda.upload_bf16(&patterned_bf16(HIDDEN, 0.01, 2))?;
        let q_norm = cuda.upload_f32(&host_sources.q_norm)?;
        let k_norm = cuda.upload_f32(&host_sources.k_norm)?;
        let rotary_cos = cuda.upload_f32(&vec![1.0; ROPE_DIM / 2])?;
        let rotary_sin = cuda.upload_f32(&vec![0.0; ROPE_DIM / 2])?;
        let control = Buffers::allocate(&cuda)?;
        let candidate = Buffers::allocate(&cuda)?;

        let mut control_projection =
            CudaBf16ProjectionSession::create(stream_address, "bf16_real_full_attention_control")?;
        for (weight, output, output_size) in [
            (
                device_sources.projection_weight_device_addresses[0],
                control.q.address(),
                QUERY_WIDTH,
            ),
            (
                device_sources.projection_weight_device_addresses[1],
                control.k.address(),
                KV_WIDTH,
            ),
            (
                device_sources.projection_weight_device_addresses[2],
                control.v.address(),
                KV_WIDTH,
            ),
        ] {
            control_projection.enqueue(projection_request(
                input.address(),
                weight,
                output,
                HIDDEN,
                output_size,
            ))?;
        }
        let control_attention = launch_mtp_prompt_attention(attention_request(
            append_handle,
            attention_handle,
            &control,
            &q_norm,
            &k_norm,
            &rotary_cos,
            &rotary_sin,
            stream_address,
            "bf16_real_full_attention_control",
        ))
        .map_err(|error| format!("control attention:{error:?}"))?;
        control_projection.enqueue(projection_request(
            control.attention.address(),
            device_sources.projection_weight_device_addresses[3],
            control.output.address(),
            VALUE_WIDTH,
            HIDDEN,
        ))?;
        stream.synchronize("bf16_real_full_attention_control_complete")?;
        let control_snapshot = control.snapshot(&cuda)?;

        let loaded = Box::leak(Box::new(
            load_qwen36_bf16_full_attention_block_component(&module_path, &module_sha256)
                .map_err(|error| error.to_string())?,
        ));
        let inspection = loaded.inspection().clone();
        let mut session = unsafe {
            loaded.create_session(&Qwen36Bf16FullAttentionBlockSessionOpenV1 {
                abi_version: QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1,
                struct_size: size_of::<Qwen36Bf16FullAttentionBlockSessionOpenV1>() as u32,
                stream_address,
                execution_contract_sha256: role_plan.fingerprint_sha256,
                reserved: [0; 8],
            })
        }
        .map_err(|error| error.to_string())?;
        let component_receipt = unsafe {
            session.execute(&Qwen36Bf16FullAttentionBlockCallV1 {
                abi_version: QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1,
                struct_size: size_of::<Qwen36Bf16FullAttentionBlockCallV1>() as u32,
                block_ordinal: block_index as u32,
                reserved_u32: 0,
                stream_address,
                q: projection_call(
                    input.address(),
                    device_sources.projection_weight_device_addresses[0],
                    candidate.q.address(),
                    HIDDEN,
                    QUERY_WIDTH,
                ),
                k: projection_call(
                    input.address(),
                    device_sources.projection_weight_device_addresses[1],
                    candidate.k.address(),
                    HIDDEN,
                    KV_WIDTH,
                ),
                v: projection_call(
                    input.address(),
                    device_sources.projection_weight_device_addresses[2],
                    candidate.v.address(),
                    HIDDEN,
                    KV_WIDTH,
                ),
                o: projection_call(
                    candidate.attention.address(),
                    device_sources.projection_weight_device_addresses[3],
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
                execution_contract_sha256: role_plan.fingerprint_sha256,
                reserved: [0; 8],
            })
        }
        .map_err(|error| error.to_string())?;
        stream.synchronize("bf16_real_full_attention_candidate_complete")?;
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
            .collect::<BTreeMap<_, _>>();
        let bitwise_parity = surface_parity.values().all(|value| *value);

        device.record_consumed(stream.pointer(), "qwen36_bf16_full_attention_mlf_probe")?;
        stream.synchronize("qwen36_bf16_full_attention_mlf_probe_retire")?;
        let device_receipt =
            device.retire(&mut pipeline, "qwen36_bf16_full_attention_mlf_probe")?;
        let pipeline_receipt = pipeline.receipt().clone();
        let ok = bitwise_parity
            && control_attention.launch_count == 2
            && component_receipt.projection_launch_count == 4
            && component_receipt.attention_launch_count == 2
            && component_receipt.cache_rows_after == 1
            && component_receipt.completion_deferred_to_caller == 1
            && component_receipt.execution_contract_sha256 == role_plan.fingerprint_sha256
            && device_sources.exact_source_count == QWEN36_BF16_FULL_ATTENTION_BLOCK_SOURCE_COUNT
            && pipeline_receipt.source_reads
                == QWEN36_BF16_FULL_ATTENTION_BLOCK_SOURCE_COUNT as u64
            && pipeline_receipt.source_bytes_read == declared_source_bytes
            && pipeline_receipt.stages_started == 1
            && pipeline_receipt.stages_completed == 1
            && pipeline_receipt.stages_released == 1
            && pipeline_receipt.live_stages == 0;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen36.bf16_full_attention_block_mlf_execution_probe.v1",
                "ok": ok,
                "scope": "one_exact_real_mlf_full_attention_block",
                "promotion_allowed": false,
                "speed_claim": false,
                "block_index": block_index,
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "architecture": architecture,
                "pointwise_kernel_source_sha256": hex_digest(&kernel_identity.pointwise_source_sha256),
                "model_config_sha256": hex_digest(&Sha256::digest(&model_config_bytes).into()),
                "tensor_map_sha256": hex_digest(&Sha256::digest(&tensor_map_bytes).into()),
                "identity_manifest_sha256": hex_digest(&identity_manifest_sha256),
                "role_plan_sha256": hex_digest(&role_plan.fingerprint_sha256),
                "catalog_sha256": hex_digest(&catalog.catalog_sha256()),
                "declared_source_bytes": declared_source_bytes,
                "exact_source_count": device_sources.exact_source_count,
                "projection_source_identities": device_sources.projection_identity_sha256.iter().map(hex_digest).collect::<Vec<_>>(),
                "norm_source_identities": device_sources.norm_identity_sha256.iter().map(hex_digest).collect::<Vec<_>>(),
                "activation_norm_values": host_sources.q_norm.len() + host_sources.k_norm.len(),
                "activation_norm_f32_bytes": (host_sources.q_norm.len() + host_sources.k_norm.len()) * size_of::<f32>(),
                "bitwise_parity": bitwise_parity,
                "surface_parity": surface_parity,
                "component_projection_launch_count": component_receipt.projection_launch_count,
                "component_attention_launch_count": component_receipt.attention_launch_count,
                "cache_rows_after": component_receipt.cache_rows_after,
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
                    "caller_owned_kv": true,
                    "small_norm_decode_at_activation_only": true,
                    "component_device_allocation": false,
                    "component_device_sync": false,
                    "component_host_readback": false,
                    "hash_first_module_load": true,
                    "monolith_callback": false,
                    "python_hot_callbacks": false,
                    "torch_imported": false,
                },
                "remaining": [
                    "compose_full_depth_text_session",
                    "warden_quality_and_clean_install_qualification"
                ]
            }))
            .map_err(|error| error.to_string())?
        );
        if ok {
            Ok(())
        } else {
            Err("real MLF full-attention execution gate failed".into())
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
        (0..length)
            .map(|index| {
                let centered = ((index + offset) % 17) as i32 - 8;
                let bits = (centered as f32 * scale).to_bits();
                let rounding_bias = 0x7fff + ((bits >> 16) & 1);
                (bits.wrapping_add(rounding_bias) >> 16) as u16
            })
            .collect()
    }

    fn absolute(raw: Option<String>, label: &str) -> Result<PathBuf, String> {
        let path = PathBuf::from(raw.ok_or_else(|| format!("{label} path required"))?);
        if !path.is_absolute() {
            return Err(format!("{label} path must be absolute:{}", path.display()));
        }
        Ok(path)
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
    eprintln!("probe_bf16_full_attention_block_mlf_execution requires Linux CUDA");
    std::process::exit(2);
}
