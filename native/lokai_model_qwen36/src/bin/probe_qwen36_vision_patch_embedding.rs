#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
pub mod linux {
    use libloading::Library;
    use lokai_backend_cuda::bf16_projection_component_contract::{
        Bf16ProjectionSessionCreateV1, Bf16ProjectionSessionExecuteV1,
        BF16_PROJECTION_SESSION_ABI_V1,
    };
    use lokai_backend_cuda::bf16_projection_component_loader::{
        load_bf16_projection_session_component, OwnedBf16ProjectionSession,
    };
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::exact_device_source::CudaExactDeviceSourceStage;
    use lokai_backend_cuda::exact_source_pipeline::{
        CudaExactSourcePipeline, CudaExactSourcePipelineLimits,
    };
    use lokai_backend_cuda::noncausal_attention_component_contract::{
        NoncausalAttentionExecuteV1, NoncausalAttentionSessionCreateV1, NONCAUSAL_ATTENTION_ABI_V1,
    };
    use lokai_backend_cuda::noncausal_attention_component_loader::{
        load_noncausal_attention_component, OwnedNoncausalAttentionSession,
    };
    use lokai_backend_cuda::tensor_ops_component_contract::{
        TensorOpsExecuteV1, TensorOpsSessionCreateV1, TENSOR_OPS_ABI_V1, TENSOR_OP_BIAS_ADD_F32,
        TENSOR_OP_BIAS_GELU_F32_TO_BF16, TENSOR_OP_BIAS_RESIDUAL_F32, TENSOR_OP_F32_TO_BF16,
        TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16,
    };
    use lokai_backend_cuda::tensor_ops_component_loader::{
        load_tensor_ops_component, OwnedTensorOpsSession,
    };
    use lokai_model_qwen36::{
        bind_qwen36_vision_block0_device_sources, bind_qwen36_vision_block0_tail_device_sources,
        bind_qwen36_vision_device_sources, bind_qwen36_vision_merger_device_sources,
        bind_qwen36_vision_transformer_block_device_sources, decode_qwen36_vision_host_sources,
        open_qwen35_q4_native_owner, qwen35_q4_native_owner_config_from_activation,
        qwen36_vision_block0_source_island, qwen36_vision_block0_tail_source_island,
        qwen36_vision_merger_source_island, qwen36_vision_source_island,
        qwen36_vision_transformer_block_source_island, Qwen35AdaptiveCompletionContract,
        Qwen35Q4NativeOwner, Qwen35RuntimeActivation, Qwen36ImageGrid, Qwen36MultimodalPromptPlan,
        Qwen36VisionBlock0SourcePlan, Qwen36VisionBlock0TailSourcePlan,
        Qwen36VisionMergerSourcePlan, Qwen36VisionSourcePlan,
        Qwen36VisionTransformerBlockSourcePlan, QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
        QWEN36_VISION_BLOCK0_SOURCE_COUNT, QWEN36_VISION_BLOCK0_TAIL_SOURCE_COUNT,
        QWEN36_VISION_HIDDEN_SIZE, QWEN36_VISION_INTERMEDIATE_SIZE,
        QWEN36_VISION_LANGUAGE_HIDDEN_SIZE, QWEN36_VISION_MERGER_HIDDEN_SIZE,
        QWEN36_VISION_MERGER_SOURCE_COUNT, QWEN36_VISION_MERGE_UNIT,
        QWEN36_VISION_PATCH_INPUT_SIZE, QWEN36_VISION_QKV_SIZE, QWEN36_VISION_SOURCE_COUNT,
        QWEN36_VISION_TRANSFORMER_BLOCKS, QWEN36_VISION_TRANSFORMER_BLOCK_SOURCE_COUNT,
    };
    use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::collections::{BTreeMap, BTreeSet};
    use std::ffi::c_void;
    use std::fs;
    use std::mem::size_of;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
    type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
    type CudaMemcpyAsync =
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32;
    type CudaMemsetAsync = unsafe extern "C" fn(*mut c_void, i32, usize, *mut c_void) -> i32;
    type CudaDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
    // The 64-thread tensor-ops route keeps moment accumulation serial per row.
    const QWEN36_VISION_NORM_BLOCK_THREADS: u32 = 64;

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

    #[derive(Clone, Copy)]
    enum DiagnosticSnapshotDtype {
        F32,
        Bf16Bits,
    }

    struct AsyncStageSnapshot {
        block_index: usize,
        stage: &'static str,
        dtype: DiagnosticSnapshotDtype,
        values: usize,
        buffer: DeviceBuffer,
        captured: bool,
    }

    struct CudaRuntime {
        _library: Library,
        malloc: CudaMalloc,
        free: CudaFree,
        memcpy: CudaMemcpy,
        memcpy_async: CudaMemcpyAsync,
        memset_async: CudaMemsetAsync,
        device_get_attribute: CudaDeviceGetAttribute,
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
            let memcpy_async = unsafe {
                *library
                    .get::<CudaMemcpyAsync>(b"cudaMemcpyAsync\0")
                    .map_err(|error| error.to_string())?
            };
            let memset_async = unsafe {
                *library
                    .get::<CudaMemsetAsync>(b"cudaMemsetAsync\0")
                    .map_err(|error| error.to_string())?
            };
            let device_get_attribute = unsafe {
                *library
                    .get::<CudaDeviceGetAttribute>(b"cudaDeviceGetAttribute\0")
                    .map_err(|error| error.to_string())?
            };
            Ok(Self {
                _library: library,
                malloc,
                free,
                memcpy,
                memcpy_async,
                memset_async,
                device_get_attribute,
            })
        }

        fn allocate(&self, bytes: usize) -> Result<DeviceBuffer, String> {
            if bytes == 0 {
                return Err("qwen36_vision_cuda_allocation_empty".into());
            }
            let mut pointer = std::ptr::null_mut();
            let status = unsafe { (self.malloc)(&mut pointer, bytes) };
            if status != 0 || pointer.is_null() {
                return Err(format!("qwen36_vision_cuda_malloc:{status}:{bytes}"));
            }
            Ok(DeviceBuffer {
                pointer,
                free: self.free,
            })
        }

        fn upload_bf16(&self, source: &[u16]) -> Result<DeviceBuffer, String> {
            let bytes = source
                .len()
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_input_bytes_overflow".to_string())?;
            let buffer = self.allocate(bytes)?;
            let status = unsafe { (self.memcpy)(buffer.pointer, source.as_ptr().cast(), bytes, 1) };
            if status != 0 {
                return Err(format!("qwen36_vision_cuda_h2d:{status}:{bytes}"));
            }
            Ok(buffer)
        }

        fn upload_f32(&self, source: &[f32]) -> Result<DeviceBuffer, String> {
            self.upload_bytes(
                source.as_ptr().cast(),
                source
                    .len()
                    .checked_mul(size_of::<f32>())
                    .ok_or_else(|| "qwen36_vision_f32_upload_bytes_overflow".to_string())?,
            )
        }

        fn upload_i32(&self, source: &[i32]) -> Result<DeviceBuffer, String> {
            self.upload_bytes(
                source.as_ptr().cast(),
                source
                    .len()
                    .checked_mul(size_of::<i32>())
                    .ok_or_else(|| "qwen36_vision_i32_upload_bytes_overflow".to_string())?,
            )
        }

        fn upload_bytes(
            &self,
            source: *const c_void,
            bytes: usize,
        ) -> Result<DeviceBuffer, String> {
            if bytes == 0 {
                return Err("qwen36_vision_upload_empty".into());
            }
            let buffer = self.allocate(bytes)?;
            let status = unsafe { (self.memcpy)(buffer.pointer, source, bytes, 1) };
            if status != 0 {
                return Err(format!("qwen36_vision_cuda_h2d:{status}:{bytes}"));
            }
            Ok(buffer)
        }

        fn copy_device_async(
            &self,
            destination: &DeviceBuffer,
            source: &DeviceBuffer,
            bytes: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            self.copy_device_address_async(destination, source.address(), bytes, stream)
        }

        fn copy_device_address_async(
            &self,
            destination: &DeviceBuffer,
            source_address: u64,
            bytes: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            if source_address == 0 || bytes == 0 || stream.is_null() {
                return Err("qwen36_vision_async_snapshot_invalid".into());
            }
            let status = unsafe {
                (self.memcpy_async)(
                    destination.pointer,
                    source_address as usize as *const c_void,
                    bytes,
                    3,
                    stream,
                )
            };
            if status != 0 {
                return Err(format!("qwen36_vision_cuda_d2d_async:{status}:{bytes}"));
            }
            Ok(())
        }

        fn memset_device_async(
            &self,
            destination: &DeviceBuffer,
            value: u8,
            bytes: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            if bytes == 0 || stream.is_null() {
                return Err("qwen36_vision_async_memset_invalid".into());
            }
            let status = unsafe {
                (self.memset_async)(destination.pointer, i32::from(value), bytes, stream)
            };
            if status != 0 {
                return Err(format!(
                    "qwen36_vision_cuda_memset_async:{status}:{value}:{bytes}"
                ));
            }
            Ok(())
        }

        fn compute_capability(&self) -> Result<(u32, u32), String> {
            const CUDA_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
            const CUDA_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
            let mut major = 0i32;
            let mut minor = 0i32;
            let major_status = unsafe {
                (self.device_get_attribute)(
                    &mut major,
                    CUDA_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    0,
                )
            };
            let minor_status = unsafe {
                (self.device_get_attribute)(
                    &mut minor,
                    CUDA_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    0,
                )
            };
            if major_status != 0 || minor_status != 0 || major <= 0 || minor < 0 {
                return Err(format!(
                    "qwen36_vision_cuda_compute_capability:{major_status}:{minor_status}:{major}:{minor}"
                ));
            }
            Ok((major as u32, minor as u32))
        }

        fn download_f32(&self, source: &DeviceBuffer, values: usize) -> Result<Vec<f32>, String> {
            let mut output = vec![0.0f32; values];
            let bytes = output
                .len()
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_output_bytes_overflow".to_string())?;
            let status = unsafe {
                (self.memcpy)(
                    output.as_mut_ptr().cast(),
                    source.pointer.cast_const(),
                    bytes,
                    2,
                )
            };
            if status != 0 {
                return Err(format!("qwen36_vision_cuda_d2h:{status}:{bytes}"));
            }
            Ok(output)
        }

        fn download_u16(&self, source: &DeviceBuffer, values: usize) -> Result<Vec<u16>, String> {
            let mut output = vec![0u16; values];
            let bytes = output
                .len()
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_output_u16_bytes_overflow".to_string())?;
            let status = unsafe {
                (self.memcpy)(
                    output.as_mut_ptr().cast(),
                    source.pointer.cast_const(),
                    bytes,
                    2,
                )
            };
            if status != 0 {
                return Err(format!("qwen36_vision_cuda_d2h_u16:{status}:{bytes}"));
            }
            Ok(output)
        }
    }

    fn diagnostic_f32_device(
        cuda: &CudaRuntime,
        source: &DeviceBuffer,
        values: usize,
    ) -> Result<Value, String> {
        let values = cuda.download_f32(source, values)?;
        let bytes = f32_le_bytes(&values);
        Ok(json!({
            "dtype": "f32",
            "values": values.len(),
            "sha256": hex_digest(&Sha256::digest(&bytes).into()),
            "all_finite": values.iter().all(|value| value.is_finite()),
        }))
    }

    fn diagnostic_u16_device(
        cuda: &CudaRuntime,
        source: &DeviceBuffer,
        values: usize,
    ) -> Result<Value, String> {
        let values = cuda.download_u16(source, values)?;
        let bytes = u16_le_bytes(&values);
        Ok(json!({
            "dtype": "bf16_bits",
            "values": values.len(),
            "sha256": hex_digest(&Sha256::digest(&bytes).into()),
        }))
    }

    fn prepare_async_stage_snapshots(
        cuda: &CudaRuntime,
        enabled: bool,
        block_index: usize,
        hidden_values: usize,
        qkv_values: usize,
        fc1_values: usize,
        sample_values: Option<usize>,
        stage_names: &BTreeSet<String>,
    ) -> Result<Vec<AsyncStageSnapshot>, String> {
        if !enabled {
            return Ok(Vec::new());
        }
        let specifications = [
            (
                "norm1_weight",
                DiagnosticSnapshotDtype::Bf16Bits,
                QWEN36_VISION_HIDDEN_SIZE,
            ),
            (
                "norm1_bias",
                DiagnosticSnapshotDtype::Bf16Bits,
                QWEN36_VISION_HIDDEN_SIZE,
            ),
            (
                "input_before_source",
                DiagnosticSnapshotDtype::F32,
                hidden_values,
            ),
            ("input", DiagnosticSnapshotDtype::F32, hidden_values),
            ("norm1", DiagnosticSnapshotDtype::Bf16Bits, hidden_values),
            ("qkv_projection", DiagnosticSnapshotDtype::F32, qkv_values),
            ("qkv_after_bias", DiagnosticSnapshotDtype::F32, qkv_values),
            ("attention", DiagnosticSnapshotDtype::F32, hidden_values),
            (
                "attention_bf16",
                DiagnosticSnapshotDtype::Bf16Bits,
                hidden_values,
            ),
            (
                "attention_projection",
                DiagnosticSnapshotDtype::F32,
                hidden_values,
            ),
            (
                "after_attention",
                DiagnosticSnapshotDtype::F32,
                hidden_values,
            ),
            ("norm2", DiagnosticSnapshotDtype::Bf16Bits, hidden_values),
            ("fc1", DiagnosticSnapshotDtype::F32, fc1_values),
            ("activated", DiagnosticSnapshotDtype::Bf16Bits, fc1_values),
            ("fc2", DiagnosticSnapshotDtype::F32, hidden_values),
            ("output", DiagnosticSnapshotDtype::F32, hidden_values),
        ];
        specifications
            .into_iter()
            .filter(|(stage, _, _)| stage_names.is_empty() || stage_names.contains(*stage))
            .map(|(stage, dtype, values)| {
                let values = sample_values.map_or(values, |sample| values.min(sample));
                let element_bytes = match dtype {
                    DiagnosticSnapshotDtype::F32 => size_of::<f32>(),
                    DiagnosticSnapshotDtype::Bf16Bits => size_of::<u16>(),
                };
                let bytes = values.checked_mul(element_bytes).ok_or_else(|| {
                    format!("qwen36_vision_async_stage_snapshot_bytes_overflow:{stage}")
                })?;
                Ok(AsyncStageSnapshot {
                    block_index,
                    stage,
                    dtype,
                    values,
                    buffer: cuda.allocate(bytes)?,
                    captured: false,
                })
            })
            .collect()
    }

    fn capture_async_stage(
        cuda: &CudaRuntime,
        snapshots: &mut [AsyncStageSnapshot],
        stage: &'static str,
        source: &DeviceBuffer,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if snapshots.is_empty() {
            return Ok(());
        }
        let Some(snapshot) = snapshots
            .iter_mut()
            .find(|snapshot| snapshot.stage == stage)
        else {
            return Ok(());
        };
        if snapshot.captured {
            return Err(format!(
                "qwen36_vision_async_stage_snapshot_repeated:{stage}"
            ));
        }
        let element_bytes = match snapshot.dtype {
            DiagnosticSnapshotDtype::F32 => size_of::<f32>(),
            DiagnosticSnapshotDtype::Bf16Bits => size_of::<u16>(),
        };
        let bytes = snapshot
            .values
            .checked_mul(element_bytes)
            .ok_or_else(|| format!("qwen36_vision_async_stage_capture_bytes_overflow:{stage}"))?;
        cuda.copy_device_async(&snapshot.buffer, source, bytes, stream)?;
        snapshot.captured = true;
        Ok(())
    }

    fn capture_async_stage_address(
        cuda: &CudaRuntime,
        snapshots: &mut [AsyncStageSnapshot],
        stage: &'static str,
        source_address: u64,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if snapshots.is_empty() {
            return Ok(());
        }
        let Some(snapshot) = snapshots
            .iter_mut()
            .find(|snapshot| snapshot.stage == stage)
        else {
            return Ok(());
        };
        if snapshot.captured {
            return Err(format!(
                "qwen36_vision_async_stage_snapshot_repeated:{stage}"
            ));
        }
        let element_bytes = match snapshot.dtype {
            DiagnosticSnapshotDtype::F32 => size_of::<f32>(),
            DiagnosticSnapshotDtype::Bf16Bits => size_of::<u16>(),
        };
        let bytes = snapshot
            .values
            .checked_mul(element_bytes)
            .ok_or_else(|| format!("qwen36_vision_async_stage_capture_bytes_overflow:{stage}"))?;
        cuda.copy_device_address_async(&snapshot.buffer, source_address, bytes, stream)?;
        snapshot.captured = true;
        Ok(())
    }

    fn allocate_transformer_buffer(
        cuda: &CudaRuntime,
        bytes: usize,
        stream: *mut c_void,
        poison: Option<u8>,
        label: &str,
    ) -> Result<DeviceBuffer, String> {
        let buffer = cuda.allocate(bytes)?;
        if let Some(value) = poison {
            cuda.memset_device_async(&buffer, value, bytes, stream)
                .map_err(|error| format!("{label}:{error}"))?;
        }
        Ok(buffer)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_vision_transformer_block(
        catalog: &MlfSourceCatalog,
        plan: &Qwen36VisionTransformerBlockSourcePlan,
        stream: &CudaSessionStream,
        cuda: &CudaRuntime,
        projection_session: &mut OwnedBf16ProjectionSession,
        attention_session: &mut OwnedNoncausalAttentionSession,
        tensor_ops_session: &mut OwnedTensorOpsSession,
        rotary_cos_device: &DeviceBuffer,
        rotary_sin_device: &DeviceBuffer,
        sequence_offsets_device: &DeviceBuffer,
        input_device: &DeviceBuffer,
        rows: usize,
        diagnostic_stages: bool,
        mut async_stage_snapshots: Vec<AsyncStageSnapshot>,
        allocation_poison: Option<u8>,
    ) -> Result<(DeviceBuffer, Value, Vec<AsyncStageSnapshot>), String> {
        let started = Instant::now();
        let hidden_values = rows
            .checked_mul(QWEN36_VISION_HIDDEN_SIZE)
            .ok_or_else(|| "qwen36_vision_block_hidden_values_overflow".to_string())?;
        let qkv_values = rows
            .checked_mul(QWEN36_VISION_QKV_SIZE)
            .ok_or_else(|| "qwen36_vision_block_qkv_values_overflow".to_string())?;
        let fc1_values = rows
            .checked_mul(QWEN36_VISION_INTERMEDIATE_SIZE)
            .ok_or_else(|| "qwen36_vision_block_fc1_values_overflow".to_string())?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "input_before_source",
            input_device,
            stream.pointer(),
        )?;
        let token_ordinal = 100u64
            .checked_add(plan.block_index as u64)
            .ok_or_else(|| "qwen36_vision_block_token_ordinal_overflow".to_string())?;
        let island = qwen36_vision_transformer_block_source_island(catalog, plan, token_ordinal)?;
        let declared_source_bytes = island.declared_source_bytes;
        let mut pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: QWEN36_VISION_TRANSFORMER_BLOCK_SOURCE_COUNT,
                maximum_stage_bytes: declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: QWEN36_VISION_TRANSFORMER_BLOCK_SOURCE_COUNT,
                byte_balanced_readers: true,
                automatic_read_ahead: false,
            })
            .map_err(|error| format!("qwen36_vision_block_pipeline_open:{error}"))?;
        pipeline
            .admit_token(vec![island])
            .map_err(|error| format!("qwen36_vision_block_pipeline_admit:{error}"))?;
        pipeline
            .prime()
            .map_err(|error| format!("qwen36_vision_block_pipeline_prime:{error}"))?;
        let stage = pipeline
            .take_next()
            .map_err(|error| format!("qwen36_vision_block_pipeline_take:{error}"))?
            .ok_or_else(|| "qwen36_vision_block_pipeline_no_stage".to_string())?;
        let mut device_sources = CudaExactDeviceSourceStage::upload(
            stage,
            stream.pointer(),
            "qwen36_vision_transformer_block",
        )?;
        let bound =
            bind_qwen36_vision_transformer_block_device_sources(catalog, plan, &device_sources)?;
        device_sources
            .recycle_source_after_upload(&mut pipeline, "qwen36_vision_transformer_block")?;
        capture_async_stage_address(
            cuda,
            &mut async_stage_snapshots,
            "norm1_weight",
            bound.norm1_weight_device_address,
            stream.pointer(),
        )?;
        capture_async_stage_address(
            cuda,
            &mut async_stage_snapshots,
            "norm1_bias",
            bound.norm1_bias_device_address,
            stream.pointer(),
        )?;

        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "input",
            input_device,
            stream.pointer(),
        )?;

        let norm1_device = allocate_transformer_buffer(
            cuda,
            hidden_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_block_norm1_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_norm1_poison",
        )?;
        let norm1 = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16,
                block_threads: QWEN36_VISION_NORM_BLOCK_THREADS,
                input0_device_address: input_device.address(),
                input1_device_address: bound.norm1_weight_device_address,
                input2_device_address: bound.norm1_bias_device_address,
                output_device_address: norm1_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 1.0e-6,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_norm1:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "norm1",
            &norm1_device,
            stream.pointer(),
        )?;

        let qkv_device = allocate_transformer_buffer(
            cuda,
            qkv_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block_qkv_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_qkv_poison",
        )?;
        let qkv_projection = unsafe {
            projection_session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: norm1_device.address(),
                weight_bf16_device_address: bound.qkv_weight_device_address,
                output_f32_device_address: qkv_device.address(),
                rows: rows as u64,
                input_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                output_size: QWEN36_VISION_QKV_SIZE as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_qkv:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "qkv_projection",
            &qkv_device,
            stream.pointer(),
        )?;
        let qkv_bias = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_ADD_F32,
                block_threads: 256,
                input0_device_address: qkv_device.address(),
                input1_device_address: bound.qkv_bias_device_address,
                input2_device_address: 0,
                output_device_address: qkv_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_QKV_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_qkv_bias:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "qkv_after_bias",
            &qkv_device,
            stream.pointer(),
        )?;

        let attention_device = allocate_transformer_buffer(
            cuda,
            hidden_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block_attention_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_attention_poison",
        )?;
        let attention = unsafe {
            attention_session.execute(&NoncausalAttentionExecuteV1 {
                abi_version: NONCAUSAL_ATTENTION_ABI_V1,
                struct_size: size_of::<NoncausalAttentionExecuteV1>() as u32,
                packed_qkv_f32_device_address: qkv_device.address(),
                rotary_cos_f32_device_address: rotary_cos_device.address(),
                rotary_sin_f32_device_address: rotary_sin_device.address(),
                sequence_offsets_i32_device_address: sequence_offsets_device.address(),
                output_f32_device_address: attention_device.address(),
                rows: rows as u64,
                sequence_count: 1,
                head_count: 16,
                head_dim: 72,
                scale: (72.0f32).sqrt().recip(),
                block_threads: 256,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_attention:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "attention",
            &attention_device,
            stream.pointer(),
        )?;

        let attention_bf16_device = allocate_transformer_buffer(
            cuda,
            hidden_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_block_attention_bf16_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_attention_bf16_poison",
        )?;
        let attention_convert = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_F32_TO_BF16,
                block_threads: 256,
                input0_device_address: attention_device.address(),
                input1_device_address: 0,
                input2_device_address: 0,
                output_device_address: attention_bf16_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_attention_convert:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "attention_bf16",
            &attention_bf16_device,
            stream.pointer(),
        )?;

        let attention_projection_device = allocate_transformer_buffer(
            cuda,
            hidden_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block_proj_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_projection_poison",
        )?;
        let attention_projection = unsafe {
            projection_session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: attention_bf16_device.address(),
                weight_bf16_device_address: bound.proj_weight_device_address,
                output_f32_device_address: attention_projection_device.address(),
                rows: rows as u64,
                input_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                output_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_proj:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "attention_projection",
            &attention_projection_device,
            stream.pointer(),
        )?;

        let after_attention_device = allocate_transformer_buffer(
            cuda,
            hidden_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block_residual_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_residual_poison",
        )?;
        let attention_residual = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_RESIDUAL_F32,
                block_threads: 256,
                input0_device_address: attention_projection_device.address(),
                input1_device_address: input_device.address(),
                input2_device_address: bound.proj_bias_device_address,
                output_device_address: after_attention_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_attention_residual:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "after_attention",
            &after_attention_device,
            stream.pointer(),
        )?;

        let norm2_device = allocate_transformer_buffer(
            cuda,
            hidden_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_block_norm2_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_norm2_poison",
        )?;
        let norm2 = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16,
                block_threads: QWEN36_VISION_NORM_BLOCK_THREADS,
                input0_device_address: after_attention_device.address(),
                input1_device_address: bound.norm2_weight_device_address,
                input2_device_address: bound.norm2_bias_device_address,
                output_device_address: norm2_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 1.0e-6,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_norm2:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "norm2",
            &norm2_device,
            stream.pointer(),
        )?;

        let fc1_device = allocate_transformer_buffer(
            cuda,
            fc1_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block_fc1_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_fc1_poison",
        )?;
        let fc1_projection = unsafe {
            projection_session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: norm2_device.address(),
                weight_bf16_device_address: bound.fc1_weight_device_address,
                output_f32_device_address: fc1_device.address(),
                rows: rows as u64,
                input_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                output_size: QWEN36_VISION_INTERMEDIATE_SIZE as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_fc1:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "fc1",
            &fc1_device,
            stream.pointer(),
        )?;
        let activated_device = allocate_transformer_buffer(
            cuda,
            fc1_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_block_gelu_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_gelu_poison",
        )?;
        let gelu = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_GELU_F32_TO_BF16,
                block_threads: 256,
                input0_device_address: fc1_device.address(),
                input1_device_address: bound.fc1_bias_device_address,
                input2_device_address: 0,
                output_device_address: activated_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_INTERMEDIATE_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_gelu:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "activated",
            &activated_device,
            stream.pointer(),
        )?;

        let fc2_device = allocate_transformer_buffer(
            cuda,
            hidden_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block_fc2_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_fc2_poison",
        )?;
        let fc2_projection = unsafe {
            projection_session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: activated_device.address(),
                weight_bf16_device_address: bound.fc2_weight_device_address,
                output_f32_device_address: fc2_device.address(),
                rows: rows as u64,
                input_size: QWEN36_VISION_INTERMEDIATE_SIZE as u64,
                output_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_fc2:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "fc2",
            &fc2_device,
            stream.pointer(),
        )?;
        let output_device = allocate_transformer_buffer(
            cuda,
            hidden_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block_output_bytes_overflow".to_string())?,
            stream.pointer(),
            allocation_poison,
            "qwen36_vision_block_output_poison",
        )?;
        let output_residual = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_RESIDUAL_F32,
                block_threads: 256,
                input0_device_address: fc2_device.address(),
                input1_device_address: after_attention_device.address(),
                input2_device_address: bound.fc2_bias_device_address,
                output_device_address: output_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block_output_residual:{error}"))?;
        capture_async_stage(
            cuda,
            &mut async_stage_snapshots,
            "output",
            &output_device,
            stream.pointer(),
        )?;

        device_sources.record_consumed(stream.pointer(), "qwen36_vision_transformer_block")?;
        stream.synchronize("qwen36_vision_transformer_block_drain")?;
        let stage_diagnostics = if diagnostic_stages {
            Some(json!({
                "input": diagnostic_f32_device(cuda, input_device, hidden_values)?,
                "norm1": diagnostic_u16_device(cuda, &norm1_device, hidden_values)?,
                "qkv_after_bias": diagnostic_f32_device(cuda, &qkv_device, qkv_values)?,
                "attention": diagnostic_f32_device(cuda, &attention_device, hidden_values)?,
                "attention_bf16": diagnostic_u16_device(cuda, &attention_bf16_device, hidden_values)?,
                "attention_projection": diagnostic_f32_device(
                    cuda,
                    &attention_projection_device,
                    hidden_values,
                )?,
                "after_attention": diagnostic_f32_device(
                    cuda,
                    &after_attention_device,
                    hidden_values,
                )?,
                "norm2": diagnostic_u16_device(cuda, &norm2_device, hidden_values)?,
                "fc1": diagnostic_f32_device(cuda, &fc1_device, fc1_values)?,
                "activated": diagnostic_u16_device(cuda, &activated_device, fc1_values)?,
                "fc2": diagnostic_f32_device(cuda, &fc2_device, hidden_values)?,
                "output": diagnostic_f32_device(cuda, &output_device, hidden_values)?,
            }))
        } else {
            None
        };
        let wall_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let device_receipt =
            device_sources.retire(&mut pipeline, "qwen36_vision_transformer_block")?;
        let pipeline_receipt = pipeline.receipt().clone();
        if bound.exact_source_count != QWEN36_VISION_TRANSFORMER_BLOCK_SOURCE_COUNT
            || pipeline_receipt.source_reads != QWEN36_VISION_TRANSFORMER_BLOCK_SOURCE_COUNT as u64
            || pipeline_receipt.source_bytes_read != declared_source_bytes
            || pipeline_receipt.live_stages != 0
        {
            return Err(format!(
                "qwen36_vision_block_source_lifecycle_invalid:{}",
                plan.block_index
            ));
        }
        let mut receipt = json!({
            "block_index": plan.block_index,
            "source_plan_sha256": hex_digest(&plan.fingerprint_sha256),
            "declared_source_bytes": declared_source_bytes,
            "weight_identity_sha256": bound.weight_identity_sha256.map(|digest| hex_digest(&digest)),
            "wall_us_including_source_and_drain": wall_us,
            "projection_ordinals": [
                qkv_projection.execution_ordinal,
                attention_projection.execution_ordinal,
                fc1_projection.execution_ordinal,
                fc2_projection.execution_ordinal,
            ],
            "attention_ordinal": attention.execution_ordinal,
            "attention_dynamic_shared_bytes": attention.dynamic_shared_bytes,
            "tensor_op_ordinals": [
                norm1.execution_ordinal,
                qkv_bias.execution_ordinal,
                attention_convert.execution_ordinal,
                attention_residual.execution_ordinal,
                norm2.execution_ordinal,
                gelu.execution_ordinal,
                output_residual.execution_ordinal,
            ],
            "source_pipeline": {
                "source_reads": pipeline_receipt.source_reads,
                "source_bytes_read": pipeline_receipt.source_bytes_read,
                "source_read_wall_ns": pipeline_receipt.source_read_wall_ns,
                "live_stages": pipeline_receipt.live_stages,
            },
            "device_stage": device_receipt,
        });
        if let Some(stage_diagnostics) = stage_diagnostics {
            receipt["diagnostic_stages"] = stage_diagnostics;
        }
        if async_stage_snapshots
            .iter()
            .any(|snapshot| !snapshot.captured)
        {
            return Err(format!(
                "qwen36_vision_async_stage_snapshot_incomplete:{}",
                plan.block_index
            ));
        }
        Ok((output_device, receipt, async_stage_snapshots))
    }

    fn dense_multimodal_runtime_path(model_id: &str) -> Result<&'static str, String> {
        match model_id {
            "qwen3_6_27b_q4_k_pure" => Ok("qwen3_6_dense.q4.cuda.multimodal_first_token_canary"),
            "qwen3_8_27b_q4_k_pure" => Ok("qwen3_8_dense.q4.cuda.multimodal_first_token_canary"),
            _ => Err(format!(
                "qwen36_multimodal_runtime_model_not_admitted:{model_id}"
            )),
        }
    }

    fn execute_multimodal_text_canary(
        runtime_payload_path: &Path,
        prompt_request_path: &Path,
        grid: Qwen36ImageGrid,
        merger_output_device_address: u64,
    ) -> Result<Value, String> {
        let (receipt, _) = execute_multimodal_text_canary_inner(
            runtime_payload_path,
            prompt_request_path,
            grid,
            merger_output_device_address,
            None,
        )?;
        Ok(receipt)
    }

    fn execute_multimodal_text_canary_with_owner(
        runtime_payload_path: &Path,
        prompt_request_path: &Path,
        grid: Qwen36ImageGrid,
        merger_output_device_address: u64,
        owner: Qwen35Q4NativeOwner,
    ) -> Result<(Value, Qwen35Q4NativeOwner), String> {
        execute_multimodal_text_canary_inner(
            runtime_payload_path,
            prompt_request_path,
            grid,
            merger_output_device_address,
            Some(owner),
        )
    }

    fn execute_multimodal_text_canary_inner(
        runtime_payload_path: &Path,
        prompt_request_path: &Path,
        grid: Qwen36ImageGrid,
        merger_output_device_address: u64,
        supplied_owner: Option<Qwen35Q4NativeOwner>,
    ) -> Result<(Value, Qwen35Q4NativeOwner), String> {
        const BACKEND_ID: &str = "cuda";
        const VOCAB_SIZE: usize = 248_320;

        let setup_started = Instant::now();
        if !runtime_payload_path.is_absolute() || !prompt_request_path.is_absolute() {
            return Err("qwen36_multimodal_text_canary_path_not_absolute".into());
        }
        let prompt_read_started = Instant::now();
        let request_bytes = fs::read(prompt_request_path)
            .map_err(|error| format!("qwen36_multimodal_prompt_request_read:{error}"))?;
        let prompt_read_us = prompt_read_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let prompt_plan_started = Instant::now();
        let request: Value = serde_json::from_slice(&request_bytes)
            .map_err(|error| format!("qwen36_multimodal_prompt_request_parse:{error}"))?;
        let token_ids = request
            .get("token_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_multimodal_prompt_token_ids_missing".to_string())?
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .ok_or_else(|| "qwen36_multimodal_prompt_token_id_invalid".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let declared_grid = request
            .get("image_grid_thw")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_multimodal_prompt_grid_missing".to_string())?;
        if declared_grid.len() != 3
            || declared_grid[0].as_u64() != Some(grid.temporal as u64)
            || declared_grid[1].as_u64() != Some(grid.height as u64)
            || declared_grid[2].as_u64() != Some(grid.width as u64)
        {
            return Err("qwen36_multimodal_prompt_grid_mismatch".into());
        }
        let plan = Qwen36MultimodalPromptPlan::bind_single_image(&token_ids, grid)
            .map_err(|error| error.to_string())?;
        let prompt_plan_us = prompt_plan_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;

        let runtime_payload_started = Instant::now();
        let runtime_payload = fs::read(runtime_payload_path)
            .map_err(|error| format!("qwen36_multimodal_runtime_payload_read:{error}"))?;
        let runtime_payload_value: Value = serde_json::from_slice(&runtime_payload)
            .map_err(|error| format!("qwen36_multimodal_runtime_payload_parse:{error}"))?;
        let model_id = runtime_payload_value
            .get("model_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "qwen36_multimodal_runtime_model_id_missing".to_string())?;
        let runtime_path_id = dense_multimodal_runtime_path(model_id)?;
        if runtime_payload_value
            .get("backend_id")
            .and_then(Value::as_str)
            != Some(BACKEND_ID)
        {
            return Err("qwen36_multimodal_runtime_backend_mismatch".into());
        }
        if runtime_payload_value.get("qtype").and_then(Value::as_str) != Some("Q4_K") {
            return Err("qwen36_multimodal_runtime_qtype_mismatch".into());
        }
        if request
            .get("model_id")
            .and_then(Value::as_str)
            .is_some_and(|requested_model_id| requested_model_id != model_id)
        {
            return Err("qwen36_multimodal_prompt_model_id_mismatch".into());
        }
        let runtime_payload_us = runtime_payload_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let cache_capacity_rows = runtime_payload_value
            .get("q4_runtime")
            .and_then(Value::as_object)
            .and_then(|binding| binding.get("cache_capacity_rows"))
            .and_then(Value::as_u64)
            .ok_or_else(|| "qwen36_multimodal_cache_capacity_missing".to_string())?;
        let owner_reused = supplied_owner.is_some();
        let (owner, activation_us, owner_open_us) = if let Some(owner) = supplied_owner {
            (owner, 0, 0)
        } else {
            let activation_started = Instant::now();
            let payload_sha256: [u8; 32] = Sha256::digest(&runtime_payload).into();
            let phase_a = serde_json::to_vec(&json!({
                "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
                "model_id": model_id,
                "backend_id": BACKEND_ID,
                "runtime_path_id": runtime_path_id,
                "runtime_payload_sha256": hex_digest(&payload_sha256),
            }))
            .map_err(|error| format!("qwen36_multimodal_phase_a_serialize:{error}"))?;
            let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
            let activation = Qwen35RuntimeActivation::open(
                model_id,
                BACKEND_ID,
                1,
                &phase_a,
                phase_a_sha256,
                &runtime_payload,
            )
            .map_err(|error| format!("qwen36_multimodal_runtime_activation:{error}"))?;
            let owner_config = qwen35_q4_native_owner_config_from_activation(
                &activation,
                format!("{model_id}_multimodal_first_token_canary"),
            )?;
            let activation_us = activation_started
                .elapsed()
                .as_micros()
                .min(u64::MAX as u128) as u64;
            let owner_open_started = Instant::now();
            let owner = open_qwen35_q4_native_owner(activation, owner_config)?;
            let owner_open_us = owner_open_started
                .elapsed()
                .as_micros()
                .min(u64::MAX as u128) as u64;
            (owner, activation_us, owner_open_us)
        };
        let completion_contract_started = Instant::now();
        let decode_steps = std::env::var("LOKAI_QWEN36_MULTIMODAL_DECODE_STEPS")
            .ok()
            .map(|value| {
                value.parse::<usize>().map_err(|error| {
                    format!("qwen36_multimodal_decode_steps_invalid:{value}:{error}")
                })
            })
            .transpose()?
            .unwrap_or(1);
        let cache_capacity_rows = usize::try_from(cache_capacity_rows)
            .map_err(|_| "qwen36_multimodal_cache_capacity_overflow".to_string())?;
        let maximum_decode_steps = cache_capacity_rows
            .checked_sub(plan.token_ids.len())
            .and_then(|remaining| remaining.checked_add(1))
            .ok_or_else(|| {
                format!(
                    "qwen36_multimodal_prompt_exceeds_cache:{}>{}",
                    plan.token_ids.len(),
                    cache_capacity_rows
                )
            })?;
        if decode_steps == 0 || decode_steps > maximum_decode_steps {
            return Err(format!(
                "qwen36_multimodal_decode_steps_out_of_range:{decode_steps}:maximum={maximum_decode_steps}"
            ));
        }
        let completion_contract_json =
            std::env::var("LOKAI_QWEN36_MULTIMODAL_COMPLETION_CONTRACT_JSON")
                .unwrap_or_else(|_| "{}".to_string());
        let completion = Qwen35AdaptiveCompletionContract::from_json(
            &completion_contract_json,
            decode_steps,
            VOCAB_SIZE,
        )?;
        let adaptive_completion_requested = completion.enabled;
        let completion_contract_us = completion_contract_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let session_create_started = Instant::now();
        let mut session = owner.into_session(completion, decode_steps)?;
        let session_create_us = session_create_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let decode_device_profile_requested =
            std::env::var("LOKAI_QWEN36_MULTIMODAL_DECODE_DEVICE_PROFILE")
                .ok()
                .is_some_and(|value| {
                    matches!(
                        value.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                });
        if decode_device_profile_requested {
            session.enable_decode_device_profile_for_validation()?;
        }
        let setup_total_us = setup_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let started = Instant::now();
        session.execute_multimodal_prompt(&plan, merger_output_device_address)?;
        session.execute_adaptive_decode()?;
        let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let owner_rearm_started = Instant::now();
        let (execution, rearmed_owner, owner_rearm) = session.finish_reusable()?;
        let owner_rearm_us = owner_rearm_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let first = execution
            .token_trace
            .first()
            .ok_or_else(|| "qwen36_multimodal_first_token_missing".to_string())?;
        let token_trace = execution
            .token_trace
            .iter()
            .map(|trace| {
                json!({
                    "token_ordinal": trace.token_ordinal,
                    "token_id": trace.token_id,
                    "topk_ids": trace.topk_ids,
                    "topk_values": trace.topk_values,
                    "nonfinite_count": trace.nonfinite_count,
                })
            })
            .collect::<Vec<_>>();
        let completion_accepted = execution
            .warden
            .get("completion_accepted")
            .and_then(Value::as_bool)
            == Some(true);
        let generated_expected_count = if adaptive_completion_requested {
            !execution.generated_token_ids.is_empty()
                && execution.generated_token_ids.len() <= decode_steps
        } else {
            execution.generated_token_ids.len() == decode_steps
        };
        Ok((
            json!({
                "schema_version": "lokai.qwen36.multimodal_decode_canary.v1",
                "model_id": model_id,
                "runtime_path_id": runtime_path_id,
                "passed": generated_expected_count
                    && token_trace.iter().all(|trace| {
                        trace.get("nonfinite_count").and_then(Value::as_u64) == Some(0)
                            && trace.get("topk_ids").and_then(Value::as_array).is_some_and(|ids| !ids.is_empty())
                            && trace.get("topk_ids").and_then(Value::as_array).map(Vec::len)
                                == trace.get("topk_values").and_then(Value::as_array).map(Vec::len)
                    }),
                "prompt_request_path": prompt_request_path,
                "prompt_request_sha256": format!("{:x}", Sha256::digest(&request_bytes)),
                "prompt_rows": plan.token_ids.len(),
                "image_start_row": plan.image_start_row,
                "image_rows": plan.image_rows,
                "rope_delta": plan.rope_delta,
                "prompt_plan_fingerprint_sha256": hex_digest(&plan.fingerprint_sha256),
                "requested_decode_steps": decode_steps,
                "maximum_decode_steps_from_cache": maximum_decode_steps,
                "adaptive_completion_requested": adaptive_completion_requested,
                "decode_device_profile_requested": decode_device_profile_requested,
                "completion_accepted": completion_accepted,
                "generated_token_ids": execution.generated_token_ids,
                "token_trace": token_trace,
                "first_token": {
                    "token_id": first.token_id,
                    "topk_ids": first.topk_ids,
                    "topk_values": first.topk_values,
                    "nonfinite_count": first.nonfinite_count,
                },
                "elapsed_us": elapsed_us,
                "setup_timing": {
                    "total_us": setup_total_us,
                    "prompt_read_us": prompt_read_us,
                    "prompt_plan_us": prompt_plan_us,
                    "runtime_payload_us": runtime_payload_us,
                    "activation_us": activation_us,
                    "owner_open_us": owner_open_us,
                    "completion_contract_us": completion_contract_us,
                    "session_create_us": session_create_us,
                    "owner_rearm_us": owner_rearm_us,
                    "unattributed_us": setup_total_us.saturating_sub(
                        prompt_read_us
                            .saturating_add(prompt_plan_us)
                            .saturating_add(runtime_payload_us)
                            .saturating_add(activation_us)
                            .saturating_add(owner_open_us)
                            .saturating_add(completion_contract_us)
                            .saturating_add(session_create_us)
                    ),
                },
                "runtime": execution.receipt,
                "owner_reused": owner_reused,
                "owner_rearm": owner_rearm,
                "ownership": {
                    "image_embedding_transfer": "device_to_device",
                    "mrope_owner": "lokai_model_qwen36::multimodal_prompt",
                    "text_body_owner": "lokai_backend_cuda_q4_module",
                    "host_image_embedding_reconstruction": false,
                    "torch_used": false,
                    "monolith_callback": false,
                },
            }),
            rearmed_owner,
        ))
    }

    pub fn execute<I>(args: I) -> Result<Value, String>
    where
        I: IntoIterator<Item = String>,
    {
        execute_inner(args, None, QWEN36_VISION_LANGUAGE_HIDDEN_SIZE).map(|(receipt, _)| receipt)
    }

    pub fn execute_with_text_owner<I>(
        args: I,
        owner: Qwen35Q4NativeOwner,
    ) -> Result<(Value, Qwen35Q4NativeOwner), String>
    where
        I: IntoIterator<Item = String>,
    {
        let (receipt, owner) = execute_inner(args, Some(owner), QWEN36_VISION_LANGUAGE_HIDDEN_SIZE)?;
        owner
            .map(|owner| (receipt, owner))
            .ok_or_else(|| "qwen36_multimodal_text_owner_not_returned".to_string())
    }

    fn execute_inner<I>(
        args: I,
        mut text_owner: Option<Qwen35Q4NativeOwner>,
        language_width: usize,
    ) -> Result<(Value, Option<Qwen35Q4NativeOwner>), String>
    where
        I: IntoIterator<Item = String>,
    {
        let execute_started = Instant::now();
        let mut args = args.into_iter();
        let tensor_map_path = absolute(args.next(), "tensor map")?;
        let pack_root = absolute(args.next(), "pack root")?;
        let identity_manifest_path = absolute(args.next(), "identity manifest")?;
        let component_path = absolute(args.next(), "projection component")?;
        let component_sha256 = args.next().ok_or("projection component sha256 required")?;
        let attention_component_path = absolute(args.next(), "attention component")?;
        let attention_component_sha256 =
            args.next().ok_or("attention component sha256 required")?;
        let tensor_ops_component_path = absolute(args.next(), "tensor ops component")?;
        let tensor_ops_component_sha256 =
            args.next().ok_or("tensor ops component sha256 required")?;
        let input_path = absolute(args.next(), "input")?;
        let rows = parse_positive(args.next(), "rows")?;
        let grid_t = parse_positive(args.next(), "grid_t")?;
        let grid_h = parse_positive(args.next(), "grid_h")?;
        let grid_w = parse_positive(args.next(), "grid_w")?;
        let merge_size = parse_positive(args.next(), "merge_size")?;
        let output_path = absolute(args.next(), "output")?;
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }
        if rows != grid_t.saturating_mul(grid_h).saturating_mul(grid_w) {
            return Err(format!(
                "qwen36_vision_grid_rows_mismatch:{rows}!={grid_t}*{grid_h}*{grid_w}"
            ));
        }
        if grid_h % merge_size != 0 || grid_w % merge_size != 0 {
            return Err("qwen36_vision_grid_not_merge_aligned".into());
        }
        let multimodal_text_canary = match (
            std::env::var_os("LOKAI_QWEN36_MULTIMODAL_RUNTIME_PAYLOAD"),
            std::env::var_os("LOKAI_QWEN36_MULTIMODAL_PROMPT_REQUEST"),
        ) {
            (None, None) => None,
            (Some(runtime_payload), Some(prompt_request)) => {
                let runtime_payload = PathBuf::from(runtime_payload);
                let prompt_request = PathBuf::from(prompt_request);
                if !runtime_payload.is_absolute() || !prompt_request.is_absolute() {
                    return Err("qwen36_multimodal_text_canary_path_not_absolute".into());
                }
                Some((runtime_payload, prompt_request))
            }
            _ => return Err("qwen36_multimodal_text_canary_binding_incomplete".into()),
        };
        if merge_size != 2 || (language_width != QWEN36_VISION_LANGUAGE_HIDDEN_SIZE
            && (multimodal_text_canary.is_some() || text_owner.is_some())) {
            return Err("qwen_vision_encoder_incompatible_text_binding_or_merge".into());
        }
        let diagnostic_blocks = std::env::var("LOKAI_QWEN36_VISION_DIAGNOSTIC_BLOCKS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|value| {
                let clean = value.trim();
                (!clean.is_empty()).then_some(clean)
            })
            .map(|value| {
                value.parse::<usize>().map_err(|error| {
                    format!("qwen36_vision_diagnostic_block_invalid:{value}:{error}")
                })
            })
            .collect::<Result<BTreeSet<_>, _>>()?;
        if let Some(block_index) = diagnostic_blocks.iter().find(|block_index| {
            **block_index == 0 || **block_index >= QWEN36_VISION_TRANSFORMER_BLOCKS
        }) {
            return Err(format!(
                "qwen36_vision_diagnostic_block_out_of_range:{block_index}"
            ));
        }
        let diagnostic_async_blocks = std::env::var("LOKAI_QWEN36_VISION_DIAGNOSTIC_ASYNC_BLOCKS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|value| {
                let clean = value.trim();
                (!clean.is_empty()).then_some(clean)
            })
            .map(|value| {
                value.parse::<usize>().map_err(|error| {
                    format!("qwen36_vision_diagnostic_async_block_invalid:{value}:{error}")
                })
            })
            .collect::<Result<BTreeSet<_>, _>>()?;
        if let Some(block_index) = diagnostic_async_blocks.iter().find(|block_index| {
            **block_index == 0 || **block_index >= QWEN36_VISION_TRANSFORMER_BLOCKS
        }) {
            return Err(format!(
                "qwen36_vision_diagnostic_async_block_out_of_range:{block_index}"
            ));
        }
        let diagnostic_stage_block = std::env::var("LOKAI_QWEN36_VISION_DIAGNOSTIC_STAGE_BLOCK")
            .ok()
            .map(|value| {
                value.parse::<usize>().map_err(|error| {
                    format!("qwen36_vision_diagnostic_stage_block_invalid:{value}:{error}")
                })
            })
            .transpose()?;
        if diagnostic_stage_block.is_some_and(|block_index| {
            block_index == 0 || block_index >= QWEN36_VISION_TRANSFORMER_BLOCKS
        }) {
            return Err(format!(
                "qwen36_vision_diagnostic_stage_block_out_of_range:{}",
                diagnostic_stage_block.unwrap_or_default()
            ));
        }
        let diagnostic_async_stage_block =
            std::env::var("LOKAI_QWEN36_VISION_DIAGNOSTIC_ASYNC_STAGE_BLOCK")
                .ok()
                .map(|value| {
                    value.parse::<usize>().map_err(|error| {
                        format!(
                            "qwen36_vision_diagnostic_async_stage_block_invalid:{value}:{error}"
                        )
                    })
                })
                .transpose()?;
        if diagnostic_async_stage_block.is_some_and(|block_index| {
            block_index == 0 || block_index >= QWEN36_VISION_TRANSFORMER_BLOCKS
        }) {
            return Err(format!(
                "qwen36_vision_diagnostic_async_stage_block_out_of_range:{}",
                diagnostic_async_stage_block.unwrap_or_default()
            ));
        }
        let diagnostic_async_stage_all =
            std::env::var("LOKAI_QWEN36_VISION_DIAGNOSTIC_ASYNC_STAGE_ALL")
                .ok()
                .is_some_and(|value| {
                    matches!(
                        value.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                });
        let diagnostic_async_stage_sample_values =
            std::env::var("LOKAI_QWEN36_VISION_DIAGNOSTIC_ASYNC_STAGE_SAMPLE_VALUES")
                .ok()
                .map(|value| {
                    value.parse::<usize>().map_err(|error| {
                        format!(
                    "qwen36_vision_diagnostic_async_stage_sample_values_invalid:{value}:{error}"
                )
                    })
                })
                .transpose()?;
        if diagnostic_async_stage_sample_values == Some(0) {
            return Err("qwen36_vision_diagnostic_async_stage_sample_values_zero".into());
        }
        let diagnostic_async_stage_names =
            std::env::var("LOKAI_QWEN36_VISION_DIAGNOSTIC_ASYNC_STAGE_NAMES")
                .unwrap_or_default()
                .split(',')
                .filter_map(|value| {
                    let clean = value.trim();
                    (!clean.is_empty()).then(|| clean.to_string())
                })
                .collect::<BTreeSet<_>>();
        let valid_diagnostic_async_stage_names = [
            "norm1_weight",
            "norm1_bias",
            "input_before_source",
            "input",
            "norm1",
            "qkv_projection",
            "qkv_after_bias",
            "attention",
            "attention_bf16",
            "attention_projection",
            "after_attention",
            "norm2",
            "fc1",
            "activated",
            "fc2",
            "output",
        ];
        if let Some(stage) = diagnostic_async_stage_names
            .iter()
            .find(|stage| !valid_diagnostic_async_stage_names.contains(&stage.as_str()))
        {
            return Err(format!(
                "qwen36_vision_diagnostic_async_stage_name_invalid:{stage}"
            ));
        }
        let diagnostic_allocation_poison =
            std::env::var("LOKAI_QWEN36_VISION_DIAGNOSTIC_ALLOCATION_POISON")
                .ok()
                .map(|value| {
                    value.parse::<u8>().map_err(|error| {
                        format!(
                            "qwen36_vision_diagnostic_allocation_poison_invalid:{value}:{error}"
                        )
                    })
                })
                .transpose()?;
        let diagnostic_async_stage_blocks = if diagnostic_async_stage_all {
            (1..QWEN36_VISION_TRANSFORMER_BLOCKS).collect::<BTreeSet<_>>()
        } else {
            diagnostic_async_stage_block.into_iter().collect()
        };

        let tensor_map_bytes =
            fs::read(&tensor_map_path).map_err(|error| format!("tensor map read:{error}"))?;
        let tensor_map: Value = serde_json::from_slice(&tensor_map_bytes)
            .map_err(|error| format!("tensor map parse:{error}"))?;
        let plan = Qwen36VisionSourcePlan::bind_json(&tensor_map)?;
        let block0_plan = Qwen36VisionBlock0SourcePlan::bind_json(&tensor_map)?;
        let block0_tail_plan = Qwen36VisionBlock0TailSourcePlan::bind_json(&tensor_map)?;
        let transformer_plans = (1..QWEN36_VISION_TRANSFORMER_BLOCKS)
            .map(|block_index| {
                Qwen36VisionTransformerBlockSourcePlan::bind_json(&tensor_map, block_index)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let merger_plan = Qwen36VisionMergerSourcePlan::bind_for_language_width(&tensor_map, language_width)?;
        let identity_manifest_bytes = fs::read(&identity_manifest_path)
            .map_err(|error| format!("identity manifest read:{error}"))?;
        let identity_manifest: Value = serde_json::from_slice(&identity_manifest_bytes)
            .map_err(|error| format!("identity manifest parse:{error}"))?;
        validate_identity_manifest_contract(&identity_manifest)?;
        let identity_files = manifest_files(&identity_manifest)?;
        let all_bindings = plan
            .bindings()
            .into_iter()
            .chain(block0_plan.bindings())
            .chain(block0_tail_plan.bindings())
            .chain(transformer_plans.iter().flat_map(|plan| plan.bindings()))
            .chain(merger_plan.bindings())
            .collect::<Vec<_>>();
        let specs = all_bindings
            .iter()
            .map(|binding| {
                let source_artifact_sha256 = identity_files
                    .get(&binding.mlf_relative_path)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "qwen36_vision_identity_manifest_source_missing:{}",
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
        let catalog_open_started = Instant::now();
        let catalog = MlfSourceCatalog::open(&pack_root, identity_manifest_sha256, specs)
            .map_err(|error| format!("qwen36_vision_catalog_open:{error}"))?;
        let catalog_open_finished = Instant::now();
        let setup_to_catalog_open_us = catalog_open_started
            .duration_since(execute_started)
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let catalog_open_us = catalog_open_finished
            .duration_since(catalog_open_started)
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let island = qwen36_vision_source_island(&catalog, &plan, 1)?;
        let declared_source_bytes = island.declared_source_bytes;
        let mut pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: QWEN36_VISION_SOURCE_COUNT,
                maximum_stage_bytes: declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: QWEN36_VISION_SOURCE_COUNT,
                byte_balanced_readers: true,
                automatic_read_ahead: false,
            })
            .map_err(|error| format!("qwen36_vision_pipeline_open:{error}"))?;
        pipeline
            .admit_token(vec![island])
            .map_err(|error| format!("qwen36_vision_pipeline_admit:{error}"))?;
        pipeline
            .prime()
            .map_err(|error| format!("qwen36_vision_pipeline_prime:{error}"))?;
        let stage = pipeline
            .take_next()
            .map_err(|error| format!("qwen36_vision_pipeline_take:{error}"))?
            .ok_or_else(|| "qwen36_vision_pipeline_no_stage".to_string())?;
        let host_source_decode_started = Instant::now();
        let host_sources = decode_qwen36_vision_host_sources(&catalog, &plan, &stage)?;
        let host_source_decode_us = host_source_decode_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;

        let input_prepare_started = Instant::now();
        let input_bytes =
            fs::read(&input_path).map_err(|error| format!("qwen36_vision_input_read:{error}"))?;
        let expected_input_bytes = rows
            .checked_mul(QWEN36_VISION_PATCH_INPUT_SIZE)
            .and_then(|values| values.checked_mul(2))
            .ok_or_else(|| "qwen36_vision_input_size_overflow".to_string())?;
        if input_bytes.len() != expected_input_bytes {
            return Err(format!(
                "qwen36_vision_input_size:{}!={expected_input_bytes}",
                input_bytes.len()
            ));
        }
        let input_bf16 = input_bytes
            .chunks_exact(2)
            .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
            .collect::<Vec<_>>();
        let input_prepare_us = input_prepare_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;

        let stream = CudaSessionStream::create("qwen36_vision_patch_embedding_probe")?;
        let mut device_sources = CudaExactDeviceSourceStage::upload(
            stage,
            stream.pointer(),
            "qwen36_vision_patch_embedding_probe",
        )?;
        let bound = bind_qwen36_vision_device_sources(&catalog, &plan, &device_sources)?;
        device_sources
            .recycle_source_after_upload(&mut pipeline, "qwen36_vision_patch_embedding_probe")?;

        let cuda = CudaRuntime::load()?;
        let (compute_major, compute_minor) = cuda.compute_capability()?;
        let tensor_ops_session_create_started = Instant::now();
        let catalog_to_tensor_ops_create_us = tensor_ops_session_create_started
            .duration_since(catalog_open_finished)
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let tensor_ops_component = Box::leak(Box::new(
            load_tensor_ops_component(&tensor_ops_component_path, &tensor_ops_component_sha256)
                .map_err(|error| format!("qwen36_vision_tensor_ops_component_load:{error}"))?,
        ));
        let tensor_ops_inspection = tensor_ops_component.inspection().clone();
        let mut tensor_ops_session = unsafe {
            tensor_ops_component.create_session(&TensorOpsSessionCreateV1::new(
                stream.address(),
                compute_major,
                compute_minor,
            ))
        }
        .map_err(|error| format!("qwen36_vision_tensor_ops_component_session:{error}"))?;
        let tensor_ops_session_create_us = tensor_ops_session_create_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let input_device = cuda.upload_bf16(&input_bf16)?;
        let output_values = rows
            .checked_mul(QWEN36_VISION_HIDDEN_SIZE)
            .ok_or_else(|| "qwen36_vision_output_values_overflow".to_string())?;
        let output_device = cuda.allocate(
            output_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_output_allocation_overflow".to_string())?,
        )?;
        let projection_session_create_started = Instant::now();
        let component = Box::leak(Box::new(
            load_bf16_projection_session_component(&component_path, &component_sha256)
                .map_err(|error| format!("qwen36_vision_component_load:{error}"))?,
        ));
        let inspection = component.inspection().clone();
        let mut session = unsafe {
            component.create_session(&Bf16ProjectionSessionCreateV1::new(stream.address()))
        }
        .map_err(|error| format!("qwen36_vision_component_session:{error}"))?;
        let projection_session_create_us = projection_session_create_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let request = Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: input_device.address(),
            weight_bf16_device_address: bound.patch_weight_device_address,
            output_f32_device_address: output_device.address(),
            rows: rows as u64,
            input_size: QWEN36_VISION_PATCH_INPUT_SIZE as u64,
            output_size: QWEN36_VISION_HIDDEN_SIZE as u64,
            reserved: [0; 8],
        };
        let projection_started = Instant::now();
        let projection = unsafe { session.execute(&request) }
            .map_err(|error| format!("qwen36_vision_component_execute:{error}"))?;
        device_sources.record_consumed(stream.pointer(), "qwen36_vision_patch_embedding_probe")?;
        stream.synchronize("qwen36_vision_patch_embedding_probe_drain")?;
        let projection_wall_us = projection_started.elapsed().as_micros() as u64;
        let patch_host_materialize_started = Instant::now();
        let mut output = cuda.download_f32(&output_device, output_values)?;
        add_bias_and_position(
            &mut output,
            &host_sources.patch_bias,
            &host_sources.position_weight,
            grid_t,
            grid_h,
            grid_w,
            merge_size,
        )?;

        let (rotary_cos, rotary_sin) = vision_rotary(grid_t, grid_h, grid_w, merge_size)?;

        let output_bytes = f32_le_bytes(&output);
        let rotary_cos_bytes = f32_le_bytes(&rotary_cos);
        let rotary_sin_bytes = f32_le_bytes(&rotary_sin);
        let rotary_cos_path = output_path.with_extension("rotary_cos.f32");
        let rotary_sin_path = output_path.with_extension("rotary_sin.f32");
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("qwen36_vision_output_parent:{error}"))?;
        }
        fs::write(&output_path, &output_bytes)
            .map_err(|error| format!("qwen36_vision_output_write:{error}"))?;
        fs::write(&rotary_cos_path, &rotary_cos_bytes)
            .map_err(|error| format!("qwen36_vision_rotary_cos_write:{error}"))?;
        fs::write(&rotary_sin_path, &rotary_sin_bytes)
            .map_err(|error| format!("qwen36_vision_rotary_sin_write:{error}"))?;
        let patch_host_materialize_finished = Instant::now();
        let patch_host_materialize_us = patch_host_materialize_finished
            .duration_since(patch_host_materialize_started)
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let device_receipt =
            device_sources.retire(&mut pipeline, "qwen36_vision_patch_embedding_probe")?;
        let pipeline_receipt = pipeline.receipt().clone();

        let block0_island = qwen36_vision_block0_source_island(&catalog, &block0_plan, 2)?;
        let block0_declared_source_bytes = block0_island.declared_source_bytes;
        let mut block0_pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: QWEN36_VISION_BLOCK0_SOURCE_COUNT,
                maximum_stage_bytes: block0_declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: QWEN36_VISION_BLOCK0_SOURCE_COUNT,
                byte_balanced_readers: true,
                automatic_read_ahead: false,
            })
            .map_err(|error| format!("qwen36_vision_block0_pipeline_open:{error}"))?;
        block0_pipeline
            .admit_token(vec![block0_island])
            .map_err(|error| format!("qwen36_vision_block0_pipeline_admit:{error}"))?;
        block0_pipeline
            .prime()
            .map_err(|error| format!("qwen36_vision_block0_pipeline_prime:{error}"))?;
        let block0_stage = block0_pipeline
            .take_next()
            .map_err(|error| format!("qwen36_vision_block0_pipeline_take:{error}"))?
            .ok_or_else(|| "qwen36_vision_block0_pipeline_no_stage".to_string())?;
        let mut block0_device = CudaExactDeviceSourceStage::upload(
            block0_stage,
            stream.pointer(),
            "qwen36_vision_block0_qkv_probe",
        )?;
        let block0_bound =
            bind_qwen36_vision_block0_device_sources(&catalog, &block0_plan, &block0_device)?;
        block0_device
            .recycle_source_after_upload(&mut block0_pipeline, "qwen36_vision_block0_qkv_probe")?;
        let block_input_device = cuda.upload_f32(&output)?;
        let normalized_device = cuda.allocate(
            output_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_block0_norm_bytes_overflow".to_string())?,
        )?;
        let norm1_tensor_op = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16,
                block_threads: QWEN36_VISION_NORM_BLOCK_THREADS,
                input0_device_address: block_input_device.address(),
                input1_device_address: block0_bound.norm1_weight_device_address,
                input2_device_address: block0_bound.norm1_bias_device_address,
                output_device_address: normalized_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 1.0e-6,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_norm1_execute:{error}"))?;
        let qkv_values = rows
            .checked_mul(QWEN36_VISION_QKV_SIZE)
            .ok_or_else(|| "qwen36_vision_block0_qkv_values_overflow".to_string())?;
        let qkv_device = cuda.allocate(
            qkv_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block0_qkv_bytes_overflow".to_string())?,
        )?;
        let qkv_request = Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: normalized_device.address(),
            weight_bf16_device_address: block0_bound.qkv_weight_device_address,
            output_f32_device_address: qkv_device.address(),
            rows: rows as u64,
            input_size: QWEN36_VISION_HIDDEN_SIZE as u64,
            output_size: QWEN36_VISION_QKV_SIZE as u64,
            reserved: [0; 8],
        };
        let qkv_started = Instant::now();
        let qkv_projection = unsafe { session.execute(&qkv_request) }
            .map_err(|error| format!("qwen36_vision_block0_qkv_execute:{error}"))?;
        let qkv_bias_tensor_op = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_ADD_F32,
                block_threads: 256,
                input0_device_address: qkv_device.address(),
                input1_device_address: block0_bound.qkv_bias_device_address,
                input2_device_address: 0,
                output_device_address: qkv_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_QKV_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_qkv_bias_execute:{error}"))?;
        block0_device.record_consumed(stream.pointer(), "qwen36_vision_block0_qkv_probe")?;
        stream.synchronize("qwen36_vision_block0_qkv_drain")?;
        let qkv_wall_us = qkv_started.elapsed().as_micros() as u64;
        let qkv = cuda.download_f32(&qkv_device, qkv_values)?;
        let qkv_bytes = f32_le_bytes(&qkv);
        let qkv_path = output_path.with_extension("block0_qkv.f32");
        fs::write(&qkv_path, &qkv_bytes)
            .map_err(|error| format!("qwen36_vision_block0_qkv_write:{error}"))?;

        let rotary_cos_device = cuda.upload_f32(&rotary_cos)?;
        let rotary_sin_device = cuda.upload_f32(&rotary_sin)?;
        let sequence_offsets_device = cuda.upload_i32(&[0, rows as i32])?;
        let attention_values = rows
            .checked_mul(QWEN36_VISION_HIDDEN_SIZE)
            .ok_or_else(|| "qwen36_vision_block0_attention_values_overflow".to_string())?;
        let attention_device = cuda.allocate(
            attention_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block0_attention_bytes_overflow".to_string())?,
        )?;
        let attention_session_create_started = Instant::now();
        let patch_to_attention_create_us = attention_session_create_started
            .duration_since(patch_host_materialize_finished)
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let attention_component = Box::leak(Box::new(
            load_noncausal_attention_component(
                &attention_component_path,
                &attention_component_sha256,
            )
            .map_err(|error| format!("qwen36_vision_attention_component_load:{error}"))?,
        ));
        let attention_inspection = attention_component.inspection().clone();
        let mut attention_session = unsafe {
            attention_component.create_session(&NoncausalAttentionSessionCreateV1::new(
                stream.address(),
                compute_major,
                compute_minor,
            ))
        }
        .map_err(|error| format!("qwen36_vision_attention_component_session:{error}"))?;
        let attention_session_create_us = attention_session_create_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let attention_request = NoncausalAttentionExecuteV1 {
            abi_version: NONCAUSAL_ATTENTION_ABI_V1,
            struct_size: size_of::<NoncausalAttentionExecuteV1>() as u32,
            packed_qkv_f32_device_address: qkv_device.address(),
            rotary_cos_f32_device_address: rotary_cos_device.address(),
            rotary_sin_f32_device_address: rotary_sin_device.address(),
            sequence_offsets_i32_device_address: sequence_offsets_device.address(),
            output_f32_device_address: attention_device.address(),
            rows: rows as u64,
            sequence_count: 1,
            head_count: 16,
            head_dim: 72,
            scale: (72.0f32).sqrt().recip(),
            block_threads: 256,
            reserved: [0; 8],
        };
        let attention_started = Instant::now();
        let attention = unsafe { attention_session.execute(&attention_request) }
            .map_err(|error| format!("qwen36_vision_block0_attention_execute:{error}"))?;
        stream.synchronize("qwen36_vision_block0_attention_drain")?;
        let attention_wall_us = attention_started.elapsed().as_micros() as u64;
        let attention_output = cuda.download_f32(&attention_device, attention_values)?;
        let attention_bytes = f32_le_bytes(&attention_output);
        let attention_path = output_path.with_extension("block0_attention.f32");
        fs::write(&attention_path, &attention_bytes)
            .map_err(|error| format!("qwen36_vision_block0_attention_write:{error}"))?;
        let block0_device_receipt =
            block0_device.retire(&mut block0_pipeline, "qwen36_vision_block0_qkv_probe")?;
        let block0_pipeline_receipt = block0_pipeline.receipt().clone();

        let tail_island = qwen36_vision_block0_tail_source_island(&catalog, &block0_tail_plan, 3)?;
        let tail_declared_source_bytes = tail_island.declared_source_bytes;
        let mut tail_pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: QWEN36_VISION_BLOCK0_TAIL_SOURCE_COUNT,
                maximum_stage_bytes: tail_declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: QWEN36_VISION_BLOCK0_TAIL_SOURCE_COUNT,
                byte_balanced_readers: true,
                automatic_read_ahead: false,
            })
            .map_err(|error| format!("qwen36_vision_block0_tail_pipeline_open:{error}"))?;
        tail_pipeline
            .admit_token(vec![tail_island])
            .map_err(|error| format!("qwen36_vision_block0_tail_pipeline_admit:{error}"))?;
        tail_pipeline
            .prime()
            .map_err(|error| format!("qwen36_vision_block0_tail_pipeline_prime:{error}"))?;
        let tail_stage = tail_pipeline
            .take_next()
            .map_err(|error| format!("qwen36_vision_block0_tail_pipeline_take:{error}"))?
            .ok_or_else(|| "qwen36_vision_block0_tail_pipeline_no_stage".to_string())?;
        let mut tail_device = CudaExactDeviceSourceStage::upload(
            tail_stage,
            stream.pointer(),
            "qwen36_vision_block0_tail_probe",
        )?;
        let tail_bound = bind_qwen36_vision_block0_tail_device_sources(
            &catalog,
            &block0_tail_plan,
            &tail_device,
        )?;
        tail_device
            .recycle_source_after_upload(&mut tail_pipeline, "qwen36_vision_block0_tail_probe")?;

        let attention_input_device = cuda.allocate(
            attention_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_block0_attention_bf16_bytes_overflow".to_string())?,
        )?;
        let attention_convert_tensor_op = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_F32_TO_BF16,
                block_threads: 256,
                input0_device_address: attention_device.address(),
                input1_device_address: 0,
                input2_device_address: 0,
                output_device_address: attention_input_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_attention_convert:{error}"))?;
        let attention_projection_device = cuda.allocate(
            attention_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block0_proj_bytes_overflow".to_string())?,
        )?;
        let attention_projection = unsafe {
            session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: attention_input_device.address(),
                weight_bf16_device_address: tail_bound.proj_weight_device_address,
                output_f32_device_address: attention_projection_device.address(),
                rows: rows as u64,
                input_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                output_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_proj_execute:{error}"))?;
        let after_attention_device = cuda.allocate(
            attention_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block0_residual_bytes_overflow".to_string())?,
        )?;
        let attention_residual_tensor_op = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_RESIDUAL_F32,
                block_threads: 256,
                input0_device_address: attention_projection_device.address(),
                input1_device_address: block_input_device.address(),
                input2_device_address: tail_bound.proj_bias_device_address,
                output_device_address: after_attention_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_attention_residual:{error}"))?;

        let norm2_device = cuda.allocate(
            attention_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_block0_norm2_bytes_overflow".to_string())?,
        )?;
        let norm2_tensor_op = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16,
                block_threads: QWEN36_VISION_NORM_BLOCK_THREADS,
                input0_device_address: after_attention_device.address(),
                input1_device_address: tail_bound.norm2_weight_device_address,
                input2_device_address: tail_bound.norm2_bias_device_address,
                output_device_address: norm2_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 1.0e-6,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_norm2:{error}"))?;
        let fc1_values = rows
            .checked_mul(QWEN36_VISION_INTERMEDIATE_SIZE)
            .ok_or_else(|| "qwen36_vision_block0_fc1_values_overflow".to_string())?;
        let fc1_device = cuda.allocate(
            fc1_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block0_fc1_bytes_overflow".to_string())?,
        )?;
        let fc1_projection = unsafe {
            session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: norm2_device.address(),
                weight_bf16_device_address: tail_bound.fc1_weight_device_address,
                output_f32_device_address: fc1_device.address(),
                rows: rows as u64,
                input_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                output_size: QWEN36_VISION_INTERMEDIATE_SIZE as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_fc1_execute:{error}"))?;
        let activated_device = cuda.allocate(
            fc1_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_block0_gelu_bytes_overflow".to_string())?,
        )?;
        let gelu_tensor_op = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_GELU_F32_TO_BF16,
                block_threads: 256,
                input0_device_address: fc1_device.address(),
                input1_device_address: tail_bound.fc1_bias_device_address,
                input2_device_address: 0,
                output_device_address: activated_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_INTERMEDIATE_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_gelu:{error}"))?;
        let fc2_device = cuda.allocate(
            attention_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block0_fc2_bytes_overflow".to_string())?,
        )?;
        let fc2_projection = unsafe {
            session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: activated_device.address(),
                weight_bf16_device_address: tail_bound.fc2_weight_device_address,
                output_f32_device_address: fc2_device.address(),
                rows: rows as u64,
                input_size: QWEN36_VISION_INTERMEDIATE_SIZE as u64,
                output_size: QWEN36_VISION_HIDDEN_SIZE as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_fc2_execute:{error}"))?;
        let block0_output_device = cuda.allocate(
            attention_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_block0_output_bytes_overflow".to_string())?,
        )?;
        let output_residual_tensor_op = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_RESIDUAL_F32,
                block_threads: 256,
                input0_device_address: fc2_device.address(),
                input1_device_address: after_attention_device.address(),
                input2_device_address: tail_bound.fc2_bias_device_address,
                output_device_address: block0_output_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_block0_output_residual:{error}"))?;
        tail_device.record_consumed(stream.pointer(), "qwen36_vision_block0_tail_probe")?;
        stream.synchronize("qwen36_vision_block0_fc2_drain")?;
        let block0_output = cuda.download_f32(&block0_output_device, attention_values)?;
        let block0_output_bytes = f32_le_bytes(&block0_output);
        let block0_output_path = output_path.with_extension("block0_output.f32");
        fs::write(&block0_output_path, &block0_output_bytes)
            .map_err(|error| format!("qwen36_vision_block0_output_write:{error}"))?;
        let tail_device_receipt =
            tail_device.retire(&mut tail_pipeline, "qwen36_vision_block0_tail_probe")?;
        let tail_pipeline_receipt = tail_pipeline.receipt().clone();
        let mut encoder_device = block0_output_device;
        let mut transformer_block_receipts = Vec::with_capacity(transformer_plans.len());
        let mut diagnostic_block_outputs = Vec::with_capacity(diagnostic_blocks.len());
        let diagnostic_async_snapshot_bytes = attention_values
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| "qwen36_vision_async_snapshot_bytes_overflow".to_string())?;
        let diagnostic_async_snapshots = diagnostic_async_blocks
            .iter()
            .map(|block_index| {
                cuda.allocate(diagnostic_async_snapshot_bytes)
                    .map(|snapshot| (*block_index, snapshot))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let diagnostic_async_stage_qkv_values = rows
            .checked_mul(QWEN36_VISION_QKV_SIZE)
            .ok_or_else(|| "qwen36_vision_async_stage_qkv_values_overflow".to_string())?;
        let diagnostic_async_stage_fc1_values =
            rows.checked_mul(QWEN36_VISION_INTERMEDIATE_SIZE)
                .ok_or_else(|| "qwen36_vision_async_stage_fc1_values_overflow".to_string())?;
        let mut pending_diagnostic_async_stage_snapshots = diagnostic_async_stage_blocks
            .iter()
            .map(|block_index| {
                prepare_async_stage_snapshots(
                    &cuda,
                    true,
                    *block_index,
                    attention_values,
                    diagnostic_async_stage_qkv_values,
                    diagnostic_async_stage_fc1_values,
                    diagnostic_async_stage_sample_values,
                    &diagnostic_async_stage_names,
                )
                .map(|snapshots| (*block_index, snapshots))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        let transformer_started = Instant::now();
        let attention_create_to_transformer_us = transformer_started
            .duration_since(attention_session_create_started)
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let mut diagnostic_async_stage_snapshots = Vec::new();
        for plan in &transformer_plans {
            let block_async_stage_snapshots = pending_diagnostic_async_stage_snapshots
                .remove(&plan.block_index)
                .unwrap_or_default();
            let (next_device, receipt, mut block_async_stage_snapshots) =
                execute_vision_transformer_block(
                    &catalog,
                    plan,
                    &stream,
                    &cuda,
                    &mut session,
                    &mut attention_session,
                    &mut tensor_ops_session,
                    &rotary_cos_device,
                    &rotary_sin_device,
                    &sequence_offsets_device,
                    &encoder_device,
                    rows,
                    diagnostic_stage_block == Some(plan.block_index),
                    block_async_stage_snapshots,
                    diagnostic_allocation_poison,
                )?;
            diagnostic_async_stage_snapshots.append(&mut block_async_stage_snapshots);
            if diagnostic_blocks.contains(&plan.block_index) {
                let values = cuda.download_f32(&next_device, attention_values)?;
                let bytes = f32_le_bytes(&values);
                let path =
                    output_path.with_extension(format!("block{}_output.f32", plan.block_index));
                fs::write(&path, &bytes).map_err(|error| {
                    format!(
                        "qwen36_vision_diagnostic_block_write:{}:{error}",
                        plan.block_index
                    )
                })?;
                diagnostic_block_outputs.push(json!({
                    "block_index": plan.block_index,
                    "path": path,
                    "sha256": hex_digest(&Sha256::digest(&bytes).into()),
                    "all_finite": values.iter().all(|value| value.is_finite()),
                }));
            }
            if diagnostic_async_blocks.contains(&plan.block_index) {
                let snapshot = diagnostic_async_snapshots
                    .get(&plan.block_index)
                    .ok_or_else(|| {
                        format!("qwen36_vision_async_snapshot_missing:{}", plan.block_index)
                    })?;
                cuda.copy_device_async(
                    snapshot,
                    &next_device,
                    diagnostic_async_snapshot_bytes,
                    stream.pointer(),
                )?;
            }
            encoder_device = next_device;
            transformer_block_receipts.push(receipt);
        }
        let transformer_finished = Instant::now();
        let transformer_envelope_us = transformer_finished
            .duration_since(transformer_started)
            .as_micros()
            .min(u64::MAX as u128) as u64;
        if !diagnostic_async_snapshots.is_empty() || !diagnostic_async_stage_snapshots.is_empty() {
            stream.synchronize("qwen36_vision_async_snapshot_drain")?;
        }
        let mut diagnostic_async_block_outputs =
            Vec::with_capacity(diagnostic_async_snapshots.len());
        for (block_index, snapshot) in &diagnostic_async_snapshots {
            let values = cuda.download_f32(snapshot, attention_values)?;
            let bytes = f32_le_bytes(&values);
            diagnostic_async_block_outputs.push(json!({
                "block_index": block_index,
                "sha256": hex_digest(&Sha256::digest(&bytes).into()),
                "all_finite": values.iter().all(|value| value.is_finite()),
                "capture": "preallocated_same_stream_d2d_then_post_encoder_d2h",
            }));
        }
        let mut diagnostic_async_stage_outputs =
            BTreeMap::<usize, BTreeMap<&'static str, Value>>::new();
        for snapshot in &diagnostic_async_stage_snapshots {
            let value = match snapshot.dtype {
                DiagnosticSnapshotDtype::F32 => {
                    diagnostic_f32_device(&cuda, &snapshot.buffer, snapshot.values)?
                }
                DiagnosticSnapshotDtype::Bf16Bits => {
                    diagnostic_u16_device(&cuda, &snapshot.buffer, snapshot.values)?
                }
            };
            diagnostic_async_stage_outputs
                .entry(snapshot.block_index)
                .or_default()
                .insert(snapshot.stage, value);
        }
        let encoder_materialize_started = Instant::now();
        let encoder_output = cuda.download_f32(&encoder_device, attention_values)?;
        let encoder_output_bytes = f32_le_bytes(&encoder_output);
        let encoder_output_path = output_path.with_extension("vision_encoder.f32");
        fs::write(&encoder_output_path, &encoder_output_bytes)
            .map_err(|error| format!("qwen36_vision_encoder_output_write:{error}"))?;
        let encoder_materialize_us = encoder_materialize_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        if rows % QWEN36_VISION_MERGE_UNIT != 0 {
            return Err(format!(
                "qwen36_vision_merger_rows_not_aligned:{rows}%{QWEN36_VISION_MERGE_UNIT}"
            ));
        }
        let merged_rows = rows / QWEN36_VISION_MERGE_UNIT;
        let merger_started = Instant::now();
        let merger_island = qwen36_vision_merger_source_island(&catalog, &merger_plan, 200)?;
        let merger_declared_source_bytes = merger_island.declared_source_bytes;
        let mut merger_pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: QWEN36_VISION_MERGER_SOURCE_COUNT,
                maximum_stage_bytes: merger_declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: QWEN36_VISION_MERGER_SOURCE_COUNT,
                byte_balanced_readers: true,
                automatic_read_ahead: false,
            })
            .map_err(|error| format!("qwen36_vision_merger_pipeline_open:{error}"))?;
        merger_pipeline
            .admit_token(vec![merger_island])
            .map_err(|error| format!("qwen36_vision_merger_pipeline_admit:{error}"))?;
        merger_pipeline
            .prime()
            .map_err(|error| format!("qwen36_vision_merger_pipeline_prime:{error}"))?;
        let merger_stage = merger_pipeline
            .take_next()
            .map_err(|error| format!("qwen36_vision_merger_pipeline_take:{error}"))?
            .ok_or_else(|| "qwen36_vision_merger_pipeline_no_stage".to_string())?;
        let mut merger_device_sources = CudaExactDeviceSourceStage::upload(
            merger_stage,
            stream.pointer(),
            "qwen36_vision_merger",
        )?;
        let merger_bound = bind_qwen36_vision_merger_device_sources(
            &catalog,
            &merger_plan,
            &merger_device_sources,
        )?;
        merger_device_sources
            .recycle_source_after_upload(&mut merger_pipeline, "qwen36_vision_merger")?;

        let merger_norm_device = cuda.allocate(
            attention_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_merger_norm_bytes_overflow".to_string())?,
        )?;
        let merger_norm = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16,
                block_threads: QWEN36_VISION_NORM_BLOCK_THREADS,
                input0_device_address: encoder_device.address(),
                input1_device_address: merger_bound.norm_weight_device_address,
                input2_device_address: merger_bound.norm_bias_device_address,
                output_device_address: merger_norm_device.address(),
                rows: rows as u64,
                cols: QWEN36_VISION_HIDDEN_SIZE as u64,
                eps: 1.0e-6,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_merger_norm:{error}"))?;
        let merger_fc1_values = merged_rows
            .checked_mul(QWEN36_VISION_MERGER_HIDDEN_SIZE)
            .ok_or_else(|| "qwen36_vision_merger_fc1_values_overflow".to_string())?;
        let merger_fc1_device = cuda.allocate(
            merger_fc1_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_merger_fc1_bytes_overflow".to_string())?,
        )?;
        let merger_fc1 = unsafe {
            session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: merger_norm_device.address(),
                weight_bf16_device_address: merger_bound.fc1_weight_device_address,
                output_f32_device_address: merger_fc1_device.address(),
                rows: merged_rows as u64,
                input_size: QWEN36_VISION_MERGER_HIDDEN_SIZE as u64,
                output_size: QWEN36_VISION_MERGER_HIDDEN_SIZE as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_merger_fc1:{error}"))?;
        let merger_activated_device = cuda.allocate(
            merger_fc1_values
                .checked_mul(size_of::<u16>())
                .ok_or_else(|| "qwen36_vision_merger_activation_bytes_overflow".to_string())?,
        )?;
        let merger_gelu = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_GELU_F32_TO_BF16,
                block_threads: 256,
                input0_device_address: merger_fc1_device.address(),
                input1_device_address: merger_bound.fc1_bias_device_address,
                input2_device_address: 0,
                output_device_address: merger_activated_device.address(),
                rows: merged_rows as u64,
                cols: QWEN36_VISION_MERGER_HIDDEN_SIZE as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_merger_gelu:{error}"))?;
        let merger_output_values = merged_rows
            .checked_mul(language_width)
            .ok_or_else(|| "qwen36_vision_merger_output_values_overflow".to_string())?;
        let merger_fc2_device = cuda.allocate(
            merger_output_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_merger_fc2_bytes_overflow".to_string())?,
        )?;
        let merger_fc2 = unsafe {
            session.execute(&Bf16ProjectionSessionExecuteV1 {
                abi_version: BF16_PROJECTION_SESSION_ABI_V1,
                struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
                input_bf16_device_address: merger_activated_device.address(),
                weight_bf16_device_address: merger_bound.fc2_weight_device_address,
                output_f32_device_address: merger_fc2_device.address(),
                rows: merged_rows as u64,
                input_size: QWEN36_VISION_MERGER_HIDDEN_SIZE as u64,
                output_size: language_width as u64,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_merger_fc2:{error}"))?;
        let merger_output_device = cuda.allocate(
            merger_output_values
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "qwen36_vision_merger_output_bytes_overflow".to_string())?,
        )?;
        let merger_bias = unsafe {
            tensor_ops_session.execute(&TensorOpsExecuteV1 {
                abi_version: TENSOR_OPS_ABI_V1,
                struct_size: size_of::<TensorOpsExecuteV1>() as u32,
                operation: TENSOR_OP_BIAS_ADD_F32,
                block_threads: 256,
                input0_device_address: merger_fc2_device.address(),
                input1_device_address: merger_bound.fc2_bias_device_address,
                input2_device_address: 0,
                output_device_address: merger_output_device.address(),
                rows: merged_rows as u64,
                cols: language_width as u64,
                eps: 0.0,
                reserved_u32: 0,
                reserved: [0; 8],
            })
        }
        .map_err(|error| format!("qwen36_vision_merger_bias:{error}"))?;
        merger_device_sources.record_consumed(stream.pointer(), "qwen36_vision_merger")?;
        stream.synchronize("qwen36_vision_merger_drain")?;
        let merger_wall_us = merger_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let merger_output_materialize_started = Instant::now();
        let merger_output = cuda.download_f32(&merger_output_device, merger_output_values)?;
        let merger_output_bytes = f32_le_bytes(&merger_output);
        let merger_output_path = output_path.with_extension("vision_merger.f32");
        fs::write(&merger_output_path, &merger_output_bytes)
            .map_err(|error| format!("qwen36_vision_merger_output_write:{error}"))?;
        let merger_output_materialize_us = merger_output_materialize_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let merger_device_receipt =
            merger_device_sources.retire(&mut merger_pipeline, "qwen36_vision_merger")?;
        let merger_pipeline_receipt = merger_pipeline.receipt().clone();
        let multimodal_dispatch_started = Instant::now();
        let multimodal_text_receipt =
            if let Some((runtime_payload, prompt_request)) = multimodal_text_canary.as_ref() {
                let grid = Qwen36ImageGrid {
                    temporal: grid_t,
                    height: grid_h,
                    width: grid_w,
                };
                if let Some(owner) = text_owner.take() {
                    let (receipt, owner) = execute_multimodal_text_canary_with_owner(
                        runtime_payload,
                        prompt_request,
                        grid,
                        merger_output_device.address(),
                        owner,
                    )?;
                    text_owner = Some(owner);
                    Some(receipt)
                } else {
                    Some(execute_multimodal_text_canary(
                        runtime_payload,
                        prompt_request,
                        grid,
                        merger_output_device.address(),
                    )?)
                }
            } else {
                None
            };
        let multimodal_dispatch_us = multimodal_dispatch_started
            .elapsed()
            .as_micros()
            .min(u64::MAX as u128) as u64;
        let multimodal_prompt_passed = multimodal_text_receipt
            .as_ref()
            .is_some_and(|receipt| receipt.get("passed").and_then(Value::as_bool) == Some(true));
        let multimodal_decode_steps = multimodal_text_receipt
            .as_ref()
            .and_then(|receipt| receipt.get("generated_token_ids"))
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        let multimodal_completion_accepted = multimodal_text_receipt
            .as_ref()
            .and_then(|receipt| receipt.get("completion_accepted"))
            .and_then(Value::as_bool)
            == Some(true);
        let blocked = if multimodal_prompt_passed {
            if multimodal_completion_accepted {
                vec!["reference_text_logit_parity", "route_promotion"]
            } else if multimodal_decode_steps >= 2 {
                vec!["semantic_image_grounded_answer", "route_promotion"]
            } else {
                vec!["image_grounded_decode", "route_promotion"]
            }
        } else {
            vec![
                "image_placeholder_embedding_injection",
                "multimodal_rope",
                "image_grounded_decode",
                "route_promotion",
            ]
        };
        let transformer_source_bytes = transformer_block_receipts
            .iter()
            .filter_map(|receipt| receipt.get("declared_source_bytes").and_then(Value::as_u64))
            .sum::<u64>();
        let ok = projection.launch_count == 1
            && projection.completion_deferred_to_caller == 1
            && bound.exact_source_count == QWEN36_VISION_SOURCE_COUNT
            && pipeline_receipt.source_reads == QWEN36_VISION_SOURCE_COUNT as u64
            && pipeline_receipt.source_bytes_read == declared_source_bytes
            && pipeline_receipt.live_stages == 0
            && output.iter().all(|value| value.is_finite())
            && rotary_cos.iter().all(|value| value.is_finite())
            && rotary_sin.iter().all(|value| value.is_finite())
            && qkv_projection.launch_count == 1
            && qkv_projection.execution_ordinal == 2
            && norm1_tensor_op.execution_ordinal == 1
            && qkv_bias_tensor_op.execution_ordinal == 2
            && block0_bound.exact_source_count == QWEN36_VISION_BLOCK0_SOURCE_COUNT
            && block0_pipeline_receipt.source_reads == QWEN36_VISION_BLOCK0_SOURCE_COUNT as u64
            && block0_pipeline_receipt.source_bytes_read == block0_declared_source_bytes
            && block0_pipeline_receipt.live_stages == 0
            && qkv.iter().all(|value| value.is_finite())
            && attention.launch_count == 1
            && attention.execution_ordinal == 1
            && attention.completion_deferred_to_caller == 1
            && attention_output.iter().all(|value| value.is_finite())
            && tail_bound.exact_source_count == QWEN36_VISION_BLOCK0_TAIL_SOURCE_COUNT
            && tail_pipeline_receipt.source_reads == QWEN36_VISION_BLOCK0_TAIL_SOURCE_COUNT as u64
            && tail_pipeline_receipt.source_bytes_read == tail_declared_source_bytes
            && tail_pipeline_receipt.live_stages == 0
            && attention_projection.execution_ordinal == 3
            && fc1_projection.execution_ordinal == 4
            && fc2_projection.execution_ordinal == 5
            && attention_convert_tensor_op.execution_ordinal == 3
            && attention_residual_tensor_op.execution_ordinal == 4
            && norm2_tensor_op.execution_ordinal == 5
            && gelu_tensor_op.execution_ordinal == 6
            && output_residual_tensor_op.execution_ordinal == 7
            && block0_output.iter().all(|value| value.is_finite())
            && transformer_block_receipts.len() == QWEN36_VISION_TRANSFORMER_BLOCKS - 1
            && encoder_output.iter().all(|value| value.is_finite())
            && merger_bound.exact_source_count == QWEN36_VISION_MERGER_SOURCE_COUNT
            && merger_pipeline_receipt.source_reads == QWEN36_VISION_MERGER_SOURCE_COUNT as u64
            && merger_pipeline_receipt.source_bytes_read == merger_declared_source_bytes
            && merger_pipeline_receipt.live_stages == 0
            && merger_output.iter().all(|value| value.is_finite())
            && multimodal_text_receipt
                .as_ref()
                .is_none_or(|receipt| receipt.get("passed").and_then(Value::as_bool) == Some(true));
        let transformer_block_wall_us = transformer_block_receipts
            .iter()
            .filter_map(|receipt| {
                receipt
                    .get("wall_us_including_source_and_drain")
                    .and_then(Value::as_u64)
            })
            .sum::<u64>();
        let execute_to_receipt_us =
            execute_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let receipt = json!({
            "schema_version": "lokai.qwen36.vision_patch_embedding_component_probe.v1",
            "ok": ok,
            "scope": if multimodal_completion_accepted {
                "real_mlf_complete_vision_transformer_merger_and_multimodal_semantic_completion"
            } else if multimodal_prompt_passed && multimodal_decode_steps >= 2 {
                "real_mlf_complete_vision_transformer_merger_and_multimodal_cached_decode"
            } else if multimodal_prompt_passed {
                "real_mlf_complete_vision_transformer_merger_and_multimodal_first_token"
            } else {
                "real_mlf_patch_embedding_position_rotary_and_complete_vision_transformer"
            },
            "promotion_allowed": false,
            "speed_claim": false,
            "shape": {
                "rows": rows,
                "input_size": QWEN36_VISION_PATCH_INPUT_SIZE,
                "output_size": QWEN36_VISION_HIDDEN_SIZE,
                "grid_thw": [grid_t, grid_h, grid_w],
                "merge_size": merge_size,
            },
            "source": {
                "tensor_map_path": tensor_map_path,
                "tensor_map_sha256": hex_digest(&Sha256::digest(&tensor_map_bytes).into()),
                "pack_root": pack_root,
                "identity_manifest_path": identity_manifest_path,
                "identity_manifest_sha256": hex_digest(&identity_manifest_sha256),
                "source_plan_sha256": hex_digest(&plan.fingerprint_sha256),
                "patch_weight_identity_sha256": hex_digest(&bound.patch_weight_identity_sha256),
                "declared_source_bytes": declared_source_bytes,
            },
            "component": {
                "module_id": inspection.module_id,
                "module_path": inspection.artifact_path,
                "module_sha256": inspection.artifact_sha256,
                "capability_flags": inspection.capability_flags,
                "launch_count": projection.launch_count,
                "execution_ordinal": projection.execution_ordinal,
                "elapsed_us": projection.elapsed_us,
                "wall_us_including_drain": projection_wall_us,
                "completion_deferred_to_caller": projection.completion_deferred_to_caller == 1,
            },
            "output": {
                "path": output_path,
                "bytes": output_bytes.len(),
                "sha256": hex_digest(&Sha256::digest(&output_bytes).into()),
                "all_finite": output.iter().all(|value| value.is_finite()),
            },
            "vision_rotary": {
                "shape": [rows, 72],
                "cos_path": rotary_cos_path,
                "sin_path": rotary_sin_path,
                "cos_sha256": hex_digest(&Sha256::digest(&rotary_cos_bytes).into()),
                "sin_sha256": hex_digest(&Sha256::digest(&rotary_sin_bytes).into()),
                "all_finite": rotary_cos.iter().all(|value| value.is_finite())
                    && rotary_sin.iter().all(|value| value.is_finite()),
                "theta": 10000.0,
                "head_dim": 72,
                "rotary_source_dim": 36,
            },
            "block0_norm_qkv": {
                "source_plan_sha256": hex_digest(&block0_plan.fingerprint_sha256),
                "qkv_weight_identity_sha256": hex_digest(&block0_bound.qkv_weight_identity_sha256),
                "declared_source_bytes": block0_declared_source_bytes,
                "shape": [rows, QWEN36_VISION_QKV_SIZE],
                "path": qkv_path,
                "sha256": hex_digest(&Sha256::digest(&qkv_bytes).into()),
                "all_finite": qkv.iter().all(|value| value.is_finite()),
                "layer_norm_eps": 1.0e-6,
                "projection": {
                    "launch_count": qkv_projection.launch_count,
                    "execution_ordinal": qkv_projection.execution_ordinal,
                    "elapsed_us": qkv_projection.elapsed_us,
                    "wall_us_including_drain": qkv_wall_us,
                    "completion_deferred_to_caller": qkv_projection.completion_deferred_to_caller == 1,
                },
                "tensor_ops": {
                    "norm1_ordinal": norm1_tensor_op.execution_ordinal,
                    "qkv_bias_ordinal": qkv_bias_tensor_op.execution_ordinal,
                },
                "source_pipeline": {
                    "source_reads": block0_pipeline_receipt.source_reads,
                    "source_bytes_read": block0_pipeline_receipt.source_bytes_read,
                    "source_read_wall_ns": block0_pipeline_receipt.source_read_wall_ns,
                    "stages_started": block0_pipeline_receipt.stages_started,
                    "stages_completed": block0_pipeline_receipt.stages_completed,
                    "stages_released": block0_pipeline_receipt.stages_released,
                    "live_stages": block0_pipeline_receipt.live_stages,
                },
                "device_stage": block0_device_receipt,
            },
            "block0_attention_body": {
                "shape": [rows, QWEN36_VISION_HIDDEN_SIZE],
                "path": attention_path,
                "sha256": hex_digest(&Sha256::digest(&attention_bytes).into()),
                "all_finite": attention_output.iter().all(|value| value.is_finite()),
                "sequence_count": 1,
                "head_count": 16,
                "head_dim": 72,
                "scale": (72.0f32).sqrt().recip(),
                "component": {
                    "module_id": attention_inspection.module_id,
                    "module_path": attention_inspection.artifact_path,
                    "module_sha256": attention_inspection.artifact_sha256,
                    "capability_flags": attention_inspection.capability_flags,
                    "launch_count": attention.launch_count,
                    "execution_ordinal": attention.execution_ordinal,
                    "elapsed_us": attention.elapsed_us,
                    "wall_us_including_drain": attention_wall_us,
                    "dynamic_shared_bytes": attention.dynamic_shared_bytes,
                    "completion_deferred_to_caller": attention.completion_deferred_to_caller == 1,
                },
                "compute_capability": [compute_major, compute_minor],
            },
            "block0_tail": {
                "source_plan_sha256": hex_digest(&block0_tail_plan.fingerprint_sha256),
                "weight_identity_sha256": tail_bound.weight_identity_sha256.map(|digest| hex_digest(&digest)),
                "declared_source_bytes": tail_declared_source_bytes,
                "exact_source_count": tail_bound.exact_source_count,
                "projection_ordinals": [
                    attention_projection.execution_ordinal,
                    fc1_projection.execution_ordinal,
                    fc2_projection.execution_ordinal,
                ],
                "projection_elapsed_us": [
                    attention_projection.elapsed_us,
                    fc1_projection.elapsed_us,
                    fc2_projection.elapsed_us,
                ],
                "tensor_ops": {
                    "attention_convert_ordinal": attention_convert_tensor_op.execution_ordinal,
                    "attention_residual_ordinal": attention_residual_tensor_op.execution_ordinal,
                    "norm2_ordinal": norm2_tensor_op.execution_ordinal,
                    "gelu_ordinal": gelu_tensor_op.execution_ordinal,
                    "output_residual_ordinal": output_residual_tensor_op.execution_ordinal,
                    "elapsed_us": [
                        attention_convert_tensor_op.elapsed_us,
                        attention_residual_tensor_op.elapsed_us,
                        norm2_tensor_op.elapsed_us,
                        gelu_tensor_op.elapsed_us,
                        output_residual_tensor_op.elapsed_us,
                    ],
                },
                "output": {
                    "shape": [rows, QWEN36_VISION_HIDDEN_SIZE],
                    "path": block0_output_path,
                    "sha256": hex_digest(&Sha256::digest(&block0_output_bytes).into()),
                    "all_finite": block0_output.iter().all(|value| value.is_finite()),
                },
                "source_pipeline": {
                    "source_reads": tail_pipeline_receipt.source_reads,
                    "source_bytes_read": tail_pipeline_receipt.source_bytes_read,
                    "source_read_wall_ns": tail_pipeline_receipt.source_read_wall_ns,
                    "stages_started": tail_pipeline_receipt.stages_started,
                    "stages_completed": tail_pipeline_receipt.stages_completed,
                    "stages_released": tail_pipeline_receipt.stages_released,
                    "live_stages": tail_pipeline_receipt.live_stages,
                },
                "device_stage": tail_device_receipt,
            },
            "vision_transformer": {
                "block_count": QWEN36_VISION_TRANSFORMER_BLOCKS,
                "additional_block_count": transformer_block_receipts.len(),
                "additional_source_bytes": transformer_source_bytes,
                "blocks": transformer_block_receipts,
                "diagnostic_block_outputs": diagnostic_block_outputs,
                "diagnostic_async_block_outputs": diagnostic_async_block_outputs,
                "diagnostic_async_stage_block": diagnostic_async_stage_block,
                "diagnostic_async_stage_blocks": diagnostic_async_stage_blocks,
                "diagnostic_async_stage_sample_values": diagnostic_async_stage_sample_values,
                "diagnostic_async_stage_names": diagnostic_async_stage_names,
                "diagnostic_allocation_poison": diagnostic_allocation_poison,
                "diagnostic_async_stage_outputs": diagnostic_async_stage_outputs,
                "output": {
                    "shape": [rows, QWEN36_VISION_HIDDEN_SIZE],
                    "path": encoder_output_path,
                    "sha256": hex_digest(&Sha256::digest(&encoder_output_bytes).into()),
                    "all_finite": encoder_output.iter().all(|value| value.is_finite()),
                },
            },
            "vision_merger": {
                "source_plan_sha256": hex_digest(&merger_plan.fingerprint_sha256),
                "weight_identity_sha256": merger_bound.weight_identity_sha256.map(|digest| hex_digest(&digest)),
                "declared_source_bytes": merger_declared_source_bytes,
                "exact_source_count": merger_bound.exact_source_count,
                "input_shape": [rows, QWEN36_VISION_HIDDEN_SIZE],
                "merged_shape": [merged_rows, QWEN36_VISION_MERGER_HIDDEN_SIZE],
                "output": {
                    "shape": [merged_rows, language_width],
                    "path": merger_output_path,
                    "sha256": hex_digest(&Sha256::digest(&merger_output_bytes).into()),
                    "all_finite": merger_output.iter().all(|value| value.is_finite()),
                },
                "wall_us_including_source_and_drain": merger_wall_us,
                "projection_ordinals": [merger_fc1.execution_ordinal, merger_fc2.execution_ordinal],
                "tensor_op_ordinals": [
                    merger_norm.execution_ordinal,
                    merger_gelu.execution_ordinal,
                    merger_bias.execution_ordinal,
                ],
                "source_pipeline": {
                    "source_reads": merger_pipeline_receipt.source_reads,
                    "source_bytes_read": merger_pipeline_receipt.source_bytes_read,
                    "source_read_wall_ns": merger_pipeline_receipt.source_read_wall_ns,
                    "live_stages": merger_pipeline_receipt.live_stages,
                },
                "device_stage": merger_device_receipt,
            },
            "multimodal_text": multimodal_text_receipt,
            "source_pipeline": {
                "source_reads": pipeline_receipt.source_reads,
                "source_bytes_read": pipeline_receipt.source_bytes_read,
                "source_read_wall_ns": pipeline_receipt.source_read_wall_ns,
                "stages_started": pipeline_receipt.stages_started,
                "stages_completed": pipeline_receipt.stages_completed,
                "stages_released": pipeline_receipt.stages_released,
                "live_stages": pipeline_receipt.live_stages,
            },
            "device_stage": device_receipt,
            "tensor_ops_component": {
                "module_id": tensor_ops_inspection.module_id,
                "module_path": tensor_ops_inspection.artifact_path,
                "module_sha256": tensor_ops_inspection.artifact_sha256,
                "capability_flags": tensor_ops_inspection.capability_flags,
                "launch_count": 7,
            },
            "lifecycle_timing": {
                    "clock": "host_monotonic",
                    "execute_to_receipt_us": execute_to_receipt_us,
                    "setup_to_catalog_open_us": setup_to_catalog_open_us,
                    "catalog_open_us": catalog_open_us,
                    "catalog_to_tensor_ops_create_us": catalog_to_tensor_ops_create_us,
                    "host_source_decode_us": host_source_decode_us,
                    "input_prepare_us": input_prepare_us,
                "tensor_ops_session_create_us": tensor_ops_session_create_us,
                "projection_session_create_us": projection_session_create_us,
                    "attention_session_create_us": attention_session_create_us,
                    "patch_host_materialize_us": patch_host_materialize_us,
                    "patch_to_attention_create_us": patch_to_attention_create_us,
                    "attention_create_to_transformer_us": attention_create_to_transformer_us,
                    "transformer_envelope_us": transformer_envelope_us,
                    "transformer_block_wall_us": transformer_block_wall_us,
                    "encoder_materialize_us": encoder_materialize_us,
                    "merger_output_materialize_us": merger_output_materialize_us,
                    "multimodal_dispatch_us": multimodal_dispatch_us,
                    "multimodal_text_us": multimodal_text_receipt
                    .as_ref()
                    .and_then(|receipt| receipt.get("elapsed_us"))
                    .and_then(Value::as_u64),
            },
            "ownership": {
                "model_source_plan": "lokai_model_qwen36::vision_source",
                "projection": "lokai_backend_cuda_bf16_projection_module",
                "noncausal_attention": "lokai_backend_cuda_noncausal_attention_module",
                "tensor_ops": "lokai_backend_cuda_tensor_ops_module",
                "python_hot_callbacks": false,
                "torch_imported": false,
                "monolith_callback": false,
            },
            "blocked": blocked,
        });
        if ok {
            Ok((receipt, text_owner))
        } else {
            Err("qwen36 vision patch embedding component probe failed".into())
        }
    }

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1).peekable();
        let receipt = if args.peek().map(String::as_str) == Some("--encoder-only-width") {
            args.next();
            let width = parse_positive(args.next(), "language width")?;
            if std::env::var_os("LOKAI_QWEN36_MULTIMODAL_RUNTIME_PAYLOAD").is_some() {
                return Err("qwen_vision_encoder_only_received_text_payload".into());
            }
            execute_inner(args, None, width)?.0
        } else {
            execute(args)?
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&receipt)
                .map_err(|error| format!("qwen36_vision_receipt_serialize:{error}"))?
        );
        Ok(())
    }

    fn add_bias_and_position(
        output: &mut [f32],
        bias: &[f32],
        position: &[f32],
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
        merge_size: usize,
    ) -> Result<(), String> {
        if bias.len() != QWEN36_VISION_HIDDEN_SIZE
            || position.len() != 2_304 * QWEN36_VISION_HIDDEN_SIZE
        {
            return Err("qwen36_vision_host_source_shape_changed".into());
        }
        let expected = grid_t
            .checked_mul(grid_h)
            .and_then(|value| value.checked_mul(grid_w))
            .and_then(|value| value.checked_mul(QWEN36_VISION_HIDDEN_SIZE))
            .ok_or_else(|| "qwen36_vision_position_output_overflow".to_string())?;
        if output.len() != expected {
            return Err(format!(
                "qwen36_vision_position_output_shape:{}!={expected}",
                output.len()
            ));
        }
        let per_side = 48usize;
        let merged_h = grid_h / merge_size;
        let merged_w = grid_w / merge_size;
        let mut row = 0usize;
        for _t in 0..grid_t {
            for block_h in 0..merged_h {
                for block_w in 0..merged_w {
                    for inner_h in 0..merge_size {
                        for inner_w in 0..merge_size {
                            let h = block_h * merge_size + inner_h;
                            let w = block_w * merge_size + inner_w;
                            let (h0, h1, dh) = interpolation_coordinate(h, grid_h, per_side);
                            let (w0, w1, dw) = interpolation_coordinate(w, grid_w, per_side);
                            let source_indices = [
                                h0 * per_side + w0,
                                h0 * per_side + w1,
                                h1 * per_side + w0,
                                h1 * per_side + w1,
                            ];
                            let weights = [
                                (1.0 - dh) * (1.0 - dw),
                                (1.0 - dh) * dw,
                                dh * (1.0 - dw),
                                dh * dw,
                            ];
                            let target = &mut output[row * QWEN36_VISION_HIDDEN_SIZE
                                ..(row + 1) * QWEN36_VISION_HIDDEN_SIZE];
                            for feature in 0..QWEN36_VISION_HIDDEN_SIZE {
                                let positional = source_indices
                                    .iter()
                                    .zip(weights)
                                    .map(|(index, weight)| {
                                        position[index * QWEN36_VISION_HIDDEN_SIZE + feature]
                                            * weight
                                    })
                                    .sum::<f32>();
                                target[feature] += bias[feature] + positional;
                            }
                            row += 1;
                        }
                    }
                }
            }
        }
        if row != grid_t * grid_h * grid_w {
            return Err("qwen36_vision_position_row_count_changed".into());
        }
        Ok(())
    }

    fn vision_rotary(
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
        merge_size: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if grid_h % merge_size != 0 || grid_w % merge_size != 0 {
            return Err("qwen36_vision_rotary_grid_not_merge_aligned".into());
        }
        const ROTARY_SOURCE_DIM: usize = 36;
        const FREQUENCY_COUNT: usize = ROTARY_SOURCE_DIM / 2;
        const OUTPUT_DIM: usize = FREQUENCY_COUNT * 4;
        let inv_freq = (0..FREQUENCY_COUNT)
            .map(|index| 1.0f32 / 10_000.0f32.powf((index * 2) as f32 / ROTARY_SOURCE_DIM as f32))
            .collect::<Vec<_>>();
        let rows = grid_t
            .checked_mul(grid_h)
            .and_then(|value| value.checked_mul(grid_w))
            .ok_or_else(|| "qwen36_vision_rotary_rows_overflow".to_string())?;
        let mut cos = Vec::with_capacity(rows * OUTPUT_DIM);
        let mut sin = Vec::with_capacity(rows * OUTPUT_DIM);
        for _t in 0..grid_t {
            for block_h in 0..grid_h / merge_size {
                for block_w in 0..grid_w / merge_size {
                    for inner_h in 0..merge_size {
                        for inner_w in 0..merge_size {
                            let coordinates = [
                                (block_h * merge_size + inner_h) as f32,
                                (block_w * merge_size + inner_w) as f32,
                            ];
                            for _duplicate in 0..2 {
                                for coordinate in coordinates {
                                    for frequency in &inv_freq {
                                        let angle = coordinate * frequency;
                                        cos.push(angle.cos());
                                        sin.push(angle.sin());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if cos.len() != rows * OUTPUT_DIM || sin.len() != rows * OUTPUT_DIM {
            return Err("qwen36_vision_rotary_shape_changed".into());
        }
        Ok((cos, sin))
    }

    fn interpolation_coordinate(
        index: usize,
        count: usize,
        source_count: usize,
    ) -> (usize, usize, f32) {
        let coordinate = if count <= 1 {
            0.0
        } else {
            index as f32 * (source_count.saturating_sub(1)) as f32 / (count - 1) as f32
        };
        let lower = coordinate.floor() as usize;
        let upper = (lower + 1).min(source_count - 1);
        (lower, upper, coordinate - lower as f32)
    }

    fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn u16_le_bytes(values: &[u16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn absolute(raw: Option<String>, label: &str) -> Result<PathBuf, String> {
        let path = PathBuf::from(raw.ok_or_else(|| format!("{label} path required"))?);
        if !path.is_absolute() {
            return Err(format!("{label} path must be absolute:{}", path.display()));
        }
        Ok(path)
    }

    fn parse_positive(raw: Option<String>, label: &str) -> Result<usize, String> {
        raw.ok_or_else(|| format!("{label} required"))?
            .parse::<usize>()
            .map_err(|error| format!("{label} invalid:{error}"))
            .and_then(|value| {
                if value == 0 {
                    Err(format!("{label} must be positive"))
                } else {
                    Ok(value)
                }
            })
    }

    fn validate_identity_manifest_contract(manifest: &Value) -> Result<(), String> {
        if manifest.get("type").and_then(Value::as_str) != Some("lokai_mlf_pack_identity_manifest")
            || manifest.get("schema_version").and_then(Value::as_u64) != Some(1)
        {
            return Err("qwen36_vision_identity_manifest_contract_mismatch".into());
        }
        Ok(())
    }

    fn manifest_files(manifest: &Value) -> Result<BTreeMap<String, [u8; 32]>, String> {
        let entries = manifest
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_vision_identity_manifest_files_missing".to_string())?;
        let mut files = BTreeMap::new();
        for entry in entries {
            let path = entry
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "qwen36_vision_identity_manifest_path_missing".to_string())?;
            let digest =
                parse_digest(entry.get("sha256").and_then(Value::as_str).ok_or_else(|| {
                    format!("qwen36_vision_identity_manifest_sha_missing:{path}")
                })?)?;
            if files.insert(path.to_string(), digest).is_some() {
                return Err(format!("qwen36_vision_identity_manifest_duplicate:{path}"));
            }
        }
        Ok(files)
    }

    fn parse_digest(value: &str) -> Result<[u8; 32], String> {
        if value.len() != 64 {
            return Err(format!(
                "qwen36_vision_digest_length_invalid:{}",
                value.len()
            ));
        }
        let mut digest = [0u8; 32];
        for (index, target) in digest.iter_mut().enumerate() {
            *target = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
                .map_err(|error| format!("qwen36_vision_digest_invalid:{error}"))?;
        }
        Ok(digest)
    }

    fn hex_digest(value: &[u8; 32]) -> String {
        value.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[cfg(test)]
    mod tests {
        use super::dense_multimodal_runtime_path;

        #[test]
        fn dense_multimodal_routes_are_lineage_specific_and_fail_closed() {
            assert_eq!(
                dense_multimodal_runtime_path("qwen3_6_27b_q4_k_pure").unwrap(),
                "qwen3_6_dense.q4.cuda.multimodal_first_token_canary"
            );
            assert_eq!(
                dense_multimodal_runtime_path("qwen3_8_27b_q4_k_pure").unwrap(),
                "qwen3_8_dense.q4.cuda.multimodal_first_token_canary"
            );
            assert!(
                dense_multimodal_runtime_path("qwen3_6_35b_a3b_safetensors_source")
                    .unwrap_err()
                    .contains("model_not_admitted")
            );
            assert!(
                dense_multimodal_runtime_path("qwen3_8_flash_next_q2_0_full")
                    .unwrap_err()
                    .contains("model_not_admitted")
            );
        }
    }

    #[allow(dead_code)]
    fn _under(path: &Path, root: &Path) -> bool {
        path.starts_with(root)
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
    eprintln!("probe_qwen36_vision_patch_embedding requires Linux CUDA");
    std::process::exit(2);
}
