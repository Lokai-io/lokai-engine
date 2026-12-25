//! Persistent exact Q4 embedding and full-vocabulary output-head ownership.

use crate::cuda_session_stream::CudaSessionStream;
use crate::exact_device_source::CudaExactDeviceSourceStage;
use crate::pointwise_runtime::{
    launch_rms_norm, launch_rms_norm_q8, CudaRmsNormQ8Request, CudaRmsNormRequest,
};
use crate::q4_projection_module_runtime::Q4TokenIoKernelHandles;
use crate::q4_token_io_runtime::{
    launch_embedding, launch_topk_stage, launch_zero_u64, Q4EmbeddingLaunch,
    Q4TokenIoLaunchReceipt, Q4TopkStageLaunch,
};
use crate::qwen35_block_tail_runtime::{
    allocate, copy_device_to_host, copy_host_to_device, DeviceAllocation,
};
use crate::raw_quant_projection_runtime::{
    launch_q4_q6_projection, CudaQ4Q6ProjectionExecutionReceipt,
    CudaQ4Q6ProjectionExecutionRequest, CudaQ4Q8ActivationScratch,
    NoopCudaQ4Q6ProjectionLaunchObserver,
};
use crate::{
    plan_q4_q6_projection, CudaQ4Q6ProjectionFunctionTable, CudaQ4Q6ProjectionPlan,
    CudaQ4Q6ProjectionRequest, CudaQ4Q6Quantization,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::sync::Arc;

const Q4_BLOCK_VALUES: u64 = 256;
const Q4_BLOCK_BYTES: u64 = 144;
const SCRATCH_ALIGNMENT: usize = 256;
const TOPK_SEGMENT_COLUMNS: u64 = 1_024;

#[cfg(target_os = "linux")]
fn exact_stage_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("LOKAI_Q4_EXACT_STAGE_TRACE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

#[cfg(target_os = "linux")]
fn output_head_device_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("LOKAI_ENGINE_CUDA_Q4_OUTPUT_HEAD_DEVICE_PROFILE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

#[cfg(target_os = "linux")]
fn trace_exact_device_stage(
    stage: &'static str,
    stream_address: u64,
    device_address: u64,
    value_count: usize,
) -> Result<(), String> {
    let values = crate::qwen35_block_tail_runtime::materialize_device_f32_for_validation(
        stream_address,
        device_address,
        value_count,
        stage,
    )?;
    let mut fnv = 0xcbf2_9ce4_8422_2325u64;
    let mut maximum_abs = 0.0f32;
    let mut sum = 0.0f64;
    let mut square_sum = 0.0f64;
    for value in &values {
        for byte in value.to_le_bytes() {
            fnv ^= u64::from(byte);
            fnv = fnv.wrapping_mul(0x100_0000_01b3);
        }
        maximum_abs = maximum_abs.max(value.abs());
        let value = f64::from(*value);
        sum += value;
        square_sum += value * value;
    }
    let count = values.len() as f64;
    eprintln!(
        "qwen35_q4_exact_stage_trace={{\"stage\":\"{stage}\",\"values\":{},\"f32_le_fnv1a64\":\"{fnv:016x}\",\"max_abs\":{maximum_abs},\"mean\":{},\"rms\":{}}}",
        values.len(),
        sum / count,
        (square_sum / count).sqrt(),
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4TokenIoSourceSlots {
    pub embedding: u64,
    pub output_norm: u64,
    pub output_head: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4TokenIoProjectionPolicy {
    pub threads: u32,
    pub q4_warp_row_enabled: bool,
    pub q4_warp_row_strict: bool,
    pub q8_activation: bool,
    pub fused_output_norm_q8: bool,
}

impl Q4TokenIoProjectionPolicy {
    pub const fn exact_pb1_warp_row() -> Self {
        Self {
            threads: 256,
            q4_warp_row_enabled: true,
            q4_warp_row_strict: true,
            q8_activation: false,
            fused_output_norm_q8: false,
        }
    }

    pub const fn q8_pb1_warp_row(threads: u32) -> Self {
        Self {
            threads,
            q4_warp_row_enabled: true,
            q4_warp_row_strict: true,
            q8_activation: true,
            fused_output_norm_q8: false,
        }
    }

    pub const fn q8_fused_norm_pb1_warp_row(threads: u32) -> Self {
        Self {
            threads,
            q4_warp_row_enabled: true,
            q4_warp_row_strict: true,
            q8_activation: true,
            fused_output_norm_q8: true,
        }
    }

    pub const fn scalar_reference() -> Self {
        Self {
            threads: 256,
            q4_warp_row_enabled: false,
            q4_warp_row_strict: false,
            q8_activation: false,
            fused_output_norm_q8: false,
        }
    }

    fn plan(self, rows: usize, cols: usize) -> Result<CudaQ4Q6ProjectionPlan, String> {
        let plan = plan_q4_q6_projection(CudaQ4Q6ProjectionRequest {
            quantization: CudaQ4Q6Quantization::Q4K,
            batch_size: 1,
            rows,
            cols,
            threads: self.threads,
            row_tile: 1,
            q4_batch_tile_enabled: false,
            q4_batch_tile_strict: false,
            q4_batch_tile_rows: 1,
            q4_batch_warp_tile4_enabled: false,
            q4_batch_warp_tile4_strict: false,
            q4_batch_warp_tile8_enabled: false,
            q4_batch_warp_tile8_strict: false,
            q4_multi_warp_row_enabled: false,
            q4_multi_warp_row_strict: false,
            q4_multi_warps_per_row: 1,
            q4_warp_row_enabled: self.q4_warp_row_enabled,
            q4_warp_row_strict: self.q4_warp_row_strict,
        })
        .map_err(|error| error.to_string())?;
        if self.q8_activation {
            plan.with_q4_q8_activation_warp_rows(self.threads)
                .map_err(|error| error.to_string())
        } else {
            Ok(plan)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q4TokenSelection {
    pub values: Vec<f32>,
    pub indices: Vec<u32>,
    pub nonfinite_count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScratchLayout {
    normed_hidden: usize,
    q8_values: usize,
    q8_scales: usize,
    logits: usize,
    stage_values: [usize; 2],
    stage_indices: [usize; 2],
    nonfinite_count: usize,
    stage_capacity: u64,
    bytes: usize,
}

#[derive(Clone, Debug)]
pub struct Q4TokenIoExecutionReceipt {
    pub embedding_launch: Option<Q4TokenIoLaunchReceipt>,
    pub projection: CudaQ4Q6ProjectionExecutionReceipt,
    pub topk_stages: Vec<Q4TokenIoLaunchReceipt>,
    pub final_values_device_address: u64,
    pub final_indices_device_address: u64,
    pub full_vocab_size: u64,
}

/// Immutable terminal source ownership shared by independent row-local token
/// I/O sessions. The exact device stage is never mutably exposed after this
/// owner is constructed; its arena remains alive until the final row retires.
struct Q4TokenIoSharedSourceStage {
    stage: CudaExactDeviceSourceStage,
}

unsafe impl Send for Q4TokenIoSharedSourceStage {}
unsafe impl Sync for Q4TokenIoSharedSourceStage {}

/// Session-lifetime terminal sources and row-local scratch. The token loop
/// submits work to the same nonblocking stream as the body and does not
/// synchronize until a caller explicitly materializes a qualification or
/// user-visible result.
pub struct Q4TokenIoSession {
    source_stage: Arc<Q4TokenIoSharedSourceStage>,
    scratch: DeviceAllocation,
    layout: ScratchLayout,
    projection_functions: CudaQ4Q6ProjectionFunctionTable,
    output_projection_plan: CudaQ4Q6ProjectionPlan,
    output_q8_activation_enabled: bool,
    output_fused_norm_q8_enabled: bool,
    token_io_handles: Q4TokenIoKernelHandles,
    rms_norm_function_handle: u64,
    rms_norm_q8_function_handle: u64,
    embedding_device_address: u64,
    output_norm_device_address: u64,
    output_head_device_address: u64,
    vocab_size: u64,
    hidden_size: u64,
    top_k: u32,
    rms_epsilon: f32,
    source_plan_fingerprint_sha256: [u8; 32],
    final_values_device_address: u64,
    final_indices_device_address: u64,
    executions: u64,
    embeddings: u64,
    stream: Arc<CudaSessionStream>,
}

unsafe impl Send for Q4TokenIoSession {}

impl Q4TokenIoSession {
    #[allow(clippy::too_many_arguments)]
    pub fn bind(
        stream: Arc<CudaSessionStream>,
        source_stage: CudaExactDeviceSourceStage,
        slots: Q4TokenIoSourceSlots,
        projection_functions: CudaQ4Q6ProjectionFunctionTable,
        output_projection_policy: Q4TokenIoProjectionPolicy,
        token_io_handles: Q4TokenIoKernelHandles,
        rms_norm_function_handle: u64,
        rms_norm_q8_function_handle: u64,
        vocab_size: u64,
        hidden_size: u64,
        top_k: u32,
        rms_epsilon: f32,
    ) -> Result<Self, String> {
        if vocab_size == 0
            || hidden_size == 0
            || top_k == 0
            || top_k > 256
            || u64::from(top_k) > vocab_size
            || !rms_epsilon.is_finite()
            || rms_epsilon <= 0.0
            || rms_norm_function_handle == 0
            || (output_projection_policy.fused_output_norm_q8
                && (!output_projection_policy.q8_activation || rms_norm_q8_function_handle == 0))
            || !token_io_handles.is_complete()
        {
            return Err(format!(
                "q4_token_io_shape:vocab={vocab_size}:hidden={hidden_size}:top_k={top_k}:eps={rms_epsilon}"
            ));
        }
        if slots.embedding == slots.output_norm
            || slots.embedding == slots.output_head
            || slots.output_norm == slots.output_head
            || source_stage.views().len() != 3
        {
            return Err("q4_token_io_source_slots_invalid".into());
        }
        let embedding = *find_source(&source_stage, slots.embedding, "embedding")?;
        let output_norm = *find_source(&source_stage, slots.output_norm, "output_norm")?;
        let output_head = *find_source(&source_stage, slots.output_head, "output_head")?;
        let quant_bytes = q4_matrix_bytes(vocab_size, hidden_size)?;
        let norm_bytes = hidden_size
            .checked_mul(size_of::<f32>() as u64)
            .ok_or_else(|| "q4_token_io_norm_bytes_overflow".to_string())?;
        if embedding.source_bytes != quant_bytes
            || output_head.source_bytes != quant_bytes
            || output_norm.source_bytes != norm_bytes
        {
            return Err(format!(
                "q4_token_io_source_bytes:embedding={}!={quant_bytes}:norm={}!={norm_bytes}:head={}!={quant_bytes}",
                embedding.source_bytes, output_norm.source_bytes, output_head.source_bytes
            ));
        }
        let layout = plan_scratch(vocab_size, hidden_size, top_k)?;
        let output_projection_plan = output_projection_policy.plan(
            usize::try_from(vocab_size)
                .map_err(|_| "q4_token_io_vocab_size_overflow".to_string())?,
            usize::try_from(hidden_size)
                .map_err(|_| "q4_token_io_hidden_size_overflow".to_string())?,
        )?;
        if projection_functions
            .function_handle(output_projection_plan.kernel)
            .is_none()
        {
            return Err(format!(
                "q4_token_io_projection_kernel_missing:{}",
                output_projection_plan.kernel.symbol()
            ));
        }
        let scratch = allocate(layout.bytes, "q4_token_io_session.scratch")?;
        let mut digest = Sha256::new();
        digest.update(b"lokai.q4.token-io-source-plan.v1\0");
        for view in [embedding, output_norm, output_head] {
            digest.update(view.plan_slot.to_le_bytes());
            digest.update(view.identity_sha256);
            digest.update(view.source_bytes.to_le_bytes());
        }
        digest.update(vocab_size.to_le_bytes());
        digest.update(hidden_size.to_le_bytes());
        digest.update(top_k.to_le_bytes());
        let source_plan_fingerprint_sha256 = digest.finalize().into();
        let source_stage = Arc::new(Q4TokenIoSharedSourceStage {
            stage: source_stage,
        });
        Ok(Self {
            embedding_device_address: embedding.device_pointer() as usize as u64,
            output_norm_device_address: output_norm.device_pointer() as usize as u64,
            output_head_device_address: output_head.device_pointer() as usize as u64,
            source_stage,
            scratch,
            layout,
            projection_functions,
            output_projection_plan,
            output_q8_activation_enabled: output_projection_policy.q8_activation,
            output_fused_norm_q8_enabled: output_projection_policy.fused_output_norm_q8,
            token_io_handles,
            rms_norm_function_handle,
            rms_norm_q8_function_handle,
            vocab_size,
            hidden_size,
            top_k,
            rms_epsilon,
            source_plan_fingerprint_sha256,
            final_values_device_address: 0,
            final_indices_device_address: 0,
            executions: 0,
            embeddings: 0,
            stream,
        })
    }

    /// Open another row-local token-I/O lifecycle over the same immutable
    /// embedding, final norm, and output-head sources. Only scratch and
    /// request accounting are duplicated.
    pub fn fork_shared(&self, scratch_label: &str) -> Result<Self, String> {
        if scratch_label.trim().is_empty() || scratch_label.len() > 256 {
            return Err("q4_token_io_shared_scratch_label_invalid".into());
        }
        Ok(Self {
            source_stage: Arc::clone(&self.source_stage),
            scratch: allocate(self.layout.bytes, scratch_label)?,
            layout: self.layout,
            projection_functions: self.projection_functions,
            output_projection_plan: self.output_projection_plan,
            output_q8_activation_enabled: self.output_q8_activation_enabled,
            output_fused_norm_q8_enabled: self.output_fused_norm_q8_enabled,
            token_io_handles: self.token_io_handles,
            rms_norm_function_handle: self.rms_norm_function_handle,
            rms_norm_q8_function_handle: self.rms_norm_q8_function_handle,
            embedding_device_address: self.embedding_device_address,
            output_norm_device_address: self.output_norm_device_address,
            output_head_device_address: self.output_head_device_address,
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            top_k: self.top_k,
            rms_epsilon: self.rms_epsilon,
            source_plan_fingerprint_sha256: self.source_plan_fingerprint_sha256,
            final_values_device_address: 0,
            final_indices_device_address: 0,
            executions: 0,
            embeddings: 0,
            stream: Arc::clone(&self.stream),
        })
    }

    pub fn publish_token(
        &mut self,
        token_id: u32,
        output_hidden_device_address: u64,
    ) -> Result<Q4TokenIoLaunchReceipt, String> {
        let receipt = launch_embedding(
            self.token_io_handles,
            Q4EmbeddingLaunch {
                payload_device_address: self.embedding_device_address,
                output_device_address: output_hidden_device_address,
                token_id: u64::from(token_id),
                vocab_size: self.vocab_size,
                hidden_size: self.hidden_size,
                stream_address: self.stream.address(),
            },
        )?;
        self.embeddings = self.embeddings.saturating_add(1);
        Ok(receipt)
    }

    pub fn rearm_request_accounting(&mut self) {
        self.final_values_device_address = 0;
        self.final_indices_device_address = 0;
        self.executions = 0;
        self.embeddings = 0;
    }

    /// Publish an ordered token batch into existing session scratch, then
    /// materialize it through one governed validation boundary.
    #[doc(hidden)]
    pub fn publish_tokens_for_validation(
        &mut self,
        token_ids: &[u32],
    ) -> Result<Vec<Vec<f32>>, String> {
        if token_ids.is_empty() || self.hidden_size == 0 {
            return Err("q4_token_io_validation_token_batch_missing".into());
        }
        let hidden_size = usize::try_from(self.hidden_size)
            .map_err(|_| "q4_token_io_validation_token_batch_hidden_overflow".to_string())?;
        let value_count = token_ids
            .len()
            .checked_mul(hidden_size)
            .ok_or_else(|| "q4_token_io_validation_token_batch_values_overflow".to_string())?;
        let logits_capacity = usize::try_from(self.vocab_size)
            .map_err(|_| "q4_token_io_validation_token_batch_capacity_overflow".to_string())?;
        let scratch_rows =
            validation_scratch_chunk_rows(logits_capacity, hidden_size).ok_or_else(|| {
                format!(
                    "q4_token_io_validation_token_batch_scratch:{hidden_size}>{logits_capacity}"
                )
            })?;
        let row_stride = u64::try_from(
            hidden_size
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "q4_token_io_validation_token_batch_stride_overflow".to_string())?,
        )
        .map_err(|_| "q4_token_io_validation_token_batch_stride_u64_overflow".to_string())?;
        let output_address = self.pointer_address(self.layout.logits)?;
        let mut values = vec![0.0f32; value_count];
        for (chunk_index, chunk) in token_ids.chunks(scratch_rows).enumerate() {
            for (row, &token_id) in chunk.iter().enumerate() {
                let row_address = output_address
                    .checked_add(
                        u64::try_from(row)
                            .map_err(|_| {
                                "q4_token_io_validation_token_batch_row_overflow".to_string()
                            })?
                            .checked_mul(row_stride)
                            .ok_or_else(|| {
                                "q4_token_io_validation_token_batch_offset_overflow".to_string()
                            })?,
                    )
                    .ok_or_else(|| {
                        "q4_token_io_validation_token_batch_address_overflow".to_string()
                    })?;
                self.publish_token(token_id, row_address)?;
            }
            self.stream
                .synchronize("q4_token_io_validation_token_batch")?;
            let value_start = chunk_index
                .checked_mul(scratch_rows)
                .and_then(|row| row.checked_mul(hidden_size))
                .ok_or_else(|| {
                    "q4_token_io_validation_token_batch_chunk_start_overflow".to_string()
                })?;
            let chunk_values = chunk.len().checked_mul(hidden_size).ok_or_else(|| {
                "q4_token_io_validation_token_batch_chunk_values_overflow".to_string()
            })?;
            let value_end = value_start.checked_add(chunk_values).ok_or_else(|| {
                "q4_token_io_validation_token_batch_chunk_end_overflow".to_string()
            })?;
            copy_device_to_host(
                values[value_start..value_end].as_mut_ptr().cast(),
                output_address as usize as *const _,
                chunk_values.checked_mul(size_of::<f32>()).ok_or_else(|| {
                    "q4_token_io_validation_token_batch_copy_bytes_overflow".to_string()
                })?,
                "q4_token_io.validation_token_batch",
            )?;
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err("q4_token_io_validation_token_batch_nonfinite".into());
        }
        Ok(values
            .chunks_exact(hidden_size)
            .map(|row| row.to_vec())
            .collect())
    }

    pub fn execute_output_head(
        &mut self,
        final_hidden_device_address: u64,
    ) -> Result<Q4TokenIoExecutionReceipt, String> {
        if final_hidden_device_address == 0 {
            return Err("q4_token_io_final_hidden_missing".into());
        }
        #[cfg(target_os = "linux")]
        let mut device_timeline = if output_head_device_profile_enabled() {
            let mut timeline =
                crate::cuda_device_timeline::CudaDeviceTimeline::new(self.stream.address(), 12)?;
            timeline.record()?;
            Some(timeline)
        } else {
            None
        };
        let normed_address = self.pointer_address(self.layout.normed_hidden)?;
        let q8_activation = self.output_q8_activation_scratch()?;
        let q8_activation_ready = if self.output_fused_norm_q8_enabled {
            let scratch = q8_activation
                .ok_or_else(|| "q4_token_io_fused_output_norm_q8_scratch_missing".to_string())?;
            launch_rms_norm_q8(CudaRmsNormQ8Request {
                function_handle: self.rms_norm_q8_function_handle as usize,
                input_device_address: final_hidden_device_address,
                scale_device_address: self.output_norm_device_address,
                output_device_address: normed_address,
                q8_values_device_address: scratch.values_device_address,
                q8_scales_device_address: scratch.scales_device_address,
                q8_capacity_values: scratch.capacity_values,
                rows: 1,
                cols: self.hidden_size as usize,
                epsilon: self.rms_epsilon,
                stream_address: self.stream.address(),
                label: "q4_token_io.output_norm_q8",
            })
            .map_err(|error| error.to_string())?;
            true
        } else {
            launch_rms_norm(CudaRmsNormRequest {
                function_handle: self.rms_norm_function_handle as usize,
                input_device_address: final_hidden_device_address,
                scale_device_address: self.output_norm_device_address,
                output_device_address: normed_address,
                rows: 1,
                cols: self.hidden_size as usize,
                epsilon: self.rms_epsilon,
                stream_address: self.stream.address(),
                label: "q4_token_io.output_norm",
            })
            .map_err(|error| error.to_string())?;
            false
        };
        #[cfg(target_os = "linux")]
        if let Some(timeline) = device_timeline.as_mut() {
            timeline.record()?;
        }
        #[cfg(target_os = "linux")]
        if exact_stage_trace_enabled() {
            trace_exact_device_stage(
                "q4_token_io.output_norm",
                self.stream.address(),
                normed_address,
                self.hidden_size as usize,
            )?;
        }

        let logits_address = self.pointer_address(self.layout.logits)?;
        let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
        let projection = launch_q4_q6_projection(
            CudaQ4Q6ProjectionExecutionRequest {
                function_table: self.projection_functions,
                plan: self.output_projection_plan,
                payload_device_address: self.output_head_device_address,
                input_device_address: normed_address,
                output_device_address: logits_address,
                stream_address: self.stream.address(),
                alpha: 1.0,
                beta: 0.0,
                q8_activation,
                q8_activation_ready,
                q4_q8_residual_fusion: None,
                role: "output_head",
                label: "q4_token_io.output_head",
            },
            &mut observer,
        )
        .map_err(|error| error.to_string())?;
        #[cfg(target_os = "linux")]
        if let Some(timeline) = device_timeline.as_mut() {
            timeline.record()?;
        }
        #[cfg(target_os = "linux")]
        if exact_stage_trace_enabled() {
            eprintln!(
                "qwen35_q4_output_projection_trace={}",
                serde_json::to_string(&projection)
                    .map_err(|error| format!("q4_token_io_projection_trace:{error}"))?
            );
            trace_exact_device_stage(
                "q4_token_io.output_logits",
                self.stream.address(),
                logits_address,
                self.vocab_size as usize,
            )?;
        }

        launch_zero_u64(
            self.token_io_handles,
            self.pointer_address(self.layout.nonfinite_count)?,
            self.stream.address(),
        )?;
        #[cfg(target_os = "linux")]
        if let Some(timeline) = device_timeline.as_mut() {
            timeline.record()?;
        }
        let mut current_values = logits_address;
        let mut current_indices = None;
        let mut current_columns = self.vocab_size;
        let mut stage_index = 0usize;
        let mut topk_stages = Vec::new();
        loop {
            let output_slot = stage_index % 2;
            let output_values = self.pointer_address(self.layout.stage_values[output_slot])?;
            let output_indices = self.pointer_address(self.layout.stage_indices[output_slot])?;
            let receipt = launch_topk_stage(
                self.token_io_handles,
                Q4TopkStageLaunch {
                    input_values_device_address: current_values,
                    input_indices_device_address: current_indices,
                    output_values_device_address: output_values,
                    output_indices_device_address: output_indices,
                    nonfinite_count_device_address: self
                        .pointer_address(self.layout.nonfinite_count)?,
                    rows: 1,
                    input_columns: current_columns,
                    segment_columns: TOPK_SEGMENT_COLUMNS,
                    top_k: u64::from(self.top_k),
                    check_nonfinite: stage_index == 0,
                    stream_address: self.stream.address(),
                },
            )?;
            topk_stages.push(receipt);
            #[cfg(target_os = "linux")]
            if let Some(timeline) = device_timeline.as_mut() {
                timeline.record()?;
            }
            let segments = current_columns.div_ceil(TOPK_SEGMENT_COLUMNS);
            current_values = output_values;
            current_indices = Some(output_indices);
            current_columns = segments
                .checked_mul(u64::from(self.top_k))
                .ok_or_else(|| "q4_token_io_topk_columns_overflow".to_string())?;
            stage_index = stage_index.saturating_add(1);
            if segments == 1 {
                self.final_values_device_address = output_values;
                self.final_indices_device_address = output_indices;
                break;
            }
            if stage_index > 8 {
                return Err("q4_token_io_topk_stage_limit".into());
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(mut timeline) = device_timeline {
            timeline.synchronize_last()?;
            let last = timeline.recorded_count().saturating_sub(1);
            let mut topk_stage_ns = Vec::with_capacity(topk_stages.len());
            for stage in 0..topk_stages.len() {
                topk_stage_ns.push(timeline.elapsed_ns(3 + stage, 4 + stage)?);
            }
            eprintln!(
                "q4_output_head_device_profile={}",
                serde_json::to_string(&json!({
                    "schema_version": "lokai.q4_output_head_device_profile.v2",
                    "diagnostic_only": true,
                    "vocab_size": self.vocab_size,
                    "hidden_size": self.hidden_size,
                    "output_projection_mode": self.output_projection_mode(),
                    "projection_kernel": self.output_projection_plan.kernel.symbol(),
                    "event_record_count": timeline.recorded_count(),
                    "device_total_ns": timeline.elapsed_ns(0, last)?,
                    "output_norm_ns": timeline.elapsed_ns(0, 1)?,
                    "projection_ns": timeline.elapsed_ns(1, 2)?,
                    "zero_nonfinite_ns": timeline.elapsed_ns(2, 3)?,
                    "topk_total_ns": timeline.elapsed_ns(3, last)?,
                    "topk_stage_ns": topk_stage_ns,
                    "device_sync_count": 1,
                }))
                .map_err(|error| format!("q4_output_head_profile_serialize:{error}"))?
            );
        }
        self.executions = self.executions.saturating_add(1);
        Ok(Q4TokenIoExecutionReceipt {
            embedding_launch: None,
            projection,
            topk_stages,
            final_values_device_address: self.final_values_device_address,
            final_indices_device_address: self.final_indices_device_address,
            full_vocab_size: self.vocab_size,
        })
    }

    /// Normalize one target terminal row without launching the vocabulary
    /// projection. Qwen MTP consumes this target-hidden boundary while it
    /// builds its own prompt KV state.
    #[doc(hidden)]
    pub fn execute_output_norm_for_validation(
        &mut self,
        final_hidden_device_address: u64,
    ) -> Result<Vec<f32>, String> {
        if final_hidden_device_address == 0 {
            return Err("q4_token_io_validation_final_hidden_missing".into());
        }
        let normed_address = self.pointer_address(self.layout.normed_hidden)?;
        launch_rms_norm(CudaRmsNormRequest {
            function_handle: self.rms_norm_function_handle as usize,
            input_device_address: final_hidden_device_address,
            scale_device_address: self.output_norm_device_address,
            output_device_address: normed_address,
            rows: 1,
            cols: self.hidden_size as usize,
            epsilon: self.rms_epsilon,
            stream_address: self.stream.address(),
            label: "q4_token_io.validation_output_norm",
        })
        .map_err(|error| error.to_string())?;
        self.materialize_hidden_for_validation(normed_address)
    }

    /// Normalize one contiguous prompt-hidden matrix with one launch and one
    /// readback. The prompt body owns the row matrix; token I/O borrows it only
    /// for this validation boundary and does not mutate target KV state.
    #[doc(hidden)]
    pub fn execute_output_norm_rows_for_validation(
        &mut self,
        final_hidden_device_addresses: &[u64],
    ) -> Result<Vec<Vec<f32>>, String> {
        if final_hidden_device_addresses.is_empty()
            || final_hidden_device_addresses[0] == 0
            || self.hidden_size == 0
        {
            return Err("q4_token_io_validation_output_norm_rows_missing".into());
        }
        let hidden_size = usize::try_from(self.hidden_size)
            .map_err(|_| "q4_token_io_validation_output_norm_hidden_overflow".to_string())?;
        let row_stride = u64::try_from(
            hidden_size
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "q4_token_io_validation_output_norm_stride_overflow".to_string())?,
        )
        .map_err(|_| "q4_token_io_validation_output_norm_stride_u64_overflow".to_string())?;
        for (row, &address) in final_hidden_device_addresses.iter().enumerate() {
            let expected = final_hidden_device_addresses[0]
                .checked_add(
                    u64::try_from(row)
                        .map_err(|_| "q4_token_io_validation_output_norm_row_overflow".to_string())?
                        .checked_mul(row_stride)
                        .ok_or_else(|| {
                            "q4_token_io_validation_output_norm_offset_overflow".to_string()
                        })?,
                )
                .ok_or_else(|| "q4_token_io_validation_output_norm_address_overflow".to_string())?;
            if address != expected {
                return Err(format!(
                    "q4_token_io_validation_output_norm_rows_not_contiguous:{row}:{address}!={expected}"
                ));
            }
        }
        let value_count = final_hidden_device_addresses
            .len()
            .checked_mul(hidden_size)
            .ok_or_else(|| "q4_token_io_validation_output_norm_values_overflow".to_string())?;
        let logits_capacity = usize::try_from(self.vocab_size)
            .map_err(|_| "q4_token_io_validation_output_norm_capacity_overflow".to_string())?;
        let scratch_rows =
            validation_scratch_chunk_rows(logits_capacity, hidden_size).ok_or_else(|| {
                format!(
                    "q4_token_io_validation_output_norm_scratch:{hidden_size}>{logits_capacity}"
                )
            })?;
        let output_address = self.pointer_address(self.layout.logits)?;
        let mut values = vec![0.0f32; value_count];
        for (chunk_index, chunk) in final_hidden_device_addresses
            .chunks(scratch_rows)
            .enumerate()
        {
            launch_rms_norm(CudaRmsNormRequest {
                function_handle: self.rms_norm_function_handle as usize,
                input_device_address: chunk[0],
                scale_device_address: self.output_norm_device_address,
                output_device_address: output_address,
                rows: chunk.len(),
                cols: hidden_size,
                epsilon: self.rms_epsilon,
                stream_address: self.stream.address(),
                label: "q4_token_io.validation_output_norm_rows",
            })
            .map_err(|error| error.to_string())?;
            self.stream
                .synchronize("q4_token_io_validation_output_norm_rows")?;
            let value_start = chunk_index
                .checked_mul(scratch_rows)
                .and_then(|row| row.checked_mul(hidden_size))
                .ok_or_else(|| {
                    "q4_token_io_validation_output_norm_chunk_start_overflow".to_string()
                })?;
            let chunk_values = chunk.len().checked_mul(hidden_size).ok_or_else(|| {
                "q4_token_io_validation_output_norm_chunk_values_overflow".to_string()
            })?;
            let value_end = value_start.checked_add(chunk_values).ok_or_else(|| {
                "q4_token_io_validation_output_norm_chunk_end_overflow".to_string()
            })?;
            copy_device_to_host(
                values[value_start..value_end].as_mut_ptr().cast(),
                output_address as usize as *const _,
                chunk_values.checked_mul(size_of::<f32>()).ok_or_else(|| {
                    "q4_token_io_validation_output_norm_copy_bytes_overflow".to_string()
                })?,
                "q4_token_io.validation_output_norm_rows",
            )?;
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err("q4_token_io_validation_output_norm_rows_nonfinite".into());
        }
        Ok(values
            .chunks_exact(hidden_size)
            .map(|row| row.to_vec())
            .collect())
    }

    /// Validation-only Q4 shared-head projection for a row that has already
    /// passed the model-specific final normalization. Qwen MTP owns its own
    /// `mtp.norm`, so routing through `execute_output_head` would normalize
    /// the proposal row a second time and change the architecture.
    #[doc(hidden)]
    pub fn execute_output_projection_from_normalized_host_for_validation(
        &mut self,
        normalized_hidden: &[f32],
    ) -> Result<Q4TokenIoExecutionReceipt, String> {
        let hidden_size = usize::try_from(self.hidden_size)
            .map_err(|_| "q4_token_io_mtp_hidden_size_overflow".to_string())?;
        if normalized_hidden.len() != hidden_size {
            return Err(format!(
                "q4_token_io_mtp_normalized_shape:{}!={hidden_size}",
                normalized_hidden.len()
            ));
        }
        if let Some((index, _)) = normalized_hidden
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(format!(
                "q4_token_io_mtp_normalized_nonfinite:index={index}"
            ));
        }
        self.stream
            .synchronize("q4_token_io_mtp_normalized_host_admission")?;
        let normed_address = self.pointer_address(self.layout.normed_hidden)?;
        copy_host_to_device(
            normed_address as usize as *mut _,
            normalized_hidden.as_ptr().cast(),
            hidden_size
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "q4_token_io_mtp_normalized_bytes_overflow".to_string())?,
            "q4_token_io.mtp_normalized_hidden",
        )?;

        let logits_address = self.pointer_address(self.layout.logits)?;
        let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
        let projection = launch_q4_q6_projection(
            CudaQ4Q6ProjectionExecutionRequest {
                function_table: self.projection_functions,
                plan: self.output_projection_plan,
                payload_device_address: self.output_head_device_address,
                input_device_address: normed_address,
                output_device_address: logits_address,
                stream_address: self.stream.address(),
                alpha: 1.0,
                beta: 0.0,
                q8_activation: self.output_q8_activation_scratch()?,
                q8_activation_ready: false,
                q4_q8_residual_fusion: None,
                role: "mtp_shared_output_head",
                label: "q4_token_io.mtp_shared_output_head",
            },
            &mut observer,
        )
        .map_err(|error| error.to_string())?;
        launch_zero_u64(
            self.token_io_handles,
            self.pointer_address(self.layout.nonfinite_count)?,
            self.stream.address(),
        )?;
        let mut current_values = logits_address;
        let mut current_indices = None;
        let mut current_columns = self.vocab_size;
        let mut stage_index = 0usize;
        let mut topk_stages = Vec::new();
        loop {
            let output_slot = stage_index % 2;
            let output_values = self.pointer_address(self.layout.stage_values[output_slot])?;
            let output_indices = self.pointer_address(self.layout.stage_indices[output_slot])?;
            let receipt = launch_topk_stage(
                self.token_io_handles,
                Q4TopkStageLaunch {
                    input_values_device_address: current_values,
                    input_indices_device_address: current_indices,
                    output_values_device_address: output_values,
                    output_indices_device_address: output_indices,
                    nonfinite_count_device_address: self
                        .pointer_address(self.layout.nonfinite_count)?,
                    rows: 1,
                    input_columns: current_columns,
                    segment_columns: TOPK_SEGMENT_COLUMNS,
                    top_k: u64::from(self.top_k),
                    check_nonfinite: stage_index == 0,
                    stream_address: self.stream.address(),
                },
            )?;
            topk_stages.push(receipt);
            let segments = current_columns.div_ceil(TOPK_SEGMENT_COLUMNS);
            current_values = output_values;
            current_indices = Some(output_indices);
            current_columns = segments
                .checked_mul(u64::from(self.top_k))
                .ok_or_else(|| "q4_token_io_mtp_topk_columns_overflow".to_string())?;
            stage_index = stage_index.saturating_add(1);
            if segments == 1 {
                self.final_values_device_address = output_values;
                self.final_indices_device_address = output_indices;
                break;
            }
            if stage_index > 8 {
                return Err("q4_token_io_mtp_topk_stage_limit".into());
            }
        }
        self.executions = self.executions.saturating_add(1);
        Ok(Q4TokenIoExecutionReceipt {
            embedding_launch: None,
            projection,
            topk_stages,
            final_values_device_address: self.final_values_device_address,
            final_indices_device_address: self.final_indices_device_address,
            full_vocab_size: self.vocab_size,
        })
    }

    /// Validation-only materialization. Production execution keeps the
    /// embedding row device-resident and feeds it directly into the body.
    pub fn materialize_hidden_for_validation(
        &self,
        hidden_device_address: u64,
    ) -> Result<Vec<f32>, String> {
        if hidden_device_address == 0 {
            return Err("q4_token_io_validation_hidden_missing".into());
        }
        self.stream
            .synchronize("q4_token_io_materialize_hidden_validation")?;
        let hidden_len = usize::try_from(self.hidden_size)
            .map_err(|_| "q4_token_io_validation_hidden_overflow".to_string())?;
        let mut hidden = vec![0.0f32; hidden_len];
        copy_device_to_host(
            hidden.as_mut_ptr().cast(),
            hidden_device_address as usize as *const _,
            hidden_len
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "q4_token_io_validation_hidden_bytes_overflow".to_string())?,
            "q4_token_io.validation_hidden",
        )?;
        Ok(hidden)
    }

    /// Validation-only readback of the exact final-normalized row consumed by
    /// the output projection. Qwen MTP uses this same semantic boundary.
    pub fn materialize_output_norm_for_validation(&self) -> Result<Vec<f32>, String> {
        self.materialize_hidden_for_validation(self.pointer_address(self.layout.normed_hidden)?)
    }

    pub fn materialize_selection(&self) -> Result<Q4TokenSelection, String> {
        if self.final_values_device_address == 0 || self.final_indices_device_address == 0 {
            return Err("q4_token_io_selection_not_executed".into());
        }
        self.stream
            .synchronize("q4_token_io_materialize_selection")?;
        let width = self.top_k as usize;
        let mut values = vec![0.0f32; width];
        let mut raw_indices = vec![0i64; width];
        let mut nonfinite_count = 0u64;
        copy_device_to_host(
            values.as_mut_ptr().cast(),
            self.final_values_device_address as usize as *const _,
            width * size_of::<f32>(),
            "q4_token_io.selection_values",
        )?;
        copy_device_to_host(
            raw_indices.as_mut_ptr().cast(),
            self.final_indices_device_address as usize as *const _,
            width * size_of::<i64>(),
            "q4_token_io.selection_indices",
        )?;
        copy_device_to_host(
            (&mut nonfinite_count as *mut u64).cast(),
            self.pointer(self.layout.nonfinite_count)?.cast_const(),
            size_of::<u64>(),
            "q4_token_io.nonfinite_count",
        )?;
        let indices = raw_indices
            .into_iter()
            .map(|index| {
                u32::try_from(index)
                    .ok()
                    .filter(|value| u64::from(*value) < self.vocab_size)
                    .ok_or_else(|| format!("q4_token_io_selection_index_oob:{index}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Q4TokenSelection {
            values,
            indices,
            nonfinite_count,
        })
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.cuda.q4_token_io_session.v1",
            "owner": "lokai_backend_cuda::q4_token_io_session",
            "source_stage": self.source_stage.stage.receipt(),
            "terminal_sources_shared": Arc::strong_count(&self.source_stage) > 1,
            "terminal_source_owner_count": Arc::strong_count(&self.source_stage),
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "top_k": self.top_k,
            "output_projection_mode": self.output_projection_mode(),
            "output_projection_plan": self.output_projection_plan,
            "scratch_bytes": self.layout.bytes,
            "stage_capacity": self.layout.stage_capacity,
            "source_plan_fingerprint_sha256": hex_digest(&self.source_plan_fingerprint_sha256),
            "executions": self.executions,
            "embeddings": self.embeddings,
            "full_vocabulary": true,
            "monolith_callback": false,
            "python_used": false,
            "torch_used": false,
        })
    }

    fn pointer_address(&self, offset: usize) -> Result<u64, String> {
        Ok(self.pointer(offset)? as usize as u64)
    }

    fn output_projection_mode(&self) -> &'static str {
        if self.output_fused_norm_q8_enabled {
            "q8_fused_norm"
        } else if self.output_q8_activation_enabled {
            "q8"
        } else {
            "exact_f32"
        }
    }

    fn output_q8_activation_scratch(&self) -> Result<Option<CudaQ4Q8ActivationScratch>, String> {
        if !self.output_q8_activation_enabled {
            return Ok(None);
        }
        Ok(Some(CudaQ4Q8ActivationScratch {
            values_device_address: self.pointer_address(self.layout.q8_values)?,
            scales_device_address: self.pointer_address(self.layout.q8_scales)?,
            capacity_values: usize::try_from(self.hidden_size)
                .map_err(|_| "q4_token_io_q8_capacity_overflow".to_string())?,
        }))
    }

    fn pointer(&self, offset: usize) -> Result<*mut std::ffi::c_void, String> {
        if offset >= self.scratch.bytes {
            return Err(format!(
                "q4_token_io_scratch_offset:{offset}>={}",
                self.scratch.bytes
            ));
        }
        Ok(unsafe { self.scratch.pointer.cast::<u8>().add(offset).cast() })
    }
}

fn find_source<'a>(
    stage: &'a CudaExactDeviceSourceStage,
    plan_slot: u64,
    role: &str,
) -> Result<&'a crate::exact_device_source::CudaExactDeviceSourceView, String> {
    stage
        .views()
        .iter()
        .find(|view| view.plan_slot == plan_slot)
        .ok_or_else(|| format!("q4_token_io_source_missing:{role}:{plan_slot}"))
}

fn q4_matrix_bytes(rows: u64, columns: u64) -> Result<u64, String> {
    let values = rows
        .checked_mul(columns)
        .ok_or_else(|| "q4_token_io_matrix_values_overflow".to_string())?;
    if values == 0 || values % Q4_BLOCK_VALUES != 0 {
        return Err(format!("q4_token_io_quant_values:{values}"));
    }
    values
        .checked_div(Q4_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q4_BLOCK_BYTES))
        .ok_or_else(|| "q4_token_io_quant_bytes_overflow".to_string())
}

fn validation_scratch_chunk_rows(scratch_values: usize, hidden_size: usize) -> Option<usize> {
    let rows = scratch_values.checked_div(hidden_size).unwrap_or(0);
    (rows > 0).then_some(rows)
}

fn plan_scratch(vocab_size: u64, hidden_size: u64, top_k: u32) -> Result<ScratchLayout, String> {
    let first_segments = vocab_size.div_ceil(TOPK_SEGMENT_COLUMNS);
    let stage_capacity = first_segments
        .checked_mul(u64::from(top_k))
        .ok_or_else(|| "q4_token_io_stage_capacity_overflow".to_string())?;
    let mut cursor = 0usize;
    let mut reserve = |values: u64, element_bytes: usize| -> Result<usize, String> {
        cursor = align_up(cursor, SCRATCH_ALIGNMENT)?;
        let start = cursor;
        let bytes = usize::try_from(values)
            .ok()
            .and_then(|value| value.checked_mul(element_bytes))
            .ok_or_else(|| "q4_token_io_scratch_bytes_overflow".to_string())?;
        cursor = cursor
            .checked_add(bytes)
            .ok_or_else(|| "q4_token_io_scratch_cursor_overflow".to_string())?;
        Ok(start)
    };
    let normed_hidden = reserve(hidden_size, size_of::<f32>())?;
    let q8_values = reserve(hidden_size, size_of::<i8>())?;
    let q8_scales = reserve(hidden_size.div_ceil(32), size_of::<f32>())?;
    let logits = reserve(vocab_size, size_of::<f32>())?;
    let stage_values = [
        reserve(stage_capacity, size_of::<f32>())?,
        reserve(stage_capacity, size_of::<f32>())?,
    ];
    let stage_indices = [
        reserve(stage_capacity, size_of::<i64>())?,
        reserve(stage_capacity, size_of::<i64>())?,
    ];
    let nonfinite_count = reserve(1, size_of::<u64>())?;
    Ok(ScratchLayout {
        normed_hidden,
        q8_values,
        q8_scales,
        logits,
        stage_values,
        stage_indices,
        nonfinite_count,
        stage_capacity,
        bytes: align_up(cursor, SCRATCH_ALIGNMENT)?,
    })
}

fn align_up(value: usize, alignment: usize) -> Result<usize, String> {
    value
        .checked_add(alignment - 1)
        .map(|candidate| candidate & !(alignment - 1))
        .ok_or_else(|| "q4_token_io_alignment_overflow".to_string())
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_terminal_geometry_is_full_vocab_and_bounded() {
        assert_eq!(q4_matrix_bytes(248_320, 5_120).unwrap(), 715_161_600);
        let layout = plan_scratch(248_320, 5_120, 8).unwrap();
        assert_eq!(layout.stage_capacity, 1_944);
        assert!(layout.bytes < 2 * 1024 * 1024);
        assert_eq!(layout.bytes % SCRATCH_ALIGNMENT, 0);
    }

    #[test]
    fn q4_terminal_teacher_trace_scratch_is_bounded_at_topk_256() {
        let layout = plan_scratch(248_320, 5_120, 256).unwrap();
        assert_eq!(layout.stage_capacity, 62_208);
        assert!(layout.bytes < 3 * 1024 * 1024);
        assert_eq!(layout.bytes % SCRATCH_ALIGNMENT, 0);
    }

    #[test]
    fn q4_terminal_projection_policy_selects_exact_pb1_warp_row() {
        let plan = Q4TokenIoProjectionPolicy::exact_pb1_warp_row()
            .plan(248_320, 5_120)
            .unwrap();
        assert_eq!(
            plan.kernel,
            crate::CudaQ4Q6ProjectionKernel::Q4DirectWarpRow
        );
        assert!(plan.q4_warp_row_requested);
        assert!(plan.q4_warp_row_eligible);
        assert!(plan.q4_warp_row_used);

        let reference = Q4TokenIoProjectionPolicy::scalar_reference()
            .plan(248_320, 5_120)
            .unwrap();
        assert_eq!(reference.kernel, crate::CudaQ4Q6ProjectionKernel::Q4Direct);
        assert!(!reference.q4_warp_row_requested);
        assert!(!reference.q4_warp_row_used);

        let q8 = Q4TokenIoProjectionPolicy::q8_pb1_warp_row(128)
            .plan(248_320, 5_120)
            .unwrap();
        assert_eq!(
            q8.kernel,
            crate::CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow
        );
        assert_eq!(q8.threads, 128);
        assert!(q8.q4_warp_row_used);

        let fused = Q4TokenIoProjectionPolicy::q8_fused_norm_pb1_warp_row(128);
        assert!(fused.q8_activation);
        assert!(fused.fused_output_norm_q8);
        assert_eq!(
            fused.plan(248_320, 5_120).unwrap().kernel,
            crate::CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow
        );
    }

    #[test]
    fn validation_output_norm_reuses_full_vocab_scratch_in_bounded_row_chunks() {
        let chunk_rows = validation_scratch_chunk_rows(248_320, 5_120).unwrap();
        assert_eq!(chunk_rows, 48);
        let chunk_lengths = (0..145)
            .step_by(chunk_rows)
            .map(|start| (145 - start).min(chunk_rows))
            .collect::<Vec<_>>();
        assert_eq!(chunk_lengths, vec![48, 48, 48, 1]);
        assert_eq!(validation_scratch_chunk_rows(4_096, 5_120), None);
    }
}
