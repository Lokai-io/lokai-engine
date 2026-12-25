//! Session-owned sources and scratch for one exact Q1 token transaction.

use crate::cuda_session_stream::CudaSessionStream;
use crate::exact_device_source::CudaExactDeviceSourceStage;
use crate::q1_prompt_embedding_contract::{Q1PromptEmbeddingCallV1, Q1_PROMPT_EMBEDDING_ABI_V1};
use crate::q1_prompt_prefill_contract::{
    Q1PromptPrefillCallV1, Q1PromptPrefillReceipt, Q1_PROMPT_PREFILL_ABI_V1,
    Q1_PROMPT_PREFILL_MAX_ROWS,
};
use crate::q1_q8_ffn_contract::Q1_Q8_FFN_HIDDEN_SIZE;
use crate::q1_q8_ffn_runtime::{self, Q1PromptBlockBuffers};
use crate::q1_token_body_contract::{
    Q1TokenBodyComponentResultV1, Q1TokenBodyExecuteCallV1, Q1_TOKEN_BODY_COMPONENT_ABI_V1,
    Q1_TOKEN_BODY_COMPONENT_STATUS_OK, Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
    Q1_TOKEN_BODY_PROJECTION_COUNT,
};
use crate::q1_token_chain_contract::{
    Q1TokenChainCallV1, Q1TokenChainComponentResultV1, Q1_TOKEN_CHAIN_COMPONENT_ABI_V1,
    Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK,
};
use crate::q1_token_chain_profile_contract::{
    Q1TokenChainProfileCallV1, Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1,
    Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM, Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT,
};
use crate::q1_token_execution_contract::{
    Q1TokenExecutionCallV1, Q1TokenExecutionComponentResultV1, Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1,
    Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK,
};
use crate::qwen35_block_tail_runtime::{
    allocate, copy_device_to_host, copy_device_to_pinned_host_async, copy_host_to_device,
    DeviceAllocation,
};
use crate::qwen36_dense_ffn_upload::CudaPinnedHostBuffer;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::sync::Arc;
use std::time::Instant;

const Q1_BLOCK_VALUES: u64 = 128;
const Q1_BLOCK_BYTES: u64 = 18;
const SCRATCH_ALIGNMENT: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1TokenIoSourceSlots {
    pub embedding: u64,
    pub output_norm: u64,
    pub output_head: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q1TokenCheckpoint {
    pub selected_tokens: Vec<u32>,
    pub topk_values: Vec<f32>,
    pub topk_indices: Vec<u32>,
    pub nonfinite_count: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q1TokenSelection {
    pub values: Vec<f32>,
    pub indices: Vec<u32>,
    pub nonfinite_count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScratchLayout {
    normed_hidden: usize,
    stage_values: usize,
    stage_indices: usize,
    output_values: usize,
    output_indices: usize,
    nonfinite_count: usize,
    stage_candidate_capacity: u64,
    bytes: usize,
}

/// Persistent, lineage-ordered readback of an already-submitted output wave.
pub struct Q1TokenSelectionBatch {
    host: Option<CudaPinnedHostBuffer>,
    stream: Arc<CudaSessionStream>,
    layout: ScratchLayout,
    top_k: u32,
    capacity: usize,
    stride: usize,
    in_flight: bool,
    waves: u64,
    rows: u64,
}

impl Q1TokenSelectionBatch {
    pub fn new(sessions: &[Q1TokenIoSession]) -> Result<Self, String> {
        let first = sessions.first().ok_or("q1_selection_batch_empty")?;
        let stride = first
            .layout
            .nonfinite_count
            .checked_add(size_of::<u64>())
            .and_then(|end| end.checked_sub(first.layout.output_values))
            .filter(|bytes| *bytes > 0)
            .ok_or("q1_selection_batch_span_invalid")?;
        let bytes = stride
            .checked_mul(sessions.len())
            .ok_or("q1_selection_batch_bytes_overflow")?;
        Ok(Self {
            host: Some(CudaPinnedHostBuffer::allocate(bytes)?),
            stream: Arc::clone(&first.stream),
            layout: first.layout,
            top_k: first.top_k,
            capacity: sessions.len(),
            stride,
            in_flight: false,
            waves: 0,
            rows: 0,
        })
    }

    pub fn materialize(
        &mut self,
        sessions: &[Q1TokenIoSession],
        active: &[usize],
    ) -> Result<Vec<(usize, Q1TokenSelection)>, String> {
        if self.in_flight
            || active.is_empty()
            || active.len() > self.capacity
            || active.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err("q1_selection_batch_shape_or_pending".into());
        }
        // Validate the entire wave before issuing any asynchronous writes.
        for &row in active {
            let session = sessions.get(row).ok_or("q1_selection_batch_row_oob")?;
            if session.layout != self.layout
                || session.top_k != self.top_k
                || !Arc::ptr_eq(&session.stream, &self.stream)
            {
                return Err("q1_selection_batch_owner_mismatch".into());
            }
        }
        let destination = self
            .host
            .as_mut()
            .ok_or("q1_selection_batch_host_missing")?
            .as_mut_slice()
            .as_mut_ptr();
        self.in_flight = true;
        let submitted = (|| {
            for (slot, &row) in active.iter().enumerate() {
                unsafe {
                    copy_device_to_pinned_host_async(
                        destination.add(slot * self.stride).cast(),
                        sessions[row]
                            .pointer(self.layout.output_values)?
                            .cast_const(),
                        self.stride,
                        self.stream.pointer(),
                    )?;
                }
            }
            Ok::<(), String>(())
        })();
        // Drain even a partially submitted wave before returning an error.
        self.stream.synchronize("q1_selection_batch_complete")?;
        self.in_flight = false;
        submitted?;
        self.waves += 1;
        self.rows += active.len() as u64;
        let host = self
            .host
            .as_ref()
            .expect("retained pinned buffer")
            .as_slice();
        active
            .iter()
            .enumerate()
            .map(|(slot, &row)| {
                decode_selection_span(
                    &host[slot * self.stride..(slot + 1) * self.stride],
                    self.layout,
                    self.top_k,
                )
                .map(|selection| (row, selection))
            })
            .collect()
    }

    pub fn receipt(&self) -> Value {
        json!({
            "waves": self.waves, "rows": self.rows,
            "host_sync_count": self.waves, "async_copy_count": self.rows,
            "repeated_row_syncs_avoided": self.rows.saturating_sub(self.waves),
            "blocking_d2h_copies_avoided": self.rows * 3,
            "pinned_bytes": self.stride * self.capacity,
            "allocations": 1, "lineage_order_preserved": true,
        })
    }
}

impl Drop for Q1TokenSelectionBatch {
    fn drop(&mut self) {
        if self.in_flight
            && self
                .stream
                .synchronize("q1_selection_batch_retire")
                .is_err()
        {
            // A failed device drain must not free storage CUDA may still write.
            std::mem::forget(self.host.take());
        }
    }
}

fn decode_selection_span(
    bytes: &[u8],
    layout: ScratchLayout,
    top_k: u32,
) -> Result<Q1TokenSelection, String> {
    let read = |offset: usize, count: usize| {
        offset
            .checked_sub(layout.output_values)
            .and_then(|start| {
                start
                    .checked_add(count)
                    .and_then(|end| bytes.get(start..end))
            })
            .ok_or_else(|| "q1_selection_batch_span_oob".to_string())
    };
    let values = read(layout.output_values, top_k as usize * size_of::<f32>())?
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
        .collect();
    let indices = read(layout.output_indices, top_k as usize * size_of::<i64>())?
        .chunks_exact(8)
        .map(|chunk| {
            let index = i64::from_ne_bytes(chunk.try_into().unwrap());
            u32::try_from(index).map_err(|_| format!("q1_token_io_selected_index_invalid:{index}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let nonfinite_count = u64::from_ne_bytes(read(layout.nonfinite_count, 8)?.try_into().unwrap());
    Ok(Q1TokenSelection {
        values,
        indices,
        nonfinite_count,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TokenChainProfileIdentity {
    expected_steps: u64,
    chain_plan_fingerprint_sha256: [u8; 32],
}

/// Retains the exact embedding/final-norm/output-head source arena and every
/// output scratch allocation for the complete native model session.
struct Q1TokenIoSharedSourceStage {
    stage: CudaExactDeviceSourceStage,
}

unsafe impl Send for Q1TokenIoSharedSourceStage {}
unsafe impl Sync for Q1TokenIoSharedSourceStage {}

pub struct Q1TokenIoSession {
    source_stage: Arc<Q1TokenIoSharedSourceStage>,
    scratch: DeviceAllocation,
    layout: ScratchLayout,
    embedding_device_address: u64,
    output_norm_device_address: u64,
    output_head_device_address: u64,
    embedding_identity_sha256: [u8; 32],
    vocab_size: u64,
    hidden_size: u64,
    top_k: u32,
    threads: u32,
    rms_epsilon: f32,
    source_plan_fingerprint_sha256: [u8; 32],
    executions: u64,
    output_kernel_launches: u64,
    prompt_embedding_publications: u64,
    continuation_embedding_launches: u64,
    token_chain_profile: Option<TokenChainProfileIdentity>,
    // Rust drops fields in declaration order. The stream must outlive every
    // arena and event whose teardown fences work submitted to that stream.
    stream: Arc<CudaSessionStream>,
}

unsafe impl Send for Q1TokenIoSession {}

impl Q1TokenIoSession {
    #[allow(clippy::too_many_arguments)]
    pub fn bind(
        stream: Arc<CudaSessionStream>,
        source_stage: CudaExactDeviceSourceStage,
        slots: Q1TokenIoSourceSlots,
        vocab_size: u64,
        hidden_size: u64,
        top_k: u32,
        threads: u32,
        rms_epsilon: f32,
    ) -> Result<Self, String> {
        if hidden_size != Q1_Q8_FFN_HIDDEN_SIZE as u64
            || vocab_size == 0
            || !matches!(top_k, 1 | 2)
            || !(32..=1024).contains(&threads)
            || threads % 32 != 0
            || !rms_epsilon.is_finite()
            || rms_epsilon <= 0.0
        {
            return Err(format!(
                "q1_token_io_shape:hidden={hidden_size}:vocab={vocab_size}:top_k={top_k}:threads={threads}:eps={rms_epsilon}"
            ));
        }
        if slots.embedding == slots.output_norm
            || slots.embedding == slots.output_head
            || slots.output_norm == slots.output_head
        {
            return Err("q1_token_io_source_slots_not_unique".into());
        }
        let embedding = source_stage
            .views()
            .iter()
            .find(|view| view.plan_slot == slots.embedding)
            .ok_or_else(|| "q1_token_io_embedding_source_missing".to_string())?;
        let output_norm = source_stage
            .views()
            .iter()
            .find(|view| view.plan_slot == slots.output_norm)
            .ok_or_else(|| "q1_token_io_output_norm_source_missing".to_string())?;
        let output_head = source_stage
            .views()
            .iter()
            .find(|view| view.plan_slot == slots.output_head)
            .ok_or_else(|| "q1_token_io_output_head_source_missing".to_string())?;
        if source_stage.views().len() != 3 {
            return Err(format!(
                "q1_token_io_source_count:{}!=3",
                source_stage.views().len()
            ));
        }
        let quant_bytes = q1_matrix_bytes(vocab_size, hidden_size)?;
        let norm_bytes = hidden_size
            .checked_mul(size_of::<f32>() as u64)
            .ok_or_else(|| "q1_token_io_norm_bytes_overflow".to_string())?;
        if embedding.source_bytes != quant_bytes
            || output_head.source_bytes != quant_bytes
            || output_norm.source_bytes != norm_bytes
        {
            return Err(format!(
                "q1_token_io_source_bytes:embedding={}!={quant_bytes}:norm={}!={norm_bytes}:head={}!={quant_bytes}",
                embedding.source_bytes, output_norm.source_bytes, output_head.source_bytes
            ));
        }
        let layout = plan_scratch(vocab_size, hidden_size, top_k, threads)?;
        let scratch = allocate(layout.bytes, "q1_token_io_session.scratch")?;
        let mut hasher = Sha256::new();
        hasher.update(b"lokai.q1.token-io-source-plan.v1\0");
        for view in [embedding, output_norm, output_head] {
            hasher.update(view.plan_slot.to_le_bytes());
            hasher.update(view.identity_sha256);
            hasher.update(view.source_bytes.to_le_bytes());
        }
        hasher.update(vocab_size.to_le_bytes());
        hasher.update(hidden_size.to_le_bytes());
        hasher.update(top_k.to_le_bytes());
        hasher.update(threads.to_le_bytes());
        let source_plan_fingerprint_sha256 = hasher.finalize().into();
        let embedding_device_address = embedding.device_pointer() as usize as u64;
        let output_norm_device_address = output_norm.device_pointer() as usize as u64;
        let output_head_device_address = output_head.device_pointer() as usize as u64;
        let embedding_identity_sha256 = embedding.identity_sha256;
        Ok(Self {
            source_stage: Arc::new(Q1TokenIoSharedSourceStage {
                stage: source_stage,
            }),
            scratch,
            layout,
            embedding_device_address,
            output_norm_device_address,
            output_head_device_address,
            embedding_identity_sha256,
            vocab_size,
            hidden_size,
            top_k,
            threads,
            rms_epsilon,
            source_plan_fingerprint_sha256,
            executions: 0,
            output_kernel_launches: 0,
            prompt_embedding_publications: 0,
            continuation_embedding_launches: 0,
            token_chain_profile: None,
            stream,
        })
    }

    /// Fork row-local token-I/O scratch while retaining one immutable terminal
    /// source arena for every lineage in a bounded physical wave.
    pub fn fork_shared(&self, scratch_label: &str) -> Result<Self, String> {
        if scratch_label.trim().is_empty() || scratch_label.len() > 256 {
            return Err("q1_token_io_shared_scratch_label_invalid".into());
        }
        Ok(Self {
            source_stage: Arc::clone(&self.source_stage),
            scratch: allocate(self.layout.bytes, scratch_label)?,
            layout: self.layout,
            embedding_device_address: self.embedding_device_address,
            output_norm_device_address: self.output_norm_device_address,
            output_head_device_address: self.output_head_device_address,
            embedding_identity_sha256: self.embedding_identity_sha256,
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            top_k: self.top_k,
            threads: self.threads,
            rms_epsilon: self.rms_epsilon,
            source_plan_fingerprint_sha256: self.source_plan_fingerprint_sha256,
            executions: 0,
            output_kernel_launches: 0,
            prompt_embedding_publications: 0,
            continuation_embedding_launches: 0,
            token_chain_profile: None,
            stream: Arc::clone(&self.stream),
        })
    }

    pub fn embedding_device_address(&self) -> u64 {
        self.embedding_device_address
    }

    pub fn publish_prompt_token(
        &mut self,
        token_id: u32,
        output_hidden_device_address: u64,
    ) -> Result<(), String> {
        let call = Q1PromptEmbeddingCallV1 {
            abi_version: Q1_PROMPT_EMBEDDING_ABI_V1,
            struct_size: size_of::<Q1PromptEmbeddingCallV1>() as u32,
            embedding_payload_device_address: self.embedding_device_address,
            output_hidden_device_address,
            stream_address: self.stream.address(),
            token_id: u64::from(token_id),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            embedding_identity_sha256: self.embedding_identity_sha256,
            reserved: [0; 4],
        };
        unsafe { q1_q8_ffn_runtime::publish_prompt_embedding(&call) }?;
        self.prompt_embedding_publications = self.prompt_embedding_publications.saturating_add(1);
        Ok(())
    }

    pub fn publish_prompt_tokens(
        &mut self,
        token_ids: &[u32],
        output_hidden_rows_device_address: u64,
    ) -> Result<Q1PromptPrefillReceipt, String> {
        let call = Q1PromptPrefillCallV1 {
            abi_version: Q1_PROMPT_PREFILL_ABI_V1,
            struct_size: size_of::<Q1PromptPrefillCallV1>() as u32,
            embedding_payload_device_address: self.embedding_device_address,
            token_ids_host_address: token_ids.as_ptr() as usize as u64,
            output_hidden_rows_device_address,
            stream_address: self.stream.address(),
            row_count: token_ids.len() as u64,
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            embedding_identity_sha256: self.embedding_identity_sha256,
            reserved: [0; 4],
        };
        let receipt = unsafe { q1_q8_ffn_runtime::publish_prompt_embeddings(&call) }?;
        self.prompt_embedding_publications = self
            .prompt_embedding_publications
            .saturating_add(receipt.rows_published);
        Ok(receipt)
    }

    /// Materialize one hidden row only for qualification and parity canaries.
    /// Production token execution keeps this state device-resident.
    pub fn materialize_hidden_for_validation(
        &self,
        hidden_device_address: u64,
    ) -> Result<Vec<f32>, String> {
        if hidden_device_address == 0 {
            return Err("q1_token_io_validation_hidden_address_missing".into());
        }
        self.stream
            .synchronize("q1_token_io_materialize_hidden_validation")?;
        let hidden_len = usize::try_from(self.hidden_size)
            .map_err(|_| "q1_token_io_validation_hidden_size_overflow".to_string())?;
        let mut hidden = vec![0.0f32; hidden_len];
        copy_device_to_host(
            hidden.as_mut_ptr().cast(),
            hidden_device_address as usize as *const _,
            hidden
                .len()
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "q1_token_io_validation_hidden_bytes_overflow".to_string())?,
            "q1_token_io.validation_hidden",
        )?;
        Ok(hidden)
    }

    pub fn materialize_hidden_rows_for_validation(
        &self,
        hidden_rows_device_address: u64,
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        if hidden_rows_device_address == 0 || rows == 0 || rows > Q1_PROMPT_PREFILL_MAX_ROWS {
            return Err(format!(
                "q1_token_io_validation_hidden_rows_invalid:address={hidden_rows_device_address}:rows={rows}"
            ));
        }
        let hidden_size = usize::try_from(self.hidden_size)
            .map_err(|_| "q1_token_io_validation_hidden_size_overflow".to_string())?;
        let value_count = rows
            .checked_mul(hidden_size)
            .ok_or_else(|| "q1_token_io_validation_hidden_rows_overflow".to_string())?;
        self.materialize_f32_values_for_validation(
            hidden_rows_device_address,
            value_count,
            "q1_token_io.validation_hidden_rows",
        )
    }

    pub fn materialize_f32_values_for_validation(
        &self,
        device_address: u64,
        value_count: usize,
        label: &str,
    ) -> Result<Vec<f32>, String> {
        if device_address == 0
            || value_count == 0
            || value_count > Q1_PROMPT_PREFILL_MAX_ROWS * 17_408
        {
            return Err(format!(
                "q1_token_io_validation_values_invalid:address={device_address}:values={value_count}:label={label}"
            ));
        }
        self.stream
            .synchronize("q1_token_io_materialize_f32_values_validation")?;
        let mut values = vec![0.0f32; value_count];
        copy_device_to_host(
            values.as_mut_ptr().cast(),
            device_address as usize as *const _,
            values
                .len()
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "q1_token_io_validation_values_bytes_overflow".to_string())?,
            label,
        )?;
        Ok(values)
    }

    pub fn execute(
        &mut self,
        body_call: &Q1TokenBodyExecuteCallV1,
    ) -> Result<Q1TokenExecutionComponentResultV1, String> {
        let call = self.execution_call(body_call)?;
        let receipt = unsafe { q1_q8_ffn_runtime::execute_token(&call) }?;
        self.executions = self.executions.saturating_add(1);
        self.output_kernel_launches = self
            .output_kernel_launches
            .saturating_add(receipt.output_kernel_launch_count);
        Ok(Q1TokenExecutionComponentResultV1 {
            abi_version: Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenExecutionComponentResultV1>() as u32,
            status: Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK,
            operation: 1,
            body: Q1TokenBodyComponentResultV1 {
                abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
                struct_size: size_of::<Q1TokenBodyComponentResultV1>() as u32,
                status: Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
                operation: 1,
                blocks_executed: receipt.body.blocks_executed,
                linear_blocks_executed: receipt.body.linear_blocks_executed,
                full_blocks_executed: receipt.body.full_blocks_executed,
                cache_rows_after: receipt.body.cache_rows_after,
                elapsed_us: receipt.body.elapsed_us,
                projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
                kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
                completion_count: 1,
                requested_policy_flags: receipt.body.requested_policy_flags,
                effective_policy_flags: receipt.body.effective_policy_flags,
                host_submission_count: receipt.body.host_submission_count,
                graph_capture_count: receipt.body.graph_capture_count,
                graph_launch_count: receipt.body.graph_launch_count,
                graph_node_count: receipt.body.graph_node_count,
                reserved: [0; 2],
            },
            output_kernel_launch_count: receipt.output_kernel_launch_count,
            completion_count: 1,
            stage_candidate_count: receipt.stage_candidate_count,
            selected_token_device_address: receipt.selected_token_device_address,
            elapsed_us: receipt.elapsed_us,
            host_sync_count: 0,
            reserved: [0; 4],
        })
    }

    pub fn execute_exact_prefill(
        &mut self,
        body_call: &Q1TokenBodyExecuteCallV1,
    ) -> Result<Q1TokenExecutionComponentResultV1, String> {
        let call = self.execution_call(body_call)?;
        let body = unsafe { q1_q8_ffn_runtime::execute_exact_prefill_token_body(body_call) }?;
        let (stage_candidate_count, output_elapsed_us) =
            unsafe { q1_q8_ffn_runtime::execute_output_head_only(&call) }?;
        self.executions = self.executions.saturating_add(1);
        let output_kernel_launch_count =
            crate::q1_token_execution_contract::Q1_TOKEN_EXECUTION_OUTPUT_KERNEL_LAUNCH_COUNT;
        self.output_kernel_launches = self
            .output_kernel_launches
            .saturating_add(output_kernel_launch_count);
        Ok(Q1TokenExecutionComponentResultV1 {
            abi_version: Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenExecutionComponentResultV1>() as u32,
            status: Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK,
            operation: 1,
            body: Q1TokenBodyComponentResultV1 {
                abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
                struct_size: size_of::<Q1TokenBodyComponentResultV1>() as u32,
                status: Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
                operation: 1,
                blocks_executed: body.blocks_executed,
                linear_blocks_executed: body.linear_blocks_executed,
                full_blocks_executed: body.full_blocks_executed,
                cache_rows_after: body.cache_rows_after,
                elapsed_us: body.elapsed_us,
                projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
                kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
                completion_count: 1,
                requested_policy_flags: body.requested_policy_flags,
                effective_policy_flags: body.effective_policy_flags,
                host_submission_count: body.host_submission_count,
                graph_capture_count: body.graph_capture_count,
                graph_launch_count: body.graph_launch_count,
                graph_node_count: body.graph_node_count,
                reserved: [0; 2],
            },
            output_kernel_launch_count,
            completion_count: 1,
            stage_candidate_count,
            selected_token_device_address: call.output_indices_device_address,
            elapsed_us: body.elapsed_us.saturating_add(output_elapsed_us),
            host_sync_count: 0,
            reserved: [0; 4],
        })
    }

    /// Execute a complete exact prompt matrix, then project only its final row
    /// through the resident output head. The body call is cloned locally so
    /// the stable token ABI can describe the final row without mutating the
    /// session's PB1 decode plan.
    pub fn execute_exact_prefill_batch(
        &mut self,
        body_call: &Q1TokenBodyExecuteCallV1,
        prompt_rows: usize,
        buffers: &[Q1PromptBlockBuffers],
    ) -> Result<Q1TokenExecutionComponentResultV1, String> {
        if prompt_rows == 0 || prompt_rows > Q1_PROMPT_PREFILL_MAX_ROWS {
            return Err(format!(
                "q1_token_io_prefill_batch_rows_invalid:{prompt_rows}"
            ));
        }
        let started = Instant::now();
        let body_started = Instant::now();
        let output_rows_device_address = unsafe {
            q1_q8_ffn_runtime::execute_prompt_body_exact_prefill_batch(
                body_call,
                prompt_rows,
                buffers,
            )
        }?;
        let body_elapsed_us = body_started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let expected_output_address = buffers
            .last()
            .map(|buffers| buffers.output_device_address)
            .ok_or_else(|| "q1_token_io_prefill_batch_buffers_missing".to_string())?;
        if output_rows_device_address != expected_output_address {
            return Err(format!(
                "q1_token_io_prefill_batch_output_changed:{output_rows_device_address}!={expected_output_address}"
            ));
        }
        let last_row_offset = prompt_rows
            .checked_sub(1)
            .and_then(|row| row.checked_mul(self.hidden_size as usize))
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .ok_or_else(|| "q1_token_io_prefill_batch_last_row_overflow".to_string())?;
        let final_hidden_device_address = output_rows_device_address
            .checked_add(last_row_offset as u64)
            .ok_or_else(|| "q1_token_io_prefill_batch_last_row_address_overflow".to_string())?;
        let mut output_body_call = *body_call;
        output_body_call.final_hidden_device_address = final_hidden_device_address;
        if !output_body_call.is_well_formed() {
            return Err("q1_token_io_prefill_batch_body_call_invalid".into());
        }
        let output_call = self.execution_call(&output_body_call)?;
        let (stage_candidate_count, _output_elapsed_us) =
            unsafe { q1_q8_ffn_runtime::execute_output_head_only(&output_call) }?;
        let cache_rows_after = body_call
            .cache_rows_before
            .checked_add(prompt_rows as u64)
            .ok_or_else(|| "q1_token_io_prefill_batch_cache_rows_overflow".to_string())?;
        self.executions = self.executions.saturating_add(1);
        let output_kernel_launch_count =
            crate::q1_token_execution_contract::Q1_TOKEN_EXECUTION_OUTPUT_KERNEL_LAUNCH_COUNT;
        self.output_kernel_launches = self
            .output_kernel_launches
            .saturating_add(output_kernel_launch_count);
        Ok(Q1TokenExecutionComponentResultV1 {
            abi_version: Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenExecutionComponentResultV1>() as u32,
            status: Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK,
            operation: 1,
            body: Q1TokenBodyComponentResultV1 {
                abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
                struct_size: size_of::<Q1TokenBodyComponentResultV1>() as u32,
                status: Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
                operation: 1,
                blocks_executed: crate::q1_token_body_contract::Q1_TOKEN_BODY_BLOCK_COUNT,
                linear_blocks_executed:
                    crate::q1_token_body_contract::Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
                full_blocks_executed: crate::q1_token_body_contract::Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
                cache_rows_after,
                elapsed_us: body_elapsed_us,
                projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
                kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
                completion_count: 1,
                requested_policy_flags: body_call.execution_policy_flags,
                effective_policy_flags: body_call.execution_policy_flags,
                host_submission_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
                graph_capture_count: 0,
                graph_launch_count: 0,
                graph_node_count: 0,
                reserved: [0; 2],
            },
            output_kernel_launch_count,
            completion_count: 1,
            stage_candidate_count,
            selected_token_device_address: output_call.output_indices_device_address,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            host_sync_count: 0,
            reserved: [0; 4],
        })
    }

    /// Project the terminal row of a prompt body that was executed by an
    /// external prompt-wide owner. The caller owns block traversal and exact
    /// recurrent/KV mutation; this method owns only the production output
    /// head and the typed terminal receipt used to commit session authority.
    pub fn execute_prefilled_prompt_output(
        &mut self,
        body_call: &Q1TokenBodyExecuteCallV1,
        prompt_rows: usize,
        final_hidden_device_address: u64,
        body_elapsed_us: u64,
        host_submission_count: u64,
    ) -> Result<Q1TokenExecutionComponentResultV1, String> {
        if prompt_rows == 0 || final_hidden_device_address == 0 || host_submission_count == 0 {
            return Err(format!(
                "q1_token_io_prefilled_output_invalid:rows={prompt_rows}:hidden={final_hidden_device_address}:submissions={host_submission_count}"
            ));
        }
        let cache_rows_after = body_call
            .cache_rows_before
            .checked_add(prompt_rows as u64)
            .ok_or_else(|| "q1_token_io_prefilled_output_cache_rows_overflow".to_string())?;
        let mut output_body_call = *body_call;
        output_body_call.final_hidden_device_address = final_hidden_device_address;
        if !output_body_call.is_well_formed() {
            return Err("q1_token_io_prefilled_output_body_call_invalid".into());
        }
        let output_call = self.execution_call(&output_body_call)?;
        let (stage_candidate_count, output_elapsed_us) =
            unsafe { q1_q8_ffn_runtime::execute_output_head_only(&output_call) }?;
        self.executions = self.executions.saturating_add(1);
        let output_kernel_launch_count =
            crate::q1_token_execution_contract::Q1_TOKEN_EXECUTION_OUTPUT_KERNEL_LAUNCH_COUNT;
        self.output_kernel_launches = self
            .output_kernel_launches
            .saturating_add(output_kernel_launch_count);
        Ok(Q1TokenExecutionComponentResultV1 {
            abi_version: Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenExecutionComponentResultV1>() as u32,
            status: Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK,
            operation: 1,
            body: Q1TokenBodyComponentResultV1 {
                abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
                struct_size: size_of::<Q1TokenBodyComponentResultV1>() as u32,
                status: Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
                operation: 1,
                blocks_executed: crate::q1_token_body_contract::Q1_TOKEN_BODY_BLOCK_COUNT,
                linear_blocks_executed:
                    crate::q1_token_body_contract::Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
                full_blocks_executed: crate::q1_token_body_contract::Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
                cache_rows_after,
                elapsed_us: body_elapsed_us,
                projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
                // The stable body ABI reports one logical 64-block body. The
                // generic prefill receipt carries physical per-tile launches.
                kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
                completion_count: 1,
                requested_policy_flags: body_call.execution_policy_flags,
                effective_policy_flags: body_call.execution_policy_flags,
                host_submission_count,
                graph_capture_count: 0,
                graph_launch_count: 0,
                graph_node_count: 0,
                reserved: [0; 2],
            },
            output_kernel_launch_count,
            completion_count: 1,
            stage_candidate_count,
            selected_token_device_address: output_call.output_indices_device_address,
            elapsed_us: body_elapsed_us.saturating_add(output_elapsed_us),
            host_sync_count: 0,
            reserved: [0; 4],
        })
    }

    pub fn arm_prompt_prefill_profile(&self) -> Result<(), String> {
        unsafe {
            q1_q8_ffn_runtime::arm_prompt_prefill_profile(
                self.stream.address(),
                crate::q1_token_body_contract::Q1_TOKEN_BODY_BLOCK_COUNT,
            )
        }
    }

    pub fn collect_prompt_prefill_profile(
        &self,
    ) -> Result<q1_q8_ffn_runtime::Q1PromptPrefillProfileReceipt, String> {
        unsafe { q1_q8_ffn_runtime::collect_prompt_prefill_profile(self.stream.address()) }
    }

    pub fn materialize_topk(&self) -> Result<(Vec<f32>, Vec<i64>, u64), String> {
        self.stream.synchronize("q1_token_io_materialize")?;
        let mut values = vec![0.0f32; self.top_k as usize];
        let mut indices = vec![0i64; self.top_k as usize];
        let mut nonfinite = 0u64;
        copy_device_to_host(
            values.as_mut_ptr().cast(),
            self.pointer(self.layout.output_values)?.cast_const(),
            values.len() * size_of::<f32>(),
            "q1_token_io.values",
        )?;
        copy_device_to_host(
            indices.as_mut_ptr().cast(),
            self.pointer(self.layout.output_indices)?.cast_const(),
            indices.len() * size_of::<i64>(),
            "q1_token_io.indices",
        )?;
        copy_device_to_host(
            (&mut nonfinite as *mut u64).cast(),
            self.pointer(self.layout.nonfinite_count)?.cast_const(),
            size_of::<u64>(),
            "q1_token_io.nonfinite",
        )?;
        Ok((values, indices, nonfinite))
    }

    /// Validation/training-only readback of the exact normalized hidden row
    /// consumed by the production Q1 output projection.
    pub fn materialize_output_norm_for_validation(&self) -> Result<Vec<f32>, String> {
        self.stream
            .synchronize("q1_token_io_materialize_output_norm_validation")?;
        let hidden_len = usize::try_from(self.hidden_size)
            .map_err(|_| "q1_token_io_validation_hidden_overflow".to_string())?;
        let mut hidden = vec![0.0f32; hidden_len];
        copy_device_to_host(
            hidden.as_mut_ptr().cast(),
            self.pointer(self.layout.normed_hidden)?.cast_const(),
            hidden_len
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "q1_token_io_validation_hidden_bytes_overflow".to_string())?,
            "q1_token_io.validation_output_norm",
        )?;
        Ok(hidden)
    }

    /// Validation-only projection for an already-normalized host row. The
    /// private adapter canary uses this after applying its low-rank residual;
    /// normal token execution never introduces this D2H/H2D boundary.
    pub fn project_normalized_host_for_adapter_canary(
        &self,
        body_call: &Q1TokenBodyExecuteCallV1,
        normalized_hidden: &[f32],
    ) -> Result<(Vec<f32>, Vec<i64>, u64), String> {
        let hidden_len = usize::try_from(self.hidden_size)
            .map_err(|_| "q1_token_io_adapter_hidden_size_overflow".to_string())?;
        if normalized_hidden.len() != hidden_len {
            return Err(format!(
                "q1_token_io_adapter_hidden_shape:{}!={hidden_len}",
                normalized_hidden.len()
            ));
        }
        if let Some((index, _)) = normalized_hidden
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(format!("q1_token_io_adapter_hidden_nonfinite:{index}"));
        }
        self.stream
            .synchronize("q1_token_io_adapter_host_admission")?;
        copy_host_to_device(
            self.pointer(self.layout.normed_hidden)?,
            normalized_hidden.as_ptr().cast(),
            hidden_len
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| "q1_token_io_adapter_hidden_bytes_overflow".to_string())?,
            "q1_token_io.adapter_normalized_hidden",
        )?;
        let call = self.execution_call(body_call)?;
        unsafe { q1_q8_ffn_runtime::execute_output_projection_from_normalized(&call) }?;
        self.materialize_topk()
    }

    /// Project one already-computed hidden row through the production output
    /// norm and Q1 head without mutating normal token-session accounting.
    pub fn project_hidden_for_validation(
        &self,
        body_call: &Q1TokenBodyExecuteCallV1,
        hidden_device_address: u64,
    ) -> Result<(Vec<f32>, Vec<i64>, u64), String> {
        if hidden_device_address == 0 {
            return Err("q1_token_io_validation_hidden_missing".into());
        }
        let mut output_body_call = *body_call;
        output_body_call.final_hidden_device_address = hidden_device_address;
        if !output_body_call.is_well_formed() {
            return Err("q1_token_io_validation_body_call_invalid".into());
        }
        let output_call = self.execution_call(&output_body_call)?;
        unsafe { q1_q8_ffn_runtime::execute_output_head_only(&output_call) }?;
        self.materialize_topk()
    }

    /// Submit output norm/head/top-k for an already-computed row without a
    /// host wait. A row-set owner can submit every active lineage first and
    /// materialize selections only after the complete terminal wave is queued.
    pub fn submit_output_head(
        &mut self,
        body_call: &Q1TokenBodyExecuteCallV1,
        hidden_device_address: u64,
    ) -> Result<(), String> {
        if hidden_device_address == 0 {
            return Err("q1_token_io_output_hidden_missing".into());
        }
        let mut output_body_call = *body_call;
        output_body_call.final_hidden_device_address = hidden_device_address;
        if !output_body_call.is_well_formed() {
            return Err("q1_token_io_output_body_call_invalid".into());
        }
        let output_call = self.execution_call(&output_body_call)?;
        unsafe { q1_q8_ffn_runtime::execute_output_head_only(&output_call) }?;
        self.executions = self.executions.saturating_add(1);
        self.output_kernel_launches = self.output_kernel_launches.saturating_add(
            crate::q1_token_execution_contract::Q1_TOKEN_EXECUTION_OUTPUT_KERNEL_LAUNCH_COUNT,
        );
        Ok(())
    }

    pub fn materialize_selection(&self) -> Result<Q1TokenSelection, String> {
        let (values, indices, nonfinite_count) = self.materialize_topk()?;
        let indices = indices
            .into_iter()
            .map(|index| {
                u32::try_from(index)
                    .map_err(|_| format!("q1_token_io_selected_index_invalid:{index}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Q1TokenSelection {
            values,
            indices,
            nonfinite_count,
        })
    }

    pub fn execute_chain(
        &mut self,
        body_call: &Q1TokenBodyExecuteCallV1,
        requested_steps: u64,
    ) -> Result<Q1TokenChainComponentResultV1, String> {
        let token_call = self.execution_call(body_call)?;
        let chain_plan_fingerprint_sha256 =
            self.chain_plan_fingerprint(body_call.token_plan_fingerprint_sha256);
        let call = Q1TokenChainCallV1 {
            abi_version: Q1_TOKEN_CHAIN_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenChainCallV1>() as u32,
            token_execution_call_address: &token_call as *const _ as usize as u64,
            embedding_payload_device_address: self.embedding_device_address,
            stream_address: self.stream.address(),
            cache_rows_before: body_call.cache_rows_before,
            requested_steps,
            history_capacity_steps: requested_steps,
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            chain_plan_fingerprint_sha256,
            reserved: [0; 6],
        };
        if !call.is_well_formed() {
            return Err("q1_token_io_chain_call_invalid".into());
        }
        let receipt = unsafe { q1_q8_ffn_runtime::execute_token_chain(&call) }?;
        self.executions = self.executions.saturating_add(receipt.physical_steps);
        self.output_kernel_launches = self
            .output_kernel_launches
            .saturating_add(receipt.output_kernel_launch_count);
        self.continuation_embedding_launches = self
            .continuation_embedding_launches
            .saturating_add(receipt.continuation_kernel_launch_count);
        Ok(Q1TokenChainComponentResultV1 {
            abi_version: Q1_TOKEN_CHAIN_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenChainComponentResultV1>() as u32,
            status: Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK,
            operation: 1,
            physical_steps: receipt.physical_steps,
            cache_rows_after: receipt.cache_rows_after,
            token_execution_count: receipt.token_execution_count,
            output_kernel_launch_count: receipt.output_kernel_launch_count,
            continuation_kernel_launch_count: receipt.continuation_kernel_launch_count,
            host_submission_count: receipt.host_submission_count,
            host_sync_count: 0,
            selected_token_history_device_address: receipt.selected_token_history_device_address,
            selected_token_history_count: receipt.selected_token_history_count,
            selected_token_history_capacity: receipt.selected_token_history_capacity,
            selected_token_device_address: receipt.selected_token_device_address,
            elapsed_us: receipt.elapsed_us,
            reserved: [0; 4],
        })
    }

    pub fn arm_token_chain_profile(
        &mut self,
        body_call: &Q1TokenBodyExecuteCallV1,
        expected_steps: u64,
    ) -> Result<(), String> {
        if self.token_chain_profile.is_some() {
            return Err("q1_token_io_chain_profile_already_armed".into());
        }
        let identity = TokenChainProfileIdentity {
            expected_steps,
            chain_plan_fingerprint_sha256: self
                .chain_plan_fingerprint(body_call.token_plan_fingerprint_sha256),
        };
        let call = Q1TokenChainProfileCallV1 {
            abi_version: Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenChainProfileCallV1>() as u32,
            operation: Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM,
            reserved_u32: 0,
            stream_address: self.stream.address(),
            expected_steps,
            chain_plan_fingerprint_sha256: identity.chain_plan_fingerprint_sha256,
            reserved: [0; 6],
        };
        unsafe { q1_q8_ffn_runtime::execute_token_chain_profile(&call) }?;
        self.token_chain_profile = Some(identity);
        Ok(())
    }

    pub fn collect_token_chain_profile(
        &mut self,
    ) -> Result<q1_q8_ffn_runtime::Q1TokenChainProfileReceipt, String> {
        let identity = self
            .token_chain_profile
            .ok_or_else(|| "q1_token_io_chain_profile_not_armed".to_string())?;
        let call = Q1TokenChainProfileCallV1 {
            abi_version: Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenChainProfileCallV1>() as u32,
            operation: Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT,
            reserved_u32: 0,
            stream_address: self.stream.address(),
            expected_steps: identity.expected_steps,
            chain_plan_fingerprint_sha256: identity.chain_plan_fingerprint_sha256,
            reserved: [0; 6],
        };
        let receipt = unsafe { q1_q8_ffn_runtime::execute_token_chain_profile(&call) }?;
        self.token_chain_profile = None;
        Ok(receipt)
    }

    pub fn materialize_token_history(
        &self,
        result: &Q1TokenChainComponentResultV1,
    ) -> Result<Vec<u32>, String> {
        if !result.is_well_formed(1)
            || result.status != Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK
            || result.selected_token_history_count == 0
            || result.selected_token_history_count > result.selected_token_history_capacity
        {
            return Err("q1_token_io_chain_result_invalid".into());
        }
        self.stream.synchronize("q1_token_io_materialize_history")?;
        let count = usize::try_from(result.selected_token_history_count)
            .map_err(|_| "q1_token_io_history_count_overflow".to_string())?;
        let mut device_tokens = vec![0i64; count];
        copy_device_to_host(
            device_tokens.as_mut_ptr().cast(),
            result.selected_token_history_device_address as usize as *const _,
            count
                .checked_mul(size_of::<i64>())
                .ok_or_else(|| "q1_token_io_history_bytes_overflow".to_string())?,
            "q1_token_io.history",
        )?;
        device_tokens
            .into_iter()
            .map(|token| {
                u32::try_from(token)
                    .ok()
                    .filter(|value| u64::from(*value) < self.vocab_size)
                    .ok_or_else(|| format!("q1_token_io_history_token_oob:{token}"))
            })
            .collect()
    }

    /// Materialize the Warden token checkpoint and its optional top-k evidence
    /// after one stream fence. This avoids turning audit capture into a second
    /// host-visible synchronization for every generated token.
    pub fn materialize_checkpoint(
        &self,
        result: &Q1TokenChainComponentResultV1,
        trace_width: u32,
    ) -> Result<Q1TokenCheckpoint, String> {
        if !result.is_well_formed(1)
            || result.status != Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK
            || result.selected_token_history_count == 0
            || result.selected_token_history_count > result.selected_token_history_capacity
            || trace_width > self.top_k
        {
            return Err("q1_token_io_checkpoint_invalid".into());
        }
        self.stream
            .synchronize("q1_token_io_materialize_checkpoint")?;
        let count = usize::try_from(result.selected_token_history_count)
            .map_err(|_| "q1_token_io_checkpoint_count_overflow".to_string())?;
        let mut device_tokens = vec![0i64; count];
        copy_device_to_host(
            device_tokens.as_mut_ptr().cast(),
            result.selected_token_history_device_address as usize as *const _,
            count
                .checked_mul(size_of::<i64>())
                .ok_or_else(|| "q1_token_io_checkpoint_bytes_overflow".to_string())?,
            "q1_token_io.checkpoint_history",
        )?;
        let selected_tokens = device_tokens
            .into_iter()
            .map(|token| {
                u32::try_from(token)
                    .ok()
                    .filter(|value| u64::from(*value) < self.vocab_size)
                    .ok_or_else(|| format!("q1_token_io_checkpoint_token_oob:{token}"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        if trace_width == 0 {
            return Ok(Q1TokenCheckpoint {
                selected_tokens,
                topk_values: Vec::new(),
                topk_indices: Vec::new(),
                nonfinite_count: 0,
            });
        }
        let width = trace_width as usize;
        let mut topk_values = vec![0.0f32; width];
        let mut device_indices = vec![0i64; width];
        let mut nonfinite_count = 0u64;
        copy_device_to_host(
            topk_values.as_mut_ptr().cast(),
            self.pointer(self.layout.output_values)?.cast_const(),
            width * size_of::<f32>(),
            "q1_token_io.checkpoint_values",
        )?;
        copy_device_to_host(
            device_indices.as_mut_ptr().cast(),
            self.pointer(self.layout.output_indices)?.cast_const(),
            width * size_of::<i64>(),
            "q1_token_io.checkpoint_indices",
        )?;
        copy_device_to_host(
            (&mut nonfinite_count as *mut u64).cast(),
            self.pointer(self.layout.nonfinite_count)?.cast_const(),
            size_of::<u64>(),
            "q1_token_io.checkpoint_nonfinite",
        )?;
        let topk_indices = device_indices
            .into_iter()
            .map(|token| {
                u32::try_from(token)
                    .ok()
                    .filter(|value| u64::from(*value) < self.vocab_size)
                    .ok_or_else(|| format!("q1_token_io_checkpoint_topk_oob:{token}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if topk_indices.first() != selected_tokens.last() {
            return Err("q1_token_io_checkpoint_selected_token_mismatch".into());
        }
        Ok(Q1TokenCheckpoint {
            selected_tokens,
            topk_values,
            topk_indices,
            nonfinite_count,
        })
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.cuda.q1_token_io_session.v1",
            "owner": "lokai_backend_cuda::q1_token_io_session",
            "source_stage": self.source_stage.stage.receipt(),
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "top_k": self.top_k,
            "threads": self.threads,
            "stage_candidate_capacity": self.layout.stage_candidate_capacity,
            "scratch_bytes": self.layout.bytes,
            "source_plan_fingerprint_sha256": hex_digest(&self.source_plan_fingerprint_sha256),
            "executions": self.executions,
            "output_kernel_launches": self.output_kernel_launches,
            "prompt_embedding_publications": self.prompt_embedding_publications,
            "continuation_embedding_launches": self.continuation_embedding_launches,
            "monolith_callback": false,
            "torch_used": false,
        })
    }

    pub fn execution_count(&self) -> u64 {
        self.executions
    }

    pub fn prompt_embedding_publication_count(&self) -> u64 {
        self.prompt_embedding_publications
    }

    pub fn continuation_embedding_launch_count(&self) -> u64 {
        self.continuation_embedding_launches
    }

    fn execution_call(
        &self,
        body_call: &Q1TokenBodyExecuteCallV1,
    ) -> Result<Q1TokenExecutionCallV1, String> {
        let call = Q1TokenExecutionCallV1 {
            abi_version: Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenExecutionCallV1>() as u32,
            token_body_call_address: body_call as *const _ as usize as u64,
            output_norm_device_address: self.output_norm_device_address,
            output_weight_payload_device_address: self.output_head_device_address,
            normed_hidden_device_address: self.pointer_address(self.layout.normed_hidden)?,
            stage_values_device_address: self.pointer_address(self.layout.stage_values)?,
            stage_indices_device_address: self.pointer_address(self.layout.stage_indices)?,
            output_values_device_address: self.pointer_address(self.layout.output_values)?,
            output_indices_device_address: self.pointer_address(self.layout.output_indices)?,
            nonfinite_count_device_address: self.pointer_address(self.layout.nonfinite_count)?,
            stream_address: self.stream.address(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            top_k: self.top_k,
            threads: self.threads,
            stage_candidate_capacity: self.layout.stage_candidate_capacity,
            rms_epsilon: self.rms_epsilon,
            reserved_u32: 0,
            output_plan_fingerprint_sha256: self.source_plan_fingerprint_sha256,
            reserved: [0; 4],
        };
        if !call.is_well_formed() {
            return Err("q1_token_io_execution_call_invalid".into());
        }
        Ok(call)
    }

    fn chain_plan_fingerprint(&self, token_plan_fingerprint_sha256: [u8; 32]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"lokai.q1.token-io-chain.v1\0");
        hasher.update(token_plan_fingerprint_sha256);
        hasher.update(self.source_plan_fingerprint_sha256);
        hasher.update(self.vocab_size.to_le_bytes());
        hasher.update(self.hidden_size.to_le_bytes());
        hasher.finalize().into()
    }

    fn pointer_address(&self, offset: usize) -> Result<u64, String> {
        Ok(self.pointer(offset)? as usize as u64)
    }

    fn pointer(&self, offset: usize) -> Result<*mut std::ffi::c_void, String> {
        if offset >= self.scratch.bytes {
            return Err(format!(
                "q1_token_io_scratch_offset:{offset}>={}",
                self.scratch.bytes
            ));
        }
        Ok(unsafe { self.scratch.pointer.cast::<u8>().add(offset).cast() })
    }
}

fn q1_matrix_bytes(rows: u64, columns: u64) -> Result<u64, String> {
    if columns == 0 || columns % Q1_BLOCK_VALUES != 0 {
        return Err(format!("q1_token_io_quant_columns:{columns}"));
    }
    rows.checked_mul(columns / Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .ok_or_else(|| "q1_token_io_quant_bytes_overflow".to_string())
}

fn plan_scratch(
    vocab_size: u64,
    hidden_size: u64,
    top_k: u32,
    threads: u32,
) -> Result<ScratchLayout, String> {
    let warps = u64::from(threads / 32);
    let stage_candidate_capacity = vocab_size
        .div_ceil(warps)
        .checked_mul(u64::from(top_k))
        .ok_or_else(|| "q1_token_io_stage_capacity_overflow".to_string())?;
    let mut cursor = 0usize;
    let mut reserve = |values: u64, element_bytes: usize| -> Result<usize, String> {
        cursor = align_up(cursor, SCRATCH_ALIGNMENT)?;
        let start = cursor;
        let bytes = usize::try_from(values)
            .ok()
            .and_then(|value| value.checked_mul(element_bytes))
            .ok_or_else(|| "q1_token_io_scratch_bytes_overflow".to_string())?;
        cursor = cursor
            .checked_add(bytes)
            .ok_or_else(|| "q1_token_io_scratch_cursor_overflow".to_string())?;
        Ok(start)
    };
    let normed_hidden = reserve(hidden_size, size_of::<f32>())?;
    let stage_values = reserve(stage_candidate_capacity, size_of::<f32>())?;
    let stage_indices = reserve(stage_candidate_capacity, size_of::<i64>())?;
    let output_values = reserve(u64::from(top_k), size_of::<f32>())?;
    let output_indices = reserve(u64::from(top_k), size_of::<i64>())?;
    let nonfinite_count = reserve(1, size_of::<u64>())?;
    Ok(ScratchLayout {
        normed_hidden,
        stage_values,
        stage_indices,
        output_values,
        output_indices,
        nonfinite_count,
        stage_candidate_capacity,
        bytes: align_up(cursor, SCRATCH_ALIGNMENT)?,
    })
}

fn align_up(value: usize, alignment: usize) -> Result<usize, String> {
    value
        .checked_add(alignment - 1)
        .map(|next| next & !(alignment - 1))
        .ok_or_else(|| "q1_token_io_alignment_overflow".to_string())
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_selection_decodes_only_the_exact_topk_fields() {
        let layout = plan_scratch(248_320, 5_120, 2, 1024).unwrap();
        let mut span = vec![0xcd; layout.nonfinite_count + 8 - layout.output_values];
        span[..8].copy_from_slice(&[1.25f32.to_ne_bytes(), (-0.0f32).to_ne_bytes()].concat());
        let indices = layout.output_indices - layout.output_values;
        span[indices..indices + 16]
            .copy_from_slice(&[248046i64.to_ne_bytes(), 123i64.to_ne_bytes()].concat());
        let count = layout.nonfinite_count - layout.output_values;
        span[count..count + 8].copy_from_slice(&7u64.to_ne_bytes());
        let result = decode_selection_span(&span, layout, 2).unwrap();
        assert_eq!(result.indices, vec![248046, 123]);
        assert_eq!(result.values[0].to_bits(), 1.25f32.to_bits());
        assert_eq!(result.values[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(result.nonfinite_count, 7);
        assert!(decode_selection_span(&span[..span.len() - 1], layout, 2).is_err());
        span[indices..indices + 8].copy_from_slice(&(-1i64).to_ne_bytes());
        assert!(decode_selection_span(&span, layout, 2).is_err());
    }

    #[test]
    fn scratch_layout_matches_full_vocabulary_candidate_geometry() {
        let layout = plan_scratch(248_320, 5_120, 2, 256).unwrap();
        assert_eq!(layout.stage_candidate_capacity, 62_080);
        assert!(layout.bytes < 1024 * 1024);
        assert_eq!(layout.bytes % SCRATCH_ALIGNMENT, 0);
    }

    #[test]
    fn q1_matrix_bytes_are_exact_for_bonsai_embedding() {
        assert_eq!(q1_matrix_bytes(248_320, 5_120).unwrap(), 178_790_400);
        assert!(q1_matrix_bytes(1, 5_121).is_err());
    }
}
