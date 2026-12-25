//! Bounded physical row waves for the modular Qwen Q4 cached token body.

use crate::{
    DenseTensorRolePlan, Qwen35PackedBlockSources, Qwen35Q4AttentionInputMode,
    Qwen35Q4ComponentBinding, Qwen35Q4CudaBackendBinding, Qwen35Q4InputRmsNormMode,
    Qwen35Q4PrefixStateCheckpoint, Qwen35Q4TokenBodyBuilder, Qwen35Q4TokenBodyRuntime,
};
use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
use lokai_backend_cuda::exact_source_pipeline::CudaExactSourceStage;
use lokai_backend_cuda::q4_prompt_batch_contract::{
    Q4PromptBatchExecuteCallV1, Q4PromptBatchResultV1, Q4_PROMPT_BATCH_ABI_V1,
};
use lokai_backend_cuda::q4_prompt_body_contract::{
    Q4PromptBlockBuffersV1, Q4PromptBodyExecuteCallV1, Q4_PROMPT_BODY_COMPONENT_ABI_V1,
};
use lokai_backend_cuda::q4_row_set_body_contract::{
    Q4RowSetBodyComponentResultV1, Q4RowSetBodyExecuteCallV1, Q4_ROW_SET_BODY_COMPONENT_ABI_V1,
    Q4_ROW_SET_BODY_MAX_ROWS, Q4_ROW_SET_BODY_MIN_ROWS, Q4_ROW_SET_BODY_ORDER_BLOCK_MAJOR,
    Q4_ROW_SET_BODY_PHYSICAL_TAIL_NONE, Q4_ROW_SET_BODY_PHYSICAL_TAIL_Q8_PB4,
};
use lokai_backend_cuda::q4_token_body_contract::{
    Q4TokenBodyExecuteCallV1, Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED,
};
use lokai_backend_cuda::q4_token_body_session::{
    Q4TokenBodyExecutionReceipt, Q4TokenBodyPreparedExecution, Q4TokenBodyPreparedPromptExecution,
};
use lokai_backend_cuda::q4_token_io_session::Q4TokenIoSession;
use lokai_backend_cuda::qwen35_resident_chunk_runtime::Qwen35ResidentChunkArena;
use lokai_backend_cuda::CudaQ4Q6ProjectionKernel;
use lokai_runtime_core::MlfSourceCatalog;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::sync::Arc;

const BLOCK_COUNT: usize = 64;
const HIDDEN_SIZE: usize = 5_120;
const PROJECTION_VALUES_PER_ROW: usize = 16_480;
const CORE_VALUES_PER_ROW: usize = 6_144;
const INTERMEDIATE_SIZE: usize = 17_408;

pub struct Qwen35Q4RowSetBodyBuilder {
    stream: Arc<CudaSessionStream>,
    tensor_role_plan_fingerprint_sha256: [u8; 32],
    backend: Arc<Qwen35Q4CudaBackendBinding>,
    builders: Vec<Qwen35Q4TokenBodyBuilder>,
    next_block: usize,
}

impl Qwen35Q4RowSetBodyBuilder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        row_count: usize,
        cache_capacity_rows: u64,
        projection_threads: u32,
        rope_theta: f32,
        input_rms_norm_mode: Qwen35Q4InputRmsNormMode,
        attention_input_mode: Qwen35Q4AttentionInputMode,
        backend: Qwen35Q4CudaBackendBinding,
        components: Qwen35Q4ComponentBinding,
    ) -> Result<Self, String> {
        if !(Q4_ROW_SET_BODY_MIN_ROWS as usize..=Q4_ROW_SET_BODY_MAX_ROWS as usize)
            .contains(&row_count)
        {
            return Err(format!("qwen35_q4_row_set_width:{row_count}"));
        }
        let tensor_role_plan_fingerprint_sha256 = role_plan.fingerprint_sha256;
        let backend = Arc::new(backend);
        let components = Arc::new(components);
        let mut builders = Vec::with_capacity(row_count);
        for _ in 0..row_count {
            builders.push(Qwen35Q4TokenBodyBuilder::new_shared(
                Arc::clone(&stream),
                role_plan.clone(),
                cache_capacity_rows,
                projection_threads,
                rope_theta,
                input_rms_norm_mode,
                attention_input_mode,
                Arc::clone(&backend),
                Arc::clone(&components),
            )?);
        }
        Ok(Self {
            stream,
            tensor_role_plan_fingerprint_sha256,
            backend,
            builders,
            next_block: 0,
        })
    }

    pub fn prepare_host_state(
        &mut self,
        catalog: &MlfSourceCatalog,
        stage: &CudaExactSourceStage,
    ) -> Result<(), String> {
        for builder in &mut self.builders {
            builder.prepare_host_state(catalog, stage)?;
        }
        Ok(())
    }

    pub fn record_packed_block(&mut self, packed: Qwen35PackedBlockSources) -> Result<(), String> {
        let (plan, stages) = packed.into_shared_q4_parts();
        if plan.block_index != self.next_block
            || plan.role_plan_fingerprint_sha256 != self.tensor_role_plan_fingerprint_sha256
        {
            return Err(format!(
                "qwen35_q4_row_set_block_identity:b{}:expected={}",
                plan.block_index, self.next_block
            ));
        }
        for builder in &mut self.builders {
            builder.record_shared_packed_block(plan.clone(), Arc::clone(&stages))?;
        }
        self.next_block = self.next_block.saturating_add(1);
        Ok(())
    }

    pub fn finish(self) -> Result<Qwen35Q4RowSetBodyRuntime, String> {
        if self.next_block != 64 {
            return Err(format!(
                "qwen35_q4_row_set_capture_incomplete:{}!=64",
                self.next_block
            ));
        }
        let rows = self
            .builders
            .into_iter()
            .map(Qwen35Q4TokenBodyBuilder::finish)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Qwen35Q4RowSetBodyRuntime {
            stream: self.stream,
            tensor_role_plan_fingerprint_sha256: self.tensor_role_plan_fingerprint_sha256,
            last_execution_role_plan_fingerprint_sha256: None,
            backend: self.backend,
            shared_tail_arena: Qwen35ResidentChunkArena::new(),
            shared_prompt_arena: Qwen35ResidentChunkArena::new(),
            shared_prompt_capacity_rows: 0,
            rows,
            executions: 0,
            physical_tail_executions: 0,
            elapsed_us: 0,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Qwen35Q4RowSetExecutionReceipt {
    pub aggregate: Q4RowSetBodyComponentResultV1,
    pub rows: Vec<Q4TokenBodyExecutionReceipt>,
    pub execution_role_plan_fingerprint_sha256: [u8; 32],
    pub executions: u64,
    pub cumulative_elapsed_us: u64,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q4PromptBatchExecutionReceipt {
    pub aggregate: Q4PromptBatchResultV1,
    pub rows: Vec<Q4TokenBodyExecutionReceipt>,
    pub execution_role_plan_fingerprint_sha256: [u8; 32],
}

pub struct Qwen35Q4RowSetBodyRuntime {
    stream: Arc<CudaSessionStream>,
    tensor_role_plan_fingerprint_sha256: [u8; 32],
    last_execution_role_plan_fingerprint_sha256: Option<[u8; 32]>,
    backend: Arc<Qwen35Q4CudaBackendBinding>,
    shared_tail_arena: Qwen35ResidentChunkArena,
    shared_prompt_arena: Qwen35ResidentChunkArena,
    shared_prompt_capacity_rows: usize,
    rows: Vec<Qwen35Q4TokenBodyRuntime>,
    executions: u64,
    physical_tail_executions: u64,
    elapsed_us: u64,
}

unsafe impl Send for Qwen35Q4RowSetBodyRuntime {}

impl Qwen35Q4RowSetBodyRuntime {
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    pub fn seed_hidden(&mut self, row: usize, hidden: &[f32]) -> Result<u64, String> {
        self.rows
            .get_mut(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_seed_row:{row}"))?
            .seed_hidden(hidden)
    }

    pub fn initial_hidden_device_address(&self, row: usize) -> Result<u64, String> {
        self.rows
            .get(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_initial_hidden_row:{row}"))
            .map(Qwen35Q4TokenBodyRuntime::initial_hidden_device_address)
    }

    pub fn final_hidden_device_address(&self, row: usize) -> Result<u64, String> {
        self.rows
            .get(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_final_hidden_row:{row}"))
            .map(Qwen35Q4TokenBodyRuntime::final_hidden_device_address)
    }

    pub fn cache_rows(&self, row: usize) -> Result<Option<u64>, String> {
        self.rows
            .get(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_cache_row:{row}"))
            .map(Qwen35Q4TokenBodyRuntime::cache_rows)
    }

    pub fn execute_exact_prefill_token(
        &mut self,
        row: usize,
        cache_rows_before: u64,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        self.rows
            .get_mut(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_prefill_row:{row}"))?
            .execute_exact_prefill_token(cache_rows_before)
    }

    pub fn execute_exact_prefill_prompt(
        &mut self,
        row: usize,
        token_ids: &[u32],
        token_io: &mut Q4TokenIoSession,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        self.rows
            .get_mut(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_prompt_row:{row}"))?
            .execute_exact_prefill_prompt(token_ids, token_io)
    }

    /// Execute four independent prompt suffixes through one shared
    /// immutable-weight body transaction. Recurrent and KV state remain owned
    /// by each row; only projection, mixer, and FFN row math is flattened.
    pub fn execute_exact_prefill_prompt_batch(
        &mut self,
        token_ids: &[Vec<u32>],
        token_io: &mut [Q4TokenIoSession],
    ) -> Result<Qwen35Q4PromptBatchExecutionReceipt, String> {
        const SEQUENCES: usize = 4;
        const MIN_ROWS_PER_SEQUENCE: usize = 1;
        const MAX_ROWS_PER_SEQUENCE: usize = 256;
        if self.rows.len() != SEQUENCES
            || token_ids.len() != SEQUENCES
            || token_io.len() != SEQUENCES
            || token_ids.iter().any(|sequence| {
                !(MIN_ROWS_PER_SEQUENCE..=MAX_ROWS_PER_SEQUENCE).contains(&sequence.len())
            })
        {
            return Err(format!(
                "qwen35_q4_prompt_batch_shape:physical={}:prompts={}:token_io={}:sequence_rows={:?}",
                self.rows.len(),
                token_ids.len(),
                token_io.len(),
                token_ids.iter().map(Vec::len).collect::<Vec<_>>()
            ));
        }
        let component = self
            .rows
            .first()
            .ok_or_else(|| "qwen35_q4_prompt_batch_empty".to_string())?
            .prompt_body_component();
        if !component.supports_prompt_batch() {
            return Err("qwen35_q4_prompt_batch_component_missing".into());
        }
        let offsets = token_ids
            .iter()
            .try_fold(vec![0u64], |mut offsets, sequence| {
                let next = offsets
                    .last()
                    .copied()
                    .unwrap_or_default()
                    .checked_add(
                        u64::try_from(sequence.len())
                            .map_err(|_| "qwen35_q4_prompt_batch_rows_overflow".to_string())?,
                    )
                    .ok_or_else(|| "qwen35_q4_prompt_batch_offset_overflow".to_string())?;
                offsets.push(next);
                Ok::<_, String>(offsets)
            })?;
        let total_rows = usize::try_from(*offsets.last().unwrap_or(&0))
            .map_err(|_| "qwen35_q4_prompt_batch_total_rows_overflow".to_string())?;
        let buffers = self.prepare_shared_prompt_buffers(total_rows)?;
        let input_device_address = buffers
            .first()
            .map(|buffer| buffer.input_device_address)
            .ok_or_else(|| "qwen35_q4_prompt_batch_input_missing".to_string())?;
        let hidden_stride = u64::try_from(HIDDEN_SIZE.saturating_mul(size_of::<f32>()))
            .map_err(|_| "qwen35_q4_prompt_batch_hidden_stride".to_string())?;
        for (sequence_ordinal, (sequence, token_io)) in
            token_ids.iter().zip(token_io.iter_mut()).enumerate()
        {
            for (token_ordinal, token_id) in sequence.iter().copied().enumerate() {
                let flattened_row = usize::try_from(offsets[sequence_ordinal])
                    .map_err(|_| "qwen35_q4_prompt_batch_row_overflow".to_string())?
                    .checked_add(token_ordinal)
                    .ok_or_else(|| "qwen35_q4_prompt_batch_row_overflow".to_string())?;
                let destination = input_device_address
                    .checked_add(
                        u64::try_from(flattened_row)
                            .map_err(|_| "qwen35_q4_prompt_batch_row_overflow".to_string())?
                            .checked_mul(hidden_stride)
                            .ok_or_else(|| {
                                "qwen35_q4_prompt_batch_embedding_offset_overflow".to_string()
                            })?,
                    )
                    .ok_or_else(|| {
                        "qwen35_q4_prompt_batch_embedding_address_overflow".to_string()
                    })?;
                token_io.publish_token(token_id, destination)?;
            }
        }
        let prepared = self
            .rows
            .iter_mut()
            .zip(token_ids.iter())
            .map(|(row, sequence)| {
                let cache_rows_before = row.cache_rows().unwrap_or(0);
                row.prepare_prompt_row_set_execution(
                    cache_rows_before,
                    u64::try_from(sequence.len())
                        .map_err(|_| "qwen35_q4_prompt_batch_rows_overflow".to_string())?,
                )
            })
            .collect::<Result<Vec<Q4TokenBodyPreparedPromptExecution>, _>>()?;
        let row_calls = prepared
            .iter()
            .map(|prepared| *prepared.call())
            .collect::<Vec<Q4TokenBodyExecuteCallV1>>();
        let execution_role_plan_fingerprint_sha256 = row_calls[0].role_plan_fingerprint_sha256;
        if row_calls.iter().any(|call| {
            call.role_plan_fingerprint_sha256 != execution_role_plan_fingerprint_sha256
                || call.stream_address != self.stream.address()
        }) {
            return Err("qwen35_q4_prompt_batch_execution_identity_mismatch".into());
        }
        let shared = self.backend.shared_handles();
        let projection_functions = self.backend.projection_functions();
        let function_handle =
            |kernel| projection_functions.function_handle(kernel).unwrap_or(0) as u64;
        let base_call = Q4PromptBodyExecuteCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyExecuteCallV1>() as u32,
            token_body_call_address: row_calls.as_ptr() as usize as u64,
            prompt_rows: total_rows as u64,
            block_buffers_address: buffers.as_ptr() as usize as u64,
            block_buffer_count: buffers.len() as u64,
            linear_conv_rows_function_handle: shared.linear_conv_silu_qk_norm_rows,
            linear_recurrent_rows_function_handle: shared.linear_recurrent_rows,
            q8_projection_tile4_function_handle: function_handle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4,
            ),
            q8_gate_up_tile4_function_handle: function_handle(
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4,
            ),
            q8_projection_tile8_function_handle: function_handle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8,
            ),
            q8_gate_up_tile8_function_handle: function_handle(
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8,
            ),
            q8_projection_vector_tile4_function_handle: function_handle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4,
            ),
            q8_gate_up_vector_tile4_function_handle: function_handle(
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4,
            ),
            q8_projection_vector_tile4_residual_function_handle: function_handle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual,
            ),
            q8_grouped_projection_function_handle: function_handle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4,
            ),
            full_attention_append_kv_rows4_host_parity_function_handle: shared
                .full_attention_append_kv_rows4_host_parity,
            full_attention_source_order_rows4_host_parity_function_handle: shared
                .full_attention_source_order_rows4_host_parity,
            full_attention_append_kv_rows4_device_function_handle: shared
                .full_attention_append_kv_rows4_device,
            full_attention_segmented_rows4_function_handle: shared.full_attention_segmented_warp24,
        };
        let call = Q4PromptBatchExecuteCallV1 {
            abi_version: Q4_PROMPT_BATCH_ABI_V1,
            struct_size: size_of::<Q4PromptBatchExecuteCallV1>() as u32,
            base_call,
            sequence_calls_address: row_calls.as_ptr() as usize as u64,
            sequence_offsets_address: offsets.as_ptr() as usize as u64,
            sequence_count: SEQUENCES as u64,
            batch_fingerprint_sha256: prompt_batch_fingerprint(&row_calls, &offsets),
            reserved: [0; 6],
        };
        if !call.is_well_formed() {
            return Err("qwen35_q4_prompt_batch_call_invalid".into());
        }
        let (aggregate, sequence_results) = unsafe { component.execute_prompt_batch(&call) }
            .map_err(|error| format!("qwen35_q4_prompt_batch_execute:{error}"))?;
        let receipts = self
            .rows
            .iter_mut()
            .zip(prepared.iter())
            .zip(sequence_results)
            .enumerate()
            .map(|(ordinal, ((row, prepared), sequence))| {
                row.commit_prompt_row_set_execution(prepared, ordinal, sequence, aggregate)
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(aggregate.elapsed_us);
        self.last_execution_role_plan_fingerprint_sha256 =
            Some(execution_role_plan_fingerprint_sha256);
        Ok(Qwen35Q4PromptBatchExecutionReceipt {
            aggregate,
            rows: receipts,
            execution_role_plan_fingerprint_sha256,
        })
    }

    pub fn reserve_shared_prompt_capacity(&mut self, capacity_rows: usize) -> Result<(), String> {
        if capacity_rows == 0 || capacity_rows > 4 * 256 {
            return Err(format!(
                "qwen35_q4_prompt_batch_capacity_invalid:{capacity_rows}"
            ));
        }
        const LABEL: &str = "qwen35_q4_independent_prompt_batch";
        self.shared_prompt_arena.ensure_body(
            capacity_rows,
            capacity_rows,
            HIDDEN_SIZE,
            PROJECTION_VALUES_PER_ROW,
            CORE_VALUES_PER_ROW,
            LABEL,
        )?;
        self.shared_prompt_arena.ensure_tail(
            capacity_rows,
            capacity_rows,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LABEL,
        )?;
        self.shared_prompt_capacity_rows = capacity_rows;
        Ok(())
    }

    pub fn execute_exact_cached_chunk(
        &mut self,
        row: usize,
        token_ids: &[u32],
        token_io: &mut Q4TokenIoSession,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        self.rows
            .get_mut(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_cached_chunk_row:{row}"))?
            .execute_exact_cached_chunk_for_validation(token_ids, token_io)
            .map(|(receipt, _)| receipt)
    }

    pub fn execute_cached_row(
        &mut self,
        row: usize,
        cache_rows_before: u64,
        exact_f32: bool,
        diagnostic_flags: u64,
    ) -> Result<Q4TokenBodyExecutionReceipt, String> {
        let runtime = self
            .rows
            .get_mut(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_cached_row:{row}"))?;
        if exact_f32 {
            runtime.execute_exact_cached_token(cache_rows_before)
        } else {
            runtime.execute_token(cache_rows_before, diagnostic_flags)
        }
    }

    pub fn rearm_for_new_session(
        &mut self,
        token_io: &mut [Q4TokenIoSession],
        logical_width: usize,
    ) -> Result<Vec<Value>, String> {
        self.rearm_rows_for_new_session(token_io, 0, logical_width)
    }

    pub fn rearm_rows_for_new_session(
        &mut self,
        token_io: &mut [Q4TokenIoSession],
        start_row: usize,
        end_row: usize,
    ) -> Result<Vec<Value>, String> {
        if token_io.len() != self.rows.len() {
            return Err(format!(
                "qwen35_q4_row_set_rearm_width:{}!={}",
                token_io.len(),
                self.rows.len()
            ));
        }
        if start_row >= end_row || end_row > self.rows.len() {
            return Err(format!(
                "qwen35_q4_row_set_rearm_range:{start_row}..{end_row}:physical={}",
                self.rows.len()
            ));
        }
        self.rows
            .iter_mut()
            .zip(token_io.iter_mut())
            .skip(start_row)
            .take(end_row - start_row)
            .map(|(row, token_io)| row.rearm_for_new_session(token_io))
            .collect()
    }

    pub fn capture_prefix_checkpoint(
        &self,
        source_row: usize,
        cache_rows: u64,
        label: &str,
    ) -> Result<(Qwen35Q4PrefixStateCheckpoint, Value), String> {
        self.rows
            .get(source_row)
            .ok_or_else(|| format!("qwen35_q4_row_set_prefix_checkpoint_row:{source_row}"))?
            .capture_prefix_state_checkpoint(cache_rows, label)
    }

    pub fn restore_prefix_checkpoint(
        &mut self,
        target_row: usize,
        checkpoint: &Qwen35Q4PrefixStateCheckpoint,
    ) -> Result<Value, String> {
        self.rows
            .get_mut(target_row)
            .ok_or_else(|| format!("qwen35_q4_row_set_prefix_restore_row:{target_row}"))?
            .restore_prefix_state_checkpoint(checkpoint)
    }

    /// Fork one already-prefilled row into the admitted specialist lineages.
    /// Immutable model sources remain shared while mutable state is copied on
    /// device before any specialist suffix is evaluated.
    pub fn fork_shared_prefix(
        &mut self,
        source_row: usize,
        logical_width: usize,
        cache_rows: u64,
    ) -> Result<Vec<Value>, String> {
        if source_row != 0 || !(2..=self.rows.len()).contains(&logical_width) || cache_rows == 0 {
            return Err(format!(
                "qwen35_q4_row_set_prefix_fork_shape:source={source_row}:logical={logical_width}:physical={}",
                self.rows.len()
            ));
        }
        let (source_rows, targets) = self.rows.split_at_mut(1);
        let source = &source_rows[0];
        targets
            .iter_mut()
            .take(logical_width - 1)
            .enumerate()
            .map(|(offset, target)| {
                let mut receipt = target.fork_prefix_state_from(source, cache_rows)?;
                receipt["source_row"] = json!(source_row);
                receipt["target_row"] = json!(offset + 1);
                Ok(receipt)
            })
            .collect()
    }

    pub fn execute_cached(
        &mut self,
        cache_rows_before: &[u64],
        exact_f32: bool,
        physical_tail: bool,
    ) -> Result<Qwen35Q4RowSetExecutionReceipt, String> {
        if cache_rows_before.len() != self.rows.len() {
            return Err(format!(
                "qwen35_q4_row_set_cache_row_count:{}!={}",
                cache_rows_before.len(),
                self.rows.len()
            ));
        }
        let prepared = self
            .rows
            .iter_mut()
            .zip(cache_rows_before)
            .map(|(row, cache_rows)| row.prepare_cached_row_set_execution(*cache_rows, exact_f32))
            .collect::<Result<Vec<Q4TokenBodyPreparedExecution>, _>>()?;
        let row_calls = prepared
            .iter()
            .map(|prepared| *prepared.call())
            .collect::<Vec<Q4TokenBodyExecuteCallV1>>();
        let row_set_fingerprint_sha256 = row_set_fingerprint(&row_calls);
        let execution_role_plan_fingerprint_sha256 = row_calls
            .first()
            .map(|call| call.role_plan_fingerprint_sha256)
            .ok_or_else(|| "qwen35_q4_row_set_empty".to_string())?;
        if row_calls
            .iter()
            .any(|call| call.role_plan_fingerprint_sha256 != execution_role_plan_fingerprint_sha256)
        {
            return Err("qwen35_q4_row_set_execution_role_plan_mismatch".into());
        }
        let diagnostic_flags = if exact_f32 {
            Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED
        } else {
            0
        };
        if physical_tail && (exact_f32 || self.rows.len() != 4) {
            return Err(format!(
                "qwen35_q4_row_set_physical_tail_shape:rows={}:exact_f32={exact_f32}",
                self.rows.len()
            ));
        }
        let shared_buffers = if physical_tail {
            Some(self.prepare_shared_tail_buffers()?)
        } else {
            None
        };
        let projection_functions = self.backend.projection_functions();
        let function_handle =
            |kernel| projection_functions.function_handle(kernel).unwrap_or(0) as u64;
        let call = Q4RowSetBodyExecuteCallV1 {
            abi_version: Q4_ROW_SET_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4RowSetBodyExecuteCallV1>() as u32,
            execution_order: Q4_ROW_SET_BODY_ORDER_BLOCK_MAJOR,
            physical_tail_mode: if physical_tail {
                Q4_ROW_SET_BODY_PHYSICAL_TAIL_Q8_PB4
            } else {
                Q4_ROW_SET_BODY_PHYSICAL_TAIL_NONE
            },
            row_calls_address: row_calls.as_ptr() as usize as u64,
            row_count: row_calls.len() as u64,
            stream_address: self.stream.address(),
            shared_block_buffers_address: shared_buffers
                .as_ref()
                .map(|buffers| buffers.as_ptr() as usize as u64)
                .unwrap_or(0),
            shared_block_buffer_count: shared_buffers
                .as_ref()
                .map(|buffers| buffers.len() as u64)
                .unwrap_or(0),
            q8_projection_tile4_function_handle: physical_tail
                .then(|| function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4))
                .unwrap_or(0),
            q8_gate_up_tile4_function_handle: physical_tail
                .then(|| {
                    function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4)
                })
                .unwrap_or(0),
            q8_gate_up_rows2_shared_function_handle: physical_tail
                .then(|| function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8Rows2Shared))
                .unwrap_or(0),
            q8_projection_vector_tile4_function_handle: physical_tail
                .then(|| function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4))
                .unwrap_or(0),
            q8_gate_up_vector_tile4_function_handle: physical_tail
                .then(|| {
                    function_handle(CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4)
                })
                .unwrap_or(0),
            q8_projection_vector_tile4_residual_function_handle: physical_tail
                .then(|| {
                    function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual)
                })
                .unwrap_or(0),
            role_plan_fingerprint_sha256: execution_role_plan_fingerprint_sha256,
            row_set_fingerprint_sha256,
            diagnostic_flags,
            reserved: [0; 4],
        };
        if !call.is_well_formed() {
            return Err("qwen35_q4_row_set_call_invalid".into());
        }
        let component = self
            .rows
            .first()
            .ok_or_else(|| "qwen35_q4_row_set_empty".to_string())?
            .row_set_component();
        let (aggregate, row_results) = unsafe { component.execute(&call) }
            .map_err(|error| format!("qwen35_q4_row_set_execute:{error}"))?;
        if aggregate.rows_executed != self.rows.len() as u64
            || aggregate.sequential_pb1_fallback_count != 0
            || aggregate.component_entry_count != 1
            || aggregate.completion_count != 1
        {
            return Err("qwen35_q4_row_set_aggregate_invalid".into());
        }
        let receipts = self
            .rows
            .iter_mut()
            .zip(prepared.iter())
            .zip(row_results)
            .map(|((row, prepared), result)| {
                row.commit_cached_row_set_execution(prepared, result, physical_tail)
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.executions = self.executions.saturating_add(1);
        self.physical_tail_executions = self
            .physical_tail_executions
            .saturating_add(u64::from(physical_tail));
        self.elapsed_us = self.elapsed_us.saturating_add(aggregate.elapsed_us);
        self.last_execution_role_plan_fingerprint_sha256 =
            Some(execution_role_plan_fingerprint_sha256);
        Ok(Qwen35Q4RowSetExecutionReceipt {
            aggregate,
            rows: receipts,
            execution_role_plan_fingerprint_sha256,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    /// Reference-only execution for scheduling parity qualification. This is
    /// never returned as a promotable row-set receipt.
    #[doc(hidden)]
    pub fn execute_sequential_control_for_validation(
        &mut self,
        cache_rows_before: &[u64],
        exact_f32: bool,
    ) -> Result<Vec<Q4TokenBodyExecutionReceipt>, String> {
        if cache_rows_before.len() != self.rows.len() {
            return Err(format!(
                "qwen35_q4_row_set_control_cache_row_count:{}!={}",
                cache_rows_before.len(),
                self.rows.len()
            ));
        }
        self.rows
            .iter_mut()
            .zip(cache_rows_before)
            .map(|(row, cache_rows)| {
                if exact_f32 {
                    row.execute_exact_cached_token(*cache_rows)
                } else {
                    row.execute_token(*cache_rows, 0)
                }
            })
            .collect()
    }

    pub fn synchronize(&self, reason: &str) -> Result<(), String> {
        self.stream.synchronize(reason)
    }

    #[doc(hidden)]
    pub fn materialize_final_hidden_for_validation(&self, row: usize) -> Result<Vec<f32>, String> {
        self.rows
            .get(row)
            .ok_or_else(|| format!("qwen35_q4_row_set_materialize_row:{row}"))?
            .materialize_final_hidden_for_validation()
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_row_set_body_runtime.v1",
            "owner": "lokai_model_qwen36::q4_row_set_body",
            "execution_order": "block_major",
            "row_count": self.rows.len(),
            "stream_address": self.stream.address(),
            "tensor_role_plan_fingerprint_sha256": hex_sha256(self.tensor_role_plan_fingerprint_sha256),
            "last_execution_role_plan_fingerprint_sha256": self.last_execution_role_plan_fingerprint_sha256.map(hex_sha256),
            "executions": self.executions,
            "physical_tail_executions": self.physical_tail_executions,
            "elapsed_us": self.elapsed_us,
            "sequential_pb1_fallback_allowed": false,
            "immutable_packed_sources_shared": true,
            "mutable_state_lineage_local": true,
            "python_hotpath_crossings": 0,
            "row_zero_retained_state": self.rows.first()
                .map(Qwen35Q4TokenBodyRuntime::retained_device_state_receipt),
            "shared_tail_arena": self.shared_tail_arena.as_json(),
            "shared_prompt_arena": self.shared_prompt_arena.as_json(),
            "shared_prompt_capacity_rows": self.shared_prompt_capacity_rows,
        })
    }

    fn prepare_shared_prompt_buffers(
        &mut self,
        rows: usize,
    ) -> Result<Vec<Q4PromptBlockBuffersV1>, String> {
        const LABEL: &str = "qwen35_q4_independent_prompt_batch";
        let capacity_rows = self.shared_prompt_capacity_rows.max(rows);
        self.shared_prompt_arena.ensure_body(
            rows,
            capacity_rows,
            HIDDEN_SIZE,
            PROJECTION_VALUES_PER_ROW,
            CORE_VALUES_PER_ROW,
            LABEL,
        )?;
        self.shared_prompt_arena.ensure_tail(
            rows,
            capacity_rows,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            LABEL,
        )?;
        self.shared_prompt_capacity_rows = capacity_rows;
        let body = self.shared_prompt_arena.body_pointers(LABEL)?;
        let hidden_capacity_values = body
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q4_prompt_batch_hidden_capacity_overflow".to_string())?;
        let mut input_device_address = body.current as usize as u64;
        let mut buffers = Vec::with_capacity(BLOCK_COUNT);
        for block in 0..BLOCK_COUNT {
            let tail = self.shared_prompt_arena.tail_pointers(block, LABEL)?;
            let output_device_address = tail.output as usize as u64;
            buffers.push(Q4PromptBlockBuffersV1 {
                input_device_address,
                normalized_device_address: body.attention_norm as usize as u64,
                normalized_capacity_values: hidden_capacity_values as u64,
                projection_device_address: body.attention_input as usize as u64,
                projection_capacity_values: body.attention_input_capacity_values as u64,
                core_device_address: body.attention_core as usize as u64,
                core_capacity_values: body.attention_core_capacity_values as u64,
                mixer_after_device_address: tail.mixer_after as usize as u64,
                mixer_after_capacity_values: hidden_capacity_values as u64,
                ffn_input_device_address: tail.ffn_input as usize as u64,
                ffn_input_capacity_values: hidden_capacity_values as u64,
                gate_up_device_address: tail.gate_up as usize as u64,
                gate_up_capacity_values: tail.capacity_rows.saturating_mul(2 * INTERMEDIATE_SIZE)
                    as u64,
                activated_device_address: tail.activated as usize as u64,
                activated_capacity_values: tail.capacity_rows.saturating_mul(INTERMEDIATE_SIZE)
                    as u64,
                output_device_address,
                output_capacity_values: hidden_capacity_values as u64,
                reserved: [0; 4],
            });
            input_device_address = output_device_address;
        }
        Ok(buffers)
    }

    fn prepare_shared_tail_buffers(&mut self) -> Result<Vec<Q4PromptBlockBuffersV1>, String> {
        let rows = self.rows.len();
        self.shared_tail_arena.ensure_body(
            rows,
            4,
            HIDDEN_SIZE,
            PROJECTION_VALUES_PER_ROW,
            CORE_VALUES_PER_ROW,
            "qwen35_q4_row_set_physical_tail",
        )?;
        self.shared_tail_arena.ensure_tail(
            rows,
            4,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            "qwen35_q4_row_set_physical_tail",
        )?;
        let body = self
            .shared_tail_arena
            .body_pointers("qwen35_q4_row_set_physical_tail")?;
        let hidden_capacity_values = body
            .capacity_rows
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| "qwen35_q4_row_set_hidden_capacity_overflow".to_string())?;
        let mut input_device_address = body.current as usize as u64;
        let mut buffers = Vec::with_capacity(BLOCK_COUNT);
        for block in 0..BLOCK_COUNT {
            let tail = self
                .shared_tail_arena
                .tail_pointers(block, "qwen35_q4_row_set_physical_tail")?;
            let output_device_address = tail.output as usize as u64;
            buffers.push(Q4PromptBlockBuffersV1 {
                input_device_address,
                normalized_device_address: body.attention_norm as usize as u64,
                normalized_capacity_values: hidden_capacity_values as u64,
                projection_device_address: body.attention_input as usize as u64,
                projection_capacity_values: body.attention_input_capacity_values as u64,
                core_device_address: body.attention_core as usize as u64,
                core_capacity_values: body.attention_core_capacity_values as u64,
                mixer_after_device_address: tail.mixer_after as usize as u64,
                mixer_after_capacity_values: hidden_capacity_values as u64,
                ffn_input_device_address: tail.ffn_input as usize as u64,
                ffn_input_capacity_values: hidden_capacity_values as u64,
                gate_up_device_address: tail.gate_up as usize as u64,
                gate_up_capacity_values: tail.capacity_rows.saturating_mul(2 * INTERMEDIATE_SIZE)
                    as u64,
                activated_device_address: tail.activated as usize as u64,
                activated_capacity_values: tail.capacity_rows.saturating_mul(INTERMEDIATE_SIZE)
                    as u64,
                output_device_address,
                output_capacity_values: hidden_capacity_values as u64,
                reserved: [0; 4],
            });
            input_device_address = output_device_address;
        }
        Ok(buffers)
    }
}

fn row_set_fingerprint(row_calls: &[Q4TokenBodyExecuteCallV1]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.qwen35.q4.row_set.v1\0");
    digest.update((row_calls.len() as u64).to_le_bytes());
    for (row, call) in row_calls.iter().enumerate() {
        digest.update((row as u64).to_le_bytes());
        digest.update(call.token_plan_fingerprint_sha256);
        digest.update(call.cache_rows_before.to_le_bytes());
        digest.update(call.initial_hidden_device_address.to_le_bytes());
        digest.update(call.final_hidden_device_address.to_le_bytes());
    }
    digest.finalize().into()
}

fn prompt_batch_fingerprint(row_calls: &[Q4TokenBodyExecuteCallV1], offsets: &[u64]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.qwen35.q4.prompt_batch.v1\0");
    digest.update((row_calls.len() as u64).to_le_bytes());
    for (ordinal, (call, rows)) in row_calls.iter().zip(offsets.windows(2)).enumerate() {
        digest.update((ordinal as u64).to_le_bytes());
        digest.update(call.role_plan_fingerprint_sha256);
        digest.update(call.token_plan_fingerprint_sha256);
        digest.update(call.cache_rows_before.to_le_bytes());
        digest.update(rows[0].to_le_bytes());
        digest.update(rows[1].to_le_bytes());
    }
    digest.finalize().into()
}

fn hex_sha256(value: [u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_set_fingerprint_binds_order_and_mutable_addresses() {
        let call = Q4TokenBodyExecuteCallV1 {
            abi_version: 1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: 1,
            block_count: 64,
            linear_calls_address: 2,
            linear_call_count: 48,
            full_calls_address: 3,
            full_call_count: 16,
            stream_address: 4,
            cache_rows_before: 5,
            initial_hidden_device_address: 6,
            final_hidden_device_address: 7,
            role_plan_fingerprint_sha256: [8; 32],
            token_plan_fingerprint_sha256: [9; 32],
            diagnostic_flags: 0,
            reserved: [0; 7],
        };
        let first = row_set_fingerprint(&[call, call]);
        let mut changed = call;
        changed.final_hidden_device_address = 10;
        assert_ne!(first, row_set_fingerprint(&[call, changed]));
        assert_ne!(first, row_set_fingerprint(&[call]));
    }
}
