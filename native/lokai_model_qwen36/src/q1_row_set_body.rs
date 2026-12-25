//! Bounded physical row waves for the modular Bonsai Q1 cached token body.

use crate::{
    dense_cuda_exact_block_islands, dense_cuda_exact_terminal_island, DenseTensorRolePlan,
    Qwen35CudaRuntimeSession, Qwen35Q1PackedBlockSources, Qwen35Q1PrefixStateCheckpoint,
    Qwen35Q1RuntimeBinding, Qwen35Q1TokenBodyBuilder, Qwen35Q1TokenBodyRuntime,
    Qwen35RuntimeActivation, QWEN35_Q1_CONTEXT_MAX_ROWS, QWEN35_Q1_PREFILL_MAX_ROWS,
};
use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
use lokai_backend_cuda::exact_source_pipeline::CudaExactSourceStage;
use lokai_backend_cuda::q1_q8_ffn_runtime;
use lokai_backend_cuda::q1_row_set_body_contract::{
    Q1RowSetBodyComponentResultV1, Q1RowSetBodyExecuteCallV1, Q1_ROW_SET_BODY_COMPONENT_ABI_V1,
    Q1_ROW_SET_BODY_MAX_ROWS, Q1_ROW_SET_BODY_MIN_ROWS, Q1_ROW_SET_BODY_ORDER_BLOCK_MAJOR,
    Q1_ROW_SET_BODY_STATUS_OK,
};
use lokai_backend_cuda::q1_token_body_contract::{
    Q1TokenBodyComponentResultV1, Q1TokenBodyExecuteCallV1, Q1_TOKEN_BODY_BLOCK_COUNT,
    Q1_TOKEN_BODY_COMPONENT_ABI_V1, Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
    Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT, Q1_TOKEN_BODY_PROJECTION_COUNT,
};
use lokai_backend_cuda::q1_token_body_session::Q1TokenBodyExecutionReceipt;
use lokai_backend_cuda::q1_token_io_session::{
    Q1TokenIoSession, Q1TokenIoSourceSlots, Q1TokenSelection, Q1TokenSelectionBatch,
};
use lokai_runtime_core::MlfSourceCatalog;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::sync::Arc;

pub struct Qwen35Q1RowSetBodyBuilder {
    stream: Arc<CudaSessionStream>,
    tensor_role_plan_fingerprint_sha256: [u8; 32],
    builders: Vec<Qwen35Q1TokenBodyBuilder>,
    next_block: usize,
}

impl Qwen35Q1RowSetBodyBuilder {
    pub fn new(
        stream: Arc<CudaSessionStream>,
        role_plan: DenseTensorRolePlan,
        row_count: usize,
        cache_capacity_rows: u64,
        rope_theta: f32,
    ) -> Result<Self, String> {
        if !(Q1_ROW_SET_BODY_MIN_ROWS as usize..=Q1_ROW_SET_BODY_MAX_ROWS as usize)
            .contains(&row_count)
        {
            return Err(format!("qwen35_q1_row_set_width:{row_count}"));
        }
        let tensor_role_plan_fingerprint_sha256 = role_plan.fingerprint_sha256;
        let mut builders = Vec::with_capacity(row_count);
        for _ in 0..row_count {
            builders.push(Qwen35Q1TokenBodyBuilder::new(
                Arc::clone(&stream),
                role_plan.clone(),
                cache_capacity_rows,
                rope_theta,
            )?);
        }
        Ok(Self {
            stream,
            tensor_role_plan_fingerprint_sha256,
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

    pub fn record_packed_block(
        &mut self,
        packed: Qwen35Q1PackedBlockSources,
    ) -> Result<(), String> {
        let (plan, stages) = packed.into_shared_parts();
        if plan.block_index != self.next_block
            || plan.role_plan_fingerprint_sha256 != self.tensor_role_plan_fingerprint_sha256
        {
            return Err(format!(
                "qwen35_q1_row_set_block_identity:b{}:expected={}",
                plan.block_index, self.next_block
            ));
        }
        for builder in &mut self.builders {
            builder.record_shared_packed_block(plan.clone(), Arc::clone(&stages))?;
        }
        self.next_block = self.next_block.saturating_add(1);
        Ok(())
    }

    pub fn finish(self) -> Result<Qwen35Q1RowSetBodyRuntime, String> {
        if self.next_block != Q1_TOKEN_BODY_BLOCK_COUNT as usize {
            return Err(format!(
                "qwen35_q1_row_set_capture_incomplete:{}!={}",
                self.next_block, Q1_TOKEN_BODY_BLOCK_COUNT
            ));
        }
        let rows = self
            .builders
            .into_iter()
            .map(Qwen35Q1TokenBodyBuilder::finish)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Qwen35Q1RowSetBodyRuntime {
            stream: self.stream,
            tensor_role_plan_fingerprint_sha256: self.tensor_role_plan_fingerprint_sha256,
            rows,
            executions: 0,
            elapsed_us: 0,
            shared_weight_row_reuses: 0,
            prompt_prefill_profiles: Vec::new(),
            selection_batch: None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Qwen35Q1RowSetExecutionReceipt {
    pub aggregate: Q1RowSetBodyComponentResultV1,
    pub rows: Vec<Q1TokenBodyExecutionReceipt>,
    pub executions: u64,
    pub cumulative_elapsed_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35Q1RowSetTensorTouchCounters {
    pub source_activations: u64,
    pub body_executions: u64,
    pub prompt_embedding_publications: u64,
    pub continuation_embedding_launches: u64,
    pub output_head_executions: u64,
}

pub struct Qwen35Q1RowSetBodyRuntime {
    stream: Arc<CudaSessionStream>,
    tensor_role_plan_fingerprint_sha256: [u8; 32],
    rows: Vec<Qwen35Q1TokenBodyRuntime>,
    executions: u64,
    elapsed_us: u64,
    shared_weight_row_reuses: u64,
    prompt_prefill_profiles: Vec<Value>,
    selection_batch: Option<Q1TokenSelectionBatch>,
}

pub struct Qwen35Q1RowSetOwner {
    pub(crate) body: Qwen35Q1RowSetBodyRuntime,
    pub(crate) token_io: Vec<Q1TokenIoSession>,
    pub(crate) activation_receipt: Value,
    pub(crate) source_receipt: Value,
    pub(crate) source_activation_count: u64,
}

unsafe impl Send for Qwen35Q1RowSetOwner {}

impl Qwen35Q1RowSetOwner {
    pub fn row_count(&self) -> usize {
        self.body.row_count()
    }

    pub fn body_mut(&mut self) -> &mut Qwen35Q1RowSetBodyRuntime {
        &mut self.body
    }

    pub fn token_io_mut(&mut self) -> &mut [Q1TokenIoSession] {
        &mut self.token_io
    }

    pub fn tensor_touch_counters(&self) -> Result<Qwen35Q1RowSetTensorTouchCounters, String> {
        fn checked_sum(mut values: impl Iterator<Item = u64>, label: &str) -> Result<u64, String> {
            values.try_fold(0u64, |total, value| {
                total
                    .checked_add(value)
                    .ok_or_else(|| format!("qwen35_q1_row_set_touch_counter_overflow:{label}"))
            })
        }

        Ok(Qwen35Q1RowSetTensorTouchCounters {
            source_activations: self.source_activation_count,
            body_executions: checked_sum(
                self.body
                    .rows
                    .iter()
                    .map(Qwen35Q1TokenBodyRuntime::execution_count),
                "body_executions",
            )?,
            prompt_embedding_publications: checked_sum(
                self.token_io
                    .iter()
                    .map(Q1TokenIoSession::prompt_embedding_publication_count),
                "prompt_embedding_publications",
            )?,
            continuation_embedding_launches: checked_sum(
                self.token_io
                    .iter()
                    .map(Q1TokenIoSession::continuation_embedding_launch_count),
                "continuation_embedding_launches",
            )?,
            output_head_executions: checked_sum(
                self.token_io.iter().map(Q1TokenIoSession::execution_count),
                "output_head_executions",
            )?,
        })
    }

    pub fn rearm_independent_rows(&mut self, logical_width: usize) -> Result<Vec<Value>, String> {
        self.body.rearm_independent_work(logical_width)
    }

    pub fn capture_shared_prefix_checkpoint(
        &mut self,
        prefix_token_ids: &[u32],
        first_wave_width: usize,
    ) -> Result<
        (
            Vec<Q1TokenBodyExecutionReceipt>,
            Vec<Value>,
            Qwen35Q1PrefixStateCheckpoint,
            Value,
        ),
        String,
    > {
        if prefix_token_ids.is_empty() {
            return Err("qwen35_q1_row_set_prefix_checkpoint_empty".into());
        }
        if !(2..=self.row_count()).contains(&first_wave_width) {
            return Err(format!(
                "qwen35_q1_row_set_prefix_checkpoint_wave_width:{first_wave_width}"
            ));
        }
        let (receipts, _selection) = self.body.execute_prompt_row(
            0,
            prefix_token_ids,
            self.token_io
                .get_mut(0)
                .ok_or_else(|| "qwen35_q1_row_set_prefix_token_io_missing".to_string())?,
        )?;
        // Preserve the qualified first-wave order: establish the prefix, fork
        // admitted lineages, then capture a reusable copy for later waves.
        let first_wave_forks =
            self.body
                .fork_shared_prefix(0, first_wave_width, prefix_token_ids.len() as u64)?;
        let (checkpoint, receipt) = self.body.capture_prefix_checkpoint(
            0,
            prefix_token_ids.len() as u64,
            "qwen35_q1_bounded_worker",
        )?;
        Ok((receipts, first_wave_forks, checkpoint, receipt))
    }

    pub fn restore_shared_prefix_checkpoint(
        &mut self,
        checkpoint: &Qwen35Q1PrefixStateCheckpoint,
    ) -> Result<Value, String> {
        self.body.restore_prefix_checkpoint(0, checkpoint)
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q1_row_set_owner.v1",
            "owner": "lokai_model_qwen36::q1_row_set_body",
            "physical_width": self.body.row_count(),
            "activation": self.activation_receipt,
            "source_lifecycle": self.source_receipt,
            "body": self.body.receipt(),
            "token_io": self.token_io.iter().map(Q1TokenIoSession::receipt).collect::<Vec<_>>(),
            "source_activation_count": self.source_activation_count,
            "terminal_sources_shared": true,
            "mutable_state_lineage_local": true,
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        })
    }
}

unsafe impl Send for Qwen35Q1RowSetBodyRuntime {}

impl Qwen35Q1RowSetBodyRuntime {
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    pub fn initial_hidden_device_address(&self, row: usize) -> Result<u64, String> {
        self.rows
            .get(row)
            .ok_or_else(|| format!("qwen35_q1_row_set_initial_hidden_row:{row}"))
            .map(Qwen35Q1TokenBodyRuntime::initial_hidden_device_address)
    }

    pub fn final_hidden_device_address(&self, row: usize) -> Result<u64, String> {
        self.rows
            .get(row)
            .ok_or_else(|| format!("qwen35_q1_row_set_final_hidden_row:{row}"))
            .map(Qwen35Q1TokenBodyRuntime::final_hidden_device_address)
    }

    pub fn cache_rows(&self, row: usize) -> Result<Option<u64>, String> {
        self.rows
            .get(row)
            .ok_or_else(|| format!("qwen35_q1_row_set_cache_row:{row}"))
            .map(Qwen35Q1TokenBodyRuntime::cache_rows)
    }

    pub fn seed_hidden(&mut self, row: usize, hidden: &[f32]) -> Result<u64, String> {
        self.rows
            .get_mut(row)
            .ok_or_else(|| format!("qwen35_q1_row_set_seed_row:{row}"))?
            .seed_hidden(hidden)
    }

    pub fn rearm_independent_work(&mut self, logical_width: usize) -> Result<Vec<Value>, String> {
        if !(1..=self.rows.len()).contains(&logical_width) {
            return Err(format!(
                "qwen35_q1_row_set_rearm_width:{logical_width}:physical={}",
                self.rows.len()
            ));
        }
        self.rows
            .iter_mut()
            .take(logical_width)
            .map(Qwen35Q1TokenBodyRuntime::rearm_independent_work)
            .collect()
    }

    pub fn capture_prefix_checkpoint(
        &self,
        source_row: usize,
        cache_rows: u64,
        label: &str,
    ) -> Result<(Qwen35Q1PrefixStateCheckpoint, Value), String> {
        self.rows
            .get(source_row)
            .ok_or_else(|| format!("qwen35_q1_row_set_prefix_checkpoint_row:{source_row}"))?
            .capture_prefix_state_checkpoint(cache_rows, label)
    }

    pub fn restore_prefix_checkpoint(
        &mut self,
        target_row: usize,
        checkpoint: &Qwen35Q1PrefixStateCheckpoint,
    ) -> Result<Value, String> {
        self.rows
            .get_mut(target_row)
            .ok_or_else(|| format!("qwen35_q1_row_set_prefix_restore_row:{target_row}"))?
            .restore_prefix_state_checkpoint(checkpoint)
    }

    /// Fork one already-prefilled physical row into the remaining admitted
    /// lineages. Prefix computation remains single-owner while mutable state
    /// becomes lineage-local before any suffix token is submitted.
    pub fn fork_shared_prefix(
        &mut self,
        source_row: usize,
        logical_width: usize,
        cache_rows: u64,
    ) -> Result<Vec<Value>, String> {
        if source_row != 0 || !(2..=self.rows.len()).contains(&logical_width) || cache_rows == 0 {
            return Err(format!(
                "qwen35_q1_row_set_prefix_fork_shape:source={source_row}:logical={logical_width}:physical={}",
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
    ) -> Result<Qwen35Q1RowSetExecutionReceipt, String> {
        if cache_rows_before.len() != self.rows.len() {
            return Err(format!(
                "qwen35_q1_row_set_cache_row_count:{}!={}",
                cache_rows_before.len(),
                self.rows.len()
            ));
        }
        let selected = cache_rows_before
            .iter()
            .copied()
            .enumerate()
            .collect::<Vec<_>>();
        self.execute_cached_rows(&selected)
    }

    /// Advance a deterministic even subset of physical lineages. Completed
    /// rows can remain idle while active rows continue in paired waves.
    pub fn execute_cached_rows(
        &mut self,
        selected_rows: &[(usize, u64)],
    ) -> Result<Qwen35Q1RowSetExecutionReceipt, String> {
        if selected_rows.len() < Q1_ROW_SET_BODY_MIN_ROWS as usize
            || selected_rows.len() > self.rows.len()
            || selected_rows.len() % 2 != 0
        {
            return Err(format!(
                "qwen35_q1_row_set_selected_width:{}:physical={}",
                selected_rows.len(),
                self.rows.len()
            ));
        }
        let mut previous = None;
        let mut prepared = Vec::with_capacity(selected_rows.len());
        for &(row_index, cache_rows) in selected_rows {
            if row_index >= self.rows.len() || previous.is_some_and(|value| row_index <= value) {
                return Err(format!(
                    "qwen35_q1_row_set_selected_order:{row_index}:previous={previous:?}"
                ));
            }
            previous = Some(row_index);
            prepared.push(self.rows[row_index].prepare_cached_row_set_execution(cache_rows)?);
        }
        let row_calls = prepared
            .iter()
            .map(|prepared| *prepared.call())
            .collect::<Vec<Q1TokenBodyExecuteCallV1>>();
        let row_set_fingerprint_sha256 = row_set_fingerprint(&row_calls);
        let call = Q1RowSetBodyExecuteCallV1 {
            abi_version: Q1_ROW_SET_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1RowSetBodyExecuteCallV1>() as u32,
            execution_order: Q1_ROW_SET_BODY_ORDER_BLOCK_MAJOR,
            reserved_u32: 0,
            row_calls_address: row_calls.as_ptr() as usize as u64,
            row_count: row_calls.len() as u64,
            stream_address: self.stream.address(),
            role_plan_fingerprint_sha256: self.tensor_role_plan_fingerprint_sha256,
            row_set_fingerprint_sha256,
            reserved: [0; 6],
        };
        if !call.is_well_formed() {
            return Err("qwen35_q1_row_set_call_invalid".into());
        }
        let (aggregate, native_rows) =
            unsafe { q1_q8_ffn_runtime::execute_token_body_row_set(&call) }
                .map_err(|error| format!("qwen35_q1_row_set_execute:{error}"))?;
        if aggregate.status != Q1_ROW_SET_BODY_STATUS_OK
            || !aggregate.is_well_formed(row_calls.len() as u64)
            || aggregate.rows_executed != row_calls.len() as u64
            || aggregate.sequential_pb1_fallback_count != 0
            || native_rows.len() != row_calls.len()
        {
            return Err("qwen35_q1_row_set_aggregate_invalid".into());
        }
        let row_results = native_rows.iter().map(component_result).collect::<Vec<_>>();
        let mut rows = Vec::with_capacity(selected_rows.len());
        for (((row_index, _), prepared), result) in
            selected_rows.iter().zip(prepared.iter()).zip(row_results)
        {
            rows.push(self.rows[*row_index].commit_cached_row_set_execution(prepared, result)?);
        }
        self.executions = self.executions.saturating_add(1);
        self.elapsed_us = self.elapsed_us.saturating_add(aggregate.elapsed_us);
        self.shared_weight_row_reuses = self
            .shared_weight_row_reuses
            .saturating_add(aggregate.shared_weight_row_reuses);
        Ok(Qwen35Q1RowSetExecutionReceipt {
            aggregate,
            rows,
            executions: self.executions,
            cumulative_elapsed_us: self.elapsed_us,
        })
    }

    pub fn execute_cached_row(
        &mut self,
        row: usize,
        cache_rows_before: u64,
    ) -> Result<Q1TokenBodyExecutionReceipt, String> {
        self.rows
            .get_mut(row)
            .ok_or_else(|| format!("qwen35_q1_row_set_cached_row:{row}"))?
            .execute_cached_for_validation(cache_rows_before)
    }

    pub fn execute_prompt_row(
        &mut self,
        row: usize,
        token_ids: &[u32],
        token_io: &mut Q1TokenIoSession,
    ) -> Result<(Vec<Q1TokenBodyExecutionReceipt>, Q1TokenSelection), String> {
        if token_ids.is_empty() {
            return Err("qwen35_q1_row_set_prompt_empty".into());
        }
        let runtime = self
            .rows
            .get_mut(row)
            .ok_or_else(|| format!("qwen35_q1_row_set_prompt_row:{row}"))?;
        let profile = self.prompt_prefill_profiles.is_empty()
            && std::env::var_os("LOKAI_Q1_ROW_SET_PROFILE_PREFILL").is_some();
        let prompt_chunk_count = token_ids.len().div_ceil(QWEN35_Q1_PREFILL_MAX_ROWS);
        let profile_chunk_index = prompt_chunk_count.saturating_sub(1);
        let mut profile_chunk_rows = 0usize;
        let mut receipts = Vec::with_capacity(prompt_chunk_count);
        for (chunk_index, chunk) in token_ids.chunks(QWEN35_Q1_PREFILL_MAX_ROWS).enumerate() {
            // Profile the final chunk so the existing selection materialization
            // remains the only completion fence for the complete prompt.
            let profile_chunk = profile && chunk_index == profile_chunk_index;
            if profile_chunk {
                token_io.arm_prompt_prefill_profile()?;
                profile_chunk_rows = chunk.len();
            }
            let cache_rows = runtime.cache_rows().unwrap_or(0);
            let execution = runtime.execute_prompt_batch(cache_rows, chunk, token_io)?;
            receipts.push(execution.body);
        }
        let selection = token_io.materialize_selection()?;
        if profile {
            let mut profile_receipt =
                prompt_prefill_profile_json(token_io.collect_prompt_prefill_profile()?);
            if let Some(object) = profile_receipt.as_object_mut() {
                object.insert(
                    "profile_scope".into(),
                    Value::from("final_chunk_sample_after_prompt_completion"),
                );
                object.insert(
                    "prompt_total_rows".into(),
                    Value::from(token_ids.len() as u64),
                );
                object.insert(
                    "prompt_chunk_index".into(),
                    Value::from(profile_chunk_index as u64),
                );
                object.insert(
                    "prompt_chunk_rows".into(),
                    Value::from(profile_chunk_rows as u64),
                );
                object.insert(
                    "prompt_chunk_count".into(),
                    Value::from(prompt_chunk_count as u64),
                );
            }
            self.prompt_prefill_profiles.push(profile_receipt);
        }
        Ok((receipts, selection))
    }

    pub fn execute_prompt_rows_token_major(
        &mut self,
        prompts: &[Vec<u32>],
        token_io: &mut [Q1TokenIoSession],
    ) -> Result<Vec<(Vec<Q1TokenBodyExecutionReceipt>, Q1TokenSelection)>, String> {
        if prompts.is_empty()
            || prompts.len() > self.rows.len()
            || token_io.len() != self.rows.len()
            || prompts.iter().any(Vec::is_empty)
        {
            return Err("qwen35_q1_row_set_token_major_prompt_shape".into());
        }
        let mut receipts = vec![Vec::new(); prompts.len()];
        let max_tokens = prompts.iter().map(Vec::len).max().unwrap_or_default();
        for token_offset in 0..max_tokens {
            let assignments = prompts
                .iter()
                .enumerate()
                .filter_map(|(row, prompt)| {
                    prompt.get(token_offset).copied().map(|token| (row, token))
                })
                .collect::<Vec<_>>();
            self.publish_tokens(&assignments, token_io)?;
            let paired_count = assignments.len() & !1usize;
            if paired_count >= 2 {
                let selected = assignments[..paired_count]
                    .iter()
                    .map(|(row, _)| Ok((*row, self.cache_rows(*row)?.unwrap_or(0))))
                    .collect::<Result<Vec<_>, String>>()?;
                let execution = self.execute_cached_rows(&selected)?;
                for ((row, _), receipt) in selected.iter().zip(execution.rows) {
                    receipts[*row].push(receipt);
                }
            }
            if let Some(&(row, _)) = assignments.get(paired_count) {
                let cache_rows = self.cache_rows(row)?.unwrap_or(0);
                receipts[row].push(self.execute_cached_row(row, cache_rows)?);
            }
        }
        let active_rows = (0..prompts.len()).collect::<Vec<_>>();
        let selections = self.execute_output_heads(&active_rows, token_io)?;
        Ok(receipts
            .into_iter()
            .zip(selections)
            .map(|(receipts, (_, selection))| (receipts, selection))
            .collect())
    }

    pub fn publish_tokens(
        &mut self,
        assignments: &[(usize, u32)],
        token_io: &mut [Q1TokenIoSession],
    ) -> Result<(), String> {
        if token_io.len() != self.rows.len() {
            return Err(format!(
                "qwen35_q1_row_set_token_io_width:{}!={}",
                token_io.len(),
                self.rows.len()
            ));
        }
        for &(row, token_id) in assignments {
            let initial_hidden = self.initial_hidden_device_address(row)?;
            token_io
                .get_mut(row)
                .ok_or_else(|| format!("qwen35_q1_row_set_publish_row:{row}"))?
                .publish_prompt_token(token_id, initial_hidden)?;
        }
        Ok(())
    }

    pub fn execute_output_heads(
        &mut self,
        active_rows: &[usize],
        token_io: &mut [Q1TokenIoSession],
    ) -> Result<Vec<(usize, Q1TokenSelection)>, String> {
        if token_io.len() != self.rows.len() || active_rows.is_empty() {
            return Err("qwen35_q1_row_set_output_shape".into());
        }
        let mut previous = None;
        for &row in active_rows {
            if row >= self.rows.len() || previous.is_some_and(|value| row <= value) {
                return Err(format!(
                    "qwen35_q1_row_set_output_order:{row}:previous={previous:?}"
                ));
            }
            previous = Some(row);
            let cache_rows = self.rows[row]
                .cache_rows()
                .ok_or_else(|| format!("qwen35_q1_row_set_output_cache_missing:{row}"))?;
            let prepared = self.rows[row].prepare_cached_row_set_execution(cache_rows)?;
            token_io[row].submit_output_head(
                prepared.call(),
                self.rows[row].final_hidden_device_address(),
            )?;
        }
        if cfg!(feature = "q1-wide-row-set")
            && std::env::var("LOKAI_Q1_ROW_SET_BATCH_SELECTION").as_deref() == Ok("1")
        {
            if self.selection_batch.is_none() {
                self.selection_batch = Some(Q1TokenSelectionBatch::new(token_io)?);
            }
            return self
                .selection_batch
                .as_mut()
                .expect("batch created")
                .materialize(token_io, active_rows);
        }
        active_rows
            .iter()
            .map(|&row| Ok((row, token_io[row].materialize_selection()?)))
            .collect()
    }

    /// Sequential PB1 reference used only for scheduling qualification. It is
    /// deliberately excluded from the promotable aggregate row-set receipt.
    #[doc(hidden)]
    pub fn execute_sequential_control_for_validation(
        &mut self,
        cache_rows_before: &[u64],
    ) -> Result<Vec<Q1TokenBodyExecutionReceipt>, String> {
        if cache_rows_before.len() != self.rows.len() {
            return Err(format!(
                "qwen35_q1_row_set_control_cache_row_count:{}!={}",
                cache_rows_before.len(),
                self.rows.len()
            ));
        }
        self.rows
            .iter_mut()
            .zip(cache_rows_before)
            .map(|(row, cache_rows)| row.execute_cached_for_validation(*cache_rows))
            .collect()
    }

    pub fn synchronize(&self, reason: &str) -> Result<(), String> {
        self.stream.synchronize(reason)
    }

    #[doc(hidden)]
    pub fn materialize_final_hidden_for_validation(&self, row: usize) -> Result<Vec<f32>, String> {
        self.rows
            .get(row)
            .ok_or_else(|| format!("qwen35_q1_row_set_materialize_row:{row}"))?
            .materialize_final_hidden_for_validation()
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q1_row_set_body_runtime.v1",
            "owner": "lokai_model_qwen36::q1_row_set_body",
            "execution_order": "block_major",
            "row_count": self.rows.len(),
            "tensor_role_plan_fingerprint_sha256": hex_sha256(self.tensor_role_plan_fingerprint_sha256),
            "executions": self.executions,
            "elapsed_us": self.elapsed_us,
            "shared_weight_row_reuses": self.shared_weight_row_reuses,
            "prompt_prefill_profiles": self.prompt_prefill_profiles,
            "selection_batch": self.selection_batch.as_ref().map(Q1TokenSelectionBatch::receipt),
            "sequential_pb1_fallback_allowed": false,
            "immutable_packed_sources_shared": true,
            "mutable_state_lineage_local": true,
            "python_hotpath_crossings": 0,
            "monolith_callback": false,
            "q1_q8_backend": q1_q8_ffn_runtime::report(),
        })
    }
}

fn prompt_prefill_profile_json(profile: q1_q8_ffn_runtime::Q1PromptPrefillProfileReceipt) -> Value {
    json!({
        "expected_blocks": profile.expected_blocks,
        "recorded_blocks": profile.recorded_blocks,
        "event_record_count": profile.event_record_count,
        "attention_input_device_ns": profile.attention_input_device_ns,
        "linear_attention_input_device_ns": profile.linear_attention_input_device_ns,
        "full_attention_input_device_ns": profile.full_attention_input_device_ns,
        "attention_core_device_ns": profile.attention_core_device_ns,
        "linear_attention_core_device_ns": profile.linear_attention_core_device_ns,
        "full_attention_core_device_ns": profile.full_attention_core_device_ns,
        "attention_output_device_ns": profile.attention_output_device_ns,
        "linear_attention_output_device_ns": profile.linear_attention_output_device_ns,
        "full_attention_output_device_ns": profile.full_attention_output_device_ns,
        "residual_norm_device_ns": profile.residual_norm_device_ns,
        "linear_residual_norm_device_ns": profile.linear_residual_norm_device_ns,
        "full_residual_norm_device_ns": profile.full_residual_norm_device_ns,
        "ffn_gate_up_device_ns": profile.ffn_gate_up_device_ns,
        "linear_ffn_gate_up_device_ns": profile.linear_ffn_gate_up_device_ns,
        "full_ffn_gate_up_device_ns": profile.full_ffn_gate_up_device_ns,
        "ffn_down_residual_device_ns": profile.ffn_down_residual_device_ns,
        "linear_ffn_down_residual_device_ns": profile.linear_ffn_down_residual_device_ns,
        "full_ffn_down_residual_device_ns": profile.full_ffn_down_residual_device_ns,
        "linear_block_device_ns": profile.linear_block_device_ns,
        "full_block_device_ns": profile.full_block_device_ns,
        "inter_block_gap_device_ns": profile.inter_block_gap_device_ns,
        "body_device_ns": profile.body_device_ns,
        "activated_down_static_tile8_requested": profile.activated_down_static_tile8_requested,
        "activated_down_static_tile8_uses": profile.activated_down_static_tile8_uses,
        "activated_down_static_tile8_rows": profile.activated_down_static_tile8_rows,
        "prompt_q8_down_tile4_requested": profile.prompt_q8_down_tile4_requested,
        "prompt_q8_down_tile4_requests": profile.prompt_q8_down_tile4_requests,
        "prompt_q8_down_tile4_uses": profile.prompt_q8_down_tile4_uses,
        "prompt_q8_down_tile4_rows": profile.prompt_q8_down_tile4_rows,
        "prompt_q8_down_tile4_quantize_launches": profile.prompt_q8_down_tile4_quantize_launches,
        "prompt_q8_down_tile4_f32_projection_launches_avoided": profile.prompt_q8_down_tile4_f32_projection_launches_avoided,
        "prompt_q8_down_tile4_standalone_silu_launches_avoided": profile.prompt_q8_down_tile4_standalone_silu_launches_avoided,
    })
}

/// Assemble only the bounded cached-body row wave from a sealed activation.
/// Terminal projection and Warden work are intentionally outside this first
/// qualification boundary so body scheduling can be measured independently.
#[doc(hidden)]
pub fn open_qwen35_q1_row_set_body_for_validation(
    activation: Qwen35RuntimeActivation,
    row_count: usize,
    stream_label: &str,
) -> Result<Qwen35Q1RowSetBodyRuntime, String> {
    Ok(open_qwen35_q1_row_set_parts(activation, row_count, stream_label)?.body)
}

struct Qwen35Q1RowSetOpenParts {
    body: Qwen35Q1RowSetBodyRuntime,
    source_session: Qwen35CudaRuntimeSession,
    stream: Arc<CudaSessionStream>,
    catalog: MlfSourceCatalog,
    role_plan: DenseTensorRolePlan,
    runtime: Qwen35Q1RuntimeBinding,
    activation_receipt: Value,
}

fn open_qwen35_q1_row_set_parts(
    activation: Qwen35RuntimeActivation,
    row_count: usize,
    stream_label: &str,
) -> Result<Qwen35Q1RowSetOpenParts, String> {
    if activation.backend_id() != "cuda" || activation.qtype() != "Q1_0" {
        return Err(format!(
            "qwen35_q1_row_set_activation_mismatch:backend={}:qtype={}",
            activation.backend_id(),
            activation.qtype()
        ));
    }
    let runtime = activation.q1_runtime().unwrap_or(Qwen35Q1RuntimeBinding {
        cache_capacity_rows: QWEN35_Q1_PREFILL_MAX_ROWS as u64,
        primary_kv_dtype_code: 1,
        output_projection_threads: 1_024,
        rope_theta: 10_000_000.0,
        top_k: 2,
        rms_epsilon: 1.0e-6,
    });
    if runtime.primary_kv_dtype_code != 1 || runtime.cache_capacity_rows == 0
        || runtime.cache_capacity_rows > QWEN35_Q1_CONTEXT_MAX_ROWS as u64
        || !runtime.rope_theta.is_finite()
        || runtime.rope_theta <= 0.0
    {
        return Err("qwen35_q1_row_set_runtime_binding_invalid".into());
    }
    let role_plan = activation
        .role_plan()
        .cloned()
        .ok_or_else(|| "qwen35_q1_row_set_role_plan_missing".to_string())?;
    if role_plan.blocks.len() != Q1_TOKEN_BODY_BLOCK_COUNT as usize
        || role_plan.embedding.shape.first().copied() != Some(5_120)
    {
        return Err(format!(
            "qwen35_q1_row_set_architecture_shape:blocks={}:embedding={:?}",
            role_plan.blocks.len(),
            role_plan.embedding.shape
        ));
    }

    let activation_receipt = activation.activation_receipt();
    let catalog = activation.catalog().clone();
    let mut source_session = Qwen35CudaRuntimeSession::open(activation)?;
    let stream = Arc::new(CudaSessionStream::create(stream_label)?);
    let mut builder = Qwen35Q1RowSetBodyBuilder::new(
        Arc::clone(&stream),
        role_plan.clone(),
        row_count,
        runtime.cache_capacity_rows,
        runtime.rope_theta,
    )?;
    let islands = dense_cuda_exact_block_islands(&catalog, &role_plan, 0)
        .map_err(|error| format!("qwen35_q1_row_set_source_islands:{error}"))?;
    source_session.admit_token_sources(islands)?;
    for block in 0..role_plan.blocks.len() {
        let stage = source_session
            .take_next_persistent_source_stage_with_host(
                stream.pointer(),
                &format!("{stream_label}.b{block}"),
                |host_stage| builder.prepare_host_state(&catalog, host_stage),
            )?
            .ok_or_else(|| format!("qwen35_q1_row_set_source_stage_missing:b{block}"))?
            .0;
        builder.record_packed_block(Qwen35Q1PackedBlockSources::bind(
            &catalog, &role_plan, stage,
        )?)?;
    }
    if source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{stream_label}.body_trailing"),
        )?
        .is_some()
    {
        return Err("qwen35_q1_row_set_source_stage_trailing".into());
    }
    let body = builder.finish()?;
    Ok(Qwen35Q1RowSetOpenParts {
        body,
        source_session,
        stream,
        catalog,
        role_plan,
        runtime,
        activation_receipt,
    })
}

/// Assemble a complete bounded Q1 row-set owner. Immutable body and terminal
/// sources are shared; recurrent state, KV, hidden scratch, token-I/O scratch,
/// and completion authority remain lineage-local.
pub fn open_qwen35_q1_row_set_owner(
    activation: Qwen35RuntimeActivation,
    row_count: usize,
    stream_label: &str,
) -> Result<Qwen35Q1RowSetOwner, String> {
    let Qwen35Q1RowSetOpenParts {
        body,
        mut source_session,
        stream,
        catalog,
        role_plan,
        runtime,
        activation_receipt,
    } = open_qwen35_q1_row_set_parts(activation, row_count, stream_label)?;

    source_session.admit_token_sources(vec![dense_cuda_exact_terminal_island(
        &catalog, &role_plan, 1,
    )
    .map_err(|error| format!("qwen35_q1_row_set_terminal_island:{error}"))?])?;
    let terminal_stage = source_session
        .take_next_persistent_source_stage(stream.pointer(), &format!("{stream_label}.terminal"))?
        .ok_or_else(|| "qwen35_q1_row_set_terminal_stage_missing".to_string())?;
    if source_session
        .take_next_persistent_source_stage(
            stream.pointer(),
            &format!("{stream_label}.terminal_trailing"),
        )?
        .is_some()
    {
        return Err("qwen35_q1_row_set_terminal_stage_trailing".into());
    }
    let source_activation_count = source_session.persistent_source_count();
    if source_activation_count != role_plan.role_count() as u64 {
        return Err(format!(
            "qwen35_q1_row_set_source_activation_count:{source_activation_count}!={}",
            role_plan.role_count()
        ));
    }
    let hidden_size = role_plan
        .embedding
        .shape
        .first()
        .copied()
        .ok_or_else(|| "qwen35_q1_row_set_hidden_missing".to_string())?
        as u64;
    let vocab_size = role_plan
        .embedding
        .shape
        .get(1)
        .copied()
        .ok_or_else(|| "qwen35_q1_row_set_vocab_missing".to_string())? as u64;
    let slots = role_plan.source_slots();
    let first = Q1TokenIoSession::bind(
        Arc::clone(&stream),
        terminal_stage,
        Q1TokenIoSourceSlots {
            embedding: slots.embedding,
            output_norm: slots.final_norm,
            output_head: slots.output_head,
        },
        vocab_size,
        hidden_size,
        runtime.top_k,
        runtime.output_projection_threads,
        runtime.rms_epsilon,
    )?;
    let mut token_io = Vec::with_capacity(row_count);
    token_io.push(first);
    for row in 1..row_count {
        token_io
            .push(token_io[0].fork_shared(&format!("{stream_label}.row{row}.token_io_scratch"))?);
    }
    Ok(Qwen35Q1RowSetOwner {
        body,
        token_io,
        activation_receipt,
        source_receipt: source_session.receipt(),
        source_activation_count,
    })
}

fn component_result(
    receipt: &q1_q8_ffn_runtime::Q1TokenBodyReceipt,
) -> Q1TokenBodyComponentResultV1 {
    Q1TokenBodyComponentResultV1 {
        abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
        struct_size: size_of::<Q1TokenBodyComponentResultV1>() as u32,
        status: Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
        operation: 1,
        blocks_executed: receipt.blocks_executed,
        linear_blocks_executed: receipt.linear_blocks_executed,
        full_blocks_executed: receipt.full_blocks_executed,
        cache_rows_after: receipt.cache_rows_after,
        elapsed_us: receipt.elapsed_us,
        projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
        kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
        completion_count: 1,
        requested_policy_flags: receipt.requested_policy_flags,
        effective_policy_flags: receipt.effective_policy_flags,
        host_submission_count: receipt.host_submission_count,
        graph_capture_count: receipt.graph_capture_count,
        graph_launch_count: receipt.graph_launch_count,
        graph_node_count: receipt.graph_node_count,
        reserved: [0; 2],
    }
}

fn row_set_fingerprint(calls: &[Q1TokenBodyExecuteCallV1]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.qwen35.q1-row-set.v1\0");
    digest.update((calls.len() as u64).to_le_bytes());
    for call in calls {
        digest.update(call.role_plan_fingerprint_sha256);
        digest.update(call.token_plan_fingerprint_sha256);
        digest.update(call.cache_rows_before.to_le_bytes());
        digest.update(call.initial_hidden_device_address.to_le_bytes());
        digest.update(call.final_hidden_device_address.to_le_bytes());
    }
    digest.finalize().into()
}

fn hex_sha256(value: [u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_backend_cuda::q1_token_body_contract::{
        Q1_TOKEN_BODY_FULL_BLOCK_COUNT, Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
    };

    #[test]
    fn row_set_fingerprint_binds_every_lineage_identity() {
        let call = |seed: u8| Q1TokenBodyExecuteCallV1 {
            abi_version: 1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
            block_plan_address: u64::from(seed) + 1,
            block_count: Q1_TOKEN_BODY_BLOCK_COUNT,
            linear_calls_address: u64::from(seed) + 2,
            linear_call_count: Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT,
            full_calls_address: u64::from(seed) + 3,
            full_call_count: Q1_TOKEN_BODY_FULL_BLOCK_COUNT,
            stream_address: 9,
            cache_rows_before: u64::from(seed),
            initial_hidden_device_address: u64::from(seed) + 4,
            final_hidden_device_address: u64::from(seed) + 5,
            role_plan_fingerprint_sha256: [7; 32],
            token_plan_fingerprint_sha256: [seed; 32],
            execution_policy_flags: 0,
            reserved: [0; 7],
        };
        let first = row_set_fingerprint(&[call(1), call(2)]);
        assert_ne!(first, [0; 32]);
        assert_ne!(first, row_set_fingerprint(&[call(2), call(1)]));
    }
}
