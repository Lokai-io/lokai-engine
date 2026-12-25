//! Product-shaped adaptive execution over the modular Bonsai Q1 row-set body.

use crate::{
    Qwen35AdaptiveCompletionContract, Qwen35AdaptiveCompletionState, Qwen35Q1PrefixStateCheckpoint,
    Qwen35Q1RowSetOwner,
};
use lokai_backend_cuda::q1_token_body_session::Q1TokenBodyExecutionReceipt;
use lokai_backend_cuda::q1_token_io_session::Q1TokenSelection;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35Q1PromptPrefillMode {
    ExactBlockMajor,
    PairedTokenMajor,
    SharedPrefixFork,
}

impl Qwen35Q1PromptPrefillMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactBlockMajor => "exact_block_major",
            Self::PairedTokenMajor => "paired_token_major",
            Self::SharedPrefixFork => "shared_prefix_fork",
        }
    }
}

#[derive(Clone, Debug)]
struct RowState {
    contract: Qwen35AdaptiveCompletionContract,
    warden: Qwen35AdaptiveCompletionState,
    admitted_decode_steps: usize,
    lease_end: usize,
    lease_tokens: Vec<usize>,
    prompt_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    token_trace: Vec<Q1TokenSelection>,
    prompt_body: Vec<Q1TokenBodyExecutionReceipt>,
    decode_body: Vec<Q1TokenBodyExecutionReceipt>,
    pending_selection: Option<Q1TokenSelection>,
    output_head_executions: u64,
    continuation_count: u64,
    complete: bool,
}

impl RowState {
    fn new(
        contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
    ) -> Result<Self, String> {
        validate_contract(&contract, admitted_decode_steps)?;
        let lease_end = if contract.enabled {
            contract.initial_decode_steps.min(admitted_decode_steps)
        } else {
            admitted_decode_steps
        };
        Ok(Self {
            warden: Qwen35AdaptiveCompletionState::new(&contract),
            contract,
            admitted_decode_steps,
            lease_end,
            lease_tokens: Vec::new(),
            prompt_token_ids: Vec::new(),
            generated_token_ids: Vec::new(),
            token_trace: Vec::new(),
            prompt_body: Vec::new(),
            decode_body: Vec::new(),
            pending_selection: None,
            output_head_executions: 0,
            continuation_count: 0,
            complete: false,
        })
    }

    fn observe_selection(&mut self, selection: &Q1TokenSelection) -> Result<u32, String> {
        let token_id = validate_selection(selection)?;
        self.token_trace.push(selection.clone());
        self.generated_token_ids.push(token_id);
        self.lease_tokens.push(token_id as usize);
        if self.warden.observe(&self.contract, &self.lease_tokens) {
            self.complete = true;
            return Ok(token_id);
        }
        if self.generated_token_ids.len() >= self.lease_end {
            self.warden.finalize_budget(&self.contract);
            if self.warden.terminated_by == "max_decode_steps"
                && self.contract.continuation_enabled
                && self.generated_token_ids.len() < self.admitted_decode_steps
            {
                self.warden.resume_healthy_lease()?;
                self.continuation_count = self.continuation_count.saturating_add(1);
                self.lease_tokens.clear();
                self.lease_end = self.admitted_decode_steps;
            } else {
                self.complete = true;
            }
        }
        Ok(token_id)
    }

    fn receipt(&self, row: usize) -> Value {
        json!({
            "row": row,
            "prompt_tokens": self.prompt_token_ids.len(),
            "generated_tokens": self.generated_token_ids.len(),
            "token_trace": self.token_trace.iter().enumerate().map(|(token_ordinal, selection)| json!({
                "token_ordinal": token_ordinal,
                "topk_ids": selection.indices,
                "topk_values": selection.values,
                "nonfinite_count": selection.nonfinite_count,
            })).collect::<Vec<_>>(),
            "prompt_body_executions": self.prompt_body.len(),
            "cached_body_executions": self.decode_body.len(),
            "output_head_executions": self.output_head_executions,
            "continuation_count": self.continuation_count,
            "complete": self.complete,
            "completion_contract": self.contract.as_json(self.admitted_decode_steps),
            "warden": self.warden.as_json(&self.contract, self.generated_token_ids.len()),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Qwen35Q1RowExecution {
    pub row: usize,
    pub generated_token_ids: Vec<u32>,
    pub token_trace: Vec<Q1TokenSelection>,
    pub warden: Value,
    pub receipt: Value,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q1RowSetSessionExecution {
    pub rows: Vec<Qwen35Q1RowExecution>,
    pub receipt: Value,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q1BoundedRowWork {
    pub logical_row_id: u64,
    pub prompt_token_ids: Vec<u32>,
    pub completion_contract: Qwen35AdaptiveCompletionContract,
    pub admitted_decode_steps: usize,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q1BoundedRowExecution {
    pub logical_row_id: u64,
    pub physical_row: usize,
    pub generated_token_ids: Vec<u32>,
    pub token_trace: Vec<Q1TokenSelection>,
    pub warden: Value,
    pub receipt: Value,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q1BoundedWorkerExecution {
    pub rows: Vec<Qwen35Q1BoundedRowExecution>,
    pub receipt: Value,
}

pub struct Qwen35Q1BoundedWorker {
    owner: Option<Qwen35Q1RowSetOwner>,
    physical_width: usize,
    completed_waves: u64,
    prompt_prefill_mode: Qwen35Q1PromptPrefillMode,
}

unsafe impl Send for Qwen35Q1BoundedWorker {}

pub struct Qwen35Q1NativeRowSetSession {
    owner: Qwen35Q1RowSetOwner,
    rows: Vec<RowState>,
    prompt_wall_us: u64,
    decode_wall_us: u64,
    physical_body_waves: u64,
    narrow_tail_body_executions: u64,
    physical_body_elapsed_us: u64,
    physical_body_kernel_launches: u64,
    physical_body_weight_row_reuses: u64,
    prompt_prefill_mode: Qwen35Q1PromptPrefillMode,
    shared_prefix_token_count: usize,
    shared_prefix_prefill_once: bool,
    shared_prefix_forks: Vec<Value>,
}

unsafe impl Send for Qwen35Q1NativeRowSetSession {}

impl Qwen35Q1RowSetOwner {
    pub fn into_session(
        self,
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        logical_width: usize,
    ) -> Result<Qwen35Q1NativeRowSetSession, String> {
        let row_contracts = (0..logical_width)
            .map(|_| (completion_contract.clone(), admitted_decode_steps))
            .collect();
        Qwen35Q1NativeRowSetSession::new(
            self,
            row_contracts,
            Qwen35Q1PromptPrefillMode::ExactBlockMajor,
        )
    }

    /// Opens independent governed lineages over one immutable model source island.
    pub fn into_session_with_contracts(
        self,
        row_contracts: Vec<(Qwen35AdaptiveCompletionContract, usize)>,
    ) -> Result<Qwen35Q1NativeRowSetSession, String> {
        Qwen35Q1NativeRowSetSession::new(
            self,
            row_contracts,
            Qwen35Q1PromptPrefillMode::ExactBlockMajor,
        )
    }

    pub fn into_session_with_contracts_and_prefill_mode(
        self,
        row_contracts: Vec<(Qwen35AdaptiveCompletionContract, usize)>,
        prompt_prefill_mode: Qwen35Q1PromptPrefillMode,
    ) -> Result<Qwen35Q1NativeRowSetSession, String> {
        Qwen35Q1NativeRowSetSession::new(self, row_contracts, prompt_prefill_mode)
    }

    pub fn into_bounded_worker(self) -> Qwen35Q1BoundedWorker {
        let physical_width = self.row_count();
        Qwen35Q1BoundedWorker {
            owner: Some(self),
            physical_width,
            completed_waves: 0,
            prompt_prefill_mode: Qwen35Q1PromptPrefillMode::ExactBlockMajor,
        }
    }

    pub fn into_bounded_worker_with_prefill_mode(
        self,
        prompt_prefill_mode: Qwen35Q1PromptPrefillMode,
    ) -> Qwen35Q1BoundedWorker {
        let mut worker = self.into_bounded_worker();
        worker.prompt_prefill_mode = prompt_prefill_mode;
        worker
    }
}

impl Qwen35Q1BoundedWorker {
    pub fn into_owner(mut self) -> Result<Qwen35Q1RowSetOwner, String> {
        self.owner
            .take()
            .ok_or_else(|| "qwen35_q1_bounded_worker_owner_missing".to_string())
    }

    pub fn execute(
        &mut self,
        work: Vec<Qwen35Q1BoundedRowWork>,
    ) -> Result<Qwen35Q1BoundedWorkerExecution, String> {
        if work.is_empty() {
            return Err("qwen35_q1_bounded_worker_empty".into());
        }
        let mut logical_ids = HashSet::with_capacity(work.len());
        for row in &work {
            if row.prompt_token_ids.is_empty() {
                return Err(format!(
                    "qwen35_q1_bounded_worker_prompt_empty:{}",
                    row.logical_row_id
                ));
            }
            if !logical_ids.insert(row.logical_row_id) {
                return Err(format!(
                    "qwen35_q1_bounded_worker_duplicate_row:{}",
                    row.logical_row_id
                ));
            }
        }

        let started = Instant::now();
        let mut rows = Vec::with_capacity(work.len());
        let mut wave_receipts = Vec::with_capacity(work.len().div_ceil(self.physical_width));
        let mut rearm_receipts = Vec::new();
        let mut global_prefix_receipts = Vec::new();
        let mut global_first_wave_forks = Vec::new();
        let mut global_prefix_checkpoint: Option<Qwen35Q1PrefixStateCheckpoint> = None;
        let mut global_prefix_capture = Value::Null;
        let mut global_prefix_restores = Vec::new();
        let mut global_prefix_token_count = 0usize;
        let mut global_prefix_establish_us = 0u64;
        if self.prompt_prefill_mode == Qwen35Q1PromptPrefillMode::SharedPrefixFork
            && work.len() > self.physical_width
        {
            let all_prompts = work
                .iter()
                .map(|row| row.prompt_token_ids.clone())
                .collect::<Vec<_>>();
            let prefix_rows = shared_prefix_token_count(&all_prompts);
            if prefix_rows == 0 || all_prompts.iter().any(|prompt| prompt.len() <= prefix_rows) {
                return Err(format!(
                    "qwen35_q1_bounded_worker_global_prefix_not_proper:{prefix_rows}"
                ));
            }
            let prefix_started = Instant::now();
            let mut owner = self
                .owner
                .take()
                .ok_or_else(|| "qwen35_q1_bounded_worker_owner_missing".to_string())?;
            let (receipts, first_wave_forks, checkpoint, capture) = owner
                .capture_shared_prefix_checkpoint(
                    &all_prompts[0][..prefix_rows],
                    self.physical_width.min(work.len()),
                )?;
            global_prefix_establish_us = elapsed_us(prefix_started);
            global_prefix_receipts = receipts;
            global_first_wave_forks = first_wave_forks;
            global_prefix_checkpoint = Some(checkpoint);
            global_prefix_capture = capture;
            global_prefix_token_count = prefix_rows;
            self.owner = Some(owner);
        }
        for (wave_index, wave) in work.chunks(self.physical_width).enumerate() {
            let mut owner = self
                .owner
                .take()
                .ok_or_else(|| "qwen35_q1_bounded_worker_owner_missing".to_string())?;
            if self.completed_waves > 0 || wave_index > 0 {
                rearm_receipts.extend(owner.rearm_independent_rows(wave.len())?);
            }
            if wave_index > 0 {
                if let Some(checkpoint) = global_prefix_checkpoint.as_ref() {
                    global_prefix_restores
                        .push(owner.restore_shared_prefix_checkpoint(checkpoint)?);
                }
            }
            let contracts = wave
                .iter()
                .map(|row| (row.completion_contract.clone(), row.admitted_decode_steps))
                .collect();
            let prompts = wave
                .iter()
                .map(|row| row.prompt_token_ids.clone())
                .collect::<Vec<_>>();
            let mut session = owner.into_session_with_contracts_and_prefill_mode(
                contracts,
                self.prompt_prefill_mode,
            )?;
            if global_prefix_checkpoint.is_some() {
                session.execute_prompt_suffixes_from_shared_prefix(
                    &prompts,
                    global_prefix_token_count,
                    &global_prefix_receipts,
                    if wave_index == 0 {
                        Some(&global_first_wave_forks)
                    } else {
                        None
                    },
                )?;
            } else {
                session.execute_prompts(&prompts)?;
            }
            session.execute_adaptive_decode()?;
            let (owner, execution) = session.finish_reusable();
            self.owner = Some(owner);
            for (work_row, row) in wave.iter().zip(execution.rows) {
                rows.push(Qwen35Q1BoundedRowExecution {
                    logical_row_id: work_row.logical_row_id,
                    physical_row: row.row,
                    generated_token_ids: row.generated_token_ids,
                    token_trace: row.token_trace,
                    warden: row.warden,
                    receipt: row.receipt,
                });
            }
            wave_receipts.push(execution.receipt);
            self.completed_waves = self.completed_waves.saturating_add(1);
        }
        let elapsed_us = elapsed_us(started);
        let generated_tokens = rows
            .iter()
            .map(|row| row.generated_token_ids.len() as u64)
            .sum::<u64>();
        let receipt = json!({
            "schema_version": "lokai.qwen35.q1_bounded_worker.v1",
            "owner": "lokai_model_qwen36::q1_row_set_runtime",
            "logical_width": rows.len(),
            "physical_width": self.physical_width,
            "wave_count": wave_receipts.len(),
            "completed_waves_total": self.completed_waves,
            "source_owner_reused": wave_receipts.len() > 1 || self.completed_waves > wave_receipts.len() as u64,
            "prompt_prefill_mode": self.prompt_prefill_mode.as_str(),
            "global_shared_prefix_checkpoint": {
                "applied": global_prefix_checkpoint.is_some(),
                "prefix_token_count": global_prefix_token_count,
                "prefix_body_execution_count": if global_prefix_checkpoint.is_some() { 1 } else { 0 },
                "first_wave_prefix_fork_before_capture": global_prefix_checkpoint.is_some(),
                "first_wave_prefix_fork_count": global_first_wave_forks.len(),
                "prefix_establish_elapsed_us": global_prefix_establish_us,
                "capture": global_prefix_capture,
                "restores": global_prefix_restores,
                "restore_count": if global_prefix_checkpoint.is_some() { wave_receipts.len().saturating_sub(1) } else { 0 },
                "prefill_once_globally": global_prefix_checkpoint.is_some(),
                "device_only": global_prefix_checkpoint.is_some(),
                "host_materialization": false,
                "immutable_model_sources_included": false,
            },
            "mutable_state_rearm_count": rearm_receipts.len(),
            "rearm_receipts": rearm_receipts,
            "generated_tokens": generated_tokens,
            "elapsed_us": elapsed_us,
            "aggregate_generated_tokens_per_second": if elapsed_us == 0 { 0.0 } else { generated_tokens as f64 * 1_000_000.0 / elapsed_us as f64 },
            "waves": wave_receipts,
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        });
        Ok(Qwen35Q1BoundedWorkerExecution { rows, receipt })
    }
}

impl Qwen35Q1NativeRowSetSession {
    fn new(
        owner: Qwen35Q1RowSetOwner,
        row_contracts: Vec<(Qwen35AdaptiveCompletionContract, usize)>,
        prompt_prefill_mode: Qwen35Q1PromptPrefillMode,
    ) -> Result<Self, String> {
        let logical_width = row_contracts.len();
        if logical_width == 0 || logical_width > owner.row_count() {
            return Err(format!(
                "qwen35_q1_row_set_logical_width:{logical_width}:physical={}",
                owner.row_count()
            ));
        }
        let rows = row_contracts
            .into_iter()
            .map(|(contract, admitted_decode_steps)| RowState::new(contract, admitted_decode_steps))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            owner,
            rows,
            prompt_wall_us: 0,
            decode_wall_us: 0,
            physical_body_waves: 0,
            narrow_tail_body_executions: 0,
            physical_body_elapsed_us: 0,
            physical_body_kernel_launches: 0,
            physical_body_weight_row_reuses: 0,
            prompt_prefill_mode,
            shared_prefix_token_count: 0,
            shared_prefix_prefill_once: false,
            shared_prefix_forks: Vec::new(),
        })
    }

    pub fn execute_prompts(&mut self, prompts: &[Vec<u32>]) -> Result<(), String> {
        if prompts.len() != self.rows.len() || prompts.iter().any(Vec::is_empty) {
            return Err(format!(
                "qwen35_q1_row_set_prompt_shape:{}!={}",
                prompts.len(),
                self.rows.len()
            ));
        }
        if self
            .rows
            .iter()
            .any(|row| !row.prompt_token_ids.is_empty() || !row.generated_token_ids.is_empty())
        {
            return Err("qwen35_q1_row_set_prompt_already_established".into());
        }
        let started = Instant::now();
        let prompt_results = match self.prompt_prefill_mode {
            Qwen35Q1PromptPrefillMode::ExactBlockMajor => {
                let mut results = Vec::with_capacity(prompts.len());
                for (row, prompt) in prompts.iter().enumerate() {
                    results.push(self.owner.body.execute_prompt_row(
                        row,
                        prompt,
                        &mut self.owner.token_io[row],
                    )?);
                }
                results
            }
            Qwen35Q1PromptPrefillMode::PairedTokenMajor => self
                .owner
                .body
                .execute_prompt_rows_token_major(prompts, &mut self.owner.token_io)?,
            Qwen35Q1PromptPrefillMode::SharedPrefixFork => {
                let prefix_rows = shared_prefix_token_count(prompts);
                if prefix_rows == 0 || prompts.iter().any(|prompt| prompt.len() <= prefix_rows) {
                    return Err(format!(
                        "qwen35_q1_row_set_shared_prefix_not_proper:{prefix_rows}"
                    ));
                }
                let prefix = prompts[0][..prefix_rows].to_vec();
                let (prefix_receipts, _ignored_prefix_selection) = self
                    .owner
                    .body
                    .execute_prompt_row(0, &prefix, &mut self.owner.token_io[0])?;
                self.shared_prefix_forks =
                    self.owner
                        .body
                        .fork_shared_prefix(0, prompts.len(), prefix_rows as u64)?;
                let suffixes = prompts
                    .iter()
                    .map(|prompt| prompt[prefix_rows..].to_vec())
                    .collect::<Vec<_>>();
                let mut results = self
                    .owner
                    .body
                    .execute_prompt_rows_token_major(&suffixes, &mut self.owner.token_io)?;
                results[0].0.splice(0..0, prefix_receipts);
                self.shared_prefix_token_count = prefix_rows;
                self.shared_prefix_prefill_once = true;
                results
            }
        };
        for (row, ((receipts, selection), prompt)) in
            prompt_results.into_iter().zip(prompts).enumerate()
        {
            self.rows[row].prompt_body = receipts;
            self.rows[row].pending_selection = Some(selection);
            self.rows[row].output_head_executions =
                self.rows[row].output_head_executions.saturating_add(1);
            self.rows[row].prompt_token_ids.extend_from_slice(prompt);
        }
        self.owner
            .body
            .synchronize("qwen35_q1_native_row_set.prompt_complete")?;
        self.prompt_wall_us = elapsed_us(started);
        Ok(())
    }

    fn execute_prompt_suffixes_from_shared_prefix(
        &mut self,
        prompts: &[Vec<u32>],
        prefix_rows: usize,
        prefix_receipts: &[Q1TokenBodyExecutionReceipt],
        preforked_receipts: Option<&[Value]>,
    ) -> Result<(), String> {
        if prompts.len() != self.rows.len()
            || prompts.is_empty()
            || prefix_rows == 0
            || prefix_receipts.is_empty()
            || prompts.iter().any(|prompt| prompt.len() <= prefix_rows)
            || prompts
                .iter()
                .any(|prompt| prompt[..prefix_rows] != prompts[0][..prefix_rows])
        {
            return Err(format!(
                "qwen35_q1_row_set_checkpoint_suffix_shape:prompts={}:rows={}:prefix={prefix_rows}",
                prompts.len(),
                self.rows.len()
            ));
        }
        if self
            .rows
            .iter()
            .any(|row| !row.prompt_token_ids.is_empty() || !row.generated_token_ids.is_empty())
        {
            return Err("qwen35_q1_row_set_checkpoint_prompt_already_established".into());
        }
        if self.owner.body.cache_rows(0)? != Some(prefix_rows as u64) {
            return Err(format!(
                "qwen35_q1_row_set_checkpoint_source_rows:{:?}!={prefix_rows}",
                self.owner.body.cache_rows(0)?
            ));
        }
        let started = Instant::now();
        self.shared_prefix_forks = match preforked_receipts {
            Some(receipts) => {
                if receipts.len() != prompts.len().saturating_sub(1)
                    || (0..prompts.len()).any(|row| {
                        self.owner.body.cache_rows(row).ok().flatten() != Some(prefix_rows as u64)
                    })
                {
                    return Err("qwen35_q1_row_set_checkpoint_prefork_invalid".into());
                }
                receipts.to_vec()
            }
            None if prompts.len() > 1 => {
                self.owner
                    .body
                    .fork_shared_prefix(0, prompts.len(), prefix_rows as u64)?
            }
            None => Vec::new(),
        };
        let suffixes = prompts
            .iter()
            .map(|prompt| prompt[prefix_rows..].to_vec())
            .collect::<Vec<_>>();
        let mut prompt_results = self
            .owner
            .body
            .execute_prompt_rows_token_major(&suffixes, &mut self.owner.token_io)?;
        prompt_results[0]
            .0
            .splice(0..0, prefix_receipts.iter().cloned());
        for (row, ((receipts, selection), prompt)) in
            prompt_results.into_iter().zip(prompts).enumerate()
        {
            self.rows[row].prompt_body = receipts;
            self.rows[row].pending_selection = Some(selection);
            self.rows[row].output_head_executions =
                self.rows[row].output_head_executions.saturating_add(1);
            self.rows[row].prompt_token_ids.extend_from_slice(prompt);
        }
        self.owner
            .body
            .synchronize("qwen35_q1_native_row_set.checkpoint_prompt_complete")?;
        self.prompt_wall_us = elapsed_us(started);
        self.shared_prefix_token_count = prefix_rows;
        self.shared_prefix_prefill_once = true;
        Ok(())
    }

    pub fn execute_adaptive_decode(&mut self) -> Result<(), String> {
        if self.rows.iter().any(|row| row.prompt_token_ids.is_empty()) {
            return Err("qwen35_q1_row_set_prompt_missing".into());
        }
        if self
            .rows
            .iter()
            .any(|row| !row.generated_token_ids.is_empty())
        {
            return Err("qwen35_q1_row_set_decode_already_started".into());
        }
        let started = Instant::now();
        loop {
            let active = self
                .rows
                .iter()
                .enumerate()
                .filter_map(|(row, state)| (!state.complete).then_some(row))
                .collect::<Vec<_>>();
            if active.is_empty() {
                break;
            }

            let mut selections = Vec::with_capacity(active.len());
            let mut projection_rows = Vec::new();
            for &row in &active {
                if let Some(selection) = self.rows[row].pending_selection.take() {
                    selections.push((row, selection));
                } else {
                    projection_rows.push(row);
                }
            }
            if !projection_rows.is_empty() {
                selections.extend(
                    self.owner
                        .body
                        .execute_output_heads(&projection_rows, &mut self.owner.token_io)?,
                );
                selections.sort_unstable_by_key(|(row, _)| *row);
            }
            let mut advance = Vec::with_capacity(selections.len());
            for (row, selection) in selections {
                if !projection_rows.contains(&row) {
                    debug_assert_eq!(self.rows[row].output_head_executions, 1);
                } else {
                    self.rows[row].output_head_executions =
                        self.rows[row].output_head_executions.saturating_add(1);
                }
                let token_id = self.rows[row].observe_selection(&selection)?;
                if !self.rows[row].complete {
                    advance.push((row, token_id));
                }
            }
            if advance.is_empty() {
                continue;
            }

            self.owner
                .body
                .publish_tokens(&advance, &mut self.owner.token_io)?;
            let paired_count = advance.len() & !1usize;
            if paired_count >= 2 {
                let selected = advance[..paired_count]
                    .iter()
                    .map(|(row, _)| {
                        Ok((
                            *row,
                            self.owner
                                .body
                                .cache_rows(*row)?
                                .ok_or_else(|| format!("qwen35_q1_row_set_cache_missing:{row}"))?,
                        ))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let execution = self.owner.body.execute_cached_rows(&selected)?;
                self.physical_body_waves = self.physical_body_waves.saturating_add(1);
                self.physical_body_elapsed_us = self
                    .physical_body_elapsed_us
                    .saturating_add(execution.aggregate.elapsed_us);
                self.physical_body_kernel_launches = self
                    .physical_body_kernel_launches
                    .saturating_add(execution.aggregate.kernel_launch_count);
                self.physical_body_weight_row_reuses = self
                    .physical_body_weight_row_reuses
                    .saturating_add(execution.aggregate.shared_weight_row_reuses);
                for ((row, _), receipt) in selected.iter().zip(execution.rows) {
                    self.rows[*row].decode_body.push(receipt);
                }
            }
            if let Some(&(row, _)) = advance.get(paired_count) {
                let cache_rows = self
                    .owner
                    .body
                    .cache_rows(row)?
                    .ok_or_else(|| format!("qwen35_q1_row_set_tail_cache_missing:{row}"))?;
                let receipt = self.owner.body.execute_cached_row(row, cache_rows)?;
                self.rows[row].decode_body.push(receipt);
                self.narrow_tail_body_executions =
                    self.narrow_tail_body_executions.saturating_add(1);
            }
        }
        self.decode_wall_us = elapsed_us(started);
        Ok(())
    }

    pub fn finish(self) -> Qwen35Q1RowSetSessionExecution {
        Qwen35Q1RowSetSessionExecution {
            rows: self.row_executions(),
            receipt: self.receipt(),
        }
    }

    pub fn finish_reusable(self) -> (Qwen35Q1RowSetOwner, Qwen35Q1RowSetSessionExecution) {
        let execution = Qwen35Q1RowSetSessionExecution {
            rows: self.row_executions(),
            receipt: self.receipt(),
        };
        (self.owner, execution)
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q1_native_row_set_session.v1",
            "owner": "lokai_model_qwen36::q1_row_set_runtime",
            "logical_width": self.rows.len(),
            "physical_width": self.owner.row_count(),
            "execution_order": "token_major_block_major_paired_ffn",
            "prompt_prefill_mode": self.prompt_prefill_mode.as_str(),
            "prompt_wall_us": self.prompt_wall_us,
            "shared_prefix_token_count": self.shared_prefix_token_count,
            "shared_prefix_prefill_once": self.shared_prefix_prefill_once,
            "shared_prefix": {
                "path": if self.shared_prefix_prefill_once {
                    "single_body_prefill_device_state_fork"
                } else {
                    "not_applied"
                },
                "source_row": if self.shared_prefix_prefill_once {
                    Value::from(0)
                } else {
                    Value::Null
                },
                "target_forks": self.shared_prefix_forks,
                "host_materialization": false,
                "immutable_sources_replayed": false,
            },
            "decode_wall_us": self.decode_wall_us,
            "physical_body_waves": self.physical_body_waves,
            "narrow_tail_body_executions": self.narrow_tail_body_executions,
            "narrow_tail_policy": "pb1_only_after_warden_width_drop",
            "physical_body_elapsed_us": self.physical_body_elapsed_us,
            "physical_body_kernel_launches": self.physical_body_kernel_launches,
            "physical_body_weight_row_reuses": self.physical_body_weight_row_reuses,
            "terminal_sources_shared": true,
            "mutable_state_lineage_local": true,
            "rows": self.rows.iter().enumerate().map(|(row, state)| state.receipt(row)).collect::<Vec<_>>(),
            "runtime": self.owner.receipt(),
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        })
    }

    fn row_executions(&self) -> Vec<Qwen35Q1RowExecution> {
        self.rows
            .iter()
            .enumerate()
            .map(|(row, state)| Qwen35Q1RowExecution {
                row,
                generated_token_ids: state.generated_token_ids.clone(),
                token_trace: state.token_trace.clone(),
                warden: state
                    .warden
                    .as_json(&state.contract, state.generated_token_ids.len()),
                receipt: state.receipt(row),
            })
            .collect()
    }
}

fn validate_contract(
    contract: &Qwen35AdaptiveCompletionContract,
    admitted_decode_steps: usize,
) -> Result<(), String> {
    if admitted_decode_steps == 0
        || contract.min_decode_steps == 0
        || contract.min_decode_steps > admitted_decode_steps
        || contract.initial_decode_steps == 0
        || contract.initial_decode_steps > admitted_decode_steps
        || (contract.enabled && contract.stop_token_ids.is_empty())
    {
        return Err("qwen35_q1_row_set_completion_contract_invalid".into());
    }
    Ok(())
}

fn validate_selection(selection: &Q1TokenSelection) -> Result<u32, String> {
    if selection.nonfinite_count != 0
        || selection.indices.is_empty()
        || selection.values.len() != selection.indices.len()
        || selection.values.iter().any(|value| !value.is_finite())
    {
        return Err("qwen35_q1_row_set_selection_invalid".into());
    }
    Ok(selection.indices[0])
}

fn shared_prefix_token_count(prompts: &[Vec<u32>]) -> usize {
    let Some(first) = prompts.first() else {
        return 0;
    };
    let maximum = prompts.iter().map(Vec::len).min().unwrap_or_default();
    (0..maximum)
        .take_while(|&index| {
            prompts
                .iter()
                .skip(1)
                .all(|prompt| prompt[index] == first[index])
        })
        .count()
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_contract_keeps_decode_authority_bounded() {
        let contract = Qwen35AdaptiveCompletionContract::from_json(
            r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":1,"initial_decode_steps":2,"continuation_enabled":true,"stop_token_ids":[9]}"#,
            8,
            32,
        )
        .unwrap();
        assert!(validate_contract(&contract, 8).is_ok());
        assert!(validate_contract(&contract, 1).is_err());
    }

    #[test]
    fn invalid_selection_fails_closed() {
        let selection = Q1TokenSelection {
            values: vec![f32::NAN],
            indices: vec![1],
            nonfinite_count: 0,
        };
        assert!(validate_selection(&selection).is_err());
    }

    #[test]
    fn shared_prefix_count_stops_before_first_lineage_difference() {
        assert_eq!(
            shared_prefix_token_count(&[vec![1, 2, 3, 4], vec![1, 2, 8, 4], vec![1, 2, 9],]),
            2
        );
        assert_eq!(shared_prefix_token_count(&[]), 0);
    }
}
