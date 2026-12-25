//! Product-shaped variable-width execution over the qualified Q4 PB4 body.

use crate::{
    Qwen35AdaptiveCompletionContract, Qwen35AdaptiveCompletionState, Qwen35Q4CachedDecodeMode,
    Qwen35Q4PrefixStateCheckpoint, Qwen35Q4PromptPrefillMode, Qwen35Q4RowSetBodyRuntime,
    Qwen35Q4TokenTrace,
};
use lokai_backend_cuda::q4_token_body_session::Q4TokenBodyExecutionReceipt;
use lokai_backend_cuda::q4_token_io_session::{
    Q4TokenIoExecutionReceipt, Q4TokenIoSession, Q4TokenSelection,
};
use lokai_runtime_core::{
    emit_action_progress_payload, LogicalRowId, PromptSetScheduler, PromptSetSchedulerConfig,
    PromptSetSchedulerReceipt,
};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::Instant;

const PHYSICAL_ROW_WIDTH: usize = 4;
const PROMPT_CHUNK_ROWS: usize = 256;
const INDEPENDENT_PROMPT_BATCH_MIN_ROWS: usize = 1;
const INDEPENDENT_PROMPT_BATCH_MAX_ROWS: usize = 256;

fn action_progress_every() -> usize {
    std::env::var("LOKAI_ACTION_MODEL_PROGRESS_EVERY")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(8)
}

fn emit_action_model_progress(stage: &str, fields: Value) {
    let mut payload = json!({
        "schema_version": "lokai.native.model_progress.v1",
        "stage": stage,
        "contains_model_text": false,
        "contains_token_payloads": false,
    });
    if let (Some(target), Some(source)) = (payload.as_object_mut(), fields.as_object()) {
        target.extend(source.clone());
    }
    emit_action_progress_payload(&payload);
}

fn q4_independent_prompt_batch_requested() -> bool {
    matches!(
        std::env::var("LOKAI_Q4_ROW_SET_BATCHED_PROMPT")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn q4_independent_prompt_batch_full_attention_rows4_requested() -> bool {
    matches!(
        std::env::var("LOKAI_Q4_ROW_SET_BATCHED_PROMPT_FULL_ATTENTION_ROWS4")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn q4_independent_prompt_batch_rows(suffixes: &[Vec<u32>]) -> Option<Vec<usize>> {
    (suffixes.len() == PHYSICAL_ROW_WIDTH
        && suffixes
            .iter()
            .all(|suffix| suffix.len() >= INDEPENDENT_PROMPT_BATCH_MAX_ROWS))
    .then(|| suffixes.iter().map(Vec::len).collect())
}

fn q4_independent_prompt_batch_capacity_rows(sequence_rows: &[usize]) -> Option<usize> {
    (sequence_rows.len() == PHYSICAL_ROW_WIDTH
        && sequence_rows
            .iter()
            .all(|rows| *rows >= INDEPENDENT_PROMPT_BATCH_MIN_ROWS))
    .then(|| {
        sequence_rows
            .iter()
            .copied()
            .map(|rows| rows.min(INDEPENDENT_PROMPT_BATCH_MAX_ROWS))
            .sum()
    })
}

fn q4_independent_prompt_batch_capacity(
    prompts: &[Vec<u32>],
    prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
) -> usize {
    q4_independent_prompt_batch_capacity_for_request(
        prompts,
        prompt_prefill_mode,
        q4_independent_prompt_batch_requested(),
    )
}

fn q4_independent_prompt_batch_capacity_for_request(
    prompts: &[Vec<u32>],
    prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
    requested: bool,
) -> usize {
    if !requested || prompt_prefill_mode != Qwen35Q4PromptPrefillMode::BlockMajorExact {
        return 0;
    }
    prompts
        .chunks(PHYSICAL_ROW_WIDTH)
        .filter(|wave| wave.len() == PHYSICAL_ROW_WIDTH)
        .filter_map(|wave| {
            let prefix_rows = shared_prefix_token_count(wave);
            if prefix_rows == 0 || wave.iter().any(|prompt| prompt.len() <= prefix_rows) {
                return None;
            }
            let suffix_rows = wave
                .iter()
                .map(|prompt| prompt.len() - prefix_rows)
                .collect::<Vec<_>>();
            q4_independent_prompt_batch_capacity_rows(&suffix_rows)
        })
        .max()
        .unwrap_or(0)
}

fn hex_sha256(value: [u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub struct Qwen35Q4NativeRowSetOwner {
    body: Qwen35Q4RowSetBodyRuntime,
    token_io: Vec<Q4TokenIoSession>,
    activation_receipt: Value,
    source_receipt: Value,
    prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
}

unsafe impl Send for Qwen35Q4NativeRowSetOwner {}

impl Qwen35Q4NativeRowSetOwner {
    pub(crate) fn new(
        body: Qwen35Q4RowSetBodyRuntime,
        token_io: Vec<Q4TokenIoSession>,
        activation_receipt: Value,
        source_receipt: Value,
        prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
    ) -> Result<Self, String> {
        if body.row_count() != PHYSICAL_ROW_WIDTH || token_io.len() != PHYSICAL_ROW_WIDTH {
            return Err(format!(
                "qwen35_q4_native_row_set_width:body={}:token_io={}",
                body.row_count(),
                token_io.len()
            ));
        }
        Ok(Self {
            body,
            token_io,
            activation_receipt,
            source_receipt,
            prompt_prefill_mode,
        })
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_native_row_set_owner.v1",
            "owner": "lokai_model_qwen36::q4_row_set_runtime",
            "physical_width": self.body.row_count(),
            "activation": self.activation_receipt,
            "source_lifecycle": self.source_receipt,
            "body": self.body.receipt(),
            "token_io": self.token_io.iter().map(Q4TokenIoSession::receipt).collect::<Vec<_>>(),
            "terminal_sources_shared": true,
            "mutable_state_lineage_local": true,
            "prompt_prefill_mode": self.prompt_prefill_mode.as_str(),
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        })
    }

    pub fn into_session(
        self,
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        logical_width: usize,
    ) -> Result<Qwen35Q4NativeRowSetSession, String> {
        Qwen35Q4NativeRowSetSession::new(
            self.body,
            self.token_io,
            completion_contract,
            admitted_decode_steps,
            logical_width,
            self.prompt_prefill_mode,
            self.activation_receipt,
            self.source_receipt,
        )
    }

    pub fn into_bounded_worker(self) -> Qwen35Q4BoundedWorker {
        Qwen35Q4BoundedWorker {
            owner: Some(self),
            physical_width: PHYSICAL_ROW_WIDTH,
            completed_waves: 0,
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
    prompt_body: Vec<Q4TokenBodyExecutionReceipt>,
    decode_body: Vec<Q4TokenBodyExecutionReceipt>,
    output_head: Vec<Q4TokenIoExecutionReceipt>,
    token_trace: Vec<Qwen35Q4TokenTrace>,
    prompt_wall_us: u64,
    output_head_wall_us: u64,
    continuation_count: u64,
    complete: bool,
    conversation_turn: u64,
    context_rows_before_turn: u64,
    carried_terminal_token_id: Option<u32>,
    carried_transition_rows: u64,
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
            prompt_body: Vec::new(),
            decode_body: Vec::new(),
            output_head: Vec::new(),
            token_trace: Vec::new(),
            prompt_wall_us: 0,
            output_head_wall_us: 0,
            continuation_count: 0,
            complete: false,
            conversation_turn: 1,
            context_rows_before_turn: 0,
            carried_terminal_token_id: None,
            carried_transition_rows: 0,
        })
    }

    fn observe_selection(&mut self, selection: &Q4TokenSelection) -> Result<u32, String> {
        let token_id = validate_selection(selection)?;
        self.token_trace.push(Qwen35Q4TokenTrace {
            token_ordinal: self.generated_token_ids.len(),
            token_id,
            topk_ids: selection.indices.clone(),
            topk_values: selection.values.clone(),
            nonfinite_count: selection.nonfinite_count,
        });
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
        let warden = self
            .warden
            .as_json(&self.contract, self.generated_token_ids.len());
        json!({
            "row": row,
            "prompt_tokens": self.prompt_token_ids.len(),
            "generated_tokens": self.generated_token_ids.len(),
            "cache_body_executions": self.decode_body.len(),
            "prompt_body_executions": self.prompt_body.len(),
            "output_head_executions": self.output_head.len(),
            "prompt_wall_us": self.prompt_wall_us,
            "output_head_wall_us": self.output_head_wall_us,
            "continuation_count": self.continuation_count,
            "conversation_turn": self.conversation_turn,
            "context_rows_before_turn": self.context_rows_before_turn,
            "carried_terminal_token_id": self.carried_terminal_token_id,
            "carried_transition_rows": self.carried_transition_rows,
            "completion_contract": self.contract.as_json(self.admitted_decode_steps),
            "warden": warden,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConversationTransitionMode {
    CompletedTurn,
    BoundedContinuation,
    SemanticInterruption,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SemanticInterruptionSealAuthority {
    stop_token_id: u32,
    prior_termination: String,
    prior_warden_decision: String,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q4RowSetRowExecution {
    pub row: usize,
    pub generated_token_ids: Vec<u32>,
    pub token_trace: Vec<Qwen35Q4TokenTrace>,
    pub warden: Value,
    pub receipt: Value,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q4RowSetSessionExecution {
    pub rows: Vec<Qwen35Q4RowSetRowExecution>,
    pub receipt: Value,
}

/// Executes an arbitrary bounded logical row set over the qualified PB4 body.
/// Waves are explicit and sequential; continuous completed-slot refill is a
/// separate scheduler capability and is not claimed by this owner.
pub struct Qwen35Q4BoundedWorker {
    owner: Option<Qwen35Q4NativeRowSetOwner>,
    physical_width: usize,
    completed_waves: u64,
}

unsafe impl Send for Qwen35Q4BoundedWorker {}

impl Qwen35Q4BoundedWorker {
    pub fn into_owner(mut self) -> Result<Qwen35Q4NativeRowSetOwner, String> {
        self.owner
            .take()
            .ok_or_else(|| "qwen35_q4_bounded_worker_owner_missing".to_string())
    }

    pub fn execute(
        &mut self,
        prompts: &[Vec<u32>],
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<Qwen35Q4RowSetSessionExecution, String> {
        if prompts.is_empty() {
            return Err("qwen35_q4_bounded_worker_empty".into());
        }
        if prompts.iter().any(Vec::is_empty) {
            return Err("qwen35_q4_bounded_worker_prompt_empty".into());
        }
        let logical_width = prompts.len();
        let started = Instant::now();
        let prompt_batch_capacity_rows = self
            .owner
            .as_ref()
            .map(|owner| q4_independent_prompt_batch_capacity(prompts, owner.prompt_prefill_mode))
            .unwrap_or(0);
        if prompt_batch_capacity_rows > 0 {
            self.owner
                .as_mut()
                .ok_or_else(|| "qwen35_q4_bounded_worker_owner_missing".to_string())?
                .body
                .reserve_shared_prompt_capacity(prompt_batch_capacity_rows)?;
        }
        let mut scheduler = PromptSetScheduler::new(PromptSetSchedulerConfig {
            total_rows: logical_width,
            maximum_active_rows: self.physical_width,
            refill_minimum_rows: self.physical_width,
            tail_absorb_max_extra_rows: 0,
        })
        .map_err(|error| format!("qwen35_q4_bounded_worker_scheduler:{error}"))?;
        let initial_refill = scheduler
            .start()
            .map_err(|error| format!("qwen35_q4_bounded_worker_scheduler_start:{error}"))?;
        let mut active_assignments = initial_refill.assignments.clone();
        let mut refill_receipts = vec![json!(initial_refill)];
        let mut rows = Vec::with_capacity(logical_width);
        let mut wave_receipts = Vec::with_capacity(logical_width.div_ceil(self.physical_width));
        let mut rearm_receipts = Vec::new();
        let mut logical_ids = HashSet::with_capacity(logical_width);

        while !active_assignments.is_empty() {
            let wave_index = wave_receipts.len();
            let logical_row_ids = active_assignments
                .iter()
                .map(|assignment| assignment.logical_row.0)
                .collect::<Vec<_>>();
            let wave = active_assignments
                .iter()
                .map(|assignment| prompts[assignment.logical_row.0].clone())
                .collect::<Vec<_>>();
            let owner = self
                .owner
                .take()
                .ok_or_else(|| "qwen35_q4_bounded_worker_owner_missing".to_string())?;
            let mut session = owner.into_session(
                completion_contract.clone(),
                admitted_decode_steps,
                wave.len(),
            )?;
            session.execute_prompts(&wave)?;
            session.execute_adaptive_decode_with_mode(mode)?;
            let (mut execution, owner, wave_rearm) = session.finish_reusable()?;
            self.owner = Some(owner);
            rearm_receipts.extend(wave_rearm);

            if execution.rows.len() != active_assignments.len() {
                return Err(format!(
                    "qwen35_q4_bounded_worker_wave_lineage_incomplete:{}!={}",
                    execution.rows.len(),
                    active_assignments.len()
                ));
            }
            for (row, assignment) in execution.rows.iter_mut().zip(&active_assignments) {
                let logical_row_id = assignment.logical_row.0;
                if !logical_ids.insert(logical_row_id) {
                    return Err(format!(
                        "qwen35_q4_bounded_worker_duplicate_logical_row:{logical_row_id}"
                    ));
                }
                let physical_row = row.row;
                if physical_row != assignment.physical_slot.0 {
                    return Err(format!(
                        "qwen35_q4_bounded_worker_physical_slot_mismatch:{physical_row}!={}",
                        assignment.physical_slot.0
                    ));
                }
                row.row = logical_row_id;
                let receipt = row
                    .receipt
                    .as_object_mut()
                    .ok_or_else(|| "qwen35_q4_bounded_worker_row_receipt_invalid".to_string())?;
                receipt.insert("row".into(), Value::from(logical_row_id as u64));
                receipt.insert("logical_row_id".into(), Value::from(logical_row_id as u64));
                receipt.insert("physical_row".into(), Value::from(physical_row as u64));
            }
            let wave_generated_tokens = execution
                .rows
                .iter()
                .map(|row| row.generated_token_ids.len() as u64)
                .sum::<u64>();
            let completed = active_assignments
                .iter()
                .map(|assignment| LogicalRowId(assignment.logical_row.0))
                .collect::<Vec<_>>();
            let refill = scheduler
                .complete_rows(&completed)
                .map_err(|error| format!("qwen35_q4_bounded_worker_scheduler_refill:{error}"))?;
            wave_receipts.push(json!({
                "wave_index": wave_index,
                "logical_row_ids": logical_row_ids,
                "physical_width": self.physical_width,
                "active_physical_rows": execution.rows.len(),
                "generated_tokens": wave_generated_tokens,
                "execution": execution.receipt,
                "refill_after_completion": refill,
            }));
            rows.extend(execution.rows);
            self.completed_waves = self.completed_waves.saturating_add(1);
            active_assignments = refill.assignments.clone();
            refill_receipts.push(json!(refill));
        }

        let scheduler_receipt: PromptSetSchedulerReceipt = scheduler.receipt();
        if !scheduler_receipt.complete
            || rows.len() != logical_width
            || logical_ids.len() != logical_width
        {
            return Err(format!(
                "qwen35_q4_bounded_worker_lineage_incomplete:{}!={logical_width}",
                rows.len()
            ));
        }
        let elapsed_us = elapsed_us(started);
        let generated_tokens = rows
            .iter()
            .map(|row| row.generated_token_ids.len() as u64)
            .sum::<u64>();
        let row_receipts = rows
            .iter()
            .map(|row| row.receipt.clone())
            .collect::<Vec<_>>();
        Ok(Qwen35Q4RowSetSessionExecution {
            rows,
            receipt: json!({
                "schema_version": "lokai.qwen35.q4_bounded_worker.v1",
                "owner": "lokai_model_qwen36::q4_row_set_runtime",
                "scheduler_mode": "bounded_physical_waves",
                "continuous_slot_refill": false,
                "scheduler_owner": "lokai_runtime_core::PromptSetScheduler",
                "scheduler": scheduler_receipt,
                "refill_decisions": refill_receipts,
                "terminal_sources_shared": true,
                "mutable_state_lineage_local": true,
                "logical_width": logical_width,
                "physical_width": self.physical_width,
                "wave_count": wave_receipts.len(),
                "completed_waves_total": self.completed_waves,
                "source_owner_reused": wave_receipts.len() > 1
                    || self.completed_waves > wave_receipts.len() as u64,
                "mutable_state_rearm_count": rearm_receipts.len(),
                "independent_prompt_batch_capacity_rows": prompt_batch_capacity_rows,
                "rearm_receipts": rearm_receipts,
                "generated_tokens": generated_tokens,
                "elapsed_us": elapsed_us,
                "aggregate_generated_tokens_per_second": if elapsed_us == 0 {
                    0.0
                } else {
                    generated_tokens as f64 * 1_000_000.0 / elapsed_us as f64
                },
                "rows": row_receipts,
                "waves": wave_receipts,
                "python_used": false,
                "torch_used": false,
                "monolith_callback": false,
            }),
        })
    }
}

pub struct Qwen35Q4NativeRowSetSession {
    body: Qwen35Q4RowSetBodyRuntime,
    token_io: Vec<Q4TokenIoSession>,
    rows: Vec<RowState>,
    prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
    activation_receipt: Value,
    source_receipt: Value,
    prompt_wall_us: u64,
    decode_wall_us: u64,
    physical_body_waves: u64,
    narrow_tail_body_executions: u64,
    physical_body_elapsed_us: u64,
    physical_body_kernel_launches: u64,
    physical_body_shared_launches: u64,
    physical_body_weight_row_reuses: u64,
    shared_prefix_token_count: usize,
    shared_prefix_prefill_once: bool,
    shared_prefix_forks: Vec<Value>,
    independent_prompt_batch_receipt: Value,
    retained_prefix_checkpoint: Option<Qwen35Q4PrefixStateCheckpoint>,
    retained_prefix_checkpoint_receipt: Value,
    restored_parent_prefix_receipt: Value,
}

unsafe impl Send for Qwen35Q4NativeRowSetSession {}

impl Qwen35Q4NativeRowSetSession {
    #[allow(clippy::too_many_arguments)]
    fn new(
        body: Qwen35Q4RowSetBodyRuntime,
        token_io: Vec<Q4TokenIoSession>,
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        logical_width: usize,
        prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
        activation_receipt: Value,
        source_receipt: Value,
    ) -> Result<Self, String> {
        if body.row_count() != PHYSICAL_ROW_WIDTH || token_io.len() != PHYSICAL_ROW_WIDTH {
            return Err("qwen35_q4_row_set_session_width_invalid".into());
        }
        if !(1..=PHYSICAL_ROW_WIDTH).contains(&logical_width) {
            return Err(format!(
                "qwen35_q4_row_set_logical_width:{logical_width}:maximum={PHYSICAL_ROW_WIDTH}"
            ));
        }
        let rows = (0..logical_width)
            .map(|_| RowState::new(completion_contract.clone(), admitted_decode_steps))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            body,
            token_io,
            rows,
            prompt_prefill_mode,
            activation_receipt,
            source_receipt,
            prompt_wall_us: 0,
            decode_wall_us: 0,
            physical_body_waves: 0,
            narrow_tail_body_executions: 0,
            physical_body_elapsed_us: 0,
            physical_body_kernel_launches: 0,
            physical_body_shared_launches: 0,
            physical_body_weight_row_reuses: 0,
            shared_prefix_token_count: 0,
            shared_prefix_prefill_once: false,
            shared_prefix_forks: Vec::new(),
            independent_prompt_batch_receipt: Value::Null,
            retained_prefix_checkpoint: None,
            retained_prefix_checkpoint_receipt: Value::Null,
            restored_parent_prefix_receipt: Value::Null,
        })
    }

    pub fn execute_prompts(&mut self, prompts: &[Vec<u32>]) -> Result<(), String> {
        self.execute_prompts_internal(prompts, None)
    }

    pub fn execute_prompts_retaining_shared_prefix(
        &mut self,
        prompts: &[Vec<u32>],
        prefix_token_count: usize,
        label: &str,
    ) -> Result<(), String> {
        if label.is_empty()
            || prefix_token_count == 0
            || prompts.len() < 2
            || prompts
                .iter()
                .any(|prompt| prompt.len() <= prefix_token_count)
            || prompts[1..]
                .iter()
                .any(|prompt| prompt[..prefix_token_count] != prompts[0][..prefix_token_count])
        {
            return Err("qwen35_q4_row_set_prefix_checkpoint_contract_invalid".into());
        }
        self.execute_prompts_internal(prompts, Some((prefix_token_count, label)))
    }

    fn execute_prompts_internal(
        &mut self,
        prompts: &[Vec<u32>],
        retained_shared_prefix: Option<(usize, &str)>,
    ) -> Result<(), String> {
        if prompts.len() != self.rows.len() || prompts.iter().any(Vec::is_empty) {
            return Err(format!(
                "qwen35_q4_row_set_prompt_shape:rows={}:expected={}",
                prompts.len(),
                self.rows.len()
            ));
        }
        if self
            .rows
            .iter()
            .any(|row| !row.prompt_token_ids.is_empty() || !row.generated_token_ids.is_empty())
        {
            return Err("qwen35_q4_row_set_prompt_already_established".into());
        }
        let all_started = Instant::now();
        let prefix_rows = if let Some((rows, _)) = retained_shared_prefix {
            Some(rows)
        } else if self.prompt_prefill_mode == Qwen35Q4PromptPrefillMode::BlockMajorExact
            && prompts.len() > 1
        {
            let rows = shared_prefix_token_count(prompts);
            (rows > 0 && prompts.iter().all(|prompt| prompt.len() > rows)).then_some(rows)
        } else {
            None
        };
        if let Some(prefix_rows) = prefix_rows {
            let prefix_started = Instant::now();
            let prefix_receipts = execute_prompt_row(
                &mut self.body,
                &mut self.token_io[0],
                0,
                &prompts[0][..prefix_rows],
                self.prompt_prefill_mode,
            )?;
            let prefix_wall_us = elapsed_us(prefix_started);
            if let Some((_, label)) = retained_shared_prefix {
                let (checkpoint, receipt) =
                    self.body
                        .capture_prefix_checkpoint(0, prefix_rows as u64, label)?;
                self.retained_prefix_checkpoint = Some(checkpoint);
                self.retained_prefix_checkpoint_receipt = receipt;
            }
            self.shared_prefix_forks =
                self.body
                    .fork_shared_prefix(0, prompts.len(), prefix_rows as u64)?;
            let suffixes = prompts
                .iter()
                .map(|prompt| prompt[prefix_rows..].to_vec())
                .collect::<Vec<_>>();
            let batched_suffix_rows = (q4_independent_prompt_batch_requested()
                && self.prompt_prefill_mode == Qwen35Q4PromptPrefillMode::BlockMajorExact)
                .then(|| q4_independent_prompt_batch_rows(&suffixes))
                .flatten();
            if let Some(sequence_prompt_rows) = batched_suffix_rows {
                let rows_per_sequence = sequence_prompt_rows
                    .iter()
                    .all(|rows| *rows == sequence_prompt_rows[0])
                    .then_some(sequence_prompt_rows[0]);
                let started = Instant::now();
                let mut sequence_offsets = vec![0usize; PHYSICAL_ROW_WIDTH];
                let mut row_receipts = (0..PHYSICAL_ROW_WIDTH)
                    .map(|_| Vec::<Q4TokenBodyExecutionReceipt>::new())
                    .collect::<Vec<_>>();
                let mut batch_tiles = Vec::new();
                let mut batch_elapsed_us = 0u64;
                let mut batch_total_prompt_rows = 0u64;
                let mut batch_shared_projection_rows = 0u64;
                let mut batch_projection_launch_count = 0u64;
                let mut batch_attention_launch_count = 0u64;
                let mut batch_pointwise_launch_count = 0u64;
                let mut batch_kernel_launch_count = 0u64;
                let mut batch_component_entry_count = 0u64;
                let mut role_plan_fingerprint = None;
                while sequence_offsets.iter().enumerate().all(|(row, offset)| {
                    suffixes[row].len().saturating_sub(*offset) >= INDEPENDENT_PROMPT_BATCH_MAX_ROWS
                }) {
                    let tile = suffixes
                        .iter()
                        .zip(sequence_offsets.iter())
                        .map(|(suffix, offset)| {
                            let end = offset
                                .saturating_add(INDEPENDENT_PROMPT_BATCH_MAX_ROWS)
                                .min(suffix.len());
                            suffix[*offset..end].to_vec()
                        })
                        .collect::<Vec<_>>();
                    let tile_rows = tile.iter().map(Vec::len).collect::<Vec<_>>();
                    let batch = self
                        .body
                        .execute_exact_prefill_prompt_batch(&tile, &mut self.token_io)?;
                    if let Some(expected) = role_plan_fingerprint {
                        if expected != batch.execution_role_plan_fingerprint_sha256 {
                            return Err("qwen35_q4_prompt_batch_tile_role_plan_changed".into());
                        }
                    } else {
                        role_plan_fingerprint = Some(batch.execution_role_plan_fingerprint_sha256);
                    }
                    for (row, receipt) in batch.rows.into_iter().enumerate() {
                        row_receipts[row].push(receipt);
                        sequence_offsets[row] = sequence_offsets[row]
                            .checked_add(tile_rows[row])
                            .ok_or_else(|| {
                            "qwen35_q4_prompt_batch_tile_offset_overflow".to_string()
                        })?;
                    }
                    batch_elapsed_us = batch_elapsed_us.saturating_add(batch.aggregate.elapsed_us);
                    batch_total_prompt_rows =
                        batch_total_prompt_rows.saturating_add(batch.aggregate.total_prompt_rows);
                    batch_shared_projection_rows = batch_shared_projection_rows
                        .saturating_add(batch.aggregate.shared_projection_rows);
                    batch_projection_launch_count = batch_projection_launch_count
                        .saturating_add(batch.aggregate.projection_launch_count);
                    batch_attention_launch_count = batch_attention_launch_count
                        .saturating_add(batch.aggregate.attention_launch_count);
                    batch_pointwise_launch_count = batch_pointwise_launch_count
                        .saturating_add(batch.aggregate.pointwise_launch_count);
                    batch_kernel_launch_count = batch_kernel_launch_count
                        .saturating_add(batch.aggregate.kernel_launch_count);
                    batch_component_entry_count = batch_component_entry_count
                        .saturating_add(batch.aggregate.component_entry_count);
                    batch_tiles.push(json!({
                        "sequence_prompt_rows": tile_rows,
                        "total_prompt_rows": batch.aggregate.total_prompt_rows,
                        "elapsed_us": batch.aggregate.elapsed_us,
                        "kernel_launch_count": batch.aggregate.kernel_launch_count,
                    }));
                    emit_action_model_progress(
                        "prefill_progress",
                        json!({
                            "completed_rows": sequence_offsets.iter().sum::<usize>(),
                            "total_rows": sequence_prompt_rows.iter().sum::<usize>(),
                            "active_rows": PHYSICAL_ROW_WIDTH,
                            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
                        }),
                    );
                }
                let batched_sequence_prompt_rows = sequence_offsets.clone();
                let mut residual_sequence_prompt_rows = vec![0usize; PHYSICAL_ROW_WIDTH];
                for row in 0..PHYSICAL_ROW_WIDTH {
                    if sequence_offsets[row] >= suffixes[row].len() {
                        continue;
                    }
                    let residual = &suffixes[row][sequence_offsets[row]..];
                    residual_sequence_prompt_rows[row] = residual.len();
                    row_receipts[row].extend(execute_prompt_row(
                        &mut self.body,
                        &mut self.token_io[row],
                        row,
                        residual,
                        self.prompt_prefill_mode,
                    )?);
                }
                let suffix_wall_us = elapsed_us(started);
                self.independent_prompt_batch_receipt = json!({
                    "applied": true,
                    "tiled": batch_tiles.len() > 1,
                    "tile_count": batch_tiles.len(),
                    "tiles": batch_tiles,
                    "full_attention_rows4": q4_independent_prompt_batch_full_attention_rows4_requested(),
                    "sequence_count": PHYSICAL_ROW_WIDTH,
                    "rows_per_sequence": rows_per_sequence,
                    "sequence_prompt_rows": sequence_prompt_rows,
                    "batched_sequence_prompt_rows": batched_sequence_prompt_rows,
                    "residual_sequence_prompt_rows": residual_sequence_prompt_rows,
                    "total_prompt_rows": batch_total_prompt_rows,
                    "shared_projection_rows": batch_shared_projection_rows,
                    "elapsed_us": batch_elapsed_us,
                    "wall_elapsed_us": suffix_wall_us,
                    "projection_launch_count": batch_projection_launch_count,
                    "attention_launch_count": batch_attention_launch_count,
                    "pointwise_launch_count": batch_pointwise_launch_count,
                    "kernel_launch_count": batch_kernel_launch_count,
                    "component_entry_count": batch_component_entry_count,
                    "role_plan_fingerprint_sha256": hex_sha256(
                        role_plan_fingerprint.unwrap_or_default()
                    ),
                });
                for (row_index, (prompt, mut receipts)) in
                    prompts.iter().zip(row_receipts.into_iter()).enumerate()
                {
                    if row_index == 0 {
                        receipts.splice(0..0, prefix_receipts.iter().cloned());
                    }
                    self.rows[row_index].prompt_body = receipts;
                    self.rows[row_index]
                        .prompt_token_ids
                        .extend_from_slice(prompt);
                    self.rows[row_index].prompt_wall_us = suffix_wall_us
                        .saturating_add(if row_index == 0 { prefix_wall_us } else { 0 });
                }
                emit_action_model_progress(
                    "prefill_progress",
                    json!({
                        "completed_rows": prompts.iter().map(Vec::len).sum::<usize>(),
                        "total_rows": prompts.iter().map(Vec::len).sum::<usize>(),
                        "active_rows": prompts.len(),
                        "elapsed_ms": all_started.elapsed().as_secs_f64() * 1000.0,
                    }),
                );
            } else {
                for (row_index, prompt) in prompts.iter().enumerate() {
                    let started = Instant::now();
                    let mut receipts = execute_prompt_row(
                        &mut self.body,
                        &mut self.token_io[row_index],
                        row_index,
                        &prompt[prefix_rows..],
                        self.prompt_prefill_mode,
                    )?;
                    let suffix_wall_us = elapsed_us(started);
                    if row_index == 0 {
                        receipts.splice(0..0, prefix_receipts.iter().cloned());
                    }
                    self.rows[row_index].prompt_body = receipts;
                    self.rows[row_index]
                        .prompt_token_ids
                        .extend_from_slice(prompt);
                    self.rows[row_index].prompt_wall_us = suffix_wall_us
                        .saturating_add(if row_index == 0 { prefix_wall_us } else { 0 });
                }
            }
            self.shared_prefix_token_count = prefix_rows;
            self.shared_prefix_prefill_once = true;
        } else {
            for (row_index, prompt) in prompts.iter().enumerate() {
                let started = Instant::now();
                let receipts = execute_prompt_row(
                    &mut self.body,
                    &mut self.token_io[row_index],
                    row_index,
                    prompt,
                    self.prompt_prefill_mode,
                )?;
                self.rows[row_index].prompt_body = receipts;
                self.rows[row_index]
                    .prompt_token_ids
                    .extend_from_slice(prompt);
                self.rows[row_index].prompt_wall_us = elapsed_us(started);
            }
        }
        self.body
            .synchronize("qwen35_q4_native_row_set.prompt_complete")?;
        self.prompt_wall_us = elapsed_us(all_started);
        Ok(())
    }

    pub fn restore_retained_parent_prefix(
        &mut self,
        checkpoint: &Qwen35Q4PrefixStateCheckpoint,
    ) -> Result<Value, String> {
        if self.rows.len() != 1
            || self.rows[0].prompt_token_ids.len() != 0
            || self.rows[0].generated_token_ids.len() != 0
            || self.retained_prefix_checkpoint.is_some()
        {
            return Err("qwen35_q4_row_set_parent_prefix_restore_state_invalid".into());
        }
        let receipt = self.body.restore_prefix_checkpoint(0, checkpoint)?;
        self.rows[0].context_rows_before_turn = checkpoint.cache_rows();
        self.restored_parent_prefix_receipt = receipt.clone();
        Ok(receipt)
    }

    pub fn take_retained_prefix_checkpoint(
        &mut self,
    ) -> Option<(Qwen35Q4PrefixStateCheckpoint, Value)> {
        self.retained_prefix_checkpoint
            .take()
            .map(|checkpoint| (checkpoint, self.retained_prefix_checkpoint_receipt.clone()))
    }

    pub fn execute_adaptive_decode_with_mode(
        &mut self,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<(), String> {
        if self.rows.iter().any(|row| row.prompt_token_ids.is_empty()) {
            return Err("qwen35_q4_row_set_prompt_missing".into());
        }
        if self
            .rows
            .iter()
            .any(|row| !row.generated_token_ids.is_empty())
        {
            return Err("qwen35_q4_row_set_decode_already_started".into());
        }
        let started = Instant::now();
        let progress_every = action_progress_every();
        let mut decode_round = 0usize;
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

            let output_started = Instant::now();
            let mut submitted = Vec::with_capacity(active.len());
            for &row in &active {
                let final_hidden = self.body.final_hidden_device_address(row)?;
                submitted.push((row, self.token_io[row].execute_output_head(final_hidden)?));
            }
            let mut selected = Vec::with_capacity(active.len());
            for (row, output) in submitted {
                selected.push((row, output, self.token_io[row].materialize_selection()?));
            }
            let output_elapsed = elapsed_us(output_started);
            let per_row_output = output_elapsed / active.len().max(1) as u64;

            let mut advance = Vec::with_capacity(active.len());
            for (row, output, selection) in selected {
                let state = &mut self.rows[row];
                state.output_head_wall_us =
                    state.output_head_wall_us.saturating_add(per_row_output);
                state.output_head.push(output);
                let token_id = state.observe_selection(&selection)?;
                if !state.complete {
                    advance.push((row, token_id));
                }
            }
            decode_round = decode_round.saturating_add(1);
            if advance.is_empty() || decode_round % progress_every == 0 {
                emit_action_model_progress(
                    "decode_progress",
                    json!({
                        "decode_round": decode_round,
                        "decode_tokens": self.rows.iter().map(|row| row.generated_token_ids.len()).sum::<usize>(),
                        "active_rows": advance.len(),
                        "completed_rows": self.rows.iter().filter(|row| row.complete).count(),
                        "total_rows": self.rows.len(),
                        "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
                    }),
                );
            }
            if advance.is_empty() {
                continue;
            }

            for &(row, token_id) in &advance {
                let initial_hidden = self.body.initial_hidden_device_address(row)?;
                self.token_io[row].publish_token(token_id, initial_hidden)?;
            }
            if mode == Qwen35Q4CachedDecodeMode::Q8
                && advance.len() == PHYSICAL_ROW_WIDTH
                && advance
                    .iter()
                    .enumerate()
                    .all(|(row, value)| value.0 == row)
            {
                let cache_rows = (0..PHYSICAL_ROW_WIDTH)
                    .map(|row| {
                        self.body
                            .cache_rows(row)?
                            .ok_or_else(|| format!("qwen35_q4_row_set_cache_missing:row={row}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let execution = self.body.execute_cached(&cache_rows, false, true)?;
                self.physical_body_waves = self.physical_body_waves.saturating_add(1);
                self.physical_body_elapsed_us = self
                    .physical_body_elapsed_us
                    .saturating_add(execution.aggregate.elapsed_us);
                self.physical_body_kernel_launches = self
                    .physical_body_kernel_launches
                    .saturating_add(execution.aggregate.kernel_launch_count);
                self.physical_body_shared_launches = self
                    .physical_body_shared_launches
                    .saturating_add(execution.aggregate.shared_tail_launch_count);
                self.physical_body_weight_row_reuses = self
                    .physical_body_weight_row_reuses
                    .saturating_add(execution.aggregate.shared_weight_row_reuses);
                for (row, receipt) in execution.rows.into_iter().enumerate() {
                    self.rows[row].decode_body.push(receipt);
                }
            } else {
                let exact_f32 = mode == Qwen35Q4CachedDecodeMode::ExactF32;
                for &(row, _) in &advance {
                    let cache_rows = self
                        .body
                        .cache_rows(row)?
                        .ok_or_else(|| format!("qwen35_q4_row_set_cache_missing:row={row}"))?;
                    let receipt = self
                        .body
                        .execute_cached_row(row, cache_rows, exact_f32, 0)?;
                    self.rows[row].decode_body.push(receipt);
                    self.narrow_tail_body_executions =
                        self.narrow_tail_body_executions.saturating_add(1);
                }
            }
        }
        self.decode_wall_us = elapsed_us(started);
        Ok(())
    }

    pub fn cache_rows(&self) -> Result<Option<u64>, String> {
        if self.rows.len() != 1 {
            return Err(format!(
                "qwen35_q4_row_set_conversation_width:{}!=1",
                self.rows.len()
            ));
        }
        self.body.cache_rows(0)
    }

    /// Continue the logical PB1 lane without replaying the retained context.
    /// The previous accepted stop token is advanced before the new prompt tail
    /// because decode intentionally stops before executing that token's body.
    pub fn prepare_conversation_append(
        &mut self,
        token_ids: &[u32],
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<(), String> {
        if token_ids.is_empty() {
            return Err("qwen35_q4_row_set_conversation_append_empty".into());
        }
        self.prepare_conversation_transition(
            token_ids,
            completion_contract,
            admitted_decode_steps,
            mode,
            ConversationTransitionMode::CompletedTurn,
        )
        .map(|_| ())
    }

    /// Deliver verified specialist evidence into the retained parent. A parent
    /// that completed its orientation uses the ordinary turn boundary; a
    /// healthy bounded orientation advances its pending token before consuming
    /// the evidence tail. No prior context or generated orientation is replayed.
    pub fn prepare_specialist_evidence_append(
        &mut self,
        token_ids: &[u32],
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<Value, String> {
        if token_ids.is_empty() {
            return Err("qwen35_q4_row_set_specialist_evidence_empty".into());
        }
        let previous = self
            .rows
            .first()
            .ok_or_else(|| "qwen35_q4_row_set_specialist_parent_missing".to_string())?;
        let previous_warden = previous
            .warden
            .as_json(&previous.contract, previous.generated_token_ids.len());
        let previous_completion_accepted = previous_warden
            .get("completion_accepted")
            .and_then(Value::as_bool)
            == Some(true);
        let previous_bounded_continuation = previous_warden
            .get("bounded_continuation_eligible")
            .and_then(Value::as_bool)
            == Some(true);
        self.prepare_conversation_transition(
            token_ids,
            completion_contract,
            admitted_decode_steps,
            mode,
            if previous_completion_accepted {
                ConversationTransitionMode::CompletedTurn
            } else {
                ConversationTransitionMode::BoundedContinuation
            },
        )?;
        Ok(json!({
            "schema_version": "lokai.qwen35.specialist_evidence_append.v1",
            "prior_parent_completion_accepted": previous_completion_accepted,
            "prior_parent_bounded_continuation": previous_bounded_continuation,
            "transport_token_count": token_ids.len(),
            "parent_context_replayed": false,
            "parent_orientation_replayed": false,
            "specialist_outputs_replayed": false,
            "pending_parent_token_advanced": !previous_completion_accepted,
        }))
    }

    /// Continue the same parent response after a healthy Warden lease ends.
    /// No new prompt tokens are admitted; only the pending selected token is
    /// advanced into retained KV before decode resumes.
    pub fn prepare_same_response_continuation(
        &mut self,
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<(), String> {
        self.prepare_conversation_transition(
            &[],
            completion_contract,
            admitted_decode_steps,
            mode,
            ConversationTransitionMode::BoundedContinuation,
        )
        .map(|_| ())
    }

    /// Seal a Warden-stopped repetition as a completed assistant boundary,
    /// then append a repair turn without replaying any retained context.
    pub fn prepare_semantic_interruption_append(
        &mut self,
        token_ids: &[u32],
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<Value, String> {
        if token_ids.is_empty() {
            return Err("qwen35_q4_row_set_semantic_interruption_append_empty".into());
        }
        self.prepare_conversation_transition(
            token_ids,
            completion_contract,
            admitted_decode_steps,
            mode,
            ConversationTransitionMode::SemanticInterruption,
        )
    }

    fn prepare_conversation_transition(
        &mut self,
        token_ids: &[u32],
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        mode: Qwen35Q4CachedDecodeMode,
        transition_mode: ConversationTransitionMode,
    ) -> Result<Value, String> {
        if self.rows.len() != 1 {
            return Err(format!(
                "qwen35_q4_row_set_conversation_width:{}!=1",
                self.rows.len()
            ));
        }
        validate_contract(&completion_contract, admitted_decode_steps)?;
        let previous = &self.rows[0];
        let terminal_token_id = previous
            .generated_token_ids
            .last()
            .copied()
            .ok_or_else(|| "qwen35_q4_row_set_conversation_previous_output_empty".to_string())?;
        let previous_is_terminal = previous
            .contract
            .stop_token_ids
            .binary_search(&(terminal_token_id as usize))
            .is_ok();
        let previous_warden = previous
            .warden
            .as_json(&previous.contract, previous.generated_token_ids.len());
        let previous_completion_accepted = previous_warden
            .get("completion_accepted")
            .and_then(Value::as_bool)
            == Some(true);
        let semantic_authority = match transition_mode {
            ConversationTransitionMode::CompletedTurn => {
                if !previous_is_terminal {
                    return Err("qwen35_q4_row_set_conversation_previous_turn_not_terminal".into());
                }
                if !previous_completion_accepted {
                    return Err("qwen35_q4_row_set_conversation_previous_turn_not_accepted".into());
                }
                None
            }
            ConversationTransitionMode::BoundedContinuation => {
                if previous_is_terminal
                    || previous_completion_accepted
                    || previous_warden
                        .get("bounded_continuation_eligible")
                        .and_then(Value::as_bool)
                        != Some(true)
                {
                    return Err("qwen35_q4_row_set_same_response_continuation_not_admitted".into());
                }
                None
            }
            ConversationTransitionMode::SemanticInterruption => {
                Some(semantic_interruption_seal_authority(
                    &previous.contract,
                    &previous_warden,
                    terminal_token_id,
                )?)
            }
        };
        let context_rows_before_turn = self
            .body
            .cache_rows(0)?
            .ok_or_else(|| "qwen35_q4_row_set_conversation_cache_rows_missing".to_string())?;
        let conversation_turn = previous.conversation_turn.saturating_add(1);
        let next_warden = previous.warden.for_response_transition(
            &completion_contract,
            transition_mode == ConversationTransitionMode::BoundedContinuation,
        )?;
        let mut next = RowState::new(completion_contract, admitted_decode_steps)?;
        next.warden = next_warden;
        next.conversation_turn = conversation_turn;
        next.context_rows_before_turn = context_rows_before_turn;
        next.carried_terminal_token_id = Some(
            semantic_authority
                .as_ref()
                .map(|authority| authority.stop_token_id)
                .unwrap_or(terminal_token_id),
        );
        next.carried_transition_rows = if semantic_authority.is_some() { 2 } else { 1 };
        self.rows[0] = next;
        self.prompt_wall_us = 0;
        self.decode_wall_us = 0;
        self.physical_body_waves = 0;
        self.narrow_tail_body_executions = 0;
        self.physical_body_elapsed_us = 0;
        self.physical_body_kernel_launches = 0;
        self.physical_body_shared_launches = 0;
        self.physical_body_weight_row_reuses = 0;
        self.shared_prefix_token_count = 0;
        self.shared_prefix_prefill_once = false;
        self.shared_prefix_forks.clear();
        self.independent_prompt_batch_receipt = Value::Null;
        self.retained_prefix_checkpoint = None;
        self.retained_prefix_checkpoint_receipt = Value::Null;
        self.restored_parent_prefix_receipt = Value::Null;

        let started = Instant::now();
        self.token_io[0].publish_token(
            terminal_token_id,
            self.body.initial_hidden_device_address(0)?,
        )?;
        let terminal_body = self.body.execute_cached_row(
            0,
            context_rows_before_turn,
            mode == Qwen35Q4CachedDecodeMode::ExactF32,
            0,
        )?;
        self.rows[0].prompt_body.push(terminal_body);
        if transition_mode == ConversationTransitionMode::BoundedContinuation {
            // Same-response decode has no transport prompt, but the pending
            // token is the effective one-row prompt that seeds this lease.
            self.rows[0].prompt_token_ids.push(terminal_token_id);
        }

        if let Some(authority) = semantic_authority.as_ref() {
            let cache_rows_before = self.body.cache_rows(0)?.ok_or_else(|| {
                "qwen35_q4_row_set_semantic_interruption_cache_rows_missing".to_string()
            })?;
            self.token_io[0].publish_token(
                authority.stop_token_id,
                self.body.initial_hidden_device_address(0)?,
            )?;
            let stop_body = self
                .body
                .execute_exact_prefill_token(0, cache_rows_before)?;
            self.rows[0].prompt_body.push(stop_body);
        }

        let mut offset = 0usize;
        while offset < token_ids.len() {
            let chunk_rows = (token_ids.len() - offset).min(PROMPT_CHUNK_ROWS);
            let chunk = &token_ids[offset..offset + chunk_rows];
            let body = if chunk.len() == 1 {
                let cache_rows_before = self.body.cache_rows(0)?.ok_or_else(|| {
                    "qwen35_q4_row_set_conversation_append_cache_rows_missing".to_string()
                })?;
                self.token_io[0]
                    .publish_token(chunk[0], self.body.initial_hidden_device_address(0)?)?;
                self.body
                    .execute_exact_prefill_token(0, cache_rows_before)?
            } else {
                self.body
                    .execute_exact_cached_chunk(0, chunk, &mut self.token_io[0])?
            };
            self.rows[0].prompt_body.push(body);
            self.rows[0].prompt_token_ids.extend_from_slice(chunk);
            offset += chunk_rows;
        }
        self.body
            .synchronize("qwen35_q4_native_row_set.conversation_append_complete")?;
        let prompt_wall_us = elapsed_us(started);
        self.rows[0].prompt_wall_us = prompt_wall_us;
        self.prompt_wall_us = prompt_wall_us;
        Ok(if let Some(authority) = semantic_authority {
            json!({
                "schema_version": "lokai.qwen35.semantic_interruption_seal.v1",
                "qualified": true,
                "transition": "semantic_warden_seal",
                "prior_completion_accepted": false,
                "prior_bounded_continuation_eligible": false,
                "prior_termination": authority.prior_termination,
                "prior_warden_decision": authority.prior_warden_decision,
                "pending_generated_token_id": terminal_token_id,
                "pending_generated_token_advanced": true,
                "tokenizer_authenticated_stop_token_id": authority.stop_token_id,
                "tokenizer_authenticated_stop_inserted": true,
                "stop_token_source": "prior_completion_contract.stop_token_ids",
                "sealed_context_rows": 2,
                "transport_token_count": token_ids.len(),
                "context_replayed": false,
                "prior_output_replayed": false,
            })
        } else {
            Value::Null
        })
    }

    pub fn output_row_offsets(&self) -> Vec<u64> {
        let mut offsets = Vec::with_capacity(self.rows.len());
        let mut cursor = 0u64;
        for row in &self.rows {
            offsets.push(cursor);
            cursor = cursor.saturating_add(row.generated_token_ids.len() as u64);
        }
        offsets
    }

    pub fn finish_reusable(
        mut self,
    ) -> Result<
        (
            Qwen35Q4RowSetSessionExecution,
            Qwen35Q4NativeRowSetOwner,
            Vec<Value>,
        ),
        String,
    > {
        let receipt = self.receipt();
        let rows = self.row_executions();
        let rearm = self
            .body
            .rearm_for_new_session(&mut self.token_io, self.rows.len())?;
        let owner = Qwen35Q4NativeRowSetOwner::new(
            self.body,
            self.token_io,
            self.activation_receipt,
            self.source_receipt,
            self.prompt_prefill_mode,
        )?;
        Ok((
            Qwen35Q4RowSetSessionExecution { rows, receipt },
            owner,
            rearm,
        ))
    }

    /// Retire the bounded specialist rows while preserving row zero as the
    /// exact native conversation owner for the subsequent evidence append.
    pub fn retain_parent_after_concurrent_wave(
        &mut self,
    ) -> Result<(Qwen35Q4RowSetSessionExecution, Value), String> {
        let logical_width = self.rows.len();
        if !(2..=PHYSICAL_ROW_WIDTH).contains(&logical_width) {
            return Err(format!(
                "qwen35_q4_row_set_parent_specialist_width:{logical_width}"
            ));
        }
        if self
            .rows
            .iter()
            .any(|row| row.generated_token_ids.is_empty())
        {
            return Err("qwen35_q4_row_set_parent_specialist_output_missing".into());
        }
        let execution = self.snapshot_conversation_turn();
        let parent_cache_rows_before = self
            .body
            .cache_rows(0)?
            .ok_or_else(|| "qwen35_q4_row_set_parent_cache_rows_missing".to_string())?;
        let specialist_rearm =
            self.body
                .rearm_rows_for_new_session(&mut self.token_io, 1, logical_width)?;
        let parent_cache_rows_after = self
            .body
            .cache_rows(0)?
            .ok_or_else(|| "qwen35_q4_row_set_parent_cache_rows_missing_after_rearm".to_string())?;
        if parent_cache_rows_after != parent_cache_rows_before
            || specialist_rearm.len() != logical_width - 1
        {
            return Err("qwen35_q4_row_set_parent_specialist_rearm_invalid".into());
        }
        self.rows.truncate(1);
        Ok((
            execution,
            json!({
                "schema_version": "lokai.qwen35.parent_specialist_retention.v1",
                "parent_row_index": 0,
                "parent_row_retained": true,
                "parent_cache_rows": parent_cache_rows_after,
                "parent_kv_replayed": false,
                "specialist_row_count": logical_width - 1,
                "specialist_rows_rearmed": specialist_rearm.len(),
                "specialist_outputs_replayed_into_parent": false,
                "specialist_rearm": specialist_rearm,
                "conversation_logical_width_after": 1,
            }),
        ))
    }

    pub fn finish(self) -> Qwen35Q4RowSetSessionExecution {
        Qwen35Q4RowSetSessionExecution {
            rows: self.row_executions(),
            receipt: self.receipt(),
        }
    }

    pub fn snapshot_conversation_turn(&self) -> Qwen35Q4RowSetSessionExecution {
        Qwen35Q4RowSetSessionExecution {
            rows: self.row_executions(),
            receipt: self.receipt(),
        }
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen35.q4_native_row_set_session.v1",
            "owner": "lokai_model_qwen36::q4_row_set_runtime",
            "logical_width": self.rows.len(),
            "physical_width": PHYSICAL_ROW_WIDTH,
            "execution_order": "token_major_block_major",
            "prompt_prefill_mode": self.prompt_prefill_mode.as_str(),
            "prompt_wall_us": self.prompt_wall_us,
            "shared_prefix_token_count": self.shared_prefix_token_count,
            "shared_prefix_prefill_once": self.shared_prefix_prefill_once,
            "shared_prefix": {
                "path": if self.shared_prefix_prefill_once {
                    "single_q4_body_prefill_device_state_fork"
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
            "independent_prompt_batch": self.independent_prompt_batch_receipt,
            "retained_parent_prefix": {
                "captured": !self.retained_prefix_checkpoint_receipt.is_null(),
                "capture": self.retained_prefix_checkpoint_receipt,
                "restored": !self.restored_parent_prefix_receipt.is_null(),
                "restore": self.restored_parent_prefix_receipt,
                "host_materialization": false,
                "immutable_sources_replayed": false,
            },
            "decode_wall_us": self.decode_wall_us,
            "physical_body_waves": self.physical_body_waves,
            "narrow_tail_body_executions": self.narrow_tail_body_executions,
            "narrow_tail_policy": "exact_pb1_after_warden_width_drop",
            "physical_body_elapsed_us": self.physical_body_elapsed_us,
            "physical_body_kernel_launches": self.physical_body_kernel_launches,
            "physical_body_shared_launches": self.physical_body_shared_launches,
            "physical_body_weight_row_reuses": self.physical_body_weight_row_reuses,
            "terminal_sources_shared": true,
            "mutable_state_lineage_local": true,
            "output_row_offsets": self.output_row_offsets(),
            "conversation_turn": self.rows.first().map(|row| row.conversation_turn),
            "context_rows_before_turn": self.rows.first().map(|row| row.context_rows_before_turn),
            "context_rows_after_turn": if self.rows.len() == 1 { self.body.cache_rows(0).ok().flatten() } else { None },
            "carried_terminal_token_id": self.rows.first().and_then(|row| row.carried_terminal_token_id),
            "carried_transition_rows": self.rows.first().map(|row| row.carried_transition_rows),
            "cache_rows": if self.rows.len() == 1 { self.body.cache_rows(0).ok().flatten() } else { None },
            "rows": self.rows.iter().enumerate().map(|(row, state)| state.receipt(row)).collect::<Vec<_>>(),
            "body": self.body.receipt(),
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        })
    }

    fn row_executions(&self) -> Vec<Qwen35Q4RowSetRowExecution> {
        self.rows
            .iter()
            .enumerate()
            .map(|(row, state)| {
                let warden = state
                    .warden
                    .as_json(&state.contract, state.generated_token_ids.len());
                Qwen35Q4RowSetRowExecution {
                    row,
                    generated_token_ids: state.generated_token_ids.clone(),
                    token_trace: state.token_trace.clone(),
                    receipt: state.receipt(row),
                    warden,
                }
            })
            .collect()
    }
}

fn execute_prompt_row(
    body: &mut Qwen35Q4RowSetBodyRuntime,
    token_io: &mut Q4TokenIoSession,
    row: usize,
    token_ids: &[u32],
    mode: Qwen35Q4PromptPrefillMode,
) -> Result<Vec<Q4TokenBodyExecutionReceipt>, String> {
    let mut receipts = Vec::new();
    let progress_started = Instant::now();
    let progress_every = action_progress_every();
    match mode {
        Qwen35Q4PromptPrefillMode::SequentialExact => {
            for (token_index, &token_id) in token_ids.iter().enumerate() {
                let cache_rows = body.cache_rows(row)?.unwrap_or(0);
                token_io.publish_token(token_id, body.initial_hidden_device_address(row)?)?;
                receipts.push(body.execute_exact_prefill_token(row, cache_rows)?);
                let completed_rows = token_index + 1;
                if completed_rows == token_ids.len() || completed_rows % progress_every == 0 {
                    emit_action_model_progress(
                        "prefill_progress",
                        json!({
                            "row_index": row,
                            "completed_rows": completed_rows,
                            "total_rows": token_ids.len(),
                            "active_rows": 1,
                            "elapsed_ms": progress_started.elapsed().as_secs_f64() * 1000.0,
                        }),
                    );
                }
            }
        }
        Qwen35Q4PromptPrefillMode::BlockMajorExact => {
            let mut offset = 0usize;
            let mut chunk_index = 0usize;
            while offset < token_ids.len() {
                let chunk_rows = (token_ids.len() - offset).min(PROMPT_CHUNK_ROWS);
                let chunk = &token_ids[offset..offset + chunk_rows];
                let cache_rows = body.cache_rows(row)?.unwrap_or(0);
                let receipt = if chunk.len() == 1 {
                    token_io.publish_token(chunk[0], body.initial_hidden_device_address(row)?)?;
                    body.execute_exact_prefill_token(row, cache_rows)?
                } else if use_fresh_prompt_entrypoint(chunk.len(), chunk_index, cache_rows) {
                    body.execute_exact_prefill_prompt(row, chunk, token_io)?
                } else {
                    body.execute_exact_cached_chunk(row, chunk, token_io)?
                };
                receipts.push(receipt);
                offset += chunk_rows;
                chunk_index += 1;
                emit_action_model_progress(
                    "prefill_progress",
                    json!({
                        "row_index": row,
                        "completed_rows": offset,
                        "total_rows": token_ids.len(),
                        "active_rows": 1,
                        "elapsed_ms": progress_started.elapsed().as_secs_f64() * 1000.0,
                    }),
                );
            }
        }
    }
    Ok(receipts)
}

fn use_fresh_prompt_entrypoint(chunk_rows: usize, chunk_index: usize, cache_rows: u64) -> bool {
    chunk_rows > 1 && chunk_index == 0 && cache_rows == 0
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
        return Err("qwen35_q4_row_set_completion_contract_invalid".into());
    }
    Ok(())
}

fn semantic_interruption_seal_authority(
    contract: &Qwen35AdaptiveCompletionContract,
    warden: &Value,
    pending_token_id: u32,
) -> Result<SemanticInterruptionSealAuthority, String> {
    let prior_termination = warden
        .get("terminated_by")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let prior_warden_decision = warden
        .get("decision")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let repetition_interruption = matches!(
        prior_termination,
        "repeat_token_run"
            | "repeat_bigram_run"
            | "approximate_periodic_repeat"
            | "recurrent_span_repeat"
    );
    if warden.get("schema_version").and_then(Value::as_str) != Some("lokai.qwen35_native_warden.v1")
        || warden.get("completion_accepted").and_then(Value::as_bool) != Some(false)
        || warden
            .get("bounded_continuation_eligible")
            .and_then(Value::as_bool)
            != Some(false)
        || warden
            .get("invalid_completion_control_token")
            .and_then(Value::as_bool)
            != Some(false)
        || prior_warden_decision != "early_stop_needs_semantic_review"
        || !repetition_interruption
        || !contract.enabled
        || contract.stop_token_ids.len() != 1
    {
        return Err("qwen35_q4_row_set_semantic_interruption_not_admitted".into());
    }
    let stop_token_id = u32::try_from(contract.stop_token_ids[0])
        .map_err(|_| "qwen35_q4_row_set_semantic_stop_token_overflow".to_string())?;
    if stop_token_id == pending_token_id {
        return Err("qwen35_q4_row_set_semantic_pending_token_already_terminal".into());
    }
    Ok(SemanticInterruptionSealAuthority {
        stop_token_id,
        prior_termination: prior_termination.to_owned(),
        prior_warden_decision: prior_warden_decision.to_owned(),
    })
}

fn validate_selection(selection: &Q4TokenSelection) -> Result<u32, String> {
    if selection.nonfinite_count != 0
        || selection.indices.is_empty()
        || selection.values.len() != selection.indices.len()
        || selection.values.iter().any(|value| !value.is_finite())
    {
        return Err("qwen35_q4_row_set_selection_invalid".into());
    }
    Ok(selection.indices[0])
}

fn shared_prefix_token_count(prompts: &[Vec<u32>]) -> usize {
    let Some(first) = prompts.first() else {
        return 0;
    };
    let maximum = prompts.iter().map(Vec::len).min().unwrap_or_default();
    (0..maximum)
        .take_while(|index| prompts.iter().all(|prompt| prompt[*index] == first[*index]))
        .count()
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_offsets_preserve_empty_and_variable_length_rows() {
        let lengths = [3usize, 1, 4, 2];
        let mut cursor = 0u64;
        let offsets = lengths
            .iter()
            .map(|length| {
                let current = cursor;
                cursor += *length as u64;
                current
            })
            .collect::<Vec<_>>();
        assert_eq!(offsets, vec![0, 3, 4, 8]);
        assert_eq!(cursor, 10);
    }

    #[test]
    fn row_set_contract_keeps_authority_bounded() {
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
    fn shared_prefix_count_stops_at_the_first_specialist_difference() {
        assert_eq!(
            shared_prefix_token_count(&[
                vec![1, 2, 3, 4],
                vec![1, 2, 8, 4],
                vec![1, 2, 9],
                vec![1, 2, 10, 11],
            ]),
            2
        );
        assert_eq!(shared_prefix_token_count(&[]), 0);
    }

    #[test]
    fn independent_prompt_batch_requires_four_nonempty_sequences_and_tiles_long_rows() {
        for rows in [256usize, 257, 512] {
            let suffixes = vec![vec![1; rows]; PHYSICAL_ROW_WIDTH];
            assert_eq!(
                q4_independent_prompt_batch_rows(&suffixes),
                Some(vec![rows; PHYSICAL_ROW_WIDTH])
            );
        }
        assert_eq!(
            q4_independent_prompt_batch_rows(&vec![vec![1; 8]; PHYSICAL_ROW_WIDTH - 1]),
            None
        );
        assert_eq!(
            q4_independent_prompt_batch_rows(&vec![vec![]; PHYSICAL_ROW_WIDTH]),
            None
        );
        assert_eq!(
            q4_independent_prompt_batch_rows(&vec![
                vec![1; INDEPENDENT_PROMPT_BATCH_MAX_ROWS - 1];
                PHYSICAL_ROW_WIDTH
            ]),
            None
        );
        let mut mismatched = vec![vec![1; INDEPENDENT_PROMPT_BATCH_MAX_ROWS]; PHYSICAL_ROW_WIDTH];
        mismatched[3].push(1);
        assert_eq!(
            q4_independent_prompt_batch_rows(&mismatched),
            Some(vec![256, 256, 256, 257])
        );
        let oversized = vec![vec![1; INDEPENDENT_PROMPT_BATCH_MAX_ROWS + 1]; PHYSICAL_ROW_WIDTH];
        assert_eq!(
            q4_independent_prompt_batch_rows(&oversized),
            Some(vec![
                INDEPENDENT_PROMPT_BATCH_MAX_ROWS + 1;
                PHYSICAL_ROW_WIDTH
            ])
        );
        assert_eq!(
            q4_independent_prompt_batch_capacity_rows(
                &q4_independent_prompt_batch_rows(&oversized).unwrap()
            ),
            Some(PHYSICAL_ROW_WIDTH * INDEPENDENT_PROMPT_BATCH_MAX_ROWS)
        );
    }

    #[test]
    fn bounded_prompt_batch_reserves_the_largest_ragged_physical_wave() {
        let prefix = [1, 2, 3, 4];
        let lengths = [7usize, 11, 16, 23, 9, 14, 21, 31];
        let prompts = lengths
            .iter()
            .enumerate()
            .map(|(row, suffix_rows)| {
                prefix
                    .into_iter()
                    .chain((0..*suffix_rows).map(|token| 100 + row as u32 * 32 + token as u32))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            q4_independent_prompt_batch_capacity_for_request(
                &prompts,
                Qwen35Q4PromptPrefillMode::BlockMajorExact,
                true,
            ),
            75
        );
        assert_eq!(
            q4_independent_prompt_batch_capacity_for_request(
                &prompts,
                Qwen35Q4PromptPrefillMode::BlockMajorExact,
                false,
            ),
            0
        );
        assert_eq!(
            q4_independent_prompt_batch_capacity_for_request(
                &prompts,
                Qwen35Q4PromptPrefillMode::SequentialExact,
                true,
            ),
            0
        );
    }

    #[test]
    fn restored_prefix_uses_cached_prompt_append() {
        assert!(use_fresh_prompt_entrypoint(3, 0, 0));
        assert!(!use_fresh_prompt_entrypoint(3, 0, 2));
        assert!(!use_fresh_prompt_entrypoint(3, 1, 3));
        assert!(!use_fresh_prompt_entrypoint(1, 0, 0));
    }

    #[test]
    fn semantic_interruption_requires_exact_repetition_warden_boundary() {
        let contract = Qwen35AdaptiveCompletionContract::from_json(
            r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":1,"initial_decode_steps":2,"continuation_enabled":true,"stop_token_ids":[9]}"#,
            8,
            32,
        )
        .unwrap();
        let warden = json!({
            "schema_version": "lokai.qwen35_native_warden.v1",
            "decision": "early_stop_needs_semantic_review",
            "terminated_by": "recurrent_span_repeat",
            "completion_accepted": false,
            "invalid_completion_control_token": false,
            "bounded_continuation_eligible": false,
        });
        let authority = semantic_interruption_seal_authority(&contract, &warden, 7).unwrap();
        assert_eq!(authority.stop_token_id, 9);
        assert_eq!(authority.prior_termination, "recurrent_span_repeat");

        let budget = json!({
            "schema_version": "lokai.qwen35_native_warden.v1",
            "decision": "budget_exhausted_review",
            "terminated_by": "max_decode_steps",
            "completion_accepted": false,
            "invalid_completion_control_token": false,
            "bounded_continuation_eligible": true,
        });
        assert!(semantic_interruption_seal_authority(&contract, &budget, 7).is_err());
    }
}
