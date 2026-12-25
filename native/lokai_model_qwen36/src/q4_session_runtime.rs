//! Model-owned Q4 prompt and adaptive decode lifecycle.

use crate::q4_body_runtime::{
    Qwen35Q4BodyTransactionReceipt, Qwen35Q4LinearStateSnapshot,
    Qwen35Q4PortablePrefixStateCheckpoint, Qwen35Q4PrefixStages,
    QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT, QWEN35_Q4_PROMPT_CHUNK_ROWS_MAX,
};
use crate::{
    execute_qwen35_mtp_prompt_body_fused_device_for_validation, propose_prompt_lookup_tokens,
    qwen36_multimodal_decode_rotary, NgramPromptLookupConfig, Qwen35AdaptiveCompletionContract,
    Qwen35AdaptiveCompletionState, Qwen35MtpDeviceFfnContext, Qwen35MtpPreFcConfig,
    Qwen35MtpSidecar, Qwen35MtpTemporaryKv, Qwen35Q4CachedDecodeMode, Qwen35Q4NativeOwner,
    Qwen35Q4PromptPrefillMode, Qwen35Q4TokenBodyRuntime, Qwen36MultimodalPromptPlan,
};
use lokai_backend_cuda::q4_token_body_contract::Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE;
use lokai_backend_cuda::q4_token_body_session::Q4TokenBodyExecutionReceipt;
use lokai_backend_cuda::q4_token_io_session::{
    Q4TokenIoExecutionReceipt, Q4TokenIoSession, Q4TokenSelection,
};
use lokai_runtime_core::{emit_action_progress_payload, ActionTextProgress};
use serde_json::{json, Value};
use std::time::Instant;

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

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35Q4TokenTrace {
    pub token_ordinal: usize,
    pub token_id: u32,
    pub topk_ids: Vec<u32>,
    pub topk_values: Vec<f32>,
    pub nonfinite_count: u64,
}

#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35Q4PromptProgress {
    pub chunk_index: usize,
    pub chunk_count: usize,
    pub chunk_rows: usize,
    pub completed_rows: usize,
    pub total_rows: usize,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug)]
pub struct Qwen35Q4SessionExecution {
    pub prompt_body: Vec<Q4TokenBodyExecutionReceipt>,
    pub decode_body: Vec<Q4TokenBodyExecutionReceipt>,
    pub output_head: Vec<Q4TokenIoExecutionReceipt>,
    pub token_trace: Vec<Qwen35Q4TokenTrace>,
    pub generated_token_ids: Vec<u32>,
    pub warden: Value,
    pub receipt: Value,
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Qwen35Q4CachedChunkValidation {
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
    pub body: Q4TokenBodyExecutionReceipt,
    pub output_head: Vec<Q4TokenIoExecutionReceipt>,
    pub selections: Vec<Q4TokenSelection>,
    pub body_outer_elapsed_us: u64,
    pub output_head_submit_elapsed_us: u64,
    pub selection_materialize_elapsed_us: u64,
    pub elapsed_us: u64,
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Qwen35Q4CachedSequenceValidation {
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
    pub body: Vec<Q4TokenBodyExecutionReceipt>,
    pub output_head: Vec<Q4TokenIoExecutionReceipt>,
    pub selections: Vec<Q4TokenSelection>,
    pub prefix_elapsed_us: Vec<u64>,
    pub elapsed_us: u64,
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Qwen35Q4CachedTransactionValidation {
    pub checkpoint: Qwen35Q4BodyTransactionReceipt,
    pub verification: Qwen35Q4CachedChunkValidation,
    pub accepted_prefix_len: usize,
    pub transaction_resolution: Qwen35Q4BodyTransactionReceipt,
    pub accepted_prefix_replay: Option<Qwen35Q4CachedChunkValidation>,
    pub accepted_prefix_replay_mode: Option<&'static str>,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Qwen35Q4MtpPairTransactionValidation {
    pub target_token_id: u32,
    pub draft_token_id: u32,
    pub verify_target_token_id: u32,
    pub draft_accepted: bool,
    pub transaction: Qwen35Q4CachedTransactionValidation,
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Qwen35Q4MtpChunkTransactionValidation {
    pub target_token_id: u32,
    pub draft_token_ids: Vec<u32>,
    pub verify_target_token_ids: Vec<u32>,
    pub accepted_draft_count: usize,
    pub first_rejected_draft_index: Option<usize>,
    pub transaction: Qwen35Q4CachedTransactionValidation,
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Qwen35Q4MtpPreFcInputs {
    pub selected_token_id: u32,
    pub selected_token_embedding: Vec<f32>,
    pub target_hidden_after_final_norm: Vec<f32>,
    pub target_selection: Q4TokenSelection,
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Qwen35Q4MtpPromptInputs {
    pub shifted_token_ids: Vec<u32>,
    pub shifted_token_embeddings: Vec<Vec<f32>>,
    pub target_hidden_after_final_norm_rows: Vec<Vec<f32>>,
    pub target_selection: Q4TokenSelection,
    pub target_output_head: Q4TokenIoExecutionReceipt,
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

#[derive(Default)]
struct NgramSpeculativeDecodeStats {
    proposal_attempts: usize,
    proposed_draft_tokens: usize,
    accepted_draft_tokens: usize,
    fully_accepted_transactions: usize,
    rejected_transactions: usize,
    confidence_retirements: usize,
    ordinary_tokens: usize,
    target_passes_avoided: usize,
    transaction_wall_us: u64,
    transactions: Vec<Value>,
}

/// One native owner for exact prompt ingestion, cached decode, full-vocabulary
/// selection, and adaptive completion. A decode limit is an admitted safety
/// lease; when the contract permits continuation, the same live native state
/// continues without rebuilding the model or replaying the prompt.
pub struct Qwen35Q4NativeSession {
    text_progress: ActionTextProgress,
    body: Qwen35Q4TokenBodyRuntime,
    token_io: Q4TokenIoSession,
    completion_contract: Qwen35AdaptiveCompletionContract,
    completion_state: Qwen35AdaptiveCompletionState,
    admitted_decode_steps: usize,
    prompt_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    prompt_body: Vec<Q4TokenBodyExecutionReceipt>,
    decode_body: Vec<Q4TokenBodyExecutionReceipt>,
    output_head: Vec<Q4TokenIoExecutionReceipt>,
    token_trace: Vec<Qwen35Q4TokenTrace>,
    prompt_wall_us: u64,
    prompt_dispatch_wall_us: u64,
    prompt_final_drain_wall_us: u64,
    decode_wall_us: u64,
    decode_body_wall_us: u64,
    output_head_wall_us: u64,
    decode_diagnostic_flags: u64,
    continuation_count: u64,
    prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
    prompt_prefill_engine_receipt: Option<Value>,
    prompt_boundary_mtp: Option<Value>,
    ngram_speculative_decode: Option<Value>,
    owner_activation_receipt: Value,
    owner_source_receipt: Value,
    conversation_turn: u64,
    context_rows_before_turn: u64,
    carried_terminal_token_id: Option<u32>,
    carried_terminal_token_advanced: bool,
    multimodal_rope_delta: Option<i64>,
    multimodal_plan_fingerprint_sha256: Option<[u8; 32]>,
}

unsafe impl Send for Qwen35Q4NativeSession {}

impl Qwen35Q4NativeSession {
    #[doc(hidden)]
    pub fn mtp_device_ffn_context_for_validation(
        &self,
    ) -> Result<Qwen35MtpDeviceFfnContext, String> {
        self.body.mtp_device_ffn_context_for_validation()
    }

    #[doc(hidden)]
    pub fn mtp_device_prompt_context_for_validation(
        &self,
        rows: usize,
        cache_rows: usize,
    ) -> Result<Qwen35MtpDeviceFfnContext, String> {
        self.body
            .mtp_device_prompt_context_for_validation(rows, cache_rows)
    }

    pub fn new(
        body: Qwen35Q4TokenBodyRuntime,
        token_io: Q4TokenIoSession,
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
    ) -> Result<Self, String> {
        Self::new_with_owner_receipts(
            body,
            token_io,
            completion_contract,
            admitted_decode_steps,
            prompt_prefill_mode,
            Value::Null,
            Value::Null,
        )
    }

    pub(crate) fn new_with_owner_receipts(
        body: Qwen35Q4TokenBodyRuntime,
        token_io: Q4TokenIoSession,
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        prompt_prefill_mode: Qwen35Q4PromptPrefillMode,
        owner_activation_receipt: Value,
        owner_source_receipt: Value,
    ) -> Result<Self, String> {
        validate_session_contract(&completion_contract, admitted_decode_steps)?;
        if body.cache_rows().is_some_and(|rows| rows != 0) {
            return Err("qwen35_q4_session_body_not_fresh".into());
        }
        let completion_state = Qwen35AdaptiveCompletionState::new(&completion_contract);
        Ok(Self {
            body,
            text_progress: ActionTextProgress::default(),
            token_io,
            completion_contract,
            completion_state,
            admitted_decode_steps,
            prompt_token_ids: Vec::new(),
            generated_token_ids: Vec::new(),
            prompt_body: Vec::new(),
            decode_body: Vec::new(),
            output_head: Vec::new(),
            token_trace: Vec::new(),
            prompt_wall_us: 0,
            prompt_dispatch_wall_us: 0,
            prompt_final_drain_wall_us: 0,
            decode_wall_us: 0,
            decode_body_wall_us: 0,
            output_head_wall_us: 0,
            decode_diagnostic_flags: 0,
            continuation_count: 0,
            prompt_prefill_mode,
            prompt_prefill_engine_receipt: None,
            prompt_boundary_mtp: None,
            ngram_speculative_decode: None,
            owner_activation_receipt,
            owner_source_receipt,
            conversation_turn: 1,
            context_rows_before_turn: 0,
            carried_terminal_token_id: None,
            carried_terminal_token_advanced: false,
            multimodal_rope_delta: None,
            multimodal_plan_fingerprint_sha256: None,
        })
    }

    pub fn cache_rows(&self) -> Option<u64> {
        self.body.cache_rows()
    }

    #[doc(hidden)]
    pub fn capture_portable_prefix_state_for_validation(
        &self,
    ) -> Result<(Qwen35Q4PortablePrefixStateCheckpoint, Value), String> {
        self.capture_portable_prefix_state_with_dtype_for_validation(
            lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32,
            4096,
        )
    }

    #[doc(hidden)]
    pub fn capture_portable_prefix_state_with_dtype_for_validation(
        &self,
        dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype,
        page_rows: u64,
    ) -> Result<(Qwen35Q4PortablePrefixStateCheckpoint, Value), String> {
        let cache_rows = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_portable_session_rows_missing".to_string())?;
        if self.prompt_token_ids.len() as u64 != cache_rows
            || !self.generated_token_ids.is_empty()
            || !self.decode_body.is_empty()
        {
            return Err(format!(
                "qwen35_q4_portable_session_capture_contract:prompt={}:rows={cache_rows}:generated={}:decode={}",
                self.prompt_token_ids.len(),
                self.generated_token_ids.len(),
                self.decode_body.len()
            ));
        }
        self.body
            .capture_portable_prefix_state_with_dtype(cache_rows, dtype, page_rows)
    }

    #[doc(hidden)]
    pub fn restore_portable_prefix_state_for_validation(
        &mut self,
        checkpoint: &Qwen35Q4PortablePrefixStateCheckpoint,
        prefix_token_ids: &[u32],
    ) -> Result<Value, String> {
        self.restore_portable_prefix_state_with_page_rows_for_validation(
            checkpoint,
            prefix_token_ids,
            4096,
        )
    }

    #[doc(hidden)]
    pub fn restore_portable_prefix_state_with_page_rows_for_validation(
        &mut self,
        checkpoint: &Qwen35Q4PortablePrefixStateCheckpoint,
        prefix_token_ids: &[u32],
        page_rows: u64,
    ) -> Result<Value, String> {
        if prefix_token_ids.len() as u64 != checkpoint.cache_rows()
            || !self.prompt_token_ids.is_empty()
            || !self.generated_token_ids.is_empty()
            || !self.prompt_body.is_empty()
            || !self.decode_body.is_empty()
            || self.body.cache_rows().unwrap_or(0) != 0
        {
            return Err(format!(
                "qwen35_q4_portable_session_restore_contract:tokens={}:checkpoint={}:body={:?}",
                prefix_token_ids.len(),
                checkpoint.cache_rows(),
                self.body.cache_rows()
            ));
        }
        let receipt = self
            .body
            .restore_portable_prefix_state_with_page_rows(checkpoint, page_rows)?;
        self.prompt_token_ids.extend_from_slice(prefix_token_ids);
        Ok(receipt)
    }

    /// Establish prompt state with F32 activations while retaining the same
    /// persistent attention state that cached Q8 decode consumes afterward.
    /// A block-major prompt route can replace this sequential implementation
    /// later without changing session ownership.
    pub fn execute_prompt(&mut self, token_ids: &[u32]) -> Result<(), String> {
        let every = action_progress_every();
        self.execute_prompt_with_progress(token_ids, |progress| {
            if progress.completed_rows == progress.total_rows
                || progress.completed_rows % every == 0
            {
                emit_action_model_progress(
                    "prefill_progress",
                    json!({
                        "completed_rows": progress.completed_rows,
                        "total_rows": progress.total_rows,
                        "active_rows": 1,
                        "elapsed_ms": progress.elapsed_us as f64 / 1000.0,
                    }),
                );
            }
        })
    }

    #[doc(hidden)]
    pub fn execute_prompt_with_progress<F>(
        &mut self,
        token_ids: &[u32],
        mut report_progress: F,
    ) -> Result<(), String>
    where
        F: FnMut(Qwen35Q4PromptProgress),
    {
        if token_ids.is_empty() {
            return Err("qwen35_q4_session_prompt_empty".into());
        }
        if !self.prompt_token_ids.is_empty() || !self.generated_token_ids.is_empty() {
            return Err("qwen35_q4_session_prompt_already_established".into());
        }
        let started = Instant::now();
        self.prompt_dispatch_wall_us = 0;
        self.prompt_final_drain_wall_us = 0;
        match self.prompt_prefill_mode {
            Qwen35Q4PromptPrefillMode::SequentialExact => {
                for (token_index, &token_id) in token_ids.iter().enumerate() {
                    let dispatch_started = Instant::now();
                    let cache_rows_before = self.body.cache_rows().unwrap_or(0);
                    self.token_io
                        .publish_token(token_id, self.body.initial_hidden_device_address())?;
                    let body = self.body.execute_exact_prefill_token(cache_rows_before)?;
                    self.prompt_dispatch_wall_us = self
                        .prompt_dispatch_wall_us
                        .saturating_add(elapsed_us(dispatch_started));
                    self.prompt_body.push(body);
                    self.prompt_token_ids.push(token_id);
                    report_progress(Qwen35Q4PromptProgress {
                        chunk_index: token_index + 1,
                        chunk_count: token_ids.len(),
                        chunk_rows: 1,
                        completed_rows: token_index + 1,
                        total_rows: token_ids.len(),
                        cache_rows_after: self.body.cache_rows().unwrap_or(0),
                        elapsed_us: elapsed_us(started),
                    });
                }
            }
            Qwen35Q4PromptPrefillMode::BlockMajorExact => {
                let prompt_chunk_rows = qwen35_q4_prompt_chunk_rows()?;
                let chunk_count = token_ids.len().div_ceil(prompt_chunk_rows);
                self.body
                    .set_prompt_chunk_capacity_rows(prompt_chunk_rows)?;
                if qwen35_q4_prompt_wide_provider_validation_requested() {
                    let dispatch_started = Instant::now();
                    let execution = self.body.execute_exact_prompt_wide_for_validation(
                        token_ids,
                        prompt_chunk_rows,
                        &mut self.token_io,
                    )?;
                    self.prompt_dispatch_wall_us = self
                        .prompt_dispatch_wall_us
                        .saturating_add(elapsed_us(dispatch_started));
                    self.prompt_body.push(execution.body);
                    self.prompt_prefill_engine_receipt =
                        Some(serde_json::to_value(&execution.prefill).map_err(|error| {
                            format!("qwen35_q4_prompt_wide_receipt_serialize:{error}")
                        })?);
                    self.prompt_token_ids.extend_from_slice(token_ids);
                    report_progress(Qwen35Q4PromptProgress {
                        chunk_index: chunk_count,
                        chunk_count,
                        chunk_rows: token_ids.len(),
                        completed_rows: token_ids.len(),
                        total_rows: token_ids.len(),
                        cache_rows_after: self.body.cache_rows().unwrap_or(0),
                        elapsed_us: elapsed_us(started),
                    });
                } else {
                    let mut offset = 0usize;
                    let mut chunk_index = 0usize;
                    while offset < token_ids.len() {
                        let chunk_rows = next_block_major_prompt_chunk_rows(
                            token_ids.len() - offset,
                            prompt_chunk_rows,
                        );
                        let chunk = &token_ids[offset..offset + chunk_rows];
                        let dispatch_started = Instant::now();
                        let body = if chunk.len() == 1 {
                            let cache_rows_before = self.body.cache_rows().unwrap_or(0);
                            self.token_io.publish_token(
                                chunk[0],
                                self.body.initial_hidden_device_address(),
                            )?;
                            self.body.execute_exact_prefill_token(cache_rows_before)?
                        } else if chunk_index == 0 {
                            self.body
                                .execute_exact_prefill_prompt(chunk, &mut self.token_io)?
                        } else {
                            self.body
                                .execute_exact_cached_chunk_for_validation(
                                    chunk,
                                    &mut self.token_io,
                                )?
                                .0
                        };
                        self.prompt_dispatch_wall_us = self
                            .prompt_dispatch_wall_us
                            .saturating_add(elapsed_us(dispatch_started));
                        self.prompt_body.push(body);
                        self.prompt_token_ids.extend_from_slice(chunk);
                        offset += chunk_rows;
                        chunk_index += 1;
                        report_progress(Qwen35Q4PromptProgress {
                            chunk_index,
                            chunk_count,
                            chunk_rows,
                            completed_rows: offset,
                            total_rows: token_ids.len(),
                            cache_rows_after: self.body.cache_rows().unwrap_or(0),
                            elapsed_us: elapsed_us(started),
                        });
                    }
                }
            }
        }
        let final_drain_started = Instant::now();
        self.body
            .synchronize("qwen35_q4_native_session.prompt_complete")?;
        self.prompt_final_drain_wall_us = elapsed_us(final_drain_started);
        self.prompt_wall_us = elapsed_us(started);
        Ok(())
    }

    /// Establish one image-bearing prompt without materializing merger rows
    /// on the host. Cached continuation uses the plan's logical rotary offset
    /// while KV rows remain addressed by their physical cache positions.
    pub fn execute_multimodal_prompt(
        &mut self,
        plan: &Qwen36MultimodalPromptPlan,
        merger_output_device_address: u64,
    ) -> Result<(), String> {
        if plan.token_ids.is_empty() || merger_output_device_address == 0 {
            return Err("qwen36_q4_multimodal_prompt_invalid".into());
        }
        if !self.prompt_token_ids.is_empty() || !self.generated_token_ids.is_empty() {
            return Err("qwen36_q4_multimodal_prompt_already_established".into());
        }
        if self.prompt_prefill_mode != Qwen35Q4PromptPrefillMode::BlockMajorExact {
            return Err("qwen36_q4_multimodal_prompt_requires_block_major".into());
        }
        let started = Instant::now();
        self.prompt_dispatch_wall_us = 0;
        self.prompt_final_drain_wall_us = 0;
        let prompt_chunk_rows = qwen35_q4_prompt_chunk_rows()?;
        self.body
            .set_prompt_chunk_capacity_rows(prompt_chunk_rows)?;
        let mut offset = 0usize;
        while offset < plan.token_ids.len() {
            let chunk_rows = next_block_major_prompt_chunk_rows(
                plan.token_ids.len() - offset,
                prompt_chunk_rows,
            );
            let chunk = &plan.token_ids[offset..offset + chunk_rows];
            let dispatch_started = Instant::now();
            let (body, _) = self.body.execute_exact_multimodal_prompt_chunk(
                offset as u64,
                offset,
                chunk,
                plan,
                merger_output_device_address,
                &mut self.token_io,
            )?;
            self.prompt_dispatch_wall_us = self
                .prompt_dispatch_wall_us
                .saturating_add(elapsed_us(dispatch_started));
            self.prompt_body.push(body);
            self.prompt_token_ids.extend_from_slice(chunk);
            offset += chunk_rows;
        }
        let final_drain_started = Instant::now();
        self.body
            .synchronize("qwen36_q4_native_session.multimodal_prompt_complete")?;
        self.prompt_final_drain_wall_us = elapsed_us(final_drain_started);
        self.prompt_wall_us = elapsed_us(started);
        self.multimodal_rope_delta = Some(plan.rope_delta);
        self.multimodal_plan_fingerprint_sha256 = Some(plan.fingerprint_sha256);
        Ok(())
    }

    /// Continue an explicitly bound conversation without replaying its prior
    /// prompt. The previous accepted stop token is advanced first because the
    /// decode loop deliberately does not spend a body pass after observing a
    /// terminal token.
    pub fn prepare_conversation_append(
        &mut self,
        token_ids: &[u32],
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<(), String> {
        if token_ids.is_empty() {
            return Err("qwen35_q4_conversation_append_empty".into());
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

    /// Continue the same parent response after a healthy Warden lease ends.
    /// This advances only the pending selected token and never replays prompt
    /// or child-evidence tokens through the retained conversation state.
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
    /// then append a repair turn without replaying retained context.
    pub fn prepare_semantic_interruption_append(
        &mut self,
        token_ids: &[u32],
        completion_contract: Qwen35AdaptiveCompletionContract,
        admitted_decode_steps: usize,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<Value, String> {
        if token_ids.is_empty() {
            return Err("qwen35_q4_semantic_interruption_append_empty".into());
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
        if self.multimodal_rope_delta.is_some() {
            return Err("qwen36_q4_multimodal_cached_continuation_not_qualified".into());
        }
        validate_session_contract(&completion_contract, admitted_decode_steps)?;
        let terminal_token_id = self
            .generated_token_ids
            .last()
            .copied()
            .ok_or_else(|| "qwen35_q4_conversation_previous_output_empty".to_string())?;
        let previous_is_terminal = self
            .completion_contract
            .stop_token_ids
            .binary_search(&(terminal_token_id as usize))
            .is_ok();
        let previous_warden = self
            .completion_state
            .as_json(&self.completion_contract, self.generated_token_ids.len());
        let previous_completion_accepted = previous_warden
            .get("completion_accepted")
            .and_then(Value::as_bool)
            == Some(true);
        let semantic_authority = match transition_mode {
            ConversationTransitionMode::CompletedTurn => {
                if !previous_is_terminal {
                    return Err("qwen35_q4_conversation_previous_turn_not_terminal".into());
                }
                if !previous_completion_accepted {
                    return Err("qwen35_q4_conversation_previous_turn_not_accepted".into());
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
                    return Err("qwen35_q4_same_response_continuation_not_admitted".into());
                }
                None
            }
            ConversationTransitionMode::SemanticInterruption => {
                Some(semantic_interruption_seal_authority(
                    &self.completion_contract,
                    &previous_warden,
                    terminal_token_id,
                )?)
            }
        };
        let context_rows_before_turn = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_conversation_cache_rows_missing".to_string())?;
        let generation_start_rows = self
            .prompt_body
            .last()
            .map(|body| body.cache_rows_after)
            .unwrap_or(self.context_rows_before_turn);
        let pending_token_needs_advance = pending_token_requires_body_advance(
            generation_start_rows,
            context_rows_before_turn,
            self.generated_token_ids.len(),
        )?;

        let next_completion_state = self.completion_state.for_response_transition(
            &completion_contract,
            transition_mode == ConversationTransitionMode::BoundedContinuation,
        )?;
        self.completion_contract = completion_contract;
        self.completion_state = next_completion_state;
        self.admitted_decode_steps = admitted_decode_steps;
        self.prompt_token_ids.clear();
        self.generated_token_ids.clear();
        self.text_progress = ActionTextProgress::default();
        self.prompt_body.clear();
        self.prompt_prefill_engine_receipt = None;
        self.decode_body.clear();
        self.output_head.clear();
        self.token_trace.clear();
        self.prompt_wall_us = 0;
        self.prompt_dispatch_wall_us = 0;
        self.prompt_final_drain_wall_us = 0;
        self.decode_wall_us = 0;
        self.decode_body_wall_us = 0;
        self.output_head_wall_us = 0;
        self.decode_diagnostic_flags = 0;
        self.continuation_count = 0;
        self.prompt_boundary_mtp = None;
        self.ngram_speculative_decode = None;
        self.conversation_turn = self.conversation_turn.saturating_add(1);
        self.context_rows_before_turn = context_rows_before_turn;
        self.carried_terminal_token_id = Some(
            semantic_authority
                .as_ref()
                .map(|authority| authority.stop_token_id)
                .unwrap_or(terminal_token_id),
        );
        self.carried_terminal_token_advanced = pending_token_needs_advance;

        let started = Instant::now();
        // Renewable leases can already have consumed the selected token. The
        // cache position covers ordinary and speculative decode without a sync.
        if pending_token_needs_advance {
            let terminal_dispatch_started = Instant::now();
            self.token_io
                .publish_token(terminal_token_id, self.body.initial_hidden_device_address())?;
            let terminal_body = match mode {
                Qwen35Q4CachedDecodeMode::Q8 => {
                    self.body.execute_token(context_rows_before_turn, 0)?
                }
                Qwen35Q4CachedDecodeMode::ExactF32 => self
                    .body
                    .execute_exact_cached_token(context_rows_before_turn)?,
            };
            self.prompt_dispatch_wall_us = self
                .prompt_dispatch_wall_us
                .saturating_add(elapsed_us(terminal_dispatch_started));
            self.prompt_body.push(terminal_body);
            if transition_mode == ConversationTransitionMode::BoundedContinuation {
                self.prompt_token_ids.push(terminal_token_id);
            }
        }

        if let Some(authority) = semantic_authority.as_ref() {
            let cache_rows_before = self
                .body
                .cache_rows()
                .ok_or_else(|| "qwen35_q4_semantic_interruption_cache_rows_missing".to_string())?;
            self.token_io.publish_token(
                authority.stop_token_id,
                self.body.initial_hidden_device_address(),
            )?;
            let stop_body = self.body.execute_exact_cached_token(cache_rows_before)?;
            self.prompt_body.push(stop_body);
        }

        let prompt_chunk_rows = qwen35_q4_prompt_chunk_rows()?;
        self.body
            .set_prompt_chunk_capacity_rows(prompt_chunk_rows)?;
        let mut offset = 0usize;
        while offset < token_ids.len() {
            let chunk_rows =
                next_block_major_prompt_chunk_rows(token_ids.len() - offset, prompt_chunk_rows);
            let chunk = &token_ids[offset..offset + chunk_rows];
            let dispatch_started = Instant::now();
            let body = if chunk.len() == 1 {
                let cache_rows_before = self.body.cache_rows().ok_or_else(|| {
                    "qwen35_q4_conversation_append_cache_rows_missing".to_string()
                })?;
                self.token_io
                    .publish_token(chunk[0], self.body.initial_hidden_device_address())?;
                self.body.execute_exact_cached_token(cache_rows_before)?
            } else {
                self.body
                    .execute_exact_cached_chunk_for_validation(chunk, &mut self.token_io)?
                    .0
            };
            self.prompt_dispatch_wall_us = self
                .prompt_dispatch_wall_us
                .saturating_add(elapsed_us(dispatch_started));
            self.prompt_body.push(body);
            self.prompt_token_ids.extend_from_slice(chunk);
            offset += chunk_rows;
        }
        let final_drain_started = Instant::now();
        self.body
            .synchronize("qwen35_q4_native_session.conversation_append_complete")?;
        self.prompt_final_drain_wall_us = elapsed_us(final_drain_started);
        self.prompt_wall_us = elapsed_us(started);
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
                "pending_generated_token_advanced": pending_token_needs_advance,
                "tokenizer_authenticated_stop_token_id": authority.stop_token_id,
                "tokenizer_authenticated_stop_inserted": true,
                "stop_token_source": "prior_completion_contract.stop_token_ids",
                "sealed_context_rows": 1 + usize::from(pending_token_needs_advance),
                "transport_token_count": token_ids.len(),
                "context_replayed": false,
                "prior_output_replayed": false,
            })
        } else {
            Value::Null
        })
    }

    /// Materialize the exact architecture inputs needed by the first MTP
    /// rung. This is validation-only: publishing the selected-token embedding
    /// may replace body scratch, so the caller must discard the session.
    #[doc(hidden)]
    pub fn mtp_prefc_inputs_for_validation(&mut self) -> Result<Qwen35Q4MtpPreFcInputs, String> {
        if self.prompt_token_ids.is_empty() {
            return Err("qwen35_q4_mtp_prefc_prompt_missing".into());
        }
        if !self.generated_token_ids.is_empty() || !self.decode_body.is_empty() {
            return Err("qwen35_q4_mtp_prefc_after_decode".into());
        }
        let final_hidden_address = self.body.final_hidden_device_address();
        self.token_io.execute_output_head(final_hidden_address)?;
        let target_selection = self.token_io.materialize_selection()?;
        let target_hidden_after_final_norm =
            self.token_io.materialize_output_norm_for_validation()?;
        let selected_token_id = validate_selection(&target_selection)?;
        let embedding_address = self.body.initial_hidden_device_address();
        self.token_io
            .publish_token(selected_token_id, embedding_address)?;
        let selected_token_embedding = self
            .token_io
            .materialize_hidden_for_validation(embedding_address)?;
        Ok(Qwen35Q4MtpPreFcInputs {
            selected_token_id,
            selected_token_embedding,
            target_hidden_after_final_norm,
            target_selection,
        })
    }

    /// Establish the target prompt and expose the exact shifted-token and
    /// final-normalized hidden rows consumed by Qwen MTP's first pass. The
    /// target body remains live, but this is qualification-only because the
    /// rows and embeddings cross the host boundary.
    #[doc(hidden)]
    pub fn mtp_prompt_inputs_for_validation(
        &mut self,
        token_ids: &[u32],
    ) -> Result<Qwen35Q4MtpPromptInputs, String> {
        if token_ids.is_empty() {
            return Err("qwen35_q4_mtp_prompt_empty".into());
        }
        if !self.prompt_token_ids.is_empty() || !self.generated_token_ids.is_empty() {
            return Err("qwen35_q4_mtp_prompt_session_not_fresh".into());
        }
        if self.prompt_prefill_mode != Qwen35Q4PromptPrefillMode::BlockMajorExact {
            return Err("qwen35_q4_mtp_prompt_requires_block_major".into());
        }

        let started = Instant::now();
        let (body, output_rows) = self
            .body
            .execute_exact_prefill_prompt_with_output_rows_for_validation(
                token_ids,
                &mut self.token_io,
            )?;
        if output_rows.len() != token_ids.len() {
            return Err(format!(
                "qwen35_q4_mtp_prompt_output_rows:{}!={}",
                output_rows.len(),
                token_ids.len()
            ));
        }
        let target_hidden_after_final_norm_rows = self
            .token_io
            .execute_output_norm_rows_for_validation(&output_rows)?;
        let terminal_row = output_rows
            .last()
            .copied()
            .ok_or_else(|| "qwen35_q4_mtp_prompt_terminal_row_missing".to_string())?;
        let target_output_head = self.token_io.execute_output_head(terminal_row)?;
        let target_selection = self.token_io.materialize_selection()?;
        let selected_token_id = validate_selection(&target_selection)?;

        let mut shifted_token_ids = token_ids[1..].to_vec();
        shifted_token_ids.push(selected_token_id);
        let shifted_token_embeddings = self
            .token_io
            .publish_tokens_for_validation(&shifted_token_ids)?;

        self.prompt_body.push(body);
        self.prompt_token_ids.extend_from_slice(token_ids);
        self.body
            .synchronize("qwen35_q4_native_session.mtp_prompt_complete")?;
        self.prompt_wall_us = elapsed_us(started);
        Ok(Qwen35Q4MtpPromptInputs {
            shifted_token_ids,
            shifted_token_embeddings,
            target_hidden_after_final_norm_rows,
            target_selection,
            target_output_head,
        })
    }

    #[doc(hidden)]
    pub fn mtp_token_embedding_for_validation(
        &mut self,
        token_id: u32,
    ) -> Result<Vec<f32>, String> {
        if self.prompt_token_ids.is_empty() {
            return Err("qwen35_q4_mtp_embedding_prompt_missing".into());
        }
        if !self.generated_token_ids.is_empty() || !self.decode_body.is_empty() {
            return Err("qwen35_q4_mtp_embedding_after_decode".into());
        }
        let embedding_address = self.body.initial_hidden_device_address();
        self.token_io.publish_token(token_id, embedding_address)?;
        self.token_io
            .materialize_hidden_for_validation(embedding_address)
    }

    /// Project an MTP row that has already passed `mtp.norm` through the
    /// target model's shared Q4 vocabulary head without mutating target KV.
    #[doc(hidden)]
    pub fn mtp_proposal_from_normalized_host_for_validation(
        &mut self,
        normalized_hidden: &[f32],
    ) -> Result<(Q4TokenSelection, Q4TokenIoExecutionReceipt), String> {
        if self.prompt_token_ids.is_empty() {
            return Err("qwen35_q4_mtp_proposal_prompt_missing".into());
        }
        if !self.generated_token_ids.is_empty() || !self.decode_body.is_empty() {
            return Err("qwen35_q4_mtp_proposal_after_decode".into());
        }
        let receipt = self
            .token_io
            .execute_output_projection_from_normalized_host_for_validation(normalized_hidden)?;
        let selection = self.token_io.materialize_selection()?;
        validate_selection(&selection)?;
        Ok((selection, receipt))
    }

    /// Diagnostic-only single-token prefix probe. The session is intentionally
    /// not reusable because only a prefix of block-local cache state advances.
    #[doc(hidden)]
    pub fn execute_prompt_prefix_for_validation(
        &mut self,
        token_id: u32,
        block_count: u64,
    ) -> Result<(Q4TokenSelection, Qwen35Q4PrefixStages), String> {
        if !self.prompt_token_ids.is_empty() || !self.generated_token_ids.is_empty() {
            return Err("qwen35_q4_session_prefix_not_fresh".into());
        }
        self.token_io
            .publish_token(token_id, self.body.initial_hidden_device_address())?;
        let (_, output_device_address) =
            self.body
                .execute_prefix_for_validation(0, block_count, false)?;
        let stages = self.body.materialize_prefix_stages_for_validation(
            output_device_address,
            u32::try_from(block_count.saturating_sub(1))
                .map_err(|_| "qwen35_q4_session_prefix_block_overflow".to_string())?,
            0,
        )?;
        self.token_io.execute_output_head(output_device_address)?;
        Ok((self.token_io.materialize_selection()?, stages))
    }

    /// Diagnostic-only cached-token prefix probe. This establishes one exact
    /// prompt token, verifies the accepted token, and then advances only the
    /// requested prefix of the cached continuation. The partially advanced
    /// session must be discarded after the probe.
    #[doc(hidden)]
    pub fn execute_cached_prefix_for_validation(
        &mut self,
        prompt_token_id: u32,
        accepted_token_id: u32,
        block_count: u64,
    ) -> Result<
        (
            Q4TokenSelection,
            Qwen35Q4LinearStateSnapshot,
            Qwen35Q4LinearStateSnapshot,
            Qwen35Q4PrefixStages,
        ),
        String,
    > {
        if !self.prompt_token_ids.is_empty() || !self.generated_token_ids.is_empty() {
            return Err("qwen35_q4_session_cached_prefix_not_fresh".into());
        }
        self.execute_prompt(&[prompt_token_id])?;
        self.token_io
            .execute_output_head(self.body.final_hidden_device_address())?;
        let prompt_selection = self.token_io.materialize_selection()?;
        let selected_token_id = validate_selection(&prompt_selection)?;
        if selected_token_id != accepted_token_id {
            return Err(format!(
                "qwen35_q4_session_cached_prefix_accepted_token_mismatch:actual={selected_token_id}:expected={accepted_token_id}"
            ));
        }
        let terminal_block = u32::try_from(block_count.saturating_sub(1))
            .map_err(|_| "qwen35_q4_session_cached_prefix_block_overflow".to_string())?;
        let validation_linear_block = if terminal_block % 4 == 3 {
            terminal_block.saturating_sub(1)
        } else {
            terminal_block
        };
        let linear_state_before = self
            .body
            .materialize_linear_state_for_validation(validation_linear_block)?;

        self.token_io
            .publish_token(accepted_token_id, self.body.initial_hidden_device_address())?;
        let (_, output_device_address) =
            self.body
                .execute_prefix_for_validation(1, block_count, true)?;
        let stages = self.body.materialize_prefix_stages_for_validation(
            output_device_address,
            terminal_block,
            validation_linear_block,
        )?;
        let linear_state_after = self
            .body
            .materialize_linear_state_for_validation(validation_linear_block)?;
        Ok((
            prompt_selection,
            linear_state_before,
            linear_state_after,
            stages,
        ))
    }

    /// Execute a fixed cached target chunk through the block-major body. This
    /// mutates the live cache and is intentionally exposed only for exact
    /// parity/timing qualification before transactional commit is admitted.
    #[doc(hidden)]
    pub fn execute_cached_chunk_for_validation(
        &mut self,
        token_ids: &[u32],
    ) -> Result<Qwen35Q4CachedChunkValidation, String> {
        self.execute_cached_chunk_internal(token_ids, false)
    }

    fn execute_cached_chunk_internal(
        &mut self,
        token_ids: &[u32],
        allow_live_decode: bool,
    ) -> Result<Qwen35Q4CachedChunkValidation, String> {
        if self.prompt_token_ids.is_empty() {
            return Err("qwen35_q4_cached_chunk_prompt_missing".into());
        }
        if !allow_live_decode
            && (!self.generated_token_ids.is_empty() || !self.decode_body.is_empty())
        {
            return Err("qwen35_q4_cached_chunk_after_decode".into());
        }
        if token_ids.is_empty() {
            return Err("qwen35_q4_cached_chunk_empty".into());
        }
        let cache_rows_before = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_cached_chunk_rows_missing".to_string())?;
        let started = Instant::now();
        let body_started = Instant::now();
        let (body, output_rows) = self
            .body
            .execute_exact_cached_chunk_for_validation(token_ids, &mut self.token_io)?;
        let body_outer_elapsed_us = elapsed_us(body_started);
        if output_rows.len() != token_ids.len() {
            return Err(format!(
                "qwen35_q4_cached_chunk_output_rows:{}!={}",
                output_rows.len(),
                token_ids.len()
            ));
        }
        let mut output_head = Vec::with_capacity(output_rows.len());
        let mut selections = Vec::with_capacity(output_rows.len());
        let mut output_head_submit_elapsed_us = 0u64;
        let mut selection_materialize_elapsed_us = 0u64;
        for output_row in output_rows {
            let output_head_started = Instant::now();
            output_head.push(self.token_io.execute_output_head(output_row)?);
            output_head_submit_elapsed_us =
                output_head_submit_elapsed_us.saturating_add(elapsed_us(output_head_started));
            let selection_started = Instant::now();
            selections.push(self.token_io.materialize_selection()?);
            selection_materialize_elapsed_us =
                selection_materialize_elapsed_us.saturating_add(elapsed_us(selection_started));
        }
        let cache_rows_after = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_cached_chunk_rows_missing_after".to_string())?;
        let expected_rows_after = cache_rows_before
            .checked_add(token_ids.len() as u64)
            .ok_or_else(|| "qwen35_q4_cached_chunk_rows_overflow".to_string())?;
        if cache_rows_after != expected_rows_after || body.cache_rows_after != expected_rows_after {
            return Err(format!(
                "qwen35_q4_cached_chunk_commit_mismatch:{cache_rows_after}:{}!={expected_rows_after}",
                body.cache_rows_after
            ));
        }
        Ok(Qwen35Q4CachedChunkValidation {
            cache_rows_before,
            cache_rows_after,
            body,
            output_head,
            selections,
            body_outer_elapsed_us,
            output_head_submit_elapsed_us,
            selection_materialize_elapsed_us,
            elapsed_us: elapsed_us(started),
        })
    }

    /// Verify a fixed proposal chunk under a reusable device checkpoint. A
    /// partial acceptance restores the pre-verification state and replays only
    /// the accepted prefix before returning the live session to the caller.
    #[doc(hidden)]
    pub fn execute_cached_chunk_transaction_for_validation(
        &mut self,
        token_ids: &[u32],
        accepted_prefix_len: usize,
    ) -> Result<Qwen35Q4CachedTransactionValidation, String> {
        if token_ids.is_empty() || accepted_prefix_len > token_ids.len() {
            return Err(format!(
                "qwen35_q4_cached_transaction_acceptance:{accepted_prefix_len}/{}",
                token_ids.len()
            ));
        }
        let started = Instant::now();
        let checkpoint = self.body.begin_cached_transaction_for_validation()?;
        let verification = self.execute_cached_chunk_for_validation(token_ids)?;
        self.resolve_cached_chunk_transaction_for_validation(
            token_ids,
            accepted_prefix_len,
            checkpoint,
            verification,
            started,
        )
    }

    /// Verify `[target-selected token, MTP draft]` once, derive exact greedy
    /// acceptance from target row zero, then atomically commit the accepted
    /// prefix. A rejected draft commits only the target-selected token.
    #[doc(hidden)]
    pub fn execute_mtp_pair_transaction_for_validation(
        &mut self,
        target_token_id: u32,
        draft_token_id: u32,
    ) -> Result<Qwen35Q4MtpPairTransactionValidation, String> {
        let chunk =
            self.execute_mtp_chunk_transaction_for_validation(target_token_id, &[draft_token_id])?;
        let verify_target_token_id = chunk
            .verify_target_token_ids
            .first()
            .copied()
            .ok_or_else(|| "qwen35_q4_mtp_pair_target_selection_missing".to_string())?;
        Ok(Qwen35Q4MtpPairTransactionValidation {
            target_token_id,
            draft_token_id,
            verify_target_token_id,
            draft_accepted: chunk.accepted_draft_count == 1,
            transaction: chunk.transaction,
        })
    }

    /// Verify `[target-selected token, draft...]` once, derive the longest
    /// exact greedy draft prefix from target rows, and atomically commit only
    /// that prefix. Target row `i` verifies draft `i`; the final target row is
    /// retained for continuation but does not verify another proposal.
    #[doc(hidden)]
    pub fn execute_mtp_chunk_transaction_for_validation(
        &mut self,
        target_token_id: u32,
        draft_token_ids: &[u32],
    ) -> Result<Qwen35Q4MtpChunkTransactionValidation, String> {
        self.execute_mtp_chunk_transaction_with_commit_limit(
            target_token_id,
            draft_token_ids,
            usize::MAX,
        )
    }

    fn execute_mtp_chunk_transaction_with_commit_limit(
        &mut self,
        target_token_id: u32,
        draft_token_ids: &[u32],
        maximum_commit_prefix: usize,
    ) -> Result<Qwen35Q4MtpChunkTransactionValidation, String> {
        if draft_token_ids.is_empty() {
            return Err("qwen35_q4_mtp_chunk_drafts_empty".into());
        }
        if maximum_commit_prefix == 0 {
            return Err("qwen35_q4_mtp_chunk_commit_prefix_empty".into());
        }
        let mut token_ids = Vec::with_capacity(draft_token_ids.len().saturating_add(1));
        token_ids.push(target_token_id);
        token_ids.extend_from_slice(draft_token_ids);
        let started = Instant::now();
        let checkpoint = self.body.begin_cached_transaction_for_validation()?;
        let verification = match self.execute_cached_chunk_internal(&token_ids, true) {
            Ok(verification) => verification,
            Err(error) => {
                let verified_rows = self
                    .body
                    .cache_rows()
                    .unwrap_or(checkpoint.cache_rows_before);
                let _ = self
                    .body
                    .rollback_cached_transaction_for_validation(verified_rows);
                return Err(error);
            }
        };
        let acceptance =
            match derive_mtp_chunk_acceptance(draft_token_ids, &verification.selections) {
                Ok(acceptance) => acceptance,
                Err(error) => {
                    let _ = self
                        .body
                        .rollback_cached_transaction_for_validation(verification.cache_rows_after);
                    return Err(error);
                }
            };
        let accepted_prefix_len = acceptance
            .accepted_prefix_len
            .min(maximum_commit_prefix)
            .max(1);
        let accepted_draft_count = accepted_prefix_len.saturating_sub(1);
        let transaction = self.resolve_cached_chunk_transaction_for_validation(
            &token_ids,
            accepted_prefix_len,
            checkpoint,
            verification,
            started,
        )?;
        Ok(Qwen35Q4MtpChunkTransactionValidation {
            target_token_id,
            draft_token_ids: draft_token_ids.to_vec(),
            verify_target_token_ids: acceptance.verify_target_token_ids,
            accepted_draft_count,
            first_rejected_draft_index: (accepted_draft_count < draft_token_ids.len())
                .then_some(accepted_draft_count)
                .or(acceptance.first_rejected_draft_index),
            transaction,
        })
    }

    fn resolve_cached_chunk_transaction_for_validation(
        &mut self,
        token_ids: &[u32],
        accepted_prefix_len: usize,
        checkpoint: Qwen35Q4BodyTransactionReceipt,
        verification: Qwen35Q4CachedChunkValidation,
        started: Instant,
    ) -> Result<Qwen35Q4CachedTransactionValidation, String> {
        let verified_rows = verification.cache_rows_after;
        let (transaction_resolution, accepted_prefix_replay, accepted_prefix_replay_mode) =
            if accepted_prefix_len == token_ids.len() {
                (
                    self.body
                        .commit_cached_transaction_for_validation(verified_rows)?,
                    None,
                    None,
                )
            } else {
                let rollback = self
                    .body
                    .rollback_cached_transaction_for_validation(verified_rows)?;
                let (replay, replay_mode) = if accepted_prefix_len == 0 {
                    (None, None)
                } else if accepted_prefix_len == 1 {
                    let sequence = self.execute_cached_sequence_internal(
                        &token_ids[..accepted_prefix_len],
                        true,
                    )?;
                    let body = sequence.body.into_iter().next().ok_or_else(|| {
                        "qwen35_q4_cached_transaction_replay_body_missing".to_string()
                    })?;
                    (
                        Some(Qwen35Q4CachedChunkValidation {
                            cache_rows_before: sequence.cache_rows_before,
                            cache_rows_after: sequence.cache_rows_after,
                            body,
                            output_head: sequence.output_head,
                            selections: sequence.selections,
                            body_outer_elapsed_us: sequence.elapsed_us,
                            output_head_submit_elapsed_us: 0,
                            selection_materialize_elapsed_us: 0,
                            elapsed_us: sequence.elapsed_us,
                        }),
                        Some("single_token_body"),
                    )
                } else {
                    (
                        Some(self.execute_cached_chunk_internal(
                            &token_ids[..accepted_prefix_len],
                            true,
                        )?),
                        Some("block_major_body"),
                    )
                };
                (rollback, replay, replay_mode)
            };
        let expected_rows_after = checkpoint
            .cache_rows_before
            .checked_add(accepted_prefix_len as u64)
            .ok_or_else(|| "qwen35_q4_cached_transaction_rows_overflow".to_string())?;
        let cache_rows_after = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_cached_transaction_rows_missing".to_string())?;
        if cache_rows_after != expected_rows_after {
            return Err(format!(
                "qwen35_q4_cached_transaction_commit_rows:{cache_rows_after}!={expected_rows_after}"
            ));
        }
        Ok(Qwen35Q4CachedTransactionValidation {
            checkpoint,
            verification,
            accepted_prefix_len,
            transaction_resolution,
            accepted_prefix_replay,
            accepted_prefix_replay_mode,
            cache_rows_after,
            elapsed_us: elapsed_us(started),
        })
    }

    /// Execute the same fixed token inputs one row at a time through the
    /// qualified Q8 cached body. The output checkpoints match the cached-chunk
    /// validation surface, making total wall directly comparable.
    #[doc(hidden)]
    pub fn execute_cached_sequence_for_validation(
        &mut self,
        token_ids: &[u32],
    ) -> Result<Qwen35Q4CachedSequenceValidation, String> {
        self.execute_cached_sequence_internal(token_ids, false)
    }

    fn execute_cached_sequence_internal(
        &mut self,
        token_ids: &[u32],
        allow_live_decode: bool,
    ) -> Result<Qwen35Q4CachedSequenceValidation, String> {
        if self.prompt_token_ids.is_empty() {
            return Err("qwen35_q4_cached_sequence_prompt_missing".into());
        }
        if !allow_live_decode
            && (!self.generated_token_ids.is_empty() || !self.decode_body.is_empty())
        {
            return Err("qwen35_q4_cached_sequence_after_decode".into());
        }
        if token_ids.is_empty() {
            return Err("qwen35_q4_cached_sequence_empty".into());
        }
        let cache_rows_before = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_cached_sequence_rows_missing".to_string())?;
        let started = Instant::now();
        let mut body = Vec::with_capacity(token_ids.len());
        let mut output_head = Vec::with_capacity(token_ids.len());
        let mut selections = Vec::with_capacity(token_ids.len());
        let mut prefix_elapsed_us = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids {
            self.token_io
                .publish_token(token_id, self.body.initial_hidden_device_address())?;
            let row = self
                .body
                .cache_rows()
                .ok_or_else(|| "qwen35_q4_cached_sequence_row_missing".to_string())?;
            body.push(self.body.execute_token(row, self.decode_diagnostic_flags)?);
            output_head.push(
                self.token_io
                    .execute_output_head(self.body.final_hidden_device_address())?,
            );
            selections.push(self.token_io.materialize_selection()?);
            prefix_elapsed_us.push(elapsed_us(started));
        }
        let cache_rows_after = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_cached_sequence_rows_missing_after".to_string())?;
        let expected_rows_after = cache_rows_before
            .checked_add(token_ids.len() as u64)
            .ok_or_else(|| "qwen35_q4_cached_sequence_rows_overflow".to_string())?;
        if cache_rows_after != expected_rows_after {
            return Err(format!(
                "qwen35_q4_cached_sequence_commit_mismatch:{cache_rows_after}!={expected_rows_after}"
            ));
        }
        Ok(Qwen35Q4CachedSequenceValidation {
            cache_rows_before,
            cache_rows_after,
            body,
            output_head,
            selections,
            prefix_elapsed_us,
            elapsed_us: elapsed_us(started),
        })
    }

    /// Measure ordinary sequential decode from the current warm state and
    /// restore that state before returning. This provides an exact reference
    /// for a following transactional MTP candidate without opening a second
    /// model owner or retaining another device arena.
    #[doc(hidden)]
    pub fn execute_cached_sequence_reference_without_commit_for_validation(
        &mut self,
        token_ids: &[u32],
    ) -> Result<
        (
            Qwen35Q4CachedSequenceValidation,
            Qwen35Q4BodyTransactionReceipt,
        ),
        String,
    > {
        let checkpoint = self.body.begin_cached_transaction_for_validation()?;
        let sequence = match self.execute_cached_sequence_for_validation(token_ids) {
            Ok(sequence) => sequence,
            Err(error) => {
                let current_rows = self
                    .body
                    .cache_rows()
                    .unwrap_or(checkpoint.cache_rows_before);
                let _ = self
                    .body
                    .rollback_cached_transaction_for_validation(current_rows);
                return Err(error);
            }
        };
        let rollback = self
            .body
            .rollback_cached_transaction_for_validation(sequence.cache_rows_after)?;
        let restored_rows = self
            .body
            .cache_rows()
            .ok_or_else(|| "qwen35_q4_cached_reference_rows_missing_after_rollback".to_string())?;
        if restored_rows != checkpoint.cache_rows_before {
            return Err(format!(
                "qwen35_q4_cached_reference_rollback_rows:{restored_rows}!={}",
                checkpoint.cache_rows_before
            ));
        }
        Ok((sequence, rollback))
    }

    /// Run the qualified one-shot prompt-boundary MTP transaction, retire the
    /// assistant, and return ordinary adaptive decode to the completion
    /// Warden. Phase A must admit this path before calling it.
    pub fn execute_prompt_boundary_mtp_adaptive_decode(
        &mut self,
        prompt: &[u32],
        sidecar: &Qwen35MtpSidecar,
        mtp_config: &Qwen35MtpPreFcConfig,
        draft_depth: usize,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<(), String> {
        if !self.prompt_token_ids.is_empty() || !self.generated_token_ids.is_empty() {
            return Err("qwen35_q4_prompt_boundary_mtp_session_not_fresh".into());
        }
        if !self.completion_contract.enabled {
            return Err("qwen35_q4_prompt_boundary_mtp_requires_warden".into());
        }
        if draft_depth != 3 {
            return Err(format!(
                "qwen35_q4_prompt_boundary_mtp_depth_unqualified:{draft_depth}"
            ));
        }
        let initial_steps = self
            .completion_contract
            .initial_decode_steps
            .min(self.admitted_decode_steps);
        if initial_steps < draft_depth.saturating_add(1) {
            return Err(format!(
                "qwen35_q4_prompt_boundary_mtp_lease_too_small:{initial_steps}"
            ));
        }

        let started = Instant::now();
        let context = self.mtp_device_prompt_context_for_validation(
            prompt.len(),
            prompt
                .len()
                .saturating_add(self.admitted_decode_steps)
                .saturating_add(draft_depth)
                .saturating_add(2),
        )?;
        let prompt_inputs = self.mtp_prompt_inputs_for_validation(prompt)?;
        let pending_target_token_id = validate_selection(&prompt_inputs.target_selection)?;
        let mut temporary_kv = Qwen35MtpTemporaryKv::default();
        let prompt_sync_started = Instant::now();
        let prompt_body = execute_qwen35_mtp_prompt_body_fused_device_for_validation(
            sidecar,
            &prompt_inputs.shifted_token_ids,
            &prompt_inputs.shifted_token_embeddings,
            &prompt_inputs.target_hidden_after_final_norm_rows,
            0,
            mtp_config,
            &mut temporary_kv,
            &context,
            false,
        )?;
        let prompt_sync_us = elapsed_us(prompt_sync_started);
        let mut mtp_hidden = prompt_body
            .final_norm_rows
            .last()
            .cloned()
            .ok_or_else(|| "qwen35_q4_prompt_boundary_mtp_hidden_missing".to_string())?;
        if temporary_kv.rows() != prompt.len()
            || !mtp_hidden.iter().all(|value| value.is_finite())
            || prompt_body.receipt.get("ok").and_then(Value::as_bool) != Some(true)
        {
            return Err("qwen35_q4_prompt_boundary_mtp_prompt_sync_invalid".into());
        }

        let proposal_started = Instant::now();
        let mut draft_token_ids = Vec::with_capacity(draft_depth);
        let mut proposal_selections = Vec::with_capacity(draft_depth);
        let mut proposal_recurrence_us = 0u64;
        let mut proposal_head_us = 0u64;
        for draft_index in 0..draft_depth {
            if draft_index > 0 {
                let advance_started = Instant::now();
                let prior_token_id = draft_token_ids[draft_index - 1];
                let embedding = self.mtp_token_embedding_for_validation(prior_token_id)?;
                let advance = execute_qwen35_mtp_prompt_body_fused_device_for_validation(
                    sidecar,
                    std::slice::from_ref(&prior_token_id),
                    std::slice::from_ref(&embedding),
                    std::slice::from_ref(&mtp_hidden),
                    temporary_kv.rows(),
                    mtp_config,
                    &mut temporary_kv,
                    &context,
                    false,
                )?;
                mtp_hidden = advance.final_norm_rows.into_iter().next().ok_or_else(|| {
                    "qwen35_q4_prompt_boundary_mtp_recurrence_hidden_missing".to_string()
                })?;
                if !mtp_hidden.iter().all(|value| value.is_finite())
                    || advance.receipt.get("ok").and_then(Value::as_bool) != Some(true)
                {
                    return Err("qwen35_q4_prompt_boundary_mtp_recurrence_invalid".into());
                }
                proposal_recurrence_us =
                    proposal_recurrence_us.saturating_add(elapsed_us(advance_started));
            }
            let head_started = Instant::now();
            let (selection, _) =
                self.mtp_proposal_from_normalized_host_for_validation(&mtp_hidden)?;
            proposal_head_us = proposal_head_us.saturating_add(elapsed_us(head_started));
            draft_token_ids.push(validate_selection(&selection)?);
            proposal_selections.push(selection);
        }
        let proposal_us = elapsed_us(proposal_started);

        let proposed_tokens = std::iter::once(pending_target_token_id)
            .chain(draft_token_ids.iter().copied())
            .collect::<Vec<_>>();
        let mut preview_state = self.completion_state.clone();
        let mut preview_segment = Vec::with_capacity(proposed_tokens.len());
        let mut maximum_commit_prefix = proposed_tokens.len().min(initial_steps);
        for (index, &token_id) in proposed_tokens
            .iter()
            .take(maximum_commit_prefix)
            .enumerate()
        {
            preview_segment.push(token_id as usize);
            if preview_state.observe(&self.completion_contract, &preview_segment) {
                maximum_commit_prefix = index.saturating_add(1);
                break;
            }
        }

        let transaction_started = Instant::now();
        let transaction = self.execute_mtp_chunk_transaction_with_commit_limit(
            pending_target_token_id,
            &draft_token_ids,
            maximum_commit_prefix,
        )?;
        let transaction_us = elapsed_us(transaction_started);
        let accepted_drafts = transaction.accepted_draft_count;
        let committed_token_ids = std::iter::once(pending_target_token_id)
            .chain(draft_token_ids.iter().take(accepted_drafts).copied())
            .collect::<Vec<_>>();
        let committed_chunk = transaction
            .transaction
            .accepted_prefix_replay
            .as_ref()
            .unwrap_or(&transaction.transaction.verification);
        if committed_chunk.selections.len() != committed_token_ids.len()
            || committed_chunk.output_head.len() != committed_token_ids.len()
        {
            return Err("qwen35_q4_prompt_boundary_mtp_commit_shape_invalid".into());
        }
        let pending_selection =
            committed_chunk.selections.last().cloned().ok_or_else(|| {
                "qwen35_q4_prompt_boundary_mtp_pending_selection_missing".to_string()
            })?;
        let pending_output_head =
            committed_chunk.output_head.last().cloned().ok_or_else(|| {
                "qwen35_q4_prompt_boundary_mtp_pending_output_missing".to_string()
            })?;

        self.decode_body.push(committed_chunk.body.clone());
        self.decode_body_wall_us = self.decode_body_wall_us.saturating_add(transaction_us);
        let mut selected_tokens = Vec::with_capacity(committed_token_ids.len());
        selected_tokens.push(prompt_inputs.target_selection.clone());
        selected_tokens.extend(
            committed_chunk
                .selections
                .iter()
                .take(accepted_drafts)
                .cloned(),
        );
        let mut selected_outputs = Vec::with_capacity(committed_token_ids.len());
        selected_outputs.push(prompt_inputs.target_output_head.clone());
        selected_outputs.extend(
            committed_chunk
                .output_head
                .iter()
                .take(accepted_drafts)
                .cloned(),
        );
        let mut lease_tokens = Vec::with_capacity(committed_token_ids.len());
        for ((token_id, selection), output) in committed_token_ids
            .iter()
            .copied()
            .zip(selected_tokens)
            .zip(selected_outputs)
        {
            if validate_selection(&selection)? != token_id {
                return Err("qwen35_q4_prompt_boundary_mtp_commit_selection_mismatch".into());
            }
            self.output_head.push(output);
            self.token_trace.push(Qwen35Q4TokenTrace {
                token_ordinal: self.generated_token_ids.len(),
                token_id,
                topk_ids: selection.indices.clone(),
                topk_values: selection.values.clone(),
                nonfinite_count: selection.nonfinite_count,
            });
            self.generated_token_ids.push(token_id);
            lease_tokens.push(token_id as usize);
            let terminated = self
                .completion_state
                .observe(&self.completion_contract, &lease_tokens);
            if terminated && self.generated_token_ids.len() != committed_token_ids.len() {
                return Err("qwen35_q4_prompt_boundary_mtp_committed_past_warden".into());
            }
        }

        let target_body_invocations = 1usize
            .saturating_add(transaction.transaction.accepted_prefix_replay.is_some() as usize);
        self.prompt_boundary_mtp = Some(json!({
            "schema_version": "lokai.qwen35.prompt_boundary_mtp_execution.v1",
            "mode": "prompt_boundary_once",
            "draft_depth": draft_depth,
            "proposed_token_ids": draft_token_ids,
            "accepted_draft_count": accepted_drafts,
            "committed_token_ids": committed_token_ids,
            "first_rejected_draft_index": transaction.first_rejected_draft_index,
            "assistant_retired_after_transaction": true,
            "completion_warden_commit_limit": maximum_commit_prefix,
            "target_passes_avoided": transaction
                .transaction
                .accepted_prefix_len
                .saturating_sub(target_body_invocations),
            "prompt_sync_us": prompt_sync_us,
            "prompt_sync_receipt": prompt_body.receipt,
            "proposal_us": proposal_us,
            "proposal_recurrence_us": proposal_recurrence_us,
            "proposal_head_us": proposal_head_us,
            "target_transaction_us": transaction_us,
            "temporary_mtp_kv_rows_at_retirement": temporary_kv.rows(),
            "proposal_selections": proposal_selections.iter().map(|selection| json!({
                "indices": selection.indices,
                "values": selection.values,
                "nonfinite_count": selection.nonfinite_count,
            })).collect::<Vec<_>>(),
            "target_verify_token_ids": transaction.verify_target_token_ids,
            "monolith_callback": false,
            "python_used": false,
            "torch_used": false,
        }));

        let exact_cached_f32 = mode == Qwen35Q4CachedDecodeMode::ExactF32;
        let mut pending = Some((pending_selection, pending_output_head));
        if self.completion_state.terminated_by == "running" {
            let remaining_initial = initial_steps.saturating_sub(self.generated_token_ids.len());
            pending = self.execute_decode_lease_with_pending(
                started,
                remaining_initial,
                exact_cached_f32,
                pending,
                &lease_tokens,
            )?;
        }
        if self.completion_state.terminated_by == "max_decode_steps"
            && self.completion_contract.continuation_enabled
            && self.generated_token_ids.len() < self.admitted_decode_steps
        {
            self.completion_state.resume_healthy_lease()?;
            self.continuation_count = self.continuation_count.saturating_add(1);
            let remaining = self
                .admitted_decode_steps
                .saturating_sub(self.generated_token_ids.len());
            self.execute_decode_lease_with_pending(
                started,
                remaining,
                exact_cached_f32,
                pending,
                &[],
            )?;
        }
        self.decode_wall_us = elapsed_us(started);
        Ok(())
    }

    /// Exercise prompt/history lookup speculation through the same persistent
    /// target owner used by ordinary decode. This remains validation-only
    /// until complete-wall and prompt-distribution gates qualify the route.
    #[doc(hidden)]
    pub fn execute_ngram_speculative_decode_for_validation(
        &mut self,
        config: NgramPromptLookupConfig,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<(), String> {
        let config = config.validate()?;
        if self.prompt_token_ids.is_empty() {
            return Err("qwen35_q4_ngram_speculative_prompt_missing".into());
        }
        if !self.generated_token_ids.is_empty() || !self.decode_body.is_empty() {
            return Err("qwen35_q4_ngram_speculative_decode_already_started".into());
        }
        if mode != Qwen35Q4CachedDecodeMode::Q8 {
            return Err("qwen35_q4_ngram_speculative_requires_q8_decode".into());
        }
        if self.multimodal_rope_delta.is_some() {
            return Err("qwen35_q4_ngram_speculative_multimodal_unqualified".into());
        }

        let started = Instant::now();
        let initial_steps = if self.completion_contract.enabled {
            self.completion_contract
                .initial_decode_steps
                .min(self.admitted_decode_steps)
        } else {
            self.admitted_decode_steps
        };
        let mut stats = NgramSpeculativeDecodeStats::default();
        let mut cooldown_tokens = 0usize;
        let mut speculation_retired = false;
        let mut trusted_source_start = None;
        let mut pending = self.execute_ngram_speculative_lease(
            started,
            initial_steps,
            None,
            &[],
            config,
            &mut cooldown_tokens,
            &mut speculation_retired,
            &mut trusted_source_start,
            &mut stats,
        )?;
        if self.completion_state.terminated_by == "max_decode_steps"
            && self.completion_contract.continuation_enabled
            && self.generated_token_ids.len() < self.admitted_decode_steps
        {
            self.completion_state.resume_healthy_lease()?;
            self.continuation_count = self.continuation_count.saturating_add(1);
            let remaining = self
                .admitted_decode_steps
                .saturating_sub(self.generated_token_ids.len());
            pending = self.execute_ngram_speculative_lease(
                started,
                remaining,
                pending,
                &[],
                config,
                &mut cooldown_tokens,
                &mut speculation_retired,
                &mut trusted_source_start,
                &mut stats,
            )?;
        }
        self.decode_wall_us = elapsed_us(started);
        self.ngram_speculative_decode = Some(json!({
            "schema_version": "lokai.qwen35.ngram_speculative_decode.v1",
            "mode": "persistent_prompt_history_lookup",
            "minimum_match_tokens": config.minimum_match_tokens,
            "maximum_match_tokens": config.maximum_match_tokens,
            "minimum_draft_tokens": config.minimum_draft_tokens,
            "maximum_draft_tokens": config.maximum_draft_tokens,
            "proposal_attempts": stats.proposal_attempts,
            "proposed_draft_tokens": stats.proposed_draft_tokens,
            "accepted_draft_tokens": stats.accepted_draft_tokens,
            "fully_accepted_transactions": stats.fully_accepted_transactions,
            "rejected_transactions": stats.rejected_transactions,
            "confidence_retirements": stats.confidence_retirements,
            "ordinary_tokens": stats.ordinary_tokens,
            "target_passes_avoided": stats.target_passes_avoided,
            "transaction_wall_us": stats.transaction_wall_us,
            "cooldown_tokens_remaining": cooldown_tokens,
            "speculation_retired": speculation_retired,
            "retired_after_rejection": stats.rejected_transactions > 0,
            "pending_selection_retained": pending.is_some(),
            "transactions": stats.transactions,
            "production_admission": false,
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        }));
        Ok(())
    }

    fn execute_ngram_speculative_lease(
        &mut self,
        started: Instant,
        requested_steps: usize,
        mut pending: Option<(Q4TokenSelection, Q4TokenIoExecutionReceipt)>,
        lease_prefix: &[usize],
        config: NgramPromptLookupConfig,
        cooldown_tokens: &mut usize,
        speculation_retired: &mut bool,
        trusted_source_start: &mut Option<usize>,
        stats: &mut NgramSpeculativeDecodeStats,
    ) -> Result<Option<(Q4TokenSelection, Q4TokenIoExecutionReceipt)>, String> {
        if requested_steps == 0 {
            self.completion_state
                .finalize_budget(&self.completion_contract);
            return Ok(pending);
        }
        let lease_start = self.generated_token_ids.len();
        let mut lease_tokens =
            Vec::with_capacity(lease_prefix.len().saturating_add(requested_steps));
        lease_tokens.extend_from_slice(lease_prefix);

        while self.generated_token_ids.len().saturating_sub(lease_start) < requested_steps
            && self.completion_state.terminated_by == "running"
        {
            if pending.is_none() {
                let output_head_started = Instant::now();
                let output = self
                    .token_io
                    .execute_output_head(self.body.final_hidden_device_address())?;
                let selection = self.token_io.materialize_selection()?;
                self.output_head_wall_us = self
                    .output_head_wall_us
                    .saturating_add(elapsed_us(output_head_started));
                pending = Some((selection, output));
            }
            let pending_token_id = validate_selection(
                &pending
                    .as_ref()
                    .ok_or_else(|| "qwen35_q4_ngram_pending_missing".to_string())?
                    .0,
            )?;
            let lease_used = self.generated_token_ids.len().saturating_sub(lease_start);
            let remaining = requested_steps.saturating_sub(lease_used);
            let mut history = Vec::with_capacity(
                self.prompt_token_ids
                    .len()
                    .saturating_add(self.generated_token_ids.len()),
            );
            history.extend_from_slice(&self.prompt_token_ids);
            history.extend_from_slice(&self.generated_token_ids);

            let proposal = if !*speculation_retired
                && *cooldown_tokens == 0
                && remaining > config.minimum_draft_tokens
            {
                propose_prompt_lookup_tokens(&history, pending_token_id, config)?
            } else {
                None
            };
            if let Some(mut proposal) = proposal {
                proposal
                    .draft_token_ids
                    .truncate(remaining.saturating_sub(1));
                let source_chain_admitted = trusted_source_start.map_or(
                    proposal.matched_token_count == config.minimum_match_tokens,
                    |source_start| {
                        source_start == proposal.source_start
                            || proposal.matched_token_count == config.minimum_match_tokens
                    },
                );
                if !source_chain_admitted {
                    stats.confidence_retirements = stats.confidence_retirements.saturating_add(1);
                    *speculation_retired = true;
                } else if proposal.draft_token_ids.len() >= config.minimum_draft_tokens {
                    let proposed_tokens = std::iter::once(pending_token_id)
                        .chain(proposal.draft_token_ids.iter().copied())
                        .collect::<Vec<_>>();
                    let mut preview_state = self.completion_state.clone();
                    let mut preview_segment = lease_tokens.clone();
                    let mut maximum_commit_prefix = proposed_tokens.len();
                    for (index, &token_id) in proposed_tokens.iter().enumerate() {
                        preview_segment.push(token_id as usize);
                        if preview_state.observe(&self.completion_contract, &preview_segment) {
                            maximum_commit_prefix = index.saturating_add(1);
                            break;
                        }
                    }
                    if maximum_commit_prefix > config.minimum_draft_tokens {
                        stats.proposal_attempts = stats.proposal_attempts.saturating_add(1);
                        stats.proposed_draft_tokens = stats
                            .proposed_draft_tokens
                            .saturating_add(proposal.draft_token_ids.len());
                        let transaction_started = Instant::now();
                        let transaction = self.execute_mtp_chunk_transaction_with_commit_limit(
                            pending_token_id,
                            &proposal.draft_token_ids,
                            maximum_commit_prefix,
                        )?;
                        let transaction_us = elapsed_us(transaction_started);
                        stats.transaction_wall_us =
                            stats.transaction_wall_us.saturating_add(transaction_us);
                        let accepted_drafts = transaction.accepted_draft_count;
                        stats.accepted_draft_tokens =
                            stats.accepted_draft_tokens.saturating_add(accepted_drafts);
                        let fully_accepted = accepted_drafts == proposal.draft_token_ids.len();
                        if fully_accepted {
                            stats.fully_accepted_transactions =
                                stats.fully_accepted_transactions.saturating_add(1);
                            *trusted_source_start = Some(proposal.source_start);
                            *cooldown_tokens = 0;
                        } else {
                            stats.rejected_transactions =
                                stats.rejected_transactions.saturating_add(1);
                            *speculation_retired = true;
                            *cooldown_tokens = 0;
                        }

                        let committed_token_ids = std::iter::once(pending_token_id)
                            .chain(
                                proposal
                                    .draft_token_ids
                                    .iter()
                                    .take(accepted_drafts)
                                    .copied(),
                            )
                            .collect::<Vec<_>>();
                        let committed_chunk = transaction
                            .transaction
                            .accepted_prefix_replay
                            .as_ref()
                            .unwrap_or(&transaction.transaction.verification);
                        if committed_chunk.selections.len() != committed_token_ids.len()
                            || committed_chunk.output_head.len() != committed_token_ids.len()
                        {
                            return Err("qwen35_q4_ngram_commit_shape_invalid".into());
                        }
                        let next_pending =
                            (
                                committed_chunk.selections.last().cloned().ok_or_else(|| {
                                    "qwen35_q4_ngram_next_selection_missing".to_string()
                                })?,
                                committed_chunk.output_head.last().cloned().ok_or_else(|| {
                                    "qwen35_q4_ngram_next_output_missing".to_string()
                                })?,
                            );
                        let (pending_selection, pending_output) = pending
                            .take()
                            .ok_or_else(|| "qwen35_q4_ngram_pending_consumed".to_string())?;
                        let selected_tokens = std::iter::once(pending_selection)
                            .chain(
                                committed_chunk
                                    .selections
                                    .iter()
                                    .take(accepted_drafts)
                                    .cloned(),
                            )
                            .collect::<Vec<_>>();
                        let selected_outputs = std::iter::once(pending_output)
                            .chain(
                                committed_chunk
                                    .output_head
                                    .iter()
                                    .take(accepted_drafts)
                                    .cloned(),
                            )
                            .collect::<Vec<_>>();
                        self.decode_body
                            .push(transaction.transaction.verification.body.clone());
                        if let Some(replay) =
                            transaction.transaction.accepted_prefix_replay.as_ref()
                        {
                            self.decode_body.push(replay.body.clone());
                        }
                        self.decode_body_wall_us =
                            self.decode_body_wall_us.saturating_add(transaction_us);

                        let committed_token_count = committed_token_ids.len();
                        for (commit_index, ((token_id, selection), output)) in committed_token_ids
                            .iter()
                            .copied()
                            .zip(selected_tokens)
                            .zip(selected_outputs)
                            .enumerate()
                        {
                            if validate_selection(&selection)? != token_id {
                                return Err("qwen35_q4_ngram_commit_selection_mismatch".into());
                            }
                            self.output_head.push(output);
                            self.token_trace.push(Qwen35Q4TokenTrace {
                                token_ordinal: self.generated_token_ids.len(),
                                token_id,
                                topk_ids: selection.indices.clone(),
                                topk_values: selection.values.clone(),
                                nonfinite_count: selection.nonfinite_count,
                            });
                            self.generated_token_ids.push(token_id);
                            lease_tokens.push(token_id as usize);
                            let completed = self
                                .completion_state
                                .observe(&self.completion_contract, &lease_tokens);
                            if completed && commit_index.saturating_add(1) != committed_token_count
                            {
                                return Err("qwen35_q4_ngram_committed_past_warden".into());
                            }
                        }
                        let body_invocations = 1usize.saturating_add(
                            transaction.transaction.accepted_prefix_replay.is_some() as usize,
                        );
                        let passes_avoided = transaction
                            .transaction
                            .accepted_prefix_len
                            .saturating_sub(body_invocations);
                        stats.target_passes_avoided =
                            stats.target_passes_avoided.saturating_add(passes_avoided);
                        stats.transactions.push(json!({
                            "matched_token_count": proposal.matched_token_count,
                            "source_start": proposal.source_start,
                            "draft_token_ids": proposal.draft_token_ids,
                            "accepted_draft_count": accepted_drafts,
                            "committed_token_ids": committed_token_ids,
                            "fully_accepted": fully_accepted,
                            "first_rejected_draft_index": transaction.first_rejected_draft_index,
                            "transaction_us": transaction_us,
                            "verification_us": transaction.transaction.verification.elapsed_us,
                            "resolution_operation": transaction.transaction.transaction_resolution.operation,
                            "target_passes_avoided": passes_avoided,
                        }));
                        pending = (self.completion_state.terminated_by == "running")
                            .then_some(next_pending);
                        continue;
                    }
                }
            }

            let (selection, output) = pending
                .take()
                .ok_or_else(|| "qwen35_q4_ngram_ordinary_pending_missing".to_string())?;
            let token_id = validate_selection(&selection)?;
            self.output_head.push(output);
            self.token_trace.push(Qwen35Q4TokenTrace {
                token_ordinal: self.generated_token_ids.len(),
                token_id,
                topk_ids: selection.indices.clone(),
                topk_values: selection.values.clone(),
                nonfinite_count: selection.nonfinite_count,
            });
            self.generated_token_ids.push(token_id);
            lease_tokens.push(token_id as usize);
            stats.ordinary_tokens = stats.ordinary_tokens.saturating_add(1);
            *cooldown_tokens = (*cooldown_tokens).saturating_sub(1);
            let completed = self
                .completion_state
                .observe(&self.completion_contract, &lease_tokens);
            if completed {
                break;
            }
            let lease_used = self.generated_token_ids.len().saturating_sub(lease_start);
            if lease_used < requested_steps || self.completion_contract.continuation_enabled {
                let decode_body_started = Instant::now();
                self.token_io
                    .publish_token(token_id, self.body.initial_hidden_device_address())?;
                let cache_rows_before = self
                    .body
                    .cache_rows()
                    .ok_or_else(|| "qwen35_q4_ngram_cache_rows_missing_after_prompt".to_string())?;
                let body = self
                    .body
                    .execute_token(cache_rows_before, self.decode_diagnostic_flags)?;
                self.decode_body_wall_us = self
                    .decode_body_wall_us
                    .saturating_add(elapsed_us(decode_body_started));
                self.decode_body.push(body);
            }
        }
        self.completion_state
            .finalize_budget(&self.completion_contract);
        emit_action_model_progress(
            "decode_progress",
            json!({
                "decode_tokens": self.generated_token_ids.len(),
                "elapsed_ms": decode_progress_ms(self.decode_wall_us, started),
                "active_rows": 0,
                "completed_rows": 1,
                "total_rows": 1,
                "speculative_target_passes_avoided": stats.target_passes_avoided,
            }),
        );
        self.text_progress.publish(&self.generated_token_ids);
        Ok(pending)
    }

    /// Run the initial adaptive lease and, when permitted, renew it against
    /// the same cache until completion or the admitted authority boundary.
    pub fn execute_adaptive_decode(&mut self) -> Result<(), String> {
        self.execute_adaptive_decode_with_mode(Qwen35Q4CachedDecodeMode::Q8)
    }

    #[doc(hidden)]
    pub fn enable_decode_device_profile_for_validation(&mut self) -> Result<(), String> {
        if !self.generated_token_ids.is_empty() || !self.decode_body.is_empty() {
            return Err("qwen35_q4_session_device_profile_after_decode".into());
        }
        self.decode_diagnostic_flags = Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE;
        Ok(())
    }

    pub fn execute_adaptive_decode_with_mode(
        &mut self,
        mode: Qwen35Q4CachedDecodeMode,
    ) -> Result<(), String> {
        self.execute_adaptive_decode_with_mode_interruptible(mode, || false)
    }

    pub fn execute_adaptive_decode_with_mode_interruptible<F>(
        &mut self,
        mode: Qwen35Q4CachedDecodeMode,
        should_cancel: F,
    ) -> Result<(), String>
    where
        F: Fn() -> bool,
    {
        if self.prompt_token_ids.is_empty()
            && !(self.conversation_turn > 1
                && self.carried_terminal_token_id.is_some()
                && self.body.cache_rows().is_some_and(|rows| rows > 0))
        {
            return Err("qwen35_q4_session_prompt_missing".into());
        }
        if !self.generated_token_ids.is_empty() {
            return Err("qwen35_q4_session_decode_already_started".into());
        }
        let started = Instant::now();
        let initial_steps = if self.completion_contract.enabled {
            self.completion_contract
                .initial_decode_steps
                .min(self.admitted_decode_steps)
        } else {
            self.admitted_decode_steps
        };
        let exact_cached_f32 = mode == Qwen35Q4CachedDecodeMode::ExactF32;
        self.execute_decode_lease_with_mode_interruptible(
            started,
            initial_steps,
            exact_cached_f32,
            &should_cancel,
        )?;
        if self.completion_state.terminated_by == "max_decode_steps"
            && self.completion_contract.continuation_enabled
            && self.generated_token_ids.len() < self.admitted_decode_steps
        {
            if should_cancel() {
                return Err("qwen35_q4_session_cancelled".into());
            }
            self.completion_state.resume_healthy_lease()?;
            self.continuation_count = self.continuation_count.saturating_add(1);
            let remaining = self
                .admitted_decode_steps
                .saturating_sub(self.generated_token_ids.len());
            self.execute_decode_lease_with_mode_interruptible(
                started,
                remaining,
                exact_cached_f32,
                &should_cancel,
            )?;
        }
        self.decode_wall_us = elapsed_us(started);
        Ok(())
    }

    /// Diagnostic-only decode using the exact F32 activation tail for cached
    /// tokens. This measures the numerical boundary between the exact and Q8
    /// activation modes without changing the admitted production default.
    #[doc(hidden)]
    pub fn execute_exact_cached_decode_for_validation(&mut self) -> Result<(), String> {
        self.execute_adaptive_decode_with_mode(Qwen35Q4CachedDecodeMode::ExactF32)
    }

    /// Renew a healthy budget-exhausted session without prompt replay. This is
    /// deliberately explicit so the authority plane can grant more work while
    /// the model-owned runtime preserves cache and device state.
    pub fn continue_decode(&mut self, additional_steps: usize) -> Result<(), String> {
        if additional_steps == 0 {
            return Err("qwen35_q4_session_continuation_empty".into());
        }
        if !self.completion_contract.continuation_enabled {
            return Err("qwen35_q4_session_continuation_disabled".into());
        }
        self.completion_state.resume_healthy_lease()?;
        self.admitted_decode_steps = self
            .admitted_decode_steps
            .checked_add(additional_steps)
            .ok_or_else(|| "qwen35_q4_session_decode_authority_overflow".to_string())?;
        self.continuation_count = self.continuation_count.saturating_add(1);
        let started = Instant::now();
        self.execute_decode_lease_with_mode_interruptible(
            started,
            additional_steps,
            false,
            &|| false,
        )?;
        self.decode_wall_us = self.decode_wall_us.saturating_add(elapsed_us(started));
        Ok(())
    }

    pub fn generated_token_ids(&self) -> &[u32] {
        &self.generated_token_ids
    }

    pub fn body(&self) -> &Qwen35Q4TokenBodyRuntime {
        &self.body
    }

    pub fn finish(self) -> Qwen35Q4SessionExecution {
        let warden = self
            .completion_state
            .as_json(&self.completion_contract, self.generated_token_ids.len());
        let receipt = self.receipt_with_warden(&warden);
        Qwen35Q4SessionExecution {
            prompt_body: self.prompt_body,
            decode_body: self.decode_body,
            output_head: self.output_head,
            token_trace: self.token_trace,
            generated_token_ids: self.generated_token_ids,
            warden,
            receipt,
        }
    }

    pub fn finish_reusable(
        mut self,
    ) -> Result<(Qwen35Q4SessionExecution, Qwen35Q4NativeOwner, Value), String> {
        let warden = self
            .completion_state
            .as_json(&self.completion_contract, self.generated_token_ids.len());
        let receipt = self.receipt_with_warden(&warden);
        let rearm = self.body.rearm_for_new_session(&mut self.token_io)?;
        let owner = Qwen35Q4NativeOwner::from_rearmed_parts(
            self.body,
            self.token_io,
            self.owner_activation_receipt,
            self.owner_source_receipt,
            self.prompt_prefill_mode,
        );
        Ok((
            Qwen35Q4SessionExecution {
                prompt_body: self.prompt_body,
                decode_body: self.decode_body,
                output_head: self.output_head,
                token_trace: self.token_trace,
                generated_token_ids: self.generated_token_ids,
                warden,
                receipt,
            },
            owner,
            rearm,
        ))
    }

    pub fn snapshot_conversation_turn(&self) -> Qwen35Q4SessionExecution {
        let warden = self
            .completion_state
            .as_json(&self.completion_contract, self.generated_token_ids.len());
        Qwen35Q4SessionExecution {
            prompt_body: self.prompt_body.clone(),
            decode_body: self.decode_body.clone(),
            output_head: self.output_head.clone(),
            token_trace: self.token_trace.clone(),
            generated_token_ids: self.generated_token_ids.clone(),
            warden: warden.clone(),
            receipt: self.receipt_with_warden(&warden),
        }
    }

    pub fn receipt(&self) -> Value {
        let warden = self
            .completion_state
            .as_json(&self.completion_contract, self.generated_token_ids.len());
        self.receipt_with_warden(&warden)
    }

    fn execute_decode_lease_with_mode_interruptible<F>(
        &mut self,
        started: Instant,
        requested_steps: usize,
        exact_cached_f32: bool,
        should_cancel: &F,
    ) -> Result<(), String>
    where
        F: Fn() -> bool,
    {
        self.execute_decode_lease_with_pending_interruptible(
            started,
            requested_steps,
            exact_cached_f32,
            None,
            &[],
            should_cancel,
        )
        .map(|_| ())
    }

    fn execute_decode_lease_with_pending(
        &mut self,
        started: Instant,
        requested_steps: usize,
        exact_cached_f32: bool,
        pending: Option<(Q4TokenSelection, Q4TokenIoExecutionReceipt)>,
        lease_prefix: &[usize],
    ) -> Result<Option<(Q4TokenSelection, Q4TokenIoExecutionReceipt)>, String> {
        self.execute_decode_lease_with_pending_interruptible(
            started,
            requested_steps,
            exact_cached_f32,
            pending,
            lease_prefix,
            &|| false,
        )
    }

    fn execute_decode_lease_with_pending_interruptible<F>(
        &mut self,
        started: Instant,
        requested_steps: usize,
        exact_cached_f32: bool,
        mut pending: Option<(Q4TokenSelection, Q4TokenIoExecutionReceipt)>,
        lease_prefix: &[usize],
        should_cancel: &F,
    ) -> Result<Option<(Q4TokenSelection, Q4TokenIoExecutionReceipt)>, String>
    where
        F: Fn() -> bool,
    {
        if should_cancel() {
            return Err("qwen35_q4_session_cancelled".into());
        }
        if requested_steps == 0 {
            self.completion_state
                .finalize_budget(&self.completion_contract);
            return Ok(pending);
        }
        let mut lease_tokens =
            Vec::with_capacity(lease_prefix.len().saturating_add(requested_steps));
        lease_tokens.extend_from_slice(lease_prefix);
        let progress_every = action_progress_every();
        for step_index in 0..requested_steps {
            if should_cancel() {
                return Err("qwen35_q4_session_cancelled".into());
            }
            let output_head_started = Instant::now();
            let mut reused_pending = false;
            let (selection, output) = if step_index == 0 {
                match pending.take() {
                    Some(value) => {
                        reused_pending = true;
                        value
                    }
                    None => {
                        let output = self
                            .token_io
                            .execute_output_head(self.body.final_hidden_device_address())?;
                        let selection = self.token_io.materialize_selection()?;
                        (selection, output)
                    }
                }
            } else {
                let output = self
                    .token_io
                    .execute_output_head(self.body.final_hidden_device_address())?;
                let selection = self.token_io.materialize_selection()?;
                (selection, output)
            };
            let token_id = validate_selection(&selection)?;
            if !reused_pending {
                self.output_head_wall_us = self
                    .output_head_wall_us
                    .saturating_add(elapsed_us(output_head_started));
            }
            self.output_head.push(output);
            self.token_trace.push(Qwen35Q4TokenTrace {
                token_ordinal: self.generated_token_ids.len(),
                token_id,
                topk_ids: selection.indices.clone(),
                topk_values: selection.values.clone(),
                nonfinite_count: selection.nonfinite_count,
            });
            self.generated_token_ids.push(token_id);
            lease_tokens.push(token_id as usize);
            let completed = self
                .completion_state
                .observe(&self.completion_contract, &lease_tokens);
            if completed || self.generated_token_ids.len() % progress_every == 0 {
                self.text_progress.publish(&self.generated_token_ids);
                emit_action_model_progress(
                    "decode_progress",
                    json!({
                        "decode_tokens": self.generated_token_ids.len(),
                        "elapsed_ms": decode_progress_ms(self.decode_wall_us, started),
                        "active_rows": usize::from(!completed),
                        "completed_rows": usize::from(completed),
                        "total_rows": 1,
                    }),
                );
            }
            if completed {
                return Ok(None);
            }

            if !should_advance_body_after_selection(
                step_index,
                requested_steps,
                self.completion_contract.continuation_enabled,
            ) {
                continue;
            }

            // Keep live state ready only while this lease has another step or
            // the authority contract permits a later same-session renewal.
            // Stop/repetition paths return above and never spend a body pass.
            let decode_body_started = Instant::now();
            self.token_io
                .publish_token(token_id, self.body.initial_hidden_device_address())?;
            let cache_rows_before = self
                .body
                .cache_rows()
                .ok_or_else(|| "qwen35_q4_session_cache_rows_missing_after_prompt".to_string())?;
            let body = if let Some(rope_delta) = self.multimodal_rope_delta {
                let plan_fingerprint = self
                    .multimodal_plan_fingerprint_sha256
                    .ok_or_else(|| "qwen36_q4_multimodal_plan_fingerprint_missing".to_string())?;
                let (logical_position, cosine, sine) =
                    qwen36_multimodal_decode_rotary(cache_rows_before, rope_delta)
                        .map_err(|error| error.to_string())?;
                self.body.execute_multimodal_cached_token(
                    cache_rows_before,
                    logical_position,
                    &cosine,
                    &sine,
                    plan_fingerprint,
                    self.decode_diagnostic_flags,
                    exact_cached_f32,
                )?
            } else if exact_cached_f32 {
                self.body.execute_exact_cached_token(cache_rows_before)?
            } else {
                self.body
                    .execute_token(cache_rows_before, self.decode_diagnostic_flags)?
            };
            self.decode_body_wall_us = self
                .decode_body_wall_us
                .saturating_add(elapsed_us(decode_body_started));
            self.decode_body.push(body);
        }
        self.completion_state
            .finalize_budget(&self.completion_contract);
        emit_action_model_progress(
            "decode_progress",
            json!({
                "decode_tokens": self.generated_token_ids.len(),
                "elapsed_ms": decode_progress_ms(self.decode_wall_us, started),
                "active_rows": 0,
                "completed_rows": 1,
                "total_rows": 1,
            }),
        );
        self.text_progress.publish(&self.generated_token_ids);
        Ok(None)
    }

    fn receipt_with_warden(&self, warden: &Value) -> Value {
        let prompt_body_elapsed_us = self.prompt_body.iter().fold(0u64, |total, receipt| {
            total.saturating_add(receipt.elapsed_us)
        });
        let prompt_body_kernel_launches = self.prompt_body.iter().fold(0u64, |total, receipt| {
            total.saturating_add(receipt.kernel_launch_count)
        });
        let prompt_body_component_entries = self.prompt_body.iter().fold(0u64, |total, receipt| {
            total.saturating_add(receipt.component_entry_count)
        });
        let prompt_body_host_stage_returns_avoided =
            self.prompt_body.iter().fold(0u64, |total, receipt| {
                total.saturating_add(receipt.host_stage_returns_avoided)
            });
        let prompt_body_static_plan_reuses =
            self.prompt_body.iter().fold(0u64, |total, receipt| {
                total.saturating_add(receipt.static_plan_reuses)
            });
        let prompt_body_chunks = self
            .prompt_body
            .iter()
            .enumerate()
            .map(|(ordinal, receipt)| {
                json!({
                    "ordinal": ordinal,
                    "cache_rows_before": receipt.cache_rows_before,
                    "cache_rows_after": receipt.cache_rows_after,
                    "rows": receipt.cache_rows_after.saturating_sub(receipt.cache_rows_before),
                    "elapsed_us": receipt.elapsed_us,
                    "kernel_launch_count": receipt.kernel_launch_count,
                    "component_entry_count": receipt.component_entry_count,
                    "host_stage_returns_avoided": receipt.host_stage_returns_avoided,
                    "static_plan_reuses": receipt.static_plan_reuses,
                })
            })
            .collect::<Vec<_>>();
        let decode_body_summary = summarize_decode_body(&self.decode_body);
        let output_head_summary =
            summarize_output_head(&self.output_head, self.output_head_wall_us);
        let attributed_decode_wall_us = self
            .decode_body_wall_us
            .saturating_add(self.output_head_wall_us);
        let attributed_prompt_wall_us = self
            .prompt_dispatch_wall_us
            .saturating_add(self.prompt_final_drain_wall_us);
        let multimodal_decode_positions = self.multimodal_rope_delta.map(|rope_delta| {
            self.decode_body
                .iter()
                .map(|receipt| {
                    let logical_position = i64::try_from(receipt.cache_rows_before)
                        .ok()
                        .and_then(|physical| physical.checked_add(rope_delta));
                    json!({
                        "physical_cache_row": receipt.cache_rows_before,
                        "logical_position": logical_position,
                    })
                })
                .collect::<Vec<_>>()
        });
        let mut receipt = json!({
            "schema_version": "lokai.qwen35.q4_native_session.v1",
            "owner": "lokai_model_qwen36::q4_session_runtime",
            "prompt_tokens": self.prompt_token_ids.len(),
            "generated_tokens": self.generated_token_ids.len(),
            "admitted_decode_steps": self.admitted_decode_steps,
            "continuation_count": self.continuation_count,
            "conversation_turn": self.conversation_turn,
            "context_rows_before_turn": self.context_rows_before_turn,
            "context_rows_after_turn": self.body.cache_rows(),
            "carried_terminal_token_id": self.carried_terminal_token_id,
            "carried_terminal_token_advanced": self.carried_terminal_token_advanced,
            "cache_rows": self.body.cache_rows(),
            "prompt_body_executions": self.prompt_body.len(),
            "prompt_prefill_chunk_rows": if self.prompt_prefill_mode == Qwen35Q4PromptPrefillMode::BlockMajorExact {
                qwen35_q4_prompt_chunk_rows().ok()
            } else {
                None
            },
            "prompt_prefill_chunk_count": if self.prompt_prefill_mode == Qwen35Q4PromptPrefillMode::BlockMajorExact {
                Some(self.prompt_body.len())
            } else {
                None
            },
            "prompt_prefill_chunked": self.prompt_prefill_mode == Qwen35Q4PromptPrefillMode::BlockMajorExact
                && self.prompt_body.len() > 1,
            "prompt_body_summary": {
                "elapsed_us": prompt_body_elapsed_us,
                "kernel_launch_count": prompt_body_kernel_launches,
                "component_entry_count": prompt_body_component_entries,
                "host_stage_returns_avoided": prompt_body_host_stage_returns_avoided,
                "static_plan_reuses": prompt_body_static_plan_reuses,
                "chunks": prompt_body_chunks,
            },
            "decode_body_executions": self.decode_body.len(),
            "decode_body_summary": decode_body_summary,
            "decode_device_profile_requested": self.decode_diagnostic_flags
                == Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE,
            "output_head_executions": self.output_head.len(),
            "output_head_summary": output_head_summary,
            "prompt_wall_us": self.prompt_wall_us,
            "prompt_wall_attribution": {
                "dispatch_us": self.prompt_dispatch_wall_us,
                "component_receipt_us": prompt_body_elapsed_us,
                "dispatch_minus_component_receipt_us": self.prompt_dispatch_wall_us.saturating_sub(prompt_body_elapsed_us),
                "final_device_drain_us": self.prompt_final_drain_wall_us,
                "unattributed_us": self.prompt_wall_us.saturating_sub(attributed_prompt_wall_us),
                "body_dispatch": self.body.prompt_dispatch_attribution(),
            },
            "prompt_prefill_mode": self.prompt_prefill_mode.as_str(),
            "prompt_prefill_engine_scope": "current_turn",
            "multimodal_prompt": self.multimodal_rope_delta.is_some(),
            "multimodal_rope_delta": self.multimodal_rope_delta,
            "multimodal_plan_fingerprint_sha256": self.multimodal_plan_fingerprint_sha256
                .map(|fingerprint| fingerprint.iter().map(|byte| format!("{byte:02x}")).collect::<String>()),
            "multimodal_decode_positions": multimodal_decode_positions,
            "multimodal_cached_continuation_qualified": self.multimodal_rope_delta.is_some()
                && self.multimodal_plan_fingerprint_sha256.is_some()
                && self.body.supports_multimodal_cached_token(),
            "prompt_boundary_mtp": self.prompt_boundary_mtp,
            "decode_wall_us": self.decode_wall_us,
            "decode_wall_attribution": {
                "body_and_embedding_us": self.decode_body_wall_us,
                "selection_sync_boundary_us": self.output_head_wall_us,
                "selection_sync_includes_prior_queued_device_work": true,
                // Compatibility alias. This is a host synchronization boundary,
                // not isolated output-head device time.
                "output_head_and_selection_us": self.output_head_wall_us,
                "unattributed_us": self.decode_wall_us.saturating_sub(attributed_decode_wall_us),
            },
            "full_vocabulary": true,
            "greedy_selection": true,
            "completion_contract": self.completion_contract.as_json(self.admitted_decode_steps),
            "warden": warden,
            "body": self.body.receipt(),
            "token_io": self.token_io.receipt(),
            "python_used": false,
            "torch_used": false,
            "monolith_callback": false,
        });
        if let Some(object) = receipt.as_object_mut() {
            object.insert(
                "ngram_speculative_decode".into(),
                self.ngram_speculative_decode.clone().unwrap_or(Value::Null),
            );
            object.insert(
                "prompt_prefill_engine".into(),
                self.prompt_prefill_engine_receipt
                    .clone()
                    .unwrap_or(Value::Null),
            );
        }
        receipt
    }
}

fn summarize_decode_body(receipts: &[Q4TokenBodyExecutionReceipt]) -> Value {
    let elapsed_us = receipts.iter().fold(0u64, |total, receipt| {
        total.saturating_add(receipt.elapsed_us)
    });
    let linear_elapsed_us = receipts.iter().fold(0u64, |total, receipt| {
        total.saturating_add(receipt.linear_elapsed_us)
    });
    let full_elapsed_us = receipts.iter().fold(0u64, |total, receipt| {
        total.saturating_add(receipt.full_elapsed_us)
    });
    let attention_norm_elapsed_us = receipts.iter().fold(0u64, |total, receipt| {
        total.saturating_add(receipt.attention_norm_elapsed_us)
    });
    let device_body_ns = receipts.iter().fold(0u64, |total, receipt| {
        total.saturating_add(receipt.device_body_ns)
    });
    let device_linear_block_ns = receipts.iter().fold(0u64, |total, receipt| {
        total.saturating_add(receipt.device_linear_block_ns)
    });
    let device_full_block_ns = receipts.iter().fold(0u64, |total, receipt| {
        total.saturating_add(receipt.device_full_block_ns)
    });
    let device_attention_norm_ns = receipts.iter().fold(0u64, |total, receipt| {
        total.saturating_add(receipt.device_attention_norm_ns)
    });
    let chunks = receipts
        .chunks(64)
        .map(|chunk| {
            let chunk_elapsed_us = chunk.iter().fold(0u64, |total, receipt| {
                total.saturating_add(receipt.elapsed_us)
            });
            let chunk_device_body_ns = chunk.iter().fold(0u64, |total, receipt| {
                total.saturating_add(receipt.device_body_ns)
            });
            json!({
                "cache_rows_before_first": chunk.first().map(|receipt| receipt.cache_rows_before),
                "cache_rows_after_last": chunk.last().map(|receipt| receipt.cache_rows_after),
                "executions": chunk.len(),
                "elapsed_us": chunk_elapsed_us,
                "mean_elapsed_us": if chunk.is_empty() { 0 } else { chunk_elapsed_us / chunk.len() as u64 },
                "device_body_ns": chunk_device_body_ns,
                "mean_device_body_ns": if chunk.is_empty() { 0 } else { chunk_device_body_ns / chunk.len() as u64 },
            })
        })
        .collect::<Vec<_>>();
    json!({
        "executions": receipts.len(),
        "elapsed_us": elapsed_us,
        "linear_elapsed_us": linear_elapsed_us,
        "full_elapsed_us": full_elapsed_us,
        "attention_norm_elapsed_us": attention_norm_elapsed_us,
        "device_body_ns": device_body_ns,
        "device_linear_block_ns": device_linear_block_ns,
        "device_full_block_ns": device_full_block_ns,
        "device_attention_norm_ns": device_attention_norm_ns,
        "kernel_launch_count": receipts.iter().fold(0u64, |total, receipt| total.saturating_add(receipt.kernel_launch_count)),
        "component_entry_count": receipts.iter().fold(0u64, |total, receipt| total.saturating_add(receipt.component_entry_count)),
        "host_stage_returns_avoided": receipts.iter().fold(0u64, |total, receipt| total.saturating_add(receipt.host_stage_returns_avoided)),
        "static_plan_reuses": receipts.iter().fold(0u64, |total, receipt| total.saturating_add(receipt.static_plan_reuses)),
        "chunks": chunks,
    })
}

fn summarize_output_head(receipts: &[Q4TokenIoExecutionReceipt], wall_us: u64) -> Value {
    json!({
        "executions": receipts.len(),
        "selection_sync_boundary_us": wall_us,
        "host_wall_includes_prior_stream_drain": true,
        // Compatibility alias retained for existing receipt consumers.
        "wall_us": wall_us,
        "projection_submission_us": receipts.iter().fold(0u64, |total, receipt| total.saturating_add(receipt.projection.elapsed_us)),
        "projection_launch_count": receipts.iter().fold(0u64, |total, receipt| total.saturating_add(u64::from(receipt.projection.launch_count))),
        "topk_stage_launch_count": receipts.iter().fold(0u64, |total, receipt| total.saturating_add(receipt.topk_stages.len() as u64)),
    })
}

fn validate_session_contract(
    contract: &Qwen35AdaptiveCompletionContract,
    admitted_decode_steps: usize,
) -> Result<(), String> {
    if admitted_decode_steps == 0 {
        return Err("qwen35_q4_session_decode_authority_empty".into());
    }
    if contract.min_decode_steps == 0 || contract.min_decode_steps > admitted_decode_steps {
        return Err(format!(
            "qwen35_q4_session_min_steps:{}>{admitted_decode_steps}",
            contract.min_decode_steps
        ));
    }
    if contract.initial_decode_steps == 0 || contract.initial_decode_steps > admitted_decode_steps {
        return Err(format!(
            "qwen35_q4_session_initial_steps:{}>{admitted_decode_steps}",
            contract.initial_decode_steps
        ));
    }
    if contract.enabled && contract.stop_token_ids.is_empty() {
        return Err("qwen35_q4_session_stop_tokens_empty".into());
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
        return Err("qwen35_q4_semantic_interruption_not_admitted".into());
    }
    let stop_token_id = u32::try_from(contract.stop_token_ids[0])
        .map_err(|_| "qwen35_q4_semantic_stop_token_overflow".to_string())?;
    if stop_token_id == pending_token_id {
        return Err("qwen35_q4_semantic_pending_token_already_terminal".into());
    }
    Ok(SemanticInterruptionSealAuthority {
        stop_token_id,
        prior_termination: prior_termination.to_owned(),
        prior_warden_decision: prior_warden_decision.to_owned(),
    })
}

fn qwen35_q4_prompt_chunk_rows() -> Result<usize, String> {
    let raw = std::env::var_os("LOKAI_ENGINE_CUDA_Q4_PROMPT_BODY_CHUNK_ROWS")
        .map(|value| {
            value
                .into_string()
                .map_err(|_| "qwen35_q4_prompt_chunk_rows_non_utf8".to_string())
        })
        .transpose()?;
    parse_qwen35_q4_prompt_chunk_rows(raw.as_deref())
}

fn parse_qwen35_q4_prompt_chunk_rows(raw: Option<&str>) -> Result<usize, String> {
    let raw = raw.unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT);
    }
    let rows = trimmed
        .parse::<usize>()
        .map_err(|_| format!("qwen35_q4_prompt_chunk_rows_invalid:{raw}"))?;
    if !(1..=QWEN35_Q4_PROMPT_CHUNK_ROWS_MAX).contains(&rows) {
        return Err(format!(
            "qwen35_q4_prompt_chunk_rows_out_of_range:{rows}:max={QWEN35_Q4_PROMPT_CHUNK_ROWS_MAX}"
        ));
    }
    Ok(rows)
}

fn qwen35_q4_prompt_wide_provider_validation_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_WIDE_PROVIDER_VALIDATION")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

fn next_block_major_prompt_chunk_rows(remaining: usize, chunk_rows: usize) -> usize {
    remaining.min(chunk_rows)
}

fn validate_selection(selection: &Q4TokenSelection) -> Result<u32, String> {
    if selection.nonfinite_count != 0 {
        return Err(format!(
            "qwen35_q4_session_nonfinite_logits:{}",
            selection.nonfinite_count
        ));
    }
    if selection.indices.is_empty()
        || selection.values.len() != selection.indices.len()
        || selection.values.iter().any(|value| !value.is_finite())
    {
        return Err("qwen35_q4_session_selection_invalid".into());
    }
    Ok(selection.indices[0])
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MtpChunkAcceptance {
    verify_target_token_ids: Vec<u32>,
    accepted_draft_count: usize,
    accepted_prefix_len: usize,
    first_rejected_draft_index: Option<usize>,
}

fn derive_mtp_chunk_acceptance(
    draft_token_ids: &[u32],
    target_selections: &[Q4TokenSelection],
) -> Result<MtpChunkAcceptance, String> {
    if draft_token_ids.is_empty() {
        return Err("qwen35_q4_mtp_chunk_drafts_empty".into());
    }
    let expected_rows = draft_token_ids.len().saturating_add(1);
    if target_selections.len() != expected_rows {
        return Err(format!(
            "qwen35_q4_mtp_chunk_target_rows:{}!={expected_rows}",
            target_selections.len()
        ));
    }
    let verify_target_token_ids = target_selections[..draft_token_ids.len()]
        .iter()
        .map(validate_selection)
        .collect::<Result<Vec<_>, _>>()?;
    validate_selection(&target_selections[draft_token_ids.len()])?;
    let accepted_draft_count = verify_target_token_ids
        .iter()
        .zip(draft_token_ids)
        .take_while(|(target, draft)| target == draft)
        .count();
    let first_rejected_draft_index =
        (accepted_draft_count < draft_token_ids.len()).then_some(accepted_draft_count);
    Ok(MtpChunkAcceptance {
        verify_target_token_ids,
        accepted_draft_count,
        accepted_prefix_len: accepted_draft_count.saturating_add(1),
        first_rejected_draft_index,
    })
}

fn pending_token_requires_body_advance(
    generation_start_rows: u64,
    cache_rows: u64,
    generated_tokens: usize,
) -> Result<bool, String> {
    let expected_rows = u64::try_from(generated_tokens)
        .ok()
        .filter(|count| *count > 0)
        .and_then(|count| generation_start_rows.checked_add(count))
        .ok_or_else(|| "qwen35_q4_pending_token_accounting_overflow_or_empty".to_string())?;
    if cache_rows == expected_rows {
        Ok(false)
    } else if cache_rows == expected_rows - 1 {
        Ok(true)
    } else {
        Err(format!(
            "qwen35_q4_pending_token_cache_rows_mismatch:actual={cache_rows}:consumed={expected_rows}"
        ))
    }
}

fn should_advance_body_after_selection(
    step_index: usize,
    requested_steps: usize,
    continuation_enabled: bool,
) -> bool {
    step_index.saturating_add(1) < requested_steps || continuation_enabled
}

// Renewals share the call's clock; later calls add only previously completed compute.
fn decode_progress_ms(previous_us: u64, started: Instant) -> f64 {
    previous_us.saturating_add(elapsed_us(started)) as f64 / 1000.0
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn progress_accumulates_active_decode_time_on_continuation() {
        let started = Instant::now() - std::time::Duration::from_millis(300);
        assert!(decode_progress_ms(200_000, started) >= 500.0);
        assert!(decode_progress_ms(u64::MAX, started).is_finite());
    }
    #[test]
    fn pending_token_is_not_replayed_after_renewable_decode() {
        assert_eq!(pending_token_requires_body_advance(60, 124, 64), Ok(false));
        assert_eq!(
            pending_token_requires_body_advance(23_232, 27_328, 4096),
            Ok(false)
        );
        assert_eq!(pending_token_requires_body_advance(124, 188, 64), Ok(false));
    }

    #[test]
    fn terminal_or_nonrenewable_pending_token_is_consumed_once() {
        assert_eq!(pending_token_requires_body_advance(60, 123, 64), Ok(true));
        assert_eq!(pending_token_requires_body_advance(124, 124, 1), Ok(true));
    }

    #[test]
    fn pending_token_accounting_rejects_missing_extra_and_overflow_rows() {
        for (start, cache, count) in [(60, 122, 64), (60, 125, 64), (60, 60, 0), (u64::MAX, 0, 1)] {
            assert!(pending_token_requires_body_advance(start, cache, count).is_err());
        }
    }

    fn contract() -> Qwen35AdaptiveCompletionContract {
        Qwen35AdaptiveCompletionContract::from_json(
            r#"{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":1,"initial_decode_steps":2,"continuation_enabled":true,"stop_token_ids":[9]}"#,
            8,
            32,
        )
        .unwrap()
    }

    #[test]
    fn decode_authority_is_a_validated_renewable_lease() {
        assert!(validate_session_contract(&contract(), 8).is_ok());
        assert!(validate_session_contract(&contract(), 1).is_err());
        assert!(validate_session_contract(&contract(), 0).is_err());
    }

    #[test]
    fn semantic_interruption_requires_exact_repetition_warden_boundary() {
        let warden = json!({
            "schema_version": "lokai.qwen35_native_warden.v1",
            "decision": "early_stop_needs_semantic_review",
            "terminated_by": "recurrent_span_repeat",
            "completion_accepted": false,
            "invalid_completion_control_token": false,
            "bounded_continuation_eligible": false,
        });
        let authority = semantic_interruption_seal_authority(&contract(), &warden, 7).unwrap();
        assert_eq!(authority.stop_token_id, 9);
        assert_eq!(authority.prior_termination, "recurrent_span_repeat");

        let mut budget = warden.clone();
        budget["decision"] = json!("budget_exhausted_review");
        budget["terminated_by"] = json!("max_decode_steps");
        budget["bounded_continuation_eligible"] = json!(true);
        assert!(semantic_interruption_seal_authority(&contract(), &budget, 7).is_err());
        assert!(semantic_interruption_seal_authority(&contract(), &warden, 9).is_err());
    }

    #[test]
    fn block_major_prompt_chunking_covers_the_admitted_context_without_a_tail_gap() {
        let chunk_rows = |tokens: usize, limit: usize| {
            let mut remaining = tokens;
            let mut chunks = Vec::new();
            while remaining != 0 {
                let rows = next_block_major_prompt_chunk_rows(remaining, limit);
                chunks.push(rows);
                remaining -= rows;
            }
            chunks
        };

        let within_limit = QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT.saturating_sub(17);
        let chunks = chunk_rows(within_limit, QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT);
        assert_eq!(chunks, vec![within_limit]);
        assert_eq!(chunks.iter().sum::<usize>(), within_limit);

        assert_eq!(
            chunk_rows(
                QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT + 1,
                QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT,
            ),
            vec![QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT, 1]
        );
        assert_eq!(chunk_rows(7_647, 4_096), vec![4_096, 3_551]);
        assert_eq!(chunk_rows(7_647, 6_144), vec![6_144, 1_503]);
        assert_eq!(chunk_rows(7_647, 8_192), vec![7_647]);
        assert_eq!(
            chunk_rows(384, QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT),
            vec![256, 128]
        );
        assert_eq!(
            chunk_rows(513, QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT),
            vec![256, 256, 1]
        );
        assert_eq!(chunk_rows(513, 1_024), vec![513]);
        assert_eq!(chunk_rows(1, QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT), vec![1]);
    }

    #[test]
    fn blank_prompt_chunk_override_defers_to_the_runtime_default() {
        assert_eq!(
            parse_qwen35_q4_prompt_chunk_rows(None).unwrap(),
            QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT
        );
        assert_eq!(
            parse_qwen35_q4_prompt_chunk_rows(Some("")).unwrap(),
            QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT
        );
        assert_eq!(
            parse_qwen35_q4_prompt_chunk_rows(Some("  ")).unwrap(),
            QWEN35_Q4_PROMPT_CHUNK_ROWS_DEFAULT
        );
        assert_eq!(parse_qwen35_q4_prompt_chunk_rows(Some("194")).unwrap(), 194);
        assert!(parse_qwen35_q4_prompt_chunk_rows(Some("fast")).is_err());
        assert!(parse_qwen35_q4_prompt_chunk_rows(Some("0")).is_err());
    }

    #[test]
    fn selection_fails_closed_on_nonfinite_or_incomplete_topk() {
        assert_eq!(
            validate_selection(&Q4TokenSelection {
                values: vec![3.0, 2.0],
                indices: vec![7, 4],
                nonfinite_count: 0,
            })
            .unwrap(),
            7
        );
        assert!(validate_selection(&Q4TokenSelection {
            values: vec![3.0],
            indices: vec![7],
            nonfinite_count: 1,
        })
        .is_err());
        assert!(validate_selection(&Q4TokenSelection {
            values: vec![3.0],
            indices: vec![],
            nonfinite_count: 0,
        })
        .is_err());
    }

    fn selection(token_id: u32) -> Q4TokenSelection {
        Q4TokenSelection {
            values: vec![3.0],
            indices: vec![token_id],
            nonfinite_count: 0,
        }
    }

    #[test]
    fn mtp_chunk_accepts_only_the_longest_exact_greedy_prefix() {
        let all = derive_mtp_chunk_acceptance(
            &[11, 12, 13],
            &[selection(11), selection(12), selection(13), selection(99)],
        )
        .unwrap();
        assert_eq!(all.accepted_draft_count, 3);
        assert_eq!(all.accepted_prefix_len, 4);
        assert_eq!(all.first_rejected_draft_index, None);

        let partial = derive_mtp_chunk_acceptance(
            &[11, 12, 13],
            &[selection(11), selection(77), selection(13), selection(99)],
        )
        .unwrap();
        assert_eq!(partial.verify_target_token_ids, vec![11, 77, 13]);
        assert_eq!(partial.accepted_draft_count, 1);
        assert_eq!(partial.accepted_prefix_len, 2);
        assert_eq!(partial.first_rejected_draft_index, Some(1));
    }

    #[test]
    fn mtp_chunk_acceptance_fails_closed_on_shape_or_invalid_rows() {
        assert!(derive_mtp_chunk_acceptance(&[], &[selection(1)]).is_err());
        assert!(derive_mtp_chunk_acceptance(&[1], &[selection(1)]).is_err());
        assert!(derive_mtp_chunk_acceptance(
            &[1],
            &[
                selection(1),
                Q4TokenSelection {
                    values: vec![f32::NAN],
                    indices: vec![2],
                    nonfinite_count: 1,
                },
            ],
        )
        .is_err());
    }

    #[test]
    fn fixed_lease_does_not_advance_body_after_its_final_selection() {
        assert!(should_advance_body_after_selection(0, 2, false));
        assert!(!should_advance_body_after_selection(1, 2, false));
        assert!(!should_advance_body_after_selection(0, 1, false));
    }

    #[test]
    fn renewable_lease_keeps_live_state_ready_after_its_final_selection() {
        assert!(should_advance_body_after_selection(0, 1, true));
        assert!(should_advance_body_after_selection(1, 2, true));
    }
}
