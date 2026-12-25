//! Public model-neutral prompt-wide prefill scheduling.
//!
//! Decode and prefill share model semantics and state, but not execution
//! geometry. This module owns the prompt-wide lifecycle. Backend/model
//! providers retain tensor layouts, kernels, source materialization, and the
//! exact state handoff to decode.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::time::Instant;

#[cfg(feature = "action-progress")]
pub mod action_progress;
pub mod adaptive_completion;
mod literal_repetition;
pub use literal_repetition::LiteralRepetitionWindow;
pub mod workspace;

/// The prompt's last logits predict the first output without another KV row.
/// Adaptive maxima are allowances, not reservations that must fit in full.
pub fn context_bounded_generation_steps(
    cached_rows: usize, input_rows: usize, capacity_rows: usize,
    authorized_steps: usize, adaptive: bool,
) -> Result<usize, String> {
    let prefix = cached_rows.checked_add(input_rows)
        .ok_or_else(|| "generation_context_rows_overflow".to_string())?;
    let remaining = capacity_rows.checked_sub(prefix)
        .ok_or_else(|| format!("generation_input_exceeds_context:rows={prefix}:capacity={capacity_rows}"))?;
    let available = remaining.saturating_add(1);
    if authorized_steps == 0 || (!adaptive && authorized_steps > available) {
        return Err(format!("generation_steps_exceed_context:authorized={authorized_steps}:available={available}"));
    }
    Ok(authorized_steps.min(available))
}

pub const PREFILL_EXECUTION_PLAN_SCHEMA_V1: &str = "lokai.prefill.execution_plan.v1";
pub const PREFILL_EXECUTION_RECEIPT_SCHEMA_V1: &str = "lokai.prefill.execution_receipt.v1";
pub const PREFILL_EXECUTION_ORDER_BLOCK_MAJOR_TILES: &str =
    "block_major_prompt_tiles_across_sequences";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillSequence {
    pub sequence_id: u64,
    pub cache_rows_before: u64,
    pub prompt_rows: u64,
}

impl PrefillSequence {
    pub fn cache_rows_after(&self) -> Result<u64, PrefillExecutionError> {
        self.cache_rows_before
            .checked_add(self.prompt_rows)
            .ok_or_else(|| {
                PrefillExecutionError::InvalidPlan(format!(
                    "sequence_cache_rows_overflow:{}",
                    self.sequence_id
                ))
            })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillExecutionPlan {
    pub schema_version: String,
    pub block_count: u32,
    pub tile_rows: u32,
    pub maximum_context_rows: u64,
    pub sequences: Vec<PrefillSequence>,
}

impl PrefillExecutionPlan {
    pub fn new(
        block_count: u32,
        tile_rows: u32,
        maximum_context_rows: u64,
        sequences: Vec<PrefillSequence>,
    ) -> Result<Self, PrefillExecutionError> {
        let plan = Self {
            schema_version: PREFILL_EXECUTION_PLAN_SCHEMA_V1.to_string(),
            block_count,
            tile_rows,
            maximum_context_rows,
            sequences,
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<(), PrefillExecutionError> {
        if self.schema_version != PREFILL_EXECUTION_PLAN_SCHEMA_V1 {
            return Err(PrefillExecutionError::InvalidPlan(
                "prefill_plan_schema_mismatch".into(),
            ));
        }
        if self.block_count == 0 {
            return Err(PrefillExecutionError::InvalidPlan(
                "prefill_block_count_zero".into(),
            ));
        }
        if self.tile_rows == 0 {
            return Err(PrefillExecutionError::InvalidPlan(
                "prefill_tile_rows_zero".into(),
            ));
        }
        if self.maximum_context_rows == 0 {
            return Err(PrefillExecutionError::InvalidPlan(
                "prefill_maximum_context_rows_zero".into(),
            ));
        }
        if self.sequences.is_empty() {
            return Err(PrefillExecutionError::InvalidPlan(
                "prefill_sequences_empty".into(),
            ));
        }
        if self.sequences.len() > u32::MAX as usize {
            return Err(PrefillExecutionError::InvalidPlan(
                "prefill_sequence_count_exceeds_u32".into(),
            ));
        }

        let mut sequence_ids = BTreeSet::new();
        for sequence in &self.sequences {
            if !sequence_ids.insert(sequence.sequence_id) {
                return Err(PrefillExecutionError::InvalidPlan(format!(
                    "prefill_sequence_id_duplicate:{}",
                    sequence.sequence_id
                )));
            }
            if sequence.prompt_rows == 0 {
                return Err(PrefillExecutionError::InvalidPlan(format!(
                    "prefill_sequence_prompt_rows_zero:{}",
                    sequence.sequence_id
                )));
            }
            let cache_rows_after = sequence.cache_rows_after()?;
            if cache_rows_after > self.maximum_context_rows {
                return Err(PrefillExecutionError::InvalidPlan(format!(
                    "prefill_sequence_context_exceeded:{}:{cache_rows_after}>{}",
                    sequence.sequence_id, self.maximum_context_rows
                )));
            }
        }
        Ok(())
    }

    pub fn total_prompt_rows(&self) -> Result<u64, PrefillExecutionError> {
        self.sequences.iter().try_fold(0u64, |total, sequence| {
            total
                .checked_add(sequence.prompt_rows)
                .ok_or_else(|| PrefillExecutionError::InvalidPlan("prefill_rows_overflow".into()))
        })
    }

    pub fn tiles_per_block(&self) -> Result<u64, PrefillExecutionError> {
        let tile_rows = u64::from(self.tile_rows);
        self.sequences.iter().try_fold(0u64, |total, sequence| {
            let tiles = sequence.prompt_rows.div_ceil(tile_rows);
            total.checked_add(tiles).ok_or_else(|| {
                PrefillExecutionError::InvalidPlan("prefill_tile_count_overflow".into())
            })
        })
    }

    pub fn identity_sha256(&self) -> Result<String, PrefillExecutionError> {
        let canonical = serde_json::to_vec(self).map_err(|error| {
            PrefillExecutionError::InvalidPlan(format!(
                "prefill_plan_canonicalization_failed:{error}"
            ))
        })?;
        Ok(format!("{:x}", Sha256::digest(canonical)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillTile {
    pub sequence_ordinal: u32,
    pub sequence_id: u64,
    pub tile_ordinal: u64,
    pub prompt_row_offset: u64,
    pub prompt_rows: u32,
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillTileReceipt {
    pub rows_completed: u32,
    pub kernel_launch_count: u64,
    pub device_elapsed_ns: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillBlockReceipt {
    pub block_ordinal: u32,
    pub source_stage_count: u32,
    pub source_cache_hit_count: u32,
    pub source_reuse_count: u64,
    pub provider_details: Value,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillProviderReceipt {
    pub provider_id: String,
    pub state_handoff_id: String,
    pub provider_details: Value,
}

pub trait PrefillProvider {
    type BlockLease;

    fn begin_prefill(&mut self, plan: &PrefillExecutionPlan) -> Result<(), String>;

    fn acquire_block(
        &mut self,
        plan: &PrefillExecutionPlan,
        block_ordinal: u32,
    ) -> Result<Self::BlockLease, String>;

    fn execute_tile(
        &mut self,
        plan: &PrefillExecutionPlan,
        block_ordinal: u32,
        lease: &mut Self::BlockLease,
        tile: PrefillTile,
    ) -> Result<PrefillTileReceipt, String>;

    fn release_block(
        &mut self,
        plan: &PrefillExecutionPlan,
        block_ordinal: u32,
        lease: Self::BlockLease,
        completed: bool,
    ) -> Result<PrefillBlockReceipt, String>;

    fn commit_prefill(
        &mut self,
        plan: &PrefillExecutionPlan,
    ) -> Result<PrefillProviderReceipt, String>;

    fn abort_prefill(&mut self, plan: &PrefillExecutionPlan, failure: &PrefillFailure);
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefillEventKind {
    Started,
    BlockStarted,
    TileCompleted,
    BlockCompleted,
    Completed,
    Aborted,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillEvent {
    pub kind: PrefillEventKind,
    pub block_ordinal: Option<u32>,
    pub sequence_id: Option<u64>,
    pub completed_block_rows: u64,
    pub completed_tile_dispatches: u64,
}

pub trait PrefillEventSink {
    fn emit(&mut self, event: PrefillEvent);
}

#[derive(Default)]
pub struct NoopPrefillEventSink;

impl PrefillEventSink for NoopPrefillEventSink {
    fn emit(&mut self, _event: PrefillEvent) {}
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillFailure {
    pub stage: String,
    pub block_ordinal: Option<u32>,
    pub sequence_id: Option<u64>,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefillExecutionError {
    InvalidPlan(String),
    Provider(PrefillFailure),
    InvalidReceipt(String),
}

impl fmt::Display for PrefillExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPlan(detail) => write!(formatter, "invalid prefill plan: {detail}"),
            Self::Provider(failure) => write!(
                formatter,
                "prefill provider failed at {}: {}",
                failure.stage, failure.detail
            ),
            Self::InvalidReceipt(detail) => {
                write!(formatter, "invalid prefill receipt: {detail}")
            }
        }
    }
}

impl Error for PrefillExecutionError {}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillExecutionReceipt {
    pub schema_version: String,
    pub plan_identity_sha256: String,
    pub execution_order: String,
    pub sequence_count: u32,
    pub block_count: u32,
    pub tile_rows: u32,
    pub prompt_rows_per_block: u64,
    pub tile_dispatch_count: u64,
    pub source_acquisition_count: u64,
    pub source_release_count: u64,
    pub source_stage_count: u64,
    pub source_cache_hit_count: u64,
    pub source_reuse_count: u64,
    pub kernel_launch_count: u64,
    pub device_elapsed_ns: u64,
    pub host_elapsed_ns: u64,
    pub block_receipts: Vec<PrefillBlockReceipt>,
    pub provider: PrefillProviderReceipt,
    pub decode_handoff_ready: bool,
}

#[derive(Default)]
pub struct PrefillEngine;

impl PrefillEngine {
    pub fn execute<P: PrefillProvider, S: PrefillEventSink>(
        &self,
        provider: &mut P,
        plan: &PrefillExecutionPlan,
        events: &mut S,
    ) -> Result<PrefillExecutionReceipt, PrefillExecutionError> {
        plan.validate()?;
        let plan_identity_sha256 = plan.identity_sha256()?;
        let prompt_rows_per_block = plan.total_prompt_rows()?;
        let tiles_per_block = plan.tiles_per_block()?;
        let started = Instant::now();
        let mut completed_block_rows = 0u64;
        let mut completed_tile_dispatches = 0u64;
        let mut kernel_launch_count = 0u64;
        let mut device_elapsed_ns = 0u64;
        let mut source_release_count = 0u64;
        let mut block_receipts = Vec::with_capacity(plan.block_count as usize);

        events.emit(PrefillEvent {
            kind: PrefillEventKind::Started,
            block_ordinal: None,
            sequence_id: None,
            completed_block_rows,
            completed_tile_dispatches,
        });

        if let Err(detail) = provider.begin_prefill(plan) {
            return Err(provider_failure(
                provider,
                plan,
                events,
                "begin_prefill",
                None,
                None,
                detail,
                completed_block_rows,
                completed_tile_dispatches,
            ));
        }

        for block_ordinal in 0..plan.block_count {
            events.emit(PrefillEvent {
                kind: PrefillEventKind::BlockStarted,
                block_ordinal: Some(block_ordinal),
                sequence_id: None,
                completed_block_rows,
                completed_tile_dispatches,
            });
            let mut lease = match provider.acquire_block(plan, block_ordinal) {
                Ok(lease) => lease,
                Err(detail) => {
                    return Err(provider_failure(
                        provider,
                        plan,
                        events,
                        "acquire_block",
                        Some(block_ordinal),
                        None,
                        detail,
                        completed_block_rows,
                        completed_tile_dispatches,
                    ));
                }
            };

            for (sequence_ordinal, sequence) in plan.sequences.iter().enumerate() {
                let mut row_offset = 0u64;
                let mut tile_ordinal = 0u64;
                while row_offset < sequence.prompt_rows {
                    let remaining = sequence.prompt_rows - row_offset;
                    let prompt_rows = remaining.min(u64::from(plan.tile_rows)) as u32;
                    let cache_rows_before = sequence
                        .cache_rows_before
                        .checked_add(row_offset)
                        .ok_or_else(|| {
                            PrefillExecutionError::InvalidPlan(
                                "prefill_tile_cache_rows_before_overflow".into(),
                            )
                        })?;
                    let cache_rows_after = cache_rows_before
                        .checked_add(u64::from(prompt_rows))
                        .ok_or_else(|| {
                            PrefillExecutionError::InvalidPlan(
                                "prefill_tile_cache_rows_after_overflow".into(),
                            )
                        })?;
                    let tile = PrefillTile {
                        sequence_ordinal: sequence_ordinal as u32,
                        sequence_id: sequence.sequence_id,
                        tile_ordinal,
                        prompt_row_offset: row_offset,
                        prompt_rows,
                        cache_rows_before,
                        cache_rows_after,
                    };
                    let tile_receipt =
                        match provider.execute_tile(plan, block_ordinal, &mut lease, tile) {
                            Ok(receipt) => receipt,
                            Err(detail) => {
                                let release_detail = provider
                                    .release_block(plan, block_ordinal, lease, false)
                                    .err()
                                    .map(|release| format!(";release_block:{release}"))
                                    .unwrap_or_default();
                                return Err(provider_failure(
                                    provider,
                                    plan,
                                    events,
                                    "execute_tile",
                                    Some(block_ordinal),
                                    Some(sequence.sequence_id),
                                    format!("{detail}{release_detail}"),
                                    completed_block_rows,
                                    completed_tile_dispatches,
                                ));
                            }
                        };
                    if tile_receipt.rows_completed != prompt_rows {
                        let _ = provider.release_block(plan, block_ordinal, lease, false);
                        return Err(provider_failure(
                            provider,
                            plan,
                            events,
                            "validate_tile_receipt",
                            Some(block_ordinal),
                            Some(sequence.sequence_id),
                            format!(
                                "rows_completed_mismatch:{}!={prompt_rows}",
                                tile_receipt.rows_completed
                            ),
                            completed_block_rows,
                            completed_tile_dispatches,
                        ));
                    }

                    completed_block_rows = completed_block_rows
                        .checked_add(u64::from(prompt_rows))
                        .ok_or_else(|| {
                            PrefillExecutionError::InvalidReceipt(
                                "prefill_completed_rows_overflow".into(),
                            )
                        })?;
                    completed_tile_dispatches = completed_tile_dispatches.saturating_add(1);
                    kernel_launch_count =
                        kernel_launch_count.saturating_add(tile_receipt.kernel_launch_count);
                    device_elapsed_ns =
                        device_elapsed_ns.saturating_add(tile_receipt.device_elapsed_ns);
                    events.emit(PrefillEvent {
                        kind: PrefillEventKind::TileCompleted,
                        block_ordinal: Some(block_ordinal),
                        sequence_id: Some(sequence.sequence_id),
                        completed_block_rows,
                        completed_tile_dispatches,
                    });
                    row_offset = row_offset.saturating_add(u64::from(prompt_rows));
                    tile_ordinal = tile_ordinal.saturating_add(1);
                }
            }

            let block_receipt = match provider.release_block(plan, block_ordinal, lease, true) {
                Ok(receipt) => receipt,
                Err(detail) => {
                    return Err(provider_failure(
                        provider,
                        plan,
                        events,
                        "release_block",
                        Some(block_ordinal),
                        None,
                        detail,
                        completed_block_rows,
                        completed_tile_dispatches,
                    ));
                }
            };
            if block_receipt.block_ordinal != block_ordinal {
                return Err(provider_failure(
                    provider,
                    plan,
                    events,
                    "validate_block_receipt",
                    Some(block_ordinal),
                    None,
                    format!(
                        "block_ordinal_mismatch:{}!={block_ordinal}",
                        block_receipt.block_ordinal
                    ),
                    completed_block_rows,
                    completed_tile_dispatches,
                ));
            }
            if block_receipt.source_stage_count > 1 {
                return Err(provider_failure(
                    provider,
                    plan,
                    events,
                    "validate_block_receipt",
                    Some(block_ordinal),
                    None,
                    format!(
                        "source_staged_more_than_once:{}",
                        block_receipt.source_stage_count
                    ),
                    completed_block_rows,
                    completed_tile_dispatches,
                ));
            }
            if block_receipt.source_cache_hit_count > 1
                || block_receipt
                    .source_stage_count
                    .saturating_add(block_receipt.source_cache_hit_count)
                    > 1
            {
                return Err(provider_failure(
                    provider,
                    plan,
                    events,
                    "validate_block_receipt",
                    Some(block_ordinal),
                    None,
                    format!(
                        "source_acquisition_mode_invalid:staged={}:cache_hit={}",
                        block_receipt.source_stage_count, block_receipt.source_cache_hit_count
                    ),
                    completed_block_rows,
                    completed_tile_dispatches,
                ));
            }
            let expected_source_reuse_count = tiles_per_block.saturating_sub(1);
            if block_receipt.source_reuse_count != expected_source_reuse_count {
                return Err(provider_failure(
                    provider,
                    plan,
                    events,
                    "validate_block_receipt",
                    Some(block_ordinal),
                    None,
                    format!(
                        "source_reuse_count_mismatch:{}!={expected_source_reuse_count}",
                        block_receipt.source_reuse_count
                    ),
                    completed_block_rows,
                    completed_tile_dispatches,
                ));
            }
            source_release_count = source_release_count.saturating_add(1);
            block_receipts.push(block_receipt);
            events.emit(PrefillEvent {
                kind: PrefillEventKind::BlockCompleted,
                block_ordinal: Some(block_ordinal),
                sequence_id: None,
                completed_block_rows,
                completed_tile_dispatches,
            });
        }

        let provider_receipt = match provider.commit_prefill(plan) {
            Ok(receipt) => receipt,
            Err(detail) => {
                return Err(provider_failure(
                    provider,
                    plan,
                    events,
                    "commit_prefill",
                    None,
                    None,
                    detail,
                    completed_block_rows,
                    completed_tile_dispatches,
                ));
            }
        };
        if provider_receipt.provider_id.trim().is_empty()
            || provider_receipt.state_handoff_id.trim().is_empty()
        {
            return Err(provider_failure(
                provider,
                plan,
                events,
                "validate_provider_receipt",
                None,
                None,
                "prefill_provider_or_state_handoff_identity_empty".into(),
                completed_block_rows,
                completed_tile_dispatches,
            ));
        }

        let expected_tile_dispatches = tiles_per_block
            .checked_mul(u64::from(plan.block_count))
            .ok_or_else(|| {
                PrefillExecutionError::InvalidReceipt(
                    "prefill_expected_tile_dispatches_overflow".into(),
                )
            })?;
        let expected_completed_rows = prompt_rows_per_block
            .checked_mul(u64::from(plan.block_count))
            .ok_or_else(|| {
                PrefillExecutionError::InvalidReceipt(
                    "prefill_expected_completed_rows_overflow".into(),
                )
            })?;
        if completed_tile_dispatches != expected_tile_dispatches
            || completed_block_rows != expected_completed_rows
        {
            return Err(PrefillExecutionError::InvalidReceipt(format!(
                "prefill_completion_mismatch:tiles={completed_tile_dispatches}/{expected_tile_dispatches}:rows={completed_block_rows}/{expected_completed_rows}"
            )));
        }

        let source_stage_count = block_receipts
            .iter()
            .map(|receipt| u64::from(receipt.source_stage_count))
            .sum();
        let source_cache_hit_count = block_receipts
            .iter()
            .map(|receipt| u64::from(receipt.source_cache_hit_count))
            .sum();
        let source_reuse_count = block_receipts
            .iter()
            .map(|receipt| receipt.source_reuse_count)
            .sum();
        let receipt = PrefillExecutionReceipt {
            schema_version: PREFILL_EXECUTION_RECEIPT_SCHEMA_V1.to_string(),
            plan_identity_sha256,
            execution_order: PREFILL_EXECUTION_ORDER_BLOCK_MAJOR_TILES.to_string(),
            sequence_count: plan.sequences.len() as u32,
            block_count: plan.block_count,
            tile_rows: plan.tile_rows,
            prompt_rows_per_block,
            tile_dispatch_count: completed_tile_dispatches,
            source_acquisition_count: u64::from(plan.block_count),
            source_release_count,
            source_stage_count,
            source_cache_hit_count,
            source_reuse_count,
            kernel_launch_count,
            device_elapsed_ns,
            host_elapsed_ns: started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            block_receipts,
            provider: provider_receipt,
            decode_handoff_ready: true,
        };
        events.emit(PrefillEvent {
            kind: PrefillEventKind::Completed,
            block_ordinal: None,
            sequence_id: None,
            completed_block_rows,
            completed_tile_dispatches,
        });
        Ok(receipt)
    }
}

#[allow(clippy::too_many_arguments)]
fn provider_failure<P: PrefillProvider, S: PrefillEventSink>(
    provider: &mut P,
    plan: &PrefillExecutionPlan,
    events: &mut S,
    stage: &str,
    block_ordinal: Option<u32>,
    sequence_id: Option<u64>,
    detail: String,
    completed_block_rows: u64,
    completed_tile_dispatches: u64,
) -> PrefillExecutionError {
    let failure = PrefillFailure {
        stage: stage.to_string(),
        block_ordinal,
        sequence_id,
        detail,
    };
    provider.abort_prefill(plan, &failure);
    events.emit(PrefillEvent {
        kind: PrefillEventKind::Aborted,
        block_ordinal,
        sequence_id,
        completed_block_rows,
        completed_tile_dispatches,
    });
    PrefillExecutionError::Provider(failure)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct RecordingSink(Vec<PrefillEvent>);

    impl PrefillEventSink for RecordingSink {
        fn emit(&mut self, event: PrefillEvent) {
            self.0.push(event);
        }
    }

    #[derive(Default)]
    struct RecordingProvider {
        operations: Vec<String>,
        fail_at: Option<(u32, u64, u64)>,
        aborted: Option<PrefillFailure>,
    }

    impl PrefillProvider for RecordingProvider {
        type BlockLease = u32;

        fn begin_prefill(&mut self, _plan: &PrefillExecutionPlan) -> Result<(), String> {
            self.operations.push("begin".into());
            Ok(())
        }

        fn acquire_block(
            &mut self,
            _plan: &PrefillExecutionPlan,
            block_ordinal: u32,
        ) -> Result<Self::BlockLease, String> {
            self.operations.push(format!("acquire:{block_ordinal}"));
            Ok(block_ordinal)
        }

        fn execute_tile(
            &mut self,
            _plan: &PrefillExecutionPlan,
            block_ordinal: u32,
            lease: &mut Self::BlockLease,
            tile: PrefillTile,
        ) -> Result<PrefillTileReceipt, String> {
            assert_eq!(*lease, block_ordinal);
            self.operations.push(format!(
                "tile:{block_ordinal}:{}:{}:{}",
                tile.sequence_id, tile.tile_ordinal, tile.prompt_rows
            ));
            if self.fail_at == Some((block_ordinal, tile.sequence_id, tile.tile_ordinal)) {
                return Err("injected_tile_failure".into());
            }
            Ok(PrefillTileReceipt {
                rows_completed: tile.prompt_rows,
                kernel_launch_count: 2,
                device_elapsed_ns: 10,
            })
        }

        fn release_block(
            &mut self,
            _plan: &PrefillExecutionPlan,
            block_ordinal: u32,
            lease: Self::BlockLease,
            completed: bool,
        ) -> Result<PrefillBlockReceipt, String> {
            assert_eq!(lease, block_ordinal);
            self.operations
                .push(format!("release:{block_ordinal}:{completed}"));
            Ok(PrefillBlockReceipt {
                block_ordinal,
                source_stage_count: 1,
                source_cache_hit_count: 0,
                source_reuse_count: 2,
                provider_details: Value::Null,
            })
        }

        fn commit_prefill(
            &mut self,
            _plan: &PrefillExecutionPlan,
        ) -> Result<PrefillProviderReceipt, String> {
            self.operations.push("commit".into());
            Ok(PrefillProviderReceipt {
                provider_id: "recording_provider".into(),
                state_handoff_id: "state:1".into(),
                provider_details: Value::Null,
            })
        }

        fn abort_prefill(&mut self, _plan: &PrefillExecutionPlan, failure: &PrefillFailure) {
            self.operations.push(format!("abort:{}", failure.stage));
            self.aborted = Some(failure.clone());
        }
    }

    fn plan() -> PrefillExecutionPlan {
        PrefillExecutionPlan::new(
            2,
            4,
            32,
            vec![
                PrefillSequence {
                    sequence_id: 11,
                    cache_rows_before: 2,
                    prompt_rows: 6,
                },
                PrefillSequence {
                    sequence_id: 22,
                    cache_rows_before: 0,
                    prompt_rows: 3,
                },
            ],
        )
        .expect("plan")
    }

    #[test]
    fn block_major_execution_reuses_one_lease_across_every_sequence_tile() {
        let mut provider = RecordingProvider::default();
        let mut events = RecordingSink::default();
        let receipt = PrefillEngine
            .execute(&mut provider, &plan(), &mut events)
            .expect("execution");

        assert_eq!(
            provider.operations,
            vec![
                "begin",
                "acquire:0",
                "tile:0:11:0:4",
                "tile:0:11:1:2",
                "tile:0:22:0:3",
                "release:0:true",
                "acquire:1",
                "tile:1:11:0:4",
                "tile:1:11:1:2",
                "tile:1:22:0:3",
                "release:1:true",
                "commit",
            ]
        );
        assert_eq!(
            receipt.execution_order,
            PREFILL_EXECUTION_ORDER_BLOCK_MAJOR_TILES
        );
        assert_eq!(receipt.prompt_rows_per_block, 9);
        assert_eq!(receipt.tile_dispatch_count, 6);
        assert_eq!(receipt.source_acquisition_count, 2);
        assert_eq!(receipt.source_release_count, 2);
        assert_eq!(receipt.source_stage_count, 2);
        assert_eq!(receipt.source_reuse_count, 4);
        assert_eq!(receipt.kernel_launch_count, 12);
        assert_eq!(receipt.device_elapsed_ns, 60);
        assert!(receipt.decode_handoff_ready);
        assert_eq!(
            events.0.first().map(|event| &event.kind),
            Some(&PrefillEventKind::Started)
        );
        assert_eq!(
            events.0.last().map(|event| &event.kind),
            Some(&PrefillEventKind::Completed)
        );
    }

    #[test]
    fn tile_failure_releases_the_active_lease_and_aborts() {
        let mut provider = RecordingProvider {
            fail_at: Some((1, 11, 1)),
            ..RecordingProvider::default()
        };
        let mut events = RecordingSink::default();
        let error = PrefillEngine
            .execute(&mut provider, &plan(), &mut events)
            .expect_err("failure expected");

        assert!(matches!(error, PrefillExecutionError::Provider(_)));
        assert!(provider.operations.contains(&"release:1:false".into()));
        assert!(provider.operations.contains(&"abort:execute_tile".into()));
        assert_eq!(
            events.0.last().map(|event| &event.kind),
            Some(&PrefillEventKind::Aborted)
        );
    }

    #[test]
    fn plan_rejects_duplicate_sequences_and_context_overflow() {
        let duplicate = PrefillExecutionPlan::new(
            1,
            4,
            16,
            vec![
                PrefillSequence {
                    sequence_id: 7,
                    cache_rows_before: 0,
                    prompt_rows: 1,
                },
                PrefillSequence {
                    sequence_id: 7,
                    cache_rows_before: 0,
                    prompt_rows: 1,
                },
            ],
        );
        assert!(matches!(
            duplicate,
            Err(PrefillExecutionError::InvalidPlan(_))
        ));

        let overflow = PrefillExecutionPlan::new(
            1,
            4,
            16,
            vec![PrefillSequence {
                sequence_id: 8,
                cache_rows_before: 12,
                prompt_rows: 5,
            }],
        );
        assert!(matches!(
            overflow,
            Err(PrefillExecutionError::InvalidPlan(_))
        ));
    }

    #[test]
    fn plan_identity_is_deterministic_and_shape_sensitive() {
        let first = plan();
        let same = plan();
        let mut changed = plan();
        changed.tile_rows = 3;
        assert_eq!(
            first.identity_sha256().unwrap(),
            same.identity_sha256().unwrap()
        );
        assert_ne!(
            first.identity_sha256().unwrap(),
            changed.identity_sha256().unwrap()
        );
    }
}
