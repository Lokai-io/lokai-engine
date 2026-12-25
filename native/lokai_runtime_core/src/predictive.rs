use crate::{DemandAuthority, SourceDemand};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

const MAX_PREDICTIVE_HINT_INPUTS: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictiveSourceHint {
    pub target_token_ordinal: u64,
    pub target_block_ordinal: u32,
    pub rank: u16,
    pub source: SourceDemand,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictiveSourcePlan {
    pub predictor_artifact_sha256: [u8; 32],
    pub target_token_ordinal: u64,
    pub hints: Vec<PredictiveSourceHint>,
    pub requested_hints: u64,
    pub requested_source_bytes: u64,
    pub duplicate_hints_removed: u64,
    pub exact_overlaps_removed: u64,
    pub budget_excluded_hints: u64,
    pub planned_hints: u64,
    pub planned_source_bytes: u64,
    pub router_authoritative: bool,
    pub exact_miss_fallback_required: bool,
    pub prediction_changes_model_math: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PredictiveSourceError {
    NoActiveToken,
    EmptyPredictorArtifactHash,
    EmptyBudget,
    TooManyInputHints { actual: usize, maximum: usize },
    WrongTargetToken { expected: u64, actual: u64 },
    ExactAuthorityNotAllowed { plan_slot: u64 },
    EmptySource { plan_slot: u64 },
    CounterOverflow,
}

impl fmt::Display for PredictiveSourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PredictiveSourceError {}

/// Build a bounded source-preparation plan from model-provided predictions.
///
/// The result is advisory data only. It is not inserted into the dependency
/// graph and cannot authorize compute, satisfy an exact demand, or omit a
/// source. The exact router and its miss path remain authoritative.
pub(crate) fn build_predictive_source_plan(
    predictor_artifact_sha256: [u8; 32],
    target_token_ordinal: u64,
    mut hints: Vec<PredictiveSourceHint>,
    exact_source_identities: &BTreeSet<[u8; 32]>,
    maximum_hints: usize,
    maximum_source_bytes: u64,
) -> Result<PredictiveSourcePlan, PredictiveSourceError> {
    if predictor_artifact_sha256 == [0; 32] {
        return Err(PredictiveSourceError::EmptyPredictorArtifactHash);
    }
    if maximum_hints == 0 || maximum_source_bytes == 0 {
        return Err(PredictiveSourceError::EmptyBudget);
    }
    if hints.len() > MAX_PREDICTIVE_HINT_INPUTS {
        return Err(PredictiveSourceError::TooManyInputHints {
            actual: hints.len(),
            maximum: MAX_PREDICTIVE_HINT_INPUTS,
        });
    }

    let requested_hints =
        u64::try_from(hints.len()).map_err(|_| PredictiveSourceError::CounterOverflow)?;
    let mut requested_source_bytes = 0u64;
    for hint in &hints {
        if hint.target_token_ordinal != target_token_ordinal {
            return Err(PredictiveSourceError::WrongTargetToken {
                expected: target_token_ordinal,
                actual: hint.target_token_ordinal,
            });
        }
        if hint.source.authority != DemandAuthority::PredictiveHint {
            return Err(PredictiveSourceError::ExactAuthorityNotAllowed {
                plan_slot: hint.source.plan_slot,
            });
        }
        if hint.source.source_bytes == 0 {
            return Err(PredictiveSourceError::EmptySource {
                plan_slot: hint.source.plan_slot,
            });
        }
        requested_source_bytes = requested_source_bytes
            .checked_add(hint.source.source_bytes)
            .ok_or(PredictiveSourceError::CounterOverflow)?;
    }

    hints.sort_by(|left, right| {
        left.target_block_ordinal
            .cmp(&right.target_block_ordinal)
            .then_with(|| left.rank.cmp(&right.rank))
            .then_with(|| {
                left.source
                    .identity_sha256
                    .cmp(&right.source.identity_sha256)
            })
            .then_with(|| left.source.plan_slot.cmp(&right.source.plan_slot))
    });

    let mut seen = BTreeSet::new();
    let mut accepted = Vec::new();
    let mut accepted_bytes = 0u64;
    let mut duplicate_hints_removed = 0u64;
    let mut exact_overlaps_removed = 0u64;
    let mut budget_excluded_hints = 0u64;
    for hint in hints {
        if !seen.insert(hint.source.identity_sha256) {
            duplicate_hints_removed = duplicate_hints_removed
                .checked_add(1)
                .ok_or(PredictiveSourceError::CounterOverflow)?;
            continue;
        }
        if exact_source_identities.contains(&hint.source.identity_sha256) {
            exact_overlaps_removed = exact_overlaps_removed
                .checked_add(1)
                .ok_or(PredictiveSourceError::CounterOverflow)?;
            continue;
        }
        let next_bytes = accepted_bytes
            .checked_add(hint.source.source_bytes)
            .ok_or(PredictiveSourceError::CounterOverflow)?;
        if accepted.len() >= maximum_hints || next_bytes > maximum_source_bytes {
            budget_excluded_hints = budget_excluded_hints
                .checked_add(1)
                .ok_or(PredictiveSourceError::CounterOverflow)?;
            continue;
        }
        accepted_bytes = next_bytes;
        accepted.push(hint);
    }

    Ok(PredictiveSourcePlan {
        predictor_artifact_sha256,
        target_token_ordinal,
        requested_hints,
        requested_source_bytes,
        duplicate_hints_removed,
        exact_overlaps_removed,
        budget_excluded_hints,
        planned_hints: u64::try_from(accepted.len())
            .map_err(|_| PredictiveSourceError::CounterOverflow)?,
        planned_source_bytes: accepted_bytes,
        hints: accepted,
        router_authoritative: true,
        exact_miss_fallback_required: true,
        prediction_changes_model_math: false,
    })
}
