//! Model-independent asynchronous execution contract for CUDA backends.
//!
//! The backend owns CUDA stream/event semantics and physical execution. Model
//! crates translate their scheduler work into these types; this crate does not
//! depend on a model or the runtime scheduler.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaExecutionStage {
    SourceRead,
    PayloadPrepare,
    HostToDevice,
    TokenEmbedding,
    ModelBlockBody,
    LinearMixer,
    FullAttention,
    DenseProjection,
    DenseFfnGateUp,
    GatedActivation,
    DenseFfnDown,
    ResidualAdd,
    Normalization,
    OutputHead,
    DeviceTopK,
    DeviceToHost,
    TraceEmit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaDemandAuthority {
    Exact,
    PredictiveHint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaCompletionScope {
    /// One completion corresponds to one ordinary scheduler node.
    Node,
    /// One completion covers exact source streaming, payload preparation,
    /// transfers, the complete model block body, and its device-state commit.
    StreamedBlockIsland,
    /// One completion owns a sealed, non-block source set for the lifetime of
    /// a model session, such as embedding, final norm, and output head.
    PersistentSourceIsland,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaSourceDemand {
    pub identity_sha256: [u8; 32],
    pub plan_slot: u64,
    pub source_bytes: u64,
    pub authority: CudaDemandAuthority,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaSubmission {
    /// Model-adapter identity used to join an out-of-order completion to the
    /// scheduler node that originated it.
    pub submission_id: u64,
    pub token_ordinal: u64,
    pub block_ordinal: u32,
    pub group_ordinal: u32,
    pub priority: u16,
    pub stage: CudaExecutionStage,
    pub completion_scope: CudaCompletionScope,
    pub source: Option<CudaSourceDemand>,
    /// Exact sources streamed under this submission's device-authoritative
    /// completion boundary. The backend owns read, preparation, transfer, and
    /// lease lifetime without returning to the host between sources.
    pub source_demands: Vec<CudaSourceDemand>,
    /// Ordered demand counts for the logical blocks committed by this one
    /// physical completion. The sum must match `source_demands.len()`.
    pub source_demand_block_counts: Vec<u16>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaLifecycleAttribution {
    pub source_read_ns: u64,
    pub payload_prepare_ns: u64,
    pub host_to_device_ns: u64,
    pub body_compute_ns: u64,
    pub output_head_ns: u64,
    pub device_to_host_ns: u64,
    pub synchronization_wait_ns: u64,
    pub other_native_ns: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaCompletion {
    pub submission_id: u64,
    pub ok: bool,
    pub source_bytes: u64,
    pub device_bytes: u64,
    pub source_cache_hit: Option<bool>,
    /// Physical CUDA event recorded for this completion. Host-only work may
    /// use `None`; device work must be receipted by the physical port.
    pub completion_event_id: Option<u64>,
    pub attribution: CudaLifecycleAttribution,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaTokenObservation {
    pub token_ordinal: u64,
    pub accepted_token_id: u32,
    pub topk_token_ids: Vec<u32>,
    pub topk_logit_bits: Vec<u32>,
    pub tensor_wobble_bits: u32,
    pub stop_token: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaExecutionContractError {
    EmptySubmissionBatch,
    InvalidSubmissionId,
    DuplicateSubmissionId(u64),
    InvalidBlockIslandStage(u64),
    EmptyBlockIslandDemandSet(u64),
    MixedBlockIslandSourceModes(u64),
    NodeScopeCarriesDemandSet(u64),
    NonExactBlockIslandDemand { submission_id: u64, plan_slot: u64 },
    DuplicateBlockIslandPlanSlot { submission_id: u64, plan_slot: u64 },
    DuplicateBlockIslandIdentity { submission_id: u64 },
    InvalidBlockIslandPartition { submission_id: u64 },
}

impl fmt::Display for CudaExecutionContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaExecutionContractError {}

pub fn validate_submission_batch(
    submissions: &[CudaSubmission],
) -> Result<(), CudaExecutionContractError> {
    if submissions.is_empty() {
        return Err(CudaExecutionContractError::EmptySubmissionBatch);
    }
    let mut identities = std::collections::BTreeSet::new();
    for submission in submissions {
        if submission.submission_id == 0 {
            return Err(CudaExecutionContractError::InvalidSubmissionId);
        }
        if !identities.insert(submission.submission_id) {
            return Err(CudaExecutionContractError::DuplicateSubmissionId(
                submission.submission_id,
            ));
        }
        match submission.completion_scope {
            CudaCompletionScope::Node => {
                if !submission.source_demands.is_empty()
                    || !submission.source_demand_block_counts.is_empty()
                {
                    return Err(CudaExecutionContractError::NodeScopeCarriesDemandSet(
                        submission.submission_id,
                    ));
                }
            }
            CudaCompletionScope::StreamedBlockIsland
            | CudaCompletionScope::PersistentSourceIsland => {
                if submission.completion_scope == CudaCompletionScope::StreamedBlockIsland
                    && submission.stage != CudaExecutionStage::ModelBlockBody
                {
                    return Err(CudaExecutionContractError::InvalidBlockIslandStage(
                        submission.submission_id,
                    ));
                }
                if submission.source_demands.is_empty() {
                    return Err(CudaExecutionContractError::EmptyBlockIslandDemandSet(
                        submission.submission_id,
                    ));
                }
                if submission.source.is_some() {
                    return Err(CudaExecutionContractError::MixedBlockIslandSourceModes(
                        submission.submission_id,
                    ));
                }
                let partition_total = submission
                    .source_demand_block_counts
                    .iter()
                    .try_fold(0usize, |total, count| {
                        total.checked_add(usize::from(*count))
                    });
                if submission.source_demand_block_counts.is_empty()
                    || submission
                        .source_demand_block_counts
                        .iter()
                        .any(|count| *count == 0)
                    || partition_total != Some(submission.source_demands.len())
                {
                    return Err(CudaExecutionContractError::InvalidBlockIslandPartition {
                        submission_id: submission.submission_id,
                    });
                }
                let mut plan_slots = std::collections::BTreeSet::new();
                let mut source_identities = std::collections::BTreeSet::new();
                for source in &submission.source_demands {
                    if source.authority != CudaDemandAuthority::Exact {
                        return Err(CudaExecutionContractError::NonExactBlockIslandDemand {
                            submission_id: submission.submission_id,
                            plan_slot: source.plan_slot,
                        });
                    }
                    if !plan_slots.insert(source.plan_slot) {
                        return Err(CudaExecutionContractError::DuplicateBlockIslandPlanSlot {
                            submission_id: submission.submission_id,
                            plan_slot: source.plan_slot,
                        });
                    }
                    if !source_identities.insert(source.identity_sha256) {
                        return Err(CudaExecutionContractError::DuplicateBlockIslandIdentity {
                            submission_id: submission.submission_id,
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// Physical CUDA execution boundary.
///
/// `submit` atomically accepts the complete batch or none of it, enqueues work,
/// and returns without waiting for the batch to finish.
/// `wait_next` may wait for one completion only when the core scheduler has no
/// more independent work to dispatch. Implementations own streams, events,
/// source leases, tensor state, and cancellation below this boundary.
pub trait CudaExecutionPort {
    type Error: fmt::Display;

    fn submit(&mut self, submissions: &[CudaSubmission]) -> Result<(), Self::Error>;
    fn wait_next(&mut self) -> Result<CudaCompletion, Self::Error>;
    fn cancel_all(&mut self) -> Result<(), Self::Error>;
    fn token_observation(
        &mut self,
        token_ordinal: u64,
    ) -> Result<CudaTokenObservation, Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn submission(id: u64) -> CudaSubmission {
        CudaSubmission {
            submission_id: id,
            token_ordinal: 0,
            block_ordinal: 0,
            group_ordinal: 0,
            priority: 0,
            stage: CudaExecutionStage::DenseProjection,
            completion_scope: CudaCompletionScope::Node,
            source: None,
            source_demands: Vec::new(),
            source_demand_block_counts: Vec::new(),
        }
    }

    fn demand(slot: u64) -> CudaSourceDemand {
        CudaSourceDemand {
            identity_sha256: [slot as u8; 32],
            plan_slot: slot,
            source_bytes: 4096,
            authority: CudaDemandAuthority::Exact,
        }
    }

    #[test]
    fn submission_batch_requires_unique_adapter_identities() {
        assert_eq!(
            validate_submission_batch(&[]),
            Err(CudaExecutionContractError::EmptySubmissionBatch)
        );
        assert_eq!(
            validate_submission_batch(&[submission(0)]),
            Err(CudaExecutionContractError::InvalidSubmissionId)
        );
        assert_eq!(
            validate_submission_batch(&[submission(7), submission(7)]),
            Err(CudaExecutionContractError::DuplicateSubmissionId(7))
        );
        validate_submission_batch(&[submission(7), submission(9)]).unwrap();
    }

    #[test]
    fn streamed_block_island_is_one_exact_device_completion_scope() {
        let mut island = submission(11);
        island.stage = CudaExecutionStage::ModelBlockBody;
        island.completion_scope = CudaCompletionScope::StreamedBlockIsland;
        island.source_demands = vec![demand(1), demand(2), demand(3)];
        island.source_demand_block_counts = vec![3];
        validate_submission_batch(&[island.clone()]).unwrap();

        let mut exploded = island.clone();
        exploded.completion_scope = CudaCompletionScope::Node;
        assert_eq!(
            validate_submission_batch(&[exploded]),
            Err(CudaExecutionContractError::NodeScopeCarriesDemandSet(11))
        );

        let mut duplicate = island;
        duplicate.source_demands.push(demand(2));
        duplicate.source_demand_block_counts = vec![4];
        assert_eq!(
            validate_submission_batch(&[duplicate]),
            Err(CudaExecutionContractError::DuplicateBlockIslandPlanSlot {
                submission_id: 11,
                plan_slot: 2,
            })
        );
    }
}
