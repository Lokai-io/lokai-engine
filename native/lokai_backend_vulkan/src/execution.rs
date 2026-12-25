//! Model-independent Vulkan execution-island contract.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanDemandAuthority {
    Exact,
    PredictiveHint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanSourceDemand {
    pub identity_sha256: [u8; 32],
    pub plan_slot: u64,
    pub source_bytes: u64,
    pub authority: VulkanDemandAuthority,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanExecutionStage {
    SourceRead,
    PayloadPrepare,
    HostToDevice,
    TokenEmbedding,
    Normalization,
    LinearMixer,
    FullAttention,
    DenseProjection,
    DenseFfnGateUp,
    GatedActivation,
    DenseFfnDown,
    ResidualAdd,
    OutputHead,
    DeviceTopK,
    DeviceToHost,
    TraceEmit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanStageSubmission {
    pub submission_id: u64,
    pub token_ordinal: u64,
    pub block_ordinal: u32,
    pub group_ordinal: u32,
    pub priority: u16,
    pub stage: VulkanExecutionStage,
    pub source: Option<VulkanSourceDemand>,
    pub maximum_working_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanIslandSubmission {
    pub submission_id: u64,
    pub token_ordinal: u64,
    pub first_block_ordinal: u32,
    pub priority: u16,
    pub source_demands: Vec<VulkanSourceDemand>,
    pub source_demand_block_counts: Vec<u16>,
    /// Hardware-admitted source readers. This is physical orchestration, not
    /// semantic breadth: readers may only service the exact demand set.
    pub source_reader_count: u16,
    pub maximum_working_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanIslandSourcePlan {
    pub token_ordinal: u64,
    pub first_block_ordinal: u32,
    pub source_demands: Vec<VulkanSourceDemand>,
    pub source_demand_block_counts: Vec<u16>,
    pub source_reader_count: u16,
    pub maximum_working_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VulkanSubmission {
    Stage(VulkanStageSubmission),
    ExactIsland(VulkanIslandSubmission),
}

impl VulkanSubmission {
    pub fn submission_id(&self) -> u64 {
        match self {
            Self::Stage(value) => value.submission_id,
            Self::ExactIsland(value) => value.submission_id,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VulkanLifecycleAttribution {
    pub source_read_ns: u64,
    pub mapped_flush_ns: u64,
    pub program_build_ns: u64,
    pub queue_submit_ns: u64,
    pub completion_wait_ns: u64,
    pub body_compute_ns: u64,
    pub output_ns: u64,
    pub other_native_ns: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanIslandCompletion {
    pub submission_id: u64,
    pub ok: bool,
    pub completion_event_id: u64,
    pub logical_blocks_committed: u16,
    pub source_bytes: u64,
    pub peak_owned_vulkan_bytes: u64,
    pub attribution: VulkanLifecycleAttribution,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanTokenObservation {
    pub token_ordinal: u64,
    pub accepted_token_id: u32,
    pub topk_token_ids: Vec<u32>,
    pub topk_logit_bits: Vec<u32>,
    pub tensor_wobble_bits: u32,
    pub stop_token: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanOutputResidency {
    PersistentSegmented,
    StreamedSegment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanOutputMath {
    ExactF32,
    WardenQualifiedApproximate,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanOutputSegment {
    pub first_row: u32,
    pub row_count: u32,
    pub source_offset_bytes: u64,
    pub source_bytes: u64,
}

/// Backend-neutral output ownership admitted once for a persistent session.
///
/// `selection_topk_width` is the synchronous Warden decision surface.
/// `trace_topk_width` is richer training/audit data that must be queued without
/// extending the token dependency chain when `asynchronous_trace` is true.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanOutputSession {
    pub residency: VulkanOutputResidency,
    pub math: VulkanOutputMath,
    pub hidden_size: u32,
    pub vocabulary_size: u32,
    pub row_bytes: u64,
    pub packed_output_head_bytes: u64,
    pub resident_packed_bytes: u64,
    pub working_bytes: u64,
    pub required_device_bytes: u64,
    pub selection_topk_width: u32,
    pub trace_topk_width: u32,
    pub asynchronous_trace: bool,
    pub warden_approved_approximate_math: bool,
    pub segments: Vec<VulkanOutputSegment>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanOutputTraceReceipt {
    pub token_ordinal: u64,
    pub trace_topk_width: u32,
    pub enqueue_event_id: u64,
    pub emitted_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VulkanExecutionContractError {
    InvalidSubmissionId,
    EmptyDemandSet,
    EmptyBlockPartition,
    ZeroBlockDemandCount,
    EmptySourceReaderCount,
    ExcessSourceReaderCount,
    PartitionDemandMismatch,
    NonExactDemand { plan_slot: u64 },
    DuplicatePlanSlot { plan_slot: u64 },
    DuplicateIdentity,
    EmptyWorkingSetBudget,
    DuplicateSubmissionId(u64),
    StageHasNonExactSource { plan_slot: u64 },
    EmptyOutputSegments,
    InvalidOutputSegment,
    NonContiguousOutputSegments,
    OutputByteMismatch,
    InvalidOutputTopKWidths,
    RichTraceWouldBlockToken,
    ApproximateOutputNotApproved,
    ExactOutputMarkedApproximate,
    OutputWorkingSetExceeded,
}

impl fmt::Display for VulkanExecutionContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VulkanExecutionContractError {}

pub fn validate_island_submission(
    submission: &VulkanIslandSubmission,
) -> Result<(), VulkanExecutionContractError> {
    if submission.submission_id == 0 {
        return Err(VulkanExecutionContractError::InvalidSubmissionId);
    }
    if submission.source_demands.is_empty() {
        return Err(VulkanExecutionContractError::EmptyDemandSet);
    }
    if submission.source_demand_block_counts.is_empty() {
        return Err(VulkanExecutionContractError::EmptyBlockPartition);
    }
    if submission.source_demand_block_counts.contains(&0) {
        return Err(VulkanExecutionContractError::ZeroBlockDemandCount);
    }
    if submission.source_reader_count == 0 {
        return Err(VulkanExecutionContractError::EmptySourceReaderCount);
    }
    if usize::from(submission.source_reader_count) > submission.source_demand_block_counts.len() {
        return Err(VulkanExecutionContractError::ExcessSourceReaderCount);
    }
    let partition_total = submission
        .source_demand_block_counts
        .iter()
        .try_fold(0usize, |total, count| {
            total.checked_add(usize::from(*count))
        });
    if partition_total != Some(submission.source_demands.len()) {
        return Err(VulkanExecutionContractError::PartitionDemandMismatch);
    }
    if submission.maximum_working_bytes == 0 {
        return Err(VulkanExecutionContractError::EmptyWorkingSetBudget);
    }
    let mut slots = std::collections::BTreeSet::new();
    let mut identities = std::collections::BTreeSet::new();
    for demand in &submission.source_demands {
        if demand.authority != VulkanDemandAuthority::Exact {
            return Err(VulkanExecutionContractError::NonExactDemand {
                plan_slot: demand.plan_slot,
            });
        }
        if !slots.insert(demand.plan_slot) {
            return Err(VulkanExecutionContractError::DuplicatePlanSlot {
                plan_slot: demand.plan_slot,
            });
        }
        if !identities.insert(demand.identity_sha256) {
            return Err(VulkanExecutionContractError::DuplicateIdentity);
        }
    }
    Ok(())
}

pub fn validate_island_source_plan(
    plan: &VulkanIslandSourcePlan,
) -> Result<(), VulkanExecutionContractError> {
    validate_island_submission(&VulkanIslandSubmission {
        submission_id: 1,
        token_ordinal: plan.token_ordinal,
        first_block_ordinal: plan.first_block_ordinal,
        priority: 0,
        source_demands: plan.source_demands.clone(),
        source_demand_block_counts: plan.source_demand_block_counts.clone(),
        source_reader_count: plan.source_reader_count,
        maximum_working_bytes: plan.maximum_working_bytes,
    })
}

pub fn validate_stage_submission(
    submission: &VulkanStageSubmission,
) -> Result<(), VulkanExecutionContractError> {
    if submission.submission_id == 0 {
        return Err(VulkanExecutionContractError::InvalidSubmissionId);
    }
    if submission.maximum_working_bytes == 0 {
        return Err(VulkanExecutionContractError::EmptyWorkingSetBudget);
    }
    if let Some(source) = &submission.source {
        if source.authority != VulkanDemandAuthority::Exact {
            return Err(VulkanExecutionContractError::StageHasNonExactSource {
                plan_slot: source.plan_slot,
            });
        }
    }
    Ok(())
}

pub fn validate_submission_batch(
    submissions: &[VulkanSubmission],
) -> Result<(), VulkanExecutionContractError> {
    let mut identities = std::collections::BTreeSet::new();
    for submission in submissions {
        let submission_id = submission.submission_id();
        if !identities.insert(submission_id) {
            return Err(VulkanExecutionContractError::DuplicateSubmissionId(
                submission_id,
            ));
        }
        match submission {
            VulkanSubmission::Stage(value) => validate_stage_submission(value)?,
            VulkanSubmission::ExactIsland(value) => validate_island_submission(value)?,
        }
    }
    Ok(())
}

pub fn validate_output_session(
    session: &VulkanOutputSession,
) -> Result<(), VulkanExecutionContractError> {
    if session.hidden_size == 0
        || session.vocabulary_size == 0
        || session.row_bytes == 0
        || session.packed_output_head_bytes == 0
        || session.resident_packed_bytes == 0
        || session.working_bytes == 0
        || session.required_device_bytes == 0
    {
        return Err(VulkanExecutionContractError::InvalidOutputSegment);
    }
    if session.segments.is_empty() {
        return Err(VulkanExecutionContractError::EmptyOutputSegments);
    }
    if session.selection_topk_width == 0
        || session.trace_topk_width < session.selection_topk_width
        || session.trace_topk_width > session.vocabulary_size
    {
        return Err(VulkanExecutionContractError::InvalidOutputTopKWidths);
    }
    if session.trace_topk_width > session.selection_topk_width && !session.asynchronous_trace {
        return Err(VulkanExecutionContractError::RichTraceWouldBlockToken);
    }
    match session.math {
        VulkanOutputMath::ExactF32 if session.warden_approved_approximate_math => {
            return Err(VulkanExecutionContractError::ExactOutputMarkedApproximate);
        }
        VulkanOutputMath::WardenQualifiedApproximate
            if !session.warden_approved_approximate_math =>
        {
            return Err(VulkanExecutionContractError::ApproximateOutputNotApproved);
        }
        _ => {}
    }

    let mut next_row = 0u64;
    let mut total_bytes = 0u64;
    let mut largest_segment = 0u64;
    for segment in &session.segments {
        if segment.row_count == 0 || u64::from(segment.first_row) != next_row {
            return Err(VulkanExecutionContractError::NonContiguousOutputSegments);
        }
        let expected_offset = next_row
            .checked_mul(session.row_bytes)
            .ok_or(VulkanExecutionContractError::OutputByteMismatch)?;
        let expected_bytes = u64::from(segment.row_count)
            .checked_mul(session.row_bytes)
            .ok_or(VulkanExecutionContractError::OutputByteMismatch)?;
        if segment.source_offset_bytes != expected_offset || segment.source_bytes != expected_bytes
        {
            return Err(VulkanExecutionContractError::InvalidOutputSegment);
        }
        next_row = next_row
            .checked_add(u64::from(segment.row_count))
            .ok_or(VulkanExecutionContractError::OutputByteMismatch)?;
        total_bytes = total_bytes
            .checked_add(segment.source_bytes)
            .ok_or(VulkanExecutionContractError::OutputByteMismatch)?;
        largest_segment = largest_segment.max(segment.source_bytes);
    }
    if next_row != u64::from(session.vocabulary_size)
        || total_bytes != session.packed_output_head_bytes
        || session.packed_output_head_bytes
            != u64::from(session.vocabulary_size)
                .checked_mul(session.row_bytes)
                .ok_or(VulkanExecutionContractError::OutputByteMismatch)?
    {
        return Err(VulkanExecutionContractError::OutputByteMismatch);
    }
    let expected_resident = match session.residency {
        VulkanOutputResidency::PersistentSegmented => session.packed_output_head_bytes,
        VulkanOutputResidency::StreamedSegment => largest_segment,
    };
    if session.resident_packed_bytes != expected_resident
        || session.required_device_bytes
            != session
                .resident_packed_bytes
                .checked_add(session.working_bytes)
                .ok_or(VulkanExecutionContractError::OutputWorkingSetExceeded)?
    {
        return Err(VulkanExecutionContractError::OutputWorkingSetExceeded);
    }
    Ok(())
}

/// A port instance owns persistent mappings, pipelines, scratch, queue, and
/// device state for the complete governed session. Submission is asynchronous;
/// the host waits only when no independent work remains.
pub trait VulkanExecutionPort {
    type Error: fmt::Display;

    /// Admit exact future body demand without granting compute completion.
    /// The default preserves compatibility for ports that do not prefetch.
    fn prepare_token_sources(
        &mut self,
        _plans: &[VulkanIslandSourcePlan],
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Admit and physically bind output resources before the first token.
    fn configure_output(&mut self, session: &VulkanOutputSession) -> Result<(), Self::Error>;

    /// Atomically admit one scheduler wave. A backend may begin exact source
    /// reads immediately, but must cancel the complete batch on admission
    /// failure rather than partially publishing scheduler-visible ownership.
    fn submit(&mut self, submissions: &[VulkanSubmission]) -> Result<(), Self::Error>;
    fn wait_next(&mut self) -> Result<VulkanIslandCompletion, Self::Error>;
    fn cancel_all(&mut self) -> Result<(), Self::Error>;
    /// Complete the admitted output path for one token. Implementations may
    /// make this idempotent when the explicit output stages already ran.
    fn execute_token_output(&mut self, token_ordinal: u64) -> Result<(), Self::Error>;
    fn token_observation(
        &mut self,
        token_ordinal: u64,
    ) -> Result<VulkanTokenObservation, Self::Error>;

    /// Drain already-enqueued rich trace receipts outside token selection.
    fn take_output_trace_receipts(&mut self) -> Result<Vec<VulkanOutputTraceReceipt>, Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demand(slot: u64) -> VulkanSourceDemand {
        VulkanSourceDemand {
            identity_sha256: [slot as u8; 32],
            plan_slot: slot,
            source_bytes: 4096,
            authority: VulkanDemandAuthority::Exact,
        }
    }

    fn two_block_submission() -> VulkanIslandSubmission {
        VulkanIslandSubmission {
            submission_id: 1,
            token_ordinal: 0,
            first_block_ordinal: 0,
            priority: 0,
            source_demands: vec![demand(1), demand(2), demand(3), demand(4)],
            source_demand_block_counts: vec![2, 2],
            source_reader_count: 2,
            maximum_working_bytes: 256 * 1024 * 1024,
        }
    }

    #[test]
    fn exact_two_block_island_is_admitted() {
        validate_island_submission(&two_block_submission()).unwrap();
    }

    #[test]
    fn malformed_partition_fails_closed() {
        let mut submission = two_block_submission();
        submission.source_demand_block_counts = vec![2, 1];
        assert_eq!(
            validate_island_submission(&submission),
            Err(VulkanExecutionContractError::PartitionDemandMismatch)
        );
    }

    #[test]
    fn predictive_demand_cannot_enter_exact_physical_island() {
        let mut submission = two_block_submission();
        submission.source_demands[2].authority = VulkanDemandAuthority::PredictiveHint;
        assert_eq!(
            validate_island_submission(&submission),
            Err(VulkanExecutionContractError::NonExactDemand { plan_slot: 3 })
        );
    }

    #[test]
    fn source_readers_cannot_exceed_logical_blocks() {
        let mut submission = two_block_submission();
        submission.source_reader_count = 3;
        assert_eq!(
            validate_island_submission(&submission),
            Err(VulkanExecutionContractError::ExcessSourceReaderCount)
        );
    }

    fn output_session() -> VulkanOutputSession {
        VulkanOutputSession {
            residency: VulkanOutputResidency::PersistentSegmented,
            math: VulkanOutputMath::ExactF32,
            hidden_size: 128,
            vocabulary_size: 10,
            row_bytes: 18,
            packed_output_head_bytes: 180,
            resident_packed_bytes: 180,
            working_bytes: 4096,
            required_device_bytes: 4276,
            selection_topk_width: 4,
            trace_topk_width: 8,
            asynchronous_trace: true,
            warden_approved_approximate_math: false,
            segments: vec![
                VulkanOutputSegment {
                    first_row: 0,
                    row_count: 6,
                    source_offset_bytes: 0,
                    source_bytes: 108,
                },
                VulkanOutputSegment {
                    first_row: 6,
                    row_count: 4,
                    source_offset_bytes: 108,
                    source_bytes: 72,
                },
            ],
        }
    }

    #[test]
    fn exact_output_separates_fast_selection_from_async_rich_trace() {
        validate_output_session(&output_session()).unwrap();
    }

    #[test]
    fn rich_trace_cannot_extend_the_token_dependency_chain() {
        let mut session = output_session();
        session.asynchronous_trace = false;
        assert_eq!(
            validate_output_session(&session),
            Err(VulkanExecutionContractError::RichTraceWouldBlockToken)
        );
    }

    #[test]
    fn approximate_output_requires_explicit_warden_approval() {
        let mut session = output_session();
        session.math = VulkanOutputMath::WardenQualifiedApproximate;
        assert_eq!(
            validate_output_session(&session),
            Err(VulkanExecutionContractError::ApproximateOutputNotApproved)
        );
    }
}
