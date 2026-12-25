//! Qwen adapter for the persistent Vulkan session port.
//!
//! Exact streamed body islands retain stricter demand validation, while the
//! surrounding embedding/output/observation stages share the same batched
//! native executor boundary. Physical promotion remains a separate gate.

use lokai_backend_vulkan::execution::{
    validate_island_source_plan, validate_output_session, validate_submission_batch,
    VulkanDemandAuthority, VulkanExecutionPort, VulkanExecutionStage, VulkanIslandCompletion,
    VulkanIslandSourcePlan, VulkanIslandSubmission, VulkanLifecycleAttribution,
    VulkanOutputSession, VulkanOutputTraceReceipt, VulkanSourceDemand, VulkanStageSubmission,
    VulkanSubmission,
};
use lokai_runtime_core::{
    Completion, DemandAuthority, DispatchedWork, LifecycleAttribution, NativeExecutor, NodeId,
    WardenInput, WorkKind,
};
use std::collections::BTreeMap;
use std::fmt;

use crate::{vulkan_session::QwenVulkanSessionPlan, QwenVulkanOutputPlan};

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingSubmission {
    node_id: NodeId,
    token_ordinal: u64,
    logical_blocks: u16,
    source_bytes: u64,
    maximum_working_bytes: u64,
    requires_device_event: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DenseVulkanIslandAdapterError {
    SubmissionIdOverflow,
    DuplicateSubmissionId(u64),
    MissingExactIsland,
    BlockCountOverflow,
    SourceByteOverflow,
    AttributionOverflow,
    UnknownCompletion(u64),
    MissingDeviceCompletionEvent(u64),
    CompletionBlockMismatch {
        submission_id: u64,
        expected: u16,
        actual: u16,
    },
    CompletionSourceMismatch {
        submission_id: u64,
        expected: u64,
        actual: u64,
    },
    WorkingSetExceeded {
        submission_id: u64,
        maximum: u64,
        actual: u64,
    },
    CompletionTokenMismatch {
        expected: u64,
        actual: u64,
    },
    MissingOutputContract,
    OutputModeMismatch,
    OutputWorkingSetExceedsSession {
        session_bytes: u64,
        output_bytes: u64,
    },
    InvalidSelectionWidth {
        expected: usize,
        ids: usize,
        logits: usize,
    },
    AcceptedTokenMismatch,
    InvalidTraceReceipt,
    Backend(String),
}

impl fmt::Display for DenseVulkanIslandAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DenseVulkanIslandAdapterError {}

/// Model-owned bridge from Qwen work identities to one persistent Vulkan
/// resource owner. Construction alone is not a production-readiness claim;
/// the concrete port must physically prove every admitted stage.
pub struct DenseVulkanIslandAdapter<P> {
    port: P,
    next_submission_id: u64,
    maximum_working_bytes: u64,
    source_reader_count: u16,
    output_session: Option<VulkanOutputSession>,
    pending: BTreeMap<u64, PendingSubmission>,
}

impl<P> DenseVulkanIslandAdapter<P>
where
    P: VulkanExecutionPort,
{
    pub fn new(port: P, maximum_working_bytes: u64) -> Self {
        Self::with_source_reader_count(port, maximum_working_bytes, 1)
    }

    pub fn with_source_reader_count(
        port: P,
        maximum_working_bytes: u64,
        source_reader_count: u16,
    ) -> Self {
        Self {
            port,
            next_submission_id: 1,
            maximum_working_bytes,
            source_reader_count,
            output_session: None,
            pending: BTreeMap::new(),
        }
    }

    /// Bind the adapter to the exact Phase-A/hardware admitted session plan.
    /// The adapter never recomputes or raises either physical bound.
    pub fn from_session_plan(port: P, plan: &QwenVulkanSessionPlan) -> Self {
        Self::with_source_reader_count(port, plan.required_device_bytes, plan.source_reader_count)
    }

    /// Bind body and output ownership to the same Phase-A/hardware admission.
    /// This is the complete-token constructor used by an installed Vulkan
    /// path; body-only constructors intentionally cannot produce Warden input.
    pub fn from_output_plan(
        mut port: P,
        session_plan: &QwenVulkanSessionPlan,
        output_plan: &QwenVulkanOutputPlan,
    ) -> Result<Self, DenseVulkanIslandAdapterError> {
        if session_plan.output_head_mode != output_plan.mode {
            return Err(DenseVulkanIslandAdapterError::OutputModeMismatch);
        }
        if output_plan.required_device_bytes > session_plan.required_device_bytes {
            return Err(
                DenseVulkanIslandAdapterError::OutputWorkingSetExceedsSession {
                    session_bytes: session_plan.required_device_bytes,
                    output_bytes: output_plan.required_device_bytes,
                },
            );
        }
        let output_session = output_plan
            .execution_session()
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        validate_output_session(&output_session)
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        port.configure_output(&output_session)
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        let mut adapter = Self::from_session_plan(port, session_plan);
        adapter.output_session = Some(output_session);
        Ok(adapter)
    }

    pub fn port(&self) -> &P {
        &self.port
    }

    pub fn port_mut(&mut self) -> &mut P {
        &mut self.port
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn into_port(self) -> P {
        self.port
    }

    pub fn submit_islands(
        &mut self,
        work: &[DispatchedWork],
    ) -> Result<(), DenseVulkanIslandAdapterError> {
        self.submit_work(work)
    }

    fn submit_work(
        &mut self,
        work: &[DispatchedWork],
    ) -> Result<(), DenseVulkanIslandAdapterError> {
        let prepared = self.prepare_submissions(work)?;
        let submissions = prepared
            .iter()
            .map(|(submission, _)| submission.clone())
            .collect::<Vec<_>>();
        validate_submission_batch(&submissions)
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        if let Err(error) = self.port.submit(&submissions) {
            let _ = self.port.cancel_all();
            self.pending.clear();
            return Err(DenseVulkanIslandAdapterError::Backend(error.to_string()));
        }
        for (submission, pending) in prepared {
            let submission_id = submission.submission_id();
            self.pending.insert(submission_id, pending);
            self.next_submission_id = submission_id
                .checked_add(1)
                .ok_or(DenseVulkanIslandAdapterError::SubmissionIdOverflow)?;
        }
        Ok(())
    }

    pub fn wait_next(&mut self) -> Result<Completion, DenseVulkanIslandAdapterError> {
        let completion = self
            .port
            .wait_next()
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        self.accept_completion(completion)
    }

    pub fn cancel_all(&mut self) -> Result<(), DenseVulkanIslandAdapterError> {
        self.port
            .cancel_all()
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        self.pending.clear();
        Ok(())
    }

    pub fn warden_input(
        &mut self,
        token_ordinal: u64,
    ) -> Result<WardenInput, DenseVulkanIslandAdapterError> {
        let output_session = self
            .output_session
            .as_ref()
            .ok_or(DenseVulkanIslandAdapterError::MissingOutputContract)?;
        self.port
            .execute_token_output(token_ordinal)
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        let observation = self
            .port
            .token_observation(token_ordinal)
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        if observation.token_ordinal != token_ordinal {
            return Err(DenseVulkanIslandAdapterError::CompletionTokenMismatch {
                expected: token_ordinal,
                actual: observation.token_ordinal,
            });
        }
        let expected = usize::try_from(output_session.selection_topk_width).map_err(|_| {
            DenseVulkanIslandAdapterError::InvalidSelectionWidth {
                expected: usize::MAX,
                ids: observation.topk_token_ids.len(),
                logits: observation.topk_logit_bits.len(),
            }
        })?;
        if observation.topk_token_ids.len() != expected
            || observation.topk_logit_bits.len() != expected
        {
            return Err(DenseVulkanIslandAdapterError::InvalidSelectionWidth {
                expected,
                ids: observation.topk_token_ids.len(),
                logits: observation.topk_logit_bits.len(),
            });
        }
        if observation.topk_token_ids.first().copied() != Some(observation.accepted_token_id) {
            return Err(DenseVulkanIslandAdapterError::AcceptedTokenMismatch);
        }
        Ok(WardenInput {
            token_ordinal: observation.token_ordinal,
            accepted_token_id: observation.accepted_token_id,
            topk_token_ids: observation.topk_token_ids,
            topk_logit_bits: observation.topk_logit_bits,
            tensor_wobble_bits: observation.tensor_wobble_bits,
            stop_token: observation.stop_token,
        })
    }

    /// This only drains backend receipts for trace work that was already
    /// enqueued. It is intentionally outside `warden_input`, so top-k 256
    /// capture cannot become a token-selection synchronization point.
    pub fn take_output_trace_receipts(
        &mut self,
    ) -> Result<Vec<VulkanOutputTraceReceipt>, DenseVulkanIslandAdapterError> {
        let output_session = self
            .output_session
            .as_ref()
            .ok_or(DenseVulkanIslandAdapterError::MissingOutputContract)?;
        let receipts = self
            .port
            .take_output_trace_receipts()
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
        if receipts.iter().any(|receipt| {
            receipt.trace_topk_width != output_session.trace_topk_width
                || receipt.enqueue_event_id == 0
        }) {
            return Err(DenseVulkanIslandAdapterError::InvalidTraceReceipt);
        }
        Ok(receipts)
    }

    fn prepare_submissions(
        &self,
        work: &[DispatchedWork],
    ) -> Result<Vec<(VulkanSubmission, PendingSubmission)>, DenseVulkanIslandAdapterError> {
        let mut next = self.next_submission_id;
        let mut prepared = Vec::with_capacity(work.len());
        for item in work {
            if self.pending.contains_key(&next)
                || prepared
                    .iter()
                    .any(|(submission, _): &(VulkanSubmission, PendingSubmission)| {
                        submission.submission_id() == next
                    })
            {
                return Err(DenseVulkanIslandAdapterError::DuplicateSubmissionId(next));
            }
            let (submission, logical_blocks, source_bytes, requires_device_event) = if item
                .node
                .kind
                == WorkKind::ModelBlockBody
            {
                if item.node.source.is_some()
                    || item.node.source_demands.is_empty()
                    || item.node.source_demand_block_counts.is_empty()
                {
                    return Err(DenseVulkanIslandAdapterError::MissingExactIsland);
                }
                let logical_blocks = u16::try_from(item.node.source_demand_block_counts.len())
                    .map_err(|_| DenseVulkanIslandAdapterError::BlockCountOverflow)?;
                let source_reader_count = self.source_reader_count.min(logical_blocks);
                let source_bytes = item
                    .node
                    .source_demands
                    .iter()
                    .try_fold(0u64, |total, demand| total.checked_add(demand.source_bytes))
                    .ok_or(DenseVulkanIslandAdapterError::SourceByteOverflow)?;
                (
                    VulkanSubmission::ExactIsland(VulkanIslandSubmission {
                        submission_id: next,
                        token_ordinal: item.node.token_ordinal,
                        first_block_ordinal: item.node.block_ordinal,
                        priority: item.node.priority,
                        source_demands: item
                            .node
                            .source_demands
                            .iter()
                            .map(vulkan_source)
                            .collect(),
                        source_demand_block_counts: item.node.source_demand_block_counts.clone(),
                        source_reader_count,
                        maximum_working_bytes: self.maximum_working_bytes,
                    }),
                    logical_blocks,
                    source_bytes,
                    true,
                )
            } else {
                if !item.node.source_demands.is_empty()
                    || !item.node.source_demand_block_counts.is_empty()
                {
                    return Err(DenseVulkanIslandAdapterError::MissingExactIsland);
                }
                let source = item.node.source.as_ref().map(vulkan_source);
                let source_bytes = source.as_ref().map_or(0, |value| value.source_bytes);
                (
                    VulkanSubmission::Stage(VulkanStageSubmission {
                        submission_id: next,
                        token_ordinal: item.node.token_ordinal,
                        block_ordinal: item.node.block_ordinal,
                        group_ordinal: item.node.group_ordinal,
                        priority: item.node.priority,
                        stage: stage(item.node.kind),
                        source,
                        maximum_working_bytes: self.maximum_working_bytes,
                    }),
                    0,
                    source_bytes,
                    requires_device_event(item.node.kind),
                )
            };
            prepared.push((
                submission,
                PendingSubmission {
                    node_id: item.node.id,
                    token_ordinal: item.node.token_ordinal,
                    logical_blocks,
                    source_bytes,
                    maximum_working_bytes: self.maximum_working_bytes,
                    requires_device_event,
                },
            ));
            next = next
                .checked_add(1)
                .ok_or(DenseVulkanIslandAdapterError::SubmissionIdOverflow)?;
        }
        Ok(prepared)
    }

    fn prepare_source_plans(
        &self,
        work: &[DispatchedWork],
    ) -> Result<Vec<VulkanIslandSourcePlan>, DenseVulkanIslandAdapterError> {
        work.iter()
            .filter(|item| item.node.kind == WorkKind::ModelBlockBody)
            .map(|item| {
                if item.node.source.is_some()
                    || item.node.source_demands.is_empty()
                    || item.node.source_demand_block_counts.is_empty()
                {
                    return Err(DenseVulkanIslandAdapterError::MissingExactIsland);
                }
                let plan = VulkanIslandSourcePlan {
                    token_ordinal: item.node.token_ordinal,
                    first_block_ordinal: item.node.block_ordinal,
                    source_demands: item.node.source_demands.iter().map(vulkan_source).collect(),
                    source_demand_block_counts: item.node.source_demand_block_counts.clone(),
                    source_reader_count: self.source_reader_count.min(
                        u16::try_from(item.node.source_demand_block_counts.len())
                            .map_err(|_| DenseVulkanIslandAdapterError::BlockCountOverflow)?,
                    ),
                    maximum_working_bytes: self.maximum_working_bytes,
                };
                validate_island_source_plan(&plan)
                    .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))?;
                Ok(plan)
            })
            .collect()
    }

    fn accept_completion(
        &mut self,
        completion: VulkanIslandCompletion,
    ) -> Result<Completion, DenseVulkanIslandAdapterError> {
        let pending = self.pending.get(&completion.submission_id).ok_or(
            DenseVulkanIslandAdapterError::UnknownCompletion(completion.submission_id),
        )?;
        if completion.ok && pending.requires_device_event && completion.completion_event_id == 0 {
            return Err(DenseVulkanIslandAdapterError::MissingDeviceCompletionEvent(
                completion.submission_id,
            ));
        }
        if completion.ok && completion.logical_blocks_committed != pending.logical_blocks {
            return Err(DenseVulkanIslandAdapterError::CompletionBlockMismatch {
                submission_id: completion.submission_id,
                expected: pending.logical_blocks,
                actual: completion.logical_blocks_committed,
            });
        }
        if completion.ok && completion.source_bytes != pending.source_bytes {
            return Err(DenseVulkanIslandAdapterError::CompletionSourceMismatch {
                submission_id: completion.submission_id,
                expected: pending.source_bytes,
                actual: completion.source_bytes,
            });
        }
        if completion.peak_owned_vulkan_bytes > pending.maximum_working_bytes {
            return Err(DenseVulkanIslandAdapterError::WorkingSetExceeded {
                submission_id: completion.submission_id,
                maximum: pending.maximum_working_bytes,
                actual: completion.peak_owned_vulkan_bytes,
            });
        }
        let pending = self
            .pending
            .remove(&completion.submission_id)
            .expect("completion identity was verified above");
        let _token_ordinal = pending.token_ordinal;
        Ok(Completion {
            node_id: pending.node_id,
            ok: completion.ok,
            source_bytes: completion.source_bytes,
            device_bytes: completion.peak_owned_vulkan_bytes,
            source_cache_hit: None,
            attribution: attribution(completion.attribution)?,
        })
    }
}

impl<P> NativeExecutor for DenseVulkanIslandAdapter<P>
where
    P: VulkanExecutionPort,
{
    type Error = DenseVulkanIslandAdapterError;

    fn prepare_token(&mut self, work: &[DispatchedWork]) -> Result<(), Self::Error> {
        let plans = self.prepare_source_plans(work)?;
        self.port
            .prepare_token_sources(&plans)
            .map_err(|error| DenseVulkanIslandAdapterError::Backend(error.to_string()))
    }

    fn submit(&mut self, work: &[DispatchedWork]) -> Result<(), Self::Error> {
        self.submit_work(work)
    }

    fn wait_next(&mut self) -> Result<Completion, Self::Error> {
        DenseVulkanIslandAdapter::wait_next(self)
    }

    fn cancel_all(&mut self) -> Result<(), Self::Error> {
        DenseVulkanIslandAdapter::cancel_all(self)
    }

    fn warden_input(&mut self, token_ordinal: u64) -> Result<WardenInput, Self::Error> {
        DenseVulkanIslandAdapter::warden_input(self, token_ordinal)
    }
}

fn vulkan_source(source: &lokai_runtime_core::SourceDemand) -> VulkanSourceDemand {
    VulkanSourceDemand {
        identity_sha256: source.identity_sha256,
        plan_slot: source.plan_slot,
        source_bytes: source.source_bytes,
        authority: match source.authority {
            DemandAuthority::Exact => VulkanDemandAuthority::Exact,
            DemandAuthority::PredictiveHint => VulkanDemandAuthority::PredictiveHint,
        },
    }
}

fn stage(kind: WorkKind) -> VulkanExecutionStage {
    match kind {
        WorkKind::SourceRead => VulkanExecutionStage::SourceRead,
        WorkKind::PayloadPrepare => VulkanExecutionStage::PayloadPrepare,
        WorkKind::HostToDevice => VulkanExecutionStage::HostToDevice,
        WorkKind::TokenEmbedding => VulkanExecutionStage::TokenEmbedding,
        WorkKind::LinearMixer => VulkanExecutionStage::LinearMixer,
        WorkKind::FullAttention => VulkanExecutionStage::FullAttention,
        WorkKind::DenseProjection => VulkanExecutionStage::DenseProjection,
        WorkKind::DenseFfnGateUp => VulkanExecutionStage::DenseFfnGateUp,
        WorkKind::GatedActivation => VulkanExecutionStage::GatedActivation,
        WorkKind::DenseFfnDown => VulkanExecutionStage::DenseFfnDown,
        WorkKind::ResidualAdd => VulkanExecutionStage::ResidualAdd,
        WorkKind::Normalization => VulkanExecutionStage::Normalization,
        WorkKind::OutputHead => VulkanExecutionStage::OutputHead,
        WorkKind::DeviceTopK => VulkanExecutionStage::DeviceTopK,
        WorkKind::DeviceToHost => VulkanExecutionStage::DeviceToHost,
        WorkKind::TraceEmit => VulkanExecutionStage::TraceEmit,
        WorkKind::ModelBlockBody => unreachable!("model body is an exact island"),
    }
}

fn requires_device_event(kind: WorkKind) -> bool {
    !matches!(
        kind,
        WorkKind::SourceRead | WorkKind::PayloadPrepare | WorkKind::TraceEmit
    )
}

fn attribution(
    value: VulkanLifecycleAttribution,
) -> Result<LifecycleAttribution, DenseVulkanIslandAdapterError> {
    let payload_prepare_ns = value
        .mapped_flush_ns
        .checked_add(value.program_build_ns)
        .ok_or(DenseVulkanIslandAdapterError::AttributionOverflow)?;
    let other_native_ns = value
        .queue_submit_ns
        .checked_add(value.other_native_ns)
        .ok_or(DenseVulkanIslandAdapterError::AttributionOverflow)?;
    Ok(LifecycleAttribution {
        source_read_ns: value.source_read_ns,
        payload_prepare_ns,
        body_compute_ns: value.body_compute_ns,
        output_head_ns: value.output_ns,
        synchronization_wait_ns: value.completion_wait_ns,
        other_native_ns,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_backend_vulkan::execution::{
        VulkanIslandCompletion, VulkanOutputSession, VulkanOutputTraceReceipt,
        VulkanTokenObservation,
    };
    use lokai_runtime_core::{ResourceClass, SourceDemand, WorkNode};
    use std::collections::VecDeque;

    #[derive(Default)]
    struct Port {
        prepared: Vec<VulkanIslandSourcePlan>,
        submitted: Vec<VulkanSubmission>,
        completions: VecDeque<VulkanIslandCompletion>,
        cancelled: bool,
        output_session: Option<VulkanOutputSession>,
        trace_receipts: Vec<VulkanOutputTraceReceipt>,
    }

    impl VulkanExecutionPort for Port {
        type Error = &'static str;

        fn configure_output(&mut self, session: &VulkanOutputSession) -> Result<(), Self::Error> {
            validate_output_session(session).map_err(|_| "invalid output session")?;
            self.output_session = Some(session.clone());
            Ok(())
        }

        fn prepare_token_sources(
            &mut self,
            plans: &[VulkanIslandSourcePlan],
        ) -> Result<(), Self::Error> {
            self.prepared.extend_from_slice(plans);
            Ok(())
        }

        fn submit(&mut self, submissions: &[VulkanSubmission]) -> Result<(), Self::Error> {
            self.submitted.extend_from_slice(submissions);
            for submission in submissions {
                let (submission_id, logical_blocks_committed, source_bytes) = match submission {
                    VulkanSubmission::Stage(value) => (
                        value.submission_id,
                        0,
                        value
                            .source
                            .as_ref()
                            .map_or(0, |source| source.source_bytes),
                    ),
                    VulkanSubmission::ExactIsland(value) => (
                        value.submission_id,
                        value.source_demand_block_counts.len() as u16,
                        value
                            .source_demands
                            .iter()
                            .map(|demand| demand.source_bytes)
                            .sum(),
                    ),
                };
                self.completions.push_back(VulkanIslandCompletion {
                    submission_id,
                    ok: true,
                    completion_event_id: 100 + submission_id,
                    logical_blocks_committed,
                    source_bytes,
                    peak_owned_vulkan_bytes: 224 * 1024 * 1024,
                    attribution: VulkanLifecycleAttribution {
                        source_read_ns: 2,
                        body_compute_ns: 11,
                        completion_wait_ns: 3,
                        ..Default::default()
                    },
                });
            }
            Ok(())
        }

        fn wait_next(&mut self) -> Result<VulkanIslandCompletion, Self::Error> {
            self.completions.pop_front().ok_or("empty")
        }

        fn cancel_all(&mut self) -> Result<(), Self::Error> {
            self.cancelled = true;
            self.completions.clear();
            Ok(())
        }

        fn execute_token_output(&mut self, token_ordinal: u64) -> Result<(), Self::Error> {
            let session = self
                .output_session
                .as_ref()
                .ok_or("output not configured")?;
            self.trace_receipts.push(VulkanOutputTraceReceipt {
                token_ordinal,
                trace_topk_width: session.trace_topk_width,
                enqueue_event_id: 700 + token_ordinal,
                emitted_bytes: u64::from(session.trace_topk_width) * 8,
            });
            Ok(())
        }

        fn token_observation(
            &mut self,
            token_ordinal: u64,
        ) -> Result<VulkanTokenObservation, Self::Error> {
            Ok(VulkanTokenObservation {
                token_ordinal,
                accepted_token_id: 846,
                topk_token_ids: vec![846, 8678],
                topk_logit_bits: vec![1.0f32.to_bits(), 0.5f32.to_bits()],
                tensor_wobble_bits: 0.0f32.to_bits(),
                stop_token: false,
            })
        }

        fn take_output_trace_receipts(
            &mut self,
        ) -> Result<Vec<VulkanOutputTraceReceipt>, Self::Error> {
            Ok(std::mem::take(&mut self.trace_receipts))
        }
    }

    fn demand(slot: u64) -> SourceDemand {
        SourceDemand {
            identity_sha256: [slot as u8; 32],
            plan_slot: slot,
            source_bytes: 4096,
            authority: DemandAuthority::Exact,
        }
    }

    fn island(id: u64) -> DispatchedWork {
        DispatchedWork {
            node: WorkNode {
                id: NodeId(id),
                token_ordinal: 3,
                block_ordinal: 8,
                group_ordinal: 4,
                kind: WorkKind::ModelBlockBody,
                resource: ResourceClass::Compute,
                priority: 0,
                dependencies: vec![],
                source: None,
                source_demands: vec![demand(1), demand(2), demand(3), demand(4)],
                source_demand_block_counts: vec![2, 2],
            },
        }
    }

    fn stage_work(id: u64, kind: WorkKind) -> DispatchedWork {
        DispatchedWork {
            node: WorkNode {
                id: NodeId(id),
                token_ordinal: 3,
                block_ordinal: 64,
                group_ordinal: 30_003,
                kind,
                resource: ResourceClass::Compute,
                priority: 1,
                dependencies: vec![],
                source: None,
                source_demands: vec![],
                source_demand_block_counts: vec![],
            },
        }
    }

    #[test]
    fn exact_two_block_node_maps_to_one_physical_vulkan_submission() {
        let mut adapter = DenseVulkanIslandAdapter::new(Port::default(), 256 * 1024 * 1024);
        adapter.submit_islands(&[island(7)]).unwrap();
        assert_eq!(adapter.pending_count(), 1);
        assert_eq!(adapter.port().submitted.len(), 1);
        let VulkanSubmission::ExactIsland(submission) = &adapter.port().submitted[0] else {
            panic!("expected exact island")
        };
        assert_eq!(submission.first_block_ordinal, 8);
        assert_eq!(submission.source_demand_block_counts, [2, 2]);

        let completion = adapter.wait_next().unwrap();
        assert_eq!(completion.node_id, NodeId(7));
        assert_eq!(completion.source_bytes, 16_384);
        assert_eq!(completion.attribution.body_compute_ns, 11);
        assert_eq!(completion.attribution.synchronization_wait_ns, 3);
        assert_eq!(adapter.pending_count(), 0);

        assert_eq!(
            adapter.warden_input(3),
            Err(DenseVulkanIslandAdapterError::MissingOutputContract)
        );
    }

    fn output_plan() -> QwenVulkanOutputPlan {
        crate::plan_qwen_vulkan_output(
            crate::VulkanOutputHeadMode::PersistentSegmented,
            &crate::QwenVulkanOutputRequest {
                hidden_size: 5_120,
                vocabulary_size: 248_320,
                quant_block_width: 128,
                quant_block_bytes: 18,
                maximum_segment_bytes: 32 << 20,
                maximum_dispatch_rows: 65_535,
                selection_topk_width: 2,
                topk_width: 256,
                topk_rows_per_group: 256,
                asynchronous_trace: true,
                activation_mode: crate::VulkanOutputActivationMode::ExactF32,
                warden_approved_approximate_math: false,
            },
        )
        .unwrap()
    }

    fn admitted_session_plan() -> QwenVulkanSessionPlan {
        use crate::vulkan_session::{VulkanOutputHeadMode, VulkanRecurrentStateMode};
        QwenVulkanSessionPlan {
            recurrent_state_mode: VulkanRecurrentStateMode::Persistent,
            output_head_mode: VulkanOutputHeadMode::PersistentSegmented,
            source_reader_count: 2,
            required_host_bytes: 32 * 1024 * 1024,
            required_device_bytes: 582_860_608,
            maximum_single_allocation_bytes: 56_623_104,
            admitted_host_budget_bytes: 1_577_480_192,
            admitted_device_budget_bytes: 805_306_368,
            exact_math: true,
        }
    }

    #[test]
    fn complete_token_adapter_binds_output_and_keeps_rich_trace_off_warden_path() {
        let port = Port::default();
        let mut adapter = DenseVulkanIslandAdapter::from_output_plan(
            port,
            &admitted_session_plan(),
            &output_plan(),
        )
        .unwrap();
        let observation = adapter.warden_input(3).unwrap();
        assert_eq!(observation.accepted_token_id, 846);
        assert_eq!(observation.topk_token_ids, [846, 8678]);
        assert_eq!(
            adapter
                .port()
                .output_session
                .as_ref()
                .unwrap()
                .selection_topk_width,
            2
        );
        assert_eq!(
            adapter
                .port()
                .output_session
                .as_ref()
                .unwrap()
                .trace_topk_width,
            256
        );
        let receipts = adapter.take_output_trace_receipts().unwrap();
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0].enqueue_event_id, 703);
    }

    #[test]
    fn admitted_session_plan_controls_working_set_and_source_readers() {
        let plan = admitted_session_plan();
        let mut adapter = DenseVulkanIslandAdapter::from_session_plan(Port::default(), &plan);
        adapter.submit_islands(&[island(7)]).unwrap();
        let VulkanSubmission::ExactIsland(submission) = &adapter.port().submitted[0] else {
            panic!("expected exact island")
        };
        assert_eq!(submission.source_reader_count, 2);
        assert_eq!(submission.maximum_working_bytes, 582_860_608);
    }

    #[test]
    fn native_executor_exposes_future_exact_islands_for_prefetch_without_dispatch() {
        let mut first = island(7);
        first.node.block_ordinal = 0;
        let mut second = island(8);
        second.node.block_ordinal = 2;
        second.node.dependencies = vec![first.node.id];
        second.node.source_demands = vec![demand(5), demand(6), demand(7), demand(8)];

        let mut adapter = DenseVulkanIslandAdapter::with_source_reader_count(
            Port::default(),
            256 * 1024 * 1024,
            2,
        );
        NativeExecutor::prepare_token(&mut adapter, &[first, second]).unwrap();

        assert_eq!(adapter.port().prepared.len(), 2);
        assert_eq!(adapter.port().prepared[0].first_block_ordinal, 0);
        assert_eq!(adapter.port().prepared[1].first_block_ordinal, 2);
        assert_eq!(adapter.port().prepared[1].source_demands[0].plan_slot, 5);
        assert!(adapter.port().submitted.is_empty());
        assert_eq!(adapter.pending_count(), 0);
    }

    #[test]
    fn native_executor_maps_output_lifecycle_stage() {
        let mut adapter = DenseVulkanIslandAdapter::new(Port::default(), 256 * 1024 * 1024);
        NativeExecutor::submit(&mut adapter, &[stage_work(7, WorkKind::OutputHead)]).unwrap();
        let VulkanSubmission::Stage(submission) = &adapter.port().submitted[0] else {
            panic!("expected stage submission")
        };
        assert_eq!(submission.stage, VulkanExecutionStage::OutputHead);
        assert_eq!(adapter.wait_next().unwrap().node_id, NodeId(7));
    }

    #[test]
    fn malformed_body_work_fails_closed_before_port_submission() {
        let mut work = island(7);
        work.node.source_demands.clear();
        work.node.source_demand_block_counts.clear();
        let mut adapter = DenseVulkanIslandAdapter::new(Port::default(), 256 * 1024 * 1024);
        assert_eq!(
            adapter.submit_islands(&[work]).unwrap_err(),
            DenseVulkanIslandAdapterError::MissingExactIsland
        );
        assert!(adapter.port().submitted.is_empty());
    }

    #[test]
    fn completion_with_wrong_block_count_remains_pending() {
        let mut adapter = DenseVulkanIslandAdapter::new(Port::default(), 256 * 1024 * 1024);
        adapter.submit_islands(&[island(7)]).unwrap();
        adapter.port_mut().completions[0].logical_blocks_committed = 1;
        assert_eq!(
            adapter.wait_next().unwrap_err(),
            DenseVulkanIslandAdapterError::CompletionBlockMismatch {
                submission_id: 1,
                expected: 2,
                actual: 1,
            }
        );
        assert_eq!(adapter.pending_count(), 1);
    }

    #[test]
    fn completion_over_working_set_bound_fails_closed() {
        let mut adapter = DenseVulkanIslandAdapter::new(Port::default(), 256 * 1024 * 1024);
        adapter.submit_islands(&[island(7)]).unwrap();
        adapter.port_mut().completions[0].peak_owned_vulkan_bytes = 257 * 1024 * 1024;
        assert!(matches!(
            adapter.wait_next().unwrap_err(),
            DenseVulkanIslandAdapterError::WorkingSetExceeded { .. }
        ));
        assert_eq!(adapter.pending_count(), 1);
    }

    #[test]
    fn cancellation_releases_pending_identity() {
        let mut adapter = DenseVulkanIslandAdapter::new(Port::default(), 256 * 1024 * 1024);
        adapter.submit_islands(&[island(7)]).unwrap();
        adapter.cancel_all().unwrap();
        assert_eq!(adapter.pending_count(), 0);
        assert!(adapter.port().cancelled);
    }
}
