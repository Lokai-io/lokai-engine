//! Qwen scheduler adapter for a model-independent CUDA execution port.
//!
//! This module owns the mapping from Qwen/runtime-core work identities to the
//! backend contract. It contains no CUDA simulation and makes no production
//! readiness claim; a physical port must supply the actual streams, events,
//! tensor state, Warden observations, and lifecycle attribution.

use lokai_backend_cuda::execution::{
    validate_submission_batch, CudaCompletion, CudaCompletionScope, CudaDemandAuthority,
    CudaExecutionPort, CudaExecutionStage, CudaLifecycleAttribution, CudaSourceDemand,
    CudaSubmission,
};
use lokai_runtime_core::{
    Completion, DemandAuthority, DispatchedWork, LifecycleAttribution, NativeExecutor, NodeId,
    WardenInput, WorkKind,
};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingNode {
    node_id: NodeId,
    requires_device_event: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DenseCudaExecutorError {
    SubmissionIdOverflow,
    DuplicateSubmissionId(u64),
    UnknownCompletion(u64),
    MissingDeviceCompletionEvent(u64),
    CompletionTokenMismatch { expected: u64, actual: u64 },
    Backend(String),
}

impl fmt::Display for DenseCudaExecutorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DenseCudaExecutorError {}

/// Qwen-owned adapter between the runtime scheduler and physical CUDA port.
pub struct DenseCudaExecutor<P> {
    port: P,
    next_submission_id: u64,
    pending: BTreeMap<u64, PendingNode>,
}

impl<P> DenseCudaExecutor<P> {
    pub fn new(port: P) -> Self {
        Self {
            port,
            next_submission_id: 1,
            pending: BTreeMap::new(),
        }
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

    fn prepare_submissions(
        &self,
        work: &[DispatchedWork],
    ) -> Result<Vec<(CudaSubmission, PendingNode)>, DenseCudaExecutorError> {
        let mut next = self.next_submission_id;
        let mut prepared = Vec::with_capacity(work.len());
        for item in work {
            if self.pending.contains_key(&next)
                || prepared
                    .iter()
                    .any(|(submission, _): &(CudaSubmission, PendingNode)| {
                        submission.submission_id == next
                    })
            {
                return Err(DenseCudaExecutorError::DuplicateSubmissionId(next));
            }
            let submission = CudaSubmission {
                submission_id: next,
                token_ordinal: item.node.token_ordinal,
                block_ordinal: item.node.block_ordinal,
                group_ordinal: item.node.group_ordinal,
                priority: item.node.priority,
                stage: stage(item.node.kind),
                completion_scope: if item.node.source_demands.is_empty() {
                    CudaCompletionScope::Node
                } else {
                    CudaCompletionScope::StreamedBlockIsland
                },
                source: item.node.source.as_ref().map(|source| CudaSourceDemand {
                    identity_sha256: source.identity_sha256,
                    plan_slot: source.plan_slot,
                    source_bytes: source.source_bytes,
                    authority: match source.authority {
                        DemandAuthority::Exact => CudaDemandAuthority::Exact,
                        DemandAuthority::PredictiveHint => CudaDemandAuthority::PredictiveHint,
                    },
                }),
                source_demands: item
                    .node
                    .source_demands
                    .iter()
                    .map(|source| CudaSourceDemand {
                        identity_sha256: source.identity_sha256,
                        plan_slot: source.plan_slot,
                        source_bytes: source.source_bytes,
                        authority: match source.authority {
                            DemandAuthority::Exact => CudaDemandAuthority::Exact,
                            DemandAuthority::PredictiveHint => CudaDemandAuthority::PredictiveHint,
                        },
                    })
                    .collect(),
                source_demand_block_counts: item.node.source_demand_block_counts.clone(),
            };
            prepared.push((
                submission,
                PendingNode {
                    node_id: item.node.id,
                    requires_device_event: requires_device_event(item.node.kind),
                },
            ));
            next = next
                .checked_add(1)
                .ok_or(DenseCudaExecutorError::SubmissionIdOverflow)?;
        }
        Ok(prepared)
    }
}

impl<P> NativeExecutor for DenseCudaExecutor<P>
where
    P: CudaExecutionPort,
{
    type Error = DenseCudaExecutorError;

    fn submit(&mut self, work: &[DispatchedWork]) -> Result<(), Self::Error> {
        let prepared = self.prepare_submissions(work)?;
        let submissions: Vec<_> = prepared
            .iter()
            .map(|(submission, _)| submission.clone())
            .collect();
        validate_submission_batch(&submissions)
            .map_err(|error| DenseCudaExecutorError::Backend(error.to_string()))?;
        self.port
            .submit(&submissions)
            .map_err(|error| DenseCudaExecutorError::Backend(error.to_string()))?;

        for (submission, pending) in prepared {
            self.pending.insert(submission.submission_id, pending);
            self.next_submission_id = submission
                .submission_id
                .checked_add(1)
                .ok_or(DenseCudaExecutorError::SubmissionIdOverflow)?;
        }
        Ok(())
    }

    fn wait_next(&mut self) -> Result<Completion, Self::Error> {
        let completion = self
            .port
            .wait_next()
            .map_err(|error| DenseCudaExecutorError::Backend(error.to_string()))?;
        self.accept_completion(completion)
    }

    fn cancel_all(&mut self) -> Result<(), Self::Error> {
        self.port
            .cancel_all()
            .map_err(|error| DenseCudaExecutorError::Backend(error.to_string()))?;
        self.pending.clear();
        Ok(())
    }

    fn warden_input(&mut self, token_ordinal: u64) -> Result<WardenInput, Self::Error> {
        let observation = self
            .port
            .token_observation(token_ordinal)
            .map_err(|error| DenseCudaExecutorError::Backend(error.to_string()))?;
        if observation.token_ordinal != token_ordinal {
            return Err(DenseCudaExecutorError::CompletionTokenMismatch {
                expected: token_ordinal,
                actual: observation.token_ordinal,
            });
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
}

impl<P> DenseCudaExecutor<P> {
    fn accept_completion(
        &mut self,
        completion: CudaCompletion,
    ) -> Result<Completion, DenseCudaExecutorError> {
        let pending = self.pending.get(&completion.submission_id).ok_or(
            DenseCudaExecutorError::UnknownCompletion(completion.submission_id),
        )?;
        if completion.ok
            && pending.requires_device_event
            && completion.completion_event_id.is_none()
        {
            return Err(DenseCudaExecutorError::MissingDeviceCompletionEvent(
                completion.submission_id,
            ));
        }
        let pending = self
            .pending
            .remove(&completion.submission_id)
            .expect("completion identity was verified above");
        Ok(Completion {
            node_id: pending.node_id,
            ok: completion.ok,
            source_bytes: completion.source_bytes,
            device_bytes: completion.device_bytes,
            source_cache_hit: completion.source_cache_hit,
            attribution: attribution(completion.attribution),
        })
    }
}

fn stage(kind: WorkKind) -> CudaExecutionStage {
    match kind {
        WorkKind::SourceRead => CudaExecutionStage::SourceRead,
        WorkKind::PayloadPrepare => CudaExecutionStage::PayloadPrepare,
        WorkKind::HostToDevice => CudaExecutionStage::HostToDevice,
        WorkKind::TokenEmbedding => CudaExecutionStage::TokenEmbedding,
        WorkKind::ModelBlockBody => CudaExecutionStage::ModelBlockBody,
        WorkKind::LinearMixer => CudaExecutionStage::LinearMixer,
        WorkKind::FullAttention => CudaExecutionStage::FullAttention,
        WorkKind::DenseProjection => CudaExecutionStage::DenseProjection,
        WorkKind::DenseFfnGateUp => CudaExecutionStage::DenseFfnGateUp,
        WorkKind::GatedActivation => CudaExecutionStage::GatedActivation,
        WorkKind::DenseFfnDown => CudaExecutionStage::DenseFfnDown,
        WorkKind::ResidualAdd => CudaExecutionStage::ResidualAdd,
        WorkKind::Normalization => CudaExecutionStage::Normalization,
        WorkKind::OutputHead => CudaExecutionStage::OutputHead,
        WorkKind::DeviceTopK => CudaExecutionStage::DeviceTopK,
        WorkKind::DeviceToHost => CudaExecutionStage::DeviceToHost,
        WorkKind::TraceEmit => CudaExecutionStage::TraceEmit,
    }
}

fn requires_device_event(kind: WorkKind) -> bool {
    !matches!(
        kind,
        WorkKind::SourceRead | WorkKind::PayloadPrepare | WorkKind::TraceEmit
    )
}

fn attribution(value: CudaLifecycleAttribution) -> LifecycleAttribution {
    LifecycleAttribution {
        source_read_ns: value.source_read_ns,
        payload_prepare_ns: value.payload_prepare_ns,
        host_to_device_ns: value.host_to_device_ns,
        body_compute_ns: value.body_compute_ns,
        output_head_ns: value.output_head_ns,
        device_to_host_ns: value.device_to_host_ns,
        synchronization_wait_ns: value.synchronization_wait_ns,
        other_native_ns: value.other_native_ns,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_backend_cuda::execution::{CudaExecutionPort, CudaTokenObservation};
    use lokai_runtime_core::{ResourceClass, WorkNode};
    use std::collections::VecDeque;

    #[derive(Default)]
    struct Port {
        submitted: Vec<CudaSubmission>,
        completions: VecDeque<CudaCompletion>,
        cancelled: bool,
        fail_submit: bool,
    }

    impl CudaExecutionPort for Port {
        type Error = &'static str;

        fn submit(&mut self, submissions: &[CudaSubmission]) -> Result<(), Self::Error> {
            if self.fail_submit {
                return Err("submit_failed");
            }
            self.submitted.extend_from_slice(submissions);
            for submission in submissions.iter().rev() {
                self.completions.push_back(CudaCompletion {
                    submission_id: submission.submission_id,
                    ok: true,
                    source_bytes: submission
                        .source
                        .as_ref()
                        .map(|source| source.source_bytes)
                        .unwrap_or(0)
                        .saturating_add(
                            submission
                                .source_demands
                                .iter()
                                .map(|source| source.source_bytes)
                                .sum::<u64>(),
                        ),
                    device_bytes: 64,
                    source_cache_hit: Some(false),
                    completion_event_id: Some(100 + submission.submission_id),
                    attribution: CudaLifecycleAttribution {
                        body_compute_ns: 11,
                        ..Default::default()
                    },
                });
            }
            Ok(())
        }

        fn wait_next(&mut self) -> Result<CudaCompletion, Self::Error> {
            self.completions.pop_front().ok_or("empty")
        }

        fn cancel_all(&mut self) -> Result<(), Self::Error> {
            self.cancelled = true;
            self.completions.clear();
            Ok(())
        }

        fn token_observation(
            &mut self,
            token_ordinal: u64,
        ) -> Result<CudaTokenObservation, Self::Error> {
            Ok(CudaTokenObservation {
                token_ordinal,
                accepted_token_id: 17,
                topk_token_ids: vec![17, 19],
                topk_logit_bits: vec![1.0f32.to_bits(), 0.5f32.to_bits()],
                tensor_wobble_bits: 0.0f32.to_bits(),
                stop_token: false,
            })
        }
    }

    fn work(id: u64, kind: WorkKind) -> DispatchedWork {
        DispatchedWork {
            node: WorkNode {
                id: NodeId(id),
                token_ordinal: 3,
                block_ordinal: id as u32,
                group_ordinal: 0,
                kind,
                resource: ResourceClass::Compute,
                priority: 0,
                dependencies: vec![],
                source: None,
                source_demands: Vec::new(),
                source_demand_block_counts: Vec::new(),
            },
        }
    }

    #[test]
    fn adapter_preserves_out_of_order_scheduler_identity_and_attribution() {
        let mut executor = DenseCudaExecutor::new(Port::default());
        executor
            .submit(&[
                work(7, WorkKind::FullAttention),
                work(8, WorkKind::DenseFfnGateUp),
            ])
            .unwrap();

        assert_eq!(executor.pending_count(), 2);
        assert_eq!(executor.port().submitted[0].submission_id, 1);
        assert_eq!(
            executor.port().submitted[0].stage,
            CudaExecutionStage::FullAttention
        );
        assert_eq!(executor.wait_next().unwrap().node_id, NodeId(8));
        let completion = executor.wait_next().unwrap();
        assert_eq!(completion.node_id, NodeId(7));
        assert_eq!(completion.device_bytes, 64);
        assert_eq!(completion.attribution.body_compute_ns, 11);
        assert_eq!(executor.pending_count(), 0);

        let warden = executor.warden_input(3).unwrap();
        assert_eq!(warden.accepted_token_id, 17);
        assert_eq!(warden.topk_token_ids, [17, 19]);
    }

    #[test]
    fn adapter_preserves_streamed_block_island_as_one_completion_scope() {
        let mut island = work(12, WorkKind::ModelBlockBody);
        island.node.source_demands = vec![
            lokai_runtime_core::SourceDemand {
                identity_sha256: [1; 32],
                plan_slot: 101,
                source_bytes: 4096,
                authority: DemandAuthority::Exact,
            },
            lokai_runtime_core::SourceDemand {
                identity_sha256: [2; 32],
                plan_slot: 102,
                source_bytes: 8192,
                authority: DemandAuthority::Exact,
            },
        ];
        island.node.source_demand_block_counts = vec![1, 1];
        let mut executor = DenseCudaExecutor::new(Port::default());
        executor.submit(&[island]).unwrap();

        assert_eq!(executor.port().submitted.len(), 1);
        assert_eq!(
            executor.port().submitted[0].completion_scope,
            CudaCompletionScope::StreamedBlockIsland
        );
        assert_eq!(executor.port().submitted[0].source_demands.len(), 2);
        assert_eq!(
            executor.port().submitted[0].source_demand_block_counts,
            vec![1, 1]
        );
        let completion = executor.wait_next().unwrap();
        assert_eq!(completion.source_bytes, 12_288);
        assert_eq!(executor.pending_count(), 0);
    }

    #[test]
    fn adapter_cancels_port_and_forgets_pending_work() {
        let mut executor = DenseCudaExecutor::new(Port::default());
        executor
            .submit(&[work(7, WorkKind::DenseProjection)])
            .unwrap();
        executor.cancel_all().unwrap();
        assert_eq!(executor.pending_count(), 0);
        assert!(executor.port().cancelled);
    }

    #[test]
    fn failed_atomic_submit_does_not_create_pending_work() {
        let mut executor = DenseCudaExecutor::new(Port {
            fail_submit: true,
            ..Default::default()
        });
        assert_eq!(
            executor
                .submit(&[work(7, WorkKind::DenseProjection)])
                .unwrap_err(),
            DenseCudaExecutorError::Backend("submit_failed".into())
        );
        assert_eq!(executor.pending_count(), 0);
        assert!(executor.port().submitted.is_empty());
    }

    #[test]
    fn device_completion_without_event_fails_closed_and_remains_pending() {
        let mut executor = DenseCudaExecutor::new(Port::default());
        executor
            .submit(&[work(7, WorkKind::DenseProjection)])
            .unwrap();
        executor.port_mut().completions[0].completion_event_id = None;
        assert_eq!(
            executor.wait_next().unwrap_err(),
            DenseCudaExecutorError::MissingDeviceCompletionEvent(1)
        );
        assert_eq!(executor.pending_count(), 1);
    }
}
