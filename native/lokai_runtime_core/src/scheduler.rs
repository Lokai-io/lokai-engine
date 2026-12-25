use crate::receipt::{ExecutionReceipt, LifecycleAttribution};
use crate::{
    predictive::build_predictive_source_plan, AdmittedExecution, AdmittedSession,
    PredictiveSourceError, PredictiveSourceHint, PredictiveSourcePlan,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResourceClass {
    Source,
    Transfer,
    Compute,
    Control,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DemandAuthority {
    Exact,
    PredictiveHint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkKind {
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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDemand {
    /// Hash of the exact MLF tensor identity and byte coordinates.
    pub identity_sha256: [u8; 32],
    /// Model-owned lookup slot. Raw tensor coordinates stay outside receipts.
    pub plan_slot: u64,
    pub source_bytes: u64,
    pub authority: DemandAuthority,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkNode {
    pub id: NodeId,
    pub token_ordinal: u64,
    pub block_ordinal: u32,
    pub group_ordinal: u32,
    pub kind: WorkKind,
    pub resource: ResourceClass,
    pub priority: u16,
    pub dependencies: Vec<NodeId>,
    /// A single source owned by an explicit source-stage node.
    pub source: Option<SourceDemand>,
    /// Exact sources consumed inside one backend-owned execution island.
    ///
    /// These demands remain visible to the scheduler and receipts, but they do
    /// not require separate host-visible read/prepare/transfer completions.
    /// The physical backend owns their ordered streaming lifecycle and emits
    /// one completion for the enclosing work node.
    pub source_demands: Vec<SourceDemand>,
    /// Ordered source counts for each logical model block owned by this
    /// physical execution island. The sum must equal `source_demands.len()`.
    /// An empty vector means the node is not a streamed block island.
    pub source_demand_block_counts: Vec<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeState {
    Planned,
    InFlight,
    Complete,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchedWork {
    pub node: WorkNode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    pub node_id: NodeId,
    pub ok: bool,
    pub source_bytes: u64,
    pub device_bytes: u64,
    pub source_cache_hit: Option<bool>,
    pub attribution: LifecycleAttribution,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WardenDirective {
    Continue,
    Stop,
    RepairRequired,
    Escalate,
}

impl WardenDirective {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Continue => "continue",
            Self::Stop => "stop",
            Self::RepairRequired => "repair_required",
            Self::Escalate => "escalate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchLimits {
    pub source: usize,
    pub transfer: usize,
    pub compute: usize,
    pub control: usize,
}

impl DispatchLimits {
    pub const fn serial() -> Self {
        Self {
            source: 1,
            transfer: 1,
            compute: 1,
            control: 1,
        }
    }

    fn for_resource(self, resource: ResourceClass) -> usize {
        match resource {
            ResourceClass::Source => self.source,
            ResourceClass::Transfer => self.transfer,
            ResourceClass::Compute => self.compute,
            ResourceClass::Control => self.control,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedulerError {
    NoActiveToken,
    TokenAlreadyActive,
    TokenOrdinalMismatch {
        expected: u64,
        actual: u64,
    },
    PriorTokenNotAccepted,
    DuplicateNode(NodeId),
    MissingDependency {
        node: NodeId,
        dependency: NodeId,
    },
    DependencyCycle,
    WrongToken {
        node: NodeId,
        expected: u64,
        actual: u64,
    },
    UnknownNode(NodeId),
    InvalidTransition {
        node: NodeId,
        from: NodeState,
        to: NodeState,
    },
    TokenWorkIncomplete,
    StepLimitReached,
    AttributionOverflow,
    CounterOverflow,
    InvalidSourceDemandPartition {
        node: NodeId,
        demand_count: usize,
        block_counts: Vec<u16>,
    },
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SchedulerError {}

#[derive(Clone, Debug)]
struct NodeRecord {
    node: WorkNode,
    state: NodeState,
}

#[derive(Clone, Debug, Default)]
struct SchedulerCounters {
    generated_tokens: u64,
    completed_nodes: u64,
    failed_nodes: u64,
    source_bytes: u64,
    device_bytes: u64,
    source_cache_hits: u64,
    source_cache_misses: u64,
    streamed_block_island_completions: u64,
    streamed_blocks_committed: u64,
    maximum_blocks_per_streamed_island: u64,
    streamed_block_source_demands: u64,
    host_source_stage_completions_avoided: u64,
    python_hotpath_crossings: u64,
    attribution: LifecycleAttribution,
}

#[derive(Clone, Debug, Default)]
struct HeatEntry {
    touches: u64,
    bytes: u64,
    last_touch_sequence: u64,
}

pub struct PersistentRequestScheduler {
    session: AdmittedSession,
    execution: AdmittedExecution,
    nodes: BTreeMap<NodeId, NodeRecord>,
    active_token: Option<u64>,
    next_token: u64,
    last_warden: Option<WardenDirective>,
    warden_directives: Vec<String>,
    counters: SchedulerCounters,
    source_heat: BTreeMap<[u8; 32], HeatEntry>,
    exact_source_identities: BTreeSet<[u8; 32]>,
    touch_sequence: u64,
}

impl PersistentRequestScheduler {
    pub fn new(session: AdmittedSession, execution: AdmittedExecution) -> Self {
        Self {
            session,
            execution,
            nodes: BTreeMap::new(),
            active_token: None,
            next_token: 0,
            last_warden: None,
            warden_directives: Vec::new(),
            counters: SchedulerCounters::default(),
            source_heat: BTreeMap::new(),
            exact_source_identities: BTreeSet::new(),
            touch_sequence: 0,
        }
    }

    pub fn begin_token(&mut self, token_ordinal: u64) -> Result<(), SchedulerError> {
        if self.active_token.is_some() {
            return Err(SchedulerError::TokenAlreadyActive);
        }
        if token_ordinal != self.next_token {
            return Err(SchedulerError::TokenOrdinalMismatch {
                expected: self.next_token,
                actual: token_ordinal,
            });
        }
        if token_ordinal >= u64::from(self.execution.maximum_steps) {
            return Err(SchedulerError::StepLimitReached);
        }
        if self.next_token > 0 && self.last_warden != Some(WardenDirective::Continue) {
            return Err(SchedulerError::PriorTokenNotAccepted);
        }
        self.active_token = Some(token_ordinal);
        Ok(())
    }

    pub const fn next_token_ordinal(&self) -> u64 {
        self.next_token
    }

    pub const fn generated_tokens(&self) -> u64 {
        self.counters.generated_tokens
    }

    pub const fn requested_steps(&self) -> u32 {
        self.execution.requested_steps
    }

    pub const fn maximum_steps(&self) -> u32 {
        self.execution.maximum_steps
    }

    pub fn add_nodes(&mut self, nodes: Vec<WorkNode>) -> Result<(), SchedulerError> {
        let token = self.active_token.ok_or(SchedulerError::NoActiveToken)?;
        let batch_ids: BTreeSet<NodeId> = nodes.iter().map(|node| node.id).collect();
        if batch_ids.len() != nodes.len() {
            return Err(SchedulerError::DependencyCycle);
        }
        for node in &nodes {
            if self.nodes.contains_key(&node.id) {
                return Err(SchedulerError::DuplicateNode(node.id));
            }
            if node.token_ordinal != token {
                return Err(SchedulerError::WrongToken {
                    node: node.id,
                    expected: token,
                    actual: node.token_ordinal,
                });
            }
            let partition_total = node
                .source_demand_block_counts
                .iter()
                .try_fold(0usize, |total, count| {
                    total.checked_add(usize::from(*count))
                });
            let valid_partition = if node.source_demands.is_empty() {
                node.source_demand_block_counts.is_empty()
            } else {
                node.kind == WorkKind::ModelBlockBody
                    && !node.source_demand_block_counts.is_empty()
                    && node
                        .source_demand_block_counts
                        .iter()
                        .all(|count| *count > 0)
                    && partition_total == Some(node.source_demands.len())
            };
            if !valid_partition {
                return Err(SchedulerError::InvalidSourceDemandPartition {
                    node: node.id,
                    demand_count: node.source_demands.len(),
                    block_counts: node.source_demand_block_counts.clone(),
                });
            }
            for dependency in &node.dependencies {
                if !self.nodes.contains_key(dependency) && !batch_ids.contains(dependency) {
                    return Err(SchedulerError::MissingDependency {
                        node: node.id,
                        dependency: *dependency,
                    });
                }
            }
        }

        for node in nodes {
            self.nodes.insert(
                node.id,
                NodeRecord {
                    node,
                    state: NodeState::Planned,
                },
            );
        }
        if self.has_cycle() {
            for id in batch_ids {
                self.nodes.remove(&id);
            }
            return Err(SchedulerError::DependencyCycle);
        }
        Ok(())
    }

    fn has_cycle(&self) -> bool {
        fn visit(
            id: NodeId,
            nodes: &BTreeMap<NodeId, NodeRecord>,
            temporary: &mut BTreeSet<NodeId>,
            permanent: &mut BTreeSet<NodeId>,
        ) -> bool {
            if permanent.contains(&id) {
                return false;
            }
            if !temporary.insert(id) {
                return true;
            }
            if let Some(record) = nodes.get(&id) {
                for dependency in &record.node.dependencies {
                    if visit(*dependency, nodes, temporary, permanent) {
                        return true;
                    }
                }
            }
            temporary.remove(&id);
            permanent.insert(id);
            false
        }

        let mut temporary = BTreeSet::new();
        let mut permanent = BTreeSet::new();
        self.nodes
            .keys()
            .copied()
            .any(|id| visit(id, &self.nodes, &mut temporary, &mut permanent))
    }

    pub fn dispatch_ready(
        &mut self,
        limits: DispatchLimits,
    ) -> Result<Vec<DispatchedWork>, SchedulerError> {
        let token = self.active_token.ok_or(SchedulerError::NoActiveToken)?;
        let mut available = [
            limits.source,
            limits.transfer,
            limits.compute,
            limits.control,
        ];
        for record in self.nodes.values() {
            if record.state == NodeState::InFlight {
                let slot = resource_slot(record.node.resource);
                available[slot] = available[slot].saturating_sub(1);
            }
        }

        let mut candidates: Vec<(u16, u32, u32, NodeId)> = self
            .nodes
            .iter()
            .filter_map(|(id, record)| {
                if record.state != NodeState::Planned || record.node.token_ordinal != token {
                    return None;
                }
                let ready = record.node.dependencies.iter().all(|dependency| {
                    self.nodes
                        .get(dependency)
                        .map(|dependency| dependency.state == NodeState::Complete)
                        .unwrap_or(false)
                });
                ready.then_some((
                    record.node.priority,
                    record.node.block_ordinal,
                    record.node.group_ordinal,
                    *id,
                ))
            })
            .collect();
        candidates.sort_unstable();

        let mut dispatched = Vec::new();
        for (_, _, _, id) in candidates {
            let record = self.nodes.get_mut(&id).expect("candidate must exist");
            let slot = resource_slot(record.node.resource);
            if available[slot] == 0 || limits.for_resource(record.node.resource) == 0 {
                continue;
            }
            available[slot] -= 1;
            record.state = NodeState::InFlight;
            dispatched.push(DispatchedWork {
                node: record.node.clone(),
            });
        }
        Ok(dispatched)
    }

    /// Return the complete immutable work plan for the active token without
    /// changing scheduler state. Backends may use exact future source demands
    /// for bounded prefetch, but compute dispatch remains dependency-gated by
    /// `dispatch_ready`.
    pub fn active_token_plan(&self) -> Result<Vec<DispatchedWork>, SchedulerError> {
        let token = self.active_token.ok_or(SchedulerError::NoActiveToken)?;
        Ok(self
            .nodes
            .values()
            .filter(|record| record.node.token_ordinal == token)
            .map(|record| DispatchedWork {
                node: record.node.clone(),
            })
            .collect())
    }

    /// Produce bounded, deduplicated source-preparation advice without adding
    /// work nodes or changing dependency state. Exact source demand remains the
    /// only authority that can enable model execution.
    pub fn predictive_source_plan(
        &self,
        predictor_artifact_sha256: [u8; 32],
        hints: Vec<PredictiveSourceHint>,
        maximum_hints: usize,
        maximum_source_bytes: u64,
    ) -> Result<PredictiveSourcePlan, PredictiveSourceError> {
        let target_token_ordinal = self
            .active_token
            .ok_or(PredictiveSourceError::NoActiveToken)?;
        let exact_source_identities = self
            .nodes
            .values()
            .filter(|record| record.node.token_ordinal == target_token_ordinal)
            .flat_map(|record| {
                record
                    .node
                    .source
                    .iter()
                    .chain(record.node.source_demands.iter())
            })
            .filter(|source| source.authority == DemandAuthority::Exact)
            .map(|source| source.identity_sha256)
            .collect();
        build_predictive_source_plan(
            predictor_artifact_sha256,
            target_token_ordinal,
            hints,
            &exact_source_identities,
            maximum_hints,
            maximum_source_bytes,
        )
    }

    pub fn complete(&mut self, completion: Completion) -> Result<(), SchedulerError> {
        let record = self
            .nodes
            .get_mut(&completion.node_id)
            .ok_or(SchedulerError::UnknownNode(completion.node_id))?;
        if record.state != NodeState::InFlight {
            return Err(SchedulerError::InvalidTransition {
                node: completion.node_id,
                from: record.state,
                to: if completion.ok {
                    NodeState::Complete
                } else {
                    NodeState::Failed
                },
            });
        }
        record.state = if completion.ok {
            NodeState::Complete
        } else {
            NodeState::Failed
        };
        if completion.ok {
            checked_inc(&mut self.counters.completed_nodes)?;
        } else {
            checked_inc(&mut self.counters.failed_nodes)?;
        }
        checked_add(&mut self.counters.source_bytes, completion.source_bytes)?;
        checked_add(&mut self.counters.device_bytes, completion.device_bytes)?;
        match completion.source_cache_hit {
            Some(true) => checked_inc(&mut self.counters.source_cache_hits)?,
            Some(false) => checked_inc(&mut self.counters.source_cache_misses)?,
            None => {}
        }
        self.counters
            .attribution
            .checked_add_assign(&completion.attribution)
            .ok_or(SchedulerError::AttributionOverflow)?;

        if completion.ok && !record.node.source_demands.is_empty() {
            checked_inc(&mut self.counters.streamed_block_island_completions)?;
            let block_count = u64::try_from(record.node.source_demand_block_counts.len())
                .map_err(|_| SchedulerError::CounterOverflow)?;
            checked_add(&mut self.counters.streamed_blocks_committed, block_count)?;
            self.counters.maximum_blocks_per_streamed_island = self
                .counters
                .maximum_blocks_per_streamed_island
                .max(block_count);
            let demand_count = u64::try_from(record.node.source_demands.len())
                .map_err(|_| SchedulerError::CounterOverflow)?;
            checked_add(
                &mut self.counters.streamed_block_source_demands,
                demand_count,
            )?;
            checked_add(
                &mut self.counters.host_source_stage_completions_avoided,
                demand_count
                    .checked_mul(3)
                    .ok_or(SchedulerError::CounterOverflow)?,
            )?;
        }

        if completion.ok {
            for source in record
                .node
                .source
                .iter()
                .chain(record.node.source_demands.iter())
            {
                self.touch_sequence = self.touch_sequence.saturating_add(1);
                let heat = self.source_heat.entry(source.identity_sha256).or_default();
                heat.touches = heat.touches.saturating_add(1);
                heat.bytes = source.source_bytes;
                heat.last_touch_sequence = self.touch_sequence;
                if source.authority == DemandAuthority::Exact {
                    self.exact_source_identities.insert(source.identity_sha256);
                }
            }
        }
        Ok(())
    }

    pub fn cancel_in_flight(&mut self) {
        for record in self.nodes.values_mut() {
            if record.state == NodeState::InFlight {
                record.state = NodeState::Cancelled;
            }
        }
    }

    pub fn in_flight_count(&self) -> usize {
        self.nodes
            .values()
            .filter(|record| record.state == NodeState::InFlight)
            .count()
    }

    pub fn active_token_work_complete(&self) -> Result<bool, SchedulerError> {
        let token = self.active_token.ok_or(SchedulerError::NoActiveToken)?;
        let mut work = self
            .nodes
            .values()
            .filter(|record| record.node.token_ordinal == token)
            .peekable();
        if work.peek().is_none() {
            return Ok(false);
        }
        Ok(work.all(|record| matches!(record.state, NodeState::Complete | NodeState::Cancelled)))
    }

    pub fn active_token_has_failure(&self) -> Result<bool, SchedulerError> {
        let token = self.active_token.ok_or(SchedulerError::NoActiveToken)?;
        Ok(self
            .nodes
            .values()
            .any(|record| record.node.token_ordinal == token && record.state == NodeState::Failed))
    }

    pub fn seal_token(
        &mut self,
        directive: WardenDirective,
        warden_attribution: LifecycleAttribution,
    ) -> Result<(), SchedulerError> {
        let token = self.active_token.ok_or(SchedulerError::NoActiveToken)?;
        if !self.active_token_work_complete()? || self.active_token_has_failure()? {
            return Err(SchedulerError::TokenWorkIncomplete);
        }
        self.counters
            .attribution
            .checked_add_assign(&warden_attribution)
            .ok_or(SchedulerError::AttributionOverflow)?;
        checked_inc(&mut self.counters.generated_tokens)?;
        self.warden_directives.push(directive.as_str().to_string());
        self.last_warden = Some(directive);
        self.active_token = None;
        self.next_token = token.saturating_add(1);
        Ok(())
    }

    pub fn record_python_hotpath_crossing(&mut self) -> Result<(), SchedulerError> {
        checked_inc(&mut self.counters.python_hotpath_crossings)
    }

    pub fn ranked_hot_sources(&self, limit: usize) -> Vec<([u8; 32], u64, u64)> {
        let mut rows: Vec<([u8; 32], &HeatEntry)> = self
            .source_heat
            .iter()
            .map(|(id, heat)| (*id, heat))
            .collect();
        rows.sort_by(|left, right| {
            right
                .1
                .touches
                .cmp(&left.1.touches)
                .then_with(|| right.1.last_touch_sequence.cmp(&left.1.last_touch_sequence))
                .then_with(|| left.0.cmp(&right.0))
        });
        rows.into_iter()
            .take(limit)
            .map(|(id, heat)| (id, heat.touches, heat.bytes))
            .collect()
    }

    pub fn receipt(&self) -> ExecutionReceipt {
        let mut identity_hasher = Sha256::new();
        for identity in &self.exact_source_identities {
            identity_hasher.update(identity);
        }
        let no_unfinished_nodes = self
            .nodes
            .values()
            .all(|record| matches!(record.state, NodeState::Complete | NodeState::Cancelled));
        let accepted_termination = self.last_warden == Some(WardenDirective::Stop)
            || self.counters.generated_tokens >= u64::from(self.execution.requested_steps);
        ExecutionReceipt {
            schema_version: "lokai.native_execution_receipt.v2",
            request_id: self.session.request_id.clone(),
            model_id: self.session.model_id.clone(),
            backend_id: self.session.backend_id.clone(),
            phase_a_epoch: self.session.phase_a_epoch,
            phase_a_contract_sha256: self.session.phase_a_contract_sha256,
            work_unit_contract_sha256: self.execution.work_unit_contract_sha256,
            generated_tokens: self.counters.generated_tokens,
            completed_nodes: self.counters.completed_nodes,
            failed_nodes: self.counters.failed_nodes,
            source_bytes: self.counters.source_bytes,
            device_bytes: self.counters.device_bytes,
            source_cache_hits: self.counters.source_cache_hits,
            source_cache_misses: self.counters.source_cache_misses,
            streamed_block_island_completions: self.counters.streamed_block_island_completions,
            streamed_blocks_committed: self.counters.streamed_blocks_committed,
            maximum_blocks_per_streamed_island: self.counters.maximum_blocks_per_streamed_island,
            streamed_block_source_demands: self.counters.streamed_block_source_demands,
            host_source_stage_completions_avoided: self
                .counters
                .host_source_stage_completions_avoided,
            python_hotpath_crossings: self.counters.python_hotpath_crossings,
            attribution: self.counters.attribution.clone(),
            warden_directives: self.warden_directives.clone(),
            exact_source_identity_sha256: identity_hasher.finalize().into(),
            complete: self.active_token.is_none()
                && no_unfinished_nodes
                && accepted_termination
                && self.counters.failed_nodes == 0,
        }
    }
}

fn resource_slot(resource: ResourceClass) -> usize {
    match resource {
        ResourceClass::Source => 0,
        ResourceClass::Transfer => 1,
        ResourceClass::Compute => 2,
        ResourceClass::Control => 3,
    }
}

fn checked_inc(value: &mut u64) -> Result<(), SchedulerError> {
    *value = value
        .checked_add(1)
        .ok_or(SchedulerError::CounterOverflow)?;
    Ok(())
}

fn checked_add(value: &mut u64, amount: u64) -> Result<(), SchedulerError> {
    *value = value
        .checked_add(amount)
        .ok_or(SchedulerError::CounterOverflow)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{admit_execution, admit_session, ExecutionAdmission, SessionAdmission};
    use lokai_runtime_abi::LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
    use sha2::{Digest, Sha256};

    fn scheduler() -> PersistentRequestScheduler {
        let phase_a = b"phase-a".to_vec();
        let work = b"work".to_vec();
        let session = admit_session(SessionAdmission {
            request_id: "request".into(),
            model_id: "qwen".into(),
            backend_id: "cuda".into(),
            runtime_payload_handle: b"mlf".to_vec(),
            sealed_phase_a_contract_sha256: Sha256::digest(&phase_a).into(),
            sealed_phase_a_contract: phase_a,
            phase_a_epoch: 1,
            module_policy_flags: 0,
            module_capability_flags: LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
        })
        .unwrap();
        let execution = admit_execution(ExecutionAdmission {
            requested_steps: 2,
            maximum_steps: 4,
            topk_trace_width: 256,
            execution_flags: 0,
            work_unit_contract_sha256: Sha256::digest(&work).into(),
            work_unit_contract: work,
        })
        .unwrap();
        PersistentRequestScheduler::new(session, execution)
    }

    fn node(id: u64, kind: WorkKind, resource: ResourceClass, deps: &[u64]) -> WorkNode {
        WorkNode {
            id: NodeId(id),
            token_ordinal: 0,
            block_ordinal: 0,
            group_ordinal: id as u32,
            kind,
            resource,
            priority: id as u16,
            dependencies: deps.iter().copied().map(NodeId).collect(),
            source: None,
            source_demands: Vec::new(),
            source_demand_block_counts: Vec::new(),
        }
    }

    #[test]
    fn dispatches_independent_source_and_compute_without_global_barrier() {
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        scheduler
            .add_nodes(vec![
                node(1, WorkKind::SourceRead, ResourceClass::Source, &[]),
                node(2, WorkKind::DenseProjection, ResourceClass::Compute, &[]),
                node(3, WorkKind::HostToDevice, ResourceClass::Transfer, &[1]),
            ])
            .unwrap();
        let first = scheduler.dispatch_ready(DispatchLimits::serial()).unwrap();
        assert_eq!(first.len(), 2);
        assert!(first.iter().any(|work| work.node.id == NodeId(1)));
        assert!(first.iter().any(|work| work.node.id == NodeId(2)));
    }

    #[test]
    fn warden_owns_cross_token_progression() {
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        scheduler
            .add_nodes(vec![node(
                1,
                WorkKind::DenseProjection,
                ResourceClass::Compute,
                &[],
            )])
            .unwrap();
        scheduler.dispatch_ready(DispatchLimits::serial()).unwrap();
        scheduler
            .complete(Completion {
                node_id: NodeId(1),
                ok: true,
                source_bytes: 0,
                device_bytes: 0,
                source_cache_hit: None,
                attribution: LifecycleAttribution {
                    body_compute_ns: 10,
                    ..Default::default()
                },
            })
            .unwrap();
        scheduler
            .seal_token(
                WardenDirective::RepairRequired,
                LifecycleAttribution::default(),
            )
            .unwrap();
        assert_eq!(
            scheduler.begin_token(1),
            Err(SchedulerError::PriorTokenNotAccepted)
        );
    }

    #[test]
    fn rejects_cycles_and_missing_dependencies() {
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        assert!(matches!(
            scheduler.add_nodes(vec![node(
                1,
                WorkKind::SourceRead,
                ResourceClass::Source,
                &[9]
            )]),
            Err(SchedulerError::MissingDependency { .. })
        ));
        assert_eq!(
            scheduler.add_nodes(vec![
                node(1, WorkKind::SourceRead, ResourceClass::Source, &[2]),
                node(2, WorkKind::HostToDevice, ResourceClass::Transfer, &[1]),
            ]),
            Err(SchedulerError::DependencyCycle)
        );
    }

    #[test]
    fn rejects_streamed_island_without_exact_block_partitions() {
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        let mut island = node(1, WorkKind::ModelBlockBody, ResourceClass::Compute, &[]);
        island.source_demands = vec![
            SourceDemand {
                identity_sha256: [1; 32],
                plan_slot: 1,
                source_bytes: 4096,
                authority: DemandAuthority::Exact,
            },
            SourceDemand {
                identity_sha256: [2; 32],
                plan_slot: 2,
                source_bytes: 4096,
                authority: DemandAuthority::Exact,
            },
        ];
        island.source_demand_block_counts = vec![1];
        assert!(matches!(
            scheduler.add_nodes(vec![island]),
            Err(SchedulerError::InvalidSourceDemandPartition {
                node: NodeId(1),
                demand_count: 2,
                ..
            })
        ));
    }

    #[test]
    fn predictive_plan_is_bounded_deduplicated_and_non_authoritative() {
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        let mut exact = node(1, WorkKind::ModelBlockBody, ResourceClass::Compute, &[]);
        exact.source_demands = vec![SourceDemand {
            identity_sha256: [1; 32],
            plan_slot: 1,
            source_bytes: 4096,
            authority: DemandAuthority::Exact,
        }];
        exact.source_demand_block_counts = vec![1];
        scheduler.add_nodes(vec![exact]).unwrap();

        let hint = |identity, slot, bytes, block, rank| PredictiveSourceHint {
            target_token_ordinal: 0,
            target_block_ordinal: block,
            rank,
            source: SourceDemand {
                identity_sha256: [identity; 32],
                plan_slot: slot,
                source_bytes: bytes,
                authority: DemandAuthority::PredictiveHint,
            },
        };
        let plan = scheduler
            .predictive_source_plan(
                [9; 32],
                vec![
                    hint(2, 2, 1024, 2, 0),
                    hint(1, 1, 4096, 1, 0),
                    hint(2, 22, 1024, 2, 1),
                    hint(3, 3, 2048, 3, 0),
                    hint(4, 4, 4096, 4, 0),
                ],
                2,
                4096,
            )
            .unwrap();

        assert_eq!(plan.requested_hints, 5);
        assert_eq!(plan.duplicate_hints_removed, 1);
        assert_eq!(plan.exact_overlaps_removed, 1);
        assert_eq!(plan.budget_excluded_hints, 1);
        assert_eq!(plan.planned_hints, 2);
        assert_eq!(plan.planned_source_bytes, 3072);
        assert_eq!(
            plan.hints
                .iter()
                .map(|hint| hint.source.plan_slot)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert!(plan.router_authoritative);
        assert!(plan.exact_miss_fallback_required);
        assert!(!plan.prediction_changes_model_math);

        let active = scheduler.active_token_plan().unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].node.id, NodeId(1));
        assert_eq!(scheduler.in_flight_count(), 0);
    }

    #[test]
    fn predictive_plan_rejects_exact_authority_and_wrong_token() {
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        let exact_hint = PredictiveSourceHint {
            target_token_ordinal: 0,
            target_block_ordinal: 1,
            rank: 0,
            source: SourceDemand {
                identity_sha256: [7; 32],
                plan_slot: 7,
                source_bytes: 1024,
                authority: DemandAuthority::Exact,
            },
        };
        assert!(matches!(
            scheduler.predictive_source_plan([9; 32], vec![exact_hint], 1, 1024),
            Err(PredictiveSourceError::ExactAuthorityNotAllowed { plan_slot: 7 })
        ));

        let wrong_token = PredictiveSourceHint {
            target_token_ordinal: 1,
            target_block_ordinal: 1,
            rank: 0,
            source: SourceDemand {
                identity_sha256: [8; 32],
                plan_slot: 8,
                source_bytes: 1024,
                authority: DemandAuthority::PredictiveHint,
            },
        };
        assert!(matches!(
            scheduler.predictive_source_plan([9; 32], vec![wrong_token], 1, 1024),
            Err(PredictiveSourceError::WrongTargetToken {
                expected: 0,
                actual: 1
            })
        ));
    }
}
