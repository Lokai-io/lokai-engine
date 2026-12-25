use crate::{
    Completion, DispatchLimits, DispatchedWork, LifecycleAttribution, PersistentRequestScheduler,
    ReceiptEnvelope, SchedulerError, WardenDirective,
};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WardenInput {
    pub token_ordinal: u64,
    pub accepted_token_id: u32,
    pub topk_token_ids: Vec<u32>,
    pub topk_logit_bits: Vec<u32>,
    pub tensor_wobble_bits: u32,
    pub stop_token: bool,
}

pub trait NativeExecutor {
    type Error: fmt::Display;

    /// Observe the complete governed token plan before dependency-gated
    /// dispatch begins. Implementations may prefetch exact sources, but this
    /// hook grants no compute-completion authority.
    fn prepare_token(&mut self, _work: &[DispatchedWork]) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Submit work to backend-owned streams. This call must not wait for all
    /// submitted work to finish.
    fn submit(&mut self, work: &[DispatchedWork]) -> Result<(), Self::Error>;

    /// Wait only when the scheduler cannot dispatch more independent work.
    fn wait_next(&mut self) -> Result<Completion, Self::Error>;

    /// Cancel or drain backend-owned work before a fail-closed return.
    fn cancel_all(&mut self) -> Result<(), Self::Error>;

    fn warden_input(&mut self, token_ordinal: u64) -> Result<WardenInput, Self::Error>;
}

pub trait NativeWarden {
    type Error: fmt::Display;

    fn evaluate(
        &mut self,
        input: &WardenInput,
    ) -> Result<(WardenDirective, LifecycleAttribution), Self::Error>;
}

/// Model-owned graph construction for one token. The runtime core owns the
/// loop and authority boundaries; the model module owns architecture-shaped
/// work and never calls back into Python.
pub trait NativeTokenPlanner {
    type Error: fmt::Display;

    fn plan_token(
        &mut self,
        scheduler: &mut PersistentRequestScheduler,
        token_ordinal: u64,
    ) -> Result<(), Self::Error>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenLoopTermination {
    WardenStop,
    RepairRequired,
    Escalate,
    MaximumSteps,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeTokenLoopOutcome {
    pub termination: TokenLoopTermination,
    pub generated_tokens: u64,
    pub receipt: ReceiptEnvelope,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverError {
    Scheduler(SchedulerError),
    Planner(String),
    Executor(String),
    Warden(String),
    Receipt(String),
    Deadlock,
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DriverError {}

impl From<SchedulerError> for DriverError {
    fn from(value: SchedulerError) -> Self {
        Self::Scheduler(value)
    }
}

/// Run one already-planned token without crossing into Python.
pub fn run_active_token<E, W>(
    scheduler: &mut PersistentRequestScheduler,
    executor: &mut E,
    warden: &mut W,
    token_ordinal: u64,
    limits: DispatchLimits,
) -> Result<WardenDirective, DriverError>
where
    E: NativeExecutor,
    W: NativeWarden,
{
    loop {
        let ready = scheduler.dispatch_ready(limits)?;
        if !ready.is_empty() {
            if let Err(error) = executor.submit(&ready) {
                scheduler.cancel_in_flight();
                let _ = executor.cancel_all();
                return Err(DriverError::Executor(error.to_string()));
            }
        }
        if scheduler.active_token_work_complete()? {
            break;
        }
        if scheduler.in_flight_count() == 0 {
            return Err(DriverError::Deadlock);
        }
        let completion = match executor.wait_next() {
            Ok(completion) => completion,
            Err(error) => {
                scheduler.cancel_in_flight();
                let _ = executor.cancel_all();
                return Err(DriverError::Executor(error.to_string()));
            }
        };
        scheduler.complete(completion)?;
        if scheduler.active_token_has_failure()? {
            scheduler.cancel_in_flight();
            let _ = executor.cancel_all();
            return Err(DriverError::Scheduler(SchedulerError::TokenWorkIncomplete));
        }
    }

    let input = executor
        .warden_input(token_ordinal)
        .map_err(|error| DriverError::Executor(error.to_string()))?;
    let (directive, attribution) = warden
        .evaluate(&input)
        .map_err(|error| DriverError::Warden(error.to_string()))?;
    scheduler.seal_token(directive, attribution)?;
    Ok(directive)
}

/// Own a complete bounded generation loop in Rust. The maximum-step value is
/// an admitted safety boundary, not a forced completion point: Warden may stop,
/// repair, or escalate at any token boundary. `Continue` is the only directive
/// that authorizes construction of another token graph.
pub fn run_native_token_loop<P, E, W>(
    planner: &mut P,
    scheduler: &mut PersistentRequestScheduler,
    executor: &mut E,
    warden: &mut W,
    limits: DispatchLimits,
) -> Result<NativeTokenLoopOutcome, DriverError>
where
    P: NativeTokenPlanner,
    E: NativeExecutor,
    W: NativeWarden,
{
    let termination = loop {
        if scheduler.generated_tokens() >= u64::from(scheduler.maximum_steps()) {
            break TokenLoopTermination::MaximumSteps;
        }

        let token_ordinal = scheduler.next_token_ordinal();
        scheduler.begin_token(token_ordinal)?;
        planner
            .plan_token(scheduler, token_ordinal)
            .map_err(|error| DriverError::Planner(error.to_string()))?;
        let token_plan = scheduler.active_token_plan()?;
        if let Err(error) = executor.prepare_token(&token_plan) {
            scheduler.cancel_in_flight();
            let _ = executor.cancel_all();
            return Err(DriverError::Executor(error.to_string()));
        }

        match run_active_token(scheduler, executor, warden, token_ordinal, limits)? {
            WardenDirective::Continue => {}
            WardenDirective::Stop => break TokenLoopTermination::WardenStop,
            WardenDirective::RepairRequired => {
                break TokenLoopTermination::RepairRequired;
            }
            WardenDirective::Escalate => break TokenLoopTermination::Escalate,
        }
    };

    let generated_tokens = scheduler.generated_tokens();
    let receipt = scheduler
        .receipt()
        .seal()
        .map_err(|error| DriverError::Receipt(error.to_string()))?;
    Ok(NativeTokenLoopOutcome {
        termination,
        generated_tokens,
        receipt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        admit_execution, admit_session, ExecutionAdmission, NodeId, ResourceClass,
        SessionAdmission, WorkKind, WorkNode,
    };
    use lokai_runtime_abi::LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
    use sha2::{Digest, Sha256};
    use std::collections::VecDeque;

    struct Executor {
        pending: VecDeque<Completion>,
        prepared_tokens: Vec<Vec<NodeId>>,
    }

    impl NativeExecutor for Executor {
        type Error = &'static str;

        fn prepare_token(&mut self, work: &[DispatchedWork]) -> Result<(), Self::Error> {
            self.prepared_tokens
                .push(work.iter().map(|item| item.node.id).collect());
            Ok(())
        }

        fn submit(&mut self, work: &[DispatchedWork]) -> Result<(), Self::Error> {
            for item in work {
                self.pending.push_back(Completion {
                    node_id: item.node.id,
                    ok: true,
                    source_bytes: item
                        .node
                        .source
                        .as_ref()
                        .map(|source| source.source_bytes)
                        .unwrap_or(0)
                        .saturating_add(
                            item.node
                                .source_demands
                                .iter()
                                .map(|source| source.source_bytes)
                                .sum::<u64>(),
                        ),
                    device_bytes: 0,
                    source_cache_hit: None,
                    attribution: LifecycleAttribution {
                        body_compute_ns: 1,
                        ..Default::default()
                    },
                });
            }
            Ok(())
        }

        fn wait_next(&mut self) -> Result<Completion, Self::Error> {
            self.pending.pop_front().ok_or("empty")
        }

        fn cancel_all(&mut self) -> Result<(), Self::Error> {
            self.pending.clear();
            Ok(())
        }

        fn warden_input(&mut self, token_ordinal: u64) -> Result<WardenInput, Self::Error> {
            Ok(WardenInput {
                token_ordinal,
                accepted_token_id: 7,
                topk_token_ids: vec![7],
                topk_logit_bits: vec![1.0f32.to_bits()],
                tensor_wobble_bits: 0.0f32.to_bits(),
                stop_token: false,
            })
        }
    }

    struct Warden;

    impl NativeWarden for Warden {
        type Error = &'static str;

        fn evaluate(
            &mut self,
            _input: &WardenInput,
        ) -> Result<(WardenDirective, LifecycleAttribution), Self::Error> {
            Ok((
                WardenDirective::Continue,
                LifecycleAttribution {
                    warden_ns: 2,
                    ..Default::default()
                },
            ))
        }
    }

    struct Planner {
        next_id: u64,
    }

    impl NativeTokenPlanner for Planner {
        type Error = &'static str;

        fn plan_token(
            &mut self,
            scheduler: &mut PersistentRequestScheduler,
            token_ordinal: u64,
        ) -> Result<(), Self::Error> {
            let id = NodeId(self.next_id);
            self.next_id += 1;
            scheduler
                .add_nodes(vec![WorkNode {
                    id,
                    token_ordinal,
                    block_ordinal: 0,
                    group_ordinal: 0,
                    kind: WorkKind::DenseProjection,
                    resource: ResourceClass::Compute,
                    priority: 0,
                    dependencies: vec![],
                    source: None,
                    source_demands: Vec::new(),
                    source_demand_block_counts: Vec::new(),
                }])
                .map_err(|_| "plan")
        }
    }

    struct StopAfterTwoWarden {
        evaluations: usize,
    }

    impl NativeWarden for StopAfterTwoWarden {
        type Error = &'static str;

        fn evaluate(
            &mut self,
            _input: &WardenInput,
        ) -> Result<(WardenDirective, LifecycleAttribution), Self::Error> {
            self.evaluations += 1;
            let directive = if self.evaluations == 2 {
                WardenDirective::Stop
            } else {
                WardenDirective::Continue
            };
            Ok((directive, LifecycleAttribution::default()))
        }
    }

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
            requested_steps: 1,
            maximum_steps: 2,
            topk_trace_width: 256,
            execution_flags: 0,
            work_unit_contract_sha256: Sha256::digest(&work).into(),
            work_unit_contract: work,
        })
        .unwrap();
        PersistentRequestScheduler::new(session, execution)
    }

    #[test]
    fn native_driver_completes_token_and_invokes_warden() {
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        scheduler
            .add_nodes(vec![WorkNode {
                id: NodeId(1),
                token_ordinal: 0,
                block_ordinal: 0,
                group_ordinal: 0,
                kind: WorkKind::DenseProjection,
                resource: ResourceClass::Compute,
                priority: 0,
                dependencies: vec![],
                source: None,
                source_demands: Vec::new(),
                source_demand_block_counts: Vec::new(),
            }])
            .unwrap();
        let mut executor = Executor {
            pending: VecDeque::new(),
            prepared_tokens: Vec::new(),
        };
        let directive = run_active_token(
            &mut scheduler,
            &mut executor,
            &mut Warden,
            0,
            DispatchLimits::serial(),
        )
        .unwrap();
        assert_eq!(directive, WardenDirective::Continue);
        let receipt = scheduler.receipt();
        assert_eq!(receipt.generated_tokens, 1);
        assert_eq!(receipt.attribution.body_compute_ns, 1);
        assert_eq!(receipt.attribution.warden_ns, 2);
        assert!(receipt.full_lokai_invariants_hold());
    }

    #[test]
    fn native_loop_owns_multiple_tokens_and_seals_one_receipt() {
        let mut scheduler = scheduler();
        let mut planner = Planner { next_id: 1 };
        let mut executor = Executor {
            pending: VecDeque::new(),
            prepared_tokens: Vec::new(),
        };
        let mut warden = StopAfterTwoWarden { evaluations: 0 };

        let outcome = run_native_token_loop(
            &mut planner,
            &mut scheduler,
            &mut executor,
            &mut warden,
            DispatchLimits::serial(),
        )
        .unwrap();

        assert_eq!(outcome.termination, TokenLoopTermination::WardenStop);
        assert_eq!(outcome.generated_tokens, 2);
        assert_eq!(executor.prepared_tokens, [vec![NodeId(1)], vec![NodeId(2)]]);
        assert_eq!(outcome.receipt.receipt.generated_tokens, 2);
        assert_eq!(outcome.receipt.receipt.python_hotpath_crossings, 0);
        assert!(outcome.receipt.receipt.full_lokai_invariants_hold());
        assert_eq!(
            outcome.receipt.receipt.warden_directives,
            ["continue", "stop"]
        );
    }
}
