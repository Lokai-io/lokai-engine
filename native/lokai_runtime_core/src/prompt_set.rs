use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

pub const PROMPT_SET_SCHEDULER_SCHEMA_V1: &str = "lokai.prompt_set_scheduler.v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LogicalRowId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PhysicalSlotId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSetSchedulerConfig {
    /// Total logical work inventory. This is intentionally independent of the
    /// hardware-selected active width and carries no legacy PB20 ceiling.
    pub total_rows: usize,
    /// Maximum mutable row states admitted by the selected backend profile.
    pub maximum_active_rows: usize,
    /// Number of free slots normally accumulated before a refill activation.
    pub refill_minimum_rows: usize,
    /// Permit a smaller final refill when the remaining tail is within this
    /// many rows of the normal threshold.
    pub tail_absorb_max_extra_rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptSetRefillTrigger {
    Initial,
    Threshold,
    TailDrain,
    Forced,
    WorkflowYield,
    WorkflowResume,
    Deferred,
    Complete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSetAssignment {
    pub logical_row: LogicalRowId,
    pub physical_slot: PhysicalSlotId,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSetRefillDecision {
    pub generation: u64,
    pub trigger: PromptSetRefillTrigger,
    pub completed_rows: Vec<LogicalRowId>,
    pub suspended_rows: Vec<LogicalRowId>,
    pub resumed_rows: Vec<LogicalRowId>,
    pub assignments: Vec<PromptSetAssignment>,
    pub active_rows: usize,
    pub pending_rows: usize,
    pub waiting_rows: usize,
    pub completed_row_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSetSchedulerReceipt {
    pub schema_version: &'static str,
    pub total_rows: usize,
    pub configured_maximum_active_rows: usize,
    pub physical_slot_count: usize,
    pub refill_minimum_rows: usize,
    pub tail_absorb_max_extra_rows: usize,
    pub active_rows: usize,
    pub pending_rows: usize,
    pub waiting_rows: usize,
    pub completed_rows: usize,
    pub maximum_active_rows_observed: usize,
    pub activation_count: u64,
    pub deferred_refill_count: u64,
    pub generation: u64,
    pub started: bool,
    pub complete: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptSetSchedulerError {
    EmptyInventory,
    ZeroActiveWidth,
    ZeroRefillThreshold,
    RefillThresholdExceedsActiveWidth {
        refill_minimum_rows: usize,
        maximum_active_rows: usize,
    },
    AlreadyStarted,
    NotStarted,
    EmptyCompletion,
    DuplicateCompletion(LogicalRowId),
    RowNotActive(LogicalRowId),
    DuplicateResume(LogicalRowId),
    RowNotWaiting(LogicalRowId),
    CounterOverflow,
    InvariantViolation(&'static str),
}

impl fmt::Display for PromptSetSchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PromptSetSchedulerError {}

/// Model-independent active-set and rolling-refill owner.
///
/// This scheduler owns logical lineage and physical slot assignment only. A
/// model module remains responsible for allocating row state, executing one
/// or more tokens, applying its Warden, and rearming a slot before accepting a
/// returned assignment. Keeping those responsibilities separate lets PB4,
/// PB8, CPU, and future hardware-aware bodies share the same wide-work shape.
pub struct PromptSetScheduler {
    config: PromptSetSchedulerConfig,
    slots: Vec<Option<LogicalRowId>>,
    active_by_row: BTreeMap<LogicalRowId, PhysicalSlotId>,
    pending: VecDeque<LogicalRowId>,
    waiting: BTreeSet<LogicalRowId>,
    completed: BTreeSet<LogicalRowId>,
    started: bool,
    generation: u64,
    activation_count: u64,
    deferred_refill_count: u64,
    maximum_active_rows_observed: usize,
}

impl PromptSetScheduler {
    pub fn new(config: PromptSetSchedulerConfig) -> Result<Self, PromptSetSchedulerError> {
        if config.total_rows == 0 {
            return Err(PromptSetSchedulerError::EmptyInventory);
        }
        if config.maximum_active_rows == 0 {
            return Err(PromptSetSchedulerError::ZeroActiveWidth);
        }
        if config.refill_minimum_rows == 0 {
            return Err(PromptSetSchedulerError::ZeroRefillThreshold);
        }
        if config.refill_minimum_rows > config.maximum_active_rows {
            return Err(PromptSetSchedulerError::RefillThresholdExceedsActiveWidth {
                refill_minimum_rows: config.refill_minimum_rows,
                maximum_active_rows: config.maximum_active_rows,
            });
        }

        let physical_slot_count = config.maximum_active_rows.min(config.total_rows);
        Ok(Self {
            config,
            slots: vec![None; physical_slot_count],
            active_by_row: BTreeMap::new(),
            pending: (0..config.total_rows).map(LogicalRowId).collect(),
            waiting: BTreeSet::new(),
            completed: BTreeSet::new(),
            started: false,
            generation: 0,
            activation_count: 0,
            deferred_refill_count: 0,
            maximum_active_rows_observed: 0,
        })
    }

    pub fn start(&mut self) -> Result<PromptSetRefillDecision, PromptSetSchedulerError> {
        if self.started {
            return Err(PromptSetSchedulerError::AlreadyStarted);
        }
        self.started = true;
        let assignments = self.fill_available_slots()?;
        self.record_activation(!assignments.is_empty())?;
        self.decision(
            PromptSetRefillTrigger::Initial,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            assignments,
        )
    }

    pub fn complete_rows(
        &mut self,
        rows: &[LogicalRowId],
    ) -> Result<PromptSetRefillDecision, PromptSetSchedulerError> {
        if !self.started {
            return Err(PromptSetSchedulerError::NotStarted);
        }
        if rows.is_empty() {
            return Err(PromptSetSchedulerError::EmptyCompletion);
        }

        let mut unique = BTreeSet::new();
        for row in rows {
            if !unique.insert(*row) {
                return Err(PromptSetSchedulerError::DuplicateCompletion(*row));
            }
            if !self.active_by_row.contains_key(row) {
                return Err(PromptSetSchedulerError::RowNotActive(*row));
            }
        }

        for row in rows {
            let slot = self
                .active_by_row
                .remove(row)
                .ok_or(PromptSetSchedulerError::RowNotActive(*row))?;
            let slot_value =
                self.slots
                    .get_mut(slot.0)
                    .ok_or(PromptSetSchedulerError::InvariantViolation(
                        "completion_slot_out_of_range",
                    ))?;
            if *slot_value != Some(*row) {
                return Err(PromptSetSchedulerError::InvariantViolation(
                    "completion_slot_lineage_mismatch",
                ));
            }
            *slot_value = None;
            if !self.completed.insert(*row) {
                return Err(PromptSetSchedulerError::DuplicateCompletion(*row));
            }
        }

        if self.is_complete() {
            return self.decision(
                PromptSetRefillTrigger::Complete,
                rows.to_vec(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
        }

        let available_slots = self.slots.iter().filter(|slot| slot.is_none()).count();
        let tail_limit = self
            .config
            .refill_minimum_rows
            .saturating_add(self.config.tail_absorb_max_extra_rows);
        let trigger = if self.pending.is_empty() {
            PromptSetRefillTrigger::Deferred
        } else if available_slots >= self.config.refill_minimum_rows {
            PromptSetRefillTrigger::Threshold
        } else if self.active_by_row.is_empty() || self.pending.len() <= tail_limit {
            PromptSetRefillTrigger::TailDrain
        } else {
            self.deferred_refill_count = self
                .deferred_refill_count
                .checked_add(1)
                .ok_or(PromptSetSchedulerError::CounterOverflow)?;
            PromptSetRefillTrigger::Deferred
        };

        let assignments = if matches!(
            trigger,
            PromptSetRefillTrigger::Threshold | PromptSetRefillTrigger::TailDrain
        ) {
            self.fill_available_slots()?
        } else {
            Vec::new()
        };
        self.record_activation(!assignments.is_empty())?;
        self.decision(trigger, rows.to_vec(), Vec::new(), Vec::new(), assignments)
    }

    /// Release model compute slots while tool, browser, search, or other
    /// external evidence is pending. Mutable row state remains owned by the
    /// caller and the logical lineage cannot be completed or resumed twice.
    pub fn suspend_rows(
        &mut self,
        rows: &[LogicalRowId],
    ) -> Result<PromptSetRefillDecision, PromptSetSchedulerError> {
        if !self.started {
            return Err(PromptSetSchedulerError::NotStarted);
        }
        if rows.is_empty() {
            return Err(PromptSetSchedulerError::EmptyCompletion);
        }
        let mut unique = BTreeSet::new();
        for row in rows {
            if !unique.insert(*row) {
                return Err(PromptSetSchedulerError::DuplicateCompletion(*row));
            }
            if !self.active_by_row.contains_key(row) {
                return Err(PromptSetSchedulerError::RowNotActive(*row));
            }
        }
        for row in rows {
            self.release_active_row(*row)?;
            if !self.waiting.insert(*row) {
                return Err(PromptSetSchedulerError::InvariantViolation(
                    "duplicate_waiting_lineage",
                ));
            }
        }
        let assignments = self.fill_available_slots()?;
        self.record_activation(!assignments.is_empty())?;
        self.decision(
            PromptSetRefillTrigger::WorkflowYield,
            Vec::new(),
            rows.to_vec(),
            Vec::new(),
            assignments,
        )
    }

    /// Return externally grounded workflow rows to the ready queue. Resumed
    /// work is prioritized over untouched inventory but still obeys the
    /// backend's physical slot budget.
    pub fn resume_rows(
        &mut self,
        rows: &[LogicalRowId],
    ) -> Result<PromptSetRefillDecision, PromptSetSchedulerError> {
        if !self.started {
            return Err(PromptSetSchedulerError::NotStarted);
        }
        if rows.is_empty() {
            return Err(PromptSetSchedulerError::EmptyCompletion);
        }
        let mut unique = BTreeSet::new();
        for row in rows {
            if !unique.insert(*row) {
                return Err(PromptSetSchedulerError::DuplicateResume(*row));
            }
            if !self.waiting.contains(row) {
                return Err(PromptSetSchedulerError::RowNotWaiting(*row));
            }
        }
        for row in rows.iter().rev() {
            self.waiting.remove(row);
            self.pending.push_front(*row);
        }
        let assignments = self.fill_available_slots()?;
        self.record_activation(!assignments.is_empty())?;
        let trigger = if assignments.is_empty() {
            PromptSetRefillTrigger::Deferred
        } else {
            PromptSetRefillTrigger::WorkflowResume
        };
        self.decision(trigger, Vec::new(), Vec::new(), rows.to_vec(), assignments)
    }

    pub fn force_refill(&mut self) -> Result<PromptSetRefillDecision, PromptSetSchedulerError> {
        if !self.started {
            return Err(PromptSetSchedulerError::NotStarted);
        }
        let assignments = self.fill_available_slots()?;
        self.record_activation(!assignments.is_empty())?;
        let trigger = if self.is_complete() {
            PromptSetRefillTrigger::Complete
        } else if assignments.is_empty() {
            PromptSetRefillTrigger::Deferred
        } else {
            PromptSetRefillTrigger::Forced
        };
        self.decision(trigger, Vec::new(), Vec::new(), Vec::new(), assignments)
    }

    pub fn active_assignments(&self) -> Vec<PromptSetAssignment> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(slot, row)| {
                row.map(|logical_row| PromptSetAssignment {
                    logical_row,
                    physical_slot: PhysicalSlotId(slot),
                })
            })
            .collect()
    }

    pub fn is_complete(&self) -> bool {
        self.started
            && self.pending.is_empty()
            && self.waiting.is_empty()
            && self.active_by_row.is_empty()
            && self.completed.len() == self.config.total_rows
    }

    pub fn receipt(&self) -> PromptSetSchedulerReceipt {
        PromptSetSchedulerReceipt {
            schema_version: PROMPT_SET_SCHEDULER_SCHEMA_V1,
            total_rows: self.config.total_rows,
            configured_maximum_active_rows: self.config.maximum_active_rows,
            physical_slot_count: self.slots.len(),
            refill_minimum_rows: self.config.refill_minimum_rows,
            tail_absorb_max_extra_rows: self.config.tail_absorb_max_extra_rows,
            active_rows: self.active_by_row.len(),
            pending_rows: self.pending.len(),
            waiting_rows: self.waiting.len(),
            completed_rows: self.completed.len(),
            maximum_active_rows_observed: self.maximum_active_rows_observed,
            activation_count: self.activation_count,
            deferred_refill_count: self.deferred_refill_count,
            generation: self.generation,
            started: self.started,
            complete: self.is_complete(),
        }
    }

    fn fill_available_slots(
        &mut self,
    ) -> Result<Vec<PromptSetAssignment>, PromptSetSchedulerError> {
        let free_slots = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, value)| value.is_none().then_some(slot))
            .collect::<Vec<_>>();
        let mut assignments = Vec::with_capacity(free_slots.len().min(self.pending.len()));
        for slot in free_slots {
            let Some(logical_row) = self.pending.pop_front() else {
                break;
            };
            let physical_slot = PhysicalSlotId(slot);
            self.slots[slot] = Some(logical_row);
            if self
                .active_by_row
                .insert(logical_row, physical_slot)
                .is_some()
            {
                return Err(PromptSetSchedulerError::InvariantViolation(
                    "duplicate_active_lineage",
                ));
            }
            assignments.push(PromptSetAssignment {
                logical_row,
                physical_slot,
            });
        }
        self.maximum_active_rows_observed = self
            .maximum_active_rows_observed
            .max(self.active_by_row.len());
        Ok(assignments)
    }

    fn record_activation(&mut self, activated: bool) -> Result<(), PromptSetSchedulerError> {
        if activated {
            self.activation_count = self
                .activation_count
                .checked_add(1)
                .ok_or(PromptSetSchedulerError::CounterOverflow)?;
        }
        Ok(())
    }

    fn decision(
        &mut self,
        trigger: PromptSetRefillTrigger,
        completed_rows: Vec<LogicalRowId>,
        suspended_rows: Vec<LogicalRowId>,
        resumed_rows: Vec<LogicalRowId>,
        assignments: Vec<PromptSetAssignment>,
    ) -> Result<PromptSetRefillDecision, PromptSetSchedulerError> {
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(PromptSetSchedulerError::CounterOverflow)?;
        Ok(PromptSetRefillDecision {
            generation: self.generation,
            trigger,
            completed_rows,
            suspended_rows,
            resumed_rows,
            assignments,
            active_rows: self.active_by_row.len(),
            pending_rows: self.pending.len(),
            waiting_rows: self.waiting.len(),
            completed_row_count: self.completed.len(),
        })
    }

    fn release_active_row(
        &mut self,
        row: LogicalRowId,
    ) -> Result<PhysicalSlotId, PromptSetSchedulerError> {
        let slot = self
            .active_by_row
            .remove(&row)
            .ok_or(PromptSetSchedulerError::RowNotActive(row))?;
        let slot_value =
            self.slots
                .get_mut(slot.0)
                .ok_or(PromptSetSchedulerError::InvariantViolation(
                    "release_slot_out_of_range",
                ))?;
        if *slot_value != Some(row) {
            return Err(PromptSetSchedulerError::InvariantViolation(
                "release_slot_lineage_mismatch",
            ));
        }
        *slot_value = None;
        Ok(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(total_rows: usize, maximum_active_rows: usize) -> PromptSetSchedulerConfig {
        PromptSetSchedulerConfig {
            total_rows,
            maximum_active_rows,
            refill_minimum_rows: maximum_active_rows.min(16),
            tail_absorb_max_extra_rows: 4,
        }
    }

    fn drain(scheduler: &mut PromptSetScheduler) {
        scheduler.start().unwrap();
        while !scheduler.is_complete() {
            let active = scheduler
                .active_assignments()
                .into_iter()
                .map(|assignment| assignment.logical_row)
                .collect::<Vec<_>>();
            assert!(!active.is_empty());
            scheduler.complete_rows(&active).unwrap();
        }
    }

    #[test]
    fn historical_teacher_chain_widths_have_no_pb20_ceiling() {
        for width in [191usize, 216, 236, 346, 1024] {
            let active_width = width.min(216);
            let mut scheduler = PromptSetScheduler::new(config(width, active_width)).unwrap();
            drain(&mut scheduler);
            let receipt = scheduler.receipt();
            assert!(receipt.complete);
            assert_eq!(receipt.total_rows, width);
            assert_eq!(receipt.completed_rows, width);
            assert_eq!(receipt.maximum_active_rows_observed, active_width);
            assert_eq!(receipt.physical_slot_count, active_width);
        }
    }

    #[test]
    fn threshold_refill_preserves_slots_and_logical_order() {
        let mut scheduler = PromptSetScheduler::new(PromptSetSchedulerConfig {
            total_rows: 32,
            maximum_active_rows: 8,
            refill_minimum_rows: 4,
            tail_absorb_max_extra_rows: 0,
        })
        .unwrap();
        let initial = scheduler.start().unwrap();
        assert_eq!(initial.assignments.len(), 8);

        let first = scheduler
            .complete_rows(&[LogicalRowId(0), LogicalRowId(1)])
            .unwrap();
        assert_eq!(first.trigger, PromptSetRefillTrigger::Deferred);
        assert!(first.assignments.is_empty());

        let second = scheduler
            .complete_rows(&[LogicalRowId(2), LogicalRowId(3)])
            .unwrap();
        assert_eq!(second.trigger, PromptSetRefillTrigger::Threshold);
        assert_eq!(
            second.assignments,
            vec![
                PromptSetAssignment {
                    logical_row: LogicalRowId(8),
                    physical_slot: PhysicalSlotId(0),
                },
                PromptSetAssignment {
                    logical_row: LogicalRowId(9),
                    physical_slot: PhysicalSlotId(1),
                },
                PromptSetAssignment {
                    logical_row: LogicalRowId(10),
                    physical_slot: PhysicalSlotId(2),
                },
                PromptSetAssignment {
                    logical_row: LogicalRowId(11),
                    physical_slot: PhysicalSlotId(3),
                },
            ]
        );
    }

    #[test]
    fn short_tail_drains_without_waiting_for_an_impossible_threshold() {
        let mut scheduler = PromptSetScheduler::new(PromptSetSchedulerConfig {
            total_rows: 10,
            maximum_active_rows: 8,
            refill_minimum_rows: 4,
            tail_absorb_max_extra_rows: 0,
        })
        .unwrap();
        scheduler.start().unwrap();
        let decision = scheduler.complete_rows(&[LogicalRowId(0)]).unwrap();
        assert_eq!(decision.trigger, PromptSetRefillTrigger::TailDrain);
        assert_eq!(decision.assignments.len(), 1);
        assert_eq!(decision.assignments[0].logical_row, LogicalRowId(8));
    }

    #[test]
    fn rejects_stale_or_duplicate_completion_evidence() {
        let mut scheduler = PromptSetScheduler::new(config(32, 8)).unwrap();
        scheduler.start().unwrap();
        assert_eq!(
            scheduler.complete_rows(&[LogicalRowId(0), LogicalRowId(0)]),
            Err(PromptSetSchedulerError::DuplicateCompletion(LogicalRowId(
                0
            )))
        );
        scheduler.complete_rows(&[LogicalRowId(0)]).unwrap();
        assert_eq!(
            scheduler.complete_rows(&[LogicalRowId(0)]),
            Err(PromptSetSchedulerError::RowNotActive(LogicalRowId(0)))
        );
    }

    #[test]
    fn inventory_and_active_width_are_independent_contracts() {
        let scheduler = PromptSetScheduler::new(config(1024, 4)).unwrap();
        let receipt = scheduler.receipt();
        assert_eq!(receipt.total_rows, 1024);
        assert_eq!(receipt.physical_slot_count, 4);
        assert_eq!(receipt.configured_maximum_active_rows, 4);
        assert!(!receipt.started);
    }

    #[test]
    fn workflow_row_yields_compute_slot_and_resumes_with_same_lineage() {
        let mut scheduler = PromptSetScheduler::new(PromptSetSchedulerConfig {
            total_rows: 8,
            maximum_active_rows: 4,
            refill_minimum_rows: 1,
            tail_absorb_max_extra_rows: 0,
        })
        .unwrap();
        scheduler.start().unwrap();

        let yielded = scheduler.suspend_rows(&[LogicalRowId(1)]).unwrap();
        assert_eq!(yielded.trigger, PromptSetRefillTrigger::WorkflowYield);
        assert_eq!(yielded.suspended_rows, vec![LogicalRowId(1)]);
        assert_eq!(yielded.assignments[0].logical_row, LogicalRowId(4));
        assert_eq!(yielded.assignments[0].physical_slot, PhysicalSlotId(1));
        assert_eq!(yielded.waiting_rows, 1);

        let queued = scheduler.resume_rows(&[LogicalRowId(1)]).unwrap();
        assert_eq!(queued.trigger, PromptSetRefillTrigger::Deferred);
        assert_eq!(queued.resumed_rows, vec![LogicalRowId(1)]);
        assert!(queued.assignments.is_empty());

        let refilled = scheduler.complete_rows(&[LogicalRowId(0)]).unwrap();
        assert_eq!(refilled.assignments[0].logical_row, LogicalRowId(1));
        assert_eq!(refilled.assignments[0].physical_slot, PhysicalSlotId(0));
        assert_eq!(refilled.waiting_rows, 0);
        let receipt = scheduler.receipt();
        assert_eq!(
            receipt.active_rows
                + receipt.pending_rows
                + receipt.waiting_rows
                + receipt.completed_rows,
            receipt.total_rows
        );
    }
}
