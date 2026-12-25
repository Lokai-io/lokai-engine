//! Bounded exact-source lookahead for one governed Vulkan token.
//!
//! This queue grants source-preparation authority only. Compute submission and
//! completion remain owned by the runtime scheduler and execution port.

use crate::execution::{validate_island_source_plan, VulkanIslandSourcePlan};
use std::collections::{BTreeSet, VecDeque};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanSourceQueueLimits {
    pub maximum_plans: usize,
    pub maximum_demands: usize,
    pub maximum_working_bytes: u64,
    pub maximum_source_readers: u16,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VulkanSourceQueueReceipt {
    pub token_ordinal: Option<u64>,
    pub admitted_plans: usize,
    pub admitted_demands: usize,
    pub declared_source_bytes: u64,
    pub maximum_source_readers: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VulkanSourceQueueError {
    EmptyLimit(&'static str),
    Contract(String),
    MixedTokenOrdinals { expected: u64, actual: u64 },
    DuplicateFirstBlock(u32),
    UnorderedFirstBlock { previous: u32, actual: u32 },
    PlanLimitExceeded { maximum: usize, actual: usize },
    DemandLimitExceeded { maximum: usize, actual: usize },
    WorkingSetExceeded { maximum: u64, actual: u64 },
    SourceReaderLimitExceeded { maximum: u16, actual: u16 },
    NumericOverflow(&'static str),
}

impl fmt::Display for VulkanSourceQueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VulkanSourceQueueError {}

#[derive(Clone, Debug)]
pub struct VulkanSourcePlanQueue {
    limits: VulkanSourceQueueLimits,
    pending: VecDeque<VulkanIslandSourcePlan>,
    receipt: VulkanSourceQueueReceipt,
}

impl VulkanSourcePlanQueue {
    pub fn new(limits: VulkanSourceQueueLimits) -> Result<Self, VulkanSourceQueueError> {
        if limits.maximum_plans == 0 {
            return Err(VulkanSourceQueueError::EmptyLimit("maximum_plans"));
        }
        if limits.maximum_demands == 0 {
            return Err(VulkanSourceQueueError::EmptyLimit("maximum_demands"));
        }
        if limits.maximum_working_bytes == 0 {
            return Err(VulkanSourceQueueError::EmptyLimit("maximum_working_bytes"));
        }
        if limits.maximum_source_readers == 0 {
            return Err(VulkanSourceQueueError::EmptyLimit("maximum_source_readers"));
        }
        Ok(Self {
            limits,
            pending: VecDeque::new(),
            receipt: VulkanSourceQueueReceipt::default(),
        })
    }

    /// Atomically replace the prior token's metadata with a complete exact
    /// source plan. Failure leaves the already-admitted queue unchanged.
    pub fn admit_token(
        &mut self,
        plans: &[VulkanIslandSourcePlan],
    ) -> Result<VulkanSourceQueueReceipt, VulkanSourceQueueError> {
        if plans.len() > self.limits.maximum_plans {
            return Err(VulkanSourceQueueError::PlanLimitExceeded {
                maximum: self.limits.maximum_plans,
                actual: plans.len(),
            });
        }

        let token_ordinal = plans.first().map(|plan| plan.token_ordinal);
        let mut first_blocks = BTreeSet::new();
        let mut previous_block = None;
        let mut demand_count = 0usize;
        let mut declared_source_bytes = 0u64;
        let mut maximum_source_readers = 0u16;
        for plan in plans {
            validate_island_source_plan(plan)
                .map_err(|error| VulkanSourceQueueError::Contract(error.to_string()))?;
            if plan.token_ordinal != token_ordinal.expect("non-empty plan list") {
                return Err(VulkanSourceQueueError::MixedTokenOrdinals {
                    expected: token_ordinal.expect("non-empty plan list"),
                    actual: plan.token_ordinal,
                });
            }
            if !first_blocks.insert(plan.first_block_ordinal) {
                return Err(VulkanSourceQueueError::DuplicateFirstBlock(
                    plan.first_block_ordinal,
                ));
            }
            if previous_block.is_some_and(|previous| plan.first_block_ordinal <= previous) {
                return Err(VulkanSourceQueueError::UnorderedFirstBlock {
                    previous: previous_block.expect("checked above"),
                    actual: plan.first_block_ordinal,
                });
            }
            previous_block = Some(plan.first_block_ordinal);
            if plan.maximum_working_bytes > self.limits.maximum_working_bytes {
                return Err(VulkanSourceQueueError::WorkingSetExceeded {
                    maximum: self.limits.maximum_working_bytes,
                    actual: plan.maximum_working_bytes,
                });
            }
            if plan.source_reader_count > self.limits.maximum_source_readers {
                return Err(VulkanSourceQueueError::SourceReaderLimitExceeded {
                    maximum: self.limits.maximum_source_readers,
                    actual: plan.source_reader_count,
                });
            }
            demand_count = demand_count
                .checked_add(plan.source_demands.len())
                .ok_or(VulkanSourceQueueError::NumericOverflow("demand_count"))?;
            declared_source_bytes =
                plan.source_demands
                    .iter()
                    .try_fold(declared_source_bytes, |total, demand| {
                        total.checked_add(demand.source_bytes).ok_or(
                            VulkanSourceQueueError::NumericOverflow("declared_source_bytes"),
                        )
                    })?;
            maximum_source_readers = maximum_source_readers.max(plan.source_reader_count);
        }
        if demand_count > self.limits.maximum_demands {
            return Err(VulkanSourceQueueError::DemandLimitExceeded {
                maximum: self.limits.maximum_demands,
                actual: demand_count,
            });
        }

        let receipt = VulkanSourceQueueReceipt {
            token_ordinal,
            admitted_plans: plans.len(),
            admitted_demands: demand_count,
            declared_source_bytes,
            maximum_source_readers,
        };
        self.pending = plans.iter().cloned().collect();
        self.receipt = receipt.clone();
        Ok(receipt)
    }

    pub fn claim_next(&mut self) -> Option<VulkanIslandSourcePlan> {
        self.pending.pop_front()
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn receipt(&self) -> &VulkanSourceQueueReceipt {
        &self.receipt
    }

    pub fn clear(&mut self) {
        self.pending.clear();
        self.receipt = VulkanSourceQueueReceipt::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{VulkanDemandAuthority, VulkanSourceDemand};

    fn demand(slot: u64) -> VulkanSourceDemand {
        VulkanSourceDemand {
            identity_sha256: [slot as u8; 32],
            plan_slot: slot,
            source_bytes: 4096,
            authority: VulkanDemandAuthority::Exact,
        }
    }

    fn plan(token: u64, first_block: u32, first_slot: u64) -> VulkanIslandSourcePlan {
        VulkanIslandSourcePlan {
            token_ordinal: token,
            first_block_ordinal: first_block,
            source_demands: (first_slot..first_slot + 8).map(demand).collect(),
            source_demand_block_counts: vec![2, 2, 2, 2],
            source_reader_count: 4,
            maximum_working_bytes: 672_664_000,
        }
    }

    fn queue() -> VulkanSourcePlanQueue {
        VulkanSourcePlanQueue::new(VulkanSourceQueueLimits {
            maximum_plans: 16,
            maximum_demands: 640,
            maximum_working_bytes: 805_306_368,
            maximum_source_readers: 4,
        })
        .unwrap()
    }

    #[test]
    fn complete_token_plan_is_admitted_and_claimed_in_block_order() {
        let mut queue = queue();
        let receipt = queue
            .admit_token(&[plan(3, 0, 1), plan(3, 4, 9), plan(3, 8, 17)])
            .unwrap();
        assert_eq!(receipt.admitted_plans, 3);
        assert_eq!(receipt.admitted_demands, 24);
        assert_eq!(receipt.declared_source_bytes, 24 * 4096);
        assert_eq!(receipt.maximum_source_readers, 4);
        assert_eq!(queue.claim_next().unwrap().first_block_ordinal, 0);
        assert_eq!(queue.claim_next().unwrap().first_block_ordinal, 4);
        assert_eq!(queue.pending_count(), 1);
    }

    #[test]
    fn failed_replacement_is_transactional() {
        let mut queue = queue();
        queue.admit_token(&[plan(3, 0, 1)]).unwrap();
        let error = queue
            .admit_token(&[plan(4, 4, 9), plan(4, 0, 1)])
            .unwrap_err();
        assert!(matches!(
            error,
            VulkanSourceQueueError::UnorderedFirstBlock { .. }
        ));
        assert_eq!(queue.pending_count(), 1);
        assert_eq!(queue.receipt().token_ordinal, Some(3));
    }

    #[test]
    fn qwen64_four_block_shape_fits_one_bounded_metadata_wave() {
        let plans = (0..16u32)
            .map(|island| {
                let first_slot = 1 + u64::from(island) * 35;
                VulkanIslandSourcePlan {
                    token_ordinal: 7,
                    first_block_ordinal: island * 4,
                    source_demands: (first_slot..first_slot + 35).map(demand).collect(),
                    source_demand_block_counts: vec![9, 9, 9, 8],
                    source_reader_count: 4,
                    maximum_working_bytes: 672_664_000,
                }
            })
            .collect::<Vec<_>>();
        let mut queue = queue();
        let receipt = queue.admit_token(&plans).unwrap();
        assert_eq!(receipt.admitted_plans, 16);
        assert_eq!(receipt.admitted_demands, 560);
        assert_eq!(receipt.declared_source_bytes, 560 * 4096);
        assert_eq!(queue.pending_count(), 16);
    }

    #[test]
    fn queue_cannot_raise_phase_a_working_set_or_reader_bounds() {
        let mut queue = queue();
        let mut over_readers = plan(3, 0, 1);
        over_readers.source_reader_count = 5;
        assert!(matches!(
            queue.admit_token(&[over_readers]).unwrap_err(),
            VulkanSourceQueueError::Contract(_)
                | VulkanSourceQueueError::SourceReaderLimitExceeded { .. }
        ));

        let mut over_memory = plan(3, 0, 1);
        over_memory.maximum_working_bytes = 805_306_369;
        assert_eq!(
            queue.admit_token(&[over_memory]).unwrap_err(),
            VulkanSourceQueueError::WorkingSetExceeded {
                maximum: 805_306_368,
                actual: 805_306_369,
            }
        );
    }
}
