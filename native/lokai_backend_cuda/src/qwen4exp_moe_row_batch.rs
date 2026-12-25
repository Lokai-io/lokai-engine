use serde::Serialize;
use std::fmt;

pub const QWEN4EXP_MOE_ROW_BATCH_PLAN_SCHEMA: &str = "lokai.qwen4exp.moe_row_batch_plan.v1";

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Qwen4ExpMoeRowBatchPlan {
    pub schema_version: &'static str,
    pub token_count: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub task_count: usize,
    pub expert_task_offsets: Vec<usize>,
    pub grouped_row_indices: Vec<usize>,
    pub grouped_route_indices: Vec<usize>,
    pub grouped_expert_indices: Vec<usize>,
    pub grouped_route_weights: Vec<f32>,
    pub grouped_to_row_major: Vec<usize>,
    pub row_major_to_grouped: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen4ExpMoeRowBatchPlanError {
    RequiresMultipleRows,
    EmptyExpertSet,
    EmptyTopK,
    TopKExceedsExperts,
    TaskCountOverflow,
    RouteLengthMismatch,
    NonFiniteRouteWeight {
        row: usize,
        route: usize,
    },
    ExpertOutOfRange {
        row: usize,
        route: usize,
        expert: usize,
        num_experts: usize,
    },
    DuplicateExpertInRow {
        row: usize,
        expert: usize,
    },
}

impl fmt::Display for Qwen4ExpMoeRowBatchPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for Qwen4ExpMoeRowBatchPlanError {}

pub fn plan_qwen4exp_moe_row_batch(
    token_count: usize,
    num_experts: usize,
    top_k: usize,
    routing_scores: &[f32],
    expert_indices: &[usize],
) -> Result<Qwen4ExpMoeRowBatchPlan, Qwen4ExpMoeRowBatchPlanError> {
    if token_count < 2 {
        return Err(Qwen4ExpMoeRowBatchPlanError::RequiresMultipleRows);
    }
    if num_experts == 0 {
        return Err(Qwen4ExpMoeRowBatchPlanError::EmptyExpertSet);
    }
    if top_k == 0 {
        return Err(Qwen4ExpMoeRowBatchPlanError::EmptyTopK);
    }
    if top_k > num_experts {
        return Err(Qwen4ExpMoeRowBatchPlanError::TopKExceedsExperts);
    }
    let task_count = token_count
        .checked_mul(top_k)
        .ok_or(Qwen4ExpMoeRowBatchPlanError::TaskCountOverflow)?;
    if routing_scores.len() != task_count || expert_indices.len() != task_count {
        return Err(Qwen4ExpMoeRowBatchPlanError::RouteLengthMismatch);
    }

    let mut expert_counts = vec![0usize; num_experts];
    let mut last_seen_row = vec![usize::MAX; num_experts];
    for row in 0..token_count {
        for route in 0..top_k {
            let row_major = row * top_k + route;
            let expert = expert_indices[row_major];
            let weight = routing_scores[row_major];
            if !weight.is_finite() {
                return Err(Qwen4ExpMoeRowBatchPlanError::NonFiniteRouteWeight { row, route });
            }
            if expert >= num_experts {
                return Err(Qwen4ExpMoeRowBatchPlanError::ExpertOutOfRange {
                    row,
                    route,
                    expert,
                    num_experts,
                });
            }
            if last_seen_row[expert] == row {
                return Err(Qwen4ExpMoeRowBatchPlanError::DuplicateExpertInRow { row, expert });
            }
            last_seen_row[expert] = row;
            expert_counts[expert] += 1;
        }
    }

    let mut expert_task_offsets = Vec::with_capacity(num_experts + 1);
    expert_task_offsets.push(0);
    for &count in &expert_counts {
        let next = expert_task_offsets.last().copied().unwrap_or(0) + count;
        expert_task_offsets.push(next);
    }

    // Stable scatter to each expert's interval preserves the previous
    // (expert, row, route) ordering without comparison-sorting every task.
    expert_counts.copy_from_slice(&expert_task_offsets[..num_experts]);
    let mut grouped_row_indices = vec![0; task_count];
    let mut grouped_route_indices = vec![0; task_count];
    let mut grouped_expert_indices = vec![0; task_count];
    let mut grouped_route_weights = vec![0.0; task_count];
    let mut grouped_to_row_major = vec![0; task_count];
    let mut row_major_to_grouped = vec![0usize; task_count];
    for (row, experts) in expert_indices.chunks_exact(top_k).enumerate() {
        for (route, &expert) in experts.iter().enumerate() {
            let row_major = row * top_k + route;
            let grouped = expert_counts[expert];
            expert_counts[expert] += 1;
            grouped_row_indices[grouped] = row;
            grouped_route_indices[grouped] = route;
            grouped_expert_indices[grouped] = expert;
            grouped_route_weights[grouped] = routing_scores[row_major];
            grouped_to_row_major[grouped] = row_major;
            row_major_to_grouped[row_major] = grouped;
        }
    }

    Ok(Qwen4ExpMoeRowBatchPlan {
        schema_version: QWEN4EXP_MOE_ROW_BATCH_PLAN_SCHEMA,
        token_count,
        num_experts,
        top_k,
        task_count,
        expert_task_offsets,
        grouped_row_indices,
        grouped_route_indices,
        grouped_expert_indices,
        grouped_route_weights,
        grouped_to_row_major,
        row_major_to_grouped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_routes_by_expert_and_preserves_exact_scatter_maps() {
        let scores = vec![0.6, 0.4, 0.7, 0.3, 0.55, 0.45];
        let experts = vec![3, 1, 1, 4, 3, 4];
        let plan = plan_qwen4exp_moe_row_batch(3, 6, 2, &scores, &experts).unwrap();

        assert_eq!(plan.schema_version, QWEN4EXP_MOE_ROW_BATCH_PLAN_SCHEMA);
        assert_eq!(plan.expert_task_offsets, vec![0, 0, 2, 2, 4, 6, 6]);
        assert_eq!(plan.grouped_expert_indices, vec![1, 1, 3, 3, 4, 4]);
        assert_eq!(plan.grouped_row_indices, vec![0, 1, 0, 2, 1, 2]);
        assert_eq!(plan.grouped_route_indices, vec![1, 0, 0, 0, 1, 1]);
        assert_eq!(plan.grouped_to_row_major, vec![1, 2, 0, 4, 3, 5]);
        assert_eq!(plan.row_major_to_grouped, vec![2, 0, 1, 4, 3, 5]);

        let restored = plan
            .row_major_to_grouped
            .iter()
            .map(|grouped| plan.grouped_route_weights[*grouped])
            .collect::<Vec<_>>();
        assert_eq!(restored, scores);
    }

    #[test]
    fn rejects_routes_that_cannot_preserve_pb1_semantics() {
        assert_eq!(
            plan_qwen4exp_moe_row_batch(1, 4, 2, &[0.5, 0.5], &[0, 1]),
            Err(Qwen4ExpMoeRowBatchPlanError::RequiresMultipleRows)
        );
        assert_eq!(
            plan_qwen4exp_moe_row_batch(2, 4, 2, &[0.5; 4], &[0, 0, 1, 2]),
            Err(Qwen4ExpMoeRowBatchPlanError::DuplicateExpertInRow { row: 0, expert: 0 })
        );
        assert_eq!(
            plan_qwen4exp_moe_row_batch(2, 4, 2, &[0.5, f32::NAN, 0.6, 0.4], &[0, 1, 2, 3]),
            Err(Qwen4ExpMoeRowBatchPlanError::NonFiniteRouteWeight { row: 0, route: 1 })
        );
        assert_eq!(
            plan_qwen4exp_moe_row_batch(2, 4, 2, &[0.5; 4], &[0, 4, 1, 2]),
            Err(Qwen4ExpMoeRowBatchPlanError::ExpertOutOfRange {
                row: 0,
                route: 1,
                expert: 4,
                num_experts: 4,
            })
        );
    }

    #[test]
    fn linear_plan_matches_sorted_order_and_weight_bits_on_wide_tiles() {
        for (rows, experts, top_k) in [(257, 256, 8), (4096, 256, 8), (4096, 512, 10)] {
            let routes: Vec<_> = (0..rows * top_k)
                .map(|i| (i / top_k * 43 + i % top_k * 37) % experts)
                .collect();
            let weights: Vec<_> = (0..routes.len())
                .map(|i| if i % 23 == 0 { -0.0 } else { (i % 97) as f32 / 97.0 })
                .collect();
            let plan = plan_qwen4exp_moe_row_batch(rows, experts, top_k, &weights, &routes).unwrap();
            let mut expected: Vec<_> = (0..routes.len()).collect();
            expected.sort_unstable_by_key(|&i| (routes[i], i));
            assert_eq!(plan.grouped_to_row_major, expected);
            for (grouped, &i) in expected.iter().enumerate() {
                assert_eq!(plan.row_major_to_grouped[i], grouped);
                assert_eq!(plan.grouped_expert_indices[grouped], routes[i]);
                assert_eq!(plan.grouped_route_weights[grouped].to_bits(), weights[i].to_bits());
            }
        }
    }
}
