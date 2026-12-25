use crate::{DenseMixerRolePlan, DenseTensorBinding, DenseTensorRolePlan};
use lokai_backend_cuda::{
    plan_contiguous_residency, CudaBackendError, CudaBlockDemand, CudaResidencyPlan,
    CudaResidencyRequest,
};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseResidencyPolicy {
    /// Memory retained for CUDA context, recurrent state, staging, and outputs.
    pub runtime_reserve_bytes: u64,
    /// Rows of the output head used by this execution shape.
    pub output_head_rows: usize,
    /// Optional operator/Phase-A bound. Hardware capacity remains authoritative.
    pub max_hot_blocks: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseBlockResidencyDemand {
    pub block_index: usize,
    pub mixer_f32_bytes: u64,
    pub ffn_f32_bytes: u64,
    pub total_f32_bytes: u64,
    pub mixer_source_bytes: u64,
    pub ffn_source_bytes: u64,
    pub total_source_bytes: u64,
    pub mixer_plan_slots: Vec<u64>,
    pub ffn_plan_slots: [u64; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseDeviceResidencyPlan {
    pub free_device_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub output_head_f32_bytes: u64,
    /// One maximum whole-block working set retained for the next streamed
    /// block when the admitted body cannot be fully resident.
    pub streaming_workspace_bytes: u64,
    pub available_block_bytes: u64,
    pub selected_blocks: Vec<usize>,
    pub selected_plan_slots: Vec<u64>,
    pub selected_mixer_f32_bytes: u64,
    pub selected_ffn_f32_bytes: u64,
    pub selected_total_f32_bytes: u64,
    pub first_streamed_block: Option<usize>,
    pub unallocated_bytes: u64,
    pub exact_f32_compute_contract: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DenseResidencyError {
    Backend(CudaBackendError),
    NumericOverflow(&'static str),
    InvalidOutputHeadShape(Vec<usize>),
}

impl fmt::Display for DenseResidencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DenseResidencyError {}

impl From<CudaBackendError> for DenseResidencyError {
    fn from(error: CudaBackendError) -> Self {
        Self::Backend(error)
    }
}

/// Build one exact, whole-block device working set from the model-owned role
/// plan. Partial FFN or mixer admission is intentionally rejected: the
/// backend either retains every large matrix for a block or streams the block.
pub fn plan_dense_device_residency(
    role_plan: &DenseTensorRolePlan,
    free_device_bytes: u64,
    policy: &DenseResidencyPolicy,
) -> Result<DenseDeviceResidencyPlan, DenseResidencyError> {
    let output_rows = policy
        .output_head_rows
        .min(role_plan.output_head.shape.first().copied().unwrap_or(0));
    let output_width = role_plan.output_head.shape.get(1).copied().ok_or_else(|| {
        DenseResidencyError::InvalidOutputHeadShape(role_plan.output_head.shape.clone())
    })?;
    let output_head_f32_bytes = checked_matrix_bytes(output_rows, output_width, "output_head")?;
    let demands = role_plan
        .blocks
        .iter()
        .map(block_residency_demand)
        .collect::<Result<Vec<_>, _>>()?;
    let backend_demands = dense_cuda_block_demands_from_demands(&demands);
    let backend_plan = plan_contiguous_residency(
        &backend_demands,
        &CudaResidencyRequest {
            free_device_bytes,
            runtime_reserve_bytes: policy.runtime_reserve_bytes,
            output_reserve_bytes: output_head_f32_bytes,
            max_hot_blocks: policy.max_hot_blocks,
        },
    )?;
    let selected_count = backend_plan.selected_blocks.len();
    let selected_mixer_f32_bytes = sum_demand_bytes(
        demands.iter().take(selected_count),
        |demand| demand.mixer_f32_bytes,
        "selected_mixer_f32_bytes",
    )?;
    let selected_ffn_f32_bytes = sum_demand_bytes(
        demands.iter().take(selected_count),
        |demand| demand.ffn_f32_bytes,
        "selected_ffn_f32_bytes",
    )?;

    Ok(DenseDeviceResidencyPlan {
        free_device_bytes,
        runtime_reserve_bytes: policy.runtime_reserve_bytes,
        output_head_f32_bytes,
        streaming_workspace_bytes: backend_plan.streaming_workspace_bytes,
        available_block_bytes: backend_plan.available_static_bytes,
        selected_blocks: backend_plan.selected_blocks,
        selected_plan_slots: backend_plan.selected_plan_slots,
        selected_mixer_f32_bytes,
        selected_ffn_f32_bytes,
        selected_total_f32_bytes: backend_plan.selected_resident_bytes,
        first_streamed_block: backend_plan.first_streamed_block,
        unallocated_bytes: backend_plan.unallocated_static_bytes,
        exact_f32_compute_contract: true,
    })
}

/// Convert the model-owned tensor roles into the platform-neutral block
/// demand contract consumed by the CUDA capacity and lease owner.
pub fn dense_cuda_block_demands(
    role_plan: &DenseTensorRolePlan,
) -> Result<Vec<CudaBlockDemand>, DenseResidencyError> {
    let demands = role_plan
        .blocks
        .iter()
        .map(block_residency_demand)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(dense_cuda_block_demands_from_demands(&demands))
}

/// Preserve the exact admitted Qwen plan when handing its lifecycle to the
/// backend owner; no hardware policy is recomputed at the engine call site.
pub fn dense_cuda_residency_plan(plan: &DenseDeviceResidencyPlan) -> CudaResidencyPlan {
    CudaResidencyPlan {
        free_device_bytes: plan.free_device_bytes,
        runtime_reserve_bytes: plan.runtime_reserve_bytes,
        output_reserve_bytes: plan.output_head_f32_bytes,
        streaming_workspace_bytes: plan.streaming_workspace_bytes,
        available_static_bytes: plan.available_block_bytes,
        selected_blocks: plan.selected_blocks.clone(),
        selected_plan_slots: plan.selected_plan_slots.clone(),
        selected_resident_bytes: plan.selected_total_f32_bytes,
        first_streamed_block: plan.first_streamed_block,
        unallocated_static_bytes: plan.unallocated_bytes,
    }
}

fn dense_cuda_block_demands_from_demands(
    demands: &[DenseBlockResidencyDemand],
) -> Vec<CudaBlockDemand> {
    demands
        .iter()
        .map(|demand| CudaBlockDemand {
            block_index: demand.block_index,
            resident_bytes: demand.total_f32_bytes,
            source_bytes: demand.total_source_bytes,
            plan_slots: demand
                .mixer_plan_slots
                .iter()
                .copied()
                .chain(demand.ffn_plan_slots)
                .collect(),
        })
        .collect()
}

pub fn block_residency_demand(
    block: &crate::DenseBlockRolePlan,
) -> Result<DenseBlockResidencyDemand, DenseResidencyError> {
    let mixer_bindings = match &block.mixer {
        DenseMixerRolePlan::Linear(plan) => vec![
            &plan.in_proj_qkv,
            &plan.in_proj_z,
            &plan.in_proj_a,
            &plan.in_proj_b,
            &plan.out_proj,
        ],
        DenseMixerRolePlan::Full(plan) => {
            vec![&plan.q_proj, &plan.k_proj, &plan.v_proj, &plan.o_proj]
        }
    };
    let mixer_f32_bytes = sum_binding_f32_bytes(&mixer_bindings, "mixer_f32_bytes")?;
    let ffn_bindings = [&block.gate, &block.up, &block.down];
    let ffn_f32_bytes = sum_binding_f32_bytes(&ffn_bindings, "ffn_f32_bytes")?;
    let mixer_source_bytes = sum_binding_source_bytes(&mixer_bindings, "mixer_source_bytes")?;
    let ffn_source_bytes = sum_binding_source_bytes(&ffn_bindings, "ffn_source_bytes")?;
    let total_f32_bytes =
        mixer_f32_bytes
            .checked_add(ffn_f32_bytes)
            .ok_or(DenseResidencyError::NumericOverflow(
                "block_total_f32_bytes",
            ))?;
    let total_source_bytes = mixer_source_bytes.checked_add(ffn_source_bytes).ok_or(
        DenseResidencyError::NumericOverflow("block_total_source_bytes"),
    )?;
    Ok(DenseBlockResidencyDemand {
        block_index: block.block_index,
        mixer_f32_bytes,
        ffn_f32_bytes,
        total_f32_bytes,
        mixer_source_bytes,
        ffn_source_bytes,
        total_source_bytes,
        mixer_plan_slots: mixer_bindings
            .iter()
            .map(|binding| binding.plan_slot)
            .collect(),
        ffn_plan_slots: [
            block.gate.plan_slot,
            block.up.plan_slot,
            block.down.plan_slot,
        ],
    })
}

fn sum_demand_bytes<'a>(
    mut demands: impl Iterator<Item = &'a DenseBlockResidencyDemand>,
    read: impl Fn(&DenseBlockResidencyDemand) -> u64,
    field: &'static str,
) -> Result<u64, DenseResidencyError> {
    demands.try_fold(0u64, |total, demand| {
        total
            .checked_add(read(demand))
            .ok_or(DenseResidencyError::NumericOverflow(field))
    })
}

fn sum_binding_source_bytes(
    bindings: &[&DenseTensorBinding],
    field: &'static str,
) -> Result<u64, DenseResidencyError> {
    bindings.iter().try_fold(0u64, |total, binding| {
        total
            .checked_add(binding.source_bytes)
            .ok_or(DenseResidencyError::NumericOverflow(field))
    })
}

fn sum_binding_f32_bytes(
    bindings: &[&DenseTensorBinding],
    field: &'static str,
) -> Result<u64, DenseResidencyError> {
    bindings.iter().try_fold(0u64, |total, binding| {
        total
            .checked_add(binding_f32_bytes(binding)?)
            .ok_or(DenseResidencyError::NumericOverflow(field))
    })
}

fn binding_f32_bytes(binding: &DenseTensorBinding) -> Result<u64, DenseResidencyError> {
    let values = binding.shape.iter().try_fold(1u64, |product, dimension| {
        product
            .checked_mul(*dimension as u64)
            .ok_or(DenseResidencyError::NumericOverflow("binding_values"))
    })?;
    values
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or(DenseResidencyError::NumericOverflow("binding_f32_bytes"))
}

fn checked_matrix_bytes(
    rows: usize,
    columns: usize,
    field: &'static str,
) -> Result<u64, DenseResidencyError> {
    (rows as u64)
        .checked_mul(columns as u64)
        .and_then(|values| values.checked_mul(std::mem::size_of::<f32>() as u64))
        .ok_or(DenseResidencyError::NumericOverflow(field))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DenseBlockRolePlan, DenseLinearAttentionRolePlan};

    fn binding(slot: u64, role: &'static str, shape: Vec<usize>) -> DenseTensorBinding {
        DenseTensorBinding {
            plan_slot: slot,
            role,
            name: format!("tensor.{slot}"),
            mlf_relative_path: format!("tensor.{slot}_s000000.mlf"),
            source_bytes: shape.iter().product::<usize>() as u64 * 2,
            shape,
            qtype: "BF16".into(),
        }
    }

    fn block(index: usize, first_slot: u64) -> DenseBlockRolePlan {
        let mut slot = first_slot;
        let mut next = |role, shape| {
            let value = binding(slot, role, shape);
            slot += 1;
            value
        };
        DenseBlockRolePlan {
            block_index: index,
            input_norm: next("input_norm", vec![4]),
            mixer: DenseMixerRolePlan::Linear(Box::new(DenseLinearAttentionRolePlan {
                in_proj_qkv: next("linear.in_proj_qkv", vec![6, 4]),
                in_proj_z: next("linear.in_proj_z", vec![4, 4]),
                in_proj_a: next("linear.in_proj_a", vec![2, 4]),
                in_proj_b: next("linear.in_proj_b", vec![2, 4]),
                conv1d: next("linear.conv1d", vec![4, 4]),
                a_log: next("linear.a_log", vec![4]),
                dt_bias: next("linear.dt_bias", vec![4]),
                norm: next("linear.norm", vec![4]),
                out_proj: next("linear.out_proj", vec![4, 4]),
            })),
            post_attention_norm: next("post_attention_norm", vec![4]),
            gate: next("ffn.gate", vec![8, 4]),
            up: next("ffn.up", vec![8, 4]),
            down: next("ffn.down", vec![4, 8]),
        }
    }

    fn role_plan() -> DenseTensorRolePlan {
        DenseTensorRolePlan {
            family: crate::DenseFamily::Qwen36,
            tensor_namespace: crate::DenseTensorNamespace::HfQwen36Native,
            embedding: binding(1, "embedding", vec![16, 4]),
            blocks: vec![block(0, 2), block(1, 20), block(2, 38)],
            final_norm: binding(60, "final_norm", vec![4]),
            output_head: binding(61, "output_head", vec![16, 4]),
            fingerprint_sha256: [7; 32],
        }
    }

    #[test]
    fn admits_only_complete_blocks_with_stable_slots() {
        let plan = role_plan();
        let demand = block_residency_demand(&plan.blocks[0]).unwrap();
        assert_eq!(demand.mixer_f32_bytes, 288);
        assert_eq!(demand.ffn_f32_bytes, 384);
        assert_eq!(demand.total_f32_bytes, 672);
        assert_eq!(demand.mixer_source_bytes, 144);
        assert_eq!(demand.ffn_source_bytes, 192);
        assert_eq!(demand.total_source_bytes, 336);

        let residence = plan_dense_device_residency(
            &plan,
            1_508,
            &DenseResidencyPolicy {
                runtime_reserve_bytes: 100,
                output_head_rows: 4,
                max_hot_blocks: None,
            },
        )
        .unwrap();
        assert_eq!(residence.output_head_f32_bytes, 64);
        assert_eq!(residence.streaming_workspace_bytes, 672);
        assert_eq!(residence.selected_blocks, vec![0]);
        assert_eq!(residence.first_streamed_block, Some(1));
        assert_eq!(residence.selected_plan_slots.len(), 8);
        assert!(residence.exact_f32_compute_contract);
    }

    #[test]
    fn operator_bound_never_overrides_hardware_budget() {
        let plan = role_plan();
        let residence = plan_dense_device_residency(
            &plan,
            10_000,
            &DenseResidencyPolicy {
                runtime_reserve_bytes: 0,
                output_head_rows: 0,
                max_hot_blocks: Some(1),
            },
        )
        .unwrap();
        assert_eq!(residence.selected_blocks, vec![0]);
        assert_eq!(residence.first_streamed_block, Some(1));
        assert_eq!(residence.streaming_workspace_bytes, 672);
    }

    #[test]
    fn omits_streaming_workspace_when_the_whole_admitted_body_fits() {
        let plan = role_plan();
        let residence = plan_dense_device_residency(
            &plan,
            10_000,
            &DenseResidencyPolicy {
                runtime_reserve_bytes: 100,
                output_head_rows: 16,
                max_hot_blocks: None,
            },
        )
        .unwrap();
        assert_eq!(residence.selected_blocks, vec![0, 1, 2]);
        assert_eq!(residence.first_streamed_block, None);
        assert_eq!(residence.streaming_workspace_bytes, 0);
    }
}
