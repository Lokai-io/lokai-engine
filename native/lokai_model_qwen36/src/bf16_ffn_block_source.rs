//! Exact MLF source binding for the independent dense-BF16 FFN block.

use crate::{DenseBlockRolePlan, DenseTensorBinding, DenseTensorRolePlan};
use lokai_backend_cuda::exact_device_source::{
    CudaExactDeviceSourceStage, CudaExactDeviceSourceView,
};
use lokai_backend_cuda::exact_source_pipeline::{CudaExactSourceIsland, CudaExactSourceSpec};
use lokai_backend_cuda::execution::{
    CudaCompletionScope, CudaDemandAuthority, CudaExecutionStage, CudaSourceDemand, CudaSubmission,
};
use lokai_runtime_core::MlfSourceCatalog;
use std::collections::BTreeMap;

pub const QWEN36_BF16_FFN_BLOCK_SOURCE_COUNT: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16FfnBlockDeviceSources {
    pub block_index: usize,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub projection_weight_device_addresses: [u64; 3],
    pub projection_identity_sha256: [[u8; 32]; 3],
    pub exact_source_count: usize,
}

/// Compile one exact source island containing only gate, up, and down BF16
/// matrices. No mixer, normalization, output, vision, or MTP source is read.
pub fn qwen36_bf16_ffn_block_source_island(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    block_index: usize,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    let block = dense_block(role_plan, block_index)?;
    let bindings = ffn_bindings(block);
    let mut demands = Vec::with_capacity(bindings.len());
    let mut sources = Vec::with_capacity(bindings.len());
    for binding in bindings {
        require_bf16(binding, block_index)?;
        let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
            format!(
                "qwen36_bf16_ffn_source_catalog_slot_missing:b{block_index}:slot{}",
                binding.plan_slot
            )
        })?;
        let source_bytes = coordinate
            .source_end
            .checked_sub(coordinate.source_offset)
            .ok_or_else(|| {
                format!(
                    "qwen36_bf16_ffn_source_coordinate_invalid:b{block_index}:slot{}",
                    binding.plan_slot
                )
            })?;
        if source_bytes != binding.source_bytes {
            return Err(format!(
                "qwen36_bf16_ffn_source_bytes_changed:b{block_index}:slot{}:{source_bytes}!={}",
                binding.plan_slot, binding.source_bytes
            ));
        }
        demands.push(CudaSourceDemand {
            identity_sha256: coordinate.identity_sha256,
            plan_slot: coordinate.plan_slot,
            source_bytes,
            authority: CudaDemandAuthority::Exact,
        });
        sources.push(CudaExactSourceSpec {
            identity_sha256: coordinate.identity_sha256,
            plan_slot: coordinate.plan_slot,
            path: coordinate.path.clone(),
            source_offset: coordinate.source_offset,
            source_bytes,
        });
    }
    let demand_count = u16::try_from(demands.len())
        .map_err(|_| "qwen36_bf16_ffn_source_count_overflow".to_string())?;
    let submission = CudaSubmission {
        submission_id: token_ordinal
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(block_index as u64 + 501))
            .ok_or_else(|| "qwen36_bf16_ffn_submission_id_overflow".to_string())?,
        token_ordinal,
        block_ordinal: block_index as u32,
        group_ordinal: 1,
        priority: u16::try_from(block_index)
            .map_err(|_| "qwen36_bf16_ffn_priority_overflow".to_string())?,
        // The exact-source contract reserves StreamedBlockIsland for a
        // complete block-owned lifecycle. group_ordinal keeps this FFN island
        // distinct from the mixer island without weakening that contract.
        stage: CudaExecutionStage::ModelBlockBody,
        completion_scope: CudaCompletionScope::StreamedBlockIsland,
        source: None,
        source_demands: demands,
        source_demand_block_counts: vec![demand_count],
    };
    CudaExactSourceIsland::bind(&submission, sources)
        .map_err(|error| format!("qwen36_bf16_ffn_source_island:{error}"))
}

/// Bind exact device views to gate, up, and down in execution order. Returned
/// addresses remain valid only while the parent device stage stays owned.
pub fn bind_qwen36_bf16_ffn_block_device_sources(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36Bf16FfnBlockDeviceSources, String> {
    let block_index = stage.first_block_ordinal() as usize;
    let block = dense_block(role_plan, block_index)?;
    let bindings = ffn_bindings(block);
    validate_views(catalog, block_index, &bindings, stage.views())?;
    let by_slot = stage
        .views()
        .iter()
        .map(|view| (view.plan_slot, view))
        .collect::<BTreeMap<_, _>>();
    let projection_weight_device_addresses = bindings.map(|binding| {
        by_slot
            .get(&binding.plan_slot)
            .expect("validated BF16 FFN binding")
            .device_pointer() as usize as u64
    });
    let projection_identity_sha256 = bindings.map(|binding| {
        by_slot
            .get(&binding.plan_slot)
            .expect("validated BF16 FFN binding")
            .identity_sha256
    });
    Ok(Qwen36Bf16FfnBlockDeviceSources {
        block_index,
        role_plan_fingerprint_sha256: role_plan.fingerprint_sha256,
        projection_weight_device_addresses,
        projection_identity_sha256,
        exact_source_count: stage.views().len(),
    })
}

fn dense_block(
    role_plan: &DenseTensorRolePlan,
    block_index: usize,
) -> Result<&DenseBlockRolePlan, String> {
    if role_plan.fingerprint_sha256 == [0; 32] {
        return Err("qwen36_bf16_ffn_role_fingerprint_missing".into());
    }
    let block = role_plan
        .blocks
        .get(block_index)
        .ok_or_else(|| format!("qwen36_bf16_ffn_role_missing:b{block_index}"))?;
    if block.block_index != block_index {
        return Err(format!(
            "qwen36_bf16_ffn_role_order:b{block_index}!={}",
            block.block_index
        ));
    }
    Ok(block)
}

fn ffn_bindings(block: &DenseBlockRolePlan) -> [&DenseTensorBinding; 3] {
    [&block.gate, &block.up, &block.down]
}

fn require_bf16(binding: &DenseTensorBinding, block_index: usize) -> Result<(), String> {
    if binding.qtype.eq_ignore_ascii_case("BF16") {
        Ok(())
    } else {
        Err(format!(
            "qwen36_bf16_ffn_source_qtype:b{block_index}:{}:{}!=BF16",
            binding.role, binding.qtype
        ))
    }
}

fn validate_views(
    catalog: &MlfSourceCatalog,
    block_index: usize,
    bindings: &[&DenseTensorBinding],
    views: &[CudaExactDeviceSourceView],
) -> Result<(), String> {
    if views.len() != bindings.len() {
        return Err(format!(
            "qwen36_bf16_ffn_device_source_count:b{block_index}:{}!={}",
            views.len(),
            bindings.len()
        ));
    }
    for (ordinal, (binding, view)) in bindings.iter().zip(views).enumerate() {
        require_bf16(binding, block_index)?;
        if view.plan_slot != binding.plan_slot {
            return Err(format!(
                "qwen36_bf16_ffn_source_order:b{block_index}:i{ordinal}:{}!={}",
                view.plan_slot, binding.plan_slot
            ));
        }
        let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
            format!(
                "qwen36_bf16_ffn_source_catalog_slot_missing:b{block_index}:slot{}",
                binding.plan_slot
            )
        })?;
        let catalog_bytes = coordinate
            .source_end
            .saturating_sub(coordinate.source_offset);
        if view.identity_sha256 != coordinate.identity_sha256 {
            return Err(format!(
                "qwen36_bf16_ffn_source_identity_changed:b{block_index}:slot{}",
                binding.plan_slot
            ));
        }
        if view.source_bytes != binding.source_bytes || view.source_bytes != catalog_bytes {
            return Err(format!(
                "qwen36_bf16_ffn_source_bytes_changed:b{block_index}:slot{}:{}!={}!={catalog_bytes}",
                binding.plan_slot, view.source_bytes, binding.source_bytes
            ));
        }
        if view.device_pointer().is_null() {
            return Err(format!(
                "qwen36_bf16_ffn_device_source_missing:b{block_index}:slot{}",
                binding.plan_slot
            ));
        }
    }
    Ok(())
}
