//! Exact MLF source binding for the independent dense-BF16 full-attention block.

use crate::{DenseBlockRolePlan, DenseMixerRolePlan, DenseTensorBinding, DenseTensorRolePlan};
use lokai_backend_cuda::exact_device_source::{
    CudaExactDeviceSourceStage, CudaExactDeviceSourceView,
};
use lokai_backend_cuda::exact_source_pipeline::{
    CudaExactSourceIsland, CudaExactSourcePayload, CudaExactSourceSpec, CudaExactSourceStage,
};
use lokai_backend_cuda::execution::{
    CudaCompletionScope, CudaDemandAuthority, CudaExecutionStage, CudaSourceDemand, CudaSubmission,
};
use lokai_runtime_core::MlfSourceCatalog;
use std::collections::BTreeMap;

pub const QWEN36_BF16_FULL_ATTENTION_BLOCK_SOURCE_COUNT: usize = 6;
pub const QWEN36_BF16_FULL_ATTENTION_NORM_VALUES: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16FullAttentionBlockDeviceSources {
    pub block_index: usize,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub projection_weight_device_addresses: [u64; 4],
    pub projection_identity_sha256: [[u8; 32]; 4],
    pub norm_identity_sha256: [[u8; 32]; 2],
    pub exact_source_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen36Bf16FullAttentionHostSources {
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// Compile one exact source island containing only the four attention
/// projections and two QK-normalization vectors consumed by this block.
pub fn qwen36_bf16_full_attention_block_source_island(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    block_index: usize,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    let block = full_attention_block(role_plan, block_index)?;
    let bindings = full_attention_bindings(block)?;
    let mut demands = Vec::with_capacity(bindings.len());
    let mut sources = Vec::with_capacity(bindings.len());
    for binding in bindings {
        require_bf16(binding, block_index)?;
        let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
            format!(
                "qwen36_bf16_full_attention_catalog_slot_missing:b{block_index}:slot{}",
                binding.plan_slot
            )
        })?;
        let source_bytes = coordinate
            .source_end
            .checked_sub(coordinate.source_offset)
            .ok_or_else(|| {
                format!(
                    "qwen36_bf16_full_attention_coordinate_invalid:b{block_index}:slot{}",
                    binding.plan_slot
                )
            })?;
        if source_bytes != binding.source_bytes {
            return Err(format!(
                "qwen36_bf16_full_attention_source_bytes_changed:b{block_index}:slot{}:{source_bytes}!={}",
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
        .map_err(|_| "qwen36_bf16_full_attention_source_count_overflow".to_string())?;
    let submission = CudaSubmission {
        submission_id: token_ordinal
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(block_index as u64 + 251))
            .ok_or_else(|| "qwen36_bf16_full_attention_submission_id_overflow".to_string())?,
        token_ordinal,
        block_ordinal: block_index as u32,
        group_ordinal: 0,
        priority: u16::try_from(block_index)
            .map_err(|_| "qwen36_bf16_full_attention_priority_overflow".to_string())?,
        stage: CudaExecutionStage::ModelBlockBody,
        completion_scope: CudaCompletionScope::StreamedBlockIsland,
        source: None,
        source_demands: demands,
        source_demand_block_counts: vec![demand_count],
    };
    CudaExactSourceIsland::bind(&submission, sources)
        .map_err(|error| format!("qwen36_bf16_full_attention_source_island:{error}"))
}

/// Bind the four large projection matrices directly from the retained device
/// stage. Addresses remain valid only while that stage remains owned.
pub fn bind_qwen36_bf16_full_attention_block_device_sources(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36Bf16FullAttentionBlockDeviceSources, String> {
    let block_index = stage.first_block_ordinal() as usize;
    let block = full_attention_block(role_plan, block_index)?;
    let bindings = full_attention_bindings(block)?;
    validate_device_views(catalog, block_index, &bindings, stage.views())?;
    let by_slot = stage
        .views()
        .iter()
        .map(|view| (view.plan_slot, view))
        .collect::<BTreeMap<_, _>>();
    let DenseMixerRolePlan::Full(full) = &block.mixer else {
        unreachable!("full_attention_block already validated")
    };
    let projections = [&full.q_proj, &full.k_proj, &full.v_proj, &full.o_proj];
    let norms = [&full.q_norm, &full.k_norm];
    Ok(Qwen36Bf16FullAttentionBlockDeviceSources {
        block_index,
        role_plan_fingerprint_sha256: role_plan.fingerprint_sha256,
        projection_weight_device_addresses: projections.map(|binding| {
            by_slot
                .get(&binding.plan_slot)
                .expect("validated BF16 full-attention projection")
                .device_pointer() as usize as u64
        }),
        projection_identity_sha256: projections.map(|binding| {
            by_slot
                .get(&binding.plan_slot)
                .expect("validated BF16 full-attention projection")
                .identity_sha256
        }),
        norm_identity_sha256: norms.map(|binding| {
            by_slot
                .get(&binding.plan_slot)
                .expect("validated BF16 full-attention norm")
                .identity_sha256
        }),
        exact_source_count: stage.views().len(),
    })
}

/// Decode only the two small BF16 norm vectors during model activation. The
/// projection matrices never materialize as host F32 values.
pub fn decode_qwen36_bf16_full_attention_host_sources(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    stage: &CudaExactSourceStage,
) -> Result<Qwen36Bf16FullAttentionHostSources, String> {
    let block_index = stage.first_block_ordinal as usize;
    let block = full_attention_block(role_plan, block_index)?;
    let bindings = full_attention_bindings(block)?;
    validate_host_payloads(catalog, block_index, &bindings, &stage.payloads)?;
    let by_slot = stage
        .payloads
        .iter()
        .map(|payload| (payload.plan_slot, payload))
        .collect::<BTreeMap<_, _>>();
    let DenseMixerRolePlan::Full(full) = &block.mixer else {
        unreachable!("full_attention_block already validated")
    };
    Ok(Qwen36Bf16FullAttentionHostSources {
        q_norm: decode_binding(&by_slot, &full.q_norm, block_index)?,
        k_norm: decode_binding(&by_slot, &full.k_norm, block_index)?,
    })
}

fn full_attention_block(
    role_plan: &DenseTensorRolePlan,
    block_index: usize,
) -> Result<&DenseBlockRolePlan, String> {
    if role_plan.fingerprint_sha256 == [0; 32] {
        return Err("qwen36_bf16_full_attention_role_fingerprint_missing".into());
    }
    let block = role_plan
        .blocks
        .get(block_index)
        .ok_or_else(|| format!("qwen36_bf16_full_attention_role_missing:b{block_index}"))?;
    if block.block_index != block_index {
        return Err(format!(
            "qwen36_bf16_full_attention_role_order:b{block_index}!={}",
            block.block_index
        ));
    }
    if !matches!(block.mixer, DenseMixerRolePlan::Full(_)) {
        return Err(format!(
            "qwen36_bf16_full_attention_role_not_full:b{block_index}"
        ));
    }
    Ok(block)
}

fn full_attention_bindings(
    block: &DenseBlockRolePlan,
) -> Result<[&DenseTensorBinding; QWEN36_BF16_FULL_ATTENTION_BLOCK_SOURCE_COUNT], String> {
    let DenseMixerRolePlan::Full(full) = &block.mixer else {
        return Err(format!(
            "qwen36_bf16_full_attention_role_not_full:b{}",
            block.block_index
        ));
    };
    Ok([
        &full.q_proj,
        &full.k_proj,
        &full.v_proj,
        &full.o_proj,
        &full.q_norm,
        &full.k_norm,
    ])
}

fn require_bf16(binding: &DenseTensorBinding, block_index: usize) -> Result<(), String> {
    if binding.qtype.eq_ignore_ascii_case("BF16") {
        Ok(())
    } else {
        Err(format!(
            "qwen36_bf16_full_attention_qtype:b{block_index}:{}:{}!=BF16",
            binding.role, binding.qtype
        ))
    }
}

fn validate_device_views(
    catalog: &MlfSourceCatalog,
    block_index: usize,
    bindings: &[&DenseTensorBinding],
    views: &[CudaExactDeviceSourceView],
) -> Result<(), String> {
    if views.len() != bindings.len() {
        return Err(format!(
            "qwen36_bf16_full_attention_device_source_count:b{block_index}:{}!={}",
            views.len(),
            bindings.len()
        ));
    }
    for (ordinal, (binding, view)) in bindings.iter().zip(views).enumerate() {
        validate_source_identity(
            catalog,
            block_index,
            ordinal,
            binding,
            view.plan_slot,
            view.identity_sha256,
            view.source_bytes,
        )?;
        if view.device_pointer().is_null() {
            return Err(format!(
                "qwen36_bf16_full_attention_device_source_missing:b{block_index}:slot{}",
                binding.plan_slot
            ));
        }
    }
    Ok(())
}

fn validate_host_payloads(
    catalog: &MlfSourceCatalog,
    block_index: usize,
    bindings: &[&DenseTensorBinding],
    payloads: &[CudaExactSourcePayload],
) -> Result<(), String> {
    if payloads.len() != bindings.len() {
        return Err(format!(
            "qwen36_bf16_full_attention_host_source_count:b{block_index}:{}!={}",
            payloads.len(),
            bindings.len()
        ));
    }
    for (ordinal, (binding, payload)) in bindings.iter().zip(payloads).enumerate() {
        validate_source_identity(
            catalog,
            block_index,
            ordinal,
            binding,
            payload.plan_slot,
            payload.identity_sha256,
            payload.len() as u64,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_source_identity(
    catalog: &MlfSourceCatalog,
    block_index: usize,
    ordinal: usize,
    binding: &DenseTensorBinding,
    actual_slot: u64,
    actual_identity: [u8; 32],
    actual_bytes: u64,
) -> Result<(), String> {
    require_bf16(binding, block_index)?;
    if actual_slot != binding.plan_slot {
        return Err(format!(
            "qwen36_bf16_full_attention_source_order:b{block_index}:i{ordinal}:{actual_slot}!={}",
            binding.plan_slot
        ));
    }
    let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
        format!(
            "qwen36_bf16_full_attention_catalog_slot_missing:b{block_index}:slot{}",
            binding.plan_slot
        )
    })?;
    if actual_identity != coordinate.identity_sha256 {
        return Err(format!(
            "qwen36_bf16_full_attention_identity_changed:b{block_index}:slot{}",
            binding.plan_slot
        ));
    }
    let catalog_bytes = coordinate
        .source_end
        .saturating_sub(coordinate.source_offset);
    if actual_bytes != binding.source_bytes || actual_bytes != catalog_bytes {
        return Err(format!(
            "qwen36_bf16_full_attention_source_bytes_changed:b{block_index}:slot{}:{actual_bytes}!={}!={catalog_bytes}",
            binding.plan_slot, binding.source_bytes
        ));
    }
    Ok(())
}

fn decode_binding(
    payloads: &BTreeMap<u64, &CudaExactSourcePayload>,
    binding: &DenseTensorBinding,
    block_index: usize,
) -> Result<Vec<f32>, String> {
    let payload = payloads.get(&binding.plan_slot).ok_or_else(|| {
        format!(
            "qwen36_bf16_full_attention_host_source_missing:b{block_index}:{}:slot{}",
            binding.role, binding.plan_slot
        )
    })?;
    decode_bf16_norm(payload.as_slice(), binding.role, block_index)
}

fn decode_bf16_norm(bytes: &[u8], role: &str, block_index: usize) -> Result<Vec<f32>, String> {
    let expected_bytes = QWEN36_BF16_FULL_ATTENTION_NORM_VALUES * 2;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "qwen36_bf16_full_attention_norm_size:b{block_index}:{role}:{}!={expected_bytes}",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| {
            let value = u16::from_le_bytes([chunk[0], chunk[1]]);
            f32::from_bits(u32::from(value) << 16)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_norm_decode_is_exact_and_size_bounded() {
        let mut bytes = vec![0u8; QWEN36_BF16_FULL_ATTENTION_NORM_VALUES * 2];
        bytes[0..2].copy_from_slice(&0x3f80u16.to_le_bytes());
        bytes[2..4].copy_from_slice(&0xc000u16.to_le_bytes());
        let values = decode_bf16_norm(&bytes, "full.q_norm", 3).unwrap();
        assert_eq!(values.len(), QWEN36_BF16_FULL_ATTENTION_NORM_VALUES);
        assert_eq!(values[0], 1.0);
        assert_eq!(values[1], -2.0);
        assert!(decode_bf16_norm(&bytes[..4], "full.q_norm", 3).is_err());
    }
}
