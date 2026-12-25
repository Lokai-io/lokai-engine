//! Exact MLF source ownership for complete dense-BF16 transformer blocks.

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

pub const QWEN36_BF16_COMPLETE_LINEAR_SOURCE_COUNT: usize = 14;
pub const QWEN36_BF16_COMPLETE_FULL_SOURCE_COUNT: usize = 11;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen36Bf16CompleteBlockKind {
    Linear,
    FullAttention,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16CompleteBlockDeviceSources {
    pub block_index: usize,
    pub kind: Qwen36Bf16CompleteBlockKind,
    pub role_plan_fingerprint_sha256: [u8; 32],
    /// Linear: qkv, z, alpha, beta, out, gate, up, down.
    /// Full attention: q, k, v, out, gate, up, down.
    pub projection_weight_device_addresses: Vec<u64>,
    pub projection_identity_sha256: Vec<[u8; 32]>,
    pub exact_source_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Qwen36Bf16CompleteMixerHostSources {
    Linear {
        conv: Vec<f32>,
        ssm_a: Vec<f32>,
        dt_bias: Vec<f32>,
        linear_norm: Vec<f32>,
    },
    FullAttention {
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen36Bf16CompleteBlockHostSources {
    pub block_index: usize,
    pub input_norm: Vec<f32>,
    pub post_attention_norm: Vec<f32>,
    pub mixer: Qwen36Bf16CompleteMixerHostSources,
}

/// Build one exact island whose lifetime matches one complete block component.
pub fn qwen36_bf16_complete_block_source_island(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    block_index: usize,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    let block = block(role_plan, block_index)?;
    let bindings = complete_bindings(block);
    let mut demands = Vec::with_capacity(bindings.len());
    let mut sources = Vec::with_capacity(bindings.len());
    for binding in &bindings {
        require_bf16(binding, block_index)?;
        let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
            format!(
                "qwen36_bf16_complete_source_catalog_slot_missing:b{block_index}:slot{}",
                binding.plan_slot
            )
        })?;
        let source_bytes = coordinate
            .source_end
            .checked_sub(coordinate.source_offset)
            .ok_or_else(|| {
                format!(
                    "qwen36_bf16_complete_source_coordinate_invalid:b{block_index}:slot{}",
                    binding.plan_slot
                )
            })?;
        if source_bytes != binding.source_bytes {
            return Err(format!(
                "qwen36_bf16_complete_source_bytes_changed:b{block_index}:slot{}:{source_bytes}!={}",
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
        .map_err(|_| "qwen36_bf16_complete_source_count_overflow".to_string())?;
    let submission = CudaSubmission {
        submission_id: token_ordinal
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(block_index as u64 + 701))
            .ok_or_else(|| "qwen36_bf16_complete_submission_id_overflow".to_string())?,
        token_ordinal,
        block_ordinal: block_index as u32,
        group_ordinal: 0,
        priority: u16::try_from(block_index)
            .map_err(|_| "qwen36_bf16_complete_priority_overflow".to_string())?,
        stage: CudaExecutionStage::ModelBlockBody,
        completion_scope: CudaCompletionScope::StreamedBlockIsland,
        source: None,
        source_demands: demands,
        source_demand_block_counts: vec![demand_count],
    };
    CudaExactSourceIsland::bind(&submission, sources)
        .map_err(|error| format!("qwen36_bf16_complete_source_island:{error}"))
}

/// Bind only projection matrices as direct BF16 device leases. Small state is
/// decoded separately during activation and uploaded once by the session owner.
pub fn bind_qwen36_bf16_complete_block_device_sources(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36Bf16CompleteBlockDeviceSources, String> {
    let block_index = stage.first_block_ordinal() as usize;
    let block = block(role_plan, block_index)?;
    let bindings = complete_bindings(block);
    validate_views(catalog, block_index, &bindings, stage.views())?;
    let by_slot = stage
        .views()
        .iter()
        .map(|view| (view.plan_slot, view))
        .collect::<BTreeMap<_, _>>();
    let projection_bindings = projection_bindings(block);
    let projection_weight_device_addresses = projection_bindings
        .iter()
        .map(|binding| {
            by_slot
                .get(&binding.plan_slot)
                .expect("validated complete-block projection")
                .device_pointer() as usize as u64
        })
        .collect();
    let projection_identity_sha256 = projection_bindings
        .iter()
        .map(|binding| {
            by_slot
                .get(&binding.plan_slot)
                .expect("validated complete-block projection")
                .identity_sha256
        })
        .collect();
    Ok(Qwen36Bf16CompleteBlockDeviceSources {
        block_index,
        kind: block_kind(block),
        role_plan_fingerprint_sha256: role_plan.fingerprint_sha256,
        projection_weight_device_addresses,
        projection_identity_sha256,
        exact_source_count: stage.views().len(),
    })
}

pub fn decode_qwen36_bf16_complete_block_host_sources(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    stage: &CudaExactSourceStage,
) -> Result<Qwen36Bf16CompleteBlockHostSources, String> {
    let block_index = stage.first_block_ordinal as usize;
    let block = block(role_plan, block_index)?;
    let bindings = complete_bindings(block);
    validate_payloads(catalog, block_index, &bindings, &stage.payloads)?;
    let by_slot = stage
        .payloads
        .iter()
        .map(|payload| (payload.plan_slot, payload))
        .collect::<BTreeMap<_, _>>();
    let input_norm = decode_bf16(
        payload(&by_slot, &block.input_norm, block_index)?,
        5_120,
        &block.input_norm.role,
        block_index,
    )?;
    let post_attention_norm = decode_bf16(
        payload(&by_slot, &block.post_attention_norm, block_index)?,
        5_120,
        &block.post_attention_norm.role,
        block_index,
    )?;
    let mixer = match &block.mixer {
        DenseMixerRolePlan::Linear(linear) => Qwen36Bf16CompleteMixerHostSources::Linear {
            conv: decode_bf16(
                payload(&by_slot, &linear.conv1d, block_index)?,
                4 * 10_240,
                &linear.conv1d.role,
                block_index,
            )?,
            ssm_a: decode_bf16(
                payload(&by_slot, &linear.a_log, block_index)?,
                48,
                &linear.a_log.role,
                block_index,
            )?,
            dt_bias: decode_bf16(
                payload(&by_slot, &linear.dt_bias, block_index)?,
                48,
                &linear.dt_bias.role,
                block_index,
            )?,
            linear_norm: decode_bf16(
                payload(&by_slot, &linear.norm, block_index)?,
                128,
                &linear.norm.role,
                block_index,
            )?,
        },
        DenseMixerRolePlan::Full(full) => Qwen36Bf16CompleteMixerHostSources::FullAttention {
            q_norm: decode_bf16(
                payload(&by_slot, &full.q_norm, block_index)?,
                256,
                &full.q_norm.role,
                block_index,
            )?,
            k_norm: decode_bf16(
                payload(&by_slot, &full.k_norm, block_index)?,
                256,
                &full.k_norm.role,
                block_index,
            )?,
        },
    };
    Ok(Qwen36Bf16CompleteBlockHostSources {
        block_index,
        input_norm,
        post_attention_norm,
        mixer,
    })
}

fn block(role_plan: &DenseTensorRolePlan, index: usize) -> Result<&DenseBlockRolePlan, String> {
    if role_plan.fingerprint_sha256 == [0; 32] {
        return Err("qwen36_bf16_complete_role_fingerprint_missing".into());
    }
    let block = role_plan
        .blocks
        .get(index)
        .ok_or_else(|| format!("qwen36_bf16_complete_role_missing:b{index}"))?;
    if block.block_index != index {
        return Err(format!(
            "qwen36_bf16_complete_role_order:b{index}!={}",
            block.block_index
        ));
    }
    Ok(block)
}

fn block_kind(block: &DenseBlockRolePlan) -> Qwen36Bf16CompleteBlockKind {
    match block.mixer {
        DenseMixerRolePlan::Linear(_) => Qwen36Bf16CompleteBlockKind::Linear,
        DenseMixerRolePlan::Full(_) => Qwen36Bf16CompleteBlockKind::FullAttention,
    }
}

fn complete_bindings(block: &DenseBlockRolePlan) -> Vec<&DenseTensorBinding> {
    match &block.mixer {
        DenseMixerRolePlan::Linear(linear) => vec![
            &block.input_norm,
            &linear.in_proj_qkv,
            &linear.in_proj_z,
            &linear.in_proj_a,
            &linear.in_proj_b,
            &linear.conv1d,
            &linear.a_log,
            &linear.dt_bias,
            &linear.norm,
            &linear.out_proj,
            &block.post_attention_norm,
            &block.gate,
            &block.up,
            &block.down,
        ],
        DenseMixerRolePlan::Full(full) => vec![
            &block.input_norm,
            &full.q_proj,
            &full.k_proj,
            &full.v_proj,
            &full.o_proj,
            &full.q_norm,
            &full.k_norm,
            &block.post_attention_norm,
            &block.gate,
            &block.up,
            &block.down,
        ],
    }
}

fn projection_bindings(block: &DenseBlockRolePlan) -> Vec<&DenseTensorBinding> {
    match &block.mixer {
        DenseMixerRolePlan::Linear(linear) => vec![
            &linear.in_proj_qkv,
            &linear.in_proj_z,
            &linear.in_proj_a,
            &linear.in_proj_b,
            &linear.out_proj,
            &block.gate,
            &block.up,
            &block.down,
        ],
        DenseMixerRolePlan::Full(full) => vec![
            &full.q_proj,
            &full.k_proj,
            &full.v_proj,
            &full.o_proj,
            &block.gate,
            &block.up,
            &block.down,
        ],
    }
}

fn require_bf16(binding: &DenseTensorBinding, block_index: usize) -> Result<(), String> {
    if binding.qtype.eq_ignore_ascii_case("BF16") {
        Ok(())
    } else {
        Err(format!(
            "qwen36_bf16_complete_qtype:b{block_index}:{}:{}!=BF16",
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
            "qwen36_bf16_complete_device_source_count:b{block_index}:{}!={}",
            views.len(),
            bindings.len()
        ));
    }
    for (ordinal, (binding, view)) in bindings.iter().zip(views).enumerate() {
        validate_identity(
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
                "qwen36_bf16_complete_device_source_missing:b{block_index}:slot{}",
                binding.plan_slot
            ));
        }
    }
    Ok(())
}

fn validate_payloads(
    catalog: &MlfSourceCatalog,
    block_index: usize,
    bindings: &[&DenseTensorBinding],
    payloads: &[CudaExactSourcePayload],
) -> Result<(), String> {
    if payloads.len() != bindings.len() {
        return Err(format!(
            "qwen36_bf16_complete_host_source_count:b{block_index}:{}!={}",
            payloads.len(),
            bindings.len()
        ));
    }
    for (ordinal, (binding, source)) in bindings.iter().zip(payloads).enumerate() {
        validate_identity(
            catalog,
            block_index,
            ordinal,
            binding,
            source.plan_slot,
            source.identity_sha256,
            source.len() as u64,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_identity(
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
            "qwen36_bf16_complete_source_order:b{block_index}:i{ordinal}:{actual_slot}!={}",
            binding.plan_slot
        ));
    }
    let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
        format!(
            "qwen36_bf16_complete_catalog_slot_missing:b{block_index}:slot{}",
            binding.plan_slot
        )
    })?;
    let catalog_bytes = coordinate
        .source_end
        .saturating_sub(coordinate.source_offset);
    if actual_identity != coordinate.identity_sha256
        || actual_bytes != binding.source_bytes
        || actual_bytes != catalog_bytes
    {
        return Err(format!(
            "qwen36_bf16_complete_source_identity_changed:b{block_index}:slot{}",
            binding.plan_slot
        ));
    }
    Ok(())
}

fn payload<'a>(
    payloads: &'a BTreeMap<u64, &CudaExactSourcePayload>,
    binding: &DenseTensorBinding,
    block_index: usize,
) -> Result<&'a [u8], String> {
    payloads
        .get(&binding.plan_slot)
        .map(|source| source.as_slice())
        .ok_or_else(|| {
            format!(
                "qwen36_bf16_complete_host_source_missing:b{block_index}:{}:slot{}",
                binding.role, binding.plan_slot
            )
        })
}

fn decode_bf16(
    bytes: &[u8],
    expected_values: usize,
    role: &str,
    block_index: usize,
) -> Result<Vec<f32>, String> {
    let expected_bytes = expected_values
        .checked_mul(2)
        .ok_or_else(|| "qwen36_bf16_complete_decode_bytes_overflow".to_string())?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "qwen36_bf16_complete_decode_size:b{block_index}:{role}:{}!={expected_bytes}",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_decode_is_bit_exact_and_size_bounded() {
        let bytes = [0x80u8, 0x3f, 0x00, 0xc0];
        assert_eq!(decode_bf16(&bytes, 2, "norm", 0).unwrap(), [1.0, -2.0]);
        assert!(decode_bf16(&bytes, 3, "norm", 0).is_err());
    }
}
