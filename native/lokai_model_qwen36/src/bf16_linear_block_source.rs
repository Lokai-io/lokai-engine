//! Exact MLF source binding for the independent dense-BF16 linear block.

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
use lokai_backend_cuda::q1_linear_state_set::Q1LinearAttentionHostSources;
use lokai_runtime_core::MlfSourceCatalog;
use std::collections::BTreeMap;

pub const QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36Bf16LinearBlockDeviceSources {
    pub block_index: usize,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub projection_weight_device_addresses: [u64; 4],
    pub projection_identity_sha256: [[u8; 32]; 4],
    pub exact_source_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen36Bf16LinearAttentionHostSources {
    pub conv: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub linear_norm: Vec<f32>,
}

impl Qwen36Bf16LinearAttentionHostSources {
    pub fn as_borrowed(&self) -> Q1LinearAttentionHostSources<'_> {
        Q1LinearAttentionHostSources {
            conv: &self.conv,
            ssm_a: &self.ssm_a,
            dt_bias: &self.dt_bias,
            linear_norm: &self.linear_norm,
        }
    }
}

/// Compile one exact source island containing only the BF16 projection and
/// recurrent-state tensors consumed by the extracted linear block component.
pub fn qwen36_bf16_linear_block_source_island(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    block_index: usize,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    let block = linear_block(role_plan, block_index)?;
    let bindings = linear_source_bindings(block)?;
    let mut demands = Vec::with_capacity(bindings.len());
    let mut sources = Vec::with_capacity(bindings.len());
    for binding in bindings {
        require_bf16_binding(binding, block_index)?;
        let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
            format!(
                "qwen36_bf16_linear_source_catalog_slot_missing:b{block_index}:slot{}",
                binding.plan_slot
            )
        })?;
        let source_bytes = coordinate
            .source_end
            .checked_sub(coordinate.source_offset)
            .ok_or_else(|| {
                format!(
                    "qwen36_bf16_linear_source_coordinate_invalid:b{block_index}:slot{}",
                    binding.plan_slot
                )
            })?;
        if source_bytes != binding.source_bytes {
            return Err(format!(
                "qwen36_bf16_linear_source_bytes_changed:b{block_index}:slot{}:{source_bytes}!={}",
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
        .map_err(|_| "qwen36_bf16_linear_source_count_overflow".to_string())?;
    let submission = CudaSubmission {
        submission_id: token_ordinal
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(block_index as u64 + 1))
            .ok_or_else(|| "qwen36_bf16_linear_submission_id_overflow".to_string())?,
        token_ordinal,
        block_ordinal: block_index as u32,
        group_ordinal: 0,
        priority: u16::try_from(block_index)
            .map_err(|_| "qwen36_bf16_linear_priority_overflow".to_string())?,
        stage: CudaExecutionStage::ModelBlockBody,
        completion_scope: CudaCompletionScope::StreamedBlockIsland,
        source: None,
        source_demands: demands,
        source_demand_block_counts: vec![demand_count],
    };
    CudaExactSourceIsland::bind(&submission, sources)
        .map_err(|error| format!("qwen36_bf16_linear_source_island:{error}"))
}

/// Bind exact device views to model-semantic projection roles. The returned
/// addresses remain valid only while the parent device stage remains owned.
pub fn bind_qwen36_bf16_linear_block_device_sources(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36Bf16LinearBlockDeviceSources, String> {
    let block_index = stage.first_block_ordinal() as usize;
    let block = linear_block(role_plan, block_index)?;
    let bindings = linear_source_bindings(block)?;
    validate_device_views(catalog, block_index, &bindings, stage.views())?;
    let by_slot = stage
        .views()
        .iter()
        .map(|view| (view.plan_slot, view))
        .collect::<BTreeMap<_, _>>();
    let DenseMixerRolePlan::Linear(linear) = &block.mixer else {
        unreachable!("linear_block already validated")
    };
    let projection_bindings = [
        &linear.in_proj_qkv,
        &linear.in_proj_z,
        &linear.in_proj_a,
        &linear.in_proj_b,
    ];
    let projection_weight_device_addresses = projection_bindings.map(|binding| {
        by_slot
            .get(&binding.plan_slot)
            .expect("validated BF16 projection binding")
            .device_pointer() as usize as u64
    });
    let projection_identity_sha256 = projection_bindings.map(|binding| {
        by_slot
            .get(&binding.plan_slot)
            .expect("validated BF16 projection binding")
            .identity_sha256
    });
    Ok(Qwen36Bf16LinearBlockDeviceSources {
        block_index,
        role_plan_fingerprint_sha256: role_plan.fingerprint_sha256,
        projection_weight_device_addresses,
        projection_identity_sha256,
        exact_source_count: stage.views().len(),
    })
}

/// Decode only the four small BF16 state tensors during activation. Projection
/// matrices remain BF16 and flow directly from the exact device source stage.
pub fn decode_qwen36_bf16_linear_attention_host_sources(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    stage: &CudaExactSourceStage,
) -> Result<Qwen36Bf16LinearAttentionHostSources, String> {
    let block_index = stage.first_block_ordinal as usize;
    let block = linear_block(role_plan, block_index)?;
    let bindings = linear_source_bindings(block)?;
    validate_host_payloads(catalog, block_index, &bindings, &stage.payloads)?;
    let by_slot = stage
        .payloads
        .iter()
        .map(|payload| (payload.plan_slot, payload))
        .collect::<BTreeMap<_, _>>();
    let DenseMixerRolePlan::Linear(linear) = &block.mixer else {
        unreachable!("linear_block already validated")
    };
    Ok(Qwen36Bf16LinearAttentionHostSources {
        conv: decode_binding(&by_slot, &linear.conv1d, 4 * 10_240, block_index)?,
        ssm_a: decode_binding(&by_slot, &linear.a_log, 48, block_index)?,
        dt_bias: decode_binding(&by_slot, &linear.dt_bias, 48, block_index)?,
        linear_norm: decode_binding(&by_slot, &linear.norm, 128, block_index)?,
    })
}

fn linear_block(
    role_plan: &DenseTensorRolePlan,
    block_index: usize,
) -> Result<&DenseBlockRolePlan, String> {
    if role_plan.fingerprint_sha256 == [0; 32] {
        return Err("qwen36_bf16_linear_role_fingerprint_missing".into());
    }
    let block = role_plan
        .blocks
        .get(block_index)
        .ok_or_else(|| format!("qwen36_bf16_linear_role_missing:b{block_index}"))?;
    if block.block_index != block_index {
        return Err(format!(
            "qwen36_bf16_linear_role_order:b{block_index}!={}",
            block.block_index
        ));
    }
    if !matches!(block.mixer, DenseMixerRolePlan::Linear(_)) {
        return Err(format!("qwen36_bf16_linear_role_not_linear:b{block_index}"));
    }
    Ok(block)
}

fn linear_source_bindings(
    block: &DenseBlockRolePlan,
) -> Result<[&DenseTensorBinding; QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT], String> {
    let DenseMixerRolePlan::Linear(linear) = &block.mixer else {
        return Err(format!(
            "qwen36_bf16_linear_role_not_linear:b{}",
            block.block_index
        ));
    };
    Ok([
        &linear.in_proj_qkv,
        &linear.in_proj_z,
        &linear.in_proj_a,
        &linear.in_proj_b,
        &linear.conv1d,
        &linear.a_log,
        &linear.dt_bias,
        &linear.norm,
    ])
}

fn require_bf16_binding(binding: &DenseTensorBinding, block_index: usize) -> Result<(), String> {
    if binding.qtype.eq_ignore_ascii_case("BF16") {
        Ok(())
    } else {
        Err(format!(
            "qwen36_bf16_linear_source_qtype:b{block_index}:{}:{}!=BF16",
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
            "qwen36_bf16_linear_device_source_count:b{block_index}:{}!={}",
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
                "qwen36_bf16_linear_device_source_missing:b{block_index}:slot{}",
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
            "qwen36_bf16_linear_host_source_count:b{block_index}:{}!={}",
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
    require_bf16_binding(binding, block_index)?;
    if actual_slot != binding.plan_slot {
        return Err(format!(
            "qwen36_bf16_linear_source_order:b{block_index}:i{ordinal}:{actual_slot}!={}",
            binding.plan_slot
        ));
    }
    let coordinate = catalog.resolve(binding.plan_slot).map_err(|_| {
        format!(
            "qwen36_bf16_linear_source_catalog_slot_missing:b{block_index}:slot{}",
            binding.plan_slot
        )
    })?;
    if actual_identity != coordinate.identity_sha256 {
        return Err(format!(
            "qwen36_bf16_linear_source_identity_changed:b{block_index}:slot{}",
            binding.plan_slot
        ));
    }
    let catalog_bytes = coordinate
        .source_end
        .saturating_sub(coordinate.source_offset);
    if actual_bytes != binding.source_bytes || actual_bytes != catalog_bytes {
        return Err(format!(
            "qwen36_bf16_linear_source_bytes_changed:b{block_index}:slot{}:{actual_bytes}!={}!={catalog_bytes}",
            binding.plan_slot, binding.source_bytes
        ));
    }
    Ok(())
}

fn decode_binding(
    payloads: &BTreeMap<u64, &CudaExactSourcePayload>,
    binding: &DenseTensorBinding,
    expected_values: usize,
    block_index: usize,
) -> Result<Vec<f32>, String> {
    let payload = payloads.get(&binding.plan_slot).ok_or_else(|| {
        format!(
            "qwen36_bf16_linear_host_source_missing:b{block_index}:{}:slot{}",
            binding.role, binding.plan_slot
        )
    })?;
    decode_bf16_payload(
        payload.as_slice(),
        expected_values,
        binding.role,
        block_index,
    )
}

fn decode_bf16_payload(
    bytes: &[u8],
    expected_values: usize,
    role: &str,
    block_index: usize,
) -> Result<Vec<f32>, String> {
    let expected_bytes = expected_values
        .checked_mul(2)
        .ok_or_else(|| format!("qwen36_bf16_linear_decode_size_overflow:b{block_index}:{role}"))?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "qwen36_bf16_linear_decode_size:b{block_index}:{role}:{}!={expected_bytes}",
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
    fn bf16_decode_is_exact_and_size_bounded() {
        let bytes = [0x80, 0x3f, 0x00, 0xc0, 0x00, 0x00];
        let values = decode_bf16_payload(&bytes, 3, "state", 0).unwrap();
        assert_eq!(values, vec![1.0, -2.0, 0.0]);
        assert!(decode_bf16_payload(&bytes, 2, "state", 0).is_err());
    }
}
