//! Stable tensor-touch trace construction shared by Qwen runtime modules.

use crate::{DenseTensorBinding, DenseTensorRolePlan};
use lokai_runtime_core::MlfSourceCatalog;

#[derive(Clone, Copy)]
pub enum TensorTouchClass {
    Embedding,
    Body,
    Output,
}

#[derive(Clone, Copy)]
pub struct TensorTouchPlanEntry {
    plan_slot: u64,
    source_bytes: u64,
    identity_sha256: [u8; 32],
    block_ordinal: u32,
    role_kind: u32,
    class: TensorTouchClass,
}

pub fn build_tensor_touch_plan(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
) -> Result<Vec<TensorTouchPlanEntry>, String> {
    const TERMINAL_BLOCK: u32 = u32::MAX;
    const ROLE_EMBEDDING: u32 = 1;
    const ROLE_BLOCK_TENSOR: u32 = 2;
    const ROLE_FINAL_NORM: u32 = 3;
    const ROLE_OUTPUT_HEAD: u32 = 4;

    fn append(
        entries: &mut Vec<TensorTouchPlanEntry>,
        catalog: &MlfSourceCatalog,
        binding: &DenseTensorBinding,
        block_ordinal: u32,
        role_kind: u32,
        class: TensorTouchClass,
    ) -> Result<(), String> {
        let coordinate = catalog
            .resolve(binding.plan_slot)
            .map_err(|error| format!("qwen35_module_touch_source:{error}"))?;
        let source_bytes = coordinate
            .source_end
            .checked_sub(coordinate.source_offset)
            .ok_or_else(|| "qwen35_module_touch_source_range".to_string())?;
        if coordinate.plan_slot != binding.plan_slot || source_bytes != binding.source_bytes {
            return Err(format!(
                "qwen35_module_touch_binding_mismatch:slot={}:source={source_bytes}:binding={}",
                binding.plan_slot, binding.source_bytes
            ));
        }
        entries.push(TensorTouchPlanEntry {
            plan_slot: binding.plan_slot,
            source_bytes,
            identity_sha256: coordinate.identity_sha256,
            block_ordinal,
            role_kind,
            class,
        });
        Ok(())
    }

    if catalog.len() != role_plan.role_count() {
        return Err(format!(
            "qwen35_module_touch_catalog_count:{}!={}",
            catalog.len(),
            role_plan.role_count()
        ));
    }
    let mut entries = Vec::with_capacity(role_plan.role_count());
    append(
        &mut entries,
        catalog,
        &role_plan.embedding,
        TERMINAL_BLOCK,
        ROLE_EMBEDDING,
        TensorTouchClass::Embedding,
    )?;
    for block in &role_plan.blocks {
        let block_ordinal = u32::try_from(block.block_index)
            .map_err(|_| "qwen35_module_touch_block_overflow".to_string())?;
        for binding in block.bindings() {
            append(
                &mut entries,
                catalog,
                binding,
                block_ordinal,
                ROLE_BLOCK_TENSOR,
                TensorTouchClass::Body,
            )?;
        }
    }
    append(
        &mut entries,
        catalog,
        &role_plan.final_norm,
        TERMINAL_BLOCK,
        ROLE_FINAL_NORM,
        TensorTouchClass::Output,
    )?;
    append(
        &mut entries,
        catalog,
        &role_plan.output_head,
        TERMINAL_BLOCK,
        ROLE_OUTPUT_HEAD,
        TensorTouchClass::Output,
    )?;
    if entries.len() != role_plan.role_count() {
        return Err("qwen35_module_touch_plan_incomplete".into());
    }
    Ok(entries)
}

pub fn build_tensor_touch_trace(
    catalog_sha256: [u8; 32],
    plan: &[TensorTouchPlanEntry],
    body_execution_count: u64,
    prompt_embedding_count: u64,
    continuation_embedding_count: u64,
    output_execution_count: u64,
) -> Result<Vec<u8>, String> {
    const RECORD_BYTES: u32 = 80;
    let embedding_compute_count = prompt_embedding_count
        .checked_add(continuation_embedding_count)
        .ok_or_else(|| "qwen35_module_tensor_touch_embedding_overflow".to_string())?;
    if plan.is_empty()
        || body_execution_count == 0
        || output_execution_count == 0
        || embedding_compute_count == 0
    {
        return Err("qwen35_module_tensor_touch_counters_invalid".into());
    }
    let payload_bytes = plan
        .len()
        .checked_mul(RECORD_BYTES as usize)
        .ok_or_else(|| "qwen35_module_tensor_touch_payload_overflow".to_string())?;
    let mut trace = Vec::with_capacity(64 + payload_bytes);
    trace.extend_from_slice(b"LKTENS1\0");
    trace.extend_from_slice(&1u32.to_le_bytes());
    trace.extend_from_slice(&RECORD_BYTES.to_le_bytes());
    trace.extend_from_slice(&(plan.len() as u64).to_le_bytes());
    trace.extend_from_slice(&catalog_sha256);
    trace.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    for entry in plan {
        let compute_touches = match entry.class {
            TensorTouchClass::Embedding => embedding_compute_count,
            TensorTouchClass::Body => body_execution_count,
            TensorTouchClass::Output => output_execution_count,
        };
        let activation_touches = 1u64;
        let total_touches = activation_touches
            .checked_add(compute_touches)
            .ok_or_else(|| "qwen35_module_tensor_touch_total_overflow".to_string())?;
        trace.extend_from_slice(&entry.plan_slot.to_le_bytes());
        trace.extend_from_slice(&entry.source_bytes.to_le_bytes());
        trace.extend_from_slice(&activation_touches.to_le_bytes());
        trace.extend_from_slice(&compute_touches.to_le_bytes());
        trace.extend_from_slice(&total_touches.to_le_bytes());
        trace.extend_from_slice(&entry.block_ordinal.to_le_bytes());
        trace.extend_from_slice(&entry.role_kind.to_le_bytes());
        trace.extend_from_slice(&entry.identity_sha256);
    }
    if trace.len() != 64 + payload_bytes {
        return Err("qwen35_module_tensor_touch_size_mismatch".into());
    }
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> Vec<TensorTouchPlanEntry> {
        vec![
            TensorTouchPlanEntry {
                plan_slot: 7,
                source_bytes: 128,
                identity_sha256: [0x11; 32],
                block_ordinal: u32::MAX,
                role_kind: 1,
                class: TensorTouchClass::Embedding,
            },
            TensorTouchPlanEntry {
                plan_slot: 8,
                source_bytes: 256,
                identity_sha256: [0x22; 32],
                block_ordinal: 0,
                role_kind: 2,
                class: TensorTouchClass::Body,
            },
            TensorTouchPlanEntry {
                plan_slot: 9,
                source_bytes: 512,
                identity_sha256: [0x33; 32],
                block_ordinal: u32::MAX,
                role_kind: 4,
                class: TensorTouchClass::Output,
            },
        ]
    }

    #[test]
    fn trace_preserves_stable_identity_and_exact_class_counts() {
        let trace = build_tensor_touch_trace([0x44; 32], &plan(), 17, 5, 3, 8).unwrap();

        assert_eq!(&trace[..8], b"LKTENS1\0");
        assert_eq!(u64::from_le_bytes(trace[16..24].try_into().unwrap()), 3);
        assert_eq!(trace.len(), 64 + 3 * 80);
        assert_eq!(u64::from_le_bytes(trace[88..96].try_into().unwrap()), 8);
        assert_eq!(u64::from_le_bytes(trace[168..176].try_into().unwrap()), 17);
        assert_eq!(u64::from_le_bytes(trace[248..256].try_into().unwrap()), 8);
    }

    #[test]
    fn continuation_only_embedding_work_is_valid_but_zero_compute_is_not() {
        assert!(build_tensor_touch_trace([0; 32], &plan(), 2, 0, 1, 1).is_ok());
        assert!(build_tensor_touch_trace([0; 32], &plan(), 2, 0, 0, 1).is_err());
    }
}
