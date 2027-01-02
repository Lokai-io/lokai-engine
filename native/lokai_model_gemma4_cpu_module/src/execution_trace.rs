//! Typed binary execution traces for the independent Gemma 4 CPU module.

use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

const TENSOR_TOUCH_RECORD_BYTES: u32 = 80;
const TERMINAL_BLOCK: u32 = u32::MAX;
const ROLE_EMBEDDING: u32 = 1;
const ROLE_BODY_TENSOR: u32 = 2;
const ROLE_FINAL_NORM: u32 = 3;
const ROLE_OUTPUT_HEAD: u32 = 4;

#[derive(Clone, Copy)]
enum TensorTouchClass {
    Embedding,
    Body,
    Output,
    EmbeddingAndOutput,
}

#[derive(Clone, Copy)]
pub(crate) struct TensorTouchPlanEntry {
    plan_slot: u64,
    source_bytes: u64,
    identity_sha256: [u8; 32],
    block_ordinal: u32,
    role_kind: u32,
    class: TensorTouchClass,
}

pub(crate) struct TensorTouchPlan {
    pub(crate) catalog_sha256: [u8; 32],
    pub(crate) entries: Vec<TensorTouchPlanEntry>,
}

struct BindingDraft {
    plan_slot: u64,
    relative_path: String,
    tensor_name: String,
    source_bytes: u64,
    block_ordinal: u32,
    role_kind: u32,
    class: TensorTouchClass,
}

pub(crate) fn build_tensor_touch_plan(
    bindings_path: &Path,
    pack_root: &Path,
    admitted_manifest_sha256: [u8; 32],
    source_artifact_sha256: [u8; 32],
    expected_layer_count: usize,
) -> Result<TensorTouchPlan, String> {
    if admitted_manifest_sha256 == [0; 32] || source_artifact_sha256 == [0; 32] {
        return Err("gemma4_tensor_touch_source_identity_missing".into());
    }
    let bindings_bytes = fs::read(bindings_path)
        .map_err(|error| format!("gemma4_tensor_touch_bindings_read:{error}"))?;
    let bindings: Value = serde_json::from_slice(&bindings_bytes)
        .map_err(|error| format!("gemma4_tensor_touch_bindings_parse:{error}"))?;
    if bindings.get("binding_loader_ok").and_then(Value::as_bool) != Some(true) {
        return Err("gemma4_tensor_touch_bindings_not_admitted".into());
    }

    let root_bindings = bindings
        .get("root_bindings")
        .and_then(Value::as_array)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "gemma4_tensor_touch_root_bindings_missing".to_string())?;
    let mut roots = root_bindings.iter().collect::<Vec<_>>();
    roots.sort_by_key(|binding| binding.get("role").and_then(Value::as_str).unwrap_or(""));

    let layer_bindings = bindings
        .get("layer_bindings")
        .and_then(Value::as_array)
        .filter(|value| value.len() == expected_layer_count)
        .ok_or_else(|| "gemma4_tensor_touch_layer_bindings_invalid".to_string())?;
    let mut layers = layer_bindings.iter().collect::<Vec<_>>();
    layers.sort_by_key(|layer| {
        layer
            .get("layer")
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX)
    });

    let mut drafts = Vec::new();
    for binding in roots {
        let role = required_text(binding, "role", "root_role")?;
        let (role_kind, class) = match role {
            "final_rms_norm" => (ROLE_FINAL_NORM, TensorTouchClass::Output),
            "token_embedding_and_tied_output" => {
                (ROLE_OUTPUT_HEAD, TensorTouchClass::EmbeddingAndOutput)
            }
            "per_layer_input_embedding"
            | "per_layer_model_projection"
            | "per_layer_projection_norm" => (ROLE_EMBEDDING, TensorTouchClass::Embedding),
            _ => return Err(format!("gemma4_tensor_touch_unknown_root_role:{role}")),
        };
        append_draft(&mut drafts, binding, TERMINAL_BLOCK, role_kind, class)?;
    }
    for (expected_layer, layer) in layers.into_iter().enumerate() {
        let layer_ordinal = layer
            .get("layer")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| "gemma4_tensor_touch_layer_index_invalid".to_string())?;
        if layer_ordinal as usize != expected_layer {
            return Err(format!(
                "gemma4_tensor_touch_layer_sequence_mismatch:{layer_ordinal}!={expected_layer}"
            ));
        }
        let rows = layer
            .get("bindings")
            .and_then(Value::as_array)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("gemma4_tensor_touch_layer_bindings_missing:{layer_ordinal}"))?;
        let mut rows = rows.iter().collect::<Vec<_>>();
        rows.sort_by_key(|binding| binding.get("role").and_then(Value::as_str).unwrap_or(""));
        for binding in rows {
            append_draft(
                &mut drafts,
                binding,
                layer_ordinal,
                ROLE_BODY_TENSOR,
                TensorTouchClass::Body,
            )?;
        }
    }

    let mut names = BTreeSet::new();
    if drafts
        .iter()
        .any(|draft| !names.insert(draft.tensor_name.clone()))
    {
        return Err("gemma4_tensor_touch_duplicate_tensor".into());
    }
    let source_specs = drafts
        .iter()
        .map(|draft| MlfSourceSpec {
            plan_slot: draft.plan_slot,
            relative_path: draft.relative_path.clone(),
            expected_tensor_name: draft.tensor_name.clone(),
            source_artifact_sha256,
            payload_slice: None,
        })
        .collect::<Vec<_>>();
    let catalog = MlfSourceCatalog::open(pack_root, admitted_manifest_sha256, source_specs)
        .map_err(|error| format!("gemma4_tensor_touch_catalog:{error}"))?;
    if catalog.len() != drafts.len() {
        return Err("gemma4_tensor_touch_catalog_incomplete".into());
    }
    let entries = drafts
        .into_iter()
        .map(|draft| {
            let coordinate = catalog
                .resolve(draft.plan_slot)
                .map_err(|error| format!("gemma4_tensor_touch_source:{error}"))?;
            let source_bytes = coordinate
                .source_end
                .checked_sub(coordinate.source_offset)
                .ok_or_else(|| "gemma4_tensor_touch_source_range".to_string())?;
            if source_bytes != draft.source_bytes {
                return Err(format!(
                    "gemma4_tensor_touch_source_size:{}!={}",
                    source_bytes, draft.source_bytes
                ));
            }
            Ok(TensorTouchPlanEntry {
                plan_slot: draft.plan_slot,
                source_bytes,
                identity_sha256: coordinate.identity_sha256,
                block_ordinal: draft.block_ordinal,
                role_kind: draft.role_kind,
                class: draft.class,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(TensorTouchPlan {
        catalog_sha256: catalog.catalog_sha256(),
        entries,
    })
}

fn append_draft(
    drafts: &mut Vec<BindingDraft>,
    binding: &Value,
    block_ordinal: u32,
    role_kind: u32,
    class: TensorTouchClass,
) -> Result<(), String> {
    let tensor = binding
        .get("tensor")
        .ok_or_else(|| "gemma4_tensor_touch_tensor_missing".to_string())?;
    let tensor_name = required_text(tensor, "name", "tensor_name")?.to_string();
    if binding.get("name").and_then(Value::as_str) != Some(tensor_name.as_str()) {
        return Err(format!(
            "gemma4_tensor_touch_binding_name_mismatch:{tensor_name}"
        ));
    }
    let source_bytes = tensor
        .get("n_bytes")
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("gemma4_tensor_touch_source_bytes_invalid:{tensor_name}"))?;
    let plan_slot = u64::try_from(drafts.len())
        .map_err(|_| "gemma4_tensor_touch_plan_slot_overflow".to_string())?;
    drafts.push(BindingDraft {
        plan_slot,
        relative_path: format!("{tensor_name}_s000000.mlf"),
        tensor_name,
        source_bytes,
        block_ordinal,
        role_kind,
        class,
    });
    Ok(())
}

fn required_text<'a>(root: &'a Value, field: &str, label: &str) -> Result<&'a str, String> {
    root.get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("gemma4_tensor_touch_{label}_missing"))
}

pub(crate) fn build_tensor_touch_trace(
    plan: &TensorTouchPlan,
    body_execution_count: u64,
    embedding_execution_count: u64,
    output_execution_count: u64,
) -> Result<Vec<u8>, String> {
    if plan.entries.is_empty()
        || plan.catalog_sha256 == [0; 32]
        || body_execution_count == 0
        || embedding_execution_count == 0
        || output_execution_count == 0
    {
        return Err("gemma4_tensor_touch_counters_invalid".into());
    }
    let payload_bytes = plan
        .entries
        .len()
        .checked_mul(TENSOR_TOUCH_RECORD_BYTES as usize)
        .ok_or_else(|| "gemma4_tensor_touch_payload_overflow".to_string())?;
    let mut trace = Vec::with_capacity(64 + payload_bytes);
    trace.extend_from_slice(b"LKTENS1\0");
    trace.extend_from_slice(&1u32.to_le_bytes());
    trace.extend_from_slice(&TENSOR_TOUCH_RECORD_BYTES.to_le_bytes());
    trace.extend_from_slice(&(plan.entries.len() as u64).to_le_bytes());
    trace.extend_from_slice(&plan.catalog_sha256);
    trace.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    for entry in &plan.entries {
        let compute_touches = match entry.class {
            TensorTouchClass::Embedding => embedding_execution_count,
            TensorTouchClass::Body => body_execution_count,
            TensorTouchClass::Output => output_execution_count,
            TensorTouchClass::EmbeddingAndOutput => embedding_execution_count
                .checked_add(output_execution_count)
                .ok_or_else(|| "gemma4_tensor_touch_tied_count_overflow".to_string())?,
        };
        let activation_touches = 1u64;
        let total_touches = activation_touches
            .checked_add(compute_touches)
            .ok_or_else(|| "gemma4_tensor_touch_total_overflow".to_string())?;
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
        return Err("gemma4_tensor_touch_size_mismatch".into());
    }
    Ok(trace)
}

pub(crate) fn build_topk_trace(
    trace_width: u32,
    work_contract_sha256: [u8; 32],
    decode_steps: &[Value],
) -> Result<Vec<u8>, String> {
    if decode_steps.is_empty() || !(1..=256).contains(&trace_width) {
        return Err("gemma4_topk_trace_shape_invalid".into());
    }
    let width = trace_width as usize;
    let record_bytes = 16usize
        .checked_add(
            width
                .checked_mul(8)
                .ok_or_else(|| "gemma4_topk_record_overflow".to_string())?,
        )
        .ok_or_else(|| "gemma4_topk_record_overflow".to_string())?;
    let payload_bytes = decode_steps
        .len()
        .checked_mul(record_bytes)
        .ok_or_else(|| "gemma4_topk_payload_overflow".to_string())?;
    let mut trace = Vec::with_capacity(64 + payload_bytes);
    trace.extend_from_slice(b"LKTOPK1\0");
    trace.extend_from_slice(&1u32.to_le_bytes());
    trace.extend_from_slice(&trace_width.to_le_bytes());
    trace.extend_from_slice(&(decode_steps.len() as u64).to_le_bytes());
    trace.extend_from_slice(&work_contract_sha256);
    trace.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
    for (expected_step, row) in decode_steps.iter().enumerate() {
        let step = row
            .get("step")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| "gemma4_topk_step_invalid".to_string())?;
        if step as usize != expected_step {
            return Err("gemma4_topk_step_sequence_invalid".into());
        }
        let selected = row
            .get("next_token_id")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| "gemma4_topk_selected_token_invalid".to_string())?;
        let ids = row
            .get("topk_ids")
            .and_then(Value::as_array)
            .filter(|values| values.len() == width)
            .ok_or_else(|| "gemma4_topk_ids_invalid".to_string())?;
        let values = row
            .get("topk_values")
            .and_then(Value::as_array)
            .filter(|values| values.len() == width)
            .ok_or_else(|| "gemma4_topk_values_invalid".to_string())?;
        let first = ids
            .first()
            .and_then(|value| value.as_u64())
            .and_then(|value| u32::try_from(value).ok());
        if first != Some(selected) {
            return Err("gemma4_topk_selected_token_mismatch".into());
        }
        trace.extend_from_slice(&step.to_le_bytes());
        trace.extend_from_slice(&selected.to_le_bytes());
        trace.extend_from_slice(&0u64.to_le_bytes());
        for (id, value) in ids.iter().zip(values) {
            let id = id
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| "gemma4_topk_id_invalid".to_string())?;
            let value = value
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| "gemma4_topk_value_nonfinite".to_string())?
                as f32;
            if !value.is_finite() {
                return Err("gemma4_topk_value_f32_nonfinite".into());
            }
            trace.extend_from_slice(&id.to_le_bytes());
            trace.extend_from_slice(&value.to_le_bytes());
        }
    }
    if trace.len() != 64 + payload_bytes {
        return Err("gemma4_topk_trace_size_mismatch".into());
    }
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn topk_trace_is_typed_bounded_and_work_bound() {
        let rows = vec![json!({
            "step": 0,
            "next_token_id": 7,
            "topk_ids": [7, 9],
            "topk_values": [3.5, 1.25],
        })];
        let trace = build_topk_trace(2, [0x5a; 32], &rows).unwrap();
        assert_eq!(&trace[..8], b"LKTOPK1\0");
        assert_eq!(u32::from_le_bytes(trace[12..16].try_into().unwrap()), 2);
        assert_eq!(u64::from_le_bytes(trace[16..24].try_into().unwrap()), 1);
        assert_eq!(&trace[24..56], &[0x5a; 32]);
        assert_eq!(trace.len(), 64 + 32);
        assert!(build_topk_trace(0, [0; 32], &rows).is_err());
    }

    #[test]
    fn tensor_touch_trace_counts_tied_embedding_and_output() {
        let plan = TensorTouchPlan {
            catalog_sha256: [0x61; 32],
            entries: vec![TensorTouchPlanEntry {
                plan_slot: 4,
                source_bytes: 1024,
                identity_sha256: [0x62; 32],
                block_ordinal: TERMINAL_BLOCK,
                role_kind: ROLE_OUTPUT_HEAD,
                class: TensorTouchClass::EmbeddingAndOutput,
            }],
        };
        let trace = build_tensor_touch_trace(&plan, 3, 3, 2).unwrap();
        assert_eq!(&trace[..8], b"LKTENS1\0");
        assert_eq!(u32::from_le_bytes(trace[12..16].try_into().unwrap()), 80);
        assert_eq!(u64::from_le_bytes(trace[16..24].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(trace[88..96].try_into().unwrap()), 5);
        assert_eq!(u64::from_le_bytes(trace[96..104].try_into().unwrap()), 6);
        assert_eq!(trace.len(), 144);
    }
}
