use lokai_model_qwen36::{
    plan_dense_device_residency, DenseMixerRolePlan, DenseResidencyPolicy, DenseTensorRolePlan,
};
use serde_json::Value;
use std::env;
use std::fs;
use std::path::Path;

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen36_dense_role_plan_audit_failed:{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() != 4 && args.len() != 7 && args.len() != 8 {
        return Err(format!(
            "usage:{} MODEL_CONFIG_JSON TENSOR_MAP_JSON BLOCK_COUNT [FREE_DEVICE_MB RUNTIME_RESERVE_MB OUTPUT_HEAD_ROWS [MAX_HOT_BLOCKS]]",
            args.first()
                .map(String::as_str)
                .unwrap_or("audit_dense_role_plan")
        ));
    }
    let config_path = Path::new(&args[1]);
    let tensor_map_path = Path::new(&args[2]);
    let block_count = args[3]
        .parse::<usize>()
        .map_err(|error| format!("block_count_invalid:{error}"))?;
    let config: Value = serde_json::from_slice(
        &fs::read(config_path)
            .map_err(|error| format!("config_read:{}:{error}", config_path.display()))?,
    )
    .map_err(|error| format!("config_parse:{}:{error}", config_path.display()))?;
    let tensor_map: Value = serde_json::from_slice(
        &fs::read(tensor_map_path)
            .map_err(|error| format!("tensor_map_read:{}:{error}", tensor_map_path.display()))?,
    )
    .map_err(|error| format!("tensor_map_parse:{}:{error}", tensor_map_path.display()))?;
    let plan = DenseTensorRolePlan::bind_json(&config, &tensor_map, block_count)
        .map_err(|error| error.to_string())?;
    let residency = if args.len() >= 7 {
        let free_device_bytes = parse_mb(&args[4], "free_device_mb")?;
        let runtime_reserve_bytes = parse_mb(&args[5], "runtime_reserve_mb")?;
        let output_head_rows = args[6]
            .parse::<usize>()
            .map_err(|error| format!("output_head_rows_invalid:{error}"))?;
        let max_hot_blocks = args
            .get(7)
            .map(|value| {
                value
                    .parse::<usize>()
                    .map_err(|error| format!("max_hot_blocks_invalid:{error}"))
            })
            .transpose()?;
        Some(
            plan_dense_device_residency(
                &plan,
                free_device_bytes,
                &DenseResidencyPolicy {
                    runtime_reserve_bytes,
                    output_head_rows,
                    max_hot_blocks,
                },
            )
            .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    let tensor_map_entries = tensor_map
        .get("tensors")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let linear_blocks = plan
        .blocks
        .iter()
        .filter(|block| matches!(block.mixer, DenseMixerRolePlan::Linear(_)))
        .count();
    let full_attention_blocks = plan.blocks.len().saturating_sub(linear_blocks);
    let source_bytes = plan
        .blocks
        .iter()
        .flat_map(|block| block.bindings())
        .map(|binding| binding.source_bytes)
        .chain([
            plan.embedding.source_bytes,
            plan.final_norm.source_bytes,
            plan.output_head.source_bytes,
        ])
        .sum::<u64>();
    let model_id = config
        .get("fields")
        .and_then(|fields| fields.get("general.model_id"))
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let fingerprint = plan
        .fingerprint_sha256
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let receipt = serde_json::json!({
        "schema_version": "lokai.qwen3_6_dense_tensor_role_plan_audit.v1",
        "status": "passed_fail_closed",
        "ok": true,
        "model_id": model_id,
        "model_module": "lokai_model_qwen36",
        "model_family": plan.family.id(),
        "runtime_tensor_namespace": plan.tensor_namespace.id(),
        "block_count": plan.blocks.len(),
        "linear_attention_blocks": linear_blocks,
        "full_attention_blocks": full_attention_blocks,
        "tensor_map_entries": tensor_map_entries,
        "bound_role_count": plan.role_count(),
        "unresolved_role_count": 0,
        "unused_tensor_map_entries": tensor_map_entries.saturating_sub(plan.role_count()),
        "represented_source_bytes": source_bytes,
        "stable_source_slots": true,
        "fingerprint_sha256": fingerprint,
        "content_hash_sealed": false,
        "content_hash_seal_blocker": "Phase A admitted per-artifact hashes must be joined to the role plan before sealed MLF coordinate admission",
        "device_residency_plan": residency.as_ref().map(|value| serde_json::json!({
            "schema_version": "lokai.qwen3_6_dense_device_residency_plan.v1",
            "free_device_bytes": value.free_device_bytes,
            "runtime_reserve_bytes": value.runtime_reserve_bytes,
            "output_head_f32_bytes": value.output_head_f32_bytes,
            "streaming_workspace_bytes": value.streaming_workspace_bytes,
            "available_block_bytes": value.available_block_bytes,
            "selected_blocks": value.selected_blocks,
            "selected_plan_slots": value.selected_plan_slots,
            "selected_mixer_f32_bytes": value.selected_mixer_f32_bytes,
            "selected_ffn_f32_bytes": value.selected_ffn_f32_bytes,
            "selected_total_f32_bytes": value.selected_total_f32_bytes,
            "first_streamed_block": value.first_streamed_block,
            "unallocated_bytes": value.unallocated_bytes,
            "exact_f32_compute_contract": value.exact_f32_compute_contract,
            "whole_block_admission": true,
        })),
        "promotion_allowed": false
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&receipt)
            .map_err(|error| format!("receipt_serialize:{error}"))?
    );
    Ok(())
}

fn parse_mb(value: &str, field: &str) -> Result<u64, String> {
    value
        .parse::<u64>()
        .map_err(|error| format!("{field}_invalid:{error}"))?
        .checked_mul(1024 * 1024)
        .ok_or_else(|| format!("{field}_overflow"))
}
