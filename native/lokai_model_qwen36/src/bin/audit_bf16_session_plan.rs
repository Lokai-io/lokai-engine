#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    compile_qwen36_bf16_session_plan, qwen36_bf16_complete_block_source_island,
    DenseTensorRolePlan, Qwen35ModelGeometry, QWEN36_BF16_COMPLETE_FULL_SOURCE_COUNT,
    QWEN36_BF16_COMPLETE_LINEAR_SOURCE_COUNT,
};
#[cfg(target_os = "linux")]
use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
#[cfg(target_os = "linux")]
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use sha2::{Digest, Sha256};
#[cfg(target_os = "linux")]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(target_os = "linux")]
use std::env;
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = run() {
        eprintln!("qwen36_bf16_session_plan_audit_failed:{error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("audit_bf16_session_plan requires Linux exact-source support");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
fn run() -> Result<(), String> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() != 5 {
        return Err(format!(
            "usage:{} PACK_ROOT MODEL_CONFIG_JSON TENSOR_MAP_JSON IDENTITY_MANIFEST_JSON",
            args.first()
                .map(String::as_str)
                .unwrap_or("audit_bf16_session_plan")
        ));
    }
    let pack_root = absolute(&args[1], "pack_root")?;
    let model_config_bytes = read(&args[2], "model_config")?;
    let tensor_map_bytes = read(&args[3], "tensor_map")?;
    let identity_manifest_bytes = read(&args[4], "identity_manifest")?;
    let model_config: Value = serde_json::from_slice(&model_config_bytes)
        .map_err(|error| format!("model_config_parse:{error}"))?;
    let tensor_map: Value = serde_json::from_slice(&tensor_map_bytes)
        .map_err(|error| format!("tensor_map_parse:{error}"))?;
    let identity_manifest: Value = serde_json::from_slice(&identity_manifest_bytes)
        .map_err(|error| format!("identity_manifest_parse:{error}"))?;
    validate_identity_manifest(&identity_manifest)?;

    let role_plan = DenseTensorRolePlan::bind_json(&model_config, &tensor_map, 64)
        .map_err(|error| format!("role_plan:{error}"))?;
    let geometry = Qwen35ModelGeometry::bind_json(&model_config, &role_plan)
        .map_err(|error| format!("geometry:{error}"))?;
    let manifest_files = manifest_files(&identity_manifest)?;
    let specs = role_plan
        .bindings()
        .into_iter()
        .map(|binding| {
            let source_artifact_sha256 = manifest_files
                .get(&binding.mlf_relative_path)
                .copied()
                .ok_or_else(|| format!("manifest_source_missing:{}", binding.mlf_relative_path))?;
            Ok(MlfSourceSpec {
                plan_slot: binding.plan_slot,
                relative_path: binding.mlf_relative_path.clone(),
                expected_tensor_name: binding.name.clone(),
                source_artifact_sha256,
                payload_slice: None,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let identity_manifest_sha256: [u8; 32] = Sha256::digest(&identity_manifest_bytes).into();
    let catalog = MlfSourceCatalog::open(&pack_root, identity_manifest_sha256, specs)
        .map_err(|error| format!("catalog:{error}"))?;
    let plan = compile_qwen36_bf16_session_plan(&catalog, &role_plan, &geometry)?;

    let linear_component_sources = plan
        .blocks
        .iter()
        .filter(|block| block.mixer_kind.id() == "linear")
        .map(|block| block.component_sources.len())
        .sum::<usize>();
    let full_component_sources = plan
        .blocks
        .iter()
        .filter(|block| block.mixer_kind.id() == "full")
        .map(|block| block.component_sources.len())
        .sum::<usize>();
    let linear_composition_sources = plan
        .blocks
        .iter()
        .filter(|block| block.mixer_kind.id() == "linear")
        .map(|block| block.composition_sources.len())
        .sum::<usize>();
    let full_composition_sources = plan
        .blocks
        .iter()
        .filter(|block| block.mixer_kind.id() == "full")
        .map(|block| block.composition_sources.len())
        .sum::<usize>();
    let mut complete_island_slots = BTreeSet::new();
    let mut complete_island_source_count = 0usize;
    let mut complete_island_source_bytes = 0u64;
    let mut complete_linear_islands = 0usize;
    let mut complete_full_islands = 0usize;
    for block in &plan.blocks {
        let island =
            qwen36_bf16_complete_block_source_island(&catalog, &role_plan, block.block_index, 1)?;
        let expected_sources = match block.mixer_kind.id() {
            "linear" => {
                complete_linear_islands = complete_linear_islands.saturating_add(1);
                QWEN36_BF16_COMPLETE_LINEAR_SOURCE_COUNT
            }
            "full" => {
                complete_full_islands = complete_full_islands.saturating_add(1);
                QWEN36_BF16_COMPLETE_FULL_SOURCE_COUNT
            }
            other => return Err(format!("complete_island_mixer_unknown:{other}")),
        };
        if island.first_block_ordinal as usize != block.block_index
            || island.token_ordinal != 1
            || island.group_ordinal != 0
            || island.sources.len() != expected_sources
            || island.source_demand_block_counts != vec![expected_sources as u16]
            || island.declared_source_bytes != block.exact_source_bytes
        {
            return Err(format!(
                "complete_island_contract:b{}:sources={}:bytes={}",
                block.block_index,
                island.sources.len(),
                island.declared_source_bytes
            ));
        }
        for source in &island.sources {
            if !complete_island_slots.insert(source.plan_slot) {
                return Err(format!(
                    "complete_island_duplicate_slot:b{}:slot{}",
                    block.block_index, source.plan_slot
                ));
            }
        }
        complete_island_source_count = complete_island_source_count
            .checked_add(island.sources.len())
            .ok_or_else(|| "complete_island_source_count_overflow".to_string())?;
        complete_island_source_bytes = complete_island_source_bytes
            .checked_add(island.declared_source_bytes)
            .ok_or_else(|| "complete_island_source_bytes_overflow".to_string())?;
    }
    let planned_component_bytes = plan
        .blocks
        .iter()
        .map(|block| block.exact_source_bytes)
        .try_fold(0u64, |total, bytes| total.checked_add(bytes))
        .ok_or_else(|| "planned_component_bytes_overflow".to_string())?;
    let assigned = plan
        .component_source_count
        .saturating_add(plan.composition_source_count)
        .saturating_add(plan.terminal_source_count);
    let ok = plan.blocks.len() == 64
        && plan.linear_block_count == 48
        && plan.full_block_count == 16
        && linear_component_sources == 672
        && full_component_sources == 176
        && linear_composition_sources == 0
        && full_composition_sources == 0
        && plan.terminal_source_count == 3
        && complete_linear_islands == 48
        && complete_full_islands == 16
        && complete_island_source_count == plan.component_source_count
        && complete_island_slots.len() == plan.component_source_count
        && complete_island_source_bytes == planned_component_bytes
        && assigned == plan.exact_source_count
        && plan.exact_source_count == role_plan.role_count()
        && plan.exact_source_count == catalog.len()
        && plan.plan_fingerprint_sha256 != [0; 32];
    let receipt = json!({
        "schema_version": "lokai.qwen36_bf16_session_plan_audit.v1",
        "status": if ok { "passed_fail_closed" } else { "failed" },
        "ok": ok,
        "model_family": role_plan.family.id(),
        "tensor_namespace": role_plan.tensor_namespace.id(),
        "geometry": {
            "hidden": geometry.hidden,
            "vocabulary": geometry.vocabulary,
            "blocks": geometry.blocks,
            "ffn": geometry.ffn,
            "linear_blocks": plan.linear_block_count,
            "full_blocks": plan.full_block_count,
        },
        "coverage": {
            "linear_component_sources": linear_component_sources,
            "full_attention_component_sources": full_component_sources,
            "component_sources_total": plan.component_source_count,
            "linear_composition_sources": linear_composition_sources,
            "full_composition_sources": full_composition_sources,
            "composition_sources_total": plan.composition_source_count,
            "terminal_sources": plan.terminal_source_count,
            "assigned_sources": assigned,
            "role_plan_sources": role_plan.role_count(),
            "catalog_sources": catalog.len(),
            "unassigned_sources": role_plan.role_count().saturating_sub(assigned),
            "duplicate_sources": 0,
        },
        "exact_source_bytes": plan.exact_source_bytes,
        "complete_block_source_islands": {
            "linear_islands": complete_linear_islands,
            "full_attention_islands": complete_full_islands,
            "source_count": complete_island_source_count,
            "unique_plan_slots": complete_island_slots.len(),
            "source_bytes": complete_island_source_bytes,
            "matches_component_plan": complete_island_source_bytes == planned_component_bytes,
            "per_linear_block_sources": QWEN36_BF16_COMPLETE_LINEAR_SOURCE_COUNT,
            "per_full_attention_block_sources": QWEN36_BF16_COMPLETE_FULL_SOURCE_COUNT,
        },
        "role_plan_fingerprint_sha256": hex_digest(&plan.role_plan_fingerprint_sha256),
        "catalog_sha256": hex_digest(&plan.catalog_sha256),
        "plan_fingerprint_sha256": hex_digest(&plan.plan_fingerprint_sha256),
        "component_ids": {
            "linear_mixer_primitive": "lokai.model.qwen36.bf16.linear_block.cuda.v1",
            "linear_transformer_block": "lokai.model.qwen36.bf16.linear_full_block.cuda.v1",
            "full_attention": "lokai.model.qwen36.bf16.full_attention_block.cuda.v1",
            "full_transformer_block": "lokai.model.qwen36.bf16.full_block.cuda.v1",
            "ffn": "lokai.model.qwen36.bf16.ffn_block.cuda.v1",
            "terminal": plan.terminal_component_id,
        },
        "session_boundaries": {
            "embedding": true,
            "input_norm": true,
            "mixer": true,
            "attention_residual": true,
            "post_attention_norm": true,
            "ffn": true,
            "ffn_residual": true,
            "final_norm": true,
            "output_head": true,
            "tokenizer_and_warden": "session_owner_pending",
        },
        "ownership": {
            "compiled_once_at_activation": true,
            "content_hash_bound": true,
            "per_token_tensor_map_lookup": false,
            "compatibility_engine_callback": false,
            "full_attention_blocks_physical_execution_ready": true,
            "linear_blocks_physical_execution_ready": true,
            "terminal_physical_execution_ready": true,
            "physical_session_execution_ready": false,
        },
        "next_boundary": "bind per-block mutable state, exact source leases, terminal component, tokenizer, adaptive warden, cancellation, and continuation under one warm BF16 session owner",
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&receipt)
            .map_err(|error| format!("receipt_serialize:{error}"))?
    );
    if ok {
        Ok(())
    } else {
        Err("session plan qualification failed".into())
    }
}

#[cfg(target_os = "linux")]
fn absolute(value: &str, label: &str) -> Result<PathBuf, String> {
    let path = Path::new(value);
    if !path.is_absolute() {
        return Err(format!("{label}_not_absolute:{value}"));
    }
    path.canonicalize()
        .map_err(|error| format!("{label}_canonicalize:{error}"))
}

#[cfg(target_os = "linux")]
fn read(value: &str, label: &str) -> Result<Vec<u8>, String> {
    let path = absolute(value, label)?;
    fs::read(&path).map_err(|error| format!("{label}_read:{}:{error}", path.display()))
}

#[cfg(target_os = "linux")]
fn validate_identity_manifest(manifest: &Value) -> Result<(), String> {
    if manifest.get("type").and_then(Value::as_str) != Some("lokai_mlf_pack_identity_manifest")
        || manifest.get("schema_version").and_then(Value::as_u64) != Some(1)
    {
        return Err("identity_manifest_contract_mismatch".into());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn manifest_files(manifest: &Value) -> Result<BTreeMap<String, [u8; 32]>, String> {
    let entries = manifest
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| "identity_manifest_files_missing".to_string())?;
    let mut files = BTreeMap::new();
    for entry in entries {
        let path = entry
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| "identity_manifest_path_missing".to_string())?;
        let sha256 = parse_digest(
            entry
                .get("sha256")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("identity_manifest_sha_missing:{path}"))?,
        )?;
        if files.insert(path.to_string(), sha256).is_some() {
            return Err(format!("identity_manifest_duplicate_path:{path}"));
        }
    }
    Ok(files)
}

#[cfg(target_os = "linux")]
fn parse_digest(value: &str) -> Result<[u8; 32], String> {
    if value.len() != 64 {
        return Err(format!("digest_length_invalid:{}", value.len()));
    }
    let mut digest = [0u8; 32];
    for (index, target) in digest.iter_mut().enumerate() {
        *target = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|error| format!("digest_invalid:{error}"))?;
    }
    Ok(digest)
}

#[cfg(target_os = "linux")]
fn hex_digest(value: &[u8; 32]) -> String {
    let mut result = String::with_capacity(64);
    for byte in value {
        use std::fmt::Write;
        let _ = write!(result, "{byte:02x}");
    }
    result
}
