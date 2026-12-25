#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod linux {
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::exact_device_source::CudaExactDeviceSourceStage;
    use lokai_backend_cuda::exact_source_pipeline::{
        CudaExactSourcePipeline, CudaExactSourcePipelineLimits,
    };
    use lokai_model_qwen36::{
        bind_qwen36_bf16_complete_block_device_sources,
        decode_qwen36_bf16_complete_block_host_sources, qwen36_bf16_complete_block_source_island,
        DenseMixerRolePlan, DenseTensorRolePlan, Qwen36Bf16CompleteBlockHostSources,
        Qwen36Bf16CompleteBlockKind, Qwen36Bf16CompleteMixerHostSources,
        QWEN36_BF16_COMPLETE_FULL_SOURCE_COUNT, QWEN36_BF16_COMPLETE_LINEAR_SOURCE_COUNT,
    };
    use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::collections::{BTreeMap, BTreeSet};
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};

    pub fn run() -> Result<(), String> {
        let args = env::args().collect::<Vec<_>>();
        if args.len() != 6 {
            return Err(format!(
                "usage:{} PACK_ROOT MODEL_CONFIG_JSON TENSOR_MAP_JSON IDENTITY_MANIFEST_JSON RECEIPT_JSON",
                args.first()
                    .map(String::as_str)
                    .unwrap_or("probe_bf16_complete_block_mlf_sources")
            ));
        }
        let pack_root = absolute(&args[1], "pack_root")?;
        let model_config_bytes = read(&args[2], "model_config")?;
        let tensor_map_bytes = read(&args[3], "tensor_map")?;
        let identity_manifest_bytes = read(&args[4], "identity_manifest")?;
        let receipt_path = output_path(&args[5], "receipt")?;
        let model_config: Value = serde_json::from_slice(&model_config_bytes)
            .map_err(|error| format!("model_config_parse:{error}"))?;
        let tensor_map: Value = serde_json::from_slice(&tensor_map_bytes)
            .map_err(|error| format!("tensor_map_parse:{error}"))?;
        let identity_manifest: Value = serde_json::from_slice(&identity_manifest_bytes)
            .map_err(|error| format!("identity_manifest_parse:{error}"))?;
        validate_identity_manifest(&identity_manifest)?;

        let role_plan = DenseTensorRolePlan::bind_json(&model_config, &tensor_map, 64)
            .map_err(|error| format!("role_plan:{error}"))?;
        let manifest_files = manifest_files(&identity_manifest)?;
        let specs = role_plan
            .bindings()
            .into_iter()
            .map(|binding| {
                let source_artifact_sha256 = manifest_files
                    .get(&binding.mlf_relative_path)
                    .copied()
                    .ok_or_else(|| {
                        format!("manifest_source_missing:{}", binding.mlf_relative_path)
                    })?;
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

        let linear_block = role_plan
            .blocks
            .iter()
            .find(|block| matches!(block.mixer, DenseMixerRolePlan::Linear(_)))
            .map(|block| block.block_index)
            .ok_or_else(|| "linear_block_missing".to_string())?;
        let full_block = role_plan
            .blocks
            .iter()
            .find(|block| matches!(block.mixer, DenseMixerRolePlan::Full(_)))
            .map(|block| block.block_index)
            .ok_or_else(|| "full_attention_block_missing".to_string())?;
        let stream = CudaSessionStream::create("qwen36_bf16_complete_mlf_sources")?;
        let linear = stage_block(&catalog, &role_plan, linear_block, 1, &stream)?;
        let full = stage_block(&catalog, &role_plan, full_block, 2, &stream)?;
        let ok = linear["ok"] == true
            && full["ok"] == true
            && linear["kind"] == "linear"
            && full["kind"] == "full_attention";
        let receipt = json!({
            "schema_version": "lokai.qwen36.bf16_complete_block_mlf_sources_probe.v1",
            "status": if ok { "passed_fail_closed" } else { "failed" },
            "ok": ok,
            "role_plan_fingerprint_sha256": hex_digest(&role_plan.fingerprint_sha256),
            "catalog_sha256": hex_digest(&catalog.catalog_sha256()),
            "identity_manifest_sha256": hex_digest(&identity_manifest_sha256),
            "blocks": [linear, full],
            "ownership": {
                "source_plan_owner": "lokai_model_qwen36",
                "bounded_reader_owner": "lokai_backend_cuda::exact_source_pipeline",
                "device_lease_owner": "lokai_backend_cuda::exact_device_source",
                "one_island_per_complete_block": true,
                "compatibility_engine_callback": false,
                "python_hot_callbacks": false,
                "torch_imported": false,
            },
            "scope": "physical source lifecycle only; no model arithmetic or speed claim",
        });
        fs::write(
            &receipt_path,
            serde_json::to_vec_pretty(&receipt)
                .map_err(|error| format!("receipt_serialize:{error}"))?,
        )
        .map_err(|error| format!("receipt_write:{}:{error}", receipt_path.display()))?;
        println!(
            "{}",
            serde_json::to_string_pretty(&receipt)
                .map_err(|error| format!("receipt_print:{error}"))?
        );
        if ok {
            Ok(())
        } else {
            Err("complete block MLF source lifecycle failed".into())
        }
    }

    fn stage_block(
        catalog: &MlfSourceCatalog,
        role_plan: &DenseTensorRolePlan,
        block_index: usize,
        token_ordinal: u64,
        stream: &CudaSessionStream,
    ) -> Result<Value, String> {
        let island = qwen36_bf16_complete_block_source_island(
            catalog,
            role_plan,
            block_index,
            token_ordinal,
        )?;
        let declared_source_bytes = island.declared_source_bytes;
        let expected_source_count = island.sources.len();
        let label = format!("qwen36_bf16_complete_mlf_sources_b{block_index}");
        let mut pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: expected_source_count,
                maximum_stage_bytes: declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: 4,
                byte_balanced_readers: true,
                automatic_read_ahead: false,
            })
            .map_err(|error| format!("pipeline_open:b{block_index}:{error}"))?;
        pipeline
            .admit_token(vec![island])
            .map_err(|error| format!("pipeline_admit:b{block_index}:{error}"))?;
        pipeline
            .prime()
            .map_err(|error| format!("pipeline_prime:b{block_index}:{error}"))?;
        let stage = pipeline
            .take_next()
            .map_err(|error| format!("pipeline_take:b{block_index}:{error}"))?
            .ok_or_else(|| format!("pipeline_empty:b{block_index}"))?;
        let host = decode_qwen36_bf16_complete_block_host_sources(catalog, role_plan, &stage)?;
        let host_summary = summarize_host(&host)?;
        let mut device = CudaExactDeviceSourceStage::upload(stage, stream.pointer(), &label)?;
        let bound = bind_qwen36_bf16_complete_block_device_sources(catalog, role_plan, &device)?;
        let unique_addresses = bound
            .projection_weight_device_addresses
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let unique_identities = bound
            .projection_identity_sha256
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let expected_projection_count = match bound.kind {
            Qwen36Bf16CompleteBlockKind::Linear => 8,
            Qwen36Bf16CompleteBlockKind::FullAttention => 7,
        };
        let kind = match bound.kind {
            Qwen36Bf16CompleteBlockKind::Linear => "linear",
            Qwen36Bf16CompleteBlockKind::FullAttention => "full_attention",
        };
        let expected_total_sources = match bound.kind {
            Qwen36Bf16CompleteBlockKind::Linear => QWEN36_BF16_COMPLETE_LINEAR_SOURCE_COUNT,
            Qwen36Bf16CompleteBlockKind::FullAttention => QWEN36_BF16_COMPLETE_FULL_SOURCE_COUNT,
        };
        let pointers_valid = bound
            .projection_weight_device_addresses
            .iter()
            .all(|address| *address != 0)
            && unique_addresses.len() == expected_projection_count;
        let identities_valid = unique_identities.len() == expected_projection_count;
        let source_count_valid = bound.exact_source_count == expected_total_sources
            && expected_source_count == expected_total_sources;

        device.recycle_source_after_upload(&mut pipeline, &label)?;
        device.record_consumed(stream.pointer(), &label)?;
        stream.synchronize(&format!("{label}_complete"))?;
        let device_receipt = device.retire(&mut pipeline, &label)?;
        let pipeline_receipt = pipeline.receipt().clone();
        let lifecycle_valid = pipeline_receipt.stages_started == 1
            && pipeline_receipt.stages_completed == 1
            && pipeline_receipt.stages_released == 1
            && pipeline_receipt.live_stages == 0;
        let ok = pointers_valid
            && identities_valid
            && source_count_valid
            && host_summary["finite"] == true
            && lifecycle_valid;
        Ok(json!({
            "ok": ok,
            "block_index": block_index,
            "kind": kind,
            "declared_source_bytes": declared_source_bytes,
            "exact_source_count": bound.exact_source_count,
            "projection_lease_count": bound.projection_weight_device_addresses.len(),
            "unique_projection_addresses": unique_addresses.len(),
            "unique_projection_identities": unique_identities.len(),
            "projection_identity_sha256": bound.projection_identity_sha256.iter().map(hex_digest).collect::<Vec<_>>(),
            "host_sources": host_summary,
            "device_stage": device_receipt,
            "source_pipeline": {
                "source_reads": pipeline_receipt.source_reads,
                "source_bytes_read": pipeline_receipt.source_bytes_read,
                "source_readers": pipeline_receipt.source_readers,
                "byte_balanced_readers": pipeline_receipt.byte_balanced_readers,
                "stages_started": pipeline_receipt.stages_started,
                "stages_completed": pipeline_receipt.stages_completed,
                "stages_released": pipeline_receipt.stages_released,
                "live_stages": pipeline_receipt.live_stages,
            },
        }))
    }

    fn summarize_host(host: &Qwen36Bf16CompleteBlockHostSources) -> Result<Value, String> {
        let finite_norms = host.input_norm.iter().all(|value| value.is_finite())
            && host
                .post_attention_norm
                .iter()
                .all(|value| value.is_finite());
        let mixer = match &host.mixer {
            Qwen36Bf16CompleteMixerHostSources::Linear {
                conv,
                ssm_a,
                dt_bias,
                linear_norm,
            } => json!({
                "kind": "linear",
                "conv_values": conv.len(),
                "ssm_a_values": ssm_a.len(),
                "dt_bias_values": dt_bias.len(),
                "linear_norm_values": linear_norm.len(),
                "finite": conv.iter().chain(ssm_a).chain(dt_bias).chain(linear_norm).all(|value| value.is_finite()),
            }),
            Qwen36Bf16CompleteMixerHostSources::FullAttention { q_norm, k_norm } => json!({
                "kind": "full_attention",
                "q_norm_values": q_norm.len(),
                "k_norm_values": k_norm.len(),
                "finite": q_norm.iter().chain(k_norm).all(|value| value.is_finite()),
            }),
        };
        let finite = finite_norms && mixer["finite"] == true;
        Ok(json!({
            "block_index": host.block_index,
            "input_norm_values": host.input_norm.len(),
            "post_attention_norm_values": host.post_attention_norm.len(),
            "mixer": mixer,
            "finite": finite,
        }))
    }

    fn validate_identity_manifest(manifest: &Value) -> Result<(), String> {
        if manifest.get("type").and_then(Value::as_str) != Some("lokai_mlf_pack_identity_manifest")
            || manifest.get("schema_version").and_then(Value::as_u64) != Some(1)
        {
            return Err("identity_manifest_contract_mismatch".into());
        }
        Ok(())
    }

    fn manifest_files(manifest: &Value) -> Result<BTreeMap<String, [u8; 32]>, String> {
        let files = manifest
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(|| "identity_manifest_files_missing".to_string())?;
        let mut result = BTreeMap::new();
        for file in files {
            let path = file
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "identity_manifest_path_missing".to_string())?;
            let digest = decode_sha256(
                file.get("sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("identity_manifest_sha_missing:{path}"))?,
            )?;
            if result.insert(path.to_string(), digest).is_some() {
                return Err(format!("identity_manifest_duplicate_path:{path}"));
            }
        }
        Ok(result)
    }

    fn decode_sha256(value: &str) -> Result<[u8; 32], String> {
        if value.len() != 64 {
            return Err(format!("sha256_length:{}", value.len()));
        }
        let mut digest = [0u8; 32];
        for (index, byte) in digest.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
                .map_err(|error| format!("sha256_hex:{error}"))?;
        }
        Ok(digest)
    }

    fn hex_digest(digest: &[u8; 32]) -> String {
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn absolute(value: &str, label: &str) -> Result<PathBuf, String> {
        let path = Path::new(value);
        if !path.is_absolute() {
            return Err(format!("{label}_not_absolute:{value}"));
        }
        path.canonicalize()
            .map_err(|error| format!("{label}_canonicalize:{error}"))
    }

    fn output_path(value: &str, label: &str) -> Result<PathBuf, String> {
        let path = PathBuf::from(value);
        if !path.is_absolute() {
            return Err(format!("{label}_not_absolute:{value}"));
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("{label}_parent:{}:{error}", parent.display()))?;
        }
        Ok(path)
    }

    fn read(value: &str, label: &str) -> Result<Vec<u8>, String> {
        let path = absolute(value, label)?;
        fs::read(&path).map_err(|error| format!("{label}_read:{}:{error}", path.display()))
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux::run() {
        eprintln!("qwen36_bf16_complete_block_mlf_sources_probe_failed:{error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("probe_bf16_complete_block_mlf_sources requires Linux with CUDA");
    std::process::exit(2);
}
