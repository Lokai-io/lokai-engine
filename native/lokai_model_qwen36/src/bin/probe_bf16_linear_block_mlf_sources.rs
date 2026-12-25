#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
mod linux {
    use lokai_backend_cuda::cuda_session_stream::CudaSessionStream;
    use lokai_backend_cuda::exact_device_source::CudaExactDeviceSourceStage;
    use lokai_backend_cuda::exact_source_pipeline::{
        CudaExactSourcePipeline, CudaExactSourcePipelineLimits,
    };
    use lokai_model_qwen36::{
        bind_qwen36_bf16_linear_block_device_sources,
        decode_qwen36_bf16_linear_attention_host_sources, qwen36_bf16_linear_block_source_island,
        DenseMixerRolePlan, DenseTensorRolePlan, QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT,
    };
    use lokai_runtime_core::{MlfSourceCatalog, MlfSourceSpec};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};

    pub fn run() -> Result<(), String> {
        let mut args = std::env::args().skip(1);
        let model_config_path = absolute(args.next(), "model config")?;
        let tensor_map_path = absolute(args.next(), "tensor map")?;
        let pack_root = absolute(args.next(), "pack root")?;
        let identity_manifest_path = absolute(args.next(), "identity manifest")?;
        let block_index = args
            .next()
            .unwrap_or_else(|| "0".into())
            .parse::<usize>()
            .map_err(|error| format!("block index invalid:{error}"))?;
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }

        let model_config_bytes =
            fs::read(&model_config_path).map_err(|error| format!("model config read:{error}"))?;
        let tensor_map_bytes =
            fs::read(&tensor_map_path).map_err(|error| format!("tensor map read:{error}"))?;
        let identity_manifest_bytes = fs::read(&identity_manifest_path)
            .map_err(|error| format!("identity manifest read:{error}"))?;
        let model_config: Value = serde_json::from_slice(&model_config_bytes)
            .map_err(|error| format!("model config parse:{error}"))?;
        let tensor_map: Value = serde_json::from_slice(&tensor_map_bytes)
            .map_err(|error| format!("tensor map parse:{error}"))?;
        let identity_manifest: Value = serde_json::from_slice(&identity_manifest_bytes)
            .map_err(|error| format!("identity manifest parse:{error}"))?;
        validate_identity_manifest_contract(&identity_manifest)?;
        let role_plan = DenseTensorRolePlan::bind_json(&model_config, &tensor_map, 64)
            .map_err(|error| format!("role plan bind:{error}"))?;
        let block = role_plan
            .blocks
            .get(block_index)
            .ok_or_else(|| format!("block missing:{block_index}"))?;
        let DenseMixerRolePlan::Linear(linear) = &block.mixer else {
            return Err(format!("block is not linear:{block_index}"));
        };
        let bindings = [
            &linear.in_proj_qkv,
            &linear.in_proj_z,
            &linear.in_proj_a,
            &linear.in_proj_b,
            &linear.conv1d,
            &linear.a_log,
            &linear.dt_bias,
            &linear.norm,
        ];
        let identity_files = manifest_files(&identity_manifest)?;
        let specs = bindings
            .iter()
            .map(|binding| {
                let source_artifact_sha256 = identity_files
                    .get(&binding.mlf_relative_path)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "identity manifest source missing:{}",
                            binding.mlf_relative_path
                        )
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
            .map_err(|error| format!("catalog open:{error}"))?;
        let island = qwen36_bf16_linear_block_source_island(&catalog, &role_plan, block_index, 1)?;
        let declared_source_bytes = island.declared_source_bytes;
        let mut pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT,
                maximum_stage_bytes: declared_source_bytes,
                maximum_live_stages: 1,
                source_readers: 4,
                byte_balanced_readers: true,
                automatic_read_ahead: false,
            })
            .map_err(|error| format!("pipeline open:{error}"))?;
        pipeline
            .admit_token(vec![island])
            .map_err(|error| format!("pipeline admit:{error}"))?;
        pipeline
            .prime()
            .map_err(|error| format!("pipeline prime:{error}"))?;
        let stage = pipeline
            .take_next()
            .map_err(|error| format!("pipeline take:{error}"))?
            .ok_or_else(|| "pipeline returned no source stage".to_string())?;
        let host_sources =
            decode_qwen36_bf16_linear_attention_host_sources(&catalog, &role_plan, &stage)?;

        // The stream establishes the CUDA runtime context before any driver
        // module or device-source operation, matching the product lifecycle.
        let stream = CudaSessionStream::create("qwen36_bf16_mlf_source_probe")?;
        let mut device = CudaExactDeviceSourceStage::upload(
            stage,
            stream.pointer(),
            "qwen36_bf16_mlf_source_probe",
        )?;
        let device_sources =
            bind_qwen36_bf16_linear_block_device_sources(&catalog, &role_plan, &device)?;
        device.recycle_source_after_upload(&mut pipeline, "qwen36_bf16_mlf_source_probe")?;
        device.record_consumed(stream.pointer(), "qwen36_bf16_mlf_source_probe")?;
        stream.synchronize("qwen36_bf16_mlf_source_probe_retire")?;
        let device_receipt = device.retire(&mut pipeline, "qwen36_bf16_mlf_source_probe")?;
        let pipeline_receipt = pipeline.receipt().clone();

        let ok = catalog.len() == QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT
            && device_sources.exact_source_count == QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT
            && device_sources
                .projection_weight_device_addresses
                .iter()
                .all(|address| *address != 0)
            && device_sources
                .projection_identity_sha256
                .iter()
                .all(|identity| *identity != [0; 32])
            && host_sources.conv.len() == 4 * 10_240
            && host_sources.ssm_a.len() == 48
            && host_sources.dt_bias.len() == 48
            && host_sources.linear_norm.len() == 128
            && pipeline_receipt.stages_started == 1
            && pipeline_receipt.stages_completed == 1
            && pipeline_receipt.stages_released == 1
            && pipeline_receipt.source_reads == QWEN36_BF16_LINEAR_BLOCK_SOURCE_COUNT as u64
            && pipeline_receipt.source_bytes_read == declared_source_bytes
            && pipeline_receipt.live_stages == 0;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": "lokai.qwen36.bf16_linear_block_mlf_source_probe.v1",
                "ok": ok,
                "scope": "exact_real_mlf_source_ownership_only",
                "promotion_allowed": false,
                "speed_claim": false,
                "block_index": block_index,
                "model_config_path": model_config_path,
                "model_config_sha256": hex_digest(&Sha256::digest(&model_config_bytes).into()),
                "tensor_map_path": tensor_map_path,
                "tensor_map_sha256": hex_digest(&Sha256::digest(&tensor_map_bytes).into()),
                "pack_root": pack_root,
                "identity_manifest_path": identity_manifest_path,
                "identity_manifest_sha256": hex_digest(&identity_manifest_sha256),
                "role_plan_sha256": hex_digest(&role_plan.fingerprint_sha256),
                "catalog_sha256": hex_digest(&catalog.catalog_sha256()),
                "exact_source_count": device_sources.exact_source_count,
                "declared_source_bytes": declared_source_bytes,
                "projection_source_identities": device_sources
                    .projection_identity_sha256
                    .iter()
                    .map(hex_digest)
                    .collect::<Vec<_>>(),
                "host_state": {
                    "source_dtype": "BF16",
                    "runtime_dtype": "F32",
                    "conversion_scope": "activation_only_small_state",
                    "conv_values": host_sources.conv.len(),
                    "ssm_a_values": host_sources.ssm_a.len(),
                    "dt_bias_values": host_sources.dt_bias.len(),
                    "linear_norm_values": host_sources.linear_norm.len(),
                },
                "device_stage": device_receipt,
                "source_pipeline": {
                    "token_ordinal": pipeline_receipt.token_ordinal,
                    "admitted_islands": pipeline_receipt.admitted_islands,
                    "admitted_demands": pipeline_receipt.admitted_demands,
                    "declared_source_bytes": pipeline_receipt.declared_source_bytes,
                    "stages_started": pipeline_receipt.stages_started,
                    "stages_completed": pipeline_receipt.stages_completed,
                    "stages_released": pipeline_receipt.stages_released,
                    "source_reads": pipeline_receipt.source_reads,
                    "source_bytes_read": pipeline_receipt.source_bytes_read,
                    "source_read_wall_ns": pipeline_receipt.source_read_wall_ns,
                    "source_read_sum_ns": pipeline_receipt.source_read_sum_ns,
                    "source_readers": pipeline_receipt.source_readers,
                    "byte_balanced_readers": pipeline_receipt.byte_balanced_readers,
                    "automatic_read_ahead": pipeline_receipt.automatic_read_ahead,
                    "buffer_allocations": pipeline_receipt.buffer_allocations,
                    "cuda_pinned_buffer_allocations": pipeline_receipt.cuda_pinned_buffer_allocations,
                    "cuda_pinned_stage_reads": pipeline_receipt.cuda_pinned_stage_reads,
                    "live_stages": pipeline_receipt.live_stages,
                    "live_stage_peak": pipeline_receipt.live_stage_peak,
                    "recycled_buffer_bytes": pipeline_receipt.recycled_buffer_bytes,
                },
                "ownership": {
                    "model_role_binding": "lokai_model_qwen36",
                    "bounded_source_reader": "lokai_backend_cuda::exact_source_pipeline",
                    "device_source_owner": "lokai_backend_cuda::exact_device_source",
                    "python_hot_callbacks": false,
                    "torch_imported": false,
                    "monolith_callback": false,
                },
                "remaining": [
                    "execute_independent_linear_block_component_with_these_real_projection_leases",
                    "bind_full_attention_and_ffn_blocks",
                    "full_depth_text_warden_quality_and_clean_install_qualification",
                ],
            }))
            .map_err(|error| format!("receipt serialize:{error}"))?
        );
        if ok {
            Ok(())
        } else {
            Err("real MLF source ownership gate failed".into())
        }
    }

    fn absolute(raw: Option<String>, label: &str) -> Result<PathBuf, String> {
        let path = PathBuf::from(raw.ok_or_else(|| format!("{label} path required"))?);
        if !path.is_absolute() {
            return Err(format!("{label} path must be absolute:{}", path.display()));
        }
        Ok(path)
    }

    fn manifest_files(manifest: &Value) -> Result<BTreeMap<String, [u8; 32]>, String> {
        let entries = manifest
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(|| "identity manifest files missing".to_string())?;
        let mut files = BTreeMap::new();
        for entry in entries {
            let path = entry
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "identity manifest path missing".to_string())?;
            let sha256 = parse_digest(
                entry
                    .get("sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("identity manifest sha missing:{path}"))?,
            )?;
            if files.insert(path.to_string(), sha256).is_some() {
                return Err(format!("identity manifest duplicate path:{path}"));
            }
        }
        Ok(files)
    }

    fn validate_identity_manifest_contract(manifest: &Value) -> Result<(), String> {
        let manifest_type = manifest.get("type").and_then(Value::as_str);
        let schema_version = manifest.get("schema_version").and_then(Value::as_u64);
        if manifest_type != Some("lokai_mlf_pack_identity_manifest") || schema_version != Some(1) {
            return Err(format!(
                "identity manifest contract mismatch:type={manifest_type:?}:schema_version={schema_version:?}"
            ));
        }
        Ok(())
    }

    fn parse_digest(value: &str) -> Result<[u8; 32], String> {
        if value.len() != 64 {
            return Err(format!("digest length invalid:{}", value.len()));
        }
        let mut digest = [0u8; 32];
        for (index, target) in digest.iter_mut().enumerate() {
            *target = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
                .map_err(|error| format!("digest invalid:{error}"))?;
        }
        Ok(digest)
    }

    fn hex_digest(value: &[u8; 32]) -> String {
        let mut result = String::with_capacity(64);
        for byte in value {
            use std::fmt::Write;
            let _ = write!(result, "{byte:02x}");
        }
        result
    }

    #[allow(dead_code)]
    fn _under(path: &Path, root: &Path) -> bool {
        path.starts_with(root)
    }

    #[cfg(test)]
    mod tests {
        use super::validate_identity_manifest_contract;
        use serde_json::json;

        #[test]
        fn identity_manifest_contract_accepts_sealed_v1_shape() {
            let manifest = json!({
                "type": "lokai_mlf_pack_identity_manifest",
                "schema_version": 1,
            });
            assert!(validate_identity_manifest_contract(&manifest).is_ok());
        }

        #[test]
        fn identity_manifest_contract_rejects_wrong_type_or_version() {
            let wrong_type = json!({
                "type": "other",
                "schema_version": 1,
            });
            let wrong_version = json!({
                "type": "lokai_mlf_pack_identity_manifest",
                "schema_version": 2,
            });
            assert!(validate_identity_manifest_contract(&wrong_type).is_err());
            assert!(validate_identity_manifest_contract(&wrong_version).is_err());
        }
    }
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = linux::run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("probe_bf16_linear_block_mlf_sources requires Linux CUDA");
    std::process::exit(2);
}
