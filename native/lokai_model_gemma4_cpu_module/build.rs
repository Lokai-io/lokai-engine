use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const SOURCE_CRATES: &[&str] = &[
    "lokai_model_gemma4",
    "lokai_model_gemma4_core",
    "lokai_model_gemma4_cpu_module",
    "lokai_runtime_abi",
    "lokai_runtime_core",
];

const BF16_RUNTIME_MODULE_MANIFEST: &str = r#"{"schema":"lokai.runtime_module_abi.v1","abi_version":1,"module_id":"lokai.model.gemma4_e2b.bf16.cpu","runtime_path_id":"gemma4.bf16.cpu.spine","model_ids":["gemma4_e2b_it_safetensors_source"],"architecture_ids":["gemma4"],"backend_ids":["cpu"],"qtypes":["BF16"],"runtime_payload_contract":{"schema_version":"lokai.gemma4.bf16.cpu.runtime_payload.v1","required_fields":["schema_version","model_id","backend_id","runtime_path_id","bindings_path","bindings_sha256","bridge_plan_path","bridge_plan_sha256","pack_root","pack_provenance_path","pack_provenance_sha256","admitted_manifest_sha256","source_artifact_sha256","source_identity_kind","chunk_rows","rms_eps","softcap","stop_token_ids"],"path_hash_pairs":[{"path_field":"bindings_path","sha256_field":"bindings_sha256"},{"path_field":"bridge_plan_path","sha256_field":"bridge_plan_sha256"},{"path_field":"pack_provenance_path","sha256_field":"pack_provenance_sha256"}]},"phase_path_ids":["phase.gemma4.cpu_text_session"],"policy_ids":["policy.gemma4.bf16.cpu.private_candidate"],"readiness":"native_session_execution_candidate","ownership":{"sealed_phase_a_activation":true,"per_work_phase_a_authority_reseal":true,"model_owned_token_preparation":true,"model_owned_complete_text_stack":true,"model_owned_final_norm":true,"model_owned_output_head":true,"persistent_model_sources":true,"ordinary_kv_cache":true,"shared_kv_cache":true,"native_token_feedback":true,"native_stop_token_control":true,"native_adaptive_completion":true,"topk_trace":true,"tensor_touch_trace":true,"exact_lifecycle_receipts":true,"result_commit":true},"execution_limits":{"row_count":1,"maximum_source_context_rows":262144,"maximum_topk_receipt_width":256,"mission_completion_hard_cap":false,"adaptive_completion":true,"adaptive_completion_schema":"lokai.adaptive_completion.v1"},"cpu":{"source_format":"BF16_MLF","source_residency":"mmap_page_demand_and_retained_decoded_layers","hardware_provider":"scalar_parallel_cpu_reference","cuda_provider_extracted":false,"vulkan_provider_extracted":false},"trace":{"topk":{"receipt_json":true,"binary_sidecar":true,"schema_version":"lokai.topk_trace.v1","transport":"abi_result_binary_extension"},"tensor_touch":{"supported":true,"fail_closed":true,"schema_version":"lokai.tensor_touch_trace.v1","transport":"abi_result_binary_extension"}},"multimodal":{"source_tensors_present":true,"execution_qualified":false},"cancellation":{"symbol":"lokai_runtime_cancel_session_v1","scope":"sticky_pre_execution"},"execution_assurance":{"classification":"private_fail_closed_candidate","single_work_unit_per_activated_owner":false,"sequential_work_units_require_result_release":true,"full_lokai_trusted_runtime_claimed":false,"production_admission":false,"native_warden":true,"adaptive_completion":true,"binary_topk_trace":true,"tensor_touch_trace":true,"multimodal_execution":false,"payload_content_hash_validation":false,"monolith_callback":false,"python_hot_callback":false,"torch_runtime_dependency":false}}"#;

const Q8_RUNTIME_MODULE_MANIFEST: &str = r#"{"schema":"lokai.runtime_module_abi.v1","abi_version":1,"module_id":"lokai.model.gemma4_e2b.q8_0_g32.cpu","runtime_path_id":"gemma4.q8_0_g32.cpu.spine","model_ids":["gemma4_e2b_it_safetensors_source"],"architecture_ids":["gemma4"],"backend_ids":["cpu"],"qtypes":["Q8_0"],"retained_source_qtypes":["BF16"],"quantization_contract":"ggml_q8_0_g32_v1","runtime_payload_contract":{"schema_version":"lokai.gemma4.q8_0_g32.cpu.runtime_payload.v1","required_fields":["schema_version","model_id","backend_id","runtime_path_id","quantization_contract","quantized_model_id","bindings_path","bindings_sha256","bridge_plan_path","bridge_plan_sha256","pack_root","pack_provenance_path","pack_provenance_sha256","admitted_manifest_sha256","source_artifact_sha256","source_identity_kind","chunk_rows","rms_eps","softcap","stop_token_ids"],"path_hash_pairs":[{"path_field":"bindings_path","sha256_field":"bindings_sha256"},{"path_field":"bridge_plan_path","sha256_field":"bridge_plan_sha256"},{"path_field":"pack_provenance_path","sha256_field":"pack_provenance_sha256"}]},"phase_path_ids":["phase.gemma4.cpu_text_session"],"policy_ids":["policy.gemma4.q8_0_g32.cpu.private_candidate"],"readiness":"native_session_execution_candidate","ownership":{"sealed_phase_a_activation":true,"per_work_phase_a_authority_reseal":true,"model_owned_token_preparation":true,"model_owned_complete_text_stack":true,"model_owned_final_norm":true,"model_owned_output_head":true,"persistent_model_sources":true,"ordinary_kv_cache":true,"shared_kv_cache":true,"native_token_feedback":true,"native_stop_token_control":true,"native_adaptive_completion":true,"topk_trace":true,"tensor_touch_trace":true,"exact_lifecycle_receipts":true,"result_commit":true},"execution_limits":{"row_count":1,"maximum_source_context_rows":262144,"maximum_topk_receipt_width":256,"mission_completion_hard_cap":false,"adaptive_completion":true,"adaptive_completion_schema":"lokai.adaptive_completion.v1"},"cpu":{"source_format":"MIXED_Q8_0_G32_BF16_MLF","source_residency":"mmap_packed_page_demand","hardware_provider":"avx2_q8_dot_or_scalar_reference","cuda_provider_extracted":false,"vulkan_provider_extracted":false},"trace":{"topk":{"receipt_json":true,"binary_sidecar":true,"schema_version":"lokai.topk_trace.v1","transport":"abi_result_binary_extension"},"tensor_touch":{"supported":true,"fail_closed":true,"schema_version":"lokai.tensor_touch_trace.v1","transport":"abi_result_binary_extension"}},"multimodal":{"source_tensors_present":true,"execution_qualified":false},"cancellation":{"symbol":"lokai_runtime_cancel_session_v1","scope":"sticky_pre_execution"},"execution_assurance":{"classification":"private_fail_closed_candidate","single_work_unit_per_activated_owner":false,"sequential_work_units_require_result_release":true,"full_lokai_trusted_runtime_claimed":false,"production_admission":false,"native_warden":true,"adaptive_completion":true,"binary_topk_trace":true,"tensor_touch_trace":true,"multimodal_execution":false,"payload_content_hash_validation":false,"monolith_callback":false,"python_hot_callback":false,"torch_runtime_dependency":false}}"#;

fn collect_tree(root: &Path, output: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_tree(&path, output);
        } else if path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| matches!(value, "rs" | "toml" | "lock"))
        {
            output.push(path);
        }
    }
}

fn main() {
    let bf16 = env::var_os("CARGO_FEATURE_BF16").is_some();
    let q8 = env::var_os("CARGO_FEATURE_Q8_0_G32").is_some();
    let (runtime_manifest, closure_domain) = match (bf16, q8) {
        (true, false) => (
            BF16_RUNTIME_MODULE_MANIFEST,
            b"lokai.gemma4.bf16.cpu_runtime_module_source_closure.v1".as_slice(),
        ),
        (false, true) => (
            Q8_RUNTIME_MODULE_MANIFEST,
            b"lokai.gemma4.q8_0_g32.cpu_runtime_module_source_closure.v1".as_slice(),
        ),
        _ => panic!("select exactly one Gemma 4 CPU runtime qtype feature"),
    };
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let native_root = manifest_dir.parent().unwrap();
    let mut sources = Vec::new();
    for crate_name in SOURCE_CRATES {
        let crate_root = native_root.join(crate_name);
        for metadata in ["Cargo.toml", "Cargo.lock", "build.rs"] {
            let path = crate_root.join(metadata);
            if path.is_file() {
                sources.push(path);
            }
        }
        collect_tree(&crate_root.join("src"), &mut sources);
    }
    sources.sort();
    sources.dedup();

    let mut closure = Sha256::new();
    closure.update(closure_domain);
    for path in &sources {
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = fs::read(path).unwrap();
        let relative = path
            .strip_prefix(native_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        closure.update((relative.len() as u64).to_le_bytes());
        closure.update(relative.as_bytes());
        closure.update((bytes.len() as u64).to_le_bytes());
        closure.update(Sha256::digest(&bytes));
    }
    let digest: [u8; 32] = closure.finalize().into();
    assert_ne!(digest, [0; 32]);
    let literal = digest
        .iter()
        .map(|byte| format!("0x{byte:02x}"))
        .collect::<Vec<_>>()
        .join(", ");
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("module_build_identity.rs"),
        format!(
            "pub(crate) const MODULE_BUILD_SHA256: [u8; 32] = [{literal}];\n\
             pub(crate) const RUNTIME_MODULE_MANIFEST: &[u8] = b{runtime_manifest:?};\n"
        ),
    )
    .unwrap();
}
