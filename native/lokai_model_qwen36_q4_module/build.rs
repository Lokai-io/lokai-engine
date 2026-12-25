use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const SOURCE_CRATES: &[&str] = &[
    "lokai_backend_cuda",
    "lokai_backend_vulkan",
    "lokai_model_qwen36",
    "lokai_model_qwen36_core",
    "lokai_model_qwen36_q4_module",
    "lokai_quant_q1",
    "lokai_runtime_abi",
    "lokai_runtime_core",
    "lokai_tokenizer",
];

const DEFAULT_MODEL_ID: &str = "qwen3_6_27b_q4_k_pure";
const SUPPORTED_MODEL_IDS: &[&str] = &[DEFAULT_MODEL_ID, "qwen3_8_27b_q4_k_pure"];
const MAXIMUM_TEACHER_LOGICAL_ROW_COUNT: usize = 1024;
const RUNTIME_MODULE_MANIFEST_TEMPLATE: &str = r#"{"schema":"lokai.runtime_module_abi.v1","abi_version":1,"module_id":"lokai.model.qwen36.q4.cuda","runtime_path_id":"qwen3_5_hybrid.q4.cuda.spine","model_ids":["__MODEL_ID__"],"backend_ids":["cuda"],"qtypes":["Q4_K"],"readiness":"native_session_execution_candidate","ownership":{"sealed_phase_a_activation":true,"mlf_catalog":true,"compiled_role_plan":true,"bounded_pinned_source_pipeline":true,"packed_device_source_stages":true,"persistent_activation_owner":true,"reusable_sequential_owner":true,"cross_request_kv_continuation":true,"same_response_parent_continuation":true,"semantic_interruption_seal":true,"per_work_phase_a_authority_reseal":true,"native_token_body_assembly":true,"native_prompt_embedding":true,"native_token_loop":true,"native_warden_execution":true,"prompt_boundary_mtp_candidate":true,"topk_trace":true,"result_commit":true},"execution_limits":{"row_count":1,"maximum_context_rows":16384,"maximum_steps":16384,"maximum_topk_trace_width":256},"decode":{"sealed_cached_modes":["q8","exact_f32"],"default":"q8","mtp_mode":"architecture_qualified_speed_disqualified"},"trace":{"topk":{"schema":"lokai.topk_trace.v1","transport":"abi_result_binary_extension","single_sync_checkpoint":true,"activation_selected_width":true}},"cancellation":{"symbol":"lokai_runtime_cancel_session_v1","scope":"sticky_pre_execution"},"execution_assurance":{"classification":"private_fail_closed_candidate","single_work_unit_per_activated_owner":false,"sequential_work_units_require_result_release":true,"rearm_failure_poisons_owner":true,"full_lokai_trusted_runtime_claimed":false,"production_admission":false,"python_hotpath_required":false,"monolith_callback":false}}"#;
const ROW_SET_RUNTIME_MODULE_MANIFEST_TEMPLATE: &str = r#"{"schema":"lokai.runtime_module_abi.v1","abi_version":1,"module_id":"lokai.model.qwen36.q4.row_set.cuda","runtime_path_id":"qwen3_5_hybrid.q4.row_set.cuda.spine","model_ids":["__MODEL_ID__"],"backend_ids":["cuda"],"qtypes":["Q4_K"],"readiness":"native_row_set_execution_candidate","ownership":{"sealed_phase_a_activation":true,"mlf_catalog":true,"compiled_role_plan":true,"bounded_pinned_source_pipeline":true,"packed_device_source_stages":true,"persistent_activation_owner":true,"reusable_row_set_owner":true,"native_logical_row_wave_scheduler":true,"continuous_slot_refill":false,"cross_request_kv_continuation":true,"same_response_parent_continuation":true,"concurrent_parent_specialist_orientation":true,"specialist_evidence_append":true,"semantic_interruption_seal":true,"per_work_phase_a_authority_reseal":true,"native_token_body_assembly":true,"native_prompt_embedding":true,"native_token_loop":true,"native_warden_execution":true,"shared_terminal_sources":true,"lineage_local_mutable_state":true,"variable_logical_width":true,"physical_pb4_cached_body":true,"qualified_fused_post_norm_q8":true,"qualified_fused_down_residual":true,"qualified_gate_up_rows2_shared":true,"ambient_execution_knobs":false,"topk_trace":true,"topk_trace_lineage_index":true,"result_commit":true},"execution_limits":{"minimum_row_count":1,"row_count":20,"physical_row_count":4,"maximum_logical_row_count":20,"maximum_context_rows_per_row":8192,"maximum_steps_per_row":8192,"maximum_topk_trace_width":256},"decode":{"sealed_cached_modes":["q8","exact_f32"],"default":"q8","mtp_mode":"not_admitted"},"trace":{"topk":{"schema":"lokai.topk_trace.v1","transport":"abi_result_binary_extension","record_order":"row_major","lineage_index_schema":"lokai.topk_trace.lineage_index.v1","training_signal_class":"live_top2_parity_only","teacher_target_eligible":false,"activation_selected_width":true}},"cancellation":{"symbol":"lokai_runtime_cancel_session_v1","scope":"sticky_pre_execution"},"execution_assurance":{"classification":"private_fail_closed_candidate","independent_rows_supported":true,"conversation_logical_width_one":true,"unused_physical_lanes_inactive":true,"sequential_work_units_require_result_release":true,"rearm_failure_poisons_owner":true,"narrow_warden_tail_disclosed":true,"full_lokai_trusted_runtime_claimed":false,"production_admission":false,"python_hotpath_required":false,"monolith_callback":false}}"#;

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
            .is_some_and(|value| matches!(value, "rs" | "cu" | "cuh" | "wgsl"))
        {
            output.push(path);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=LOKAI_Q4_MODEL_ID");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ROW_SET_RUNTIME");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CANDIDATE_32K_CONTEXT");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CANDIDATE_64K_CONTEXT");
    let row_set_runtime = env::var_os("CARGO_FEATURE_ROW_SET_RUNTIME").is_some();
    let candidate_32k_context = env::var_os("CARGO_FEATURE_CANDIDATE_32K_CONTEXT").is_some();
    let candidate_64k_context = env::var_os("CARGO_FEATURE_CANDIDATE_64K_CONTEXT").is_some();
    assert!(!(candidate_64k_context && (row_set_runtime || candidate_32k_context)),
            "64k resident runtime features are mutually exclusive");
    assert!(
        !(row_set_runtime && candidate_32k_context),
        "row-set-runtime and candidate-32k-context are mutually exclusive"
    );
    let model_id = env::var("LOKAI_Q4_MODEL_ID").unwrap_or_else(|_| DEFAULT_MODEL_ID.to_owned());
    if !SUPPORTED_MODEL_IDS.contains(&model_id.as_str()) {
        panic!("unsupported LOKAI_Q4_MODEL_ID: {model_id}");
    }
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
        for directory in ["src", "shaders", "kernels", "experiments"] {
            collect_tree(&crate_root.join(directory), &mut sources);
        }
    }
    sources.sort();
    sources.dedup();

    let mut closure = Sha256::new();
    closure.update(b"lokai.qwen.q4_runtime_module_source_closure.v3");
    closure.update([u8::from(row_set_runtime)]);
    closure.update([u8::from(candidate_32k_context)]);
    closure.update([u8::from(candidate_64k_context)]);
    closure.update((model_id.len() as u64).to_le_bytes());
    closure.update(model_id.as_bytes());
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
    let runtime_manifest = if row_set_runtime {
        ROW_SET_RUNTIME_MODULE_MANIFEST_TEMPLATE
            .replace(
                "\"maximum_logical_row_count\":20",
                &format!("\"maximum_logical_row_count\":{MAXIMUM_TEACHER_LOGICAL_ROW_COUNT}"),
            )
            .replace(
                "\"continuous_slot_refill\":false",
                "\"continuous_slot_refill\":false,\"wide_teacher_inventory_scheduler\":true",
            )
    } else if candidate_64k_context {
        RUNTIME_MODULE_MANIFEST_TEMPLATE
            .replace("native_session_execution_candidate", "native_session_64k_execution_candidate")
            .replace("\"cross_request_kv_continuation\":true",
                     "\"cross_request_kv_continuation\":true,\"candidate_64k_context\":true,\"primary_bf16_required\":true")
            .replace("\"maximum_context_rows\":16384,\"maximum_steps\":16384",
                     "\"maximum_context_rows\":65536,\"maximum_steps\":65536")
    } else if candidate_32k_context {
        RUNTIME_MODULE_MANIFEST_TEMPLATE
            .replace(
                "\"readiness\":\"native_session_execution_candidate\"",
                "\"readiness\":\"native_session_32k_execution_candidate\"",
            )
            .replace(
                "\"cross_request_kv_continuation\":true",
                "\"cross_request_kv_continuation\":true,\"candidate_32k_context\":true",
            )
            .replace(
                "\"maximum_context_rows\":16384,\"maximum_steps\":16384",
                "\"maximum_context_rows\":32768,\"maximum_steps\":32768",
            )
    } else {
        RUNTIME_MODULE_MANIFEST_TEMPLATE.to_string()
    }
    .replace("__MODEL_ID__", &model_id)
    .replace(
        "\"topk_trace\":true",
        "\"topk_trace\":true,\"tensor_touch_trace\":true",
    )
    .replace(
        "}},\"cancellation\"",
        "},\"tensor_touch\":{\"schema\":\"lokai.tensor_touch_trace.v1\",\"transport\":\"abi_result_binary_extension\",\"counter_scope\":\"work_unit\",\"signal_class\":\"stable_source_identity_and_execution_touch\",\"activation_salience\":false,\"quantization_noise_localization\":false,\"safe_drop_evidence\":false}},\"cancellation\"",
    );
    let runtime_manifest = runtime_manifest.replace(
        "\"native_warden_execution\":true",
        "\"native_warden_execution\":true,\"numeric_literal_repetition\":true",
    );
    let runtime_manifest = if row_set_runtime {
        runtime_manifest
    } else {
        runtime_manifest.replace("sticky_pre_execution", "native_token_boundary")
    };
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("module_build_identity.rs"),
        format!(
            "pub(crate) const MODULE_BUILD_SHA256: [u8; 32] = [{literal}];\n\
             pub(crate) const MODEL_ID: &str = {model_id:?};\n\
             pub(crate) const RUNTIME_MODULE_MANIFEST: &[u8] = b{runtime_manifest:?};\n"
        ),
    )
    .unwrap();
}
