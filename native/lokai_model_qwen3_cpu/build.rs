use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const SOURCE_CRATES: &[&str] = &[
    "lokai_backend_cpu",
    "lokai_prefill_engine",
    "lokai_model_qwen3",
    "lokai_model_qwen3_cpu",
    "lokai_quant_dispatch",
    "lokai_quant_q4_q5_q8",
    "lokai_runtime_abi",
    "lokai_runtime_cpu_pool",
];

const RUNTIME_MODULE_MANIFEST: &str = r#"{"schema":"lokai.runtime_module_abi.v1","abi_version":1,"module_id":"__MODULE_ID__","runtime_path_id":"__RUNTIME_PATH_ID__","model_ids":["__MODEL_ID__"],"architecture_ids":["standard_qwen3"],"backend_ids":["cpu"],"qtypes":["__QTYPE__"],"phase_path_ids":["phase.qwen3.cpu_session"],"policy_ids":["__POLICY_ID__"],"readiness":"native_session_execution_candidate","minimums":{"host_bytes":__MINIMUM_HOST_BYTES__},"ownership":{"sealed_phase_a_activation":true,"per_work_phase_a_authority_reseal":true,"mlf_catalog":true,"compiled_role_plan":true,"persistent_mmap_source_pack":true,"hardware_selected_projection":true,"adaptive_cpu_pool":true,"cpu_pool_selection_boundary":"work_unit","persistent_activation_owner":true,"reusable_sequential_owner":true,"independent_work_state_rearm":true,"persistent_kv":true,"native_token_feedback":true,"full_vocabulary_output_head":true,"terminal_prompt_output_head_only":true,"block_major_causal_prefill_canary":true,"native_stop_token_control":true,"nonfinite_fail_closed":true,"result_commit":true},"execution_limits":{"row_count":1,"maximum_context_rows":262144,"maximum_steps":262144,"maximum_topk_trace_width":256,"mission_completion_hard_cap":false},"cpu":{"projection_modes":__CPU_PROJECTION_MODES__,"selection":"runtime_hardware_detection","source_residency":"mmap_page_demand","model_body_residency":"adaptive_os_page_cache"},"trace":{"topk":{"supported":true,"schema_version":"lokai.topk_trace.v1"},"tensor_touch":{"supported":true,"schema_version":"lokai.tensor_touch_trace.v1","counter_scope":"dense_logical_rows_not_memory_reads"}},"cancellation":{"symbol":"lokai_runtime_cancel_session_v1","scope":"sticky_before_execution_and_between_blocks_and_tokens"},"execution_assurance":{"classification":"private_fail_closed_candidate","single_work_unit_per_activated_owner":false,"sequential_work_units_require_result_release":true,"full_lokai_trusted_runtime_claimed":false,"production_admission":false,"monolith_callback":false,"python_hot_callback":false,"torch_runtime_dependency":false,"chunked_prefill_qualified":false,"cross_request_continuation_qualified":false}}"#;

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
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_AVXVNNI_CANARY");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_AVX512_CANARY");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_PARALLEL_ATTENTION_CANARY");
    println!("cargo:rerun-if-env-changed=LOKAI_QWEN3_CPU_VARIANT");
    println!("cargo:rustc-check-cfg=cfg(qwen3_cpu_q4_variant)");
    let variant = env::var("LOKAI_QWEN3_CPU_VARIANT").unwrap_or_else(|_| "q8".to_string());
    let (
        module_id,
        model_id,
        runtime_path_id,
        qtype,
        policy_id,
        payload_schema,
        minimum_host_bytes,
    ) = match variant.as_str() {
        "q8" => (
            "lokai.model.qwen3_4b_instruct_2507.q8.cpu",
            "qwen3_4b_instruct_2507_q8",
            "qwen3_dense.q8.cpu.spine",
            "Q8_0",
            "policy.qwen3.q8.cpu.candidate",
            "lokai.qwen3.q8.cpu.runtime_payload.v1",
            5_368_709_120u64,
        ),
        "q4" | "q4_all_rank2" => {
            println!("cargo:rustc-cfg=qwen3_cpu_q4_variant");
            // The Compact pack includes a quantized tied embedding/output matrix.
            // Its manifest and activation authority must agree across CPU, Vulkan and Android.
            let compact = variant == "q4_all_rank2";
            (
                if compact {
                    "lokai.model.qwen3_4b_instruct_2507.q4_0_all_rank2.cpu"
                } else {
                    "lokai.model.qwen3_4b_instruct_2507.q4_0.cpu"
                },
                if compact {
                    "qwen3_4b_instruct_2507_q4_0_all_rank2_candidate"
                } else {
                    "qwen3_4b_instruct_2507_q4_0"
                },
                "qwen3_dense.q4_0.cpu.spine",
                "Q4_0",
                "policy.qwen3.q4_0.cpu.candidate",
                "lokai.qwen3.q4_0.cpu.runtime_payload.v1",
                3_221_225_472u64,
            )
        }
        value => panic!("unsupported LOKAI_QWEN3_CPU_VARIANT:{value}"),
    };
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let native_root = manifest_dir.parent().unwrap();
    let mut sources = Vec::new();
    let progress_crates: &[&str] = if cfg!(feature = "action-progress") {
        &["lokai_tokenizer"]
    } else {
        &[]
    };
    let session_crates: &[&str] = if cfg!(feature = "retained-session-canary") {
        &["lokai_model_qwen36_session"]
    } else {
        &[]
    };
    for crate_name in SOURCE_CRATES.iter().chain(progress_crates).chain(session_crates) {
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
    closure.update(b"lokai.qwen3.packed.cpu_runtime_module_source_closure.v3");
    closure.update(variant.as_bytes());
    let mut features: Vec<_> = env::vars_os()
        .filter_map(|(key, _)| key.to_str()?.strip_prefix("CARGO_FEATURE_").map(str::to_owned))
        .collect();
    features.sort();
    for feature in features {
        closure.update((feature.len() as u64).to_le_bytes());
        closure.update(feature.as_bytes());
    }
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
    let projection_modes = if env::var_os("CARGO_FEATURE_AVXVNNI_CANARY").is_some() {
        r#"["avxvnni_multirow","avxvnni_all","avxvnni_ffn","avx2_adaptive_row_interleaved","avx2_adaptive_ffn_qkv","avx2_fused_ffn","avx2","scalar"]"#
    } else {
        r#"["avx2_adaptive_row_interleaved","avx2_adaptive_ffn_qkv","avx2_fused_ffn","avx2","scalar"]"#
    };
    let projection_modes = projection_modes.replacen('[', "[\"avx2_classic_integer\",\"avx2_q8_all\",\"avx2_q8_decode_wide_prefill\",", 1);
    let projection_modes = if env::var_os("CARGO_FEATURE_AVX512_CANARY").is_some() {
        projection_modes.replacen('[', "[\"avx512\",\"avx512_wide_prefill_avx2_decode\",\"avx512_matrix_prefill_avx2_decode\",", 1)
    } else {
        projection_modes.to_string()
    };
    let projection_modes = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => r#"["neon_classic_integer","scalar"]"#.to_string(),
        Ok("x86_64") => projection_modes,
        _ => r#"["scalar"]"#.to_string(),
    };
    let runtime_module_manifest = RUNTIME_MODULE_MANIFEST
        .replace("__MODULE_ID__", module_id)
        .replace("__MODEL_ID__", model_id)
        .replace("__RUNTIME_PATH_ID__", runtime_path_id)
        .replace("__QTYPE__", qtype)
        .replace("__POLICY_ID__", policy_id)
        .replace("__MINIMUM_HOST_BYTES__", &minimum_host_bytes.to_string())
        .replace("__CPU_PROJECTION_MODES__", &projection_modes);
    let attention_schedule = if cfg!(feature = "head-major-kv") {
        "shared_causal_gqa_head_major_keys8_pool_group2_or_4x128_or_heads_ordered_sums"
    } else if cfg!(feature = "tiled-gqa-decode") {
        "shared_causal_gqa_paired_prefill_tiled_decode_group4x128_or_heads_ordered_sums"
    } else if cfg!(feature = "paired-gqa-prefill") {
        "shared_causal_gqa_paired_group4x128_or_heads_ordered_sums"
    } else if env::var_os("CARGO_FEATURE_GROUPED_HEADS_CANARY").is_some() {
        "shared_causal_gqa_parallel_group4_or_heads_ordered_sums"
    } else if env::var_os("CARGO_FEATURE_PARALLEL_ATTENTION_CANARY").is_some() {
        "shared_causal_gqa_parallel_rows_and_heads_ordered_sums"
    } else {
        "shared_causal_gqa_serial_ordered_sums"
    };
    let runtime_module_manifest = runtime_module_manifest.replace(
        "\"selection\":\"runtime_hardware_detection\"",
        &format!("\"attention_schedule\":\"{attention_schedule}\",\"selection\":\"runtime_hardware_detection\""),
    );
    let runtime_module_manifest = runtime_module_manifest.replace(
        "\"ownership\":{",
        &format!(
            "\"ownership\":{{\"async_action_progress\":{},\"retained_session_canary\":{},\"shared_warden\":{},\"native_cpu_token_state\":{},\"live_repair_control\":{},",
            cfg!(feature = "action-progress"), cfg!(feature = "retained-session-canary"),
            cfg!(feature = "shared-warden-canary"), cfg!(feature = "governed-cpu-trial"),
            cfg!(feature = "governed-cpu-trial"),
        ),
    );
    let runtime_module_manifest = if cfg!(feature = "block-dot-prefill") &&
        env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            "\"classic_block_dot_prefill\":\"q4_q8_row8_scalar_block_order_when_avxvnni_f16c\",\"attention_schedule\":",
        )
    } else {
        runtime_module_manifest
    };
    let runtime_module_manifest = if cfg!(feature = "ordered-block-dot") &&
        env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            "\"classic_integer_order\":\"q4_q8_block32_all_rows_when_avxvnni_f16c\",\"attention_schedule\":",
        )
    } else {
        runtime_module_manifest
    };
    let runtime_module_manifest = if cfg!(feature = "cpu-ffn-panels") &&
        env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            "\"cpu_ffn_panels\":\"opt_in_pack_budget_avxvnni\",\"attention_schedule\":",
        )
    } else {
        runtime_module_manifest
    };
    let runtime_module_manifest = if cfg!(feature = "block-dot-weight-strips") &&
        env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            "\"classic_prefill_weights\":\"prepared_quad_multi_panel\",\"attention_schedule\":",
        )
    } else {
        runtime_module_manifest
    };
    let runtime_module_manifest = if cfg!(all(
        feature = "integer-decode-quad",
        any(feature = "q8-offset-decode", feature = "q4-vnni-decode")
    )) && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            "\"integer_decode_columns\":\"four_shared_activation_when_avxvnni_f16c\",\"attention_schedule\":",
        )
    } else {
        runtime_module_manifest
    };
    let runtime_module_manifest = if cfg!(feature = "q8-offset-decode") &&
        env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            "\"q8_integer_decode\":\"dot_zero_correction_when_avxvnni_f16c\",\"attention_schedule\":",
        )
    } else {
        runtime_module_manifest
    };
    let runtime_module_manifest = if cfg!(feature = "q4-vnni-decode") &&
        env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            "\"q4_integer_decode\":\"dot_zero_correction_when_avxvnni_f16c\",\"attention_schedule\":",
        )
    } else {
        runtime_module_manifest
    };
    let runtime_module_manifest = if cfg!(feature = "q4-panel-reuse") &&
        env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            "\"q4_avx2_prompt_layout\":\"packed_rows8_panel_reuse_avx2_or_avxvnni\",\"attention_schedule\":",
        )
    } else {
        runtime_module_manifest
    };
    let runtime_module_manifest = if cfg!(feature = "q8-packed-tiles") &&
        env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        let layout = if cfg!(feature = "q8-panel-reuse") {
            "packed_rows8_panel_reuse_avx2_or_avxvnni"
        } else {
            "packed_rows8_when_avxvnni"
        };
        runtime_module_manifest.replace(
            "\"attention_schedule\":",
            &format!("\"q8_avx2_prompt_layout\":\"{layout}\",\"attention_schedule\":"),
        )
    } else {
        runtime_module_manifest
    };
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("module_build_identity.rs"),
        format!(
            "pub(crate) const MODULE_BUILD_SHA256: [u8; 32] = [{literal}];\n\
             pub(crate) const RUNTIME_MODULE_MANIFEST: &[u8] = b{runtime_module_manifest:?};\n\
             pub(crate) const RUNTIME_MODULE_IDENTITY: &str = {module_id:?};\n\
             pub(crate) const RUNTIME_MODEL_IDENTITY: &str = {model_id:?};\n\
             pub(crate) const RUNTIME_PATH_IDENTITY: &str = {runtime_path_id:?};\n\
             pub(crate) const RUNTIME_QTYPE_IDENTITY: &str = {qtype:?};\n\
             pub(crate) const RUNTIME_PAYLOAD_SCHEMA_IDENTITY: &str = {payload_schema:?};\n"
        ),
    )
    .unwrap();
}
