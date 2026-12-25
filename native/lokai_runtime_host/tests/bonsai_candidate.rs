#![cfg(target_os = "linux")]

use lokai_runtime_abi::{
    LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS, LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
    LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE, LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE,
    LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN, LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
    LOKAI_EXECUTION_TRACE_KIND_TOPK, LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
};
use lokai_runtime_core::{
    admit_runtime_path, ExecutionAdmission, HardwareCapabilitySnapshot, RuntimePathBinding,
    RuntimePathReadiness, RuntimePathRequest, SessionAdmission,
};
use lokai_runtime_host::{execute_candidate_packet, open_governed_runtime_candidate_session};
use lokai_runtime_loader::load_runtime_module;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

const MODEL_ID: &str = "prism_bonsai_27b_q1_0_g128";
const MODULE_ID: &str = "lokai.model.qwen35_bonsai.cuda";
const PHASE_A_MODULE_BINDING_SCHEMA_V1: &str = "lokai.phase_a.runtime_module_binding.v1";
const RUNTIME_PACK_LOCATOR_SCHEMA_V1: &str = "lokai.qwen35.runtime_pack_locator.v1";

fn sha256_file(path: &Path) -> [u8; 32] {
    Sha256::digest(fs::read(path).unwrap()).into()
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn parse_digest(value: &str) -> [u8; 32] {
    assert_eq!(value.len(), 64);
    let mut output = [0u8; 32];
    for (index, byte) in output.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).unwrap();
    }
    output
}

fn activation_fixture(root: &Path) -> Vec<u8> {
    let config_raw = fs::read(root.join("model_config.json")).unwrap();
    let tensor_map_raw = fs::read(root.join("tensor_map.json")).unwrap();
    let tokenizer_raw = fs::read(root.join("tokenizer.json")).unwrap();
    let provenance: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("mlf_provenance.json")).unwrap()).unwrap();
    let source_artifact_sha256 = provenance["source_model"]["artifact_sha256"]
        .as_str()
        .expect("source artifact identity");
    let manifest: [u8; 32] =
        Sha256::digest([config_raw.as_slice(), tensor_map_raw.as_slice()].concat()).into();
    serde_json::to_vec(&json!({
        "schema_version": RUNTIME_PACK_LOCATOR_SCHEMA_V1,
        "model_id": MODEL_ID,
        "backend_id": "cuda",
        "qtype": "Q1_0",
        "pack_root": root,
        "admitted_manifest_sha256": hex_digest(&manifest),
        "source_artifact_sha256": source_artifact_sha256,
        "model_config_sha256": hex_digest(&Sha256::digest(&config_raw).into()),
        "tensor_map_sha256": hex_digest(&Sha256::digest(&tensor_map_raw).into()),
        "tokenizer_sha256": hex_digest(&Sha256::digest(&tokenizer_raw).into()),
        "kernel_module_sha256": hex_digest(&[9; 32]),
        "model_config_relative_path": "model_config.json",
        "tensor_map_relative_path": "tensor_map.json",
        "tokenizer_relative_path": "tokenizer.json",
        "role_plan_block_count": 64,
        "source_pipeline": {
            "maximum_islands": 64,
            "maximum_demands": 1024,
            "maximum_stage_bytes": 1073741824u64,
            "maximum_live_stages": 2,
            "source_readers": 8,
            "byte_balanced_readers": true,
            "automatic_read_ahead": true,
        }
    }))
    .unwrap()
}

#[test]
#[ignore = "requires the admitted Bonsai MLF pack, Qwen DSO, and a CUDA device"]
fn generic_host_executes_hash_bound_bonsai_candidate_without_compatibility_engine() {
    let pack_root = PathBuf::from(
        std::env::var("LOKAI_BONSAI_Q1_PACK_ROOT").expect("LOKAI_BONSAI_Q1_PACK_ROOT"),
    );
    let artifact = PathBuf::from(
        std::env::var("LOKAI_BONSAI_RUNTIME_MODULE").expect("LOKAI_BONSAI_RUNTIME_MODULE"),
    )
    .canonicalize()
    .unwrap();
    let artifact_sha256 = sha256_file(&artifact);
    let module = load_runtime_module(&artifact, &hex_digest(&artifact_sha256)).unwrap();
    let inspection = module.inspection().clone();
    assert_eq!(inspection.module_id, MODULE_ID);
    assert!(!inspection.claims_full_glass_box_capabilities);
    assert_ne!(inspection.module_build_sha256, "0".repeat(64));
    let implemented_capability_flags =
        inspection.module_kind_flags & LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
    drop(module);

    let payload = activation_fixture(&pack_root);
    let binding = RuntimePathBinding {
        enabled: true,
        path_id: "qwen3_5_hybrid.q1.cuda".into(),
        module_id: MODULE_ID.into(),
        readiness: RuntimePathReadiness::Canary,
        model_ids: vec![MODEL_ID.into()],
        architecture_ids: vec!["qwen3_5_hybrid".into()],
        backend_ids: vec!["cuda".into()],
        qtypes: vec!["q1_0".into()],
        phase_path_ids: vec!["phase.qwen35.bonsai.native_session".into()],
        policy_ids: vec!["policy.qwen35.bonsai.candidate".into()],
        artifact_sha256,
        module_build_sha256: parse_digest(&inspection.module_build_sha256),
        implemented_capability_flags,
        required_capability_flags: implemented_capability_flags,
        min_device_bytes: 0,
        min_host_bytes: 0,
        required_hardware_features: Vec::new(),
    };
    let request = RuntimePathRequest {
        model_id: MODEL_ID.into(),
        architecture_id: "qwen3_5_hybrid".into(),
        backend_id: "cuda".into(),
        qtype: "q1_0".into(),
        required_phase_path_ids: vec!["phase.qwen35.bonsai.native_session".into()],
        required_capability_flags: implemented_capability_flags,
        allow_unpromoted: true,
    };
    let hardware = HardwareCapabilitySnapshot {
        backend_id: "cuda".into(),
        device_identity_sha256: [10; 32],
        available_device_bytes: u64::MAX,
        available_host_bytes: u64::MAX,
        feature_ids: Vec::new(),
    };
    let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
    let admitted_path = admit_runtime_path(&binding, &request, &hardware).unwrap();
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": PHASE_A_MODULE_BINDING_SCHEMA_V1,
        "model_id": MODEL_ID,
        "backend_id": "cuda",
        "runtime_path_id": admitted_path.path_id,
        "runtime_payload_sha256": hex_digest(&payload_sha256),
        "route_binding_sha256": hex_digest(&admitted_path.route_binding_sha256),
        "hardware_snapshot_sha256": hex_digest(&admitted_path.hardware_snapshot_sha256),
        "runtime_path_admission_sha256": hex_digest(&admitted_path.admission_sha256),
    }))
    .unwrap();
    let work_contract = serde_json::to_vec(&json!({
        "schema_version": "lokai.qwen35_adaptive_completion.v1",
        "enabled": true,
        "min_decode_steps": 8,
        "initial_decode_steps": 8,
        "continuation_enabled": false,
        "stop_token_ids": [248046],
    }))
    .unwrap();
    let execution_flags = LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS
        | LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
        | LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
        | LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE
        | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN;
    let packet = serde_json::to_vec(&json!({
        "schema_version": "lokai.runtime_candidate_execution.v1",
        "artifact_path": artifact,
        "route_binding": {
            "enabled": binding.enabled,
            "path_id": binding.path_id,
            "module_id": binding.module_id,
            "readiness": binding.readiness.as_str(),
            "model_ids": binding.model_ids,
            "architecture_ids": binding.architecture_ids,
            "backend_ids": binding.backend_ids,
            "qtypes": binding.qtypes,
            "phase_path_ids": binding.phase_path_ids,
            "policy_ids": binding.policy_ids,
            "artifact_sha256": hex_digest(&binding.artifact_sha256),
            "module_build_sha256": hex_digest(&binding.module_build_sha256),
            "implemented_capability_flags": binding.implemented_capability_flags,
            "required_capability_flags": binding.required_capability_flags,
            "min_device_bytes": binding.min_device_bytes,
            "min_host_bytes": binding.min_host_bytes,
            "required_hardware_features": binding.required_hardware_features,
        },
        "route_request": {
            "model_id": request.model_id,
            "architecture_id": request.architecture_id,
            "backend_id": request.backend_id,
            "qtype": request.qtype,
            "required_phase_path_ids": request.required_phase_path_ids,
            "required_capability_flags": request.required_capability_flags,
            "allow_unpromoted": request.allow_unpromoted,
        },
        "hardware": {
            "backend_id": hardware.backend_id,
            "device_identity_sha256": hex_digest(&hardware.device_identity_sha256),
            "available_device_bytes": hardware.available_device_bytes,
            "available_host_bytes": hardware.available_host_bytes,
            "feature_ids": hardware.feature_ids,
        },
        "session": {
            "request_id": "bonsai-generic-host-canary",
            "model_id": MODEL_ID,
            "backend_id": "cuda",
            "phase_a_epoch": 1,
            "module_policy_flags": 0,
            "runtime_payload_sha256": hex_digest(&payload_sha256),
            "sealed_phase_a_contract_sha256": hex_digest(&Sha256::digest(&phase_a).into()),
        },
        "execution": {
            "requested_steps": 8,
            "maximum_steps": 8,
            "topk_trace_width": 2,
            "execution_flags": execution_flags,
            "work_unit_contract_sha256": hex_digest(&Sha256::digest(&work_contract).into()),
        }
    }))
    .unwrap();
    let prompt = [
        248_045u32, 846, 198, 814, 20_139, 303, 799, 13_901, 3_069, 4_581, 5_721, 47_364, 12_482,
        303, 449, 5_944, 14_921, 2_136, 8_057, 15_135, 248_046, 198, 248_045, 74_455, 198, 248_068,
        271, 248_069, 271,
    ];
    let expected = [56_009u32, 5_721, 47_364, 369, 8_751, 303, 449, 5_944];
    let output =
        execute_candidate_packet(&packet, &payload, &phase_a, &work_contract, &prompt, &[0])
            .unwrap();
    assert_eq!(output.runtime_path_receipt["path_id"], binding.path_id);
    assert_eq!(output.runtime_path_receipt["readiness"], "canary");
    let execution = output.execution;
    assert_eq!(execution.result.output_token_ids, expected);
    let receipt: serde_json::Value = serde_json::from_slice(&execution.result.receipt).unwrap();
    assert_eq!(receipt["owner"], "lokai_model_qwen36_module");
    assert_eq!(receipt["native_token_loop"], true);
    assert_eq!(receipt["monolith_callback"], false);
    assert_eq!(receipt["torch_used"], false);
    assert_eq!(receipt["topk_trace"]["captured"], true);
    let topk_trace = execution
        .result
        .traces
        .iter()
        .find(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TOPK)
        .expect("loader copied top-k trace before module release");
    assert_eq!(topk_trace.record_count, expected.len() as u64);
    assert_eq!(&topk_trace.payload[..8], b"LKTOPK1\0");
    assert_eq!(
        u32::from_le_bytes(topk_trace.payload[68..72].try_into().unwrap()),
        expected[0]
    );
    assert_eq!(
        u32::from_le_bytes(topk_trace.payload[292..296].try_into().unwrap()),
        expected[7]
    );
    assert_eq!(
        topk_trace.payload_sha256,
        <[u8; 32]>::from(Sha256::digest(&topk_trace.payload))
    );
    let tensor_touch_trace = execution
        .result
        .traces
        .iter()
        .find(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH)
        .expect("loader copied tensor-touch trace before module release");
    let tensor_record_count = receipt["tensor_touch_trace"]["record_count"]
        .as_u64()
        .expect("tensor-touch record count");
    assert_eq!(tensor_touch_trace.record_count, tensor_record_count);
    assert_eq!(&tensor_touch_trace.payload[..8], b"LKTENS1\0");
    assert_eq!(
        u32::from_le_bytes(tensor_touch_trace.payload[12..16].try_into().unwrap()),
        80
    );
    assert_eq!(
        u64::from_le_bytes(tensor_touch_trace.payload[16..24].try_into().unwrap()),
        tensor_record_count
    );
    assert_eq!(
        tensor_touch_trace.payload.len(),
        64 + tensor_record_count as usize * 80
    );
    let body_executions = receipt["tensor_touch_trace"]["native_counters"]["body_executions"]
        .as_u64()
        .expect("native body execution count");
    assert_eq!(
        u64::from_le_bytes(tensor_touch_trace.payload[88..96].try_into().unwrap()),
        body_executions + 1
    );
    assert_eq!(
        tensor_touch_trace.payload_sha256,
        <[u8; 32]>::from(Sha256::digest(&tensor_touch_trace.payload))
    );
    assert_eq!(execution.result.traces.len(), 2);
    assert_eq!(receipt["production_admission"], false);

    let mut persistent = open_governed_runtime_candidate_session(
        &binding,
        &request,
        &hardware,
        &artifact,
        SessionAdmission {
            request_id: "bonsai-generic-host-persistent-canary".into(),
            model_id: MODEL_ID.into(),
            backend_id: "cuda".into(),
            runtime_payload_handle: payload.clone(),
            sealed_phase_a_contract: phase_a.clone(),
            sealed_phase_a_contract_sha256: Sha256::digest(&phase_a).into(),
            phase_a_epoch: 1,
            module_policy_flags: 0,
            module_capability_flags: 0,
        },
    )
    .unwrap();
    let persistent_admission = ExecutionAdmission {
        requested_steps: 8,
        maximum_steps: 8,
        topk_trace_width: 2,
        execution_flags,
        work_unit_contract: work_contract.clone(),
        work_unit_contract_sha256: Sha256::digest(&work_contract).into(),
    };
    let persistent_first = persistent
        .execute(persistent_admission.clone(), &prompt, &[0])
        .unwrap();
    assert_eq!(persistent_first.result.output_token_ids, expected);

    let mut peer = open_governed_runtime_candidate_session(
        &binding,
        &request,
        &hardware,
        &artifact,
        SessionAdmission {
            request_id: "bonsai-generic-host-peer-canary".into(),
            model_id: MODEL_ID.into(),
            backend_id: "cuda".into(),
            runtime_payload_handle: payload.clone(),
            sealed_phase_a_contract: phase_a.clone(),
            sealed_phase_a_contract_sha256: Sha256::digest(&phase_a).into(),
            phase_a_epoch: 2,
            module_policy_flags: 0,
            module_capability_flags: 0,
        },
    )
    .unwrap();
    let peer_execution = peer
        .execute(persistent_admission.clone(), &prompt, &[0])
        .unwrap();
    assert_eq!(peer_execution.result.output_token_ids, expected);

    let append_delta = [198u32, 248_045, 846, 198];
    let persistent_second = persistent
        .execute(persistent_admission, &append_delta, &[0])
        .unwrap();
    let persistent_second_receipt: serde_json::Value =
        serde_json::from_slice(&persistent_second.result.receipt).unwrap();
    assert_eq!(persistent_second_receipt["continuation_append"], true);
    assert_eq!(persistent_second_receipt["pending_token_injected"], true);
    assert_eq!(persistent_second_receipt["session_execution_ordinal"], 2);
    assert_eq!(persistent_second_receipt["cache_rows_before"], 36);
    assert_eq!(
        persistent_second_receipt["input_token_count"],
        append_delta.len()
    );
    assert_eq!(
        persistent_second_receipt["effective_input_token_count"],
        append_delta.len() + 1
    );
    let persistent_second_tokens = persistent_second.result.output_token_ids.clone();
    let persistent_first_module_elapsed_ns = persistent_first.result.module_elapsed_ns;
    let persistent_second_module_elapsed_ns = persistent_second.result.module_elapsed_ns;
    let peer_module_elapsed_ns = peer_execution.result.module_elapsed_ns;
    drop(peer);
    drop(persistent);

    let mut recompute_prompt = prompt.to_vec();
    recompute_prompt.extend_from_slice(&expected);
    recompute_prompt.extend_from_slice(&append_delta);
    let recompute = execute_candidate_packet(
        &packet,
        &payload,
        &phase_a,
        &work_contract,
        &recompute_prompt,
        &[0],
    )
    .unwrap();
    assert_eq!(
        persistent_second_tokens,
        recompute.execution.result.output_token_ids
    );

    if let Ok(receipt_out) = std::env::var("LOKAI_TEST_RECEIPT_OUT") {
        let receipt_out = PathBuf::from(receipt_out);
        if let Some(parent) = receipt_out.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let proof = json!({
            "schema_version": "lokai.qwen35_bonsai.modular_trace_proof.v1",
            "runtime_path_id": "qwen3_5_hybrid.q1.cuda",
            "module_id": MODULE_ID,
            "module_artifact_sha256": hex_digest(&artifact_sha256),
            "module_build_sha256": &inspection.module_build_sha256,
            "output_token_ids": &execution.result.output_token_ids,
            "generated_token_ids_sha256": hex_digest(&execution.result.generated_token_ids_sha256),
            "receipt_sha256": hex_digest(&execution.result.receipt_sha256),
            "module_elapsed_ns": execution.result.module_elapsed_ns,
            "persistent_append": {
                "append_delta_token_ids": append_delta,
                "first_module_elapsed_ns": persistent_first_module_elapsed_ns,
                "second_module_elapsed_ns": persistent_second_module_elapsed_ns,
                "second_output_token_ids": persistent_second_tokens,
                "full_recompute_output_token_ids": recompute.execution.result.output_token_ids,
                "exact_full_recompute_match": true,
                "second_receipt": persistent_second_receipt,
            },
            "same_process_peer_session": {
                "opened_while_primary_was_live": true,
                "executed_between_primary_turns": true,
                "output_token_ids": peer_execution.result.output_token_ids,
                "expected_token_ids": expected,
                "exact_token_match": true,
                "module_elapsed_ns": peer_module_elapsed_ns,
            },
            "traces": [
                {
                    "kind": "topk",
                    "record_count": topk_trace.record_count,
                    "byte_count": topk_trace.payload.len(),
                    "sha256": hex_digest(&topk_trace.payload_sha256),
                },
                {
                    "kind": "tensor_touch",
                    "record_count": tensor_touch_trace.record_count,
                    "byte_count": tensor_touch_trace.payload.len(),
                    "sha256": hex_digest(&tensor_touch_trace.payload_sha256),
                },
            ],
            "compatibility_engine_loaded": false,
            "monolith_callback": false,
            "torch_used": false,
            "production_admission": false,
        });
        fs::write(receipt_out, serde_json::to_vec_pretty(&proof).unwrap()).unwrap();
    }
}
