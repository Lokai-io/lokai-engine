use lokai_runtime_abi::{
    LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS, LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
    LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE, LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN,
    LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
};
use lokai_runtime_host::{
    admit_candidate_packet_route, inspect_runtime_module_artifact, open_candidate_packet_session,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MODEL_ID: &str = "prism_bonsai_27b_q1_0_g128";
const MODULE_ID: &str = "lokai.model.qwen35_bonsai.cpu";
const BACKEND_ID: &str = "cpu";
const RUNTIME_PATH_ID: &str = "qwen3_5_hybrid.q1.cpu.spine";
const PHASE_PATH_ID: &str = "phase.qwen35.bonsai.cpu.native_session";
const POLICY_ID: &str = "policy.qwen35.bonsai.cpu.candidate";
const FROZEN_PROMPT: &[u32] = &[
    248_045, 846, 198, 7_734, 6_681, 7_810, 40_657, 4_105, 883, 14_294, 2_136, 3_061, 13, 3_054,
    524, 2_842, 3_988, 13, 248_046, 198, 248_045, 74_455, 198, 248_068, 271, 248_069, 271,
];
const EXPECTED_FROZEN_TOKENS: &[u32] = &[265, 48_641, 2_136, 3_061, 248_046];

fn main() -> Result<(), String> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if arguments.len() != 4 {
        return Err(
            "usage: q1_cpu_candidate <module> <sha256> <sealed-runtime-payload> <output>".into(),
        );
    }
    let module_path = absolute(&PathBuf::from(&arguments[0]))?;
    let expected_module_sha256 = arguments[1].trim().to_ascii_lowercase();
    let source_payload_path = absolute(&PathBuf::from(&arguments[2]))?;
    let output_path = PathBuf::from(&arguments[3]);

    let inspection =
        inspect_runtime_module_artifact(&module_path).map_err(|error| error.to_string())?;
    if inspection.artifact_sha256 != expected_module_sha256
        || inspection.module_id != MODULE_ID
        || inspection.claims_full_glass_box_capabilities
        || inspection.external_opaque_executor
        || !inspection.live_repair_claimed
        || !inspection.cancellation_supported
    {
        return Err("CPU candidate module inspection contract mismatch".into());
    }

    let source_payload = fs::read(&source_payload_path).map_err(|error| error.to_string())?;
    let runtime_payload = cpu_runtime_payload(&source_payload, &expected_module_sha256)?;
    let runtime_payload_sha256 = sha256_bytes(&runtime_payload);
    let hardware_features = cpu_feature_ids();
    let device_identity_sha256 = cpu_identity_sha256(&hardware_features);
    let available_host_bytes = available_host_bytes();
    let implemented_capability_flags =
        inspection.module_kind_flags & LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
    let first_work = fixed_work_contract("cpu_q1_host_session", "start", 1, true, 5);
    let execution_flags = LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
        | LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
        | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN;

    let mut packet = json!({
        "schema_version": "lokai.runtime_candidate_execution.v1",
        "artifact_path": module_path,
        "route_binding": {
            "enabled": true,
            "path_id": RUNTIME_PATH_ID,
            "module_id": MODULE_ID,
            "readiness": "qualified",
            "model_ids": [MODEL_ID],
            "architecture_ids": ["qwen3_5_hybrid"],
            "backend_ids": [BACKEND_ID],
            "qtypes": ["q1_0"],
            "phase_path_ids": [PHASE_PATH_ID],
            "policy_ids": [POLICY_ID],
            "artifact_sha256": inspection.artifact_sha256,
            "module_build_sha256": inspection.module_build_sha256,
            "implemented_capability_flags": implemented_capability_flags,
            "required_capability_flags": implemented_capability_flags,
            "min_device_bytes": 0,
            "min_host_bytes": 1,
            "required_hardware_features": [],
        },
        "route_request": {
            "model_id": MODEL_ID,
            "architecture_id": "qwen3_5_hybrid",
            "backend_id": BACKEND_ID,
            "qtype": "q1_0",
            "required_phase_path_ids": [PHASE_PATH_ID],
            "required_capability_flags": implemented_capability_flags,
            "allow_unpromoted": true,
        },
        "hardware": {
            "backend_id": BACKEND_ID,
            "device_identity_sha256": device_identity_sha256,
            "available_device_bytes": 0,
            "available_host_bytes": available_host_bytes,
            "feature_ids": hardware_features,
        },
        "session": {
            "request_id": "q1-cpu-runtime-host-canary",
            "model_id": MODEL_ID,
            "backend_id": BACKEND_ID,
            "phase_a_epoch": 1,
            "module_policy_flags": 0,
            "runtime_payload_sha256": runtime_payload_sha256,
            "sealed_phase_a_contract_sha256": "00".repeat(32),
        },
        "execution": {
            "requested_steps": 5,
            "maximum_steps": 5,
            "topk_trace_width": 256,
            "execution_flags": execution_flags,
            "work_unit_contract_sha256": sha256_bytes(&first_work),
        },
    });
    let route =
        admit_candidate_packet_route(&canonical(&packet)).map_err(|error| error.to_string())?;
    let phase_a = canonical(&json!({
        "schema_version": "lokai.phase_a.runtime_module_binding.v1",
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": route["path_id"],
        "runtime_payload_sha256": runtime_payload_sha256,
        "route_binding_sha256": route["route_binding_sha256"],
        "hardware_snapshot_sha256": route["hardware_snapshot_sha256"],
        "runtime_path_admission_sha256": route["admission_sha256"],
    }));
    packet["session"]["sealed_phase_a_contract_sha256"] = Value::String(sha256_bytes(&phase_a));
    let packet_bytes = canonical(&packet);

    let mut session = open_candidate_packet_session(&packet_bytes, &runtime_payload, &phase_a)
        .map_err(|error| error.to_string())?;
    let first_started = Instant::now();
    let first = session
        .execute_work(5, 5, 256, execution_flags, &first_work, FROZEN_PROMPT, &[0])
        .map_err(|error| error.to_string())?;
    let first_wall_ms = first_started.elapsed().as_secs_f64() * 1_000.0;
    if first.result.output_token_ids != EXPECTED_FROZEN_TOKENS {
        return Err(format!(
            "host frozen token mismatch: {:?}!={:?}",
            first.result.output_token_ids, EXPECTED_FROZEN_TOKENS
        ));
    }
    let first_receipt: Value =
        serde_json::from_slice(&first.result.receipt).map_err(|error| error.to_string())?;

    let append_work = fixed_work_contract("cpu_q1_host_session", "append", 2, false, 2);
    let append_started = Instant::now();
    let append = session
        .execute_work(2, 2, 2, execution_flags, &append_work, &[198], &[0])
        .map_err(|error| error.to_string())?;
    let append_wall_ms = append_started.elapsed().as_secs_f64() * 1_000.0;
    let append_receipt: Value =
        serde_json::from_slice(&append.result.receipt).map_err(|error| error.to_string())?;
    drop(session);

    let mut adaptive_session =
        open_candidate_packet_session(&packet_bytes, &runtime_payload, &phase_a)
            .map_err(|error| error.to_string())?;
    let adaptive_work = adaptive_stop_contract(265, 5);
    let adaptive_started = Instant::now();
    let adaptive = adaptive_session
        .execute_work(
            1,
            5,
            2,
            execution_flags | LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS,
            &adaptive_work,
            FROZEN_PROMPT,
            &[0],
        )
        .map_err(|error| error.to_string())?;
    let adaptive_wall_ms = adaptive_started.elapsed().as_secs_f64() * 1_000.0;
    let adaptive_receipt: Value =
        serde_json::from_slice(&adaptive.result.receipt).map_err(|error| error.to_string())?;
    if adaptive.result.output_token_ids != [265]
        || adaptive_receipt["warden"]["terminated_by"] != "accepted_stop_token"
    {
        return Err("host adaptive Warden proof failed".into());
    }

    let result = json!({
        "schema_version": "lokai.qwen35.cpu_runtime_host_candidate.v1",
        "status": "passed",
        "module": {
            "artifact_path": inspection.artifact_path,
            "artifact_sha256": inspection.artifact_sha256,
            "module_id": inspection.module_id,
            "module_build_sha256": inspection.module_build_sha256,
            "module_kind_flags": inspection.module_kind_flags,
        },
        "hardware": packet["hardware"],
        "route": route,
        "frozen_prompt": {
            "wall_ms": first_wall_ms,
            "output_token_ids": first.result.output_token_ids,
            "expected_token_ids": EXPECTED_FROZEN_TOKENS,
            "exact_token_parity": true,
            "module_elapsed_ns": first.result.module_elapsed_ns,
            "receipt_sha256": hex_digest(&first.result.receipt_sha256),
            "receipt": first_receipt,
        },
        "warm_append": {
            "wall_ms": append_wall_ms,
            "output_token_ids": append.result.output_token_ids,
            "module_elapsed_ns": append.result.module_elapsed_ns,
            "receipt_sha256": hex_digest(&append.result.receipt_sha256),
            "receipt": append_receipt,
        },
        "adaptive_warden": {
            "wall_ms": adaptive_wall_ms,
            "maximum_steps": 5,
            "actual_steps": adaptive.result.output_token_ids.len(),
            "output_token_ids": adaptive.result.output_token_ids,
            "terminated_by": adaptive_receipt["warden"]["terminated_by"],
            "receipt": adaptive_receipt,
        },
        "assurance": {
            "generic_runtime_host": true,
            "persistent_cross_request_state": true,
            "hardware_snapshot_hash_bound": true,
            "phase_a_route_hash_bound": true,
            "compatibility_engine_loaded": false,
            "monolith_callback": false,
            "production_admission": false,
        },
    });
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(&output_path, serde_json::to_vec_pretty(&result).unwrap())
        .map_err(|error| error.to_string())?;
    println!("status=passed");
    println!("receipt={}", output_path.display());
    println!("frozen_wall_ms={first_wall_ms:.3}");
    println!("warm_append_wall_ms={append_wall_ms:.3}");
    println!("adaptive_wall_ms={adaptive_wall_ms:.3}");
    Ok(())
}

fn fixed_work_contract(
    session_id: &str,
    mode: &str,
    iteration: u64,
    reset: bool,
    steps: u32,
) -> Vec<u8> {
    canonical(&json!({
        "schema_version": "lokai.qwen35.cpu_model_canary_work.v1",
        "harness_session": {
            "schema_version": "lokai.qwen35_hybrid_session.v1",
            "enabled": true,
            "session_id": session_id,
            "iteration": iteration,
            "mode": mode,
            "reset": reset,
        },
        "adaptive_completion": {
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": false,
            "min_decode_steps": 1,
            "initial_decode_steps": steps,
            "continuation_enabled": false,
            "stop_token_ids": [],
        },
    }))
}

fn adaptive_stop_contract(stop_token_id: u32, maximum_steps: u32) -> Vec<u8> {
    canonical(&json!({
        "schema_version": "lokai.qwen35.cpu_model_canary_work.v1",
        "harness_session": {
            "schema_version": "lokai.qwen35_hybrid_session.v1",
            "enabled": true,
            "session_id": "cpu_q1_host_adaptive_session",
            "iteration": 1,
            "mode": "start",
            "reset": true,
        },
        "adaptive_completion": {
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": true,
            "min_decode_steps": 1,
            "initial_decode_steps": 1,
            "continuation_enabled": true,
            "stop_token_ids": [stop_token_id],
            "max_decode_steps": maximum_steps,
        },
    }))
}

fn cpu_runtime_payload(source: &[u8], module_sha256: &str) -> Result<Vec<u8>, String> {
    let mut payload: Value = serde_json::from_slice(source).map_err(|error| error.to_string())?;
    let object = payload
        .as_object_mut()
        .ok_or_else(|| "runtime payload must be an object".to_string())?;
    object.insert("backend_id".into(), Value::String(BACKEND_ID.into()));
    object.insert(
        "kernel_module_sha256".into(),
        Value::String(module_sha256.into()),
    );
    if object.contains_key("runtime_path_id") {
        object.insert(
            "runtime_path_id".into(),
            Value::String(RUNTIME_PATH_ID.into()),
        );
    }
    Ok(canonical(&payload))
}

fn cpu_feature_ids() -> Vec<String> {
    let mut features = vec![format!("cpu.arch.{}", env::consts::ARCH)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            features.push("cpu.avx2".into());
        }
        if std::is_x86_feature_detected!("avx512f") {
            features.push("cpu.avx512f".into());
        }
    }
    features.sort();
    features
}

fn cpu_identity_sha256(features: &[String]) -> String {
    let cpuinfo = fs::read("/proc/cpuinfo").unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(b"lokai.cpu_hardware_identity.v1");
    hasher.update(env::consts::ARCH.as_bytes());
    for feature in features {
        hasher.update((feature.len() as u64).to_le_bytes());
        hasher.update(feature.as_bytes());
    }
    hasher.update(Sha256::digest(cpuinfo));
    hex_digest(&hasher.finalize().into())
}

fn available_host_bytes() -> u64 {
    let Ok(meminfo) = fs::read_to_string("/proc/meminfo") else {
        return 1;
    };
    meminfo
        .lines()
        .find_map(|line| {
            let rest = line.strip_prefix("MemAvailable:")?;
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            kib.checked_mul(1024)
        })
        .unwrap_or(1)
}

fn absolute(path: &Path) -> Result<PathBuf, String> {
    path.canonicalize().map_err(|error| error.to_string())
}

fn canonical(value: &Value) -> Vec<u8> {
    serde_json::to_vec(value).expect("JSON values are serializable")
}

fn sha256_bytes(value: &[u8]) -> String {
    hex_digest(&Sha256::digest(value).into())
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}
