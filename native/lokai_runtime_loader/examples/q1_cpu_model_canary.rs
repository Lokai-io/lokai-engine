use lokai_runtime_abi::{
    LokaiAbiHeaderV1, LokaiBytesV1, LokaiExecuteRequestV1, LokaiSessionCancelV1,
    LokaiSessionOpenV1, LokaiTokenRowsV1, LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS,
    LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256, LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE,
    LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE, LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN,
    LOKAI_EXECUTION_TRACE_KIND_TOPK,
};
use lokai_runtime_loader::load_runtime_module;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MODEL_ID: &str = "prism_bonsai_27b_q1_0_g128";
const BACKEND_ID: &str = "cpu";
const FROZEN_PROMPT: &[u32] = &[
    248_045, 846, 198, 7_734, 6_681, 7_810, 40_657, 4_105, 883, 14_294, 2_136, 3_061, 13, 3_054,
    524, 2_842, 3_988, 13, 248_046, 198, 248_045, 74_455, 198, 248_068, 271, 248_069, 271,
];
const EXPECTED_FROZEN_TOKENS: &[u32] = &[265, 48_641, 2_136, 3_061, 248_046];

fn main() -> Result<(), String> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if arguments.len() != 4 {
        return Err(
            "usage: q1_cpu_model_canary <module> <sha256> <sealed-runtime-payload> <output-dir>"
                .into(),
        );
    }
    let module_path = PathBuf::from(&arguments[0]);
    let module_sha256 = arguments[1].trim().to_ascii_lowercase();
    let source_payload_path = PathBuf::from(&arguments[2]);
    let output_dir = PathBuf::from(&arguments[3]);
    fs::create_dir_all(&output_dir).map_err(|error| error.to_string())?;

    let source_payload = fs::read(&source_payload_path).map_err(|error| error.to_string())?;
    let runtime_payload = cpu_runtime_payload(&source_payload, &module_sha256)?;
    let runtime_payload_sha256: [u8; 32] = Sha256::digest(&runtime_payload).into();
    let route_binding_sha256 = bound_authority_sha256(
        b"route_binding",
        &[
            MODEL_ID.as_bytes(),
            BACKEND_ID.as_bytes(),
            b"qwen3_5_hybrid.q1.cpu.spine",
            module_sha256.as_bytes(),
        ],
    );
    let hardware_snapshot_sha256 = bound_authority_sha256(
        b"hardware_snapshot",
        &[
            std::env::consts::OS.as_bytes(),
            std::env::consts::ARCH.as_bytes(),
        ],
    );
    let runtime_path_admission_sha256 = bound_authority_sha256(
        b"runtime_path_admission",
        &[
            &runtime_payload_sha256,
            &route_binding_sha256,
            &hardware_snapshot_sha256,
        ],
    );
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": "lokai.phase_a.runtime_module_binding.v1",
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": "qwen3_5_hybrid.q1.cpu.spine",
        "runtime_payload_sha256": hex_digest(&runtime_payload_sha256),
        "route_binding_sha256": hex_digest(&route_binding_sha256),
        "hardware_snapshot_sha256": hex_digest(&hardware_snapshot_sha256),
        "runtime_path_admission_sha256": hex_digest(&runtime_path_admission_sha256),
    }))
    .map_err(|error| error.to_string())?;
    let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
    let request_id = b"q1-cpu-model-canary";
    let model_id = MODEL_ID.as_bytes();
    let backend_id = BACKEND_ID.as_bytes();
    let open_request = LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: bytes(request_id),
        model_id: bytes(model_id),
        backend_id: bytes(backend_id),
        runtime_payload_handle: bytes(&runtime_payload),
        sealed_phase_a_contract: bytes(&phase_a),
        sealed_phase_a_contract_sha256: phase_a_sha256,
        phase_a_epoch: 1,
        module_policy_flags: 0,
        reserved: [0; 8],
    };

    let module =
        load_runtime_module(&module_path, &module_sha256).map_err(|error| error.to_string())?;
    let inspection = module.inspection().clone();
    if inspection.module_id != "lokai.model.qwen35_bonsai.cpu"
        || inspection.claims_full_glass_box_capabilities
        || inspection.external_opaque_executor
        || !inspection.live_repair_claimed
        || !inspection.cancellation_supported
    {
        return Err("CPU module inspection contract mismatch".into());
    }
    let mut session = module
        .create_session(&open_request)
        .map_err(|error| error.to_string())?;

    let first_contract = fixed_work_contract(
        "cpu_q1_model_canary_session",
        "start",
        1,
        true,
        5,
        phase_a_work_authority(
            "q1-cpu-model-canary:first",
            1,
            &runtime_payload_sha256,
            &route_binding_sha256,
            &hardware_snapshot_sha256,
            &runtime_path_admission_sha256,
        ),
    );
    let first_started = Instant::now();
    let first = execute(&mut session, FROZEN_PROMPT, 5, 5, 256, &first_contract, 0)?;
    let first_wall_ms = first_started.elapsed().as_secs_f64() * 1_000.0;
    if first.output_token_ids != EXPECTED_FROZEN_TOKENS {
        return Err(format!(
            "frozen token mismatch: {:?}!={:?}",
            first.output_token_ids, EXPECTED_FROZEN_TOKENS
        ));
    }
    let first_topk = first
        .traces
        .iter()
        .find(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TOPK)
        .ok_or_else(|| "frozen top-k trace missing".to_string())?;
    let first_topk_path = output_dir.join("frozen_prompt.topk.bin");
    fs::write(&first_topk_path, &first_topk.payload).map_err(|error| error.to_string())?;
    let first_receipt: Value =
        serde_json::from_slice(&first.receipt).map_err(|error| error.to_string())?;

    let append_contract = fixed_work_contract(
        "cpu_q1_model_canary_session",
        "append",
        2,
        false,
        2,
        phase_a_work_authority(
            "q1-cpu-model-canary:append",
            2,
            &runtime_payload_sha256,
            &route_binding_sha256,
            &hardware_snapshot_sha256,
            &runtime_path_admission_sha256,
        ),
    );
    let append_started = Instant::now();
    let append = execute(&mut session, &[198], 2, 2, 2, &append_contract, 0)?;
    let append_wall_ms = append_started.elapsed().as_secs_f64() * 1_000.0;
    let append_topk = append
        .traces
        .iter()
        .find(|trace| trace.trace_kind == LOKAI_EXECUTION_TRACE_KIND_TOPK)
        .ok_or_else(|| "append top-k trace missing".to_string())?;
    let append_topk_path = output_dir.join("warm_append.topk.bin");
    fs::write(&append_topk_path, &append_topk.payload).map_err(|error| error.to_string())?;
    let append_receipt: Value =
        serde_json::from_slice(&append.receipt).map_err(|error| error.to_string())?;
    drop(session);

    let mut adaptive_session = module
        .create_session(&open_request)
        .map_err(|error| error.to_string())?;
    let adaptive_contract = adaptive_stop_contract(
        265,
        5,
        phase_a_work_authority(
            "q1-cpu-model-canary:adaptive",
            1,
            &runtime_payload_sha256,
            &route_binding_sha256,
            &hardware_snapshot_sha256,
            &runtime_path_admission_sha256,
        ),
    );
    let adaptive_started = Instant::now();
    let adaptive = execute(
        &mut adaptive_session,
        FROZEN_PROMPT,
        1,
        5,
        2,
        &adaptive_contract,
        LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS,
    )?;
    let adaptive_wall_ms = adaptive_started.elapsed().as_secs_f64() * 1_000.0;
    if adaptive.output_token_ids != [265] {
        return Err(format!(
            "adaptive stop did not accept the first admitted stop token: {:?}",
            adaptive.output_token_ids
        ));
    }
    let adaptive_receipt: Value =
        serde_json::from_slice(&adaptive.receipt).map_err(|error| error.to_string())?;
    if adaptive_receipt["warden"]["terminated_by"] != "accepted_stop_token" {
        return Err("adaptive Warden did not report accepted_stop_token".into());
    }
    drop(adaptive_session);

    let mut tensor_touch_session = module
        .create_session(&open_request)
        .map_err(|error| error.to_string())?;
    let tensor_touch_contract = fixed_work_contract(
        "cpu_q1_tensor_touch_refusal",
        "start",
        1,
        true,
        1,
        phase_a_work_authority(
            "q1-cpu-model-canary:tensor-touch-refusal",
            1,
            &runtime_payload_sha256,
            &route_binding_sha256,
            &hardware_snapshot_sha256,
            &runtime_path_admission_sha256,
        ),
    );
    let tensor_touch_error = execute(
        &mut tensor_touch_session,
        FROZEN_PROMPT,
        1,
        1,
        2,
        &tensor_touch_contract,
        LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE,
    )
    .expect_err("unimplemented tensor-touch capture must fail closed")
    .to_string();
    if !tensor_touch_error.contains("authority_rejected") {
        return Err(format!(
            "tensor-touch refusal used the wrong status: {tensor_touch_error}"
        ));
    }
    drop(tensor_touch_session);

    let mut cancelled_session = module
        .create_session(&open_request)
        .map_err(|error| error.to_string())?;
    let cancellation_reason = b"controlled-canary-cancellation";
    cancelled_session
        .cancel(&LokaiSessionCancelV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionCancelV1>(),
            reason: bytes(cancellation_reason),
            cancellation_epoch: 1,
            flags: 0,
            reserved: [0; 4],
        })
        .map_err(|error| error.to_string())?;
    let cancellation_contract = fixed_work_contract(
        "cpu_q1_cancelled_session",
        "start",
        1,
        true,
        1,
        phase_a_work_authority(
            "q1-cpu-model-canary:cancelled",
            1,
            &runtime_payload_sha256,
            &route_binding_sha256,
            &hardware_snapshot_sha256,
            &runtime_path_admission_sha256,
        ),
    );
    let cancellation_error = execute(
        &mut cancelled_session,
        FROZEN_PROMPT,
        1,
        1,
        2,
        &cancellation_contract,
        0,
    )
    .expect_err("sticky cancellation must reject execution")
    .to_string();
    if !cancellation_error.contains("cancelled") {
        return Err(format!(
            "sticky cancellation used the wrong status: {cancellation_error}"
        ));
    }

    let runtime_payload_path = output_dir.join("cpu_runtime_payload.json");
    fs::write(&runtime_payload_path, &runtime_payload).map_err(|error| error.to_string())?;
    let phase_a_path = output_dir.join("sealed_phase_a_contract.json");
    fs::write(&phase_a_path, &phase_a).map_err(|error| error.to_string())?;
    let receipt_path = output_dir.join("q1_cpu_model_canary.json");
    let result = json!({
        "schema_version": "lokai.qwen35.cpu_model_module_canary.v1",
        "status": "passed",
        "artifact": {
            "path": canonical_or_original(&module_path),
            "sha256": inspection.artifact_sha256,
            "module_id": inspection.module_id,
            "module_build_sha256": inspection.module_build_sha256,
            "module_kind_flags": inspection.module_kind_flags,
            "claims_full_glass_box_capabilities": inspection.claims_full_glass_box_capabilities,
            "live_repair_claimed": inspection.live_repair_claimed,
            "cancellation_supported": inspection.cancellation_supported,
            "manifest": String::from_utf8_lossy(&inspection.manifest),
        },
        "activation": {
            "source_payload_path": canonical_or_original(&source_payload_path),
            "cpu_runtime_payload_path": canonical_or_original(&runtime_payload_path),
            "runtime_payload_sha256": hex_digest(&runtime_payload_sha256),
            "sealed_phase_a_path": canonical_or_original(&phase_a_path),
            "sealed_phase_a_sha256": hex_digest(&phase_a_sha256),
        },
        "frozen_prompt": {
            "prompt_token_ids": FROZEN_PROMPT,
            "generated_token_ids": first.output_token_ids,
            "expected_token_ids": EXPECTED_FROZEN_TOKENS,
            "exact_token_parity": true,
            "wall_ms": first_wall_ms,
            "module_elapsed_ns": first.module_elapsed_ns,
            "generated_token_ids_sha256": hex_digest(&first.generated_token_ids_sha256),
            "receipt_sha256": hex_digest(&first.receipt_sha256),
            "topk_trace_path": canonical_or_original(&first_topk_path),
            "topk_trace_sha256": hex_digest(&first_topk.payload_sha256),
            "topk_record_count": first_topk.record_count,
            "receipt": first_receipt,
        },
        "warm_append": {
            "input_token_ids": [198],
            "generated_token_ids": append.output_token_ids,
            "wall_ms": append_wall_ms,
            "module_elapsed_ns": append.module_elapsed_ns,
            "generated_token_ids_sha256": hex_digest(&append.generated_token_ids_sha256),
            "receipt_sha256": hex_digest(&append.receipt_sha256),
            "topk_trace_path": canonical_or_original(&append_topk_path),
            "topk_trace_sha256": hex_digest(&append_topk.payload_sha256),
            "topk_record_count": append_topk.record_count,
            "receipt": append_receipt,
        },
        "adaptive_warden": {
            "maximum_steps": 5,
            "actual_steps": adaptive.output_token_ids.len(),
            "generated_token_ids": adaptive.output_token_ids,
            "wall_ms": adaptive_wall_ms,
            "module_elapsed_ns": adaptive.module_elapsed_ns,
            "terminated_by": adaptive_receipt["warden"]["terminated_by"],
            "completion_accepted": adaptive_receipt["warden"]["completion_accepted"],
            "receipt": adaptive_receipt,
        },
        "fail_closed_controls": {
            "tensor_touch_requested_and_rejected": true,
            "tensor_touch_error": tensor_touch_error,
            "sticky_cancellation_requested_and_observed": true,
            "cancellation_error": cancellation_error,
        },
        "assurance": {
            "loader_verified_artifact_hash": true,
            "loader_verified_output_hashes": true,
            "loader_verified_receipt_hashes": true,
            "loader_verified_trace_hashes": true,
            "persistent_cross_request_state": true,
            "monolith_callback": false,
            "tensor_touch_claimed": false,
            "production_admission": false,
        },
    });
    fs::write(
        &receipt_path,
        serde_json::to_vec_pretty(&result).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!("status=passed");
    println!("receipt={}", receipt_path.display());
    println!("frozen_wall_ms={first_wall_ms:.3}");
    println!("warm_append_wall_ms={append_wall_ms:.3}");
    println!("adaptive_stop_wall_ms={adaptive_wall_ms:.3}");
    println!("frozen_tokens={:?}", EXPECTED_FROZEN_TOKENS);
    Ok(())
}

fn execute(
    session: &mut lokai_runtime_loader::RuntimeSession<'_>,
    token_ids: &[u32],
    requested_steps: u32,
    maximum_steps: u32,
    topk_width: u32,
    work_contract: &[u8],
    extra_flags: u64,
) -> Result<lokai_runtime_loader::OwnedExecutionResult, String> {
    let row_offsets = [0u64];
    let work_sha256: [u8; 32] = Sha256::digest(work_contract).into();
    let request = LokaiExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
        input: LokaiTokenRowsV1 {
            token_ids: token_ids.as_ptr(),
            token_count: token_ids.len() as u64,
            row_offsets: row_offsets.as_ptr(),
            row_count: 1,
            reserved: 0,
        },
        requested_steps,
        maximum_steps,
        topk_trace_width: topk_width,
        reserved_u32: 0,
        execution_flags: LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
            | LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
            | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN
            | extra_flags,
        work_unit_contract: bytes(work_contract),
        work_unit_contract_sha256: work_sha256,
        reserved: [0; 8],
    };
    session.execute(&request).map_err(|error| error.to_string())
}

fn fixed_work_contract(
    session_id: &str,
    mode: &str,
    iteration: u64,
    reset: bool,
    steps: u32,
    phase_a_work_authority: Value,
) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "schema_version": "lokai.qwen35.cpu_model_canary_work.v1",
        "phase_a_work_authority": phase_a_work_authority,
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
    .expect("static work contract")
}

fn adaptive_stop_contract(
    stop_token_id: u32,
    maximum_steps: u32,
    phase_a_work_authority: Value,
) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "schema_version": "lokai.qwen35.cpu_model_canary_work.v1",
        "phase_a_work_authority": phase_a_work_authority,
        "harness_session": {
            "schema_version": "lokai.qwen35_hybrid_session.v1",
            "enabled": true,
            "session_id": "cpu_q1_adaptive_warden_session",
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
    .expect("static adaptive contract")
}

fn phase_a_work_authority(
    request_id: &str,
    phase_a_epoch: u64,
    runtime_payload_sha256: &[u8; 32],
    route_binding_sha256: &[u8; 32],
    hardware_snapshot_sha256: &[u8; 32],
    runtime_path_admission_sha256: &[u8; 32],
) -> Value {
    let epoch = phase_a_epoch.to_le_bytes();
    let capability_route_receipt_sha256 = bound_authority_sha256(
        b"capability_route_receipt",
        &[request_id.as_bytes(), &epoch, route_binding_sha256],
    );
    json!({
        "schema_version": "lokai.phase_a.work_authority.v1",
        "request_id": request_id,
        "phase_a_epoch": phase_a_epoch,
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": "qwen3_5_hybrid.q1.cpu.spine",
        "runtime_payload_sha256": hex_digest(runtime_payload_sha256),
        "route_binding_sha256": hex_digest(route_binding_sha256),
        "hardware_snapshot_sha256": hex_digest(hardware_snapshot_sha256),
        "runtime_path_admission_sha256": hex_digest(runtime_path_admission_sha256),
        "capability_route_receipt_sha256": hex_digest(&capability_route_receipt_sha256),
    })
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
            Value::String("qwen3_5_hybrid.q1.cpu.spine".into()),
        );
    }
    serde_json::to_vec_pretty(&payload).map_err(|error| error.to_string())
}

fn bound_authority_sha256(label: &[u8], fields: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((label.len() as u64).to_le_bytes());
    hasher.update(label);
    for field in fields {
        hasher.update((field.len() as u64).to_le_bytes());
        hasher.update(field);
    }
    hasher.finalize().into()
}

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn canonical_or_original(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}
