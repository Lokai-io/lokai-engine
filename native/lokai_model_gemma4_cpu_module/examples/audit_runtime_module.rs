use lokai_runtime_abi::{
    LokaiAbiHeaderV1, LokaiBytesV1, LokaiExecuteRequestV1, LokaiSessionCancelV1,
    LokaiSessionOpenV1, LokaiTokenRowsV1, LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
};
use lokai_runtime_loader::load_runtime_module;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MODULE_ID: &str = "lokai.model.gemma4_e2b.bf16.cpu";
const MODEL_ID: &str = "gemma4_e2b_it_safetensors_source";
const BACKEND_ID: &str = "cpu";
const RUNTIME_PATH_ID: &str = "gemma4.bf16.cpu.spine";

fn main() -> Result<(), String> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if arguments.len() != 7 {
        return Err("usage: audit_runtime_module <module> <sha256> <bindings.json> <bridge.json> <pack-dir> <oracle.json> <output.json>".into());
    }
    let module_path = canonical(&arguments[0])?;
    let expected_module_sha256 = arguments[1].trim().to_ascii_lowercase();
    let bindings_path = canonical(&arguments[2])?;
    let bridge_plan_path = canonical(&arguments[3])?;
    let pack_root = canonical(&arguments[4])?;
    let oracle_path = canonical(&arguments[5])?;
    let output_path = PathBuf::from(&arguments[6]);
    let pack_provenance_path = canonical(pack_root.join("mlf_provenance.json"))?;
    let oracle: Value = serde_json::from_slice(
        &fs::read(&oracle_path).map_err(|error| format!("oracle_read_failed:{error}"))?,
    )
    .map_err(|error| format!("oracle_parse_failed:{error}"))?;

    let runtime_payload = serde_json::to_vec(&json!({
        "schema_version": "lokai.gemma4.bf16.cpu.runtime_payload.v1",
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "bindings_path": bindings_path,
        "bindings_sha256": sha256_file(&bindings_path)?,
        "bridge_plan_path": bridge_plan_path,
        "bridge_plan_sha256": sha256_file(&bridge_plan_path)?,
        "pack_root": pack_root,
        "pack_provenance_path": pack_provenance_path,
        "pack_provenance_sha256": sha256_file(&pack_provenance_path)?,
        "chunk_rows": oracle["decode_chunk_rows"],
        "rms_eps": oracle["rms_eps"],
        "softcap": oracle["decode_softcap"],
        "stop_token_ids": [],
    }))
    .map_err(|error| error.to_string())?;
    let runtime_payload_sha256: [u8; 32] = Sha256::digest(&runtime_payload).into();
    let route_binding_sha256 = bound_sha256(
        b"route_binding",
        &[
            MODEL_ID.as_bytes(),
            BACKEND_ID.as_bytes(),
            RUNTIME_PATH_ID.as_bytes(),
            expected_module_sha256.as_bytes(),
        ],
    );
    let hardware_snapshot_sha256 = bound_sha256(
        b"hardware_snapshot",
        &[env::consts::OS.as_bytes(), env::consts::ARCH.as_bytes()],
    );
    let runtime_path_admission_sha256 = bound_sha256(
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
        "runtime_path_id": RUNTIME_PATH_ID,
        "runtime_payload_sha256": hex_digest(&runtime_payload_sha256),
        "route_binding_sha256": hex_digest(&route_binding_sha256),
        "hardware_snapshot_sha256": hex_digest(&hardware_snapshot_sha256),
        "runtime_path_admission_sha256": hex_digest(&runtime_path_admission_sha256),
    }))
    .map_err(|error| error.to_string())?;
    let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
    let request_id = b"gemma4-cpu-module-canary";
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

    let module = load_runtime_module(&module_path, &expected_module_sha256)
        .map_err(|error| error.to_string())?;
    let inspection = module.inspection().clone();
    if inspection.module_id != MODULE_ID
        || inspection.claims_full_glass_box_capabilities
        || inspection.external_opaque_executor
        || !inspection.live_repair_claimed
        || !inspection.cancellation_supported
    {
        return Err("gemma4_cpu_module_inspection_contract_mismatch".into());
    }
    let manifest: Value = serde_json::from_slice(&inspection.manifest)
        .map_err(|error| format!("module_manifest_parse_failed:{error}"))?;
    if manifest["execution_assurance"]["production_admission"] != false
        || manifest["execution_assurance"]["native_warden"] != false
        || manifest["multimodal"]["execution_qualified"] != false
    {
        return Err("gemma4_cpu_module_manifest_overclaims_capability".into());
    }

    let open_started = Instant::now();
    let mut session = module
        .create_session(&open_request)
        .map_err(|error| error.to_string())?;
    let open_wall_ms = open_started.elapsed().as_secs_f64() * 1_000.0;
    let token_ids = json_u32_array(&oracle["token_ids"], "token_ids")?;
    let requested_steps = oracle["decode_steps_requested"]
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| "oracle_decode_steps_invalid".to_string())?;
    let topk_width = oracle["decode_top_k"]
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| "oracle_topk_invalid".to_string())?;

    let first_contract = work_contract(
        "gemma4-cpu-module-canary:first",
        2,
        &runtime_payload_sha256,
        &route_binding_sha256,
        &hardware_snapshot_sha256,
        &runtime_path_admission_sha256,
    );
    let first_started = Instant::now();
    let first = execute(
        &mut session,
        &token_ids,
        requested_steps,
        topk_width,
        &first_contract,
    )?;
    let first_wall_ms = first_started.elapsed().as_secs_f64() * 1_000.0;
    let first_receipt: Value = serde_json::from_slice(&first.receipt)
        .map_err(|error| format!("first_receipt_parse_failed:{error}"))?;
    validate_receipt(&first.output_token_ids, &first_receipt, &oracle)?;

    let second_contract = work_contract(
        "gemma4-cpu-module-canary:second",
        3,
        &runtime_payload_sha256,
        &route_binding_sha256,
        &hardware_snapshot_sha256,
        &runtime_path_admission_sha256,
    );
    let second_started = Instant::now();
    let second = execute(
        &mut session,
        &token_ids,
        requested_steps,
        topk_width,
        &second_contract,
    )?;
    let second_wall_ms = second_started.elapsed().as_secs_f64() * 1_000.0;
    let second_receipt: Value = serde_json::from_slice(&second.receipt)
        .map_err(|error| format!("second_receipt_parse_failed:{error}"))?;
    validate_receipt(&second.output_token_ids, &second_receipt, &oracle)?;
    let first_semantic = semantic_projection(&first_receipt)?;
    let second_semantic = semantic_projection(&second_receipt)?;
    if first.output_token_ids != second.output_token_ids || first_semantic != second_semantic {
        return Err("gemma4_cpu_module_repeat_not_exact".into());
    }
    let first_semantic_sha256: [u8; 32] =
        Sha256::digest(serde_json::to_vec(&first_semantic).map_err(|error| error.to_string())?)
            .into();
    let second_semantic_sha256: [u8; 32] =
        Sha256::digest(serde_json::to_vec(&second_semantic).map_err(|error| error.to_string())?)
            .into();

    let cancellation_reason = b"gemma4-canary-complete";
    session
        .cancel(&LokaiSessionCancelV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionCancelV1>(),
            reason: bytes(cancellation_reason),
            cancellation_epoch: 1,
            flags: 0,
            reserved: [0; 4],
        })
        .map_err(|error| error.to_string())?;
    let cancelled_contract = work_contract(
        "gemma4-cpu-module-canary:cancelled",
        4,
        &runtime_payload_sha256,
        &route_binding_sha256,
        &hardware_snapshot_sha256,
        &runtime_path_admission_sha256,
    );
    let cancelled_error = execute(
        &mut session,
        &token_ids,
        requested_steps,
        topk_width,
        &cancelled_contract,
    )
    .expect_err("sticky cancellation must reject execution");
    if !cancelled_error.contains("cancelled") {
        return Err(format!(
            "gemma4_cpu_module_cancellation_status_wrong:{cancelled_error}"
        ));
    }

    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let artifact = json!({
        "schema_version": "lokai.gemma4.cpu_runtime_module_canary.v1",
        "status": "passed_fail_closed",
        "artifact": {
            "path": module_path,
            "sha256": inspection.artifact_sha256,
            "module_id": inspection.module_id,
            "module_build_sha256": inspection.module_build_sha256,
            "module_kind_flags": inspection.module_kind_flags,
            "claims_full_glass_box_capabilities": inspection.claims_full_glass_box_capabilities,
            "live_repair_claimed": inspection.live_repair_claimed,
            "cancellation_supported": inspection.cancellation_supported,
            "manifest": manifest,
        },
        "activation": {
            "runtime_payload_sha256": hex_digest(&runtime_payload_sha256),
            "sealed_phase_a_sha256": hex_digest(&phase_a_sha256),
            "bindings_path": bindings_path,
            "bridge_plan_path": bridge_plan_path,
            "pack_root": pack_root,
            "open_wall_ms": open_wall_ms,
        },
        "first_execution": {
            "wall_ms": first_wall_ms,
            "module_elapsed_ns": first.module_elapsed_ns,
            "output_token_ids": first.output_token_ids,
            "generated_token_ids_sha256": hex_digest(&first.generated_token_ids_sha256),
            "receipt_sha256": hex_digest(&first.receipt_sha256),
            "semantic_sha256": hex_digest(&first_semantic_sha256),
            "receipt": first_receipt,
        },
        "second_execution": {
            "wall_ms": second_wall_ms,
            "module_elapsed_ns": second.module_elapsed_ns,
            "output_token_ids": second.output_token_ids,
            "generated_token_ids_sha256": hex_digest(&second.generated_token_ids_sha256),
            "receipt_sha256": hex_digest(&second.receipt_sha256),
            "semantic_sha256": hex_digest(&second_semantic_sha256),
            "receipt": second_receipt,
        },
        "exact_checks": {
            "generated_token_ids": true,
            "final_token_ids": true,
            "ordered_topk_ids": true,
            "topk_values": true,
            "final_hidden_summaries": true,
            "shared_kv_reuse_counts": true,
            "sequential_work_repeat": true,
            "artifact_hash_verified_by_loader": true,
            "result_hashes_verified_by_loader": true,
        },
        "fail_closed_controls": {
            "sticky_cancellation_observed": true,
            "cancellation_error": cancelled_error,
            "native_warden_claimed": false,
            "adaptive_completion_claimed": false,
            "binary_topk_trace_claimed": false,
            "tensor_touch_claimed": false,
            "multimodal_execution_claimed": false,
            "production_admission": false,
        },
    });
    fs::write(
        &output_path,
        serde_json::to_vec_pretty(&artifact).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!("status=passed_fail_closed");
    println!("receipt={}", output_path.display());
    println!("open_wall_ms={open_wall_ms:.3}");
    println!("first_wall_ms={first_wall_ms:.3}");
    println!("second_wall_ms={second_wall_ms:.3}");
    println!("generated_tokens={:?}", oracle["expected_generated_ids"]);
    Ok(())
}

fn execute(
    session: &mut lokai_runtime_loader::RuntimeSession<'_>,
    token_ids: &[u32],
    steps: u32,
    topk_width: u32,
    work_contract: &[u8],
) -> Result<lokai_runtime_loader::OwnedExecutionResult, String> {
    let row_offsets = [0u64];
    let work_contract_sha256: [u8; 32] = Sha256::digest(work_contract).into();
    let request = LokaiExecuteRequestV1 {
        header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
        input: LokaiTokenRowsV1 {
            token_ids: token_ids.as_ptr(),
            token_count: token_ids.len() as u64,
            row_offsets: row_offsets.as_ptr(),
            row_count: 1,
            reserved: 0,
        },
        requested_steps: steps,
        maximum_steps: steps,
        topk_trace_width: topk_width,
        reserved_u32: 0,
        execution_flags: LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
        work_unit_contract: bytes(work_contract),
        work_unit_contract_sha256: work_contract_sha256,
        reserved: [0; 8],
    };
    session.execute(&request).map_err(|error| error.to_string())
}

fn work_contract(
    request_id: &str,
    phase_a_epoch: u64,
    runtime_payload_sha256: &[u8; 32],
    route_binding_sha256: &[u8; 32],
    hardware_snapshot_sha256: &[u8; 32],
    runtime_path_admission_sha256: &[u8; 32],
) -> Vec<u8> {
    let epoch = phase_a_epoch.to_le_bytes();
    let capability_route_receipt_sha256 = bound_sha256(
        b"capability_route_receipt",
        &[request_id.as_bytes(), &epoch, route_binding_sha256],
    );
    serde_json::to_vec(&json!({
        "schema_version": "lokai.gemma4.cpu_model_canary_work.v1",
        "phase_a_work_authority": {
            "schema_version": "lokai.phase_a.work_authority.v1",
            "request_id": request_id,
            "phase_a_epoch": phase_a_epoch,
            "model_id": MODEL_ID,
            "backend_id": BACKEND_ID,
            "runtime_path_id": RUNTIME_PATH_ID,
            "runtime_payload_sha256": hex_digest(runtime_payload_sha256),
            "route_binding_sha256": hex_digest(route_binding_sha256),
            "hardware_snapshot_sha256": hex_digest(hardware_snapshot_sha256),
            "runtime_path_admission_sha256": hex_digest(runtime_path_admission_sha256),
            "capability_route_receipt_sha256": hex_digest(&capability_route_receipt_sha256),
        },
    }))
    .expect("static work contract")
}

fn validate_receipt(output_ids: &[u32], receipt: &Value, oracle: &Value) -> Result<(), String> {
    let expected_generated =
        json_u32_array(&oracle["expected_generated_ids"], "expected_generated_ids")?;
    if output_ids != expected_generated
        || receipt["generated_ids"] != oracle["expected_generated_ids"]
        || receipt["final_token_ids"] != oracle["expected_final_token_ids"]
        || receipt["execution_owner"] != "lokai_model_gemma4"
        || receipt["runtime_module_id"] != MODULE_ID
        || receipt["monolith_callback"] != false
        || receipt["torch_used"] != false
    {
        return Err("gemma4_cpu_module_receipt_identity_or_token_mismatch".into());
    }
    let actual_steps = receipt["decode_steps"]
        .as_array()
        .ok_or_else(|| "gemma4_cpu_module_decode_steps_missing".to_string())?;
    let expected_steps = oracle["expected_decode_steps"]
        .as_array()
        .ok_or_else(|| "oracle_decode_steps_missing".to_string())?;
    if actual_steps.len() != expected_steps.len() {
        return Err("gemma4_cpu_module_decode_step_count_mismatch".into());
    }
    for (index, (actual, expected)) in actual_steps.iter().zip(expected_steps).enumerate() {
        for field in [
            "step",
            "input_len_before_decode",
            "decode_position",
            "next_token_id",
            "topk_ids",
            "topk_values",
            "final_hidden",
        ] {
            if actual[field] != expected[field] {
                return Err(format!(
                    "gemma4_cpu_module_decode_mismatch:step={index}:field={field}"
                ));
            }
        }
        if actual["shared_kv_reuse_event_count"] != expected["shared_reuse_event_count"] {
            return Err(format!(
                "gemma4_cpu_module_shared_kv_reuse_mismatch:step={index}"
            ));
        }
    }
    Ok(())
}

fn semantic_projection(receipt: &Value) -> Result<Value, String> {
    let steps = receipt["decode_steps"]
        .as_array()
        .ok_or_else(|| "gemma4_cpu_module_decode_steps_missing".to_string())?
        .iter()
        .map(|step| {
            json!({
                "step": step["step"],
                "input_len_before_decode": step["input_len_before_decode"],
                "decode_position": step["decode_position"],
                "next_token_id": step["next_token_id"],
                "topk_ids": step["topk_ids"],
                "topk_values": step["topk_values"],
                "final_hidden": step["final_hidden"],
                "shared_kv_reuse_event_count": step["shared_kv_reuse_event_count"],
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "initial_token_ids": receipt["initial_token_ids"],
        "generated_ids": receipt["generated_ids"],
        "final_token_ids": receipt["final_token_ids"],
        "requested_steps": receipt["requested_steps"],
        "generated_steps": receipt["generated_steps"],
        "top_k": receipt["top_k"],
        "stopped_by": receipt["stopped_by"],
        "stopped_token_id": receipt["stopped_token_id"],
        "decode_steps": steps,
    }))
}

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn canonical(path: impl AsRef<Path>) -> Result<PathBuf, String> {
    path.as_ref()
        .canonicalize()
        .map_err(|error| format!("path_open_failed:{}:{error}", path.as_ref().display()))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|error| format!("sha256_read_failed:{error}"))?;
    Ok(hex_digest(&Sha256::digest(bytes).into()))
}

fn bound_sha256(domain: &[u8], values: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    for value in values {
        hasher.update((value.len() as u64).to_le_bytes());
        hasher.update(value);
    }
    hasher.finalize().into()
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn json_u32_array(value: &Value, label: &str) -> Result<Vec<u32>, String> {
    value
        .as_array()
        .ok_or_else(|| format!("{label}:missing_array"))?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| format!("{label}:invalid_value"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_receipt() -> Value {
        json!({
            "initial_token_ids": [1, 2],
            "generated_ids": [3],
            "final_token_ids": [1, 2, 3],
            "requested_steps": 1,
            "generated_steps": 1,
            "top_k": 2,
            "stopped_by": "step_budget",
            "stopped_token_id": null,
            "elapsed_ms": 10.0,
            "decode_steps": [{
                "step": 0,
                "input_len_before_decode": 2,
                "decode_position": 1,
                "next_token_id": 3,
                "topk_ids": [3, 4],
                "topk_values": [0.75, 0.25],
                "final_hidden": [1.0, -1.0],
                "shared_kv_reuse_event_count": 20,
                "stage_timings_ms": {"total": 5.0},
            }],
        })
    }

    #[test]
    fn semantic_projection_ignores_telemetry_wall() {
        let first = sample_receipt();
        let mut second = sample_receipt();
        second["elapsed_ms"] = json!(50.0);
        second["decode_steps"][0]["stage_timings_ms"]["total"] = json!(25.0);
        assert_eq!(
            semantic_projection(&first).unwrap(),
            semantic_projection(&second).unwrap()
        );
    }

    #[test]
    fn semantic_projection_retains_model_outputs() {
        let first = sample_receipt();
        let mut second = sample_receipt();
        second["decode_steps"][0]["topk_values"][0] = json!(0.5);
        assert_ne!(
            semantic_projection(&first).unwrap(),
            semantic_projection(&second).unwrap()
        );
    }
}
