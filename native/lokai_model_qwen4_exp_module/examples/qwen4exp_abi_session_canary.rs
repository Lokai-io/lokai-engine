use libloading::Library;
use lokai_model_qwen4_exp_module::lokai_runtime_module_v1;
use lokai_runtime_abi::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::slice;

const DEFAULT_MODEL_ID: &str = "qwen3_8_flash_next_q2_0_full";
const NATIVE_MIXED_MODEL_ID: &str = "qwen38_flash_next_native_text_mtp_mixed_v1";
const NATIVE_FAST_K_MODEL_ID: &str = "qwen38_flash_next_native_fast_k_mixed_v1";
const NATIVE_FAST_K_Q8_DENSE_MODEL_ID: &str = "qwen38_flash_next_native_fast_k_q8_dense_mixed_v1";
const NATIVE_ROLE_Q3_MODEL_ID: &str = "qwen38_flash_next_native_role_q3_mixed_v2";
const NATIVE_SHARED_Q2_MODEL_ID: &str = "qwen38_flash_next_native_shared_expert_q2_overlay_v1";
const QWEN4_SOURCE_Q4_MODEL_ID: &str = "qwen4_35b_a3b_native_q4_source_v1";
const BACKEND_ID: &str = "cuda";
const RUNTIME_PATH_ID: &str = "qwen4_exp.q2_0.cuda";
const DEFAULT_PROFILE_ID: &str = "qwen4_exp.grouped_moe_rows_prefill";
const PACK_CACHE_MISSES_PROFILE_ID: &str =
    "qwen4_exp.device_resident_pack_cache_misses_exact_prefill";
const NATIVE_SM80_DIRECT_PROFILE_ID: &str = "qwen4_exp.native_sm80_direct_exact_prefill";

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn hex(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn abi_bytes(bytes: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: bytes.as_ptr(),
        len: bytes.len() as u64,
    }
}

fn trial_completion_mode(stop_token_ids: &[u32]) -> (bool, u64) {
    let natural = !stop_token_ids.is_empty();
    (natural, if natural { LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS } else { 0 })
}

fn validate_trial_context_capacity(capacity: usize, prompt: usize) -> Result<(), String> {
    // Model/module admission owns its maximum. The harness only checks that
    // the requested allocation can contain this prompt, not an old trial cap.
    if capacity < 2 || capacity < prompt {
        return Err(format!("ABI trial context does not admit prompt: capacity={capacity}, prompt={prompt}"));
    }
    Ok(())
}

fn reset_request_indices(value: &str, request_count: usize) -> Result<Vec<usize>, String> {
    if value.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut indices = value.split(',').map(|entry| {
        let ordinal = entry.trim().parse::<usize>()
            .map_err(|_| "ABI reset request must be a one-based ordinal".to_string())?;
        if ordinal < 2 || ordinal > request_count {
            return Err("ABI reset request must follow the first request and exist in the chain".into());
        }
        Ok(ordinal - 1)
    }).collect::<Result<Vec<_>, String>>()?;
    indices.sort_unstable();
    if indices.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("ABI reset request is duplicated".into());
    }
    Ok(indices)
}

fn shape_replay_steps(
    schedule: &[u32], first_rows: usize, chain: &[Vec<u32>], capacity: usize,
) -> Result<(), String> {
    if schedule.len() != chain.len() + 1 {
        return Err("one decode length required per request".into());
    }
    // The pending output is consumed by the next append, so its position
    // counts exactly once in the cumulative shape.
    let mut used = 0usize;
    for (rows, steps) in std::iter::once(first_rows).chain(chain.iter().map(Vec::len)).zip(schedule) {
        used = used.checked_add(rows).and_then(|n| n.checked_add(*steps as usize))
            .ok_or("shape replay context overflow")?;
        if *steps == 0 || rows == 0 || used > capacity {
            return Err("invalid shape replay or context exhausted".into());
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let lifecycle = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_LIFECYCLE_FILE")
        .map(std::path::PathBuf::from);
    if let Some(path) = &lifecycle {
        std::fs::write(path, json!({"pid": std::process::id(), "status": "running"}).to_string())?;
    }
    let result = run();
    if let Some(path) = &lifecycle {
        std::fs::write(path, json!({"pid": std::process::id(),
            "status": if result.is_ok() { "completed" } else { "failed" },
            "returncode": if result.is_ok() { 0 } else { 1 }}).to_string())?;
    }
    result
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 5 {
        return Err(
            "usage: qwen4exp_abi_session_canary PACK RECEIPT QUALIFICATION SOURCE_ID TOKEN_IDS"
                .into(),
        );
    }
    let pack_root = std::fs::canonicalize(&args[0])?;
    let result_directory = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_RESULT_DIR")
        .filter(|path| !path.is_empty()).map(std::path::PathBuf::from);
    if let Some(directory) = result_directory.as_ref() {
        std::fs::create_dir(directory)?;
    }
    let receipt_path = std::fs::canonicalize(&args[1])?;
    let qualification_path = std::fs::canonicalize(&args[2])?;
    let source_identity = args[3].to_ascii_lowercase();
    if source_identity.len() != 64 {
        return Err("source identity must be a SHA256 digest".into());
    }
    let token_text = if let Some(path) = args[4].strip_prefix('@') {
        if path.is_empty() {
            return Err("token-file argument is empty".into());
        }
        std::fs::read_to_string(path)?
    } else {
        args[4].clone()
    };
    let token_ids = token_text
        .trim()
        .split(',')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    let selected_model_id =
        std::env::var("LOKAI_QWEN4EXP_MODEL_ID").unwrap_or_else(|_| DEFAULT_MODEL_ID.to_owned());
    if !matches!(
        selected_model_id.as_str(),
        DEFAULT_MODEL_ID
            | NATIVE_MIXED_MODEL_ID
            | NATIVE_FAST_K_MODEL_ID
            | NATIVE_FAST_K_Q8_DENSE_MODEL_ID
            | NATIVE_ROLE_Q3_MODEL_ID
            | NATIVE_SHARED_Q2_MODEL_ID
            | QWEN4_SOURCE_Q4_MODEL_ID
    ) {
        return Err(format!("unsupported Qwen4Exp model identity: {selected_model_id}").into());
    }
    let receipt_sha256 = digest(&std::fs::read(&receipt_path)?);
    let qualification_sha256 = digest(&std::fs::read(&qualification_path)?);
    let profile_id = std::env::var("LOKAI_QWEN4EXP_PREFILL_PROFILE_ID")
        .unwrap_or_else(|_| DEFAULT_PROFILE_ID.to_owned());
    let native_sm80_any_prompt_shape_canary = matches!(
        std::env::var("LOKAI_QWEN4EXP_NATIVE_SM80_ANY_PROMPT_SHAPE_CANARY").as_deref(),
        Ok("1" | "true" | "on")
    ) && matches!(
        std::env::var("LOKAI_QWEN38_ALLOW_UNSEALED_REPRESENTATION_CANARY").as_deref(),
        Ok("1" | "true" | "on")
    );
    let shape_qualified = match profile_id.as_str() {
        DEFAULT_PROFILE_ID => token_ids.len() == 30,
        PACK_CACHE_MISSES_PROFILE_ID => [79, 194, 632].contains(&token_ids.len()),
        NATIVE_SM80_DIRECT_PROFILE_ID => {
            token_ids.len() == 194 || native_sm80_any_prompt_shape_canary
        }
        _ => false,
    };
    if !shape_qualified {
        return Err(format!(
            "ABI canary profile {profile_id} does not qualify the {}-row shape",
            token_ids.len()
        )
        .into());
    }
    let context_capacity_rows = std::env::var("LOKAI_QWEN4EXP_ABI_CANARY_CONTEXT_CAPACITY_ROWS")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(65_536);
    validate_trial_context_capacity(context_capacity_rows, token_ids.len())?;
    let mut payload = json!({
        "schema_version": "lokai.qwen4exp.cuda.runtime_payload.v1",
        "model_id": selected_model_id,
        "backend_id": BACKEND_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "pack_root": pack_root,
        "authoring_receipt_path": receipt_path,
        "context_capacity_rows": context_capacity_rows,
        "cuda_architecture": 86,
        "prefill_profile_id": profile_id,
        "profile_qualification_sha256": hex(&qualification_sha256),
        "expected_source_identity_sha256": source_identity,
        "expected_authoring_receipt_sha256": hex(&receipt_sha256),
    });
    if let Some(path) = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_WORKSPACE_CALIBRATION_PATH") {
        payload["prompt_workspace_calibration"] = serde_json::from_slice(&std::fs::read(path)?)?;
    }
    let image_packet = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_VISION_PACKET")
        .map(|packet| -> Result<_, Box<dyn Error>> {
            if !cfg!(feature = "vision-rows") {
                return Err("image trial requires the vision-rows build".into());
            }
            let file = std::path::PathBuf::from(packet);
            let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&file)?)?;
            meta.as_object_mut().ok_or("image receipt must be an object")?.remove("embedding_path");
            let values = std::fs::read(file.with_file_name("candidate.vision_merger.f32"))?;
            if meta["embedding_sha256"] != hex(&digest(&values))
                || meta["text_config_sha256"] != hex(&digest(&std::fs::read(pack_root.join("model_config.json"))?))
            {
                return Err("received image does not match text source or projection".into());
            }
            for name in ["text_config_sha256", "encoder_sha256", "vision_identity_sha256",
                         "preprocessor_sha256", "components"] {
                payload["image_binding"][name] = meta[name].clone();
            }
            meta["text_source_sha256"] = json!(source_identity);
            Ok((meta, values))
        }).transpose()?;
    let payload = serde_json::to_vec(&payload)?;
    let payload_sha256 = digest(&payload);
    let binding_sha256 = "1".repeat(64);
    let hardware_snapshot = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_HARDWARE_SNAPSHOT_PATH")
        .map(|path| -> Result<serde_json::Value, Box<dyn Error>> {
            Ok(serde_json::from_slice(&std::fs::read(path)?)?)
        }).transpose()?;
    let hardware_sha256 = if let Some(value) = hardware_snapshot.as_ref() {
        let device = value["device_identity_sha256"].as_str().ok_or("hardware device digest missing")?;
        if device.len() != 64 || !device.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err("hardware device digest invalid".into());
        }
        let mut device_bytes = [0u8; 32];
        for (index, byte) in device_bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&device[index * 2..index * 2 + 2], 16)?;
        }
        let snapshot = lokai_runtime_core::HardwareCapabilitySnapshot {
            backend_id: value["backend_id"].as_str().ok_or("hardware backend missing")?.into(),
            device_identity_sha256: device_bytes,
            available_device_bytes: value["available_device_bytes"].as_u64().ok_or("hardware device memory missing")?,
            available_host_bytes: value["available_host_bytes"].as_u64().ok_or("hardware host memory missing")?,
            feature_ids: serde_json::from_value(value["feature_ids"].clone())?,
        };
        hex(&snapshot.snapshot_sha256())
    } else { "2".repeat(64) };
    let admission_sha256 = "3".repeat(64);
    let mut phase_a = json!({
        "schema_version": "lokai.phase_a.runtime_module_binding.v1",
        "model_id": selected_model_id,
        "backend_id": BACKEND_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "runtime_payload_sha256": hex(&payload_sha256),
        "route_binding_sha256": binding_sha256,
        "hardware_snapshot_sha256": hardware_sha256,
        "runtime_path_admission_sha256": admission_sha256,
    });
    if let Some(snapshot) = hardware_snapshot {
        phase_a["hardware_snapshot"] = snapshot;
    }
    let phase_a = serde_json::to_vec(&phase_a)?;
    let phase_a_sha256 = digest(&phase_a);
    let request_id = b"qwen4exp_abi_session_canary";
    let model_id = selected_model_id.as_bytes();
    let backend_id = BACKEND_ID.as_bytes();
    let open = LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: abi_bytes(request_id),
        model_id: abi_bytes(model_id),
        backend_id: abi_bytes(backend_id),
        runtime_payload_handle: abi_bytes(&payload),
        sealed_phase_a_contract: abi_bytes(&phase_a),
        sealed_phase_a_contract_sha256: phase_a_sha256,
        phase_a_epoch: 1,
        module_policy_flags: 0,
        reserved: [0; 8],
    };
    let dynamic_library = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_MODULE_ARTIFACT")
        .filter(|value| !value.is_empty())
        .map(|path| unsafe { Library::new(path) })
        .transpose()?;
    let module_ptr = if let Some(library) = dynamic_library.as_ref() {
        let entrypoint = unsafe {
            library.get::<LokaiRuntimeModuleEntrypointV1>(LOKAI_RUNTIME_MODULE_ENTRYPOINT_V1)?
        };
        unsafe { entrypoint(LOKAI_RUNTIME_ABI_VERSION_V1) }
    } else {
        lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1)
    };
    if module_ptr.is_null() {
        return Err("runtime module rejected ABI v1".into());
    }
    let module = unsafe { &*module_ptr };
    if !module.is_well_formed() {
        return Err("runtime module contract is malformed".into());
    }
    let mut session = std::ptr::null_mut();
    let create = module.create_session.ok_or("create_session missing")?;
    let create_status = unsafe { create(&open, &mut session) };
    if create_status != LOKAI_RUNTIME_STATUS_OK || session.is_null() {
        return Err(format!("create_session failed with status {create_status}").into());
    }

    let row_offsets = [0u64];
    let execute = module.execute_session.ok_or("execute_session missing")?;
    let release = module.release_result.ok_or("release_result missing")?;
    let request_count = std::env::var("LOKAI_QWEN4EXP_ABI_CANARY_REQUEST_COUNT")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(1);
    if request_count == 0 {
        return Err("ABI trial requires a positive request count".into());
    }
    let followup_ids = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_FOLLOWUP_IDS_FILE")
        .map(|path| -> Result<Vec<u32>, Box<dyn Error>> {
            let text = std::fs::read_to_string(path)?;
            Ok(text.trim().split(',').map(str::parse).collect::<Result<_, _>>()?)
        }).transpose()?;
    if followup_ids.is_some() && request_count != 3 {
        return Err("retention trial needs exactly three requests".into());
    }
    let followup_chain = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_FOLLOWUP_CHAIN_FILE")
        .map(|path| -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
            Ok(serde_json::from_slice(&std::fs::read(path)?)?)
        }).transpose()?;
    if let Some(chain) = &followup_chain {
        if followup_ids.is_some() || chain.len().checked_add(1) != Some(request_count)
            || chain.iter().any(Vec::is_empty)
        {
            return Err("followup chain must supply one nonempty packet per retained append".into());
        }
    }
    let reset_requests = reset_request_indices(
        &std::env::var("LOKAI_QWEN4EXP_ABI_CANARY_RESET_REQUESTS").unwrap_or_default(),
        request_count,
    )?;
    if !reset_requests.is_empty() && followup_chain.is_none() {
        return Err("mixed reset requests require a followup chain".into());
    }
    let same_response_split = std::env::var("LOKAI_QWEN4EXP_ABI_CANARY_SAME_RESPONSE_SPLIT")
        .ok().map(|value| value.parse::<u32>()).transpose()?;
    if same_response_split.is_some() && (followup_ids.is_some() || followup_chain.is_some() || request_count != 3) {
        return Err("same-response trial needs three requests without followup tokens".into());
    }
    let decode_steps = std::env::var("LOKAI_QWEN4EXP_ABI_CANARY_DECODE_STEPS")
        .ok()
        .map(|value| value.parse::<u32>())
        .transpose()?
        .unwrap_or(1);
    if decode_steps == 0
        || decode_steps as usize > context_capacity_rows.saturating_sub(token_ids.len())
    {
        return Err("ABI canary decode steps must fit the remaining context capacity".into());
    }
    if same_response_split.is_some_and(|split| split == 0 || split >= decode_steps) {
        return Err("same-response split must be inside the generation allowance".into());
    }
    let stop_token_ids = std::env::var("LOKAI_QWEN4EXP_ABI_CANARY_STOP_TOKEN_IDS")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(|value| {
            value
                .split(',')
                .map(|token| token.trim().parse::<u32>())
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();
    let capture_topk = match std::env::var("LOKAI_QWEN4EXP_ABI_CANARY_CAPTURE_TOPK") {
        Ok(value) if value == "1" => true,
        Ok(value) if value == "0" => false,
        Ok(value) => return Err(format!("ABI canary capture top-k must be 0 or 1: {value}").into()),
        Err(std::env::VarError::NotPresent) => true,
        Err(error) => return Err(error.into()),
    };
    let replay = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_SHAPE_STEPS_FILE")
        .map(|path| -> Result<Vec<u32>, Box<dyn Error>> {
            Ok(serde_json::from_slice(&std::fs::read(path)?)?)
        }).transpose()?;
    if let Some(steps) = &replay {
        if !reset_requests.is_empty() || !stop_token_ids.is_empty() {
            return Err("fixed shape replay requires a single chain without EOS stopping".into());
        }
        shape_replay_steps(steps, token_ids.len(),
            followup_chain.as_deref().ok_or("shape replay requires a followup chain")?,
            context_capacity_rows)?;
    }
    let topk_trace_width = std::env::var("LOKAI_QWEN4EXP_ABI_CANARY_TOPK_WIDTH")
        .ok()
        .map(|value| value.parse::<u32>())
        .transpose()?
        .unwrap_or(4);
    if capture_topk && !(1..=256).contains(&topk_trace_width) {
        return Err("ABI canary top-k width must be between 1 and 256".into());
    }
    let topk_trace_width = if capture_topk { topk_trace_width } else { 0 };
    let (natural_completion, adaptive_flags) = trial_completion_mode(&stop_token_ids);
    let execution_flags = LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN
        | LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
        | adaptive_flags
        | if capture_topk {
            LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
        } else {
            0
        };
    let trace_output_dir = std::env::var_os("LOKAI_QWEN4EXP_ABI_CANARY_TRACE_DIR")
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from);
    if let Some(directory) = trace_output_dir.as_ref() {
        std::fs::create_dir_all(directory)?;
    }
    let mut canaries = Vec::new();
    let mut start_output = Vec::new();
    let mut sequence_start = 0;
    for request_index in 0..request_count {
        let reset = request_index == 0 || reset_requests.contains(&request_index);
        if reset {
            sequence_start = request_index;
        }
        let request_steps = match (same_response_split, request_index) {
            (Some(split), 0) => split,
            (Some(split), 1) => decode_steps - split,
            _ => replay.as_ref().map_or(decode_steps, |steps| steps[request_index]),
        };
        let mut work = json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1",
            "enabled": natural_completion,
            "min_decode_steps": 1,
            "initial_decode_steps": request_steps,
            "continuation_enabled": false,
            "repeat_token_run_limit": 0,
            "repeat_bigram_run_limit": 0,
            "structural_repeat_cycles": 0,
            "stop_token_ids": stop_token_ids,
            "phase_a_work_authority": {
                "schema_version": "lokai.phase_a.work_authority.v1",
                "request_id": format!("qwen4exp_abi_session_canary_work_{}", request_index + 1),
                "phase_a_epoch": request_index as u64 + 2,
                "model_id": selected_model_id,
                "backend_id": BACKEND_ID,
                "runtime_path_id": RUNTIME_PATH_ID,
                "runtime_payload_sha256": hex(&payload_sha256),
                "route_binding_sha256": "1".repeat(64),
                "hardware_snapshot_sha256": hardware_sha256,
                "runtime_path_admission_sha256": "3".repeat(64),
                "capability_route_receipt_sha256": "4".repeat(64),
            }
        });
        if followup_chain.is_some()
            || ((followup_ids.is_some() || same_response_split.is_some()) && request_index < 2)
        {
            work["harness_session"] = json!({
                "schema_version": "lokai.qwen35_hybrid_session.v1", "enabled": true,
                "mode": if reset { "start" } else { "append" },
                "session_id": format!("qwen4_abi_retention_trial_{sequence_start}"),
                "iteration": request_index - sequence_start + 1,
                "reset": reset,
            });
            if same_response_split.is_some() && request_index == 1 {
                work["harness_session"]["continuation_scope"] = json!("same_response_parent");
            }
        }
        let cold_history;
        let request_ids = match (request_index, followup_ids.as_deref()) {
            (index, _) if index > 0 && followup_chain.is_some() =>
                &followup_chain.as_ref().unwrap()[index - 1],
            (1, _) if same_response_split.is_some() => &token_ids[token_ids.len() - 1..],
            (1, Some(followup)) => followup,
            (2, Some(followup)) => {
                cold_history = [token_ids.as_slice(), start_output.as_slice(), followup].concat();
                &cold_history
            }
            _ => &token_ids,
        };
        validate_trial_context_capacity(context_capacity_rows, request_ids.len())?;
        // The third retention request is a fresh, full replay, not an append.
        let fresh_input = reset || (followup_ids.is_some() && request_index == 2)
            || (followup_chain.is_none() && followup_ids.is_none() && same_response_split.is_none());
        let (work, execution_flags) = if let Some((meta, data)) = image_packet.as_ref()
            .filter(|_| fresh_input && request_ids.contains(&lokai_model_qwen4_exp_core::image_prompt::IMAGE))
        {
            let mut meta = meta.clone();
            let mut hash = Sha256::new();
            for id in request_ids {
                hash.update(id.to_le_bytes());
            }
            meta["input_token_sha256"] = json!(hex(&hash.finalize().into()));
            work["phase_a_work_authority"]["image_projection"] = meta;
            let json = serde_json::to_vec(&work)?;
            let bytes = [b"LKIMG01\0".as_slice(), &(json.len() as u64).to_le_bytes(), &json, data].concat();
            (bytes, execution_flags | LOKAI_EXECUTION_FLAG_REQUIRE_MULTIMODAL_WORK_UNIT)
        } else {
            (serde_json::to_vec(&work)?, execution_flags)
        };
        let execute_request = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: request_ids.as_ptr(),
                token_count: request_ids.len() as u64,
                row_offsets: row_offsets.as_ptr(),
                row_count: 1,
                reserved: 0,
            },
            requested_steps: request_steps,
            maximum_steps: request_steps,
            topk_trace_width,
            reserved_u32: 0,
            execution_flags,
            work_unit_contract: abi_bytes(&work),
            work_unit_contract_sha256: digest(&work),
            reserved: [0; 8],
        };
        let mut result = LokaiExecutionResultV1::empty();
        let status = unsafe { execute(session, &execute_request, &mut result) };
        if status != LOKAI_RUNTIME_STATUS_OK || !result.is_well_formed() {
            if let Some(destroy) = module.destroy_session {
                unsafe { destroy(session) };
            }
            return Err(format!(
                "execute_session request {} failed with status {status}",
                request_index + 1
            )
            .into());
        }
        let output = unsafe {
            slice::from_raw_parts(result.output_token_ids, result.output_token_count as usize)
        }
        .to_vec();
        if request_index == 0 && followup_ids.is_some() {
            if !output.last().is_some_and(|id| stop_token_ids.contains(id)) {
                return Err("retention trial start did not finish at source EOS".into());
            }
            start_output.clone_from(&output);
        }
        let receipt =
            unsafe { slice::from_raw_parts(result.receipt.ptr, result.receipt.len as usize) };
        if digest(receipt) != result.receipt_sha256 {
            return Err("receipt hash mismatch".into());
        }
        let receipt_json: serde_json::Value = serde_json::from_slice(receipt)?;
        let trace_count = result.trace_table_v1().map(|(_, count)| count).unwrap_or(0);
        let mut trace_files = Vec::new();
        if let (Some(directory), Some((table, count))) =
            (trace_output_dir.as_ref(), result.trace_table_v1())
        {
            let descriptors = unsafe { slice::from_raw_parts(table, count as usize) };
            for (descriptor_index, descriptor) in descriptors.iter().enumerate() {
                if !descriptor.is_well_formed() {
                    return Err(format!(
                        "runtime trace descriptor {descriptor_index} is malformed: \
                         abi_version={} struct_size={} trace_kind={} record_count={} \
                         payload_ptr={} payload_len={} payload_sha256_nonzero={} \
                         reserved={:?}",
                        descriptor.header.abi_version,
                        descriptor.header.struct_size,
                        descriptor.trace_kind,
                        descriptor.record_count,
                        descriptor.payload.ptr as usize,
                        descriptor.payload.len,
                        descriptor.payload_sha256 != [0; 32],
                        descriptor.reserved,
                    )
                    .into());
                }
                let payload = unsafe {
                    slice::from_raw_parts(descriptor.payload.ptr, descriptor.payload.len as usize)
                };
                let path = directory.join(format!(
                    "request_{:02}_kind_{}.bin",
                    request_index + 1,
                    descriptor.trace_kind
                ));
                let store_root = std::env::var_os("LOKAI_RUNTIME_TRACE_DEDUPE_ROOT")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| directory.clone());
                let shared = lokai_runtime_core::write_raw_execution_trace_snapshot(
                    &store_root, &path, payload, descriptor.payload_sha256,
                )?;
                trace_files.push(json!({
                    "trace_kind": descriptor.trace_kind,
                    "record_count": descriptor.record_count,
                    "payload_bytes": payload.len(),
                    "payload_sha256": hex(&descriptor.payload_sha256),
                    "path": path,
                    "copy_on_write_reused": shared,
                }));
            }
        }
        let canary = json!({
            "schema_version": "lokai.qwen4exp.abi-session-canary.v1",
            "status": "complete",
            "output_token_ids": output,
            "transport_input_tokens": request_ids.len(),
            "sequence_reset": reset,
            "sequence_iteration": request_index - sequence_start + 1,
            "receipt_sha256": hex(&result.receipt_sha256),
            "generated_token_ids_sha256": hex(&result.generated_token_ids_sha256),
            "module_elapsed_ns": result.module_elapsed_ns,
            "trace_count": trace_count,
            "trace_files": trace_files,
            "receipt": receipt_json,
        });
        if let Some(directory) = result_directory.as_ref() {
            let path = directory.join(format!("request_{:02}.json", request_index + 1));
            std::fs::write(path, serde_json::to_vec_pretty(&canary)?)?;
        }
        canaries.push(canary);
        unsafe { release(session, &mut result) };
    }
    let destroy = module.destroy_session.ok_or("destroy_session missing")?;
    unsafe { destroy(session) };
    let session_lifecycle = json!({
        "schema_version": "lokai.qwen4exp.abi-session-lifecycle.v1",
        "create_session_calls": 1,
        "execute_session_calls": request_count,
        "release_result_calls": request_count,
        "destroy_session_calls": 1,
        "same_session_all_requests": true,
        "destroyed_after_final_request": true,
    });
    let output = if request_count == 1 {
        canaries.pop().expect("one canary result")
    } else {
        json!({
            "schema_version": "lokai.qwen4exp.abi-session-canary-set.v1",
            "status": "complete",
            "request_count": request_count,
            "session_lifecycle": session_lifecycle,
            "results": canaries,
        })
    };
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_runtime_core::{AdaptiveCompletionContract, AdaptiveCompletionState};

    #[test]
    fn shape_replay_counts_each_pending_token_once() {
        let chain = vec![vec![1; 1751]];
        assert!(shape_replay_steps(&[997, 1], 47673, &chain, 50422).is_ok());
        assert!(shape_replay_steps(&[997, 1], 47673, &chain, 50421).is_err());
        assert!(shape_replay_steps(&[997], 47673, &chain, 65536).is_err());
        assert!(shape_replay_steps(&[997, 0], 47673, &chain, 65536).is_err());
        assert!(shape_replay_steps(&[1; 17], 1, &vec![vec![1]; 16], 34).is_ok());
        assert!(shape_replay_steps(&[1], usize::MAX, &[], usize::MAX).is_err());
    }

    #[test]
    fn context_trials_are_not_capped_below_module_admission() {
        for capacity in [2, 65_536, 262_144, 1_048_576] {
            assert!(validate_trial_context_capacity(capacity, capacity - 1).is_ok());
        }
        assert!(validate_trial_context_capacity(1, 1).is_err());
        assert!(validate_trial_context_capacity(32_768, 65_536).is_err());
    }

    #[test]
    fn reset_requests_use_explicit_existing_one_based_ordinals() {
        assert_eq!(reset_request_indices("", 8).unwrap(), Vec::<usize>::new());
        assert_eq!(reset_request_indices("6, 3", 8).unwrap(), vec![2, 5]);
        for value in ["0", "1", "9", "3,3", "3,", "-1", "reset"] {
            assert!(reset_request_indices(value, 8).is_err(), "{value}");
        }
    }

    #[test]
    fn supplied_eos_activates_the_warden_and_stops_before_the_fixed_budget() {
        let (enabled, flags) = trial_completion_mode(&[9]);
        assert_ne!(flags & LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS, 0);
        let contract = AdaptiveCompletionContract::from_json(&json!({
            "schema_version": "lokai.qwen35_adaptive_completion.v1", "enabled": enabled,
            "initial_decode_steps": 8, "min_decode_steps": 1,
            "continuation_enabled": false, "stop_token_ids": [9],
        }).to_string(), 8, 10).unwrap();
        let mut state = AdaptiveCompletionState::new(&contract);
        assert!(!state.observe_next(&contract, 2));
        assert!(state.observe_next(&contract, 9));
        assert_eq!(trial_completion_mode(&[]), (false, 0));
    }
}
