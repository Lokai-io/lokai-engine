use lokai_model_qwen3_cpu_module::{
    lokai_runtime_module_v1, QWEN3_CPU_RUNTIME_MODEL_IDENTITY, QWEN3_CPU_RUNTIME_MODULE_IDENTITY,
    QWEN3_CPU_RUNTIME_PATH_IDENTITY, QWEN3_CPU_RUNTIME_PAYLOAD_SCHEMA,
    QWEN3_CPU_RUNTIME_QTYPE_IDENTITY,
};
use lokai_runtime_abi::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;
use std::slice;
use std::time::Instant;

const MODEL_ID: &str = QWEN3_CPU_RUNTIME_MODEL_IDENTITY;
const BACKEND_ID: &str = "cpu";
const RUNTIME_PATH_ID: &str = QWEN3_CPU_RUNTIME_PATH_IDENTITY;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    run_with_args(std::env::args().skip(1))
}

fn run_with_args(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let pack_root = absolute(args.next(), "pack root")?;
    let identity_path = absolute(args.next(), "identity manifest")?;
    let input = args.next().ok_or_else(|| "prompt token ids required".to_string())?;
    let (prompt_token_ids, followup) = if input == "--stdin" {
        if std::env::var_os("LOKAI_QWEN3_CPU_ABI_CANARY_FOLLOWUP_IDS").is_some() {
            return Err("provide follow-up IDs only in the stdin fixture".into());
        }
        read_turns(std::io::stdin().lock())?
    } else {
        let followup = std::env::var("LOKAI_QWEN3_CPU_ABI_CANARY_FOLLOWUP_IDS")
            .ok()
            .map(|s| parse_token_ids(&s))
            .transpose()?;
        (parse_token_ids(&input)?, followup)
    };
    let requested_steps = parse::<u32>(args.next(), "requested steps")?;
    let maximum_steps = parse::<u32>(args.next(), "maximum steps")?;
    let context_capacity_rows = parse::<usize>(args.next(), "context capacity")?;
    let repeat_count = parse::<usize>(args.next(), "repeat count")?;
    let receipt_path = args.next().map(PathBuf::from);
    if followup.is_some() && (!cfg!(feature = "retained-session-canary") || repeat_count != 3) {
        return Err("retained comparison requires retained-session-canary and three executions".into());
    }
    if args.next().is_some()
        || requested_steps == 0
        || maximum_steps < requested_steps
        || repeat_count == 0
    {
        return Err("invalid ABI canary arguments".into());
    }
    if let Some(path) = &receipt_path {
        if !path.is_absolute() {
            return Err("receipt path must be absolute".into());
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
    }

    let config_relative_path = if pack_root.join("config.json").is_file() {
        "config.json"
    } else if pack_root.join("model_config.json").is_file() {
        "model_config.json"
    } else {
        return Err("model config missing".into());
    };
    let prefill_mode = std::env::var("LOKAI_QWEN3_CPU_ABI_CANARY_PREFILL_MODE")
        .unwrap_or_else(|_| "token_major".to_string());
    if !matches!(
        prefill_mode.as_str(),
        "token_major" | "block_major_causal_canary"
    ) {
        return Err(format!("invalid ABI canary prefill mode:{prefill_mode}"));
    }
    let projection_mode = std::env::var("LOKAI_QWEN3_CPU_ABI_CANARY_PROJECTION_MODE")
        .unwrap_or_else(|_| "auto".to_string());
    let projection_mode_valid = match projection_mode.as_str() {
        "auto"
        | "reference"
        | "scalar"
        | "avx2"
        | "avx2_fused_ffn"
        | "avx2_adaptive_ffn_qkv"
        | "avx2_q8_decode_wide_prefill"
        | "avx2_q8_all"
        | "avx2_classic_integer"
        | "avx2_adaptive_row_interleaved" => true,
        #[cfg(feature = "avx512-canary")]
        "avx512" | "avx512_wide_prefill_avx2_decode" | "avx512_matrix_prefill_avx2_decode" => true,
        #[cfg(feature = "avxvnni-canary")]
        "avxvnni_ffn" | "avxvnni_all" | "avxvnni_multirow" => true,
        _ => false,
    };
    if !projection_mode_valid {
        return Err(format!(
            "invalid ABI canary projection mode:{projection_mode}"
        ));
    }
    #[cfg(feature = "governed-cpu-trial")]
    let stop_ids = {
        let bytes = fs::read(pack_root.join(config_relative_path)).map_err(|e| e.to_string())?;
        let config: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let eos = &config["eos_token_id"];
        match eos {
            Value::Number(_) => json!([eos]),
            Value::Array(values) if !values.is_empty() => eos.clone(),
            _ => return Err("missing model EOS token".into()),
        }
    };
    let runtime_payload = serde_json::to_vec(&json!({
        "schema_version": QWEN3_CPU_RUNTIME_PAYLOAD_SCHEMA,
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "pack_root": pack_root,
        "model_config_relative_path": config_relative_path,
        "tensor_map_relative_path": "tensor_map.json",
        "identity_manifest_path": identity_path,
        "context_capacity_rows": context_capacity_rows,
        "projection_mode": projection_mode,
        "prefill_mode": prefill_mode,
        "blockwise_prefill_min_rows": 16,
    }))
    .map_err(|error| error.to_string())?;
    let runtime_payload_sha256 = sha256(&runtime_payload);
    let route_binding_sha256 = sha256(format!("{MODEL_ID}:route-binding-canary").as_bytes());
    let hardware_snapshot_sha256 =
        sha256(format!("{MODEL_ID}:hardware-snapshot-canary").as_bytes());
    let runtime_path_admission_sha256 = sha256(format!("{MODEL_ID}:admission-canary").as_bytes());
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
    let phase_a_sha256 = sha256(&phase_a);
    let request_id = format!("{MODEL_ID}:abi-session-canary");
    let model_id = MODEL_ID.as_bytes();
    let backend_id = BACKEND_ID.as_bytes();
    let module = unsafe { &*lokai_runtime_module_v1(LOKAI_RUNTIME_ABI_VERSION_V1) };
    if !module.is_well_formed() || module.module_build_sha256 == [0; 32] {
        return Err("runtime module entrypoint invalid".into());
    }
    let mut session = std::ptr::null_mut();
    let open = LokaiSessionOpenV1 {
        header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
        request_id: bytes(request_id.as_bytes()),
        model_id: bytes(model_id),
        backend_id: bytes(backend_id),
        runtime_payload_handle: bytes(&runtime_payload),
        sealed_phase_a_contract: bytes(&phase_a),
        sealed_phase_a_contract_sha256: phase_a_sha256,
        phase_a_epoch: 1,
        module_policy_flags: 0,
        reserved: [0; 8],
    };
    let activation_started = Instant::now();
    let status = unsafe {
        module
            .create_session
            .ok_or_else(|| "create_session missing".to_string())?(&open, &mut session)
    };
    let activation_wall_us = elapsed_us(activation_started);
    if status != LOKAI_RUNTIME_STATUS_OK || session.is_null() {
        return Err(format!("create_session failed:{status}"));
    }

    let mut executions = Vec::with_capacity(repeat_count);
    let mut replay = Vec::new();
    let mut warm_output = Vec::new();
    let mut invalid_rejections = 0;
    for repeat_index in 0..repeat_count {
        let phase_a_epoch = 2 + repeat_index as u64;
        let work_request_id = format!("{MODEL_ID}:abi-work-{repeat_index}");
        let capability_route_receipt_sha256 =
            sha256(format!("{work_request_id}:capability-route-canary").as_bytes());
        let mut work = json!({
            "schema_version": "lokai.qwen3.packed.cpu.work.v2",
            "phase_a_work_authority": {
                "schema_version": "lokai.phase_a.work_authority.v1",
                "request_id": work_request_id,
                "phase_a_epoch": phase_a_epoch,
                "model_id": MODEL_ID,
                "backend_id": BACKEND_ID,
                "runtime_path_id": RUNTIME_PATH_ID,
                "runtime_payload_sha256": hex_digest(&runtime_payload_sha256),
                "route_binding_sha256": hex_digest(&route_binding_sha256),
                "hardware_snapshot_sha256": hex_digest(&hardware_snapshot_sha256),
                "runtime_path_admission_sha256": hex_digest(&runtime_path_admission_sha256),
                "capability_route_receipt_sha256": hex_digest(&capability_route_receipt_sha256),
            },
        });
        #[cfg(feature = "governed-cpu-trial")]
        {
            work["adaptive_completion"] = json!({
                "enabled": true,
                "schema_version": "lokai.adaptive_completion.v1",
                "initial_decode_steps": requested_steps,
                "continuation_enabled": requested_steps < maximum_steps,
                "stop_token_ids": stop_ids,
            });
        }
        let mut input = prompt_token_ids.as_slice();
        if let Some(suffix) = &followup {
            if repeat_index < 2 {
                work["harness_session"] = json!({
                    "enabled": true, "schema_version": "lokai.qwen35_hybrid_session.v1",
                    "session_id": "cpu_abi_retained", "iteration": repeat_index + 1,
                    "mode": if repeat_index == 0 { "start" } else { "append" },
                    "reset": repeat_index == 0,
                });
            }
            input = match repeat_index {
                0 => &prompt_token_ids,
                1 => suffix,
                _ => &replay,
            };
        }
        let work_contract = serde_json::to_vec(&work).map_err(|error| error.to_string())?;
        let work_contract_sha256 = sha256(&work_contract);
        let row_offsets = [0u64];
        let execute = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: input.as_ptr(),
                token_count: input.len() as u64,
                row_offsets: row_offsets.as_ptr(),
                row_count: 1,
                reserved: 0,
            },
            requested_steps,
            maximum_steps,
            topk_trace_width: 0,
            reserved_u32: 0,
            execution_flags: LOKAI_EXECUTION_FLAG_ALLOW_ADAPTIVE_STEPS
                | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN
                | LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256,
            work_unit_contract: bytes(&work_contract),
            work_unit_contract_sha256: work_contract_sha256,
            reserved: [0; 8],
        };
        let mut result = LokaiExecutionResultV1::empty();
        if followup.is_some() && repeat_index == 1 {
            for (key, bad) in [("session_id", json!("different_session")), ("iteration", json!(3))] {
                let mut negative = work.clone();
                negative["harness_session"][key] = bad;
                let contract = serde_json::to_vec(&negative).map_err(|e| e.to_string())?;
                let invalid = LokaiExecuteRequestV1 {
                    work_unit_contract: bytes(&contract),
                    work_unit_contract_sha256: sha256(&contract),
                    ..execute
                };
                let mut rejected = LokaiExecutionResultV1::empty();
                let execute_fn = module.execute_session.ok_or("execute_session missing")?;
                let code = unsafe { execute_fn(session, &invalid, &mut rejected) };
                if code != LOKAI_RUNTIME_STATUS_AUTHORITY_REJECTED
                    || rejected.output_token_count != 0 || rejected.receipt.len != 0
                {
                    return Err(format!("invalid append was not rejected: {key} {code}"));
                }
                invalid_rejections += 1;
            }
        }
        let started = Instant::now();
        let status = unsafe {
            module
                .execute_session
                .ok_or_else(|| "execute_session missing".to_string())?(
                session,
                &execute,
                &mut result,
            )
        };
        let host_wall_us = elapsed_us(started);
        if status != LOKAI_RUNTIME_STATUS_OK || !result.is_well_formed() {
            unsafe {
                module
                    .destroy_session
                    .ok_or_else(|| "destroy_session missing".to_string())?(session)
            };
            return Err(format!("execute_session failed:{status}"));
        }
        let generated = if result.output_token_count == 0 {
            Vec::new()
        } else {
            unsafe {
                slice::from_raw_parts(result.output_token_ids, result.output_token_count as usize)
            }
            .to_vec()
        };
        let receipt_bytes = if result.receipt.len == 0 {
            Vec::new()
        } else {
            unsafe { slice::from_raw_parts(result.receipt.ptr, result.receipt.len as usize) }
                .to_vec()
        };
        if sha256_u32(&generated) != result.generated_token_ids_sha256
            || sha256(&receipt_bytes) != result.receipt_sha256
        {
            return Err("result commit digest mismatch".into());
        }
        let receipt: Value = serde_json::from_slice(&receipt_bytes)
            .map_err(|error| format!("receipt parse:{error}"))?;
        if receipt["phase_a_work_authority"]["capability_route_receipt_sha256"]
            != hex_digest(&capability_route_receipt_sha256)
        {
            return Err("native receipt did not bind this request's route".into());
        }
        if let Some(suffix) = &followup {
            match repeat_index {
                0 => {
                    replay.extend_from_slice(&prompt_token_ids);
                    replay.extend_from_slice(&generated);
                    replay.extend_from_slice(suffix);
                }
                1 => warm_output.clone_from(&generated),
                _ => {}
            }
        }
        executions.push(json!({
            "repeat_index": repeat_index,
            "phase_a_epoch": phase_a_epoch,
            "host_wall_us": host_wall_us,
            "module_elapsed_ns": result.module_elapsed_ns,
            "generated_token_ids": generated,
            "generated_token_ids_sha256": hex_digest(&result.generated_token_ids_sha256),
            "receipt_sha256": hex_digest(&result.receipt_sha256),
            "receipt": receipt,
        }));
        unsafe {
            module
                .release_result
                .ok_or_else(|| "release_result missing".to_string())?(
                session, &mut result
            )
        };
        if result.output_token_count != 0 || result.receipt.len != 0 {
            return Err("release_result did not clear result".into());
        }
    }
    unsafe {
        module
            .destroy_session
            .ok_or_else(|| "destroy_session missing".to_string())?(session)
    };
    let mut output = json!({
        "schema_version": "lokai.qwen3.packed.cpu.abi-session-canary.v2",
        "ok": true,
        "module_id": QWEN3_CPU_RUNTIME_MODULE_IDENTITY,
        "model_id": MODEL_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "qtype": QWEN3_CPU_RUNTIME_QTYPE_IDENTITY,
        "module_build_sha256": hex_digest(&module.module_build_sha256),
        "prefill_mode": prefill_mode,
        "projection_mode": projection_mode,
        "activation_wall_us": activation_wall_us,
        "prompt_token_ids": prompt_token_ids,
        "requested_steps": requested_steps,
        "maximum_steps": maximum_steps,
        "repeat_count": repeat_count,
        "executions": executions,
        "governance": {
            "sealed_phase_a_activation": true,
            "per_work_phase_a_authority_reseal": true,
            "monotonic_phase_a_epochs": true,
            "result_release_between_work_units": true,
            "result_hashes_verified": true,
        },
    });
    if let Some(suffix) = &followup {
        let runs = &output["executions"];
        let start = &runs[0]["receipt"];
        let warm = &runs[1]["receipt"];
        let cold = &runs[2]["receipt"];
        let matched = !warm_output.is_empty()
            && runs[2]["generated_token_ids"] == json!(warm_output)
            && warm["cache_rows_after"] == cold["cache_rows_after"]
            && warm["stop_reason"] == cold["stop_reason"]
            && start["conversation_session"]["mode"] == "start"
            && warm["conversation_session"]["mode"] == "append"
            && warm["conversation_session"]["reused_rows"] == start["cache_rows_after"]
            && warm["conversation_session"]["carried_terminal_rows"] == 1
            && warm["prompt_token_count"] == json!(suffix.len() + 1)
            && cold["prompt_token_count"] == json!(replay.len())
            && cold["cache_rows_before"] == 0
            && cold["cross_request_kv_continuation"] == false
            && invalid_rejections == 2;
        output["ok"] = json!(matched);
        output["retained_comparison"] = json!({
            "invalid_appends_rejected":invalid_rejections, "exact_replay_match":matched,
            "suffix_rows":suffix.len(), "cold_prompt_rows":replay.len(),
        });
    }
    let encoded = serde_json::to_vec_pretty(&output).map_err(|error| error.to_string())?;
    if let Some(path) = receipt_path {
        fs::write(path, &encoded).map_err(|error| error.to_string())?;
    }
    println!(
        "{}",
        String::from_utf8(encoded).map_err(|error| error.to_string())?
    );
    if output["ok"] != true {
        return Err("retained result differs from cold replay or accounting".into());
    }
    Ok(())
}

fn bytes(value: &[u8]) -> LokaiBytesV1 {
    LokaiBytesV1 {
        ptr: value.as_ptr(),
        len: value.len() as u64,
    }
}

fn sha256(value: &[u8]) -> [u8; 32] {
    Sha256::digest(value).into()
}

fn sha256_u32(values: &[u32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    hasher.finalize().into()
}

fn hex_digest(value: &[u8; 32]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

// Keep long prompts and follow-ups out of process arguments and the environment.
fn read_turns(reader: impl std::io::Read) -> Result<(Vec<u32>, Option<Vec<u32>>), String> {
    let input: Value = serde_json::from_reader(reader)
        .map_err(|e| format!("invalid stdin fixture:{e}"))?;
    let ids = |field: &str| {
        let tokens = input[field].as_array().filter(|v| !v.is_empty())
            .ok_or_else(|| format!("missing or empty {field}"))?;
        tokens.iter().map(|id| {
            id.as_u64().and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("invalid {field}"))
        }).collect::<Result<Vec<u32>, String>>()
    };
    let prompt = ids("prompt_token_ids")?;
    let followup = if input.get("followup_token_ids").is_some() {
        Some(ids("followup_token_ids")?)
    } else {
        None
    };
    Ok((prompt, followup))
}

fn parse_token_ids(value: &str) -> Result<Vec<u32>, String> {
    let values = value
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<u32>()
                .map_err(|error| format!("prompt token id invalid:{part}:{error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.is_empty() {
        return Err("prompt token ids empty".into());
    }
    Ok(values)
}

fn absolute(raw: Option<String>, label: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(raw.ok_or_else(|| format!("{label} required"))?);
    if !path.is_absolute() {
        return Err(format!("{label} must be absolute:{}", path.display()));
    }
    Ok(path)
}

fn parse<T>(raw: Option<String>, label: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    raw.ok_or_else(|| format!("{label} required"))?
        .parse()
        .map_err(|error| format!("{label} invalid:{error}"))
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stdin_carries_long_turns_without_truncation() {
        let tokens: Vec<u32> = (0..65_537).collect();
        let input = json!({"prompt_token_ids": tokens, "followup_token_ids": [23, 45]});
        let (prompt, suffix) = read_turns(input.to_string().as_bytes()).unwrap();
        assert_eq!(prompt, tokens);
        assert_eq!(suffix, Some(vec![23, 45]));
        assert_eq!(read_turns(br#"{"prompt_token_ids":[1]}"#.as_slice()).unwrap(), (vec![1], None));
    }

    #[test]
    fn stdin_rejects_empty_or_invalid_turns() {
        for input in [
            json!({}), json!({"prompt_token_ids": []}), json!({"prompt_token_ids": [-1]}),
            json!({"prompt_token_ids": [4294967296u64]}),
            json!({"prompt_token_ids": [1], "followup_token_ids": []}),
            json!({"prompt_token_ids": [1], "followup_token_ids": [true]}),
            json!({"prompt_token_ids": [1], "followup_token_ids": null}),
        ] {
            assert!(read_turns(input.to_string().as_bytes()).is_err());
        }
    }

    #[test]
    fn relative_receipt_is_rejected_before_opening_model_inputs() {
        let missing = std::env::temp_dir().join("lokai-preflight-missing-model");
        let args = vec![
            missing.display().to_string(), missing.join("identity.json").display().to_string(),
            "1".into(), "1".into(), "1".into(), "128".into(), "1".into(),
            "relative-receipt.json".into(),
        ];
        assert_eq!(run_with_args(args.into_iter()), Err("receipt path must be absolute".into()));
    }

    #[test]
    fn absolute_receipt_reaches_model_input_validation() {
        let missing = std::env::temp_dir().join("lokai-preflight-missing-model");
        let args = vec![
            missing.display().to_string(), missing.join("identity.json").display().to_string(),
            "1".into(), "1".into(), "1".into(), "128".into(), "1".into(),
            std::env::temp_dir().join("lokai-preflight-receipt.json").display().to_string(),
        ];
        assert_eq!(run_with_args(args.into_iter()), Err("model config missing".into()));
    }
}
