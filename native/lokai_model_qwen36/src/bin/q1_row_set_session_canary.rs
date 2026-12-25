//! Native Bonsai Q1 multi-lineage prompt/decode session canary.

#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    open_qwen35_q1_row_set_owner, Qwen35AdaptiveCompletionContract, Qwen35Q1BoundedRowWork,
    Qwen35Q1PromptPrefillMode, Qwen35RuntimeActivation, QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
};
#[cfg(target_os = "linux")]
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use sha2::{Digest, Sha256};
#[cfg(target_os = "linux")]
use std::{env, fs, path::PathBuf, time::Instant};

#[cfg(target_os = "linux")]
const MODEL_ID: &str = "prism_bonsai_27b_q1_0_g128";
#[cfg(target_os = "linux")]
const BACKEND_ID: &str = "cuda";
#[cfg(target_os = "linux")]
const RUNTIME_PATH_ID: &str = "qwen3_5_hybrid.q1.cuda.row_set_session";
#[cfg(target_os = "linux")]
const VOCAB_SIZE: usize = 248_320;

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q1_row_set_session_canary_requires_linux_cuda");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
fn main() {
    match run() {
        Ok(receipt) => {
            let encoded = serde_json::to_string_pretty(&receipt).expect("serialize receipt");
            if let Some(path) = optional_arg("--out") {
                fs::write(path, format!("{encoded}\n")).expect("write receipt");
            }
            println!("{encoded}");
            if receipt["ok"].as_bool() != Some(true) {
                std::process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("q1_row_set_session_canary_failed:{error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<Value, String> {
    apply_qualified_profile();
    let runtime_payload_path = PathBuf::from(required_arg("--runtime-payload")?);
    let runtime_payload =
        fs::read(&runtime_payload_path).map_err(|error| format!("runtime_payload_read:{error}"))?;
    let row_count = optional_arg("--rows")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("row_count_invalid:{value}:{error}"))
        })
        .transpose()?
        .unwrap_or(4);
    let steps = optional_arg("--steps")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("step_count_invalid:{value}:{error}"))
        })
        .transpose()?
        .unwrap_or(4);
    let initial_decode_steps = optional_arg("--initial-steps")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("initial_step_count_invalid:{value}:{error}"))
        })
        .transpose()?
        .unwrap_or(steps);
    let logical_row_count = optional_arg("--logical-rows")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("logical_row_count_invalid:{value}:{error}"))
        })
        .transpose()?
        .unwrap_or(row_count);
    let prompt_prefill_mode = match optional_arg("--prompt-mode").as_deref() {
        None | Some("exact") => Qwen35Q1PromptPrefillMode::ExactBlockMajor,
        Some("token-major") => Qwen35Q1PromptPrefillMode::PairedTokenMajor,
        Some("shared-prefix") => Qwen35Q1PromptPrefillMode::SharedPrefixFork,
        Some(other) => return Err(format!("prompt_mode_invalid:{other}")),
    };
    let prompt_rows_path = optional_arg("--prompt-token-rows-json").map(PathBuf::from);
    let semantic_prompts = prompt_rows_path
        .as_ref()
        .map(read_prompt_rows)
        .transpose()?;
    let semantic_stop_token_id = if semantic_prompts.is_some() {
        let value = required_arg("--stop-token-id")?
            .parse::<usize>()
            .map_err(|error| format!("stop_token_id_invalid:{error}"))?;
        if value >= VOCAB_SIZE {
            return Err(format!("stop_token_id_oob:{value}>={VOCAB_SIZE}"));
        }
        Some(value)
    } else {
        None
    };
    if row_count < 2
        || row_count
            > lokai_backend_cuda::q1_row_set_body_contract::Q1_ROW_SET_BODY_MAX_ROWS as usize
        || logical_row_count < row_count
        || logical_row_count == 0
        || steps == 0
        || initial_decode_steps == 0
        || initial_decode_steps > steps
        || semantic_prompts
            .as_ref()
            .is_some_and(|prompts| prompts.len() != logical_row_count)
    {
        return Err(format!(
            "session_shape_invalid:rows={row_count}:logical_rows={logical_row_count}:steps={steps}"
        ));
    }

    let payload_sha256: [u8; 32] = Sha256::digest(&runtime_payload).into();
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": RUNTIME_PATH_ID,
        "runtime_payload_sha256": hex_sha256(payload_sha256),
    }))
    .map_err(|error| format!("phase_a_contract_serialize:{error}"))?;
    let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
    let activation = Qwen35RuntimeActivation::open(
        MODEL_ID,
        BACKEND_ID,
        1,
        &phase_a,
        phase_a_sha256,
        &runtime_payload,
    )
    .map_err(|error| format!("runtime_activation:{error}"))?;
    let owner = open_qwen35_q1_row_set_owner(activation, row_count, "q1_row_set_session")?;
    if logical_row_count > row_count || optional_arg("--bounded-worker").as_deref() == Some("true")
    {
        let work = (0..logical_row_count)
            .map(|logical_row| {
                Ok(Qwen35Q1BoundedRowWork {
                    logical_row_id: logical_row as u64,
                    prompt_token_ids: semantic_prompts
                        .as_ref()
                        .map(|prompts| prompts[logical_row].clone())
                        .unwrap_or_else(|| prompt_tokens(logical_row)),
                    completion_contract: if let Some(stop_token_id) = semantic_stop_token_id {
                        semantic_completion_contract(initial_decode_steps, steps, stop_token_id)?
                    } else {
                        completion_contract(logical_row, initial_decode_steps, steps)?
                    },
                    admitted_decode_steps: steps,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut worker = owner.into_bounded_worker_with_prefill_mode(prompt_prefill_mode);
        let started = Instant::now();
        let execution = worker.execute(work)?;
        let wall_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        let expected_waves = logical_row_count.div_ceil(row_count) as u64;
        let expected_rearms = logical_row_count.saturating_sub(row_count) as u64;
        let complete = execution.rows.iter().all(|row| {
            if semantic_prompts.is_some() {
                !row.generated_token_ids.is_empty()
                    && row.generated_token_ids.len() <= steps
                    && row.warden["completion_accepted"].as_bool() == Some(true)
                    && row.warden["terminated_by"].as_str() == Some("accepted_stop_token")
                    && row
                        .token_trace
                        .iter()
                        .all(|selection| selection.nonfinite_count == 0)
            } else if row.logical_row_id == 0 {
                row.generated_token_ids.len() == 1
                    && row.warden["completion_accepted"].as_bool() == Some(true)
                    && row.warden["terminated_by"].as_str() == Some("accepted_stop_token")
            } else {
                row.generated_token_ids.len() == steps
                    && row.warden["completion_accepted"].as_bool() == Some(false)
                    && row.warden["terminated_by"].as_str() == Some("max_decode_steps")
            }
        });
        let aggregate_generated_tokens = execution
            .rows
            .iter()
            .map(|row| row.generated_token_ids.len())
            .sum::<usize>();
        let ok = complete
            && execution.receipt["wave_count"].as_u64() == Some(expected_waves)
            && execution.receipt["mutable_state_rearm_count"].as_u64() == Some(expected_rearms)
            && execution.receipt["source_owner_reused"].as_bool() == Some(expected_waves > 1);
        return Ok(json!({
            "schema_version": "lokai.qwen35.q1_bounded_worker_canary.v1",
            "ok": ok,
            "physical_row_count": row_count,
            "logical_row_count": logical_row_count,
            "steps": steps,
            "initial_decode_steps": initial_decode_steps,
            "prompt_prefill_mode": prompt_prefill_mode.as_str(),
            "semantic_prompt_gate": semantic_prompts.is_some(),
            "semantic_stop_token_id": semantic_stop_token_id,
            "prompt_token_rows_path": prompt_rows_path,
            "prompt_token_counts": semantic_prompts.as_ref().map(|prompts| prompts.iter().map(Vec::len).collect::<Vec<_>>()),
            "wall_us": wall_us,
            "aggregate_generated_tokens": aggregate_generated_tokens,
            "aggregate_tokens_per_second": if wall_us == 0 { 0.0 } else { aggregate_generated_tokens as f64 * 1_000_000.0 / wall_us as f64 },
            "generated_token_ids": execution.rows.iter().map(|row| &row.generated_token_ids).collect::<Vec<_>>(),
            "rows": execution.rows.iter().map(|row| json!({
                "logical_row_id": row.logical_row_id,
                "physical_row": row.physical_row,
                "warden": row.warden,
                "receipt": row.receipt,
            })).collect::<Vec<_>>(),
            "runtime_payload_path": runtime_payload_path,
            "runtime_payload_sha256": hex_sha256(payload_sha256),
            "execution": execution.receipt,
        }));
    }
    let row_contracts = (0..row_count)
        .map(|row| {
            if semantic_prompts.is_some() {
                semantic_completion_contract(
                    initial_decode_steps,
                    steps,
                    semantic_stop_token_id.expect("semantic stop token parsed above"),
                )
                .map(|contract| (contract, steps))
            } else {
                completion_contract(row, initial_decode_steps, steps)
                    .map(|contract| (contract, steps))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut session =
        owner.into_session_with_contracts_and_prefill_mode(row_contracts, prompt_prefill_mode)?;
    let prompts = semantic_prompts
        .clone()
        .unwrap_or_else(|| (0..row_count).map(prompt_tokens).collect::<Vec<_>>());

    let started = Instant::now();
    session.execute_prompts(&prompts)?;
    session.execute_adaptive_decode()?;
    let wall_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
    let execution = session.finish();
    let complete = if semantic_prompts.is_some() {
        execution.rows.iter().all(|row| {
            !row.generated_token_ids.is_empty()
                && row.generated_token_ids.len() <= steps
                && row.warden["completion_accepted"].as_bool() == Some(true)
                && row.warden["terminated_by"].as_str() == Some("accepted_stop_token")
                && row
                    .token_trace
                    .iter()
                    .all(|selection| selection.nonfinite_count == 0)
        })
    } else {
        execution.rows.iter().all(|row| {
            if row.row == 0 {
                row.generated_token_ids.len() == 1
                    && row.warden["completion_accepted"].as_bool() == Some(true)
                    && row.warden["terminated_by"].as_str() == Some("accepted_stop_token")
            } else {
                row.generated_token_ids.len() == steps
                    && row.warden["completion_accepted"].as_bool() == Some(false)
                    && row.warden["terminated_by"].as_str() == Some("max_decode_steps")
            }
        })
    };
    let expected_waves = steps.saturating_sub(1) as u64;
    let physical_waves = execution.receipt["physical_body_waves"]
        .as_u64()
        .unwrap_or_default();
    let narrow_tail = execution.receipt["narrow_tail_body_executions"]
        .as_u64()
        .unwrap_or(u64::MAX);
    let expected_tail_executions = steps.saturating_sub(1) as u64;
    let aggregate_generated_tokens = execution
        .rows
        .iter()
        .map(|row| row.generated_token_ids.len())
        .sum::<usize>();
    let schedule_ok = semantic_prompts.is_some()
        || (physical_waves == expected_waves && narrow_tail == expected_tail_executions);
    let ok = complete && schedule_ok;

    Ok(json!({
        "schema_version": "lokai.qwen35.q1_row_set_session_canary.v1",
        "ok": ok,
        "row_count": row_count,
        "steps": steps,
        "initial_decode_steps": initial_decode_steps,
        "prompt_prefill_mode": prompt_prefill_mode.as_str(),
        "semantic_prompt_gate": semantic_prompts.is_some(),
        "semantic_stop_token_id": semantic_stop_token_id,
        "prompt_token_rows_path": prompt_rows_path,
        "prompt_token_counts": prompts.iter().map(Vec::len).collect::<Vec<_>>(),
        "wall_us": wall_us,
        "aggregate_generated_tokens": aggregate_generated_tokens,
        "aggregate_tokens_per_second": if wall_us == 0 { 0.0 } else { aggregate_generated_tokens as f64 * 1_000_000.0 / wall_us as f64 },
        "generated_token_ids": execution.rows.iter().map(|row| &row.generated_token_ids).collect::<Vec<_>>(),
        "runtime_payload_path": runtime_payload_path,
        "runtime_payload_sha256": hex_sha256(payload_sha256),
        "execution": execution.receipt,
    }))
}

#[cfg(target_os = "linux")]
fn completion_contract(
    logical_row: usize,
    initial_decode_steps: usize,
    admitted_decode_steps: usize,
) -> Result<Qwen35AdaptiveCompletionContract, String> {
    let stop_token_id = if logical_row == 0 { 220 } else { 151_645 };
    let contract_json = format!(
        r#"{{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":1,"initial_decode_steps":{initial_decode_steps},"continuation_enabled":true,"stop_token_ids":[{stop_token_id}]}}"#
    );
    Qwen35AdaptiveCompletionContract::from_json(&contract_json, admitted_decode_steps, VOCAB_SIZE)
}

#[cfg(target_os = "linux")]
fn semantic_completion_contract(
    initial_decode_steps: usize,
    admitted_decode_steps: usize,
    stop_token_id: usize,
) -> Result<Qwen35AdaptiveCompletionContract, String> {
    let contract_json = format!(
        r#"{{"schema_version":"lokai.qwen35_adaptive_completion.v1","enabled":true,"min_decode_steps":1,"initial_decode_steps":{initial_decode_steps},"continuation_enabled":true,"stop_token_ids":[{stop_token_id}]}}"#
    );
    Qwen35AdaptiveCompletionContract::from_json(&contract_json, admitted_decode_steps, VOCAB_SIZE)
}

#[cfg(target_os = "linux")]
fn read_prompt_rows(path: &PathBuf) -> Result<Vec<Vec<u32>>, String> {
    let raw = fs::read(path).map_err(|error| format!("prompt_rows_read:{error}"))?;
    let value: Value =
        serde_json::from_slice(&raw).map_err(|error| format!("prompt_rows_parse:{error}"))?;
    let rows = value
        .get("prompts")
        .unwrap_or(&value)
        .as_array()
        .ok_or_else(|| "prompt_rows_not_array".to_string())?;
    rows.iter()
        .enumerate()
        .map(|(row, value)| {
            let tokens = value
                .as_array()
                .ok_or_else(|| format!("prompt_row_not_array:{row}"))?;
            if tokens.is_empty() {
                return Err(format!("prompt_row_empty:{row}"));
            }
            tokens
                .iter()
                .enumerate()
                .map(|(offset, token)| {
                    token
                        .as_u64()
                        .and_then(|token| u32::try_from(token).ok())
                        .filter(|token| (*token as usize) < VOCAB_SIZE)
                        .ok_or_else(|| format!("prompt_token_invalid:{row}:{offset}"))
                })
                .collect()
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn prompt_tokens(row: usize) -> Vec<u32> {
    vec![
        151_644,
        872,
        198,
        3_838,
        374,
        220,
        17 + row as u32,
        10,
        17,
        30,
        151_645,
        198,
        151_644,
        77_091,
        198,
    ]
}

#[cfg(target_os = "linux")]
fn apply_qualified_profile() {
    for key in [
        "LOKAI_Q1_Q8_FFN_SPLIT_K4_PAIR",
        "LOKAI_Q1_Q8_FFN_SPLIT_K4_DOWN",
        "LOKAI_Q1_Q8_FFN_SPLIT_K4_PACKED_FACTORS",
        "LOKAI_Q1_Q8_FFN_SPLIT_K4_VECTOR_ACTIVATION",
        "LOKAI_Q1_Q8_FFN_PAIR_OCCUPANCY12",
        "LOKAI_Q1_DECODE_FUSED_FFN_NORM_Q8",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_INPUT",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OUTPUT",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_PACKED_FACTORS",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_VECTOR_ACTIVATION",
        "LOKAI_Q1_DECODE_CHUNKED_Q8_ATTENTION_OCCUPANCY10",
        "LOKAI_Q1_DECODE_FUSED_ATTENTION_NORM_Q8",
        "LOKAI_Q1_LINEAR_RECURRENT_SHARED_QK_UPDATE_OUTPUT",
        "LOKAI_Q1_LINEAR_RECURRENT_PARALLEL_STATE",
        "LOKAI_Q1_DECODE_STATIC_ATTENTION_INPUT",
        "LOKAI_Q1_EXACT_PREFILL_ACTIVATED_DOWN_STATIC_TILE8",
        "LOKAI_Q1_FULL_APPEND_KV_PARALLEL",
        "LOKAI_Q1_FULL_QUERY_PARALLEL",
        "LOKAI_Q1_ROW_SET_PAIRED_FFN",
    ] {
        env::set_var(key, "1");
    }
}

#[cfg(target_os = "linux")]
fn required_arg(name: &str) -> Result<String, String> {
    optional_arg(name).ok_or_else(|| format!("missing_argument:{name}"))
}

#[cfg(target_os = "linux")]
fn optional_arg(name: &str) -> Option<String> {
    let args = env::args().collect::<Vec<_>>();
    args.iter()
        .position(|value| value == name)
        .and_then(|index| args.get(index + 1).cloned())
}

#[cfg(target_os = "linux")]
fn hex_sha256(bytes: [u8; 32]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
