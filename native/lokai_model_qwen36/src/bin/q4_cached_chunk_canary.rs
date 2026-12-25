//! Frozen two-row cached-target qualification for the modular Qwen3.6 Q4 spine.

#[cfg(target_os = "linux")]
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    open_qwen35_q4_native_owner, open_qwen35_q4_native_owner_32k_candidate,
    Qwen35AdaptiveCompletionContract, Qwen35Q4BodyTransactionReceipt,
    Qwen35Q4CachedChunkValidation, Qwen35Q4CachedSequenceValidation,
    Qwen35Q4CachedTransactionValidation, Qwen35Q4NativeOwnerConfig, Qwen35Q4NativeSession,
    Qwen35RuntimeActivation, QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
};
#[cfg(target_os = "linux")]
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use sha2::{Digest, Sha256};
#[cfg(target_os = "linux")]
use std::env;
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(target_os = "linux")]
const BACKEND_ID: &str = "cuda";
#[cfg(target_os = "linux")]
const VOCAB_SIZE: usize = 248_320;
#[cfg(target_os = "linux")]
const DEFAULT_PROMPT: &str = "248045,846,198,15666,440,6681,799,11316,25,15451,369,42371,11,799,207853,314,10679,466,799,207853,314,54020,11,321,3069,30,248046,198,248045,74455,198,248068,271,248069,271";
#[cfg(target_os = "linux")]
const DEFAULT_EXPECTED: &str = "6651,17008,6681";

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q4_cached_chunk_canary_requires_linux_cuda");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
fn main() {
    match run() {
        Ok(receipt) => {
            let encoded = serde_json::to_string_pretty(&receipt).expect("serialize receipt");
            if let Some(path) = optional_arg("--out") {
                fs::write(&path, format!("{encoded}\n")).expect("write receipt");
            }
            println!("{encoded}");
            if !receipt.get("ok").and_then(Value::as_bool).unwrap_or(false) {
                std::process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("q4_cached_chunk_canary_failed:{error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<Value, String> {
    let runtime_payload_path = PathBuf::from(required_arg("--runtime-payload")?);
    let runtime_payload =
        fs::read(&runtime_payload_path).map_err(|error| format!("runtime_payload_read:{error}"))?;
    let runtime_payload_value: Value = serde_json::from_slice(&runtime_payload)
        .map_err(|error| format!("runtime_payload_json:{error}"))?;
    let model_id = runtime_payload_value
        .get("model_id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "runtime_payload_model_id_missing".to_string())?;
    let prompt =
        parse_ids(&optional_arg("--prompt-token-ids").unwrap_or_else(|| DEFAULT_PROMPT.into()))?;
    let expected = parse_ids(
        &optional_arg("--expected-generated-token-ids").unwrap_or_else(|| DEFAULT_EXPECTED.into()),
    )?;
    if expected.len() < 3 {
        return Err("expected_generated_tokens_requires_three_or_more".into());
    }
    let chunk_tokens = expected[..expected.len() - 1].to_vec();
    let accepted_prefix_len = optional_arg("--accepted-prefix-len")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("accepted_prefix_len_invalid:{value}:{error}"))
        })
        .transpose()?
        .unwrap_or(chunk_tokens.len());
    if accepted_prefix_len > chunk_tokens.len() {
        return Err(format!(
            "accepted_prefix_len_out_of_range:{accepted_prefix_len}:{}",
            chunk_tokens.len()
        ));
    }
    let committed_tokens = chunk_tokens[..accepted_prefix_len].to_vec();
    let continuation_token = if accepted_prefix_len < chunk_tokens.len() {
        chunk_tokens[accepted_prefix_len]
    } else {
        *expected
            .last()
            .ok_or_else(|| "continuation_token_missing".to_string())?
    };
    let partial_acceptance = accepted_prefix_len < chunk_tokens.len();

    let execution_order =
        optional_arg("--execution-order").unwrap_or_else(|| "baseline_first".into());
    let (
        baseline_sequence,
        baseline_continuation,
        baseline_wall_us,
        candidate_chunk,
        candidate_continuation,
        candidate_wall_us,
    ) = match execution_order.as_str() {
        "baseline_first" => {
            let (baseline_sequence, baseline_continuation, baseline_wall_us) = run_baseline(
                &runtime_payload,
                model_id,
                expected.len(),
                &prompt,
                &committed_tokens,
                continuation_token,
            )?;
            let (candidate_chunk, candidate_continuation, candidate_wall_us) = run_candidate(
                &runtime_payload,
                model_id,
                expected.len(),
                &prompt,
                &chunk_tokens,
                accepted_prefix_len,
                continuation_token,
            )?;
            (
                baseline_sequence,
                baseline_continuation,
                baseline_wall_us,
                candidate_chunk,
                candidate_continuation,
                candidate_wall_us,
            )
        }
        "candidate_first" => {
            let (candidate_chunk, candidate_continuation, candidate_wall_us) = run_candidate(
                &runtime_payload,
                model_id,
                expected.len(),
                &prompt,
                &chunk_tokens,
                accepted_prefix_len,
                continuation_token,
            )?;
            let (baseline_sequence, baseline_continuation, baseline_wall_us) = run_baseline(
                &runtime_payload,
                model_id,
                expected.len(),
                &prompt,
                &committed_tokens,
                continuation_token,
            )?;
            (
                baseline_sequence,
                baseline_continuation,
                baseline_wall_us,
                candidate_chunk,
                candidate_continuation,
                candidate_wall_us,
            )
        }
        _ => return Err(format!("execution_order_invalid:{execution_order}")),
    };
    let baseline_ids = baseline_sequence
        .selections
        .iter()
        .map(|selection| selection.indices.first().copied().unwrap_or(u32::MAX))
        .collect::<Vec<_>>();
    let baseline_body_submission_us = baseline_sequence
        .body
        .iter()
        .map(|receipt| receipt.elapsed_us)
        .sum::<u64>();
    let baseline_device_body_ns = baseline_sequence
        .body
        .iter()
        .map(|receipt| receipt.device_body_ns)
        .sum::<u64>();
    let candidate_verification = &candidate_chunk.verification;
    let candidate_ids = candidate_verification
        .selections
        .iter()
        .map(|selection| selection.indices.first().copied().unwrap_or(u32::MAX))
        .collect::<Vec<_>>();
    let expected_committed_ids = &expected[1..accepted_prefix_len.saturating_add(1)];
    let replay_presence_exact = if accepted_prefix_len == 0 {
        candidate_chunk.accepted_prefix_replay.is_none()
    } else if partial_acceptance {
        candidate_chunk.accepted_prefix_replay.is_some()
    } else {
        candidate_chunk.accepted_prefix_replay.is_none()
    };
    let token_ids_exact = baseline_ids == expected_committed_ids
        && candidate_ids == expected[1..]
        && replay_presence_exact
        && if accepted_prefix_len == 0 {
            true
        } else {
            candidate_chunk
                .accepted_prefix_replay
                .as_ref()
                .map(|replay| {
                    replay
                        .selections
                        .iter()
                        .map(|selection| selection.indices.first().copied().unwrap_or(u32::MAX))
                        .eq(baseline_ids.iter().copied())
                })
                .unwrap_or(!partial_acceptance)
        };
    let replay_topk_ids_exact = if accepted_prefix_len == 0 {
        replay_presence_exact && baseline_sequence.selections.is_empty()
    } else {
        candidate_chunk
            .accepted_prefix_replay
            .as_ref()
            .map(|replay| {
                replay.selections.len() == baseline_sequence.selections.len()
                    && replay
                        .selections
                        .iter()
                        .zip(&baseline_sequence.selections)
                        .all(|(candidate, baseline)| candidate.indices == baseline.indices)
            })
            .unwrap_or(!partial_acceptance)
    };
    let topk_ids_exact = if partial_acceptance {
        replay_topk_ids_exact
    } else {
        baseline_sequence.selections.len() == candidate_verification.selections.len()
            && baseline_sequence
                .selections
                .iter()
                .zip(&candidate_verification.selections)
                .all(|(baseline, candidate)| baseline.indices == candidate.indices)
    };
    let topk_values_exact = !partial_acceptance
        && baseline_sequence.selections.len() == candidate_verification.selections.len()
        && baseline_sequence
            .selections
            .iter()
            .zip(&candidate_verification.selections)
            .all(|(baseline, candidate)| {
                baseline.values.len() == candidate.values.len()
                    && baseline
                        .values
                        .iter()
                        .zip(&candidate.values)
                        .all(|(left, right)| left.to_bits() == right.to_bits())
            });
    let nonfinite_exact = if accepted_prefix_len == 0 {
        replay_presence_exact && baseline_sequence.selections.is_empty()
    } else if partial_acceptance {
        candidate_chunk
            .accepted_prefix_replay
            .as_ref()
            .is_some_and(|replay| {
                replay.selections.len() == baseline_sequence.selections.len()
                    && replay
                        .selections
                        .iter()
                        .zip(&baseline_sequence.selections)
                        .all(|(candidate, baseline)| {
                            candidate.nonfinite_count == baseline.nonfinite_count
                        })
            })
    } else {
        baseline_sequence.selections.len() == candidate_verification.selections.len()
            && baseline_sequence
                .selections
                .iter()
                .zip(&candidate_verification.selections)
                .all(|(baseline, candidate)| baseline.nonfinite_count == candidate.nonfinite_count)
    };
    let continuation_exact = baseline_continuation.selections.len() == 1
        && candidate_continuation.selections.len() == 1
        && baseline_continuation.selections[0].indices
            == candidate_continuation.selections[0].indices
        && baseline_continuation.selections[0].nonfinite_count
            == candidate_continuation.selections[0].nonfinite_count;
    let continuation_greedy_exact = baseline_continuation.selections.len() == 1
        && candidate_continuation.selections.len() == 1
        && baseline_continuation.selections[0].indices.first()
            == candidate_continuation.selections[0].indices.first()
        && baseline_continuation.selections[0].nonfinite_count
            == candidate_continuation.selections[0].nonfinite_count;
    let cache_exact = baseline_sequence.cache_rows_before == prompt.len() as u64
        && baseline_sequence.cache_rows_after
            == (prompt.len().saturating_add(committed_tokens.len())) as u64
        && candidate_verification.cache_rows_before == prompt.len() as u64
        && candidate_verification.cache_rows_after
            == (prompt.len().saturating_add(chunk_tokens.len())) as u64
        && candidate_chunk.cache_rows_after
            == (prompt.len().saturating_add(committed_tokens.len())) as u64
        && baseline_continuation.cache_rows_before == baseline_sequence.cache_rows_after
        && candidate_continuation.cache_rows_before == candidate_chunk.cache_rows_after
        && baseline_continuation.cache_rows_after == candidate_continuation.cache_rows_after;
    let maximum_topk_absolute_difference = baseline_sequence
        .selections
        .iter()
        .zip(
            candidate_chunk
                .accepted_prefix_replay
                .as_ref()
                .unwrap_or(candidate_verification)
                .selections
                .iter(),
        )
        .flat_map(|(baseline, candidate)| baseline.values.iter().zip(&candidate.values))
        .map(|(left, right)| (*left as f64 - *right as f64).abs())
        .fold(0.0f64, f64::max);
    let exact_ids =
        token_ids_exact && topk_ids_exact && nonfinite_exact && continuation_exact && cache_exact;
    let greedy_contract_exact =
        token_ids_exact && nonfinite_exact && continuation_greedy_exact && cache_exact;
    let target_wall_speedup = if partial_acceptance {
        0.0
    } else {
        ratio(
            baseline_sequence.elapsed_us,
            candidate_verification.elapsed_us,
        )
    };
    let target_wall_reduction_pct = if baseline_sequence.elapsed_us == 0 {
        0.0
    } else {
        (1.0 - candidate_verification.elapsed_us as f64 / baseline_sequence.elapsed_us as f64)
            * 100.0
    };
    let positive_wall_reduction = !partial_acceptance && target_wall_speedup > 1.0;
    let greedy_speed_claim = greedy_contract_exact && positive_wall_reduction;
    let transaction_rollback_exact = !partial_acceptance
        || (candidate_chunk.transaction_resolution.operation == "restore"
            && candidate_chunk.transaction_resolution.cache_rows_after == prompt.len() as u64
            && replay_presence_exact);
    let transactional_commit_ready = partial_acceptance && exact_ids && transaction_rollback_exact;

    Ok(json!({
        "schema_version": "lokai.qwen36.q4_cached_chunk_canary.v2",
        "ok": exact_ids,
        "status": if exact_ids { "passed_fail_closed" } else { "blocked" },
        "production_admission": false,
        "route_allowed": false,
        "speed_claim": exact_ids && positive_wall_reduction,
        "greedy_speed_claim": greedy_speed_claim,
        "decode_policy_eligibility": if exact_ids {
            "ordered_topk"
        } else if greedy_contract_exact {
            "greedy_only"
        } else {
            "none"
        },
        "transactional_commit_ready": transactional_commit_ready,
        "runtime_payload_path": runtime_payload_path,
        "runtime_payload_sha256": hex_digest(&Sha256::digest(&runtime_payload).into()),
        "model_id": model_id,
        "execution_order": execution_order,
        "prompt_token_count": prompt.len(),
        "chunk_token_ids": chunk_tokens,
        "accepted_prefix_len": accepted_prefix_len,
        "committed_token_ids": committed_tokens,
        "discarded_suffix_len": chunk_tokens.len().saturating_sub(accepted_prefix_len),
        "continuation_token_id": continuation_token,
        "baseline": {
            "generated_target_token_ids": baseline_ids,
            "target_body_executions": baseline_sequence.body.len(),
            "target_body_submission_us": baseline_body_submission_us,
            "target_device_body_ns": baseline_device_body_ns,
            "target_envelope_us": baseline_sequence.elapsed_us,
            "process_wall_us": baseline_wall_us,
            "cache_rows_before": baseline_sequence.cache_rows_before,
            "cache_rows_after": baseline_sequence.cache_rows_after,
            "kernel_launch_count": baseline_sequence.body.iter().map(|receipt| receipt.kernel_launch_count).sum::<u64>(),
            "target_trace": baseline_sequence.selections.iter().map(selection_json).collect::<Vec<_>>(),
        },
        "candidate": {
            "generated_target_token_ids": candidate_ids,
            "target_body_executions": 1,
            "target_body_elapsed_us": candidate_verification.body.elapsed_us,
            "target_device_body_ns": candidate_verification.body.device_body_ns,
            "candidate_envelope_us": candidate_verification.elapsed_us,
            "process_wall_us": candidate_wall_us,
            "cache_rows_before": candidate_verification.cache_rows_before,
            "cache_rows_after_verification": candidate_verification.cache_rows_after,
            "cache_rows_after_resolution": candidate_chunk.cache_rows_after,
            "kernel_launch_count": candidate_verification.body.kernel_launch_count,
            "component_entry_count": candidate_verification.body.component_entry_count,
            "target_trace": candidate_verification.selections.iter().map(selection_json).collect::<Vec<_>>(),
            "checkpoint": transaction_receipt_json(&candidate_chunk.checkpoint),
            "resolution": transaction_receipt_json(&candidate_chunk.transaction_resolution),
            "accepted_prefix_replay_mode": candidate_chunk.accepted_prefix_replay_mode,
            "accepted_prefix_replay": candidate_chunk.accepted_prefix_replay.as_ref().map(chunk_validation_json),
            "transaction_envelope_us": candidate_chunk.elapsed_us,
        },
        "parity": {
            "generated_token_ids_exact": token_ids_exact,
            "ordered_topk_ids_exact": topk_ids_exact,
            "topk_f32_bits_exact": topk_values_exact,
            "maximum_topk_absolute_difference": maximum_topk_absolute_difference,
            "nonfinite_counts_exact": nonfinite_exact,
            "cache_commit_exact": cache_exact,
            "accepted_prefix_replay_topk_exact": replay_topk_ids_exact,
            "transaction_rollback_exact": transaction_rollback_exact,
            "committed_prefix_continuation_exact": continuation_exact,
            "committed_prefix_continuation_greedy_exact": continuation_greedy_exact,
            "greedy_contract_exact": greedy_contract_exact,
            "baseline_continuation_trace": baseline_continuation.selections.iter().map(selection_json).collect::<Vec<_>>(),
            "candidate_continuation_trace": candidate_continuation.selections.iter().map(selection_json).collect::<Vec<_>>(),
        },
        "timing": {
            "sequential_target_envelope_us": baseline_sequence.elapsed_us,
            "chunk_target_envelope_us": candidate_verification.elapsed_us,
            "target_wall_speedup": target_wall_speedup,
            "target_wall_reduction_pct": target_wall_reduction_pct,
            "positive_wall_reduction": positive_wall_reduction,
            "sequential_target_passes": baseline_sequence.body.len(),
            "chunk_target_passes": 1,
            "target_passes_avoided_if_transaction_commits": baseline_sequence.body.len().saturating_sub(1),
        },
        "remaining_boundary": if transactional_commit_ready {
            "adaptive_proposal_acceptance_and_runtime_route_sealing"
        } else {
            "device_state_fork_and_rejected_suffix_rollback"
        },
    }))
}

#[cfg(target_os = "linux")]
fn run_baseline(
    runtime_payload: &[u8],
    model_id: &str,
    admitted_steps: usize,
    prompt: &[u32],
    chunk_tokens: &[u32],
    continuation_token: u32,
) -> Result<
    (
        Qwen35Q4CachedSequenceValidation,
        Qwen35Q4CachedSequenceValidation,
        u64,
    ),
    String,
> {
    let started = Instant::now();
    let mut session = open_session(
        runtime_payload,
        model_id,
        admitted_steps,
        "q4_cached_chunk_baseline",
    )?;
    session.execute_prompt(prompt)?;
    session.enable_decode_device_profile_for_validation()?;
    let result = if chunk_tokens.is_empty() {
        Qwen35Q4CachedSequenceValidation {
            cache_rows_before: prompt.len() as u64,
            cache_rows_after: prompt.len() as u64,
            body: Vec::new(),
            output_head: Vec::new(),
            selections: Vec::new(),
            prefix_elapsed_us: Vec::new(),
            elapsed_us: 0,
        }
    } else {
        session.execute_cached_sequence_for_validation(chunk_tokens)?
    };
    let measured_wall_us = elapsed_us(started);
    let continuation = session.execute_cached_sequence_for_validation(&[continuation_token])?;
    Ok((result, continuation, measured_wall_us))
}

#[cfg(target_os = "linux")]
fn run_candidate(
    runtime_payload: &[u8],
    model_id: &str,
    admitted_steps: usize,
    prompt: &[u32],
    chunk_tokens: &[u32],
    accepted_prefix_len: usize,
    continuation_token: u32,
) -> Result<
    (
        Qwen35Q4CachedTransactionValidation,
        Qwen35Q4CachedSequenceValidation,
        u64,
    ),
    String,
> {
    let started = Instant::now();
    let mut session = open_session(
        runtime_payload,
        model_id,
        admitted_steps,
        "q4_cached_chunk_candidate",
    )?;
    session.execute_prompt(prompt)?;
    let result = session
        .execute_cached_chunk_transaction_for_validation(chunk_tokens, accepted_prefix_len)?;
    let measured_wall_us = elapsed_us(started);
    let continuation = session.execute_cached_sequence_for_validation(&[continuation_token])?;
    Ok((result, continuation, measured_wall_us))
}

#[cfg(target_os = "linux")]
fn open_session(
    runtime_payload: &[u8],
    model_id: &str,
    admitted_steps: usize,
    stream_label: &str,
) -> Result<Qwen35Q4NativeSession, String> {
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
        "model_id": model_id,
        "backend_id": BACKEND_ID,
        "runtime_path_id": "qwen3_5_hybrid.q4.cuda.cached_chunk_canary",
        "runtime_payload_sha256": hex_digest(&payload_sha256),
    }))
    .map_err(|error| format!("phase_a_contract_serialize:{error}"))?;
    let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
    let activation = Qwen35RuntimeActivation::open(
        model_id,
        BACKEND_ID,
        1,
        &phase_a,
        phase_a_sha256,
        runtime_payload,
    )
    .map_err(|error| format!("runtime_activation:{error}"))?;
    let binding = activation
        .q4_runtime()
        .cloned()
        .ok_or_else(|| "q4_runtime_binding_missing".to_string())?;
    let body_variant = CudaQ4Q8BodyVariant::from_name(&binding.body_variant)?;
    let cache_capacity_rows = binding.cache_capacity_rows;
    let config = Qwen35Q4NativeOwnerConfig {
        primary_kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32,
        cuda_architecture: binding.cuda_architecture,
        component_artifact: binding.component_artifact,
        component_sha256: hex_digest(&binding.component_sha256),
        body_variant,
        cache_capacity_rows,
        projection_threads: binding.projection_threads,
        rope_theta: binding.rope_theta,
        top_k: binding.top_k,
        rms_epsilon: binding.rms_epsilon,
        prompt_prefill_mode: binding.prompt_prefill_mode,
        input_rms_norm_mode: binding.input_rms_norm_mode,
        attention_input_mode: binding.attention_input_mode,
        output_head_mode: binding.output_head_mode,
        stream_label: stream_label.into(),
    };
    let owner = if cache_capacity_rows > 16_384 {
        open_qwen35_q4_native_owner_32k_candidate(activation, config)?
    } else {
        open_qwen35_q4_native_owner(activation, config)?
    };
    let completion = Qwen35AdaptiveCompletionContract::from_json("{}", admitted_steps, VOCAB_SIZE)?;
    owner.into_session(completion, admitted_steps)
}

#[cfg(target_os = "linux")]
fn transaction_receipt_json(receipt: &Qwen35Q4BodyTransactionReceipt) -> Value {
    json!({
        "operation": receipt.operation,
        "cache_rows_before": receipt.cache_rows_before,
        "cache_rows_after": receipt.cache_rows_after,
        "state_copy_bytes": receipt.state_copy_bytes,
        "state_copy_count": receipt.state_copy_count,
        "state_copy_elapsed_us": receipt.state_copy_elapsed_us,
        "component_rewind_elapsed_us": receipt.component_rewind_elapsed_us,
    })
}

#[cfg(target_os = "linux")]
fn chunk_validation_json(chunk: &Qwen35Q4CachedChunkValidation) -> Value {
    json!({
        "cache_rows_before": chunk.cache_rows_before,
        "cache_rows_after": chunk.cache_rows_after,
        "elapsed_us": chunk.elapsed_us,
        "body_elapsed_us": chunk.body.elapsed_us,
        "device_body_ns": chunk.body.device_body_ns,
        "kernel_launch_count": chunk.body.kernel_launch_count,
        "component_entry_count": chunk.body.component_entry_count,
        "target_trace": chunk.selections.iter().map(selection_json).collect::<Vec<_>>(),
    })
}

#[cfg(target_os = "linux")]
fn selection_json(selection: &lokai_backend_cuda::q4_token_io_session::Q4TokenSelection) -> Value {
    json!({
        "token_id": selection.indices.first().copied(),
        "topk_ids": selection.indices,
        "topk_value_bits": selection.values.iter().map(|value| format!("{:08x}", value.to_bits())).collect::<Vec<_>>(),
        "nonfinite_count": selection.nonfinite_count,
    })
}

#[cfg(target_os = "linux")]
fn parse_ids(raw: &str) -> Result<Vec<u32>, String> {
    let values = raw
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| {
            value
                .parse::<u32>()
                .map_err(|error| format!("token_id_invalid:{value}:{error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.is_empty() {
        return Err("token_ids_empty".into());
    }
    Ok(values)
}

#[cfg(target_os = "linux")]
fn required_arg(flag: &str) -> Result<String, String> {
    optional_arg(flag).ok_or_else(|| format!("missing_argument:{flag}"))
}

#[cfg(target_os = "linux")]
fn optional_arg(flag: &str) -> Option<String> {
    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == flag {
            return args.next();
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().try_into().unwrap_or(u64::MAX)
}

#[cfg(target_os = "linux")]
fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

#[cfg(target_os = "linux")]
fn hex_digest(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}
