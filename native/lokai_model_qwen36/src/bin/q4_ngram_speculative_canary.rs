//! Persistent prompt-lookup speculation A/B for the modular Qwen Q4 spine.

#[cfg(target_os = "linux")]
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    open_qwen35_q4_native_owner, open_qwen35_q4_native_owner_32k_candidate,
    NgramPromptLookupConfig, Qwen35AdaptiveCompletionContract, Qwen35Q4NativeOwnerConfig,
    Qwen35Q4NativeSession, Qwen35Q4SessionExecution, Qwen35RuntimeActivation,
    QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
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

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q4_ngram_speculative_canary_requires_linux_cuda");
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
            if receipt.get("ok").and_then(Value::as_bool) != Some(true) {
                std::process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("q4_ngram_speculative_canary_failed:{error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<Value, String> {
    let runtime_payload_path = PathBuf::from(required_arg("--runtime-payload")?);
    let runtime_payload =
        fs::read(&runtime_payload_path).map_err(|error| format!("runtime_payload_read:{error}"))?;
    let payload: Value = serde_json::from_slice(&runtime_payload)
        .map_err(|error| format!("runtime_payload_json:{error}"))?;
    let model_id = payload
        .get("model_id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "runtime_payload_model_id_missing".to_string())?;
    let prompt =
        parse_ids(&optional_arg("--prompt-token-ids").unwrap_or_else(|| DEFAULT_PROMPT.into()))?;
    let decode_steps = parse_usize("--decode-steps", 64)?;
    let config = NgramPromptLookupConfig {
        minimum_match_tokens: parse_usize("--minimum-match-tokens", 16)?,
        maximum_match_tokens: parse_usize("--maximum-match-tokens", 24)?,
        maximum_draft_tokens: parse_usize("--maximum-draft-tokens", 3)?,
        minimum_draft_tokens: parse_usize("--minimum-draft-tokens", 2)?,
    }
    .validate()?;
    let warmup_routes = optional_arg("--warmup-routes")
        .map(|value| match value.as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(format!("warmup_routes_invalid:{value}")),
        })
        .transpose()?
        .unwrap_or(false);
    if warmup_routes {
        execute_arm(&runtime_payload, model_id, &prompt, decode_steps, None)?;
        execute_arm(
            &runtime_payload,
            model_id,
            &prompt,
            decode_steps,
            Some(config),
        )?;
    }
    let execution_order =
        optional_arg("--execution-order").unwrap_or_else(|| "baseline_first".into());
    let (baseline, candidate) = match execution_order.as_str() {
        "baseline_first" => (
            execute_arm(&runtime_payload, model_id, &prompt, decode_steps, None)?,
            execute_arm(
                &runtime_payload,
                model_id,
                &prompt,
                decode_steps,
                Some(config),
            )?,
        ),
        "candidate_first" => {
            let candidate = execute_arm(
                &runtime_payload,
                model_id,
                &prompt,
                decode_steps,
                Some(config),
            )?;
            let baseline = execute_arm(&runtime_payload, model_id, &prompt, decode_steps, None)?;
            (baseline, candidate)
        }
        _ => return Err(format!("execution_order_invalid:{execution_order}")),
    };

    let token_ids_exact =
        baseline.execution.generated_token_ids == candidate.execution.generated_token_ids;
    let first_token_mismatch = baseline
        .execution
        .generated_token_ids
        .iter()
        .zip(&candidate.execution.generated_token_ids)
        .position(|(left, right)| left != right)
        .or_else(|| {
            (baseline.execution.generated_token_ids.len()
                != candidate.execution.generated_token_ids.len())
            .then_some(
                baseline
                    .execution
                    .generated_token_ids
                    .len()
                    .min(candidate.execution.generated_token_ids.len()),
            )
        });
    let ordered_topk_ids_exact = baseline.execution.token_trace.len()
        == candidate.execution.token_trace.len()
        && baseline
            .execution
            .token_trace
            .iter()
            .zip(&candidate.execution.token_trace)
            .all(|(left, right)| left.topk_ids == right.topk_ids);
    let nonfinite_exact = baseline.execution.token_trace.len()
        == candidate.execution.token_trace.len()
        && baseline
            .execution
            .token_trace
            .iter()
            .zip(&candidate.execution.token_trace)
            .all(|(left, right)| left.nonfinite_count == right.nonfinite_count);
    let candidate_stats = candidate
        .execution
        .receipt
        .get("ngram_speculative_decode")
        .cloned()
        .unwrap_or(Value::Null);
    let proposal_attempts = candidate_stats
        .get("proposal_attempts")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let target_passes_avoided = candidate_stats
        .get("target_passes_avoided")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let speedup = ratio(baseline.decode_us, candidate.decode_us);
    let ok = token_ids_exact
        && ordered_topk_ids_exact
        && nonfinite_exact
        && proposal_attempts > 0
        && target_passes_avoided > 0
        && candidate.decode_us < baseline.decode_us;

    Ok(json!({
        "schema_version": "lokai.qwen35.q4_ngram_speculative_canary.v1",
        "ok": ok,
        "model_id": model_id,
        "execution_order": execution_order,
        "prompt_tokens": prompt.len(),
        "decode_steps": decode_steps,
        "warmup_routes": warmup_routes,
        "config": {
            "minimum_match_tokens": config.minimum_match_tokens,
            "maximum_match_tokens": config.maximum_match_tokens,
            "minimum_draft_tokens": config.minimum_draft_tokens,
            "maximum_draft_tokens": config.maximum_draft_tokens,
        },
        "gates": {
            "token_ids_exact": token_ids_exact,
            "ordered_topk_ids_exact": ordered_topk_ids_exact,
            "nonfinite_counts_exact": nonfinite_exact,
            "proposal_attempted": proposal_attempts > 0,
            "target_pass_avoided": target_passes_avoided > 0,
            "complete_decode_wall_positive": candidate.decode_us < baseline.decode_us,
        },
        "performance": {
            "baseline_prompt_us": baseline.prompt_us,
            "candidate_prompt_us": candidate.prompt_us,
            "baseline_decode_us": baseline.decode_us,
            "candidate_decode_us": candidate.decode_us,
            "decode_speedup": speedup,
            "decode_wall_reduction_pct": reduction_pct(baseline.decode_us, candidate.decode_us),
            "baseline_total_us": baseline.total_us,
            "candidate_total_us": candidate.total_us,
        },
        "generated_token_sha256": sha256_u32(&baseline.execution.generated_token_ids),
        "generated_token_ids": baseline.execution.generated_token_ids,
        "candidate_generated_token_sha256": sha256_u32(&candidate.execution.generated_token_ids),
        "candidate_generated_token_ids": candidate.execution.generated_token_ids,
        "first_token_mismatch": first_token_mismatch,
        "candidate_speculation": candidate_stats,
        "production_admission": false,
    }))
}

#[cfg(target_os = "linux")]
struct Arm {
    execution: Qwen35Q4SessionExecution,
    prompt_us: u64,
    decode_us: u64,
    total_us: u64,
}

#[cfg(target_os = "linux")]
fn execute_arm(
    runtime_payload: &[u8],
    model_id: &str,
    prompt: &[u32],
    decode_steps: usize,
    config: Option<NgramPromptLookupConfig>,
) -> Result<Arm, String> {
    let total_started = Instant::now();
    let mut session = open_session(
        runtime_payload,
        model_id,
        decode_steps,
        if config.is_some() {
            "q4_ngram_speculative_candidate"
        } else {
            "q4_ngram_speculative_baseline"
        },
    )?;
    let prompt_started = Instant::now();
    session.execute_prompt(prompt)?;
    let prompt_us = elapsed_us(prompt_started);
    let decode_started = Instant::now();
    if let Some(config) = config {
        session.execute_ngram_speculative_decode_for_validation(
            config,
            lokai_model_qwen36::Qwen35Q4CachedDecodeMode::Q8,
        )?;
    } else {
        session.execute_adaptive_decode()?;
    }
    let decode_us = elapsed_us(decode_started);
    Ok(Arm {
        execution: session.finish(),
        prompt_us,
        decode_us,
        total_us: elapsed_us(total_started),
    })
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
        "runtime_path_id": "qwen3_5_hybrid.q4.cuda.ngram_speculative_canary",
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
        cuda_architecture: binding.cuda_architecture,
        component_artifact: binding.component_artifact,
        component_sha256: hex_digest(&binding.component_sha256),
        body_variant,
        cache_capacity_rows,
        primary_kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32,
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
fn parse_usize(flag: &str, default: usize) -> Result<usize, String> {
    optional_arg(flag)
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("{flag}_invalid:{value}:{error}"))
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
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
fn reduction_pct(control: u64, candidate: u64) -> f64 {
    if control == 0 {
        0.0
    } else {
        (control as f64 - candidate as f64) * 100.0 / control as f64
    }
}

#[cfg(target_os = "linux")]
fn sha256_u32(values: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    hex_digest(&hasher.finalize().into())
}

#[cfg(target_os = "linux")]
fn hex_digest(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}
