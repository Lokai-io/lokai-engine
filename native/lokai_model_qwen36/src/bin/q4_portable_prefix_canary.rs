//! F32 exact and BF16 transport prefix-state round-trip experiments for Qwen Q4.
#![recursion_limit = "256"]

#[cfg(target_os = "linux")]
use lokai_backend_cuda::kv_cache_dtype::KvCacheDtype;
#[cfg(target_os = "linux")]
use lokai_backend_cuda::q4_q8_body_source::CudaQ4Q8BodyVariant;
#[cfg(target_os = "linux")]
use lokai_backend_cuda::q4_token_io_session::Q4TokenSelection;
#[cfg(target_os = "linux")]
use lokai_model_qwen36::{
    open_qwen35_q4_native_owner, open_qwen35_q4_native_owner_32k_candidate,
    Qwen35AdaptiveCompletionContract, Qwen35Q4NativeOwnerConfig, Qwen35Q4NativeSession,
    Qwen35Q4PortablePrefixStateCheckpoint, Qwen35RuntimeActivation,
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
const MODEL_ID: &str = "qwen3_8_27b_q4_k_pure";
#[cfg(target_os = "linux")]
const BACKEND_ID: &str = "cuda";
#[cfg(target_os = "linux")]
const VOCAB_SIZE: usize = 248_320;
#[cfg(target_os = "linux")]
const DEFAULT_PROMPT: &str = "248045,846,198,15666,440,6681,799,11316,25,15451,369,42371,11,799,207853,314,10679,466,799,207853,314,54020,11,321,3069,30,248046,198,248045,74455,198,248068,271,248069,271";
#[cfg(target_os = "linux")]
const DEFAULT_CONTINUATION: u32 = 6651;

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("q4_portable_prefix_canary_requires_linux_cuda");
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
            if receipt["ok"].as_bool() != Some(true) {
                std::process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("q4_portable_prefix_canary_failed:{error}");
            std::process::exit(2);
        }
    }
}

#[cfg(target_os = "linux")]
fn run() -> Result<Value, String> {
    let runtime_payload_path = PathBuf::from(required_arg("--runtime-payload")?);
    let shard_directory = PathBuf::from(required_arg("--shard-directory")?);
    let explicit_prompt = optional_arg("--prompt-token-ids");
    let prompt_file = optional_arg("--prompt-token-file");
    let storage_dtype = match optional_arg("--kv-storage-dtype")
        .as_deref()
        .unwrap_or("f32")
    {
        "f32" => KvCacheDtype::F32,
        "bf16" => KvCacheDtype::Bf16,
        other => return Err(format!("kv_storage_dtype_invalid:{other}")),
    };
    let page_rows = optional_arg("--kv-page-rows")
        .unwrap_or_else(|| "4096".into())
        .parse::<u64>()
        .map_err(|error| format!("kv_page_rows_invalid:{error}"))?;
    let decode_steps = optional_arg("--decode-steps")
        .unwrap_or_else(|| "1".into())
        .parse::<usize>()
        .map_err(|error| format!("decode_steps_invalid:{error}"))?;
    if decode_steps == 0 || page_rows == 0 {
        return Err("decode_steps_and_page_rows_must_be_positive".into());
    }
    let repeat_count = optional_arg("--repeat-count")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("repeat_count_invalid:{value}:{error}"))
        })
        .transpose()?;
    if [
        explicit_prompt.is_some(),
        repeat_count.is_some(),
        prompt_file.is_some(),
    ]
    .iter()
    .filter(|present| **present)
    .count()
        > 1
    {
        return Err("prompt_sources_are_mutually_exclusive".into());
    }
    let mut prompt = if let Some(path) = &prompt_file {
        let ids: Vec<u32> = serde_json::from_slice(
            &fs::read(path).map_err(|error| format!("prompt_file_read:{error}"))?,
        )
        .map_err(|error| format!("prompt_file_decode:{error}"))?;
        if ids.len() < 2 || ids.iter().any(|id| *id as usize >= VOCAB_SIZE) {
            return Err("prompt_file_ids_invalid".into());
        }
        ids
    } else if let Some(count) = repeat_count {
        let token_id = optional_arg("--repeat-token-id")
            .map(|value| {
                value
                    .parse::<u32>()
                    .map_err(|error| format!("repeat_token_invalid:{value}:{error}"))
            })
            .transpose()?
            .unwrap_or(198);
        if count == 0 || token_id as usize >= VOCAB_SIZE {
            return Err("repeat_prompt_empty_or_out_of_range".into());
        }
        vec![token_id; count]
    } else {
        parse_ids(&explicit_prompt.unwrap_or_else(|| DEFAULT_PROMPT.into()))?
    };
    let cache_capacity_rows = optional_arg("--cache-capacity-rows")
        .map(|value| {
            value
                .parse::<u64>()
                .map_err(|error| format!("cache_capacity_rows_invalid:{value}:{error}"))
        })
        .transpose()?;
    let file_continuation = if prompt_file.is_some() {
        prompt.pop()
    } else {
        None
    };
    let continuation = optional_arg("--continuation-token-id")
        .map(|value| {
            value
                .parse::<u32>()
                .map_err(|error| format!("continuation_token_invalid:{value}:{error}"))
        })
        .transpose()?
        .or(file_continuation)
        .unwrap_or(DEFAULT_CONTINUATION);
    if continuation as usize >= VOCAB_SIZE {
        return Err("continuation_token_out_of_range".into());
    }
    if shard_directory.exists() {
        return Err(format!(
            "shard_directory_must_not_exist:{}",
            shard_directory.display()
        ));
    }
    let shard_parent = shard_directory
        .parent()
        .ok_or_else(|| "shard_directory_parent_missing".to_string())?;
    fs::create_dir_all(shard_parent).map_err(|error| {
        format!(
            "shard_directory_parent_create:{}:{error}",
            shard_parent.display()
        )
    })?;
    let runtime_payload = fs::read(&runtime_payload_path).map_err(|error| {
        format!(
            "runtime_payload_read:{}:{error}",
            runtime_payload_path.display()
        )
    })?;

    let baseline_open_started = Instant::now();
    let mut baseline = open_session(
        &runtime_payload,
        "q4_portable_prefix_baseline",
        cache_capacity_rows,
    )?;
    let baseline_open_us = elapsed_us(baseline_open_started);
    let prompt_started = Instant::now();
    baseline.execute_prompt_with_progress(&prompt, |progress| {
        eprintln!(
            "q4_portable_prefix_canary_progress:{}",
            json!({
                "stage": "prefill",
                "chunk_index": progress.chunk_index,
                "chunk_count": progress.chunk_count,
                "chunk_rows": progress.chunk_rows,
                "completed_rows": progress.completed_rows,
                "total_rows": progress.total_rows,
                "cache_rows_after": progress.cache_rows_after,
                "elapsed_us": progress.elapsed_us,
            })
        );
    })?;
    let prompt_us = elapsed_us(prompt_started);
    let baseline_prefill_engine = baseline.receipt()["prompt_prefill_engine"].clone();
    let capture_started = Instant::now();
    let (checkpoint, capture_receipt) = baseline
        .capture_portable_prefix_state_with_dtype_for_validation(storage_dtype, page_rows)?;
    let capture_us = elapsed_us(capture_started);
    let write_started = Instant::now();
    let shard_manifest = checkpoint.write_shard_directory(&shard_directory)?;
    let write_us = elapsed_us(write_started);
    let checkpoint_identity = checkpoint.identity_sha256_hex();
    drop(checkpoint);

    let baseline_continuation_started = Instant::now();
    let baseline_result = baseline.execute_cached_sequence_for_validation(&[continuation])?;
    let baseline_continuation_us = elapsed_us(baseline_continuation_started);
    let baseline_hidden = baseline.body().materialize_final_hidden_for_validation()?;
    let baseline_selection = baseline_result
        .selections
        .first()
        .ok_or_else(|| "baseline_selection_missing".to_string())?
        .clone();
    let (baseline_ids, baseline_nonfinite) =
        decode_greedy(&mut baseline, &baseline_selection, decode_steps)?;
    let baseline_decode_us = elapsed_us(baseline_continuation_started);
    let baseline_final_rows = baseline.cache_rows();
    drop(baseline);

    let read_started = Instant::now();
    let restored_checkpoint =
        Qwen35Q4PortablePrefixStateCheckpoint::read_shard_directory(&shard_directory)?;
    let read_us = elapsed_us(read_started);
    let restored_identity = restored_checkpoint.identity_sha256_hex();
    let restored_open_started = Instant::now();
    let mut restored = open_session(
        &runtime_payload,
        "q4_portable_prefix_restored",
        cache_capacity_rows,
    )?;
    let restored_open_us = elapsed_us(restored_open_started);
    let restore_started = Instant::now();
    let restore_receipt = restored.restore_portable_prefix_state_with_page_rows_for_validation(
        &restored_checkpoint,
        &prompt,
        page_rows,
    )?;
    let restore_us = elapsed_us(restore_started);
    let restored_continuation_started = Instant::now();
    let restored_result = restored.execute_cached_sequence_for_validation(&[continuation])?;
    let restored_continuation_us = elapsed_us(restored_continuation_started);
    let restored_hidden = restored.body().materialize_final_hidden_for_validation()?;
    let restored_selection = restored_result
        .selections
        .first()
        .ok_or_else(|| "restored_selection_missing".to_string())?;
    let (restored_ids, restored_nonfinite) =
        decode_greedy(&mut restored, restored_selection, decode_steps)?;
    let restored_decode_us = elapsed_us(restored_continuation_started);

    let hidden_exact = f32_bits_exact(&baseline_hidden, &restored_hidden);
    let selection_exact = selection_bits_exact(&baseline_selection, restored_selection);
    let identity_exact = checkpoint_identity == restored_identity;
    let cache_rows_exact = baseline_result.cache_rows_before == restored_result.cache_rows_before
        && baseline_result.cache_rows_after == restored_result.cache_rows_after;
    let output_ids_exact = baseline_ids == restored_ids;
    let finite = baseline_nonfinite == 0
        && restored_nonfinite == 0
        && baseline_hidden
            .iter()
            .chain(&restored_hidden)
            .all(|value| value.is_finite());
    let ok = identity_exact
        && cache_rows_exact
        && finite
        && (storage_dtype != KvCacheDtype::F32
            || (hidden_exact && selection_exact && output_ids_exact));
    Ok(json!({
        "schema_version": "lokai.qwen35.q4_portable_prefix_canary.v1",
        "ok": ok,
        "kv_storage_dtype": storage_dtype.name(),
        "active_device_kv_dtype": optional_arg("--primary-kv-dtype").unwrap_or_else(|| "f32".into()),
        "kv_page_rows": page_rows,
        "quality_qualified": false,
        "output_ids_exact": output_ids_exact,
        "baseline_token_ids": baseline_ids,
        "restored_token_ids": restored_ids,
        "baseline_nonfinite_count": baseline_nonfinite,
        "restored_nonfinite_count": restored_nonfinite,
        "baseline_final_cache_rows": baseline_final_rows,
        "restored_final_cache_rows": restored.cache_rows(),
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "prompt_tokens": prompt.len(),
        "cache_capacity_rows": cache_capacity_rows,
        "continuation_token_id": continuation,
        "checkpoint_identity_sha256": checkpoint_identity,
        "restored_identity_sha256": restored_identity,
        "identity_exact": identity_exact,
        "hidden_exact_f32_bits": hidden_exact,
        "hidden_value_count": baseline_hidden.len(),
        "baseline_hidden_sha256": f32_sha256(&baseline_hidden),
        "restored_hidden_sha256": f32_sha256(&restored_hidden),
        "selection_exact_bits": selection_exact,
        "cache_rows_exact": cache_rows_exact,
        "baseline_selection": selection_json(&baseline_selection),
        "restored_selection": selection_json(restored_selection),
        "baseline_cache_rows": {
            "before": baseline_result.cache_rows_before,
            "after": baseline_result.cache_rows_after,
        },
        "restored_cache_rows": {
            "before": restored_result.cache_rows_before,
            "after": restored_result.cache_rows_after,
        },
        "capture_receipt": capture_receipt,
        "shard_manifest": shard_manifest,
        "restore_receipt": restore_receipt,
        "timing_us": {
            "baseline_open": baseline_open_us,
            "prompt": prompt_us,
            "capture_host": capture_us,
            "write_shard": write_us,
            "baseline_continuation": baseline_continuation_us,
            "read_shard": read_us,
            "restored_open": restored_open_us,
            "restore_host": restore_us,
            "restored_continuation": restored_continuation_us,
            "baseline_decode_total": baseline_decode_us,
            "restored_decode_total": restored_decode_us,
        },
        "prefill_engine": baseline_prefill_engine,
        "process_local_addresses_serialized": false,
        "immutable_model_sources_included": false,
        "production_admission": false,
        "exact_paged_attention_qualified": false,
        "python_used": false,
        "torch_used": false,
        "monolith_callback": false,
    }))
}

#[cfg(target_os = "linux")]
fn decode_greedy(
    session: &mut Qwen35Q4NativeSession,
    first: &Q4TokenSelection,
    steps: usize,
) -> Result<(Vec<u32>, u64), String> {
    let mut selection = first.clone();
    let mut ids = Vec::new();
    let mut nonfinite = 0u64;
    let started = Instant::now();
    for index in 0..steps {
        nonfinite += selection.nonfinite_count;
        let id = *selection
            .indices
            .first()
            .ok_or_else(|| "decode_selection_empty".to_string())?;
        ids.push(id);
        if ids.len() % 128 == 0 {
            eprintln!(
                "q4_portable_prefix_canary_progress:{}",
                json!({
                    "stage": "decode", "completed_tokens": ids.len(),
                    "cache_rows": session.cache_rows(), "elapsed_us": elapsed_us(started),
                })
            );
        }
        if matches!(id, 248044 | 248046) || index + 1 == steps {
            break;
        }
        let next = session.execute_cached_sequence_for_validation(&[id])?;
        selection = next
            .selections
            .into_iter()
            .next()
            .ok_or_else(|| "decode_result_empty".to_string())?;
    }
    Ok((ids, nonfinite))
}

#[cfg(target_os = "linux")]
fn open_session(
    runtime_payload: &[u8],
    stream_label: &str,
    requested_cache_capacity_rows: Option<u64>,
) -> Result<Qwen35Q4NativeSession, String> {
    let payload_sha256: [u8; 32] = Sha256::digest(runtime_payload).into();
    let phase_a = serde_json::to_vec(&json!({
        "schema_version": QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
        "model_id": MODEL_ID,
        "backend_id": BACKEND_ID,
        "runtime_path_id": "qwen3_5_hybrid.q4.cuda.portable_prefix_canary",
        "runtime_payload_sha256": hex_digest(&payload_sha256),
    }))
    .map_err(|error| format!("phase_a_contract_serialize:{error}"))?;
    let phase_a_sha256: [u8; 32] = Sha256::digest(&phase_a).into();
    let activation = Qwen35RuntimeActivation::open(
        MODEL_ID,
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
    let cache_capacity_rows = requested_cache_capacity_rows.unwrap_or(binding.cache_capacity_rows);
    let config = Qwen35Q4NativeOwnerConfig {
        primary_kv_dtype: match optional_arg("--primary-kv-dtype")
            .as_deref()
            .unwrap_or("f32")
        {
            "f32" => KvCacheDtype::F32,
            "bf16" => KvCacheDtype::Bf16,
            other => return Err(format!("primary_kv_dtype_invalid:{other}")),
        },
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
    let owner = if cache_capacity_rows == 32_768 {
        open_qwen35_q4_native_owner_32k_candidate(activation, config)?
    } else {
        open_qwen35_q4_native_owner(activation, config)?
    };
    let completion = Qwen35AdaptiveCompletionContract::from_json("{}", 1, VOCAB_SIZE)?;
    owner.into_session(completion, 1)
}

#[cfg(target_os = "linux")]
fn selection_bits_exact(left: &Q4TokenSelection, right: &Q4TokenSelection) -> bool {
    left.indices == right.indices
        && left.nonfinite_count == right.nonfinite_count
        && f32_bits_exact(&left.values, &right.values)
}

#[cfg(target_os = "linux")]
fn f32_bits_exact(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

#[cfg(target_os = "linux")]
fn f32_sha256(values: &[f32]) -> String {
    let mut digest = Sha256::new();
    for value in values {
        digest.update(value.to_bits().to_le_bytes());
    }
    hex_digest(&digest.finalize())
}

#[cfg(target_os = "linux")]
fn selection_json(selection: &Q4TokenSelection) -> Value {
    json!({
        "token_id": selection.indices.first().copied(),
        "topk_ids": selection.indices,
        "topk_value_bits": selection
            .values
            .iter()
            .map(|value| format!("{:08x}", value.to_bits()))
            .collect::<Vec<_>>(),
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
    if values.is_empty() || values.iter().any(|value| *value as usize >= VOCAB_SIZE) {
        return Err("token_ids_empty_or_out_of_range".into());
    }
    Ok(values)
}

#[cfg(target_os = "linux")]
fn required_arg(name: &str) -> Result<String, String> {
    optional_arg(name).ok_or_else(|| format!("missing_argument:{name}"))
}

#[cfg(target_os = "linux")]
fn optional_arg(name: &str) -> Option<String> {
    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == name {
            return args.next();
        }
        if let Some(value) = argument.strip_prefix(&format!("{name}=")) {
            return Some(value.to_string());
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().try_into().unwrap_or(u64::MAX)
}

#[cfg(target_os = "linux")]
fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
