//! Independently linked protected Q4/Q8 CUDA FFN component.
//!
//! This private component ABI is consumed beneath a Lokai whole-session
//! runtime module. Opaque process-local CUDA handles and addresses must never
//! enter an ASR plan or persisted receipt.

use lokai_backend_cuda::q4_block_tail_contract::*;
use lokai_backend_cuda::q4_block_tail_session_contract::*;
use lokai_backend_cuda::q4_ffn_body_contract::*;
use lokai_backend_cuda::q4_full_block_session_contract::*;
use lokai_backend_cuda::q4_linear_block_session_contract::*;
use lokai_backend_cuda::q4_prompt_batch_contract::*;
use lokai_backend_cuda::q4_prompt_body_contract::*;
#[cfg(target_os = "linux")]
use lokai_backend_cuda::q4_q8_body_source::{projection_source_sha256, CudaQ4Q8BodyVariant};
use lokai_backend_cuda::q4_row_set_body_contract::*;
use lokai_backend_cuda::q4_token_body_contract::*;
use std::mem::size_of;
#[cfg(target_os = "linux")]
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

#[cfg(any(target_os = "linux", test))]
mod session_resources;

#[cfg(target_os = "linux")]
use sha2::{Digest, Sha256};

const MODULE_ID: &[u8] = b"lokai.backend.cuda.q4_ffn_body.v1";
const BLOCK_TAIL_MODULE_ID: &[u8] = b"lokai.backend.cuda.q4_block_tail.v1";
const BLOCK_TAIL_SESSION_MODULE_ID: &[u8] = b"lokai.backend.cuda.q4_block_tail_session.v1";
const FULL_BLOCK_SESSION_MODULE_ID: &[u8] = b"lokai.backend.cuda.q4_full_block_session.v1";
const LINEAR_BLOCK_SESSION_MODULE_ID: &[u8] = b"lokai.backend.cuda.q4_linear_block_session.v1";
const TOKEN_BODY_MODULE_ID: &[u8] = b"lokai.backend.cuda.q4_token_body.v1";
const PROMPT_BODY_MODULE_ID: &[u8] = b"lokai.backend.cuda.q4_prompt_body.v1";
const ROW_SET_BODY_MODULE_ID: &[u8] = b"lokai.backend.cuda.q4_row_set_body.v1";

#[cfg(target_os = "linux")]
const Q4_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF: u32 =
    lokai_backend_cuda::qwen35_full_attention_runtime::QWEN35_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF;

#[cfg(target_os = "linux")]
fn q4_full_attention_numeric_policy() -> u32 {
    static POLICY: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *POLICY.get_or_init(|| {
        let source_parallel = matches!(
            std::env::var("LOKAI_ENGINE_CUDA_Q4_FULL_ATTENTION_SOURCE_PARALLEL_DOT")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        );
        Q4_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF
            | if source_parallel {
                lokai_backend_cuda::qwen35_full_attention_runtime::QWEN35_FULL_ATTENTION_NUMERIC_POLICY_SOURCE_PARALLEL_DOT
            } else {
                0
            }
    })
}

#[cfg(target_os = "linux")]
fn exact_stage_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("LOKAI_Q4_EXACT_STAGE_TRACE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

#[cfg(target_os = "linux")]
fn q4_decode_bf16_gemm_attention_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_DECODE_BF16_GEMM_ATTENTION")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

fn q4_decode_bf16_gemm_attention_capacity_rows(
    logical_capacity_rows: usize,
    prefix_rows: usize,
    adaptive: bool,
    quantum_rows: usize,
) -> Result<usize, i32> {
    if logical_capacity_rows == 0
        || prefix_rows == 0
        || prefix_rows > logical_capacity_rows
        || (adaptive && quantum_rows == 0)
    {
        return Err(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
    }
    if !adaptive {
        return Ok(logical_capacity_rows);
    }
    let rounded = prefix_rows
        .div_ceil(quantum_rows)
        .checked_mul(quantum_rows)
        .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    Ok(rounded.min(logical_capacity_rows).max(prefix_rows))
}

#[cfg(target_os = "linux")]
fn q4_decode_bf16_gemm_attention_adaptive_capacity_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_DECODE_BF16_GEMM_ATTENTION_ADAPTIVE_CAPACITY")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_decode_bf16_gemm_attention_capacity_quantum_rows() -> usize {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_DECODE_BF16_GEMM_ATTENTION_CAPACITY_QUANTUM_ROWS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| (256..=65_536).contains(value))
        .unwrap_or(4_096)
}

#[cfg(target_os = "linux")]
fn fused_norm_q8_requantize_enabled() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_FUSED_NORM_Q8_REQUANTIZE")
        .ok()
        .is_some_and(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
}

#[cfg(target_os = "linux")]
fn q4_prompt_fused_post_norm_q8_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_FUSED_POST_NORM_Q8")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_fused_down_residual_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_FUSED_DOWN_RESIDUAL")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_row_set_device_profile_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_ROW_SET_DEVICE_PROFILE")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_grouped_full_attention_rows4_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_GROUPED_FULL_ATTENTION_ROWS4")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_batch_full_attention_rows4_requested() -> bool {
    std::env::var("LOKAI_Q4_ROW_SET_BATCHED_PROMPT_FULL_ATTENTION_ROWS4")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_multimodal_full_attention_rows4_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_MULTIMODAL_FULL_ATTENTION_ROWS4")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn parse_q4_prompt_expanded_source_cache_mb(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0)
        .min(4 * 1024)
}

#[cfg(target_os = "linux")]
fn q4_prompt_expanded_source_cache_requested() -> bool {
    parse_q4_prompt_expanded_source_cache_mb(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_EXPANDED_SOURCE_CACHE_MB")
            .ok()
            .as_deref(),
    ) > 0
}

#[cfg(target_os = "linux")]
fn q4_prompt_tiled_full_attention_rows4_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_ROWS4")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_tiled_bf16_gemm_attention_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_BF16_GEMM_ATTENTION")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_linear_recurrent_parallel_state_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_LINEAR_RECURRENT_PARALLEL_STATE")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_linear_recurrent_tiled_output_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_LINEAR_RECURRENT_TILED_OUTPUT")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_tiled_bf16_gemm_attention_min_rows() -> usize {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_BF16_GEMM_ATTENTION_MIN_ROWS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(128)
        .clamp(1, Q4_PROMPT_BODY_MAX_ROWS as usize)
}

#[cfg(target_os = "linux")]
fn q4_prompt_tiled_full_attention_warp8_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_WARP8")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn q4_prompt_tiled_full_attention_gqa3_requested() -> bool {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_GQA3")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

#[cfg(target_os = "linux")]
fn parse_q4_prompt_tiled_full_attention_group_heads(
    raw: Option<&str>,
    legacy_gqa3_requested: bool,
) -> Result<usize, i32> {
    let Some(raw) = raw else {
        return Ok(if legacy_gqa3_requested { 3 } else { 1 });
    };
    let group_heads = raw
        .trim()
        .parse::<usize>()
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    if !matches!(group_heads, 1..=3) || (legacy_gqa3_requested && group_heads != 3) {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    Ok(group_heads)
}

#[cfg(target_os = "linux")]
fn parse_q4_prompt_tiled_full_attention_query_rows(raw: Option<&str>) -> Result<usize, i32> {
    let query_rows = raw
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.parse::<usize>())
        .transpose()
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?
        .unwrap_or(1);
    if !matches!(query_rows, 1 | 2) {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    Ok(query_rows)
}

#[cfg(target_os = "linux")]
fn parse_q4_prompt_full_attention_tile_rows(raw: Option<&str>) -> Result<usize, i32> {
    let Some(raw) = raw else {
        return Ok(4);
    };
    let rows = raw
        .trim()
        .parse::<usize>()
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    if !(4..=Q4_PROMPT_BODY_MAX_ROWS as usize).contains(&rows) || !rows.is_power_of_two() {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    Ok(rows)
}

#[cfg(target_os = "linux")]
fn q4_prompt_full_attention_tile_rows() -> Result<usize, i32> {
    let raw = std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_FULL_ATTENTION_TILE_ROWS").ok();
    parse_q4_prompt_full_attention_tile_rows(raw.as_deref())
}

#[cfg(target_os = "linux")]
const fn q4_prompt_grouped_full_attention_tile_rows_admitted(tile_rows: usize) -> bool {
    matches!(tile_rows, 256 | 512)
}

#[cfg(target_os = "linux")]
fn q4_prompt_tiled_full_attention_groups(
    rows: usize,
    requested: bool,
    handles_available: bool,
) -> Result<Option<(usize, usize)>, i32> {
    if !requested {
        return Ok(None);
    }
    if rows < 4 {
        return Ok(None);
    }
    if !handles_available {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let tile_rows = q4_prompt_full_attention_tile_rows()?;
    Ok(Some((rows / tile_rows, tile_rows)))
}

#[cfg(target_os = "linux")]
const Q4_PROMPT_DEVICE_APPEND_ROWS_PER_LAUNCH: usize = 256;

#[cfg(target_os = "linux")]
fn q4_prompt_tiled_full_attention_launch_count(rows: usize, tile_rows: usize) -> Result<u64, i32> {
    if rows == 0 || tile_rows < 4 {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let full_tiles = rows / tile_rows;
    let tail_rows = rows % tile_rows;
    let launches_for_rows = |segment_rows: usize| {
        1usize.saturating_add(segment_rows.div_ceil(Q4_PROMPT_DEVICE_APPEND_ROWS_PER_LAUNCH))
    };
    let launches = full_tiles
        .checked_mul(launches_for_rows(tile_rows))
        .and_then(|value| {
            value.checked_add(if tail_rows > 0 {
                launches_for_rows(tail_rows)
            } else {
                0
            })
        })
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    u64::try_from(launches).map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)
}

#[cfg(target_os = "linux")]
fn q4_prompt_tiled_bf16_gemm_attention_launch_count(
    kv_heads: usize,
    direct_primary: bool,
) -> Result<u64, i32> {
    // The direct path omits the per-head K/V packing kernel.
    let launches = kv_heads
        .checked_mul(if direct_primary { 5 } else { 6 })
        .and_then(|value| value.checked_add(1))
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    u64::try_from(launches).map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)
}

#[cfg(target_os = "linux")]
fn q4_prompt_direct_primary_bf16_kv_requested(
    dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype,
) -> bool {
    dtype == lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::Bf16
        && matches!(
            std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_DIRECT_PRIMARY_BF16_KV").as_deref(),
            Ok("1" | "true" | "on")
        )
}

#[cfg(target_os = "linux")]
fn claim_fused_norm_q8_stage_trace() -> bool {
    static CLAIMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    !CLAIMED.swap(true, std::sync::atomic::Ordering::AcqRel)
}

#[cfg(target_os = "linux")]
fn trace_exact_device_stage(
    stage: &'static str,
    stream_address: u64,
    device_address: u64,
    value_count: usize,
) -> Result<Vec<f32>, i32> {
    let values =
        lokai_backend_cuda::qwen35_block_tail_runtime::materialize_device_f32_for_validation(
            stream_address,
            device_address,
            value_count,
            stage,
        )
        .map_err(|error| {
            report_q4_tail_failure(stage, &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
    trace_exact_host_stage(stage, &values);
    Ok(values)
}

#[cfg(target_os = "linux")]
fn trace_exact_device_rows(
    stage: &'static str,
    stream_address: u64,
    base_device_address: u64,
    rows: usize,
    stride_values: usize,
    value_count: usize,
) -> Result<(), i32> {
    let element_bytes = u64::try_from(size_of::<f32>())
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    for row in 0..rows {
        let row_values = u64::try_from(row.saturating_mul(stride_values))
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
        let row_address = base_device_address
            .checked_add(row_values.saturating_mul(element_bytes))
            .ok_or(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
        let _ = trace_exact_device_stage(stage, stream_address, row_address, value_count)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn trace_kv_device_stage(
    stage: &'static str,
    stream: u64,
    address: u64,
    values: usize,
    dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype,
) -> Result<Vec<f32>, i32> {
    if dtype == lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32 {
        return trace_exact_device_stage(stage, stream, address, values);
    }
    let result =
        lokai_backend_cuda::qwen35_block_tail_runtime::materialize_device_bf16_for_validation(
            stream, address, values, stage,
        )
        .map_err(|error| {
            report_q4_tail_failure(stage, &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
    trace_exact_host_stage(stage, &result);
    Ok(result)
}

#[cfg(target_os = "linux")]
fn trace_exact_host_stage(stage: &'static str, values: &[f32]) {
    let mut fnv = 0xcbf2_9ce4_8422_2325u64;
    let mut maximum_abs = 0.0f32;
    let mut sum = 0.0f64;
    let mut square_sum = 0.0f64;
    for value in values {
        for byte in value.to_le_bytes() {
            fnv ^= u64::from(byte);
            fnv = fnv.wrapping_mul(0x100_0000_01b3);
        }
        maximum_abs = maximum_abs.max(value.abs());
        let value = f64::from(*value);
        sum += value;
        square_sum += value * value;
    }
    let count = values.len() as f64;
    eprintln!(
        "qwen35_q4_exact_stage_trace={{\"stage\":\"{stage}\",\"values\":{},\"f32_le_fnv1a64\":\"{fnv:016x}\",\"max_abs\":{maximum_abs},\"mean\":{},\"rms\":{}}}",
        values.len(),
        sum / count,
        (square_sum / count).sqrt(),
    );
}

#[cfg(target_os = "linux")]
fn trace_exact_stage_comparison(stage: &'static str, expected: &[f32], actual: &[f32]) {
    let mismatch_count = expected
        .iter()
        .zip(actual)
        .filter(|(lhs, rhs)| lhs.to_bits() != rhs.to_bits())
        .count();
    let first_mismatch = expected
        .iter()
        .zip(actual)
        .position(|(lhs, rhs)| lhs.to_bits() != rhs.to_bits());
    eprintln!(
        "qwen35_q4_exact_stage_compare={{\"stage\":\"{stage}\",\"values\":{},\"exact\":{},\"mismatch_count\":{mismatch_count},\"first_mismatch_index\":{}}}",
        expected.len().min(actual.len()),
        expected.len() == actual.len() && mismatch_count == 0,
        first_mismatch.map_or_else(|| "null".to_owned(), |index| index.to_string()),
    );
}

#[cfg(target_os = "linux")]
fn host_full_attention_normalize_rotary(
    source: &[f32],
    norm: &[f32],
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    position: usize,
    rope_theta: f32,
    epsilon: f32,
    source_head_stride: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; heads.saturating_mul(head_dim)];
    for head in 0..heads {
        let source_base = head.saturating_mul(source_head_stride);
        let output_base = head.saturating_mul(head_dim);
        let mut sum = 0.0f64;
        for dim in 0..head_dim {
            let value = f64::from(source[source_base + dim]);
            sum += value * value;
        }
        let inverse = 1.0f64 / (sum / head_dim as f64 + f64::from(epsilon)).sqrt();
        for dim in 0..head_dim {
            output[output_base + dim] =
                (f64::from(source[source_base + dim]) * inverse * f64::from(norm[dim])) as f32;
        }
        let half = rope_dim / 2;
        for dim in 0..half {
            let inverse_frequency = 1.0f32 / rope_theta.powf((2 * dim) as f32 / rope_dim as f32);
            let angle = position as f32 * inverse_frequency;
            let cosine = angle.cos();
            let sine = angle.sin();
            let first = output[output_base + dim];
            let second = output[output_base + dim + half];
            output[output_base + dim] = first * cosine - second * sine;
            output[output_base + dim + half] = second * cosine + first * sine;
        }
    }
    output
}

#[cfg(target_os = "linux")]
fn host_full_attention_core_reference(
    projected_q: &[f32],
    q_norm: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    epsilon: f32,
) -> Vec<f32> {
    let query = host_full_attention_normalize_rotary(
        projected_q,
        q_norm,
        heads,
        head_dim,
        rope_dim,
        rows.saturating_sub(1),
        rope_theta,
        epsilon,
        head_dim.saturating_mul(2),
    );
    let repeats = heads / kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; heads.saturating_mul(head_dim)];
    for head in 0..heads {
        let kv_head = head / repeats;
        let query_base = head.saturating_mul(head_dim);
        let mut weights = vec![0.0f32; rows];
        for source in 0..rows {
            let key_base = (source.saturating_mul(kv_heads) + kv_head).saturating_mul(head_dim);
            let mut dot = 0.0f32;
            for dim in 0..head_dim {
                dot += query[query_base + dim] * k_cache[key_base + dim];
            }
            weights[source] = dot * scale;
        }
        let mut maximum = f32::NEG_INFINITY;
        for weight in &weights {
            if *weight > maximum {
                maximum = *weight;
            }
        }
        let mut weight_sum = 0.0f32;
        for weight in &mut weights {
            *weight = (*weight - maximum).exp();
            weight_sum += *weight;
        }
        if weight_sum > 0.0f32 {
            for weight in &mut weights {
                *weight /= weight_sum;
            }
        }
        for source in 0..rows {
            let value_base = (source.saturating_mul(kv_heads) + kv_head).saturating_mul(head_dim);
            for dim in 0..head_dim {
                output[query_base + dim] += weights[source] * v_cache[value_base + dim];
            }
        }
        let gate_base = head.saturating_mul(head_dim.saturating_mul(2)) + head_dim;
        for dim in 0..head_dim {
            let gate = projected_q[gate_base + dim].clamp(-60.0, 60.0);
            output[query_base + dim] *= 1.0f32 / (1.0f32 + (-gate).exp());
        }
    }
    output
}

#[cfg(target_os = "linux")]
const Q4_BLOCK_SESSION_MAGIC: u64 = 0x4c4f_4b41_4951_3442;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct Q4BlockSessionHeader {
    magic: u64,
    block_kind: u32,
    block_ordinal: u32,
}

#[cfg(target_os = "linux")]
fn decode_sha256(value: &str) -> Option<[u8; 32]> {
    let value = value.trim();
    if value.len() != 64 {
        return None;
    }
    let mut output = [0u8; 32];
    for (index, slot) in output.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(output)
}

#[cfg(target_os = "linux")]
fn sealed_q4_body_variant(
    module_source: u32,
    variant_code: Option<u32>,
    source_sha256: [u8; 32],
) -> Result<CudaQ4Q8BodyVariant, i32> {
    let variant = variant_code
        .and_then(CudaQ4Q8BodyVariant::from_code)
        .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    match module_source {
        Q4_FFN_BODY_MODULE_SOURCE_BUNDLED | Q4_FFN_BODY_MODULE_SOURCE_PACK => {
            if projection_source_sha256(variant) != source_sha256 {
                return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
            }
        }
        Q4_FFN_BODY_MODULE_SOURCE_LEGACY | Q4_FFN_BODY_MODULE_SOURCE_EXTERNAL => {
            if variant != CudaQ4Q8BodyVariant::Reference {
                return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
            }
        }
        _ => return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
    }
    Ok(variant)
}

#[cfg(target_os = "linux")]
fn q4_multiwarp_down_warps(
    source_sha256: [u8; 32],
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<Option<u32>, i32> {
    if let Some(variant) = body_variant {
        return Ok((variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpDown).then_some(4));
    }
    let requested =
        std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MULTIWARP_DOWN_WARPS").unwrap_or_default();
    let requested = requested.trim();
    let variant_selected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_BODY_VARIANT")
        .unwrap_or_default()
        .trim()
        == "pb1_vector_headers_multiwarp_down";
    if requested.is_empty() || matches!(requested, "0" | "off") {
        return if variant_selected {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(None)
        };
    }
    if requested != "4" || !variant_selected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let expected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MULTIWARP_DOWN_SOURCE_SHA256")
        .ok()
        .and_then(|value| decode_sha256(&value))
        .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if source_sha256 != expected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    Ok(Some(4))
}

#[cfg(target_os = "linux")]
fn q4_multiwarp_ffn_warps(
    source_sha256: [u8; 32],
    threads: u32,
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<Option<u32>, i32> {
    if let Some(variant) = body_variant {
        if variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersMultiwarpFfn4x128 {
            return if threads == 128 {
                Ok(Some(4))
            } else {
                Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
            };
        }
        return Ok(None);
    }
    let requested =
        std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MULTIWARP_FFN_WARPS").unwrap_or_default();
    let requested = requested.trim();
    let variant_selected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_BODY_VARIANT")
        .unwrap_or_default()
        .trim()
        == "pb1_vector_headers_multiwarp_ffn4x128";
    if requested.is_empty() || matches!(requested, "0" | "off") {
        return if variant_selected {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(None)
        };
    }
    if requested != "4" || threads != 128 || !variant_selected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let expected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MULTIWARP_FFN_SOURCE_SHA256")
        .ok()
        .and_then(|value| decode_sha256(&value))
        .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if source_sha256 != expected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    Ok(Some(4))
}

#[cfg(target_os = "linux")]
fn q4_mmvq_ffn_warps(
    source_sha256: [u8; 32],
    threads: u32,
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<Option<u32>, i32> {
    if let Some(variant) = body_variant {
        let cooperative_warps = match variant {
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8 => Some(8),
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8 => Some(2),
            _ => None,
        };
        if let Some(warps) = cooperative_warps {
            return if threads == 128 {
                Ok(Some(warps))
            } else {
                Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
            };
        }
        let selected = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
        );
        return if selected && threads != 128 {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(selected.then_some(4))
        };
    }
    let requested = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MMVQ_FFN_WARPS").unwrap_or_default();
    let requested = requested.trim();
    let variant = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_BODY_VARIANT").unwrap_or_default();
    let variant_selected = matches!(
        variant.trim(),
        "pb1_vector_headers_mmvq_ffn4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_tile8_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_broadcast4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_index32_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_branchless_factors4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_narrow_headers4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_fast_math4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128"
    );
    if requested.is_empty() || matches!(requested, "0" | "off") {
        return if variant_selected {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(None)
        };
    }
    if requested != "4" || threads != 128 || !variant_selected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let expected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MMVQ_FFN_SOURCE_SHA256")
        .ok()
        .and_then(|value| decode_sha256(&value))
        .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if source_sha256 != expected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    Ok(Some(4))
}

#[cfg(target_os = "linux")]
fn q4_mmvq_mixer_enabled(
    source_sha256: [u8; 32],
    threads: u32,
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<bool, i32> {
    if let Some(variant) = body_variant {
        let selected = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixer4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
        );
        return if selected && threads != 128 {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(selected)
        };
    }
    let requested = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MMVQ_MIXER").unwrap_or_default();
    let requested = requested.trim();
    let variant = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_BODY_VARIANT").unwrap_or_default();
    let variant_selected = matches!(
        variant.trim(),
        "pb1_vector_headers_mmvq_ffn_mixer4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_tile8_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_broadcast4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_index32_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_branchless_factors4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_narrow_headers4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_fast_math4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128"
    );
    if requested.is_empty() || matches!(requested, "0" | "off") {
        return if variant_selected {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(false)
        };
    }
    if !matches!(requested, "1" | "true" | "yes" | "on") || threads != 128 || !variant_selected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let expected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MMVQ_MIXER_SOURCE_SHA256")
        .ok()
        .and_then(|value| decode_sha256(&value))
        .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if source_sha256 != expected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    Ok(true)
}

#[cfg(target_os = "linux")]
fn q4_mmvq_attention_enabled(
    source_sha256: [u8; 32],
    threads: u32,
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<bool, i32> {
    if let Some(variant) = body_variant {
        let selected = matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionIndex32_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionBranchlessFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionNarrowHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFastMath4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
        );
        return if selected && threads != 128 {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(selected)
        };
    }
    let requested = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MMVQ_ATTENTION").unwrap_or_default();
    let requested = requested.trim();
    let variant = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_BODY_VARIANT").unwrap_or_default();
    let variant_selected = matches!(
        variant.trim(),
        "pb1_vector_headers_mmvq_ffn_mixer_attention4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_tile8_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_prompt_vector_tile4_fused_norm_q8_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_broadcast4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_index32_4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_branchless_factors4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_narrow_headers4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_fast_math4x128"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128"
    );
    if requested.is_empty() || matches!(requested, "0" | "off") {
        return if variant_selected {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(false)
        };
    }
    if !matches!(requested, "1" | "true" | "yes" | "on") || threads != 128 || !variant_selected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let expected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_MMVQ_ATTENTION_SOURCE_SHA256")
        .ok()
        .and_then(|value| decode_sha256(&value))
        .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if source_sha256 != expected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    Ok(true)
}

#[cfg(target_os = "linux")]
fn q4_precomputed_sums_enabled(
    source_sha256: [u8; 32],
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<bool, i32> {
    if let Some(variant) = body_variant {
        return Ok(matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionQ8Sums4x128
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
        ));
    }
    let requested = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_PRECOMPUTED_SUMS").unwrap_or_default();
    let requested = requested.trim();
    let variant = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_BODY_VARIANT").unwrap_or_default();
    let variant_selected = matches!(
        variant.trim(),
        "pb1_vector_headers_row_pair_q8_sums"
            | "pb1_vector_headers_mmvq_ffn_mixer_attention_q8_sums4x128"
    );
    if requested.is_empty() || matches!(requested, "0" | "off") {
        return if variant_selected {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(false)
        };
    }
    if !matches!(requested, "1" | "true" | "yes" | "on") || !variant_selected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let expected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_PRECOMPUTED_SUMS_SOURCE_SHA256")
        .ok()
        .and_then(|value| decode_sha256(&value))
        .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if source_sha256 != expected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    Ok(true)
}

#[cfg(target_os = "linux")]
fn q4_row_pair_enabled(
    source_sha256: [u8; 32],
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<bool, i32> {
    if let Some(variant) = body_variant {
        return Ok(matches!(
            variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPair
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairQ8Sums
        ));
    }
    let requested = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_ROW_PAIR").unwrap_or_default();
    let requested = requested.trim();
    let variant = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_BODY_VARIANT").unwrap_or_default();
    let variant_selected = matches!(
        variant.trim(),
        "pb1_vector_headers_row_pair"
            | "pb1_vector_headers_row_pair_ffn"
            | "pb1_vector_headers_row_pair_q8_sums"
    );
    if requested.is_empty() || matches!(requested, "0" | "off") {
        return if variant_selected {
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        } else {
            Ok(false)
        };
    }
    if !matches!(requested, "1" | "true" | "yes" | "on") || !variant_selected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let expected = std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_ROW_PAIR_SOURCE_SHA256")
        .ok()
        .and_then(|value| decode_sha256(&value))
        .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if source_sha256 != expected {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    Ok(true)
}

#[cfg(target_os = "linux")]
fn q4_row_pair_projection_plan(
    mut plan: lokai_backend_cuda::CudaQ4Q6ProjectionPlan,
    source_sha256: [u8; 32],
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<lokai_backend_cuda::CudaQ4Q6ProjectionPlan, i32> {
    if !q4_row_pair_enabled(source_sha256, body_variant)? {
        return Ok(plan);
    }
    if plan.quantization != lokai_backend_cuda::CudaQ4Q6Quantization::Q4K
        || plan.batch_size != 1
        || plan.kernel != lokai_backend_cuda::CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow
        || plan.threads < 32
        || plan.threads % 32 != 0
    {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let output_rows_per_block = (plan.threads / 32).saturating_mul(2);
    if output_rows_per_block == 0 {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    plan.q4_warp_rows_per_block = output_rows_per_block;
    plan.grid_x = plan.rows.div_ceil(output_rows_per_block as usize) as u32;
    Ok(plan)
}

#[cfg(target_os = "linux")]
fn q4_mixer_plan(
    plan: lokai_backend_cuda::CudaQ4Q6ProjectionPlan,
    threads: u32,
    source_sha256: [u8; 32],
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<lokai_backend_cuda::CudaQ4Q6ProjectionPlan, i32> {
    let mut plan = q4_row_pair_projection_plan(plan, source_sha256, body_variant)?;
    if !q4_mmvq_mixer_enabled(source_sha256, threads, body_variant)? {
        return Ok(plan);
    }
    if plan.quantization != lokai_backend_cuda::CudaQ4Q6Quantization::Q4K
        || plan.batch_size != 1
        || plan.kernel != lokai_backend_cuda::CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow
        || plan.threads != 128
    {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    plan.q4_warp_rows_per_block = 1;
    plan.grid_x =
        u32::try_from(plan.rows).map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    Ok(plan)
}

#[cfg(target_os = "linux")]
fn q4_grouped_attention_plan(
    mut plan: lokai_backend_cuda::CudaQ4GroupedProjectionPlan,
    threads: u32,
    source_sha256: [u8; 32],
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<lokai_backend_cuda::CudaQ4GroupedProjectionPlan, i32> {
    if !q4_mmvq_attention_enabled(source_sha256, threads, body_variant)? {
        return Ok(plan);
    }
    if plan.kernel
        != lokai_backend_cuda::CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4
        || plan.batch_size != 1
        || plan.threads != 128
    {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    plan.kernel = lokai_backend_cuda::CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedMmvq4x128;
    plan.rows_per_block = 1;
    plan.grid_x =
        u32::try_from(plan.max_rows).map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    Ok(plan)
}

#[cfg(target_os = "linux")]
fn is_q4_grouped_q8_kernel(kernel: lokai_backend_cuda::CudaQ4Q6ProjectionKernel) -> bool {
    matches!(
        kernel,
        lokai_backend_cuda::CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4
            | lokai_backend_cuda::CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedMmvq4x128
    )
}

#[cfg(target_os = "linux")]
fn q4_down_plan(
    plan: lokai_backend_cuda::CudaQ4Q6ProjectionPlan,
    threads: u32,
    source_sha256: [u8; 32],
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<lokai_backend_cuda::CudaQ4Q6ProjectionPlan, i32> {
    q4_precomputed_sums_enabled(source_sha256, body_variant)?;
    if q4_row_pair_enabled(source_sha256, body_variant)? {
        return plan
            .with_q4_q8_activation_warp_rows(threads)
            .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE)
            .and_then(|plan| q4_row_pair_projection_plan(plan, source_sha256, body_variant));
    }
    if let Some(warps) = q4_multiwarp_ffn_warps(source_sha256, threads, body_variant)? {
        return plan
            .with_q4_q8_activation_multi_warp_rows(threads, warps)
            .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if let Some(warps) = q4_mmvq_ffn_warps(source_sha256, threads, body_variant)? {
        let launch_threads = match body_variant {
            Some(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8) => 256,
            Some(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8) => 64,
            _ => threads,
        };
        let mut plan = plan
            .with_q4_q8_activation_multi_warp_rows(launch_threads, warps)
            .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        if body_variant
            == Some(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128)
        {
            plan.q4_warp_rows_per_block = 2;
            plan.grid_x = plan.rows.div_ceil(2) as u32;
        }
        if body_variant
            == Some(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128)
        {
            plan.q4_warp_rows_per_block = 2;
            plan.grid_x = plan.rows.div_ceil(2) as u32;
        }
        return Ok(plan);
    }
    match q4_multiwarp_down_warps(source_sha256, body_variant)? {
        Some(warps) => plan
            .with_q4_q8_activation_multi_warp_rows(threads, warps)
            .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE),
        None => plan
            .with_q4_q8_activation_warp_rows(threads)
            .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE),
    }
}

#[cfg(target_os = "linux")]
fn q4_gate_up_plan(
    mut plan: lokai_backend_cuda::CudaQ4GateUpSiluPlan,
    source_sha256: [u8; 32],
    body_variant: Option<CudaQ4Q8BodyVariant>,
) -> Result<lokai_backend_cuda::CudaQ4GateUpSiluPlan, i32> {
    q4_precomputed_sums_enabled(source_sha256, body_variant)?;
    let row_pair = q4_row_pair_enabled(source_sha256, body_variant)?;
    let gate_up_row_pair = body_variant
        .map(|variant| variant == CudaQ4Q8BodyVariant::Pb1VectorHeadersRowPairFfn)
        .unwrap_or_else(|| {
            std::env::var("LOKAI_ENGINE_CUDA_Q4_Q8_BODY_VARIANT")
                .unwrap_or_default()
                .trim()
                == "pb1_vector_headers_row_pair_ffn"
        });
    if gate_up_row_pair {
        if !row_pair
            || plan.batch_size != 1
            || plan.kernel
                != lokai_backend_cuda::CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow
            || plan.threads < 32
            || plan.threads % 32 != 0
        {
            return Err(Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
        }
        let rows_per_block = (plan.threads / 32).saturating_mul(2);
        if rows_per_block == 0 {
            return Err(Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
        }
        plan.rows_per_block = rows_per_block;
        plan.grid_x = plan.rows.div_ceil(rows_per_block as usize) as u32;
        return Ok(plan);
    }
    if let Some(warps) = q4_multiwarp_ffn_warps(source_sha256, plan.threads, body_variant)? {
        return plan
            .with_q4_q8_activation_multi_warp_rows(warps)
            .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if let Some(warps) = q4_mmvq_ffn_warps(source_sha256, plan.threads, body_variant)? {
        plan.threads = match body_variant {
            Some(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8) => 256,
            Some(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8) => 64,
            _ => plan.threads,
        };
        let mut plan = plan
            .with_q4_q8_activation_multi_warp_rows(warps)
            .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        if body_variant
            == Some(CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128)
        {
            plan.rows_per_block = 2;
            plan.grid_x = plan.rows.div_ceil(2) as u32;
        }
        return Ok(plan);
    }
    Ok(plan)
}

#[cfg(target_os = "linux")]
fn function_table(
    call: &Q4FfnBodyCallV1,
) -> Result<lokai_backend_cuda::CudaQ4Q6ProjectionFunctionTable, i32> {
    use lokai_backend_cuda::CudaQ4Q6ProjectionFunctionTable;

    let module_handle = usize::try_from(call.module_handle)
        .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let base = call
        .base_function_handles
        .map(|handle| usize::try_from(handle).unwrap_or(0));
    if base.contains(&0) {
        return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let table = match call.module_source {
        Q4_FFN_BODY_MODULE_SOURCE_LEGACY => CudaQ4Q6ProjectionFunctionTable::new(
            module_handle,
            lokai_backend_cuda::CudaQ4Q6ProjectionModuleSource::LegacySharedModule,
            base,
        ),
        Q4_FFN_BODY_MODULE_SOURCE_BUNDLED => CudaQ4Q6ProjectionFunctionTable::new_attested_bundled(
            module_handle,
            call.source_sha256,
            call.source_bytes,
            base,
        ),
        Q4_FFN_BODY_MODULE_SOURCE_EXTERNAL => {
            CudaQ4Q6ProjectionFunctionTable::new_attested_external(
                module_handle,
                call.source_sha256,
                call.source_bytes,
                base,
            )
        }
        Q4_FFN_BODY_MODULE_SOURCE_PACK => {
            CudaQ4Q6ProjectionFunctionTable::new_attested_source_pack(
                module_handle,
                call.source_sha256,
                call.source_bytes,
                base,
            )
        }
        _ => return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
    }
    .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    table
        .with_q4_gate_up_silu_q8_warp_row_function_handle(
            usize::try_from(call.gate_up_q8_function_handle)
                .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
        )
        .and_then(|table| {
            table.with_q4_q8_warp_row_function_handles(
                usize::try_from(call.down_q8_function_handle).unwrap_or(0),
                usize::try_from(call.q8_quantize_function_handle).unwrap_or(0),
            )
        })
        .and_then(|table| {
            if call.fuse_down_residual != 0 {
                table.with_q4_q8_warp_row_residual_function_handle(
                    usize::try_from(call.down_q8_residual_function_handle).unwrap_or(0),
                )
            } else {
                Ok(table)
            }
        })
        .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
}

#[cfg(target_os = "linux")]
fn execute_body(
    call: &Q4FfnBodyCallV1,
) -> Result<lokai_backend_cuda::q4_ffn_body_runtime::CudaQ4FfnBodyExecutionReceipt, i32> {
    use lokai_backend_cuda::pointwise_runtime::CudaResidentAddScaledRequest;
    use lokai_backend_cuda::q4_gate_up_runtime::CudaQ4GateUpExecutionRequest;
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        CudaQ4Q6ProjectionExecutionRequest, CudaQ4Q8ActivationScratch, CudaQ4Q8ResidualFusion,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };
    use lokai_backend_cuda::{
        plan_q4_gate_up_silu, plan_q4_q6_projection, CudaQ4GateUpSiluRequest,
        CudaQ4Q6ProjectionRequest, CudaQ4Q6Quantization,
    };

    let batch = usize::try_from(call.batch_size)
        .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let hidden = usize::try_from(call.hidden_size)
        .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let intermediate = usize::try_from(call.intermediate_size)
        .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let functions = function_table(call)?;
    let gate_up_plan = plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
        batch_size: batch,
        rows: intermediate,
        cols: hidden,
        threads: call.threads,
        q8_activation_dp4a: true,
    })
    .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    let gate_up_plan = q4_gate_up_plan(gate_up_plan, call.source_sha256, None)?;
    let down_plan = plan_q4_q6_projection(CudaQ4Q6ProjectionRequest {
        quantization: CudaQ4Q6Quantization::Q4K,
        batch_size: batch,
        rows: hidden,
        cols: intermediate,
        threads: call.threads,
        row_tile: 1,
        q4_batch_tile_enabled: false,
        q4_batch_tile_strict: false,
        q4_batch_tile_rows: 4,
        q4_batch_warp_tile4_enabled: false,
        q4_batch_warp_tile4_strict: false,
        q4_batch_warp_tile8_enabled: false,
        q4_batch_warp_tile8_strict: false,
        q4_multi_warp_row_enabled: false,
        q4_multi_warp_row_strict: false,
        q4_multi_warps_per_row: 4,
        q4_warp_row_enabled: true,
        q4_warp_row_strict: true,
    })
    .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    let down_plan = q4_down_plan(down_plan, call.threads, call.source_sha256, None)?;
    let scratch = CudaQ4Q8ActivationScratch {
        values_device_address: call.q8_values_device_address,
        scales_device_address: call.q8_scales_device_address,
        capacity_values: usize::try_from(call.q8_capacity_values)
            .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
    };
    let mut gate_observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    let mut down_observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    lokai_backend_cuda::q4_ffn_body_runtime::launch_q4_ffn_body(
        lokai_backend_cuda::q4_ffn_body_runtime::CudaQ4FfnBodyExecutionRequest {
            gate_up: CudaQ4GateUpExecutionRequest {
                function_table: functions,
                plan: gate_up_plan,
                gate_payload_device_address: call.gate_payload_device_address,
                up_payload_device_address: call.up_payload_device_address,
                input_device_address: call.input_device_address,
                output_device_address: call.activated_device_address,
                stream_address: call.stream_address,
                q8_activation: Some(scratch),
                q8_activation_ready: false,
                role: "ffn_gate_up",
                label: "q4_ffn_component.gate_up",
            },
            down: CudaQ4Q6ProjectionExecutionRequest {
                function_table: functions,
                plan: down_plan,
                payload_device_address: call.down_payload_device_address,
                input_device_address: call.activated_device_address,
                output_device_address: call.output_device_address,
                stream_address: call.stream_address,
                alpha: 1.0,
                beta: 0.0,
                q8_activation: Some(scratch),
                q8_activation_ready: false,
                q4_q8_residual_fusion: (call.fuse_down_residual != 0).then_some(
                    CudaQ4Q8ResidualFusion {
                        residual_device_address: call.residual_device_address,
                        scale: 1.0,
                    },
                ),
                role: "ffn_down",
                label: "q4_ffn_component.down",
            },
            residual: CudaResidentAddScaledRequest {
                function_handle: usize::try_from(call.residual_add_function_handle).unwrap_or(0),
                lhs_device_address: call.residual_device_address,
                rhs_device_address: call.output_device_address,
                output_device_address: call.output_device_address,
                total: batch.saturating_mul(hidden),
                scale: 1.0,
                stream_address: call.stream_address,
                label: "q4_ffn_component.residual",
            },
            label: "q4_ffn_component",
        },
        &mut gate_observer,
        &mut down_observer,
    )
    .map_err(|_| Q4_FFN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)
}

#[cfg(target_os = "linux")]
fn execute_block_tail_body(call: &Q4BlockTailCallV1) -> Result<Q4BlockTailResultV1, i32> {
    use lokai_backend_cuda::pointwise_runtime::{
        launch_residual_rmsnorm_pair_inplace, CudaResidualRmsNormPairRequest,
    };
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        launch_q4_q6_projection, CudaQ4Q6ProjectionExecutionRequest, CudaQ4Q8ActivationScratch,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };
    use lokai_backend_cuda::{
        plan_q4_q6_projection, CudaQ4Q6ProjectionRequest, CudaQ4Q6Quantization,
    };
    use std::time::Instant;

    let batch = usize::try_from(call.batch_size)
        .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let hidden = usize::try_from(call.hidden_size)
        .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let mixer_input = usize::try_from(call.mixer_input_size)
        .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let _intermediate = usize::try_from(call.intermediate_size)
        .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let ffn_call = Q4FfnBodyCallV1 {
        abi_version: Q4_FFN_BODY_COMPONENT_ABI_V1,
        struct_size: size_of::<Q4FfnBodyCallV1>() as u32,
        module_source: call.module_source,
        fuse_down_residual: 1,
        threads: call.threads,
        reserved_u32: 0,
        batch_size: call.batch_size,
        hidden_size: call.hidden_size,
        intermediate_size: call.intermediate_size,
        module_handle: call.module_handle,
        source_bytes: call.source_bytes,
        source_sha256: call.source_sha256,
        base_function_handles: call.base_function_handles,
        gate_up_q8_function_handle: call.gate_up_q8_function_handle,
        down_q8_function_handle: call.projection_q8_function_handle,
        down_q8_residual_function_handle: call.projection_q8_residual_function_handle,
        q8_quantize_function_handle: call.q8_quantize_function_handle,
        residual_add_function_handle: 0,
        gate_payload_device_address: call.gate_payload_device_address,
        up_payload_device_address: call.up_payload_device_address,
        down_payload_device_address: call.down_payload_device_address,
        input_device_address: call.ffn_input_device_address,
        activated_device_address: call.activated_device_address,
        residual_device_address: call.mixer_after_device_address,
        output_device_address: call.output_device_address,
        q8_values_device_address: call.q8_values_device_address,
        q8_scales_device_address: call.q8_scales_device_address,
        q8_capacity_values: call.q8_capacity_values,
        stream_address: call.stream_address,
        reserved: [0; 8],
    };
    if !ffn_call.is_well_formed() {
        return Err(Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let functions =
        function_table(&ffn_call).map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let mixer_plan = plan_q4_q6_projection(CudaQ4Q6ProjectionRequest {
        quantization: CudaQ4Q6Quantization::Q4K,
        batch_size: batch,
        rows: hidden,
        cols: mixer_input,
        threads: call.threads,
        row_tile: 1,
        q4_batch_tile_enabled: false,
        q4_batch_tile_strict: false,
        q4_batch_tile_rows: 4,
        q4_batch_warp_tile4_enabled: false,
        q4_batch_warp_tile4_strict: false,
        q4_batch_warp_tile8_enabled: false,
        q4_batch_warp_tile8_strict: false,
        q4_multi_warp_row_enabled: false,
        q4_multi_warp_row_strict: false,
        q4_multi_warps_per_row: 4,
        q4_warp_row_enabled: true,
        q4_warp_row_strict: true,
    })
    .and_then(|plan| plan.with_q4_q8_activation_warp_rows(call.threads))
    .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_NOT_APPLICABLE)?;
    let mixer_plan = q4_mixer_plan(mixer_plan, call.threads, call.source_sha256, None)
        .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_NOT_APPLICABLE)?;
    let scratch = CudaQ4Q8ActivationScratch {
        values_device_address: call.q8_values_device_address,
        scales_device_address: call.q8_scales_device_address,
        capacity_values: usize::try_from(call.q8_capacity_values)
            .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT)?,
    };

    let started = Instant::now();
    let mut mixer_observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    let mixer = launch_q4_q6_projection(
        CudaQ4Q6ProjectionExecutionRequest {
            function_table: functions,
            plan: mixer_plan,
            payload_device_address: call.mixer_payload_device_address,
            input_device_address: call.mixer_input_device_address,
            output_device_address: call.mixer_after_device_address,
            stream_address: call.stream_address,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: Some(scratch),
            q8_activation_ready: false,
            q4_q8_residual_fusion: None,
            role: "attention_output",
            label: "q4_block_tail.mixer",
        },
        &mut mixer_observer,
    )
    .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_EXECUTION_FAILED)?;
    let norm = launch_residual_rmsnorm_pair_inplace(CudaResidualRmsNormPairRequest {
        function_handle: usize::try_from(call.residual_rmsnorm_function_handle)
            .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT)?,
        current_device_address: call.current_device_address,
        residual_device_address: call.mixer_after_device_address,
        scale_device_address: call.post_norm_device_address,
        output_device_address: call.ffn_input_device_address,
        rows: batch,
        cols: hidden,
        residual_scale: call.residual_scale,
        epsilon: call.epsilon,
        stream_address: call.stream_address,
        label: "q4_block_tail.residual_rmsnorm",
    })
    .map_err(|_| Q4_BLOCK_TAIL_COMPONENT_STATUS_EXECUTION_FAILED)?;
    let ffn = execute_body(&ffn_call)?;
    Ok(Q4BlockTailResultV1 {
        status: Q4_BLOCK_TAIL_COMPONENT_STATUS_OK,
        launch_count: mixer
            .launch_count
            .saturating_add(norm.launch_count)
            .saturating_add(ffn.launch_count),
        elapsed_us: started.elapsed().as_micros() as u64,
        mixer_elapsed_us: mixer.elapsed_us,
        mixer_quantize_us: mixer.quantize_us,
        residual_rmsnorm_elapsed_us: norm.elapsed_us,
        ffn_elapsed_us: ffn.elapsed_us,
        gate_up_elapsed_us: ffn.gate_up.elapsed_us,
        gate_up_quantize_us: ffn.gate_up.quantize_us,
        down_elapsed_us: ffn.down.elapsed_us,
        down_quantize_us: ffn.down.quantize_us,
        host_stage_returns_avoided: 4,
        down_residual_fused: u32::from(ffn.down_residual_fused),
        ..Q4BlockTailResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn execute_q4_block_tail(
    call: *const Q4BlockTailCallV1,
    result: *mut Q4BlockTailResultV1,
) -> i32 {
    if result.is_null() {
        return Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        if !call.is_well_formed() {
            return Err(Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        execute_block_tail_body(call)
    }))
    .unwrap_or(Err(Q4_BLOCK_TAIL_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4BlockTailResultV1 {
        status,
        ..Q4BlockTailResultV1::empty()
    });
    let status = value.status;
    unsafe {
        *result = value;
    }
    status
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn execute_q4_block_tail(
    _call: *const Q4BlockTailCallV1,
    result: *mut Q4BlockTailResultV1,
) -> i32 {
    if result.is_null() {
        return Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    unsafe {
        *result = Q4BlockTailResultV1 {
            status: Q4_BLOCK_TAIL_COMPONENT_STATUS_EXECUTION_FAILED,
            ..Q4BlockTailResultV1::empty()
        };
    }
    Q4_BLOCK_TAIL_COMPONENT_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn execute_q4_ffn_body(
    call: *const Q4FfnBodyCallV1,
    result: *mut Q4FfnBodyComponentResultV1,
) -> i32 {
    if result.is_null() {
        return Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        if !call.is_well_formed() {
            return Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        execute_body(call)
    }))
    .unwrap_or(Err(Q4_FFN_BODY_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = match outcome {
        Ok(receipt) => Q4FfnBodyComponentResultV1 {
            status: Q4_FFN_BODY_COMPONENT_STATUS_OK,
            launch_count: receipt.launch_count,
            down_residual_fused: u32::from(receipt.down_residual_fused),
            elapsed_us: receipt.elapsed_us,
            gate_up_elapsed_us: receipt.gate_up.elapsed_us,
            gate_up_quantize_us: receipt.gate_up.quantize_us,
            down_elapsed_us: receipt.down.elapsed_us,
            down_quantize_us: receipt.down.quantize_us,
            residual_elapsed_us: receipt
                .residual
                .as_ref()
                .map_or(0, |value| value.elapsed_us),
            ..Q4FfnBodyComponentResultV1::empty()
        },
        Err(status) => Q4FfnBodyComponentResultV1 {
            status,
            ..Q4FfnBodyComponentResultV1::empty()
        },
    };
    let status = value.status;
    unsafe {
        *result = value;
    }
    status
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn execute_q4_ffn_body(
    _call: *const Q4FfnBodyCallV1,
    result: *mut Q4FfnBodyComponentResultV1,
) -> i32 {
    if result.is_null() {
        return Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    unsafe {
        *result = Q4FfnBodyComponentResultV1 {
            status: Q4_FFN_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
            ..Q4FfnBodyComponentResultV1::empty()
        };
    }
    Q4_FFN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
struct Q4BlockTailSession {
    _prompt_resources: std::sync::Arc<std::sync::Mutex<Q4PromptResources>>,
    body_variant: CudaQ4Q8BodyVariant,
    cooperative_ffn_plan:
        Option<lokai_backend_cuda::q4_cooperative_ffn_runtime::CudaQ4CooperativeFfnPlan>,
    gate_up_output_quant_plan:
        Option<lokai_backend_cuda::q4_gate_up_output_quant_runtime::CudaQ4GateUpOutputQuantPlan>,
    functions: lokai_backend_cuda::CudaQ4Q6ProjectionFunctionTable,
    mixer_plan_q8: lokai_backend_cuda::CudaQ4Q6ProjectionPlan,
    mixer_plan_f32: lokai_backend_cuda::CudaQ4Q6ProjectionPlan,
    gate_up_plan_q8: lokai_backend_cuda::CudaQ4GateUpSiluPlan,
    gate_up_plan_f32: lokai_backend_cuda::CudaQ4Q6ProjectionPlan,
    down_plan_f32: lokai_backend_cuda::CudaQ4Q6ProjectionPlan,
    down_plan_q8: lokai_backend_cuda::CudaQ4Q6ProjectionPlan,
    ffn_activation_function_handle: usize,
    rms_norm_function_handle: usize,
    residual_rmsnorm_function_handle: usize,
    residual_rmsnorm_q8_function_handle: usize,
    residual_add_function_handle: usize,
    q8_scratch: lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ActivationScratch,
    stream_address: u64,
    hidden: usize,
    intermediate: usize,
    residual_scale: f32,
    epsilon: f32,
    execution_count: u64,
}

#[cfg(target_os = "linux")]
struct Q4PromptResources {
    stream_address: u64,
    projection: Option<lokai_backend_cuda::q4_large_batch_projection::CudaQ4LargeBatchProjectionWorkspace>,
    attention: std::collections::HashMap<u32,
        lokai_backend_cuda::qwen35_tiled_bf16_gemm_attention_runtime::Qwen35TiledBf16GemmAttentionSession>,
}

#[cfg(target_os = "linux")]
impl Drop for Q4PromptResources {
    fn drop(&mut self) {
        // This is the model-owner teardown boundary, not a decode/prefill step.
        let retired = lokai_backend_cuda::cuda_session_stream::CudaSessionStream::borrow_address(
            self.stream_address, "q4_prompt_resources_retire")
            .and_then(|stream| stream.synchronize("q4_prompt_resources_retire"));
        if let Err(error) = retired {
            report_q4_tail_failure("prompt_resources_retire", &error);
        }
    }
}

#[cfg(target_os = "linux")]
fn q4_prompt_resource_registry() -> &'static std::sync::Mutex<session_resources::SessionResources<Q4PromptResources>> {
    static REGISTRY: std::sync::OnceLock<std::sync::Mutex<session_resources::SessionResources<Q4PromptResources>>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| std::sync::Mutex::new(session_resources::SessionResources::default()))
}

#[cfg(target_os = "linux")]
fn q4_prompt_resources(stream_address: u64) -> Result<std::sync::Arc<std::sync::Mutex<Q4PromptResources>>, i32> {
    q4_prompt_resource_registry().lock()
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?
        .get(stream_address)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct Q4LinearBlockSession {
    header: Q4BlockSessionHeader,
    tail: Q4BlockTailSession,
    attention_plan: lokai_backend_cuda::CudaQ4GroupedProjectionPlan,
    conv_silu_qk_norm_function_handle: usize,
    recurrent_function_handle: usize,
    cached_recurrent_function_handle: usize,
    cached_recurrent_finalize_function_handle: usize,
    cached_recurrent_q8_enabled: bool,
    cached_recurrent_parallel_state: bool,
    attention_input_mode: u32,
    conv_tail_device_address: u64,
    recurrent_state_device_address: u64,
    conv_device_address: u64,
    a_state_device_address: u64,
    dt_bias_device_address: u64,
    linear_norm_device_address: u64,
    post_norm_device_address: u64,
    block_ordinal: u32,
    state_identity_sha256: [u8; 32],
    cache_rows: u64,
    qkv_size: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    conv_kernel: usize,
    direct_ssm_a: bool,
    fast_silu: bool,
    execution_count: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct Q4FullBlockSession {
    header: Q4BlockSessionHeader,
    tail: Q4BlockTailSession,
    attention_plan: lokai_backend_cuda::CudaQ4GroupedProjectionPlan,
    attention_input_mode: u32,
    append_kv_function_handle: usize,
    attention_function_handle: usize,
    fused_append_attention_function_handle: usize,
    fused_full_attention_append: bool,
    q_norm_device_address: u64,
    k_norm_device_address: u64,
    k_cache_device_address: u64,
    v_cache_device_address: u64,
    post_norm_device_address: u64,
    block_ordinal: u32,
    state_identity_sha256: [u8; 32],
    cache_rows: u64,
    cache_capacity_rows: u64,
    query_size: usize,
    kv_size: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    attention_threads: u32,
    attention_group_heads: u32,
    kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype,
    rope_theta: f32,
    execution_count: u64,
}

#[cfg(target_os = "linux")]
fn create_full_block_session_body(
    request: &Q4FullBlockSessionCreateV1,
) -> Result<Q4FullBlockSession, i32> {
    let attention_group_heads = request
        .attention_group_heads()
        .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let body_variant = sealed_q4_body_variant(
        request.module_source,
        request.body_variant_code(),
        request.source_sha256,
    )
    .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let tail_request = Q4BlockTailSessionCreateV1 {
        abi_version: Q4_BLOCK_TAIL_SESSION_ABI_V1,
        struct_size: size_of::<Q4BlockTailSessionCreateV1>() as u32,
        module_source: request.module_source,
        threads: request.projection_threads,
        batch_size: 1,
        hidden_size: request.hidden_size,
        mixer_input_size: request.value_size,
        intermediate_size: request.intermediate_size,
        module_handle: request.module_handle,
        source_bytes: request.source_bytes,
        source_sha256: request.source_sha256,
        base_function_handles: request.base_function_handles,
        gate_up_f32_function_handle: request.gate_up_f32_function_handle,
        gate_up_q8_function_handle: request.gate_up_q8_function_handle,
        projection_q8_function_handle: request.projection_q8_function_handle,
        projection_q8_residual_function_handle: request.projection_q8_residual_function_handle,
        q8_quantize_function_handle: request.q8_quantize_function_handle,
        projection_q4_warp_row_function_handle: request.projection_q4_warp_row_function_handle,
        ffn_activation_function_handle: request.ffn_activation_function_handle,
        rms_norm_function_handle: request.rms_norm_function_handle,
        residual_rmsnorm_function_handle: request.residual_rmsnorm_function_handle,
        residual_rmsnorm_q8_function_handle: request.residual_rmsnorm_q8_function_handle,
        residual_add_function_handle: request.residual_add_function_handle,
        q8_values_device_address: request.q8_values_device_address,
        q8_scales_device_address: request.q8_scales_device_address,
        q8_capacity_values: request.q8_capacity_values,
        stream_address: request.stream_address,
        epsilon: request.epsilon,
        residual_scale: request.residual_scale,
        reserved_u32: [body_variant.code(), 0],
        projection_q4_batch_warp_tile4_function_handle: request
            .projection_q4_batch_warp_tile4_function_handle,
        projection_q4_batch_warp_tile8_function_handle: request
            .projection_q4_batch_warp_tile8_function_handle,
        reserved: [0; 4],
    };
    if !tail_request.is_well_formed() {
        return Err(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
    }
    let mut tail = create_block_tail_session_body(&tail_request)
        .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_NOT_APPLICABLE)?;
    tail.functions = tail
        .functions
        .with_q4_grouped_warp_row_fixed4_function_handle(
            usize::try_from(request.projection_q4_grouped_fixed4_function_handle)
                .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        )
        .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let grouped_q8_handle =
        usize::try_from(request.projection_q4_q8_grouped_fixed4_function_handle)
            .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    tail.functions = if q4_mmvq_attention_enabled(
        request.source_sha256,
        request.projection_threads,
        Some(body_variant),
    )
    .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?
    {
        tail.functions
            .with_q4_q8_grouped_mmvq4x128_function_handle(grouped_q8_handle)
    } else {
        tail.functions
            .with_q4_q8_grouped_flat_warp_row_fixed4_function_handle(grouped_q8_handle)
    }
    .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let attention_request = lokai_backend_cuda::CudaQ4GroupedProjectionRequest {
        projection_count: 3,
        batch_size: 1,
        max_rows: request
            .query_size
            .checked_add(request.kv_size.saturating_mul(2))
            .and_then(|rows| usize::try_from(rows).ok())
            .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        cols: usize::try_from(request.hidden_size)
            .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        threads: request.projection_threads,
    };
    let attention_plan = match request.attention_input_mode {
        Q4_ATTENTION_INPUT_EXACT_F32 => {
            lokai_backend_cuda::plan_q4_grouped_projection(attention_request)
        }
        Q4_ATTENTION_INPUT_GROUPED_Q8 => {
            lokai_backend_cuda::plan_q4_q8_grouped_flat_projection(attention_request)
        }
        _ => return Err(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT),
    }
    .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_NOT_APPLICABLE)?;
    let attention_plan = if request.attention_input_mode == Q4_ATTENTION_INPUT_GROUPED_Q8 {
        q4_grouped_attention_plan(
            attention_plan,
            request.projection_threads,
            request.source_sha256,
            Some(body_variant),
        )
        .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_NOT_APPLICABLE)?
    } else {
        attention_plan
    };
    Ok(Q4FullBlockSession {
        header: Q4BlockSessionHeader {
            magic: Q4_BLOCK_SESSION_MAGIC,
            block_kind: Q4_TOKEN_BODY_BLOCK_KIND_FULL,
            block_ordinal: request.block_ordinal,
        },
        tail,
        attention_plan,
        attention_input_mode: request.attention_input_mode,
        append_kv_function_handle: usize::try_from(request.append_kv_function_handle)
            .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        attention_function_handle: usize::try_from(request.attention_function_handle)
            .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        fused_append_attention_function_handle: usize::try_from(
            request.fused_append_attention_function_handle,
        )
        .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        fused_full_attention_append: request.kv_dtype() == lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::F32 && attention_group_heads == 1
            && request.attention_threads == 256
            && body_variant
                == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128,
        q_norm_device_address: request.q_norm_device_address,
        k_norm_device_address: request.k_norm_device_address,
        k_cache_device_address: request.k_cache_device_address,
        v_cache_device_address: request.v_cache_device_address,
        post_norm_device_address: request.post_norm_device_address,
        block_ordinal: request.block_ordinal,
        state_identity_sha256: request.state_identity_sha256,
        cache_rows: request.cache_rows,
        cache_capacity_rows: request.cache_capacity_rows,
        query_size: usize::try_from(request.query_size).unwrap_or(0),
        kv_size: usize::try_from(request.kv_size).unwrap_or(0),
        heads: usize::try_from(request.heads).unwrap_or(0),
        kv_heads: usize::try_from(request.kv_heads).unwrap_or(0),
        head_dim: usize::try_from(request.head_dim).unwrap_or(0),
        rope_dim: usize::try_from(request.rope_dim).unwrap_or(0),
        attention_threads: request.attention_threads,
        attention_group_heads,
        kv_dtype: request.kv_dtype(),
        rope_theta: request.rope_theta,
        execution_count: 0,
    })
}

#[cfg(target_os = "linux")]
fn record_token_body_detail_stage(
    timeline: &mut Option<&mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline>,
    failure_status: i32,
) -> Result<(), i32> {
    if let Some(timeline) = timeline.as_deref_mut() {
        timeline.record().map_err(|_| failure_status)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
struct Q4FfnLaunchTimelineObserver<'a> {
    timeline: &'a mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline,
    expected_stages: &'static [&'static str],
    next_stage: usize,
    pending_token: Option<u64>,
}

#[cfg(target_os = "linux")]
impl<'a> Q4FfnLaunchTimelineObserver<'a> {
    fn new(
        timeline: &'a mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline,
        expected_stages: &'static [&'static str],
    ) -> Self {
        Self {
            timeline,
            expected_stages,
            next_stage: 0,
            pending_token: None,
        }
    }

    fn finish_sequence(&self) -> Result<(), String> {
        if self.pending_token.is_some() || self.next_stage != self.expected_stages.len() {
            return Err(format!(
                "q4_ffn_launch_timeline_incomplete:next={}:expected={}:pending={}",
                self.next_stage,
                self.expected_stages.len(),
                self.pending_token.is_some()
            ));
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q6ProjectionLaunchObserver
    for Q4FfnLaunchTimelineObserver<'_>
{
    fn begin(
        &mut self,
        spec: lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q6ProjectionLaunchSpec<'_>,
    ) -> Result<u64, String> {
        if self.pending_token.is_some() {
            return Err("q4_ffn_launch_timeline_nested_begin".into());
        }
        let expected = self
            .expected_stages
            .get(self.next_stage)
            .ok_or_else(|| "q4_ffn_launch_timeline_stage_overflow".to_string())?;
        if spec.stage != *expected {
            return Err(format!(
                "q4_ffn_launch_timeline_stage_mismatch:index={}:expected={}:actual={}",
                self.next_stage, expected, spec.stage
            ));
        }
        let token = self.next_stage as u64 + 1;
        self.pending_token = Some(token);
        Ok(token)
    }

    fn finish(&mut self, token: u64, launch_status: i32) -> Result<(), String> {
        if self.pending_token != Some(token) {
            return Err(format!(
                "q4_ffn_launch_timeline_token_mismatch:expected={:?}:actual={token}",
                self.pending_token
            ));
        }
        if launch_status != 0 {
            return Err(format!(
                "q4_ffn_launch_timeline_launch_failed:token={token}:status={launch_status}"
            ));
        }
        self.timeline.record()?;
        self.next_stage = self.next_stage.saturating_add(1);
        self.pending_token = None;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
type Q4DecodeBf16GemmAttentionSessions = std::sync::Mutex<
    std::collections::HashMap<
        u64,
        lokai_backend_cuda::qwen35_decode_bf16_gemm_attention_runtime::Qwen35DecodeBf16GemmAttentionSession,
    >,
>;

#[cfg(target_os = "linux")]
static Q4_DECODE_BF16_GEMM_ATTENTION_SESSIONS: std::sync::OnceLock<
    Q4DecodeBf16GemmAttentionSessions,
> = std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
fn q4_decode_bf16_gemm_attention_sessions() -> &'static Q4DecodeBf16GemmAttentionSessions {
    Q4_DECODE_BF16_GEMM_ATTENTION_SESSIONS
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

#[cfg(target_os = "linux")]
fn release_q4_decode_bf16_gemm_attention_session(k_cache_device_address: u64) {
    let Some(sessions) = Q4_DECODE_BF16_GEMM_ATTENTION_SESSIONS.get() else {
        return;
    };
    if let Ok(mut guard) = sessions.lock() {
        guard.remove(&k_cache_device_address);
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn q4_decode_bf16_gemm_attention(
    primary_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype,
    q_device_address: u64,
    q_norm_device_address: u64,
    k_cache_device_address: u64,
    v_cache_device_address: u64,
    output_device_address: u64,
    cache_rows_before: usize,
    cache_capacity_rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    epsilon: f32,
    stream_address: u64,
    rotary: Option<
        lokai_backend_cuda::qwen35_full_attention_runtime::Qwen35RotaryCoefficients,
    >,
) -> Result<
    lokai_backend_cuda::qwen35_decode_bf16_gemm_attention_runtime::Qwen35DecodeBf16GemmAttentionReceipt,
    i32,
>{
    use lokai_backend_cuda::qwen35_decode_bf16_gemm_attention_runtime::{
        Qwen35DecodeBf16GemmAttentionRequest, Qwen35DecodeBf16GemmAttentionSession,
    };

    let sessions = q4_decode_bf16_gemm_attention_sessions();
    let mut guard = sessions
        .lock()
        .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED)?;
    let prefix_rows = cache_rows_before
        .checked_add(1)
        .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let adaptive_capacity = q4_decode_bf16_gemm_attention_adaptive_capacity_requested();
    let shadow_cache_capacity_rows = q4_decode_bf16_gemm_attention_capacity_rows(
        cache_capacity_rows,
        prefix_rows,
        adaptive_capacity,
        q4_decode_bf16_gemm_attention_capacity_quantum_rows(),
    )?;
    let rebind = guard.get(&k_cache_device_address).is_none_or(|session| {
        !session.binding_matches_with_primary_dtype(
            stream_address,
            shadow_cache_capacity_rows,
            kv_heads,
            primary_dtype,
        )
    });
    if rebind {
        // Drop the old allocation before growing or shrinking so a band change
        // never requires both shadow caches to fit in VRAM simultaneously.
        guard.remove(&k_cache_device_address);
        let architecture = std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
            .unwrap_or_else(|_| "compute_86".to_string());
        let session = Qwen35DecodeBf16GemmAttentionSession::bind_with_primary_dtype(
            &architecture,
            stream_address,
            shadow_cache_capacity_rows,
            kv_heads,
            primary_dtype,
        )
        .map_err(|error| {
            eprintln!("q4_decode_bf16_gemm_attention_bind_failed:error={error}");
            Q4_FULL_BLOCK_SESSION_STATUS_NOT_APPLICABLE
        })?;
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_DECODE_BF16_GEMM_ATTENTION_BINDING_RECEIPT")
            .is_some()
        {
            eprintln!(
                "q4_decode_bf16_attention_binding:primary_dtype={}:capacity={}:shadow_bytes={}",
                primary_dtype.name(),
                shadow_cache_capacity_rows,
                session.shadow_cache_bytes()
            );
        }
        guard.insert(k_cache_device_address, session);
    }
    let session = guard
        .get_mut(&k_cache_device_address)
        .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED)?;
    let receipt = session
        .execute(Qwen35DecodeBf16GemmAttentionRequest {
            q_device_address,
            q_norm_device_address,
            k_cache_device_address,
            v_cache_device_address,
            output_device_address,
            cache_rows_before,
            heads,
            kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            epsilon,
            stream_address,
            rotary,
            label: "q4_full_block_session.decode_bf16_gemm_attention",
        })
        .map_err(|error| {
            eprintln!("q4_decode_bf16_gemm_attention_execute_failed:error={error}");
            Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED
        })?;
    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_DECODE_BF16_GEMM_ATTENTION_RECEIPT").is_some() {
        eprintln!(
            "q4_decode_bf16_gemm_attention:prefix_rows={}:capacity_rows={}:cache_initialized={}:kernels={}:gemms={}:elapsed_us={}:primary_dtype={}:shadow_bytes={}",
            receipt.prefix_rows,
            receipt.shadow_cache_capacity_rows,
            receipt.cache_initialized,
            receipt.kernel_launch_count,
            receipt.gemm_launch_count,
            receipt.elapsed_us,
            receipt.primary_kv_storage_dtype,
            receipt.shadow_cache_bytes,
        );
    }
    Ok(receipt)
}

#[cfg(target_os = "linux")]
fn execute_full_block_session_body(
    session: &mut Q4FullBlockSession,
    request: &Q4FullBlockSessionExecuteV1,
    mut detail_timeline: Option<&mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline>,
    mut ffn_timeline: Option<&mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline>,
    custom_rotary: Option<
        lokai_backend_cuda::qwen35_full_attention_runtime::Qwen35RotaryCoefficients,
    >,
    defer_tail_commit: bool,
) -> Result<Q4FullBlockSessionResultV1, i32> {
    use lokai_backend_cuda::qwen35_full_attention_runtime::{
        launch_full_attention_append, launch_full_attention_append_exact_source_order,
        launch_full_attention_append_exact_source_order_supplied_rotary,
        launch_full_attention_append_host_rotary,
        launch_full_attention_append_segmented_supplied_rotary,
        launch_full_attention_append_supplied_rotary, launch_full_attention_exact_source_order,
        launch_full_attention_exact_source_order_supplied_rotary,
        launch_full_attention_grouped_query, launch_full_attention_source_order,
        Qwen35FullAttentionAppendRequest, Qwen35FullAttentionAppendSourceOrderRequest,
        Qwen35FullAttentionSourceOrderRequest,
    };
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        launch_q4_grouped_projection, CudaQ4GroupedProjectionExecutionRequest,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };
    use std::time::Instant;

    if request.block_ordinal != session.block_ordinal
        || request.expected_cache_rows != session.cache_rows
        || request.state_identity_sha256 != session.state_identity_sha256
        || session.cache_rows.saturating_add(1) > session.cache_capacity_rows
    {
        return Err(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
    }
    if custom_rotary.is_some() && session.attention_group_heads != 1 {
        return Err(Q4_FULL_BLOCK_SESSION_STATUS_NOT_APPLICABLE);
    }
    let started = Instant::now();
    let element_bytes = u64::try_from(size_of::<f32>()).unwrap_or(4);
    let output_offsets = [
        0,
        session.query_size as u64,
        session.query_size.saturating_add(session.kv_size) as u64,
        0,
    ];
    let q = request.qkv_output_device_address;
    let k = q
        .checked_add(output_offsets[1].saturating_mul(element_bytes))
        .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let v = q
        .checked_add(output_offsets[2].saturating_mul(element_bytes))
        .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    let projection = launch_q4_grouped_projection(
        CudaQ4GroupedProjectionExecutionRequest {
            function_table: session.tail.functions,
            plan: session.attention_plan,
            payload_device_addresses: [
                request.attention_payload_device_addresses[0],
                request.attention_payload_device_addresses[1],
                request.attention_payload_device_addresses[2],
                0,
            ],
            output_offsets,
            output_rows: [
                session.query_size as u64,
                session.kv_size as u64,
                session.kv_size as u64,
                0,
            ],
            input_device_address: request.attention_input_device_address,
            output_device_address: request.qkv_output_device_address,
            stream_address: session.tail.stream_address,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: is_q4_grouped_q8_kernel(session.attention_plan.kernel)
                .then_some(session.tail.q8_scratch),
            q8_activation_ready: request.q8_activation_ready(),
            role: "full_attention_input",
            label: "q4_full_block_session.attention_projection_grouped",
        },
        &mut observer,
    )
    .map_err(|error| {
        eprintln!("q4_full_block_attention_projection_failed={error:?}");
        Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED
    })?;
    record_token_body_detail_stage(
        &mut detail_timeline,
        Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED,
    )?;
    let projected_trace = if exact_stage_trace_enabled() {
        let projected_q = trace_exact_device_stage(
            "q4_full_block_session.q_raw",
            session.tail.stream_address,
            q,
            session.query_size,
        )?;
        let projected_k = trace_exact_device_stage(
            "q4_full_block_session.k_raw",
            session.tail.stream_address,
            k,
            session.kv_size,
        )?;
        let projected_v = trace_exact_device_stage(
            "q4_full_block_session.v_raw",
            session.tail.stream_address,
            v,
            session.kv_size,
        )?;
        Some((projected_q, projected_k, projected_v))
    } else {
        None
    };
    let (append_launch_count, append_elapsed_us) = if session.fused_full_attention_append {
        (0, 0)
    } else {
        let append_request = Qwen35FullAttentionAppendRequest {
            append_kv_function_handle: session.append_kv_function_handle,
            k_device_address: k,
            v_device_address: v,
            k_norm_device_address: session.k_norm_device_address,
            k_cache_device_address: session.k_cache_device_address,
            v_cache_device_address: session.v_cache_device_address,
            cache_rows_before: session.cache_rows as usize,
            kv_heads: session.kv_heads,
            head_dim: session.head_dim,
            rope_dim: session.rope_dim,
            rope_theta: session.rope_theta,
            epsilon: session.tail.epsilon,
            stream_address: session.tail.stream_address,
            label: "q4_full_block_session.append_kv",
        };
        let append = if let Some(rotary) = custom_rotary {
            if session.attention_threads == 768 {
                launch_full_attention_append_segmented_supplied_rotary(append_request, rotary)
            } else {
                launch_full_attention_append_supplied_rotary(append_request, rotary)
            }
        } else if session.attention_threads == 256 {
            launch_full_attention_append_host_rotary(append_request)
        } else {
            launch_full_attention_append(append_request)
        }
        .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED)?;
        (append.launch_count, append.elapsed_us)
    };
    // Preserve the diagnostic stage schema. The fused candidate has no device
    // work between projection completion and this marker.
    record_token_body_detail_stage(
        &mut detail_timeline,
        Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED,
    )?;
    let (attention_launch_count, attention_elapsed_us) =
        if q4_decode_bf16_gemm_attention_requested()
            && !session.fused_full_attention_append
            && session.attention_group_heads == 1
        {
            let candidate = q4_decode_bf16_gemm_attention(
                session.kv_dtype,
                q,
                session.q_norm_device_address,
                session.k_cache_device_address,
                session.v_cache_device_address,
                request.attention_core_output_device_address,
                session.cache_rows as usize,
                session.cache_capacity_rows as usize,
                session.heads,
                session.kv_heads,
                session.head_dim,
                session.rope_dim,
                session.rope_theta,
                session.tail.epsilon,
                session.tail.stream_address,
                custom_rotary,
            )?;
            let candidate_launch_count = u32::try_from(
                candidate
                    .kernel_launch_count
                    .saturating_add(candidate.gemm_launch_count),
            )
            .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED)?;
            (candidate_launch_count, candidate.elapsed_us)
        } else {
            let attention = (if session.fused_full_attention_append {
                let request = Qwen35FullAttentionAppendSourceOrderRequest {
                    attention_function_handle: session.fused_append_attention_function_handle,
                    q_device_address: q,
                    k_device_address: k,
                    v_device_address: v,
                    q_norm_device_address: session.q_norm_device_address,
                    k_norm_device_address: session.k_norm_device_address,
                    k_cache_device_address: session.k_cache_device_address,
                    v_cache_device_address: session.v_cache_device_address,
                    output_device_address: request.attention_core_output_device_address,
                    cache_rows_before: session.cache_rows as usize,
                    heads: session.heads,
                    kv_heads: session.kv_heads,
                    head_dim: session.head_dim,
                    rope_dim: session.rope_dim,
                    rope_theta: session.rope_theta,
                    epsilon: session.tail.epsilon,
                    threads: session.attention_threads,
                    numeric_policy: q4_full_attention_numeric_policy(),
                    stream_address: session.tail.stream_address,
                    label: "q4_full_block_session.append_attention_core",
                };
                if let Some(rotary) = custom_rotary {
                    launch_full_attention_append_exact_source_order_supplied_rotary(request, rotary)
                } else {
                    launch_full_attention_append_exact_source_order(request)
                }
            } else {
                let attention_request = Qwen35FullAttentionSourceOrderRequest {
                    attention_function_handle: session.attention_function_handle,
                    q_device_address: q,
                    q_norm_device_address: session.q_norm_device_address,
                    k_cache_device_address: session.k_cache_device_address,
                    v_cache_device_address: session.v_cache_device_address,
                    output_device_address: request.attention_core_output_device_address,
                    cache_rows_before: session.cache_rows as usize,
                    heads: session.heads,
                    kv_heads: session.kv_heads,
                    head_dim: session.head_dim,
                    rope_dim: session.rope_dim,
                    rope_theta: session.rope_theta,
                    epsilon: session.tail.epsilon,
                    threads: session.attention_threads,
                    numeric_policy: q4_full_attention_numeric_policy(),
                    stream_address: session.tail.stream_address,
                    label: "q4_full_block_session.attention_core",
                };
                if let Some(rotary) = custom_rotary {
                    launch_full_attention_exact_source_order_supplied_rotary(
                        attention_request,
                        rotary,
                    )
                } else if session.attention_group_heads > 1 {
                    launch_full_attention_grouped_query(
                        attention_request,
                        session.attention_group_heads as usize,
                    )
                } else if session.attention_threads == 256 {
                    launch_full_attention_exact_source_order(attention_request)
                } else {
                    launch_full_attention_source_order(attention_request)
                }
            })
            .map_err(|error| {
                eprintln!("q4_full_block_attention_core_failed={error:?}");
                Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED
            })?;
            (attention.launch_count, attention.elapsed_us)
        };
    record_token_body_detail_stage(
        &mut detail_timeline,
        Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED,
    )?;
    let host_attention_core =
        if let Some((projected_q, projected_k, projected_v)) = projected_trace.as_ref() {
            let q_norm = trace_exact_device_stage(
                "q4_full_block_session.q_norm",
                session.tail.stream_address,
                session.q_norm_device_address,
                session.head_dim,
            )?;
            let k_norm = trace_exact_device_stage(
                "q4_full_block_session.k_norm",
                session.tail.stream_address,
                session.k_norm_device_address,
                session.head_dim,
            )?;
            let rows = session.cache_rows.saturating_add(1) as usize;
            let cache_values = rows.saturating_mul(session.kv_size);
            let k_cache = trace_kv_device_stage(
                "q4_full_block_session.k_cache",
                session.tail.stream_address,
                session.k_cache_device_address,
                cache_values,
                session.kv_dtype,
            )?;
            let v_cache = trace_kv_device_stage(
                "q4_full_block_session.v_cache",
                session.tail.stream_address,
                session.v_cache_device_address,
                cache_values,
                session.kv_dtype,
            )?;
            let expected_key = host_full_attention_normalize_rotary(
                projected_k,
                &k_norm,
                session.kv_heads,
                session.head_dim,
                session.rope_dim,
                session.cache_rows as usize,
                session.rope_theta,
                session.tail.epsilon,
                session.head_dim,
            );
            let appended_key = &k_cache[cache_values.saturating_sub(session.kv_size)..];
            let appended_value = &v_cache[cache_values.saturating_sub(session.kv_size)..];
            trace_exact_host_stage(
                "q4_full_block_session.k_cache_appended_host_reference",
                &expected_key,
            );
            trace_exact_stage_comparison(
                "q4_full_block_session.k_cache_appended",
                &expected_key,
                appended_key,
            );
            trace_exact_stage_comparison(
                "q4_full_block_session.v_cache_appended",
                projected_v,
                appended_value,
            );
            let host_core = host_full_attention_core_reference(
                projected_q,
                &q_norm,
                &k_cache,
                &v_cache,
                rows,
                session.heads,
                session.kv_heads,
                session.head_dim,
                session.rope_dim,
                session.rope_theta,
                session.tail.epsilon,
            );
            trace_exact_host_stage(
                "q4_full_block_session.attention_core_host_reference",
                &host_core,
            );
            Some(host_core)
        } else {
            None
        };
    if exact_stage_trace_enabled() {
        let device_core = trace_exact_device_stage(
            "q4_full_block_session.attention_core",
            session.tail.stream_address,
            request.attention_core_output_device_address,
            session.heads.saturating_mul(session.head_dim),
        )?;
        if let Some(host_core) = host_attention_core.as_ref() {
            trace_exact_stage_comparison(
                "q4_full_block_session.attention_core",
                host_core,
                &device_core,
            );
        }
    }
    if defer_tail_commit {
        return Ok(Q4FullBlockSessionResultV1 {
            status: Q4_FULL_BLOCK_SESSION_STATUS_OK,
            launch_count: projection
                .launch_count
                .saturating_add(append_launch_count)
                .saturating_add(attention_launch_count),
            execution_ordinal: session.execution_count.saturating_add(1),
            cache_rows_after: session.cache_rows,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            attention_projection_elapsed_us: projection.elapsed_us,
            append_elapsed_us,
            attention_core_elapsed_us: attention_elapsed_us,
            tail_elapsed_us: 0,
            host_stage_returns_avoided: 3,
            static_plan_reuses: 2,
            ..Q4FullBlockSessionResultV1::empty()
        });
    }
    let tail_request = Q4BlockTailSessionExecuteV1 {
        abi_version: Q4_BLOCK_TAIL_SESSION_ABI_V1,
        struct_size: size_of::<Q4BlockTailSessionExecuteV1>() as u32,
        mixer_payload_device_address: request.mixer_payload_device_address,
        gate_payload_device_address: request.gate_payload_device_address,
        up_payload_device_address: request.up_payload_device_address,
        down_payload_device_address: request.down_payload_device_address,
        current_device_address: request.current_device_address,
        mixer_input_device_address: request.attention_core_output_device_address,
        mixer_after_device_address: request.mixer_after_device_address,
        post_norm_device_address: session.post_norm_device_address,
        ffn_input_device_address: request.ffn_input_device_address,
        gate_up_device_address: request.gate_up_device_address,
        activated_device_address: request.activated_device_address,
        output_device_address: request.output_device_address,
        execution_mode: request.execution_mode,
        reserved_u32: 0,
        reserved: [0; 7],
    };
    let tail = execute_block_tail_session_body(
        &mut session.tail,
        &tail_request,
        detail_timeline.as_deref_mut(),
        ffn_timeline.as_deref_mut(),
    )
    .map_err(|_| Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED)?;
    session.execution_count = session.execution_count.saturating_add(1);
    session.cache_rows = session.cache_rows.saturating_add(1);
    Ok(Q4FullBlockSessionResultV1 {
        status: Q4_FULL_BLOCK_SESSION_STATUS_OK,
        launch_count: projection
            .launch_count
            .saturating_add(append_launch_count)
            .saturating_add(attention_launch_count)
            .saturating_add(tail.launch_count),
        execution_ordinal: session.execution_count,
        cache_rows_after: session.cache_rows,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        attention_projection_elapsed_us: projection.elapsed_us,
        append_elapsed_us,
        attention_core_elapsed_us: attention_elapsed_us,
        tail_elapsed_us: tail.elapsed_us,
        host_stage_returns_avoided: 6,
        static_plan_reuses: 4,
        ..Q4FullBlockSessionResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
fn create_linear_block_session_body(
    request: &Q4LinearBlockSessionCreateV1,
) -> Result<Q4LinearBlockSession, i32> {
    let body_variant = sealed_q4_body_variant(
        request.module_source,
        request.body_variant_code(),
        request.source_sha256,
    )
    .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let tail_request = Q4BlockTailSessionCreateV1 {
        abi_version: Q4_BLOCK_TAIL_SESSION_ABI_V1,
        struct_size: size_of::<Q4BlockTailSessionCreateV1>() as u32,
        module_source: request.module_source,
        threads: request.threads,
        batch_size: 1,
        hidden_size: request.hidden_size,
        mixer_input_size: request.value_size,
        intermediate_size: request.intermediate_size,
        module_handle: request.module_handle,
        source_bytes: request.source_bytes,
        source_sha256: request.source_sha256,
        base_function_handles: request.base_function_handles,
        gate_up_f32_function_handle: request.gate_up_f32_function_handle,
        gate_up_q8_function_handle: request.gate_up_q8_function_handle,
        projection_q8_function_handle: request.projection_q8_function_handle,
        projection_q8_residual_function_handle: request.projection_q8_residual_function_handle,
        q8_quantize_function_handle: request.q8_quantize_function_handle,
        projection_q4_warp_row_function_handle: request.projection_q4_warp_row_function_handle,
        ffn_activation_function_handle: request.ffn_activation_function_handle,
        rms_norm_function_handle: request.rms_norm_function_handle,
        residual_rmsnorm_function_handle: request.residual_rmsnorm_function_handle,
        residual_rmsnorm_q8_function_handle: request.residual_rmsnorm_q8_function_handle,
        residual_add_function_handle: request.residual_add_function_handle,
        q8_values_device_address: request.q8_values_device_address,
        q8_scales_device_address: request.q8_scales_device_address,
        q8_capacity_values: request.q8_capacity_values,
        stream_address: request.stream_address,
        epsilon: request.epsilon,
        residual_scale: request.residual_scale,
        reserved_u32: [body_variant.code(), 0],
        projection_q4_batch_warp_tile4_function_handle: request
            .projection_q4_batch_warp_tile4_function_handle,
        projection_q4_batch_warp_tile8_function_handle: request
            .projection_q4_batch_warp_tile8_function_handle,
        reserved: [0; 4],
    };
    if !tail_request.is_well_formed() {
        return Err(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
    }
    let mut tail = create_block_tail_session_body(&tail_request)
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_NOT_APPLICABLE)?;
    tail.functions = tail
        .functions
        .with_q4_warp_row_function_handle(
            usize::try_from(request.projection_q4_warp_row_function_handle)
                .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        )
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let grouped_q8_handle =
        usize::try_from(request.projection_q4_q8_grouped_fixed4_function_handle)
            .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    tail.functions =
        if q4_mmvq_attention_enabled(request.source_sha256, request.threads, Some(body_variant))
            .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?
        {
            tail.functions
                .with_q4_q8_grouped_mmvq4x128_function_handle(grouped_q8_handle)
        } else {
            tail.functions
                .with_q4_q8_grouped_flat_warp_row_fixed4_function_handle(grouped_q8_handle)
        }
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    tail.functions = tail
        .functions
        .with_q4_grouped_warp_row_fixed4_function_handle(
            usize::try_from(request.projection_q4_grouped_fixed4_function_handle)
                .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        )
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let hidden = usize::try_from(request.hidden_size)
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let qkv_size = usize::try_from(request.qkv_size)
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let num_v_heads = usize::try_from(request.num_v_heads)
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let head_v_dim = usize::try_from(request.head_v_dim)
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let value_rows = num_v_heads
        .checked_mul(head_v_dim)
        .ok_or(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let grouped_attention_rows = qkv_size
        .checked_add(value_rows)
        .and_then(|rows| rows.checked_add(num_v_heads))
        .and_then(|rows| rows.checked_add(num_v_heads))
        .ok_or(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
    let attention_request = lokai_backend_cuda::CudaQ4GroupedProjectionRequest {
        projection_count: 4,
        batch_size: 1,
        max_rows: grouped_attention_rows,
        cols: hidden,
        threads: request.threads,
    };
    let attention_plan = match request.attention_input_mode {
        Q4_ATTENTION_INPUT_EXACT_F32 => {
            lokai_backend_cuda::plan_q4_grouped_projection(attention_request)
        }
        Q4_ATTENTION_INPUT_GROUPED_Q8 => {
            lokai_backend_cuda::plan_q4_q8_grouped_flat_projection(attention_request)
        }
        _ => return Err(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT),
    }
    .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_NOT_APPLICABLE)?;
    let attention_plan = if request.attention_input_mode == Q4_ATTENTION_INPUT_GROUPED_Q8 {
        q4_grouped_attention_plan(
            attention_plan,
            request.threads,
            request.source_sha256,
            Some(body_variant),
        )
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_NOT_APPLICABLE)?
    } else {
        attention_plan
    };
    Ok(Q4LinearBlockSession {
        header: Q4BlockSessionHeader {
            magic: Q4_BLOCK_SESSION_MAGIC,
            block_kind: Q4_TOKEN_BODY_BLOCK_KIND_LINEAR,
            block_ordinal: request.block_ordinal,
        },
        tail,
        attention_plan,
        conv_silu_qk_norm_function_handle: usize::try_from(
            request.conv_silu_qk_norm_function_handle,
        )
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        recurrent_function_handle: usize::try_from(request.recurrent_function_handle)
            .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        cached_recurrent_function_handle: usize::try_from(request.cached_recurrent_function_handle)
            .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        cached_recurrent_finalize_function_handle: usize::try_from(
            request.cached_recurrent_finalize_function_handle,
        )
        .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?,
        cached_recurrent_q8_enabled: matches!(
            body_variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
        ),
        cached_recurrent_parallel_state: body_variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128,
        attention_input_mode: request.attention_input_mode,
        conv_tail_device_address: request.conv_tail_device_address,
        recurrent_state_device_address: request.recurrent_state_device_address,
        conv_device_address: request.conv_device_address,
        a_state_device_address: request.a_state_device_address,
        dt_bias_device_address: request.dt_bias_device_address,
        linear_norm_device_address: request.linear_norm_device_address,
        post_norm_device_address: request.post_norm_device_address,
        block_ordinal: request.block_ordinal,
        state_identity_sha256: request.state_identity_sha256,
        cache_rows: request.cache_rows,
        qkv_size,
        num_k_heads: usize::try_from(request.num_k_heads).unwrap_or(0),
        num_v_heads,
        head_k_dim: usize::try_from(request.head_k_dim).unwrap_or(0),
        head_v_dim,
        conv_kernel: usize::try_from(request.conv_kernel).unwrap_or(0),
        direct_ssm_a: request.direct_ssm_a != 0,
        fast_silu: request.fast_silu != 0,
        execution_count: 0,
    })
}

#[cfg(target_os = "linux")]
fn execute_linear_block_session_body(
    session: &mut Q4LinearBlockSession,
    request: &Q4LinearBlockSessionExecuteV1,
    mut detail_timeline: Option<&mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline>,
    mut ffn_timeline: Option<&mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline>,
    defer_tail_commit: bool,
) -> Result<Q4LinearBlockSessionResultV1, i32> {
    use lokai_backend_cuda::qwen35_linear_attention_runtime::{
        launch_linear_attention_step_profiled, Qwen35LinearAttentionStepRequest,
        Qwen35RecurrentLaunchMode,
    };
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        launch_q4_grouped_projection, CudaQ4GroupedProjectionExecutionRequest,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };
    use std::time::Instant;

    if request.block_ordinal != session.block_ordinal
        || request.expected_cache_rows != session.cache_rows
        || request.state_identity_sha256 != session.state_identity_sha256
    {
        return Err(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
    }
    let started = Instant::now();
    let element_bytes = u64::try_from(size_of::<f32>()).unwrap_or(4);
    let output_offsets = [
        0,
        session.qkv_size as u64,
        session
            .qkv_size
            .saturating_add(session.num_v_heads * session.head_v_dim) as u64,
        session
            .qkv_size
            .saturating_add(session.num_v_heads * session.head_v_dim)
            .saturating_add(session.num_v_heads) as u64,
    ];
    let expected_outputs = output_offsets.map(|offset| {
        request
            .qkv_output_device_address
            .checked_add(offset.saturating_mul(element_bytes))
            .unwrap_or(0)
    });
    if expected_outputs
        != [
            request.qkv_output_device_address,
            request.z_output_device_address,
            request.alpha_output_device_address,
            request.beta_output_device_address,
        ]
    {
        return Err(Q4_LINEAR_BLOCK_SESSION_STATUS_NOT_APPLICABLE);
    }
    let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    let projection = launch_q4_grouped_projection(
        CudaQ4GroupedProjectionExecutionRequest {
            function_table: session.tail.functions,
            plan: session.attention_plan,
            payload_device_addresses: request.attention_payload_device_addresses,
            output_offsets,
            output_rows: [
                session.qkv_size as u64,
                (session.num_v_heads * session.head_v_dim) as u64,
                session.num_v_heads as u64,
                session.num_v_heads as u64,
            ],
            input_device_address: request.attention_input_device_address,
            output_device_address: request.qkv_output_device_address,
            stream_address: session.tail.stream_address,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: is_q4_grouped_q8_kernel(session.attention_plan.kernel)
                .then_some(session.tail.q8_scratch),
            q8_activation_ready: request.q8_activation_ready(),
            role: "linear_attention_input",
            label: "q4_linear_block_session.attention_projection_grouped",
        },
        &mut observer,
    )
    .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED)?;
    record_token_body_detail_stage(
        &mut detail_timeline,
        Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED,
    )?;
    let projection_elapsed_us = projection.elapsed_us;
    let projection_quantize_us = 0;
    let projection_launches = projection.launch_count;
    let use_cached_recurrent = request.execution_mode == Q4_BLOCK_EXECUTION_EXACT_CACHED_F32
        || (request.execution_mode == Q4_BLOCK_EXECUTION_CACHED_Q8
            && session.cached_recurrent_q8_enabled);
    let attention = launch_linear_attention_step_profiled(
        Qwen35LinearAttentionStepRequest {
            conv_silu_qk_norm_function_handle: session.conv_silu_qk_norm_function_handle,
            recurrent_function_handle: if use_cached_recurrent {
                session.cached_recurrent_function_handle
            } else {
                session.recurrent_function_handle
            },
            recurrent_finalize_function_handle: if use_cached_recurrent {
                session.cached_recurrent_finalize_function_handle
            } else {
                0
            },
            recurrent_launch_mode: if use_cached_recurrent
                && session.cached_recurrent_parallel_state
            {
                Qwen35RecurrentLaunchMode::ParallelState
            } else if use_cached_recurrent && session.cached_recurrent_finalize_function_handle != 0
            {
                Qwen35RecurrentLaunchMode::Split64
            } else {
                Qwen35RecurrentLaunchMode::Compatibility
            },
            qkv_device_address: request.qkv_output_device_address,
            z_device_address: request.z_output_device_address,
            alpha_device_address: request.alpha_output_device_address,
            beta_device_address: request.beta_output_device_address,
            conv_tail_device_address: session.conv_tail_device_address,
            recurrent_state_device_address: session.recurrent_state_device_address,
            conv_device_address: session.conv_device_address,
            a_state_device_address: session.a_state_device_address,
            dt_bias_device_address: session.dt_bias_device_address,
            linear_norm_device_address: session.linear_norm_device_address,
            output_device_address: request.attention_core_output_device_address,
            qkv_dim: session.qkv_size,
            num_k_heads: session.num_k_heads,
            num_v_heads: session.num_v_heads,
            head_k_dim: session.head_k_dim,
            head_v_dim: session.head_v_dim,
            conv_kernel: session.conv_kernel,
            tail_rows: session.conv_kernel.saturating_sub(1),
            direct_ssm_a: session.direct_ssm_a,
            fast_silu: session.fast_silu,
            epsilon: session.tail.epsilon,
            stream_address: session.tail.stream_address,
            label: "q4_linear_block_session.attention_core",
        },
        detail_timeline.as_deref_mut(),
    )
    .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED)?;
    record_token_body_detail_stage(
        &mut detail_timeline,
        Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED,
    )?;
    if exact_stage_trace_enabled() {
        let _ = trace_exact_device_stage(
            "q4_linear_block_session.attention_core",
            session.tail.stream_address,
            request.attention_core_output_device_address,
            Q4_PROMPT_CORE_VALUES_PER_ROW as usize,
        )?;
    }
    if defer_tail_commit {
        return Ok(Q4LinearBlockSessionResultV1 {
            status: Q4_LINEAR_BLOCK_SESSION_STATUS_OK,
            launch_count: projection_launches.saturating_add(attention.launch_count),
            execution_ordinal: session.execution_count.saturating_add(1),
            cache_rows_after: session.cache_rows,
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            attention_projection_elapsed_us: projection_elapsed_us,
            attention_projection_quantize_us: projection_quantize_us,
            attention_core_elapsed_us: attention.elapsed_us,
            tail_elapsed_us: 0,
            host_stage_returns_avoided: 4,
            static_plan_reuses: 4,
            reserved: [0; 8],
            ..Q4LinearBlockSessionResultV1::empty()
        });
    }
    let tail_request = Q4BlockTailSessionExecuteV1 {
        abi_version: Q4_BLOCK_TAIL_SESSION_ABI_V1,
        struct_size: size_of::<Q4BlockTailSessionExecuteV1>() as u32,
        mixer_payload_device_address: request.mixer_payload_device_address,
        gate_payload_device_address: request.gate_payload_device_address,
        up_payload_device_address: request.up_payload_device_address,
        down_payload_device_address: request.down_payload_device_address,
        current_device_address: request.current_device_address,
        mixer_input_device_address: request.attention_core_output_device_address,
        mixer_after_device_address: request.mixer_after_device_address,
        post_norm_device_address: session.post_norm_device_address,
        ffn_input_device_address: request.ffn_input_device_address,
        gate_up_device_address: request.gate_up_device_address,
        activated_device_address: request.activated_device_address,
        output_device_address: request.output_device_address,
        execution_mode: request.execution_mode,
        reserved_u32: 0,
        reserved: [0; 7],
    };
    let tail = execute_block_tail_session_body(
        &mut session.tail,
        &tail_request,
        detail_timeline.as_deref_mut(),
        ffn_timeline.as_deref_mut(),
    )
    .map_err(|_| Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED)?;
    session.execution_count = session.execution_count.saturating_add(1);
    session.cache_rows = session.cache_rows.saturating_add(1);
    Ok(Q4LinearBlockSessionResultV1 {
        status: Q4_LINEAR_BLOCK_SESSION_STATUS_OK,
        launch_count: projection_launches
            .saturating_add(attention.launch_count)
            .saturating_add(tail.launch_count),
        execution_ordinal: session.execution_count,
        cache_rows_after: session.cache_rows,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        attention_projection_elapsed_us: projection_elapsed_us,
        attention_projection_quantize_us: projection_quantize_us,
        attention_core_elapsed_us: attention.elapsed_us,
        tail_elapsed_us: tail.elapsed_us,
        host_stage_returns_avoided: 8,
        static_plan_reuses: 7,
        reserved: [0; 8],
        ..Q4LinearBlockSessionResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
fn create_block_tail_session_body(
    request: &Q4BlockTailSessionCreateV1,
) -> Result<Q4BlockTailSession, i32> {
    use lokai_backend_cuda::{
        plan_q4_gate_up_silu, plan_q4_q6_projection, CudaQ4GateUpSiluRequest,
        CudaQ4Q6ProjectionRequest, CudaQ4Q6Quantization,
    };

    let body_variant = sealed_q4_body_variant(
        request.module_source,
        request.body_variant_code(),
        request.source_sha256,
    )
    .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    let hidden = usize::try_from(request.hidden_size)
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    let mixer_input = usize::try_from(request.mixer_input_size)
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    let intermediate = usize::try_from(request.intermediate_size)
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    let ffn_call = Q4FfnBodyCallV1 {
        abi_version: Q4_FFN_BODY_COMPONENT_ABI_V1,
        struct_size: size_of::<Q4FfnBodyCallV1>() as u32,
        module_source: request.module_source,
        fuse_down_residual: 1,
        threads: request.threads,
        reserved_u32: 0,
        batch_size: request.batch_size,
        hidden_size: request.hidden_size,
        intermediate_size: request.intermediate_size,
        module_handle: request.module_handle,
        source_bytes: request.source_bytes,
        source_sha256: request.source_sha256,
        base_function_handles: request.base_function_handles,
        gate_up_q8_function_handle: request.gate_up_q8_function_handle,
        down_q8_function_handle: request.projection_q8_function_handle,
        down_q8_residual_function_handle: request.projection_q8_residual_function_handle,
        q8_quantize_function_handle: request.q8_quantize_function_handle,
        residual_add_function_handle: 0,
        gate_payload_device_address: 1,
        up_payload_device_address: 1,
        down_payload_device_address: 1,
        input_device_address: 1,
        activated_device_address: 1,
        residual_device_address: 1,
        output_device_address: 1,
        q8_values_device_address: request.q8_values_device_address,
        q8_scales_device_address: request.q8_scales_device_address,
        q8_capacity_values: request.q8_capacity_values,
        stream_address: request.stream_address,
        reserved: [0; 8],
    };
    let functions = function_table(&ffn_call)?
        .with_q4_gate_up_silu_warp_row_function_handle(
            usize::try_from(request.gate_up_f32_function_handle).unwrap_or(0),
        )
        .and_then(|table| {
            table.with_q4_warp_row_function_handle(
                usize::try_from(request.projection_q4_warp_row_function_handle).unwrap_or(0),
            )
        })
        .and_then(|table| {
            table.with_q4_batch_warp_tile4_function_handle(
                usize::try_from(request.projection_q4_batch_warp_tile4_function_handle)
                    .unwrap_or(0),
            )
        })
        .and_then(|table| {
            table.with_q4_batch_warp_tile8_function_handle(
                usize::try_from(request.projection_q4_batch_warp_tile8_function_handle)
                    .unwrap_or(0),
            )
        })
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    let projection_request = |rows, cols| CudaQ4Q6ProjectionRequest {
        quantization: CudaQ4Q6Quantization::Q4K,
        batch_size: 1,
        rows,
        cols,
        threads: request.threads,
        row_tile: 1,
        q4_batch_tile_enabled: false,
        q4_batch_tile_strict: false,
        q4_batch_tile_rows: 4,
        q4_batch_warp_tile4_enabled: false,
        q4_batch_warp_tile4_strict: false,
        q4_batch_warp_tile8_enabled: false,
        q4_batch_warp_tile8_strict: false,
        q4_multi_warp_row_enabled: false,
        q4_multi_warp_row_strict: false,
        q4_multi_warps_per_row: 4,
        q4_warp_row_enabled: false,
        q4_warp_row_strict: false,
    };
    let mut mixer_projection_request = projection_request(hidden, mixer_input);
    mixer_projection_request.q4_warp_row_enabled = true;
    mixer_projection_request.q4_warp_row_strict = true;
    let mixer_plan_f32 = plan_q4_q6_projection(mixer_projection_request)
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE)?;
    let mixer_plan_q8 = mixer_plan_f32
        .with_q4_q8_activation_warp_rows(request.threads)
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE)?;
    let mixer_plan_q8 = q4_mixer_plan(
        mixer_plan_q8,
        request.threads,
        request.source_sha256,
        Some(body_variant),
    )
    .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE)?;
    let mut gate_up_projection_request = projection_request(intermediate, hidden);
    gate_up_projection_request.q4_warp_row_enabled = true;
    gate_up_projection_request.q4_warp_row_strict = true;
    let gate_up_plan_f32 = plan_q4_q6_projection(gate_up_projection_request)
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE)?;
    let gate_up_plan_q8 = plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
        batch_size: 1,
        rows: intermediate,
        cols: hidden,
        threads: request.threads,
        q8_activation_dp4a: true,
    })
    .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE)?;
    let gate_up_plan_q8 =
        q4_gate_up_plan(gate_up_plan_q8, request.source_sha256, Some(body_variant))
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE)?;
    let mut down_projection_request = projection_request(hidden, intermediate);
    down_projection_request.q4_warp_row_enabled = true;
    down_projection_request.q4_warp_row_strict = true;
    let down_plan_f32 = plan_q4_q6_projection(down_projection_request)
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE)?;
    let down_plan_q8 = q4_down_plan(
        down_plan_f32,
        request.threads,
        request.source_sha256,
        Some(body_variant),
    )
    .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE)?;
    let cooperative_ffn_plan = if body_variant
        == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
    {
        Some(
            lokai_backend_cuda::q4_cooperative_ffn_runtime::bind_q4_cooperative_ffn_plan(
                usize::try_from(request.module_handle)
                    .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?,
            )
            .map_err(|error| {
                report_q4_tail_failure("cooperative_ffn_bind", &error);
                Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE
            })?,
        )
    } else {
        None
    };
    let gate_up_output_quant_plan = if body_variant
        == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
    {
        Some(
            lokai_backend_cuda::q4_gate_up_output_quant_runtime::bind_q4_gate_up_output_quant_plan(
                usize::try_from(request.module_handle)
                    .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?,
                intermediate,
            )
            .map_err(|error| {
                report_q4_tail_failure("gate_up_output_quant_bind", &error);
                Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE
            })?,
        )
    } else {
        None
    };
    Ok(Q4BlockTailSession {
        _prompt_resources: q4_prompt_resource_registry().lock()
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?
            .acquire(request.stream_address, || Q4PromptResources {
                stream_address: request.stream_address,
                projection: None,
                attention: std::collections::HashMap::new(),
            }),
        body_variant,
        cooperative_ffn_plan,
        gate_up_output_quant_plan,
        functions,
        mixer_plan_q8,
        mixer_plan_f32,
        gate_up_plan_q8,
        gate_up_plan_f32,
        down_plan_f32,
        down_plan_q8,
        ffn_activation_function_handle: usize::try_from(request.ffn_activation_function_handle)
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?,
        rms_norm_function_handle: usize::try_from(request.rms_norm_function_handle)
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?,
        residual_rmsnorm_function_handle: usize::try_from(request.residual_rmsnorm_function_handle)
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?,
        residual_rmsnorm_q8_function_handle: usize::try_from(
            request.residual_rmsnorm_q8_function_handle,
        )
        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?,
        residual_add_function_handle: usize::try_from(request.residual_add_function_handle)
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?,
        q8_scratch: lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ActivationScratch {
            values_device_address: request.q8_values_device_address,
            scales_device_address: request.q8_scales_device_address,
            capacity_values: usize::try_from(request.q8_capacity_values)
                .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?,
        },
        stream_address: request.stream_address,
        hidden,
        intermediate,
        residual_scale: request.residual_scale,
        epsilon: request.epsilon,
        execution_count: 0,
    })
}

#[cfg(target_os = "linux")]
fn report_q4_tail_failure(stage: &str, error: &impl std::fmt::Debug) {
    if std::env::var("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
        .ok()
        .is_some_and(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
    {
        eprintln!("q4_block_tail_failure:stage={stage},error={error:?}");
    }
}

#[cfg(target_os = "linux")]
fn q4_gate_up_output_q8_scratch(
    session: &Q4BlockTailSession,
) -> Result<lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ActivationScratch, i32> {
    use lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ActivationScratch;

    let capacity = session.q8_scratch.capacity_values;
    if capacity < session.intermediate || capacity == 0 || capacity % 32 != 0 {
        return Err(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT);
    }
    let scale_bytes = capacity
        .checked_div(32)
        .and_then(|groups| groups.checked_mul(size_of::<f32>()))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    let capacity_bytes =
        u64::try_from(capacity).map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    let values_device_address = session
        .q8_scratch
        .scales_device_address
        .checked_add(scale_bytes)
        .ok_or(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    let scales_device_address = values_device_address
        .checked_add(capacity_bytes)
        .ok_or(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
    Ok(CudaQ4Q8ActivationScratch {
        values_device_address,
        scales_device_address,
        capacity_values: capacity,
    })
}

#[cfg(target_os = "linux")]
fn execute_block_tail_session_body(
    session: &mut Q4BlockTailSession,
    request: &Q4BlockTailSessionExecuteV1,
    mut detail_timeline: Option<&mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline>,
    mut ffn_timeline: Option<&mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline>,
) -> Result<Q4BlockTailSessionResultV1, i32> {
    use lokai_backend_cuda::pointwise_runtime::{
        launch_ffn_activation_multiply, launch_resident_f32_add_scaled,
        launch_residual_rmsnorm_pair_inplace, launch_residual_rmsnorm_q8_pair_inplace,
        launch_rms_norm, CudaFfnActMulRequest, CudaFfnActivation, CudaResidentAddScaledRequest,
        CudaResidualRmsNormPairRequest, CudaResidualRmsNormQ8PairRequest, CudaRmsNormRequest,
    };
    use lokai_backend_cuda::q4_gate_up_runtime::{
        launch_q4_gate_up_silu, CudaQ4GateUpExecutionRequest,
    };
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        launch_q4_q6_projection, CudaQ4Q6ProjectionExecutionRequest, CudaQ4Q8ResidualFusion,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };
    use std::time::Instant;

    let started = Instant::now();
    let exact_f32 = q4_block_execution_mode_is_exact_f32(request.execution_mode);
    let mixer_plan = if exact_f32 {
        session.mixer_plan_f32
    } else {
        session.mixer_plan_q8
    };
    let down_plan = if exact_f32 {
        session.down_plan_f32
    } else {
        session.down_plan_q8
    };
    let mixer_q8_activation = (!exact_f32).then_some(session.q8_scratch);
    let gate_q8_activation = (!exact_f32).then_some(session.q8_scratch);
    let mut down_q8_activation = (!exact_f32).then_some(session.q8_scratch);
    let mut down_q8_activation_ready = false;
    let mut mixer_observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    let mixer = launch_q4_q6_projection(
        CudaQ4Q6ProjectionExecutionRequest {
            function_table: session.functions,
            plan: mixer_plan,
            payload_device_address: request.mixer_payload_device_address,
            input_device_address: request.mixer_input_device_address,
            output_device_address: request.mixer_after_device_address,
            stream_address: session.stream_address,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: mixer_q8_activation,
            q8_activation_ready: false,
            q4_q8_residual_fusion: None,
            role: "attention_output",
            label: "q4_block_tail_session.mixer",
        },
        &mut mixer_observer,
    )
    .map_err(|error| {
        report_q4_tail_failure("mixer", &error);
        Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
    })?;
    record_token_body_detail_stage(
        &mut detail_timeline,
        Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
    )?;
    if exact_stage_trace_enabled() {
        let _ = trace_exact_device_stage(
            "q4_block_tail_session.mixer_output",
            session.stream_address,
            request.mixer_after_device_address,
            session.hidden,
        )?;
    }
    let fused_norm_q8_stage_trace = !exact_f32
        && session.residual_rmsnorm_q8_function_handle != 0
        && exact_stage_trace_enabled()
        && claim_fused_norm_q8_stage_trace();
    let mixer_raw_trace = if (exact_f32 || fused_norm_q8_stage_trace) && exact_stage_trace_enabled()
    {
        Some(trace_exact_device_stage(
            "q4_block_tail_session.mixer_raw",
            session.stream_address,
            request.mixer_after_device_address,
            session.hidden,
        )?)
    } else {
        None
    };
    let mut host_mixer_residual_trace = None;
    let (norm_launch_count, norm_elapsed_us) = if exact_f32 {
        let residual = launch_resident_f32_add_scaled(CudaResidentAddScaledRequest {
            function_handle: session.residual_add_function_handle,
            lhs_device_address: request.current_device_address,
            rhs_device_address: request.mixer_after_device_address,
            output_device_address: request.mixer_after_device_address,
            total: session.hidden,
            scale: session.residual_scale,
            stream_address: session.stream_address,
            label: "q4_block_tail_session.mixer_residual",
        })
        .map_err(|error| {
            report_q4_tail_failure("mixer_residual", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        if let Some(mixer_raw) = mixer_raw_trace.as_ref() {
            let current = trace_exact_device_stage(
                "q4_block_tail_session.current",
                session.stream_address,
                request.current_device_address,
                session.hidden,
            )?;
            let mixer_residual = trace_exact_device_stage(
                "q4_block_tail_session.mixer_residual",
                session.stream_address,
                request.mixer_after_device_address,
                session.hidden,
            )?;
            let host_mixer_residual = current
                .iter()
                .zip(mixer_raw)
                .map(|(lhs, rhs)| lhs + rhs)
                .collect::<Vec<_>>();
            trace_exact_host_stage(
                "q4_block_tail_session.mixer_residual_host_reference",
                &host_mixer_residual,
            );
            trace_exact_stage_comparison(
                "q4_block_tail_session.mixer_residual",
                &host_mixer_residual,
                &mixer_residual,
            );
            host_mixer_residual_trace = Some(host_mixer_residual);
        }
        let norm = launch_rms_norm(CudaRmsNormRequest {
            function_handle: session.rms_norm_function_handle,
            input_device_address: request.mixer_after_device_address,
            scale_device_address: request.post_norm_device_address,
            output_device_address: request.ffn_input_device_address,
            rows: 1,
            cols: session.hidden,
            epsilon: session.epsilon,
            stream_address: session.stream_address,
            label: "q4_block_tail_session.post_attention_norm",
        })
        .map_err(|error| {
            report_q4_tail_failure("post_attention_norm", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        if let Some(host_mixer_residual) = host_mixer_residual_trace.as_ref() {
            let post_norm = trace_exact_device_stage(
                "q4_block_tail_session.post_norm_weight",
                session.stream_address,
                request.post_norm_device_address,
                session.hidden,
            )?;
            let ffn_input = trace_exact_device_stage(
                "q4_block_tail_session.ffn_input",
                session.stream_address,
                request.ffn_input_device_address,
                session.hidden,
            )?;
            let mut sum = 0.0f64;
            for value in host_mixer_residual {
                let value = f64::from(*value);
                sum += value * value;
            }
            let inv = 1.0f64
                / (sum / host_mixer_residual.len() as f64 + f64::from(session.epsilon)).sqrt();
            let host_ffn_input = host_mixer_residual
                .iter()
                .zip(&post_norm)
                .map(|(value, weight)| (f64::from(*value) * inv * f64::from(*weight)) as f32)
                .collect::<Vec<_>>();
            trace_exact_host_stage(
                "q4_block_tail_session.ffn_input_host_reference",
                &host_ffn_input,
            );
            trace_exact_stage_comparison(
                "q4_block_tail_session.ffn_input",
                &host_ffn_input,
                &ffn_input,
            );
        }
        (
            residual.launch_count.saturating_add(norm.launch_count),
            residual.elapsed_us.saturating_add(norm.elapsed_us),
        )
    } else if session.residual_rmsnorm_q8_function_handle != 0 {
        let norm = launch_residual_rmsnorm_q8_pair_inplace(CudaResidualRmsNormQ8PairRequest {
            function_handle: session.residual_rmsnorm_q8_function_handle,
            current_device_address: request.current_device_address,
            residual_device_address: request.mixer_after_device_address,
            scale_device_address: request.post_norm_device_address,
            output_device_address: request.ffn_input_device_address,
            q8_values_device_address: session.q8_scratch.values_device_address,
            q8_scales_device_address: session.q8_scratch.scales_device_address,
            q8_capacity_values: session.q8_scratch.capacity_values,
            rows: 1,
            cols: session.hidden,
            residual_scale: session.residual_scale,
            epsilon: session.epsilon,
            stream_address: session.stream_address,
            label: "q4_block_tail_session.residual_rmsnorm_q8",
        })
        .map_err(|error| {
            report_q4_tail_failure("residual_rmsnorm_q8", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        if fused_norm_q8_stage_trace {
            let current = trace_exact_device_stage(
                "q4_block_tail_session.fused_q8.current",
                session.stream_address,
                request.current_device_address,
                session.hidden,
            )?;
            let mixer_residual = trace_exact_device_stage(
                "q4_block_tail_session.fused_q8.mixer_residual",
                session.stream_address,
                request.mixer_after_device_address,
                session.hidden,
            )?;
            let ffn_input = trace_exact_device_stage(
                "q4_block_tail_session.fused_q8.ffn_input",
                session.stream_address,
                request.ffn_input_device_address,
                session.hidden,
            )?;
            let post_norm = trace_exact_device_stage(
                "q4_block_tail_session.fused_q8.post_norm_weight",
                session.stream_address,
                request.post_norm_device_address,
                session.hidden,
            )?;
            let mixer_raw = mixer_raw_trace
                .as_ref()
                .ok_or(Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
            let host_mixer_residual = current
                .iter()
                .zip(mixer_raw)
                .map(|(lhs, rhs)| lhs + session.residual_scale * rhs)
                .collect::<Vec<_>>();
            trace_exact_host_stage(
                "q4_block_tail_session.fused_q8.mixer_residual_host_reference",
                &host_mixer_residual,
            );
            trace_exact_stage_comparison(
                "q4_block_tail_session.fused_q8.mixer_residual",
                &host_mixer_residual,
                &mixer_residual,
            );
            let mut sum = 0.0f64;
            for value in &host_mixer_residual {
                let value = f64::from(*value);
                sum += value * value;
            }
            let inv = 1.0f64
                / (sum / host_mixer_residual.len() as f64 + f64::from(session.epsilon)).sqrt();
            let host_ffn_input = host_mixer_residual
                .iter()
                .zip(&post_norm)
                .map(|(value, weight)| (f64::from(*value) * inv * f64::from(*weight)) as f32)
                .collect::<Vec<_>>();
            trace_exact_host_stage(
                "q4_block_tail_session.fused_q8.ffn_input_host_reference",
                &host_ffn_input,
            );
            trace_exact_stage_comparison(
                "q4_block_tail_session.fused_q8.ffn_input",
                &host_ffn_input,
                &ffn_input,
            );
        }
        (norm.launch_count, norm.elapsed_us)
    } else {
        let norm = launch_residual_rmsnorm_pair_inplace(CudaResidualRmsNormPairRequest {
            function_handle: session.residual_rmsnorm_function_handle,
            current_device_address: request.current_device_address,
            residual_device_address: request.mixer_after_device_address,
            scale_device_address: request.post_norm_device_address,
            output_device_address: request.ffn_input_device_address,
            rows: 1,
            cols: session.hidden,
            residual_scale: session.residual_scale,
            epsilon: session.epsilon,
            stream_address: session.stream_address,
            label: "q4_block_tail_session.residual_rmsnorm",
        })
        .map_err(|error| {
            report_q4_tail_failure("residual_rmsnorm", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        (norm.launch_count, norm.elapsed_us)
    };
    if exact_stage_trace_enabled() {
        let _ = trace_exact_device_stage(
            "q4_block_tail_session.ffn_input_output",
            session.stream_address,
            request.ffn_input_device_address,
            session.hidden,
        )?;
    }
    if !exact_f32 {
        if let Some(plan) = session.cooperative_ffn_plan {
            if let Some(timeline) = ffn_timeline.as_deref_mut() {
                timeline
                    .record()
                    .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
            }
            let ffn = lokai_backend_cuda::q4_cooperative_ffn_runtime::launch_q4_cooperative_ffn(
                lokai_backend_cuda::q4_cooperative_ffn_runtime::CudaQ4CooperativeFfnRequest {
                    plan,
                    q8_values_device_address: session.q8_scratch.values_device_address,
                    q8_scales_device_address: session.q8_scratch.scales_device_address,
                    gate_payload_device_address: request.gate_payload_device_address,
                    up_payload_device_address: request.up_payload_device_address,
                    activated_device_address: request.activated_device_address,
                    down_payload_device_address: request.down_payload_device_address,
                    residual_device_address: request.mixer_after_device_address,
                    output_device_address: request.output_device_address,
                    hidden: session.hidden,
                    intermediate: session.intermediate,
                    residual_scale: 1.0,
                    stream_address: session.stream_address,
                },
            )
            .map_err(|error| {
                report_q4_tail_failure("cooperative_ffn_execute", &error);
                Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
            })?;
            if let Some(timeline) = ffn_timeline.as_deref_mut() {
                for _ in 0..3 {
                    timeline
                        .record()
                        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
                }
            }
            for _ in 0..2 {
                record_token_body_detail_stage(
                    &mut detail_timeline,
                    Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
                )?;
            }
            session.execution_count = session.execution_count.saturating_add(1);
            return Ok(Q4BlockTailSessionResultV1 {
                status: Q4_BLOCK_TAIL_SESSION_STATUS_OK,
                launch_count: mixer
                    .launch_count
                    .saturating_add(norm_launch_count)
                    .saturating_add(ffn.launch_count),
                execution_ordinal: session.execution_count,
                elapsed_us: started.elapsed().as_micros() as u64,
                mixer_elapsed_us: mixer.elapsed_us,
                mixer_quantize_us: mixer.quantize_us,
                residual_rmsnorm_elapsed_us: norm_elapsed_us,
                ffn_elapsed_us: ffn.elapsed_us,
                gate_up_elapsed_us: ffn.elapsed_us,
                gate_up_quantize_us: 0,
                down_elapsed_us: 0,
                down_quantize_us: 0,
                host_stage_returns_avoided: 4,
                down_residual_fused: 1,
                static_plan_reuses: 3,
                ..Q4BlockTailSessionResultV1::empty()
            });
        }
    }
    let fused_q8_ready = !exact_f32
        && session.residual_rmsnorm_q8_function_handle != 0
        && !fused_norm_q8_requantize_enabled();
    let (gate_up_elapsed_us, gate_up_quantize_us, gate_up_launch_count) = if exact_f32 {
        let element_bytes = u64::try_from(size_of::<f32>())
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
        let up_output_device_address = request
            .gate_up_device_address
            .checked_add(
                u64::try_from(session.intermediate)
                    .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?
                    .saturating_mul(element_bytes),
            )
            .ok_or(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
        if let Some(timeline) = ffn_timeline.as_deref_mut() {
            timeline
                .record()
                .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
        }
        let mut launch_projection =
            |payload_device_address, output_device_address, role, label| -> Result<_, i32> {
                let projection = CudaQ4Q6ProjectionExecutionRequest {
                    function_table: session.functions,
                    plan: session.gate_up_plan_f32,
                    payload_device_address,
                    input_device_address: request.ffn_input_device_address,
                    output_device_address,
                    stream_address: session.stream_address,
                    alpha: 1.0,
                    beta: 0.0,
                    q8_activation: None,
                    q8_activation_ready: false,
                    q4_q8_residual_fusion: None,
                    role,
                    label,
                };
                if let Some(timeline) = ffn_timeline.as_deref_mut() {
                    let mut observer = Q4FfnLaunchTimelineObserver::new(timeline, &["projection"]);
                    let receipt =
                        launch_q4_q6_projection(projection, &mut observer).map_err(|error| {
                            report_q4_tail_failure(role, &error);
                            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
                        })?;
                    observer
                        .finish_sequence()
                        .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
                    Ok(receipt)
                } else {
                    let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
                    launch_q4_q6_projection(projection, &mut observer).map_err(|error| {
                        report_q4_tail_failure(role, &error);
                        Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
                    })
                }
            };
        let gate = launch_projection(
            request.gate_payload_device_address,
            request.gate_up_device_address,
            "ffn_gate",
            "q4_block_tail_session.gate",
        )?;
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        let up = launch_projection(
            request.up_payload_device_address,
            up_output_device_address,
            "ffn_up",
            "q4_block_tail_session.up",
        )?;
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        if exact_stage_trace_enabled() {
            let _ = trace_exact_device_stage(
                "q4_block_tail_session.ffn_gate",
                session.stream_address,
                request.gate_up_device_address,
                session.intermediate,
            )?;
            let _ = trace_exact_device_stage(
                "q4_block_tail_session.ffn_up",
                session.stream_address,
                up_output_device_address,
                session.intermediate,
            )?;
        }
        let activation = launch_ffn_activation_multiply(CudaFfnActMulRequest {
            function_handle: session.ffn_activation_function_handle,
            gate_device_address: request.gate_up_device_address,
            up_device_address: up_output_device_address,
            output_device_address: request.activated_device_address,
            rows: 1,
            cols: session.intermediate,
            activation: CudaFfnActivation::Silu,
            stream_address: session.stream_address,
            label: "q4_block_tail_session.activation",
        })
        .map_err(|error| {
            report_q4_tail_failure("activation", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
        if let Some(timeline) = ffn_timeline.as_deref_mut() {
            timeline
                .record()
                .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
        }
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        if exact_stage_trace_enabled() {
            let _ = trace_exact_device_stage(
                "q4_block_tail_session.ffn_activated",
                session.stream_address,
                request.activated_device_address,
                session.intermediate,
            )?;
        }
        (
            gate.elapsed_us
                .saturating_add(up.elapsed_us)
                .saturating_add(activation.elapsed_us),
            0,
            gate.launch_count
                .saturating_add(up.launch_count)
                .saturating_add(activation.launch_count),
        )
    } else if let Some(plan) = session.gate_up_output_quant_plan {
        if !fused_q8_ready {
            report_q4_tail_failure(
                "gate_up_output_quant_input",
                &"fused_norm_q8_input_not_ready",
            );
            return Err(Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE);
        }
        let output_q8 = q4_gate_up_output_q8_scratch(session)?;
        if let Some(timeline) = ffn_timeline.as_deref_mut() {
            timeline
                .record()
                .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
        }
        let gate_up = lokai_backend_cuda::q4_gate_up_output_quant_runtime::launch_q4_gate_up_output_quant(
            lokai_backend_cuda::q4_gate_up_output_quant_runtime::CudaQ4GateUpOutputQuantRequest {
                plan,
                input_q8_values_device_address: session.q8_scratch.values_device_address,
                input_q8_scales_device_address: session.q8_scratch.scales_device_address,
                gate_payload_device_address: request.gate_payload_device_address,
                up_payload_device_address: request.up_payload_device_address,
                activated_device_address: request.activated_device_address,
                output_q8_values_device_address: output_q8.values_device_address,
                output_q8_scales_device_address: output_q8.scales_device_address,
                hidden: session.hidden,
                intermediate: session.intermediate,
                stream_address: session.stream_address,
            },
        )
        .map_err(|error| {
            report_q4_tail_failure("gate_up_output_quant", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
        if let Some(timeline) = ffn_timeline.as_deref_mut() {
            // Keep the established four-event FFN profile contract. The empty
            // interval denotes quantization performed inside the gate/up launch.
            timeline
                .record()
                .and_then(|_| timeline.record())
                .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
        }
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        down_q8_activation = Some(output_q8);
        down_q8_activation_ready = true;
        (gate_up.elapsed_us, 0, gate_up.launch_count)
    } else {
        let gate_request = CudaQ4GateUpExecutionRequest {
            function_table: session.functions,
            plan: session.gate_up_plan_q8,
            gate_payload_device_address: request.gate_payload_device_address,
            up_payload_device_address: request.up_payload_device_address,
            input_device_address: request.ffn_input_device_address,
            output_device_address: request.activated_device_address,
            stream_address: session.stream_address,
            q8_activation: gate_q8_activation,
            q8_activation_ready: fused_q8_ready,
            role: "ffn_gate_up",
            label: "q4_block_tail_session.gate_up",
        };
        let gate_up = if let Some(timeline) = ffn_timeline.as_deref_mut() {
            timeline
                .record()
                .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
            let expected_stages: &[&str] = if fused_q8_ready {
                &["q4_gate_up_silu"]
            } else {
                &["q8_activation_quantize", "q4_gate_up_silu"]
            };
            let mut observer = Q4FfnLaunchTimelineObserver::new(timeline, expected_stages);
            let receipt = launch_q4_gate_up_silu(gate_request, &mut observer).map_err(|error| {
                report_q4_tail_failure("gate_up", &error);
                Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
            })?;
            observer
                .finish_sequence()
                .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
            receipt
        } else {
            let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
            launch_q4_gate_up_silu(gate_request, &mut observer).map_err(|error| {
                report_q4_tail_failure("gate_up", &error);
                Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
            })?
        };
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        (
            gate_up.elapsed_us,
            gate_up.quantize_us,
            gate_up.launch_count,
        )
    };
    if exact_stage_trace_enabled() {
        let _ = trace_exact_device_stage(
            "q4_block_tail_session.ffn_activated_output",
            session.stream_address,
            request.activated_device_address,
            session.intermediate,
        )?;
    }
    let down_request = CudaQ4Q6ProjectionExecutionRequest {
        function_table: session.functions,
        plan: down_plan,
        payload_device_address: request.down_payload_device_address,
        input_device_address: request.activated_device_address,
        output_device_address: request.output_device_address,
        stream_address: session.stream_address,
        alpha: 1.0,
        beta: 0.0,
        q8_activation: down_q8_activation,
        q8_activation_ready: down_q8_activation_ready,
        q4_q8_residual_fusion: (!exact_f32).then_some(CudaQ4Q8ResidualFusion {
            residual_device_address: request.mixer_after_device_address,
            scale: 1.0,
        }),
        role: "ffn_down",
        label: "q4_block_tail_session.down",
    };
    let down = if let Some(timeline) = ffn_timeline.as_deref_mut() {
        let expected_launches: &[&str] = if exact_f32 || down_q8_activation_ready {
            &["projection"]
        } else {
            &["q8_activation_quantize", "projection"]
        };
        let mut observer = Q4FfnLaunchTimelineObserver::new(timeline, expected_launches);
        let receipt = launch_q4_q6_projection(down_request, &mut observer).map_err(|error| {
            report_q4_tail_failure("down", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
        observer
            .finish_sequence()
            .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
        receipt
    } else {
        let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
        launch_q4_q6_projection(down_request, &mut observer).map_err(|error| {
            report_q4_tail_failure("down", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?
    };
    record_token_body_detail_stage(
        &mut detail_timeline,
        Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
    )?;
    if exact_f32 && exact_stage_trace_enabled() {
        let _ = trace_exact_device_stage(
            "q4_block_tail_session.down_raw",
            session.stream_address,
            request.output_device_address,
            session.hidden,
        )?;
    }
    let residual = if exact_f32 {
        let receipt = launch_resident_f32_add_scaled(CudaResidentAddScaledRequest {
            function_handle: session.residual_add_function_handle,
            lhs_device_address: request.mixer_after_device_address,
            rhs_device_address: request.output_device_address,
            output_device_address: request.output_device_address,
            total: session.hidden,
            scale: 1.0,
            stream_address: session.stream_address,
            label: "q4_block_tail_session.ffn_residual",
        })
        .map_err(|error| {
            report_q4_tail_failure("ffn_residual", &error);
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
        })?;
        if let Some(timeline) = ffn_timeline.as_deref_mut() {
            timeline
                .record()
                .map_err(|_| Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED)?;
        }
        record_token_body_detail_stage(
            &mut detail_timeline,
            Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
        )?;
        Some(receipt)
    } else {
        None
    };
    if exact_stage_trace_enabled() {
        let _ = trace_exact_device_stage(
            "q4_block_tail_session.block_output",
            session.stream_address,
            request.output_device_address,
            session.hidden,
        )?;
    }
    session.execution_count = session.execution_count.saturating_add(1);
    let residual_elapsed_us = residual.as_ref().map_or(0, |receipt| receipt.elapsed_us);
    let ffn_elapsed_us = gate_up_elapsed_us
        .saturating_add(down.elapsed_us)
        .saturating_add(residual_elapsed_us);
    Ok(Q4BlockTailSessionResultV1 {
        status: Q4_BLOCK_TAIL_SESSION_STATUS_OK,
        launch_count: mixer
            .launch_count
            .saturating_add(norm_launch_count)
            .saturating_add(gate_up_launch_count)
            .saturating_add(down.launch_count)
            .saturating_add(residual.as_ref().map_or(0, |receipt| receipt.launch_count)),
        execution_ordinal: session.execution_count,
        elapsed_us: started.elapsed().as_micros() as u64,
        mixer_elapsed_us: mixer.elapsed_us,
        mixer_quantize_us: mixer.quantize_us,
        residual_rmsnorm_elapsed_us: norm_elapsed_us,
        ffn_elapsed_us,
        gate_up_elapsed_us,
        gate_up_quantize_us,
        down_elapsed_us: down.elapsed_us,
        down_quantize_us: down.quantize_us,
        host_stage_returns_avoided: 4,
        down_residual_fused: u32::from(!exact_f32),
        static_plan_reuses: if exact_f32 { 4 } else { 3 },
        ..Q4BlockTailSessionResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn create_q4_block_tail_session(
    request: *const Q4BlockTailSessionCreateV1,
    session_out: *mut Q4BlockTailSessionHandleV1,
) -> i32 {
    if request.is_null() || session_out.is_null() {
        return Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT;
    }
    unsafe { *session_out = ptr::null_mut() };
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let request = request
            .as_ref()
            .ok_or(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
        if !request.is_well_formed() {
            return Err(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT);
        }
        create_block_tail_session_body(request)
    }))
    .unwrap_or(Err(Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED));
    match outcome {
        Ok(session) => {
            unsafe { *session_out = Box::into_raw(Box::new(session)).cast() };
            Q4_BLOCK_TAIL_SESSION_STATUS_OK
        }
        Err(status) => status,
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn execute_q4_block_tail_session(
    session: Q4BlockTailSessionHandleV1,
    request: *const Q4BlockTailSessionExecuteV1,
    result: *mut Q4BlockTailSessionResultV1,
) -> i32 {
    if session.is_null() || request.is_null() || result.is_null() {
        return Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let request = request
            .as_ref()
            .ok_or(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT)?;
        if !request.is_well_formed() {
            return Err(Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT);
        }
        execute_block_tail_session_body(
            &mut *session.cast::<Q4BlockTailSession>(),
            request,
            None,
            None,
        )
    }))
    .unwrap_or(Err(Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4BlockTailSessionResultV1 {
        status,
        ..Q4BlockTailSessionResultV1::empty()
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn destroy_q4_block_tail_session(session: Q4BlockTailSessionHandleV1) {
    if !session.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(session.cast::<Q4BlockTailSession>()));
        }));
    }
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn create_q4_block_tail_session(
    _request: *const Q4BlockTailSessionCreateV1,
    session_out: *mut Q4BlockTailSessionHandleV1,
) -> i32 {
    if !session_out.is_null() {
        unsafe { *session_out = ptr::null_mut() };
    }
    Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn execute_q4_block_tail_session(
    _session: Q4BlockTailSessionHandleV1,
    _request: *const Q4BlockTailSessionExecuteV1,
    result: *mut Q4BlockTailSessionResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4BlockTailSessionResultV1 {
                status: Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED,
                ..Q4BlockTailSessionResultV1::empty()
            }
        };
    }
    Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn destroy_q4_block_tail_session(_session: Q4BlockTailSessionHandleV1) {}

#[cfg(target_os = "linux")]
unsafe extern "C" fn create_q4_full_block_session(
    request: *const Q4FullBlockSessionCreateV1,
    session_out: *mut Q4FullBlockSessionHandleV1,
) -> i32 {
    if request.is_null() || session_out.is_null() {
        return Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT;
    }
    unsafe { *session_out = ptr::null_mut() };
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let request = request
            .as_ref()
            .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
        if !request.is_well_formed() {
            return Err(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
        }
        create_full_block_session_body(request)
    }))
    .unwrap_or(Err(Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED));
    match outcome {
        Ok(session) => {
            unsafe { *session_out = Box::into_raw(Box::new(session)).cast() };
            Q4_FULL_BLOCK_SESSION_STATUS_OK
        }
        Err(status) => status,
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn execute_q4_full_block_session(
    session: Q4FullBlockSessionHandleV1,
    request: *const Q4FullBlockSessionExecuteV1,
    result: *mut Q4FullBlockSessionResultV1,
) -> i32 {
    if session.is_null() || request.is_null() || result.is_null() {
        return Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let request = request
            .as_ref()
            .ok_or(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
        if !request.is_well_formed() {
            return Err(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
        }
        execute_full_block_session_body(
            &mut *session.cast::<Q4FullBlockSession>(),
            request,
            None,
            None,
            None,
            false,
        )
    }))
    .unwrap_or(Err(Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4FullBlockSessionResultV1 {
        status,
        ..Q4FullBlockSessionResultV1::empty()
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn destroy_q4_full_block_session(session: Q4FullBlockSessionHandleV1) {
    if !session.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            let session = Box::from_raw(session.cast::<Q4FullBlockSession>());
            release_q4_decode_bf16_gemm_attention_session(session.k_cache_device_address);
            drop(session);
        }));
    }
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn create_q4_full_block_session(
    _request: *const Q4FullBlockSessionCreateV1,
    session_out: *mut Q4FullBlockSessionHandleV1,
) -> i32 {
    if !session_out.is_null() {
        unsafe { *session_out = ptr::null_mut() };
    }
    Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn execute_q4_full_block_session(
    _session: Q4FullBlockSessionHandleV1,
    _request: *const Q4FullBlockSessionExecuteV1,
    result: *mut Q4FullBlockSessionResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4FullBlockSessionResultV1 {
                status: Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED,
                ..Q4FullBlockSessionResultV1::empty()
            }
        };
    }
    Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn destroy_q4_full_block_session(_session: Q4FullBlockSessionHandleV1) {}

#[cfg(target_os = "linux")]
unsafe extern "C" fn create_q4_linear_block_session(
    request: *const Q4LinearBlockSessionCreateV1,
    session_out: *mut Q4LinearBlockSessionHandleV1,
) -> i32 {
    if request.is_null() || session_out.is_null() {
        return Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT;
    }
    unsafe { *session_out = ptr::null_mut() };
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let request = request
            .as_ref()
            .ok_or(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
        if !request.is_well_formed() {
            return Err(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
        }
        create_linear_block_session_body(request)
    }))
    .unwrap_or(Err(Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED));
    match outcome {
        Ok(session) => {
            unsafe { *session_out = Box::into_raw(Box::new(session)).cast() };
            Q4_LINEAR_BLOCK_SESSION_STATUS_OK
        }
        Err(status) => status,
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn execute_q4_linear_block_session(
    session: Q4LinearBlockSessionHandleV1,
    request: *const Q4LinearBlockSessionExecuteV1,
    result: *mut Q4LinearBlockSessionResultV1,
) -> i32 {
    if session.is_null() || request.is_null() || result.is_null() {
        return Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let request = request
            .as_ref()
            .ok_or(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)?;
        if !request.is_well_formed() {
            return Err(Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT);
        }
        execute_linear_block_session_body(
            &mut *session.cast::<Q4LinearBlockSession>(),
            request,
            None,
            None,
            false,
        )
    }))
    .unwrap_or(Err(Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4LinearBlockSessionResultV1 {
        status,
        ..Q4LinearBlockSessionResultV1::empty()
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn destroy_q4_linear_block_session(session: Q4LinearBlockSessionHandleV1) {
    if !session.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(session.cast::<Q4LinearBlockSession>()));
        }));
    }
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn create_q4_linear_block_session(
    _request: *const Q4LinearBlockSessionCreateV1,
    session_out: *mut Q4LinearBlockSessionHandleV1,
) -> i32 {
    if !session_out.is_null() {
        unsafe { *session_out = ptr::null_mut() };
    }
    Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn execute_q4_linear_block_session(
    _session: Q4LinearBlockSessionHandleV1,
    _request: *const Q4LinearBlockSessionExecuteV1,
    result: *mut Q4LinearBlockSessionResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4LinearBlockSessionResultV1 {
                status: Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED,
                ..Q4LinearBlockSessionResultV1::empty()
            }
        };
    }
    Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn destroy_q4_linear_block_session(_session: Q4LinearBlockSessionHandleV1) {}

#[cfg(target_os = "linux")]
unsafe fn token_body_slices<'a>(
    call: &Q4TokenBodyExecuteCallV1,
) -> Result<
    (
        &'a [Q4TokenBodyBlockPlanV1],
        &'a [Q4LinearBlockSessionExecuteV1],
        &'a [Q4FullBlockSessionExecuteV1],
    ),
    i32,
> {
    fn typed_pointer<T>(address: u64) -> Result<*const T, i32> {
        let address = usize::try_from(address)
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        if address == 0 || address % std::mem::align_of::<T>() != 0 {
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        Ok(address as *const T)
    }

    let blocks = unsafe {
        std::slice::from_raw_parts(
            typed_pointer::<Q4TokenBodyBlockPlanV1>(call.block_plan_address)?,
            Q4_TOKEN_BODY_BLOCK_COUNT as usize,
        )
    };
    let linear = unsafe {
        std::slice::from_raw_parts(
            typed_pointer::<Q4LinearBlockSessionExecuteV1>(call.linear_calls_address)?,
            Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize,
        )
    };
    let full = unsafe {
        std::slice::from_raw_parts(
            typed_pointer::<Q4FullBlockSessionExecuteV1>(call.full_calls_address)?,
            Q4_TOKEN_BODY_FULL_BLOCK_COUNT as usize,
        )
    };
    Ok((blocks, linear, full))
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug)]
struct Q4PromptBlockSelection {
    ordinal: usize,
    expected_kind: u32,
    expected_cache_rows: u64,
    token_plan_fingerprint_sha256: [u8; 32],
}

#[cfg(target_os = "linux")]
unsafe fn validate_q4_prompt_selected_block(
    call: &Q4TokenBodyExecuteCallV1,
    blocks: &[Q4TokenBodyBlockPlanV1],
    linear_calls: &[Q4LinearBlockSessionExecuteV1],
    full_calls: &[Q4FullBlockSessionExecuteV1],
    selection: Q4PromptBlockSelection,
) -> Result<(), i32> {
    if !call.is_well_formed()
        || call.cache_rows_before != selection.expected_cache_rows
        || call.token_plan_fingerprint_sha256 != selection.token_plan_fingerprint_sha256
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let block = blocks
        .get(selection.ordinal)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if !block.is_well_formed(selection.ordinal) || block.block_kind != selection.expected_kind {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let handle_address = usize::try_from(block.session_handle_address)
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if handle_address == 0 || handle_address % std::mem::align_of::<Q4BlockSessionHeader>() != 0 {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let header = unsafe { &*(handle_address as *const Q4BlockSessionHeader) };
    if header.magic != Q4_BLOCK_SESSION_MAGIC
        || header.block_kind != block.block_kind
        || header.block_ordinal as usize != selection.ordinal
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    match block.block_kind {
        Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
            let request = linear_calls
                .get(block.call_index as usize)
                .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
            let session = unsafe { &*(handle_address as *const Q4LinearBlockSession) };
            if !request.is_well_formed()
                || request.block_ordinal as usize != selection.ordinal
                || request.expected_cache_rows != selection.expected_cache_rows
                || request.state_identity_sha256 != session.state_identity_sha256
                || session.block_ordinal as usize != selection.ordinal
                || session.cache_rows != selection.expected_cache_rows
                || session.tail.stream_address != call.stream_address
            {
                return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
            }
        }
        Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
            let request = full_calls
                .get(block.call_index as usize)
                .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
            let session = unsafe { &*(handle_address as *const Q4FullBlockSession) };
            if !request.is_well_formed()
                || request.block_ordinal as usize != selection.ordinal
                || request.expected_cache_rows != selection.expected_cache_rows
                || request.state_identity_sha256 != session.state_identity_sha256
                || session.block_ordinal as usize != selection.ordinal
                || session.cache_rows != selection.expected_cache_rows
                || session.tail.stream_address != call.stream_address
            {
                return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
            }
        }
        _ => return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
    }
    Ok(())
}

#[cfg(target_os = "linux")]
unsafe fn validate_q4_token_body(
    call: &Q4TokenBodyExecuteCallV1,
    blocks: &[Q4TokenBodyBlockPlanV1],
    linear_calls: &[Q4LinearBlockSessionExecuteV1],
    full_calls: &[Q4FullBlockSessionExecuteV1],
) -> Result<(), i32> {
    let mut linear_seen = [false; Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize];
    let mut full_seen = [false; Q4_TOKEN_BODY_FULL_BLOCK_COUNT as usize];
    let mut expected_current = call.initial_hidden_device_address;

    for (ordinal, block) in blocks.iter().enumerate() {
        if !block.is_well_formed(ordinal) || block.current_device_address != expected_current {
            report_token_body_validation_failure(
                "block_plan",
                ordinal,
                expected_current,
                block.current_device_address,
            );
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        let handle_address = usize::try_from(block.session_handle_address)
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        if handle_address == 0 || handle_address % std::mem::align_of::<Q4BlockSessionHeader>() != 0
        {
            report_token_body_validation_failure(
                "session_handle",
                ordinal,
                std::mem::align_of::<Q4BlockSessionHeader>() as u64,
                handle_address as u64,
            );
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        let header = unsafe { &*(handle_address as *const Q4BlockSessionHeader) };
        if header.magic != Q4_BLOCK_SESSION_MAGIC
            || header.block_kind != block.block_kind
            || header.block_ordinal as usize != ordinal
        {
            report_token_body_validation_failure(
                "session_header",
                ordinal,
                Q4_BLOCK_SESSION_MAGIC,
                header.magic,
            );
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }

        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let index = block.call_index as usize;
                let request = linear_calls
                    .get(index)
                    .ok_or(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
                if linear_seen[index]
                    || !request.is_well_formed()
                    || request.block_ordinal as usize != ordinal
                    || request.expected_cache_rows != call.cache_rows_before
                    || request.current_device_address != block.current_device_address
                    || request.output_device_address != block.output_device_address
                    || request.attention_input_device_address == 0
                {
                    report_token_body_validation_failure(
                        "linear_request",
                        ordinal,
                        call.cache_rows_before,
                        request.expected_cache_rows,
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                let session = unsafe { &*(handle_address as *const Q4LinearBlockSession) };
                if session.block_ordinal as usize != ordinal {
                    report_token_body_validation_failure(
                        "linear_session_block",
                        ordinal,
                        ordinal as u64,
                        u64::from(session.block_ordinal),
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                if session.cache_rows != call.cache_rows_before {
                    report_token_body_validation_failure(
                        "linear_session_rows",
                        ordinal,
                        call.cache_rows_before,
                        session.cache_rows,
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                if session.tail.stream_address != call.stream_address {
                    report_token_body_validation_failure(
                        "linear_session_stream",
                        ordinal,
                        call.stream_address,
                        session.tail.stream_address,
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                if session.state_identity_sha256 != request.state_identity_sha256 {
                    report_token_body_validation_failure("linear_session_identity", ordinal, 1, 0);
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                linear_seen[index] = true;
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let index = block.call_index as usize;
                let request = full_calls
                    .get(index)
                    .ok_or(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
                if full_seen[index]
                    || !request.is_well_formed()
                    || request.block_ordinal as usize != ordinal
                    || request.expected_cache_rows != call.cache_rows_before
                    || request.current_device_address != block.current_device_address
                    || request.output_device_address != block.output_device_address
                    || request.attention_input_device_address == 0
                {
                    report_token_body_validation_failure(
                        "full_request",
                        ordinal,
                        call.cache_rows_before,
                        request.expected_cache_rows,
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                let session = unsafe { &*(handle_address as *const Q4FullBlockSession) };
                if session.block_ordinal as usize != ordinal {
                    report_token_body_validation_failure(
                        "full_session_block",
                        ordinal,
                        ordinal as u64,
                        u64::from(session.block_ordinal),
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                if session.cache_rows != call.cache_rows_before {
                    report_token_body_validation_failure(
                        "full_session_rows",
                        ordinal,
                        call.cache_rows_before,
                        session.cache_rows,
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                if session.cache_rows.saturating_add(1) > session.cache_capacity_rows {
                    report_token_body_validation_failure(
                        "full_session_capacity",
                        ordinal,
                        session.cache_capacity_rows,
                        session.cache_rows.saturating_add(1),
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                if session.tail.stream_address != call.stream_address {
                    report_token_body_validation_failure(
                        "full_session_stream",
                        ordinal,
                        call.stream_address,
                        session.tail.stream_address,
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                if session.state_identity_sha256 != request.state_identity_sha256 {
                    report_token_body_validation_failure("full_session_identity", ordinal, 1, 0);
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                full_seen[index] = true;
            }
            _ => return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
        }
        expected_current = block.output_device_address;
    }

    if expected_current != call.final_hidden_device_address
        || linear_seen.iter().any(|seen| !seen)
        || full_seen.iter().any(|seen| !seen)
    {
        report_token_body_validation_failure(
            "final_hidden_chain",
            Q4_TOKEN_BODY_BLOCK_COUNT as usize,
            call.final_hidden_device_address,
            expected_current,
        );
        return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn report_token_body_failure(
    stage: &str,
    block_ordinal: usize,
    cache_rows_before: u64,
    nested_status: i32,
) {
    if std::env::var("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
        .ok()
        .is_some_and(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
    {
        eprintln!(
            "q4_token_body_component_failure:stage={stage},block={block_ordinal},cache_rows_before={cache_rows_before},nested_status={nested_status}"
        );
    }
}

#[cfg(target_os = "linux")]
fn report_token_body_validation_failure(
    stage: &str,
    block_ordinal: usize,
    expected: u64,
    actual: u64,
) {
    if std::env::var("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
        .ok()
        .is_some_and(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
    {
        eprintln!(
            "q4_token_body_component_validation_failure:stage={stage},block={block_ordinal},expected={expected},actual={actual}"
        );
    }
}

#[cfg(target_os = "linux")]
fn observe_activation_range(
    call: &Q4TokenBodyExecuteCallV1,
    block_ordinal: usize,
    activated_device_address: u64,
    value_count: usize,
) -> Result<(), i32> {
    let Some(observer_address) = call.activation_range_observer_address() else {
        return Ok(());
    };
    let observer_address = usize::try_from(observer_address)
        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let block_ordinal = u32::try_from(block_ordinal)
        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let value_count =
        u64::try_from(value_count).map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let observation = Q4ActivationRangeObservationV1 {
        abi_version: Q4_ACTIVATION_RANGE_OBSERVATION_ABI_V1,
        struct_size: size_of::<Q4ActivationRangeObservationV1>() as u32,
        block_ordinal,
        reserved_u32: 0,
        position: call.cache_rows_before,
        stream_address: call.stream_address,
        activated_device_address,
        value_count,
        lineage_digest: call.token_plan_fingerprint_sha256,
        reserved: [0; 4],
    };
    if !observation.is_well_formed() {
        return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let observer: Q4ActivationRangeObserverV1 = unsafe { std::mem::transmute(observer_address) };
    let status = unsafe { observer(&observation) };
    if status != Q4_TOKEN_BODY_COMPONENT_STATUS_OK {
        report_token_body_failure(
            "activation_range_observer",
            block_ordinal as usize,
            call.cache_rows_before,
            status,
        );
        return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
unsafe fn execute_q4_token_body_inner(
    call: &Q4TokenBodyExecuteCallV1,
    custom_rotary: Option<
        lokai_backend_cuda::qwen35_full_attention_runtime::Qwen35RotaryCoefficients,
    >,
) -> Result<Q4TokenBodyComponentResultV1, i32> {
    use lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline;
    use lokai_backend_cuda::pointwise_runtime::{
        launch_rms_norm, launch_rms_norm_q8, CudaRmsNormQ8Request, CudaRmsNormRequest,
    };
    use std::time::Instant;

    if !call.is_well_formed() {
        report_token_body_validation_failure(
            "execute_call",
            Q4_TOKEN_BODY_BLOCK_COUNT as usize,
            Q4_TOKEN_BODY_BLOCK_COUNT,
            call.block_count,
        );
        return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let (blocks, linear_calls, full_calls) =
        unsafe { token_body_slices(call) }.map_err(|status| {
            report_token_body_failure(
                "execute_slices",
                Q4_TOKEN_BODY_BLOCK_COUNT as usize,
                call.cache_rows_before,
                status,
            );
            status
        })?;
    unsafe { validate_q4_token_body(call, blocks, linear_calls, full_calls) }?;

    let started = Instant::now();
    let mut linear_elapsed_us = 0u64;
    let mut full_elapsed_us = 0u64;
    let mut attention_norm_elapsed_us = 0u64;
    let mut launch_count = 0u64;
    let mut split_recurrent_blocks = 0u64;
    let mut grouped_q8_attention_blocks = 0u64;
    let mut host_stage_returns_avoided = 0u64;
    let mut static_plan_reuses = 0u64;
    let profile_requested = call.diagnostic_flags & Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE != 0;
    let exact_prefill = call.diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL != 0;
    let exact_cached = call.diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED != 0;
    let exact_f32 = exact_prefill || exact_cached;
    let mut fused_norm_q8 = None;
    let mut cooperative_ffn = None;
    let mut gate_up_output_quant = None;
    for (ordinal, block) in blocks.iter().enumerate() {
        let (enabled, cooperative_enabled, gate_up_output_quant_enabled) = match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => unsafe {
                let tail = &(&*(block.session_handle_address as usize
                    as *const Q4LinearBlockSession))
                    .tail;
                (
                    tail.residual_rmsnorm_q8_function_handle != 0,
                    tail.cooperative_ffn_plan.is_some(),
                    tail.gate_up_output_quant_plan.is_some(),
                )
            },
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => unsafe {
                let tail =
                    &(&*(block.session_handle_address as usize as *const Q4FullBlockSession)).tail;
                (
                    tail.residual_rmsnorm_q8_function_handle != 0,
                    tail.cooperative_ffn_plan.is_some(),
                    tail.gate_up_output_quant_plan.is_some(),
                )
            },
            _ => return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
        };
        if fused_norm_q8.is_some_and(|expected| expected != enabled) {
            report_token_body_validation_failure(
                "fused_norm_q8_mode",
                ordinal,
                u64::from(fused_norm_q8.unwrap_or(false)),
                u64::from(enabled),
            );
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        fused_norm_q8 = Some(enabled);
        if cooperative_ffn.is_some_and(|expected| expected != cooperative_enabled) {
            report_token_body_validation_failure(
                "cooperative_ffn_mode",
                ordinal,
                u64::from(cooperative_ffn.unwrap_or(false)),
                u64::from(cooperative_enabled),
            );
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        cooperative_ffn = Some(cooperative_enabled);
        if gate_up_output_quant.is_some_and(|expected| expected != gate_up_output_quant_enabled) {
            report_token_body_validation_failure(
                "gate_up_output_quant_mode",
                ordinal,
                u64::from(gate_up_output_quant.unwrap_or(false)),
                u64::from(gate_up_output_quant_enabled),
            );
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        gate_up_output_quant = Some(gate_up_output_quant_enabled);
    }
    let fused_norm_q8 = fused_norm_q8.unwrap_or(false);
    let cooperative_ffn = cooperative_ffn.unwrap_or(false);
    let gate_up_output_quant = gate_up_output_quant.unwrap_or(false);
    let mut attention_norm_q8 = None;
    for (ordinal, block) in blocks.iter().enumerate() {
        let enabled = block.attention_norm_q8_function_handle().is_some();
        if attention_norm_q8.is_some_and(|expected| expected != enabled) {
            report_token_body_validation_failure(
                "attention_norm_q8_mode",
                ordinal,
                u64::from(attention_norm_q8.unwrap_or(false)),
                u64::from(enabled),
            );
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        attention_norm_q8 = Some(enabled);
    }
    let attention_norm_q8 = attention_norm_q8.unwrap_or(false);
    let mut fused_full_attention_append = None;
    for (ordinal, block) in blocks.iter().enumerate() {
        if block.block_kind != Q4_TOKEN_BODY_BLOCK_KIND_FULL {
            continue;
        }
        let enabled = unsafe {
            (&*(block.session_handle_address as usize as *const Q4FullBlockSession))
                .fused_full_attention_append
        };
        if fused_full_attention_append.is_some_and(|expected| expected != enabled) {
            report_token_body_validation_failure(
                "fused_full_attention_append_mode",
                ordinal,
                u64::from(fused_full_attention_append.unwrap_or(false)),
                u64::from(enabled),
            );
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        fused_full_attention_append = Some(enabled);
    }
    let fused_full_attention_append = fused_full_attention_append.unwrap_or(false);
    let execution_block_count = q4_token_body_diagnostic_prefix_blocks(call.diagnostic_flags)
        .unwrap_or(Q4_TOKEN_BODY_BLOCK_COUNT) as usize;
    let mut device_timeline = if profile_requested {
        Some(
            CudaDeviceTimeline::new(
                call.stream_address,
                Q4_TOKEN_BODY_DEVICE_PROFILE_EVENT_COUNT as usize,
            )
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
        )
    } else {
        None
    };
    const BASE_DETAIL_PROFILE_EVENT_COUNT: usize = 1
        + Q4_TOKEN_BODY_BLOCK_COUNT as usize
        + Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT as usize * 8
        + Q4_TOKEN_BODY_FULL_BLOCK_COUNT as usize * 8;
    let detail_profile_event_count = BASE_DETAIL_PROFILE_EVENT_COUNT
        + usize::from(exact_f32) * Q4_TOKEN_BODY_BLOCK_COUNT as usize * 4;
    let mut detail_timeline = if profile_requested {
        Some(
            CudaDeviceTimeline::new(call.stream_address, detail_profile_event_count)
                .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
        )
    } else {
        None
    };
    let ffn_profile_events_per_block = if exact_f32 {
        6
    } else if fused_norm_q8 {
        4
    } else {
        5
    };
    let ffn_profile_event_count = Q4_TOKEN_BODY_BLOCK_COUNT as usize * ffn_profile_events_per_block;
    let mut ffn_timeline = if profile_requested {
        Some(
            CudaDeviceTimeline::new(call.stream_address, ffn_profile_event_count)
                .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
        )
    } else {
        None
    };
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .record()
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    }
    if let Some(timeline) = detail_timeline.as_mut() {
        timeline
            .record()
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    }

    let mut current_hidden_device_address = call.initial_hidden_device_address;
    for (block_ordinal, block) in blocks.iter().take(execution_block_count).enumerate() {
        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let mut request = linear_calls[block.call_index as usize];
                request.expected_cache_rows = call.cache_rows_before;
                request.current_device_address = current_hidden_device_address;
                request.execution_mode = if exact_cached {
                    Q4_BLOCK_EXECUTION_EXACT_CACHED_F32
                } else if exact_prefill {
                    Q4_BLOCK_EXECUTION_EXACT_PREFILL_F32
                } else {
                    Q4_BLOCK_EXECUTION_CACHED_Q8
                };
                let session = unsafe {
                    &mut *(block.session_handle_address as usize as *mut Q4LinearBlockSession)
                };
                if session.cached_recurrent_finalize_function_handle != 0
                    && matches!(
                        request.execution_mode,
                        Q4_BLOCK_EXECUTION_CACHED_Q8 | Q4_BLOCK_EXECUTION_EXACT_CACHED_F32
                    )
                {
                    split_recurrent_blocks = split_recurrent_blocks.saturating_add(1);
                }
                if is_q4_grouped_q8_kernel(session.attention_plan.kernel) {
                    grouped_q8_attention_blocks = grouped_q8_attention_blocks.saturating_add(1);
                }
                if let Some(timeline) = detail_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let norm = if !exact_f32 && attention_norm_q8 {
                    request.reserved[0] = 1;
                    launch_rms_norm_q8(CudaRmsNormQ8Request {
                        function_handle: usize::try_from(
                            block
                                .attention_norm_q8_function_handle()
                                .ok_or(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        )
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        input_device_address: current_hidden_device_address,
                        scale_device_address: block.attention_norm_scale_device_address,
                        output_device_address: request.attention_input_device_address,
                        q8_values_device_address: session.tail.q8_scratch.values_device_address,
                        q8_scales_device_address: session.tail.q8_scratch.scales_device_address,
                        q8_capacity_values: session.tail.q8_scratch.capacity_values,
                        rows: 1,
                        cols: session.tail.hidden,
                        epsilon: session.tail.epsilon,
                        stream_address: session.tail.stream_address,
                        label: "q4_token_body.linear_attention_norm_q8",
                    })
                } else {
                    launch_rms_norm(CudaRmsNormRequest {
                        function_handle: usize::try_from(block.attention_norm_function_handle)
                            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        input_device_address: current_hidden_device_address,
                        scale_device_address: block.attention_norm_scale_device_address,
                        output_device_address: request.attention_input_device_address,
                        rows: 1,
                        cols: session.tail.hidden,
                        epsilon: session.tail.epsilon,
                        stream_address: session.tail.stream_address,
                        label: "q4_token_body.linear_attention_norm",
                    })
                }
                .map_err(|_| {
                    report_token_body_failure(
                        "linear_attention_norm",
                        block_ordinal,
                        call.cache_rows_before,
                        Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                    );
                    Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                })?;
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                if let Some(timeline) = detail_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let receipt = execute_linear_block_session_body(
                    session,
                    &request,
                    detail_timeline.as_mut(),
                    ffn_timeline.as_mut(),
                    false,
                )
                .map_err(|status| {
                    report_token_body_failure(
                        "linear_block_session",
                        block_ordinal,
                        call.cache_rows_before,
                        status,
                    );
                    Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                })?;
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                if receipt.status != Q4_LINEAR_BLOCK_SESSION_STATUS_OK
                    || !receipt.is_well_formed()
                    || receipt.cache_rows_after != call.cache_rows_before.saturating_add(1)
                {
                    report_token_body_failure(
                        "linear_block_receipt",
                        block_ordinal,
                        call.cache_rows_before,
                        receipt.status,
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
                }
                linear_elapsed_us = linear_elapsed_us.saturating_add(receipt.elapsed_us);
                attention_norm_elapsed_us =
                    attention_norm_elapsed_us.saturating_add(norm.elapsed_us);
                launch_count = launch_count
                    .saturating_add(norm.launch_count as u64)
                    .saturating_add(receipt.launch_count as u64);
                host_stage_returns_avoided = host_stage_returns_avoided
                    .saturating_add(1)
                    .saturating_add(receipt.host_stage_returns_avoided as u64);
                static_plan_reuses =
                    static_plan_reuses.saturating_add(receipt.static_plan_reuses as u64);
                observe_activation_range(
                    call,
                    block_ordinal,
                    request.activated_device_address,
                    session.tail.intermediate,
                )?;
                current_hidden_device_address = request.output_device_address;
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let mut request = full_calls[block.call_index as usize];
                request.expected_cache_rows = call.cache_rows_before;
                request.current_device_address = current_hidden_device_address;
                request.execution_mode = if exact_cached {
                    Q4_BLOCK_EXECUTION_EXACT_CACHED_F32
                } else if exact_prefill {
                    Q4_BLOCK_EXECUTION_EXACT_PREFILL_F32
                } else {
                    Q4_BLOCK_EXECUTION_CACHED_Q8
                };
                let session = unsafe {
                    &mut *(block.session_handle_address as usize as *mut Q4FullBlockSession)
                };
                if is_q4_grouped_q8_kernel(session.attention_plan.kernel) {
                    grouped_q8_attention_blocks = grouped_q8_attention_blocks.saturating_add(1);
                }
                if let Some(timeline) = detail_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let norm = if !exact_f32 && attention_norm_q8 {
                    request.reserved[0] = 1;
                    launch_rms_norm_q8(CudaRmsNormQ8Request {
                        function_handle: usize::try_from(
                            block
                                .attention_norm_q8_function_handle()
                                .ok_or(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        )
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        input_device_address: current_hidden_device_address,
                        scale_device_address: block.attention_norm_scale_device_address,
                        output_device_address: request.attention_input_device_address,
                        q8_values_device_address: session.tail.q8_scratch.values_device_address,
                        q8_scales_device_address: session.tail.q8_scratch.scales_device_address,
                        q8_capacity_values: session.tail.q8_scratch.capacity_values,
                        rows: 1,
                        cols: session.tail.hidden,
                        epsilon: session.tail.epsilon,
                        stream_address: session.tail.stream_address,
                        label: "q4_token_body.full_attention_norm_q8",
                    })
                } else {
                    launch_rms_norm(CudaRmsNormRequest {
                        function_handle: usize::try_from(block.attention_norm_function_handle)
                            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        input_device_address: current_hidden_device_address,
                        scale_device_address: block.attention_norm_scale_device_address,
                        output_device_address: request.attention_input_device_address,
                        rows: 1,
                        cols: session.tail.hidden,
                        epsilon: session.tail.epsilon,
                        stream_address: session.tail.stream_address,
                        label: "q4_token_body.full_attention_norm",
                    })
                }
                .map_err(|_| {
                    report_token_body_failure(
                        "full_attention_norm",
                        block_ordinal,
                        call.cache_rows_before,
                        Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                    );
                    Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                })?;
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                if let Some(timeline) = detail_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let receipt = execute_full_block_session_body(
                    session,
                    &request,
                    detail_timeline.as_mut(),
                    ffn_timeline.as_mut(),
                    custom_rotary,
                    false,
                )
                .map_err(|status| {
                    report_token_body_failure(
                        "full_block_session",
                        block_ordinal,
                        call.cache_rows_before,
                        status,
                    );
                    Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                })?;
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                if receipt.status != Q4_FULL_BLOCK_SESSION_STATUS_OK
                    || !receipt.is_well_formed()
                    || receipt.cache_rows_after != call.cache_rows_before.saturating_add(1)
                {
                    report_token_body_failure(
                        "full_block_receipt",
                        block_ordinal,
                        call.cache_rows_before,
                        receipt.status,
                    );
                    return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
                }
                full_elapsed_us = full_elapsed_us.saturating_add(receipt.elapsed_us);
                attention_norm_elapsed_us =
                    attention_norm_elapsed_us.saturating_add(norm.elapsed_us);
                launch_count = launch_count
                    .saturating_add(norm.launch_count as u64)
                    .saturating_add(receipt.launch_count as u64);
                host_stage_returns_avoided = host_stage_returns_avoided
                    .saturating_add(1)
                    .saturating_add(receipt.host_stage_returns_avoided as u64);
                static_plan_reuses =
                    static_plan_reuses.saturating_add(receipt.static_plan_reuses as u64);
                observe_activation_range(
                    call,
                    block_ordinal,
                    request.activated_device_address,
                    session.tail.intermediate,
                )?;
                current_hidden_device_address = request.output_device_address;
            }
            _ => return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
        }
    }

    let fused_norm_q8_requantize = fused_norm_q8 && fused_norm_q8_requantize_enabled();
    let launches_per_block = if exact_f32 {
        12
    } else if cooperative_ffn {
        8
    } else if gate_up_output_quant && fused_norm_q8 && !fused_norm_q8_requantize {
        9
    } else if fused_norm_q8 && !fused_norm_q8_requantize {
        10
    } else {
        11
    };
    let fused_full_attention_launches_avoided = if fused_full_attention_append {
        blocks
            .iter()
            .take(execution_block_count)
            .filter(|block| block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_FULL)
            .count() as u64
    } else {
        0
    };
    // The append-only BF16 GEMM route replaces the one-kernel attention core
    // with four kernels and two GEMMs while absorbing the separate K/V append.
    // Its net receipt delta is exactly five launches per admitted full-attention
    // block; keep the default topology's exact count unchanged.
    let decode_bf16_gemm_attention_launch_delta = if q4_decode_bf16_gemm_attention_requested() {
        blocks
            .iter()
            .take(execution_block_count)
            .filter(|block| {
                if block.block_kind != Q4_TOKEN_BODY_BLOCK_KIND_FULL {
                    return false;
                }
                let session = unsafe {
                    &*(block.session_handle_address as usize as *const Q4FullBlockSession)
                };
                !session.fused_full_attention_append && session.attention_group_heads == 1
            })
            .map(|block| {
                let session = unsafe {
                    &*(block.session_handle_address as usize as *const Q4FullBlockSession)
                };
                if session.kv_dtype == lokai_backend_cuda::kv_cache_dtype::KvCacheDtype::Bf16 {
                    4u64
                } else {
                    5u64
                }
            })
            .sum::<u64>()
    } else {
        0
    };
    let expected_launch_count = (execution_block_count as u64)
        .saturating_mul(launches_per_block)
        .saturating_add(split_recurrent_blocks)
        .saturating_add(if exact_f32 || !attention_norm_q8 {
            grouped_q8_attention_blocks
        } else {
            0
        })
        .saturating_add(decode_bf16_gemm_attention_launch_delta)
        .saturating_sub(fused_full_attention_launches_avoided);
    if launch_count != expected_launch_count {
        report_token_body_validation_failure(
            "launch_count",
            Q4_TOKEN_BODY_BLOCK_COUNT as usize,
            expected_launch_count,
            launch_count,
        );
        report_token_body_failure(
            "launch_count",
            Q4_TOKEN_BODY_BLOCK_COUNT as usize,
            call.cache_rows_before,
            i32::try_from(launch_count).unwrap_or(i32::MAX),
        );
        return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
    }
    let (
        device_body_ns,
        device_attention_norm_ns,
        device_linear_block_ns,
        device_full_block_ns,
        device_event_record_count,
        device_sync_count,
    ) = if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .synchronize_last()
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        if timeline.recorded_count() != Q4_TOKEN_BODY_DEVICE_PROFILE_EVENT_COUNT as usize {
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
        }
        let mut norm_ns = 0u64;
        let mut linear_ns = 0u64;
        let mut full_ns = 0u64;
        for (ordinal, block) in blocks.iter().enumerate() {
            let start = ordinal * 2;
            let after_norm = start + 1;
            let after_body = start + 2;
            norm_ns = norm_ns.saturating_add(
                timeline
                    .elapsed_ns(start, after_norm)
                    .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            let body_ns = timeline
                .elapsed_ns(after_norm, after_body)
                .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            match block.block_kind {
                Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                    linear_ns = linear_ns.saturating_add(body_ns);
                }
                Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                    full_ns = full_ns.saturating_add(body_ns);
                }
                _ => return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED),
            }
        }
        let covered_ns = norm_ns.saturating_add(linear_ns).saturating_add(full_ns);
        let total_ns = timeline
            .elapsed_ns(0, timeline.recorded_count() - 1)
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?
            .max(covered_ns);
        (
            total_ns,
            norm_ns,
            linear_ns,
            full_ns,
            timeline.recorded_count() as u64,
            1,
        )
    } else {
        (0, 0, 0, 0, 0, 0)
    };
    if let Some(timeline) = detail_timeline.as_mut() {
        // The broad timeline's final event is recorded later on the same stream,
        // so its synchronization also completes every detailed timing event.
        unsafe { timeline.assume_synchronized_by_later_stream_event() }
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    }
    if let Some(timeline) = ffn_timeline.as_mut() {
        // The broad timeline's final event is later on the same stream, so the
        // existing single synchronization also completes every FFN subevent.
        unsafe { timeline.assume_synchronized_by_later_stream_event() }
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    }
    if let Some(timeline) = detail_timeline.as_ref() {
        if timeline.recorded_count() != detail_profile_event_count {
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
        }
        let elapsed = |start: usize, end: usize| {
            timeline
                .elapsed_ns(start, end)
                .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)
        };
        let mut cursor = 0usize;
        let mut inter_block_submission_gap_ns = 0u64;
        let mut attention_norm_ns = 0u64;
        let mut linear_projection_ns = 0u64;
        let mut linear_attention_ns = 0u64;
        let mut linear_conv_qk_norm_ns = 0u64;
        let mut linear_recurrent_ns = 0u64;
        let mut full_projection_ns = 0u64;
        let mut full_append_ns = 0u64;
        let mut full_attention_ns = 0u64;
        let mut mixer_ns = 0u64;
        let mut mixer_residual_ns = 0u64;
        let mut post_attention_norm_ns = 0u64;
        let mut gate_up_ns = 0u64;
        let mut ffn_activation_ns = 0u64;
        let mut down_ns = 0u64;
        let mut ffn_residual_ns = 0u64;
        for block in blocks {
            inter_block_submission_gap_ns =
                inter_block_submission_gap_ns.saturating_add(elapsed(cursor, cursor + 1)?);
            cursor += 1;
            attention_norm_ns = attention_norm_ns.saturating_add(elapsed(cursor, cursor + 1)?);
            cursor += 1;
            match block.block_kind {
                Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                    linear_projection_ns =
                        linear_projection_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                    cursor += 1;
                    let conv_ns = elapsed(cursor, cursor + 1)?;
                    linear_conv_qk_norm_ns = linear_conv_qk_norm_ns.saturating_add(conv_ns);
                    cursor += 1;
                    let recurrent_ns = elapsed(cursor, cursor + 1)?;
                    linear_recurrent_ns = linear_recurrent_ns.saturating_add(recurrent_ns);
                    linear_attention_ns = linear_attention_ns
                        .saturating_add(conv_ns)
                        .saturating_add(recurrent_ns);
                    cursor += 1;
                }
                Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                    full_projection_ns =
                        full_projection_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                    cursor += 1;
                    full_append_ns = full_append_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                    cursor += 1;
                    full_attention_ns =
                        full_attention_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                    cursor += 1;
                }
                _ => return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED),
            }
            mixer_ns = mixer_ns.saturating_add(elapsed(cursor, cursor + 1)?);
            cursor += 1;
            if exact_f32 {
                mixer_residual_ns = mixer_residual_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                cursor += 1;
            }
            post_attention_norm_ns =
                post_attention_norm_ns.saturating_add(elapsed(cursor, cursor + 1)?);
            cursor += 1;
            if exact_f32 {
                gate_up_ns = gate_up_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                cursor += 1;
                gate_up_ns = gate_up_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                cursor += 1;
                ffn_activation_ns = ffn_activation_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                cursor += 1;
            } else {
                gate_up_ns = gate_up_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                cursor += 1;
            }
            down_ns = down_ns.saturating_add(elapsed(cursor, cursor + 1)?);
            cursor += 1;
            if exact_f32 {
                ffn_residual_ns = ffn_residual_ns.saturating_add(elapsed(cursor, cursor + 1)?);
                cursor += 1;
            }
        }
        if cursor + 1 != timeline.recorded_count() {
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
        }
        let total_ns = elapsed(0, cursor)?;
        eprintln!(
            concat!(
                "q4_token_body_device_stage_profile:",
                "{{\"schema_version\":\"lokai.q4_token_body_device_stage_profile.v1\"",
                ",\"cache_rows_before\":{}",
                ",\"event_record_count\":{}",
                ",\"device_total_ns\":{}",
                ",\"inter_block_submission_gap_ns\":{}",
                ",\"attention_norm_ns\":{}",
                ",\"linear_projection_ns\":{}",
                ",\"linear_attention_ns\":{}",
                ",\"linear_conv_qk_norm_ns\":{}",
                ",\"linear_recurrent_ns\":{}",
                ",\"full_projection_ns\":{}",
                ",\"full_append_ns\":{}",
                ",\"full_attention_ns\":{}",
                ",\"mixer_ns\":{}",
                ",\"mixer_residual_ns\":{}",
                ",\"post_attention_norm_ns\":{}",
                ",\"gate_up_ns\":{}",
                ",\"ffn_activation_ns\":{}",
                ",\"down_ns\":{}",
                ",\"ffn_residual_ns\":{}",
                ",\"device_sync_count\":1",
                ",\"diagnostic_only\":true}}"
            ),
            call.cache_rows_before,
            timeline.recorded_count(),
            total_ns,
            inter_block_submission_gap_ns,
            attention_norm_ns,
            linear_projection_ns,
            linear_attention_ns,
            linear_conv_qk_norm_ns,
            linear_recurrent_ns,
            full_projection_ns,
            full_append_ns,
            full_attention_ns,
            mixer_ns,
            mixer_residual_ns,
            post_attention_norm_ns,
            gate_up_ns,
            ffn_activation_ns,
            down_ns,
            ffn_residual_ns,
        );
    }
    if let Some(timeline) = ffn_timeline.as_ref() {
        if timeline.recorded_count() != ffn_profile_event_count {
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
        }
        let elapsed = |start: usize, end: usize| {
            timeline
                .elapsed_ns(start, end)
                .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED)
        };
        let mut gate_input_quantize_ns = 0u64;
        let mut gate_up_projection_ns = 0u64;
        let mut ffn_activation_ns = 0u64;
        let mut activated_output_quantize_ns = 0u64;
        let mut down_projection_ns = 0u64;
        let mut ffn_residual_ns = 0u64;
        for block in 0..Q4_TOKEN_BODY_BLOCK_COUNT as usize {
            let start = block * ffn_profile_events_per_block;
            if exact_f32 {
                gate_up_projection_ns =
                    gate_up_projection_ns.saturating_add(elapsed(start, start + 1)?);
                gate_up_projection_ns =
                    gate_up_projection_ns.saturating_add(elapsed(start + 1, start + 2)?);
                ffn_activation_ns =
                    ffn_activation_ns.saturating_add(elapsed(start + 2, start + 3)?);
                down_projection_ns =
                    down_projection_ns.saturating_add(elapsed(start + 3, start + 4)?);
                ffn_residual_ns = ffn_residual_ns.saturating_add(elapsed(start + 4, start + 5)?);
            } else {
                let gate_offset = if fused_norm_q8 {
                    0
                } else {
                    gate_input_quantize_ns =
                        gate_input_quantize_ns.saturating_add(elapsed(start, start + 1)?);
                    1
                };
                gate_up_projection_ns = gate_up_projection_ns
                    .saturating_add(elapsed(start + gate_offset, start + gate_offset + 1)?);
                activated_output_quantize_ns = activated_output_quantize_ns
                    .saturating_add(elapsed(start + gate_offset + 1, start + gate_offset + 2)?);
                down_projection_ns = down_projection_ns
                    .saturating_add(elapsed(start + gate_offset + 2, start + gate_offset + 3)?);
            }
        }
        let device_ffn_ns = gate_input_quantize_ns
            .saturating_add(gate_up_projection_ns)
            .saturating_add(ffn_activation_ns)
            .saturating_add(activated_output_quantize_ns)
            .saturating_add(down_projection_ns)
            .saturating_add(ffn_residual_ns);
        eprintln!(
            concat!(
                "q4_token_body_ffn_launch_profile:",
                "{{\"schema_version\":\"lokai.q4_token_body_ffn_launch_profile.v1\"",
                ",\"cache_rows_before\":{}",
                ",\"event_record_count\":{}",
                ",\"device_ffn_ns\":{}",
                ",\"gate_input_quantize_ns\":{}",
                ",\"gate_up_projection_ns\":{}",
                ",\"ffn_activation_ns\":{}",
                ",\"activated_output_quantize_ns\":{}",
                ",\"down_projection_ns\":{}",
                ",\"ffn_residual_ns\":{}",
                ",\"device_sync_count\":1",
                ",\"diagnostic_only\":true}}"
            ),
            call.cache_rows_before,
            timeline.recorded_count(),
            device_ffn_ns,
            gate_input_quantize_ns,
            gate_up_projection_ns,
            ffn_activation_ns,
            activated_output_quantize_ns,
            down_projection_ns,
            ffn_residual_ns,
        );
    }
    let linear_blocks_executed = blocks[..execution_block_count]
        .iter()
        .filter(|block| block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_LINEAR)
        .count() as u64;
    let full_blocks_executed = execution_block_count as u64 - linear_blocks_executed;
    Ok(Q4TokenBodyComponentResultV1 {
        status: Q4_TOKEN_BODY_COMPONENT_STATUS_OK,
        blocks_executed: execution_block_count as u64,
        linear_blocks_executed,
        full_blocks_executed,
        cache_rows_after: call.cache_rows_before.saturating_add(1),
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        linear_elapsed_us,
        full_elapsed_us,
        attention_norm_elapsed_us,
        device_body_ns,
        device_attention_norm_ns,
        device_linear_block_ns,
        device_full_block_ns,
        device_event_record_count,
        device_sync_count,
        kernel_launch_count: launch_count,
        host_stage_returns_avoided,
        static_plan_reuses,
        ..Q4TokenBodyComponentResultV1::empty(1)
    })
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct Q4RowSetPolicy {
    exact_f32: bool,
    attention_norm_q8: bool,
    fused_norm_q8: bool,
    cooperative_ffn: bool,
    gate_up_output_quant: bool,
    fused_full_attention_append: bool,
}

#[cfg(target_os = "linux")]
struct Q4RowSetView<'a> {
    call: &'a Q4TokenBodyExecuteCallV1,
    blocks: &'a [Q4TokenBodyBlockPlanV1],
    linear_calls: &'a [Q4LinearBlockSessionExecuteV1],
    full_calls: &'a [Q4FullBlockSessionExecuteV1],
    policy: Q4RowSetPolicy,
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct Q4RowSetMetrics {
    linear_elapsed_us: u64,
    full_elapsed_us: u64,
    attention_norm_elapsed_us: u64,
    launch_count: u64,
    split_recurrent_blocks: u64,
    grouped_q8_attention_blocks: u64,
    host_stage_returns_avoided: u64,
    static_plan_reuses: u64,
}

#[cfg(target_os = "linux")]
unsafe fn q4_row_set_policy(
    call: &Q4TokenBodyExecuteCallV1,
    blocks: &[Q4TokenBodyBlockPlanV1],
) -> Result<Q4RowSetPolicy, i32> {
    let exact_f32 = call.diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED != 0;
    let mut fused_norm_q8 = None;
    let mut cooperative_ffn = None;
    let mut gate_up_output_quant = None;
    let mut attention_norm_q8 = None;
    let mut fused_full_attention_append = None;
    for block in blocks {
        let (fused, cooperative, output_quant) = match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let session = unsafe {
                    &*(block.session_handle_address as usize as *const Q4LinearBlockSession)
                };
                (
                    session.tail.residual_rmsnorm_q8_function_handle != 0,
                    session.tail.cooperative_ffn_plan.is_some(),
                    session.tail.gate_up_output_quant_plan.is_some(),
                )
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let session = unsafe {
                    &*(block.session_handle_address as usize as *const Q4FullBlockSession)
                };
                (
                    session.tail.residual_rmsnorm_q8_function_handle != 0,
                    session.tail.cooperative_ffn_plan.is_some(),
                    session.tail.gate_up_output_quant_plan.is_some(),
                )
            }
            _ => return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT),
        };
        if fused_norm_q8.is_some_and(|value| value != fused)
            || cooperative_ffn.is_some_and(|value| value != cooperative)
            || gate_up_output_quant.is_some_and(|value| value != output_quant)
        {
            return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
        }
        fused_norm_q8 = Some(fused);
        cooperative_ffn = Some(cooperative);
        gate_up_output_quant = Some(output_quant);
        let q8_norm = block.attention_norm_q8_function_handle().is_some();
        if attention_norm_q8.is_some_and(|value| value != q8_norm) {
            return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
        }
        attention_norm_q8 = Some(q8_norm);
        if block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_FULL {
            let fused_append = unsafe {
                (&*(block.session_handle_address as usize as *const Q4FullBlockSession))
                    .fused_full_attention_append
            };
            if fused_full_attention_append.is_some_and(|value| value != fused_append) {
                return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
            }
            fused_full_attention_append = Some(fused_append);
        }
    }
    Ok(Q4RowSetPolicy {
        exact_f32,
        attention_norm_q8: attention_norm_q8.unwrap_or(false),
        fused_norm_q8: fused_norm_q8.unwrap_or(false),
        cooperative_ffn: cooperative_ffn.unwrap_or(false),
        gate_up_output_quant: gate_up_output_quant.unwrap_or(false),
        fused_full_attention_append: fused_full_attention_append.unwrap_or(false),
    })
}

#[cfg(target_os = "linux")]
fn q4_row_set_track_mutable_address(
    owners: &mut std::collections::HashMap<u64, usize>,
    address: u64,
    row: usize,
    role: &str,
    trace: bool,
) -> Result<(), i32> {
    if address == 0 {
        if trace {
            eprintln!("q4_row_set_reject:zero_address:row={row}:role={role}");
        }
        return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
    }
    match owners.insert(address, row) {
        Some(owner) if owner != row => {
            if trace {
                eprintln!(
                    "q4_row_set_reject:mutable_alias:row={row}:owner={owner}:role={role}:address={address}"
                );
            }
            Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)
        }
        _ => Ok(()),
    }
}

#[cfg(target_os = "linux")]
unsafe fn q4_row_set_views<'a>(
    call: &'a Q4RowSetBodyExecuteCallV1,
) -> Result<Vec<Q4RowSetView<'a>>, i32> {
    let trace = std::env::var("LOKAI_Q4_ROW_SET_TRACE").as_deref() == Ok("1");
    if !call.is_well_formed() {
        if trace {
            eprintln!("q4_row_set_reject:aggregate_call");
        }
        return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
    }
    let row_count =
        usize::try_from(call.row_count).map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
    let row_calls = unsafe {
        std::slice::from_raw_parts(
            call.row_calls_address as usize as *const Q4TokenBodyExecuteCallV1,
            row_count,
        )
    };
    let mut views = Vec::with_capacity(row_count);
    let mut mutable_owners = std::collections::HashMap::new();
    let mut session_owners = std::collections::HashMap::new();
    for (row, row_call) in row_calls.iter().enumerate() {
        if !row_call.is_well_formed()
            || row_call.stream_address != call.stream_address
            || row_call.role_plan_fingerprint_sha256 != call.role_plan_fingerprint_sha256
            || row_call.diagnostic_flags != call.diagnostic_flags
            || q4_token_body_diagnostic_prefix_blocks(row_call.diagnostic_flags).is_some()
            || row_call.diagnostic_flags & Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE != 0
        {
            if trace {
                eprintln!(
                    "q4_row_set_reject:row_header:row={row}:well_formed={}:stream_match={}:role_match={}:flags_match={}:prefix_blocks={}:device_profile={}",
                    row_call.is_well_formed(),
                    row_call.stream_address == call.stream_address,
                    row_call.role_plan_fingerprint_sha256 == call.role_plan_fingerprint_sha256,
                    row_call.diagnostic_flags == call.diagnostic_flags,
                    q4_token_body_diagnostic_prefix_blocks(row_call.diagnostic_flags).is_some(),
                    row_call.diagnostic_flags & Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE != 0,
                );
            }
            return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
        }
        let (blocks, linear_calls, full_calls) = match unsafe { token_body_slices(row_call) } {
            Ok(slices) => slices,
            Err(_) => {
                if trace {
                    eprintln!("q4_row_set_reject:token_body_slices:row={row}");
                }
                return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
            }
        };
        if unsafe { validate_q4_token_body(row_call, blocks, linear_calls, full_calls) }.is_err() {
            if trace {
                eprintln!("q4_row_set_reject:token_body_validation:row={row}");
            }
            return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
        }
        q4_row_set_track_mutable_address(
            &mut mutable_owners,
            row_call.initial_hidden_device_address,
            row,
            "initial_hidden",
            trace,
        )?;
        q4_row_set_track_mutable_address(
            &mut mutable_owners,
            row_call.final_hidden_device_address,
            row,
            "final_hidden",
            trace,
        )?;
        for block in blocks {
            q4_row_set_track_mutable_address(
                &mut session_owners,
                block.session_handle_address,
                row,
                "block_session",
                trace,
            )?;
            q4_row_set_track_mutable_address(
                &mut mutable_owners,
                block.current_device_address,
                row,
                "block_current",
                trace,
            )?;
            q4_row_set_track_mutable_address(
                &mut mutable_owners,
                block.output_device_address,
                row,
                "block_output",
                trace,
            )?;
        }
        for request in linear_calls {
            for address in [
                request.attention_input_device_address,
                request.qkv_output_device_address,
                request.z_output_device_address,
                request.alpha_output_device_address,
                request.beta_output_device_address,
                request.attention_core_output_device_address,
                request.mixer_after_device_address,
                request.ffn_input_device_address,
                request.gate_up_device_address,
                request.activated_device_address,
                request.output_device_address,
            ] {
                q4_row_set_track_mutable_address(
                    &mut mutable_owners,
                    address,
                    row,
                    "linear_scratch",
                    trace,
                )?;
            }
        }
        for request in full_calls {
            for address in [
                request.attention_input_device_address,
                request.qkv_output_device_address,
                request.attention_core_output_device_address,
                request.mixer_after_device_address,
                request.ffn_input_device_address,
                request.gate_up_device_address,
                request.activated_device_address,
                request.output_device_address,
            ] {
                q4_row_set_track_mutable_address(
                    &mut mutable_owners,
                    address,
                    row,
                    "full_scratch",
                    trace,
                )?;
            }
        }
        let policy = match unsafe { q4_row_set_policy(row_call, blocks) } {
            Ok(policy) => policy,
            Err(status) => {
                if trace {
                    eprintln!("q4_row_set_reject:policy:row={row}:status={status}");
                }
                return Err(status);
            }
        };
        views.push(Q4RowSetView {
            call: row_call,
            blocks,
            linear_calls,
            full_calls,
            policy,
        });
    }
    Ok(views)
}

#[cfg(target_os = "linux")]
unsafe fn execute_q4_row_set_block(
    view: &Q4RowSetView<'_>,
    block_ordinal: usize,
    current_hidden_device_address: u64,
    attention_core_output_device_address: Option<u64>,
    defer_tail_commit: bool,
    metrics: &mut Q4RowSetMetrics,
) -> Result<u64, i32> {
    use lokai_backend_cuda::pointwise_runtime::{
        launch_rms_norm, launch_rms_norm_q8, CudaRmsNormQ8Request, CudaRmsNormRequest,
    };

    let block = view
        .blocks
        .get(block_ordinal)
        .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
    match block.block_kind {
        Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
            let mut request = view.linear_calls[block.call_index as usize];
            request.expected_cache_rows = view.call.cache_rows_before;
            request.current_device_address = current_hidden_device_address;
            if let Some(address) = attention_core_output_device_address {
                request.attention_core_output_device_address = address;
            }
            request.execution_mode = if view.policy.exact_f32 {
                Q4_BLOCK_EXECUTION_EXACT_CACHED_F32
            } else {
                Q4_BLOCK_EXECUTION_CACHED_Q8
            };
            let session = unsafe {
                &mut *(block.session_handle_address as usize as *mut Q4LinearBlockSession)
            };
            if session.cached_recurrent_finalize_function_handle != 0 {
                metrics.split_recurrent_blocks = metrics.split_recurrent_blocks.saturating_add(1);
            }
            if is_q4_grouped_q8_kernel(session.attention_plan.kernel) {
                metrics.grouped_q8_attention_blocks =
                    metrics.grouped_q8_attention_blocks.saturating_add(1);
            }
            let norm = if !view.policy.exact_f32 && view.policy.attention_norm_q8 {
                request.reserved[0] = 1;
                launch_rms_norm_q8(CudaRmsNormQ8Request {
                    function_handle: usize::try_from(
                        block
                            .attention_norm_q8_function_handle()
                            .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?,
                    )
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?,
                    input_device_address: current_hidden_device_address,
                    scale_device_address: block.attention_norm_scale_device_address,
                    output_device_address: request.attention_input_device_address,
                    q8_values_device_address: session.tail.q8_scratch.values_device_address,
                    q8_scales_device_address: session.tail.q8_scratch.scales_device_address,
                    q8_capacity_values: session.tail.q8_scratch.capacity_values,
                    rows: 1,
                    cols: session.tail.hidden,
                    epsilon: session.tail.epsilon,
                    stream_address: session.tail.stream_address,
                    label: "q4_row_set_body.linear_attention_norm_q8",
                })
            } else {
                launch_rms_norm(CudaRmsNormRequest {
                    function_handle: usize::try_from(block.attention_norm_function_handle)
                        .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?,
                    input_device_address: current_hidden_device_address,
                    scale_device_address: block.attention_norm_scale_device_address,
                    output_device_address: request.attention_input_device_address,
                    rows: 1,
                    cols: session.tail.hidden,
                    epsilon: session.tail.epsilon,
                    stream_address: session.tail.stream_address,
                    label: "q4_row_set_body.linear_attention_norm",
                })
            }
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
            let receipt =
                execute_linear_block_session_body(session, &request, None, None, defer_tail_commit)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
            let expected_cache_rows_after = view
                .call
                .cache_rows_before
                .saturating_add(u64::from(!defer_tail_commit));
            if receipt.status != Q4_LINEAR_BLOCK_SESSION_STATUS_OK
                || !receipt.is_well_formed()
                || receipt.cache_rows_after != expected_cache_rows_after
            {
                return Err(Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED);
            }
            metrics.linear_elapsed_us =
                metrics.linear_elapsed_us.saturating_add(receipt.elapsed_us);
            metrics.attention_norm_elapsed_us = metrics
                .attention_norm_elapsed_us
                .saturating_add(norm.elapsed_us);
            metrics.launch_count = metrics
                .launch_count
                .saturating_add(norm.launch_count as u64)
                .saturating_add(receipt.launch_count as u64);
            metrics.host_stage_returns_avoided = metrics
                .host_stage_returns_avoided
                .saturating_add(1)
                .saturating_add(receipt.host_stage_returns_avoided as u64);
            metrics.static_plan_reuses = metrics
                .static_plan_reuses
                .saturating_add(receipt.static_plan_reuses as u64);
            Ok(request.output_device_address)
        }
        Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
            let mut request = view.full_calls[block.call_index as usize];
            request.expected_cache_rows = view.call.cache_rows_before;
            request.current_device_address = current_hidden_device_address;
            if let Some(address) = attention_core_output_device_address {
                request.attention_core_output_device_address = address;
            }
            request.execution_mode = if view.policy.exact_f32 {
                Q4_BLOCK_EXECUTION_EXACT_CACHED_F32
            } else {
                Q4_BLOCK_EXECUTION_CACHED_Q8
            };
            let session =
                unsafe { &mut *(block.session_handle_address as usize as *mut Q4FullBlockSession) };
            if is_q4_grouped_q8_kernel(session.attention_plan.kernel) {
                metrics.grouped_q8_attention_blocks =
                    metrics.grouped_q8_attention_blocks.saturating_add(1);
            }
            let norm = if !view.policy.exact_f32 && view.policy.attention_norm_q8 {
                request.reserved[0] = 1;
                launch_rms_norm_q8(CudaRmsNormQ8Request {
                    function_handle: usize::try_from(
                        block
                            .attention_norm_q8_function_handle()
                            .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?,
                    )
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?,
                    input_device_address: current_hidden_device_address,
                    scale_device_address: block.attention_norm_scale_device_address,
                    output_device_address: request.attention_input_device_address,
                    q8_values_device_address: session.tail.q8_scratch.values_device_address,
                    q8_scales_device_address: session.tail.q8_scratch.scales_device_address,
                    q8_capacity_values: session.tail.q8_scratch.capacity_values,
                    rows: 1,
                    cols: session.tail.hidden,
                    epsilon: session.tail.epsilon,
                    stream_address: session.tail.stream_address,
                    label: "q4_row_set_body.full_attention_norm_q8",
                })
            } else {
                launch_rms_norm(CudaRmsNormRequest {
                    function_handle: usize::try_from(block.attention_norm_function_handle)
                        .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?,
                    input_device_address: current_hidden_device_address,
                    scale_device_address: block.attention_norm_scale_device_address,
                    output_device_address: request.attention_input_device_address,
                    rows: 1,
                    cols: session.tail.hidden,
                    epsilon: session.tail.epsilon,
                    stream_address: session.tail.stream_address,
                    label: "q4_row_set_body.full_attention_norm",
                })
            }
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
            let receipt = execute_full_block_session_body(
                session,
                &request,
                None,
                None,
                None,
                defer_tail_commit,
            )
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
            let expected_cache_rows_after = view
                .call
                .cache_rows_before
                .saturating_add(u64::from(!defer_tail_commit));
            if receipt.status != Q4_FULL_BLOCK_SESSION_STATUS_OK
                || !receipt.is_well_formed()
                || receipt.cache_rows_after != expected_cache_rows_after
            {
                return Err(Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED);
            }
            metrics.full_elapsed_us = metrics.full_elapsed_us.saturating_add(receipt.elapsed_us);
            metrics.attention_norm_elapsed_us = metrics
                .attention_norm_elapsed_us
                .saturating_add(norm.elapsed_us);
            metrics.launch_count = metrics
                .launch_count
                .saturating_add(norm.launch_count as u64)
                .saturating_add(receipt.launch_count as u64);
            metrics.host_stage_returns_avoided = metrics
                .host_stage_returns_avoided
                .saturating_add(1)
                .saturating_add(receipt.host_stage_returns_avoided as u64);
            metrics.static_plan_reuses = metrics
                .static_plan_reuses
                .saturating_add(receipt.static_plan_reuses as u64);
            Ok(request.output_device_address)
        }
        _ => Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT),
    }
}

#[cfg(target_os = "linux")]
fn q4_row_set_tail_source_identity(
    view: &Q4RowSetView<'_>,
    block_ordinal: usize,
) -> Result<([u64; 4], u64, u32), i32> {
    let block = view
        .blocks
        .get(block_ordinal)
        .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
    let (tail_sources, post_norm_device_address) = match block.block_kind {
        Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
            let request = view
                .linear_calls
                .get(block.call_index as usize)
                .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
            let session =
                unsafe { &*(block.session_handle_address as usize as *const Q4LinearBlockSession) };
            (
                [
                    request.mixer_payload_device_address,
                    request.gate_payload_device_address,
                    request.up_payload_device_address,
                    request.down_payload_device_address,
                ],
                session.post_norm_device_address,
            )
        }
        Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
            let request = view
                .full_calls
                .get(block.call_index as usize)
                .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
            let session =
                unsafe { &*(block.session_handle_address as usize as *const Q4FullBlockSession) };
            (
                [
                    request.mixer_payload_device_address,
                    request.gate_payload_device_address,
                    request.up_payload_device_address,
                    request.down_payload_device_address,
                ],
                session.post_norm_device_address,
            )
        }
        _ => return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT),
    };
    Ok((tail_sources, post_norm_device_address, block.block_kind))
}

#[cfg(target_os = "linux")]
unsafe fn q4_row_set_commit_deferred_block(
    view: &Q4RowSetView<'_>,
    block_ordinal: usize,
) -> Result<(), i32> {
    let block = view
        .blocks
        .get(block_ordinal)
        .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
    match block.block_kind {
        Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
            let session = unsafe {
                &mut *(block.session_handle_address as usize as *mut Q4LinearBlockSession)
            };
            if session.cache_rows != view.call.cache_rows_before {
                return Err(Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED);
            }
            session.tail.execution_count = session.tail.execution_count.saturating_add(1);
            session.execution_count = session.execution_count.saturating_add(1);
            session.cache_rows = session.cache_rows.saturating_add(1);
        }
        Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
            let session =
                unsafe { &mut *(block.session_handle_address as usize as *mut Q4FullBlockSession) };
            if session.cache_rows != view.call.cache_rows_before {
                return Err(Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED);
            }
            session.tail.execution_count = session.tail.execution_count.saturating_add(1);
            session.execution_count = session.execution_count.saturating_add(1);
            session.cache_rows = session.cache_rows.saturating_add(1);
        }
        _ => return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT),
    }
    Ok(())
}

#[cfg(target_os = "linux")]
unsafe fn execute_q4_row_set_physical_tail(
    call: &Q4RowSetBodyExecuteCallV1,
    views: &[Q4RowSetView<'_>],
    row_results: &mut [Q4TokenBodyComponentResultV1],
) -> Result<Q4RowSetBodyComponentResultV1, i32> {
    use lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline;
    use lokai_backend_cuda::qwen35_resident_chunk_runtime::copy_device_to_device_async;
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        launch_q4_q6_projection, CudaQ4Q6ProjectionExecutionRequest,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };
    use std::time::Instant;

    let rows = views.len();
    if rows != 4 || row_results.len() != rows {
        return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
    }
    let buffers = unsafe {
        std::slice::from_raw_parts(
            call.shared_block_buffers_address as usize as *const Q4PromptBlockBuffersV1,
            call.shared_block_buffer_count as usize,
        )
    };
    if buffers.len() != Q4_TOKEN_BODY_BLOCK_COUNT as usize {
        return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
    }
    let mut expected_input = None;
    for buffer in buffers {
        if !buffer.is_well_formed(rows as u64)
            || expected_input.is_some_and(|address| address != buffer.input_device_address)
            || buffer.input_device_address == buffer.output_device_address
        {
            return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
        }
        expected_input = Some(buffer.output_device_address);
    }
    let prompt_policy = unsafe { q4_prompt_execution_policy(views[0].blocks, 0, 0) }
        .map_err(|_| Q4_ROW_SET_BODY_STATUS_NOT_APPLICABLE)?;
    if !prompt_policy.q8_ffn_enabled || prompt_policy.q8_ffn_tile_rows != 4 {
        return Err(Q4_ROW_SET_BODY_STATUS_NOT_APPLICABLE);
    }
    for view in &views[1..] {
        let row_policy = unsafe { q4_prompt_execution_policy(view.blocks, 0, 0) }
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_NOT_APPLICABLE)?;
        if row_policy != prompt_policy {
            return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
        }
    }
    // The distinct row-set module admits only the exact, already-qualified PB4
    // tail. Its prerequisites are part of that native contract, not ambient
    // process policy inherited from the generic prompt canary.
    let fused_post_norm_q8_enabled = true;
    let fused_down_residual_enabled = prompt_policy.q8_ffn_vector_down_headers;
    const PROFILE_EVENTS_PER_BLOCK: usize = 3;
    const PROFILE_EVENT_COUNT: usize =
        3 + Q4_TOKEN_BODY_BLOCK_COUNT as usize * PROFILE_EVENTS_PER_BLOCK;
    const TAIL_PROFILE_EVENTS_PER_BLOCK: usize = 7;
    const TAIL_PROFILE_EVENT_COUNT: usize =
        Q4_TOKEN_BODY_BLOCK_COUNT as usize * TAIL_PROFILE_EVENTS_PER_BLOCK;
    let profile_requested = q4_row_set_device_profile_requested();
    let mut device_timeline = if profile_requested {
        Some(
            CudaDeviceTimeline::new(call.stream_address, PROFILE_EVENT_COUNT)
                .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?,
        )
    } else {
        None
    };
    let mut tail_timeline = if profile_requested {
        Some(
            CudaDeviceTimeline::new(call.stream_address, TAIL_PROFILE_EVENT_COUNT)
                .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?,
        )
    } else {
        None
    };
    let started = Instant::now();
    let hidden_bytes = 5_120usize
        .checked_mul(size_of::<f32>())
        .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
    let hidden_row_stride =
        u64::try_from(hidden_bytes).map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
    let core_row_stride = u64::try_from(
        (Q4_PROMPT_CORE_VALUES_PER_ROW as usize)
            .checked_mul(size_of::<f32>())
            .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?,
    )
    .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .record()
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
    }
    let first_input = buffers[0].input_device_address;
    for (row, view) in views.iter().enumerate() {
        let destination = first_input
            .checked_add(
                u64::try_from(row)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?
                    .saturating_mul(hidden_row_stride),
            )
            .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
        copy_device_to_device_async(
            destination,
            view.call.initial_hidden_device_address,
            hidden_bytes,
            call.stream_address,
            "q4_row_set_physical_tail.gather",
        )
        .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
    }
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .record()
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
    }

    let mut metrics = (0..rows)
        .map(|_| Q4RowSetMetrics::default())
        .collect::<Vec<_>>();
    let mut shared_tail_launch_count = 0u64;
    for (block_ordinal, buffer) in buffers.iter().enumerate() {
        let source_identity = q4_row_set_tail_source_identity(&views[0], block_ordinal)?;
        if views[1..].iter().any(|view| {
            q4_row_set_tail_source_identity(view, block_ordinal).ok() != Some(source_identity)
                || view.blocks[block_ordinal].attention_norm_scale_device_address
                    != views[0].blocks[block_ordinal].attention_norm_scale_device_address
        }) {
            return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
        }
        for (row, view) in views.iter().enumerate() {
            let row_offset =
                u64::try_from(row).map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
            let current = buffer
                .input_device_address
                .checked_add(row_offset.saturating_mul(hidden_row_stride))
                .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
            let core = buffer
                .core_device_address
                .checked_add(row_offset.saturating_mul(core_row_stride))
                .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
            unsafe {
                execute_q4_row_set_block(
                    view,
                    block_ordinal,
                    current,
                    Some(core),
                    true,
                    &mut metrics[row],
                )
            }?;
        }
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        }
        let block = &views[0].blocks[block_ordinal];
        let (tail, request_mixer, request_gate, request_up, request_down, post_norm) =
            match block.block_kind {
                Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                    let request = &views[0].linear_calls[block.call_index as usize];
                    let session = unsafe {
                        &*(block.session_handle_address as usize as *const Q4LinearBlockSession)
                    };
                    (
                        &session.tail,
                        request.mixer_payload_device_address,
                        request.gate_payload_device_address,
                        request.up_payload_device_address,
                        request.down_payload_device_address,
                        session.post_norm_device_address,
                    )
                }
                Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                    let request = &views[0].full_calls[block.call_index as usize];
                    let session = unsafe {
                        &*(block.session_handle_address as usize as *const Q4FullBlockSession)
                    };
                    (
                        &session.tail,
                        request.mixer_payload_device_address,
                        request.gate_payload_device_address,
                        request.up_payload_device_address,
                        request.down_payload_device_address,
                        session.post_norm_device_address,
                    )
                }
                _ => return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT),
            };
        for view in views.iter() {
            let row_block = view
                .blocks
                .get(block_ordinal)
                .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
            let (row_tail, row_mixer_payload) = match row_block.block_kind {
                Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                    let request = view
                        .linear_calls
                        .get(row_block.call_index as usize)
                        .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
                    let session = unsafe {
                        &*(row_block.session_handle_address as usize as *const Q4LinearBlockSession)
                    };
                    (&session.tail, request.mixer_payload_device_address)
                }
                Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                    let request = view
                        .full_calls
                        .get(row_block.call_index as usize)
                        .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
                    let session = unsafe {
                        &*(row_block.session_handle_address as usize as *const Q4FullBlockSession)
                    };
                    (&session.tail, request.mixer_payload_device_address)
                }
                _ => return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT),
            };
            if row_mixer_payload != request_mixer
                || row_tail.stream_address != tail.stream_address
                || row_tail.stream_address != call.stream_address
            {
                return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
            }
        }
        let mut exact_mixer_plan = tail.mixer_plan_q8;
        exact_mixer_plan.batch_size = rows;
        exact_mixer_plan.grid_y =
            u32::try_from(rows).map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
        let mixer_scratch = q4_prompt_q8_scratch(
            buffer.projection_device_address,
            buffer.projection_capacity_values,
            rows,
            Q4_PROMPT_CORE_VALUES_PER_ROW as usize,
        )?;
        let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
        let exact_mixer = launch_q4_q6_projection(
            CudaQ4Q6ProjectionExecutionRequest {
                function_table: tail.functions,
                plan: exact_mixer_plan,
                payload_device_address: request_mixer,
                input_device_address: buffer.core_device_address,
                output_device_address: buffer.mixer_after_device_address,
                stream_address: tail.stream_address,
                alpha: 1.0,
                beta: 0.0,
                q8_activation: Some(mixer_scratch),
                q8_activation_ready: false,
                q4_q8_residual_fusion: None,
                role: "attention_output",
                label: "q4_row_set_body.exact_pb1_rows4_mixer",
            },
            &mut observer,
        )
        .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        let exact_mixer_launches = u64::from(exact_mixer.launch_count);
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        }
        let (tail_projection, tail_pointwise) = q4_prompt_tail(
            tail,
            block_ordinal,
            request_mixer,
            request_gate,
            request_up,
            request_down,
            post_norm,
            usize::try_from(block.attention_norm_q8_function_handle().unwrap_or(0))
                .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?,
            buffer,
            rows,
            [0; 32],
            true,
            false,
            true,
            true,
            true,
            fused_post_norm_q8_enabled,
            fused_down_residual_enabled,
            prompt_policy.q8_ffn_gate_threads,
            prompt_policy.q8_ffn_down_threads,
            prompt_policy.q8_ffn_tile_rows,
            prompt_policy.q8_ffn_vector_gate_headers,
            prompt_policy.q8_ffn_vector_down_headers,
            prompt_policy.q8_ffn_row_parallel4,
            prompt_policy.q8_ffn_gate_up_role_parallel4,
            prompt_policy.q8_ffn_shared_tile8,
            call.q8_projection_tile4_function_handle,
            call.q8_gate_up_tile4_function_handle,
            call.q8_gate_up_rows2_shared_function_handle,
            0,
            0,
            call.q8_projection_vector_tile4_function_handle,
            call.q8_gate_up_vector_tile4_function_handle,
            call.q8_projection_vector_tile4_residual_function_handle,
            tail_timeline.as_mut(),
        )
        .map_err(|error| {
            if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                eprintln!("q4_row_set_physical_tail_failed:block={block_ordinal}:error={error}");
            }
            Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED
        })?;
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        }
        let shared_launches = exact_mixer_launches
            .saturating_add(tail_projection)
            .saturating_add(tail_pointwise);
        shared_tail_launch_count = shared_tail_launch_count.saturating_add(shared_launches);
        if exact_stage_trace_enabled() {
            for row in 0..rows {
                let output = buffer
                    .output_device_address
                    .checked_add(
                        u64::try_from(row)
                            .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?
                            .saturating_mul(hidden_row_stride),
                    )
                    .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
                let _ = trace_exact_device_stage(
                    "q4_row_set_physical_tail.block_output",
                    call.stream_address,
                    output,
                    5_120,
                )?;
            }
        }
        let shared_launch_owner = block_ordinal % rows;
        metrics[shared_launch_owner].launch_count = metrics[shared_launch_owner]
            .launch_count
            .saturating_add(shared_launches);
        metrics[shared_launch_owner].host_stage_returns_avoided = metrics[shared_launch_owner]
            .host_stage_returns_avoided
            .saturating_add((rows.saturating_sub(1) * 4) as u64);
        for view in views {
            unsafe { q4_row_set_commit_deferred_block(view, block_ordinal) }?;
        }
    }

    let final_output = buffers
        .last()
        .map(|buffer| buffer.output_device_address)
        .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
    for (row, view) in views.iter().enumerate() {
        let source = final_output
            .checked_add(
                u64::try_from(row)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?
                    .saturating_mul(hidden_row_stride),
            )
            .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
        copy_device_to_device_async(
            view.call.final_hidden_device_address,
            source,
            hidden_bytes,
            call.stream_address,
            "q4_row_set_physical_tail.scatter",
        )
        .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
    }
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .record()
            .and_then(|_| timeline.synchronize_last())
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        let gather_ns = timeline
            .elapsed_ns(0, 1)
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        let mut linear_core_ns = 0u64;
        let mut full_core_ns = 0u64;
        let mut mixer_ns = 0u64;
        let mut tail_ns = 0u64;
        for block_ordinal in 0..Q4_TOKEN_BODY_BLOCK_COUNT as usize {
            let phase_start = 1 + block_ordinal * PROFILE_EVENTS_PER_BLOCK;
            let core_ns = timeline
                .elapsed_ns(phase_start, phase_start + 1)
                .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
            match views[0].blocks[block_ordinal].block_kind {
                Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                    linear_core_ns = linear_core_ns.saturating_add(core_ns)
                }
                Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                    full_core_ns = full_core_ns.saturating_add(core_ns)
                }
                _ => return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT),
            }
            mixer_ns = mixer_ns.saturating_add(
                timeline
                    .elapsed_ns(phase_start + 1, phase_start + 2)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?,
            );
            tail_ns = tail_ns.saturating_add(
                timeline
                    .elapsed_ns(phase_start + 2, phase_start + 3)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?,
            );
        }
        let last_tail_event = 1 + Q4_TOKEN_BODY_BLOCK_COUNT as usize * PROFILE_EVENTS_PER_BLOCK;
        let scatter_ns = timeline
            .elapsed_ns(last_tail_event, last_tail_event + 1)
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        let total_ns = timeline
            .elapsed_ns(0, last_tail_event + 1)
            .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        let tail_timeline = tail_timeline
            .as_mut()
            .ok_or(Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        unsafe {
            tail_timeline
                .assume_synchronized_by_later_stream_event()
                .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?;
        }
        let mut post_norm_q8_ns = 0u64;
        let mut gate_up_ns = 0u64;
        let mut down_ns = 0u64;
        let mut residual_ns = 0u64;
        for block_ordinal in 0..Q4_TOKEN_BODY_BLOCK_COUNT as usize {
            let phase_start = block_ordinal * TAIL_PROFILE_EVENTS_PER_BLOCK;
            post_norm_q8_ns = post_norm_q8_ns.saturating_add(
                tail_timeline
                    .elapsed_ns(phase_start, phase_start + 1)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?,
            );
            gate_up_ns = gate_up_ns.saturating_add(
                tail_timeline
                    .elapsed_ns(phase_start + 1, phase_start + 2)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?,
            );
            down_ns = down_ns.saturating_add(
                tail_timeline
                    .elapsed_ns(phase_start + 4, phase_start + 5)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?,
            );
            residual_ns = residual_ns.saturating_add(
                tail_timeline
                    .elapsed_ns(phase_start + 5, phase_start + 6)
                    .map_err(|_| Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED)?,
            );
        }
        eprintln!(
            "q4_row_set_device_profile_v1:total_ns={total_ns}:gather_ns={gather_ns}:linear_core_ns={linear_core_ns}:full_core_ns={full_core_ns}:mixer_ns={mixer_ns}:tail_ns={tail_ns}:post_norm_q8_ns={post_norm_q8_ns}:gate_up_ns={gate_up_ns}:down_ns={down_ns}:residual_ns={residual_ns}:scatter_ns={scatter_ns}:events={}:tail_events={}",
            timeline.recorded_count(),
            tail_timeline.recorded_count()
        );
    }

    let mut aggregate_launches = 0u64;
    let mut aggregate_reuses = 0u64;
    let mut aggregate_returns_avoided = 0u64;
    for (row, (view, metric)) in views.iter().zip(metrics.iter()).enumerate() {
        if metric.launch_count == 0 {
            return Err(Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED);
        }
        aggregate_launches = aggregate_launches.saturating_add(metric.launch_count);
        aggregate_reuses = aggregate_reuses.saturating_add(metric.static_plan_reuses);
        aggregate_returns_avoided =
            aggregate_returns_avoided.saturating_add(metric.host_stage_returns_avoided);
        row_results[row] = Q4TokenBodyComponentResultV1 {
            status: Q4_TOKEN_BODY_COMPONENT_STATUS_OK,
            blocks_executed: Q4_TOKEN_BODY_BLOCK_COUNT,
            linear_blocks_executed: Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT,
            full_blocks_executed: Q4_TOKEN_BODY_FULL_BLOCK_COUNT,
            cache_rows_after: view.call.cache_rows_before.saturating_add(1),
            elapsed_us: metric
                .linear_elapsed_us
                .saturating_add(metric.full_elapsed_us)
                .saturating_add(metric.attention_norm_elapsed_us),
            linear_elapsed_us: metric.linear_elapsed_us,
            full_elapsed_us: metric.full_elapsed_us,
            attention_norm_elapsed_us: metric.attention_norm_elapsed_us,
            kernel_launch_count: metric.launch_count,
            host_stage_returns_avoided: metric.host_stage_returns_avoided,
            static_plan_reuses: metric.static_plan_reuses,
            ..Q4TokenBodyComponentResultV1::empty(1)
        };
    }
    let row_count = rows as u64;
    let device_copy_submission_count = row_count.saturating_mul(2);
    Ok(Q4RowSetBodyComponentResultV1 {
        status: Q4_ROW_SET_BODY_STATUS_OK,
        rows_executed: row_count,
        blocks_executed: row_count.saturating_mul(Q4_TOKEN_BODY_BLOCK_COUNT),
        linear_blocks_executed: row_count.saturating_mul(Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT),
        full_blocks_executed: row_count.saturating_mul(Q4_TOKEN_BODY_FULL_BLOCK_COUNT),
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        kernel_launch_count: aggregate_launches,
        host_submission_count: aggregate_launches.saturating_add(device_copy_submission_count),
        device_copy_submission_count,
        physical_tail_blocks_executed: Q4_TOKEN_BODY_BLOCK_COUNT,
        shared_tail_launch_count,
        shared_weight_row_reuses: 0,
        static_plan_reuses: aggregate_reuses,
        host_stage_returns_avoided: aggregate_returns_avoided,
        ..Q4RowSetBodyComponentResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
fn q4_row_set_expected_launches(policy: Q4RowSetPolicy, metrics: &Q4RowSetMetrics) -> u64 {
    let fused_norm_q8_requantize = policy.fused_norm_q8 && fused_norm_q8_requantize_enabled();
    let launches_per_block = if policy.exact_f32 {
        12
    } else if policy.cooperative_ffn {
        8
    } else if policy.gate_up_output_quant && policy.fused_norm_q8 && !fused_norm_q8_requantize {
        9
    } else if policy.fused_norm_q8 && !fused_norm_q8_requantize {
        10
    } else {
        11
    };
    Q4_TOKEN_BODY_BLOCK_COUNT
        .saturating_mul(launches_per_block)
        .saturating_add(metrics.split_recurrent_blocks)
        .saturating_add(if policy.exact_f32 || !policy.attention_norm_q8 {
            metrics.grouped_q8_attention_blocks
        } else {
            0
        })
        .saturating_sub(if policy.fused_full_attention_append {
            Q4_TOKEN_BODY_FULL_BLOCK_COUNT
        } else {
            0
        })
}

#[cfg(target_os = "linux")]
unsafe fn execute_q4_row_set_body_inner(
    call: &Q4RowSetBodyExecuteCallV1,
    row_results: &mut [Q4TokenBodyComponentResultV1],
) -> Result<Q4RowSetBodyComponentResultV1, i32> {
    use std::time::Instant;

    let views = unsafe { q4_row_set_views(call) }?;
    if row_results.len() != views.len() {
        return Err(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT);
    }
    if call.physical_tail_mode == Q4_ROW_SET_BODY_PHYSICAL_TAIL_Q8_PB4 {
        return unsafe { execute_q4_row_set_physical_tail(call, &views, row_results) };
    }
    let started = Instant::now();
    let mut current = views
        .iter()
        .map(|view| view.call.initial_hidden_device_address)
        .collect::<Vec<_>>();
    let mut metrics = (0..views.len())
        .map(|_| Q4RowSetMetrics::default())
        .collect::<Vec<_>>();
    for block_ordinal in 0..Q4_TOKEN_BODY_BLOCK_COUNT as usize {
        for row in 0..views.len() {
            current[row] = match unsafe {
                execute_q4_row_set_block(
                    &views[row],
                    block_ordinal,
                    current[row],
                    None,
                    false,
                    &mut metrics[row],
                )
            } {
                Ok(address) => address,
                Err(status) => {
                    if std::env::var("LOKAI_Q4_ROW_SET_TRACE").as_deref() == Ok("1") {
                        eprintln!(
                            "q4_row_set_reject:block_execution:row={row}:block={block_ordinal}:status={status}"
                        );
                    }
                    return Err(status);
                }
            };
        }
    }
    let mut aggregate_launches = 0u64;
    let mut aggregate_reuses = 0u64;
    let mut aggregate_returns_avoided = 0u64;
    for (row, ((view, metric), output)) in views
        .iter()
        .zip(metrics.iter())
        .zip(current.iter())
        .enumerate()
    {
        if *output != view.call.final_hidden_device_address
            || metric.launch_count != q4_row_set_expected_launches(view.policy, metric)
        {
            return Err(Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED);
        }
        aggregate_launches = aggregate_launches.saturating_add(metric.launch_count);
        aggregate_reuses = aggregate_reuses.saturating_add(metric.static_plan_reuses);
        aggregate_returns_avoided =
            aggregate_returns_avoided.saturating_add(metric.host_stage_returns_avoided);
        row_results[row] = Q4TokenBodyComponentResultV1 {
            status: Q4_TOKEN_BODY_COMPONENT_STATUS_OK,
            blocks_executed: Q4_TOKEN_BODY_BLOCK_COUNT,
            linear_blocks_executed: Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT,
            full_blocks_executed: Q4_TOKEN_BODY_FULL_BLOCK_COUNT,
            cache_rows_after: view.call.cache_rows_before.saturating_add(1),
            elapsed_us: metric
                .linear_elapsed_us
                .saturating_add(metric.full_elapsed_us)
                .saturating_add(metric.attention_norm_elapsed_us),
            linear_elapsed_us: metric.linear_elapsed_us,
            full_elapsed_us: metric.full_elapsed_us,
            attention_norm_elapsed_us: metric.attention_norm_elapsed_us,
            kernel_launch_count: metric.launch_count,
            host_stage_returns_avoided: metric.host_stage_returns_avoided,
            static_plan_reuses: metric.static_plan_reuses,
            ..Q4TokenBodyComponentResultV1::empty(1)
        };
    }
    let rows = views.len() as u64;
    Ok(Q4RowSetBodyComponentResultV1 {
        status: Q4_ROW_SET_BODY_STATUS_OK,
        rows_executed: rows,
        blocks_executed: rows.saturating_mul(Q4_TOKEN_BODY_BLOCK_COUNT),
        linear_blocks_executed: rows.saturating_mul(Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT),
        full_blocks_executed: rows.saturating_mul(Q4_TOKEN_BODY_FULL_BLOCK_COUNT),
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        kernel_launch_count: aggregate_launches,
        host_submission_count: aggregate_launches,
        static_plan_reuses: aggregate_reuses,
        host_stage_returns_avoided: aggregate_returns_avoided,
        ..Q4RowSetBodyComponentResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn execute_q4_row_set_body(
    call: *const Q4RowSetBodyExecuteCallV1,
    row_results: *mut Q4TokenBodyComponentResultV1,
    result: *mut Q4RowSetBodyComponentResultV1,
) -> i32 {
    if call.is_null() || row_results.is_null() || result.is_null() {
        return Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
        let row_count =
            usize::try_from(call.row_count).map_err(|_| Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT)?;
        let row_results = std::slice::from_raw_parts_mut(row_results, row_count);
        execute_q4_row_set_body_inner(call, row_results)
    }))
    .unwrap_or(Err(Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4RowSetBodyComponentResultV1 {
        status,
        ..Q4RowSetBodyComponentResultV1::empty()
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn execute_q4_row_set_body(
    _call: *const Q4RowSetBodyExecuteCallV1,
    _row_results: *mut Q4TokenBodyComponentResultV1,
    result: *mut Q4RowSetBodyComponentResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4RowSetBodyComponentResultV1 {
                status: Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED,
                ..Q4RowSetBodyComponentResultV1::empty()
            }
        };
    }
    Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
fn q4_prompt_f32_address(base: u64, values: usize) -> Result<u64, i32> {
    let byte_offset = u64::try_from(values)
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
        .checked_mul(size_of::<f32>() as u64)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    base.checked_add(byte_offset)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
}

#[cfg(target_os = "linux")]
fn q4_prompt_projection_plan(
    functions: lokai_backend_cuda::CudaQ4Q6ProjectionFunctionTable,
    batch: usize,
    rows: usize,
    cols: usize,
    threads: u32,
) -> Result<lokai_backend_cuda::CudaQ4Q6ProjectionPlan, i32> {
    use lokai_backend_cuda::{
        plan_q4_q6_projection, CudaQ4Q6ProjectionRequest, CudaQ4Q6Quantization,
    };

    let use_tile4 = (2..=4).contains(&batch);
    let use_tile8 = batch > 4;
    let plan = plan_q4_q6_projection(CudaQ4Q6ProjectionRequest {
        quantization: CudaQ4Q6Quantization::Q4K,
        batch_size: batch,
        rows,
        cols,
        threads,
        row_tile: 1,
        q4_batch_tile_enabled: batch > 1,
        q4_batch_tile_strict: batch > 1,
        q4_batch_tile_rows: if use_tile4 { 4 } else { 8 },
        q4_batch_warp_tile4_enabled: use_tile4,
        q4_batch_warp_tile4_strict: use_tile4,
        q4_batch_warp_tile8_enabled: use_tile8,
        q4_batch_warp_tile8_strict: use_tile8,
        q4_multi_warp_row_enabled: false,
        q4_multi_warp_row_strict: false,
        q4_multi_warps_per_row: 4,
        q4_warp_row_enabled: batch == 1,
        q4_warp_row_strict: batch == 1,
    })
    .map_err(|error| {
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
            eprintln!(
                "q4_prompt_projection_plan_not_applicable:batch={batch}:rows={rows}:cols={cols}:threads={threads}:error={error}"
            );
        }
        Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE
    })?;
    if functions.function_handle(plan.kernel).is_none() {
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
            eprintln!(
                "q4_prompt_projection_kernel_missing:batch={batch}:rows={rows}:cols={cols}:threads={threads}:kernel={}",
                plan.kernel.symbol()
            );
        }
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    Ok(plan)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn q4_prompt_projection(
    functions: lokai_backend_cuda::CudaQ4Q6ProjectionFunctionTable,
    payload_device_address: u64,
    input_device_address: u64,
    output_device_address: u64,
    batch: usize,
    rows: usize,
    cols: usize,
    threads: u32,
    stream_address: u64,
    source_lease_identity: [u8; 32],
    semantic_layer_index: Option<usize>,
    role: &'static str,
    label: &'static str,
) -> Result<u64, i32> {
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        launch_q4_q6_projection, CudaQ4Q6ProjectionExecutionRequest,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };

    if (role.starts_with("ffn_") && q4_prompt_large_batch_f32_active(batch))
        || (q4_prompt_large_batch_f32_body_active(batch)
            && q4_prompt_large_batch_f32_body_role(role))
    {
        return q4_prompt_large_batch_f32_projection(
            payload_device_address,
            input_device_address,
            output_device_address,
            batch,
            rows,
            cols,
            stream_address,
            source_lease_identity,
            semantic_layer_index,
            role,
            label,
        );
    }
    let plan = q4_prompt_projection_plan(functions, batch, rows, cols, threads)?;
    let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    let receipt = launch_q4_q6_projection(
        CudaQ4Q6ProjectionExecutionRequest {
            function_table: functions,
            plan,
            payload_device_address,
            input_device_address,
            output_device_address,
            stream_address,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: None,
            q8_activation_ready: false,
            q4_q8_residual_fusion: None,
            role,
            label,
        },
        &mut observer,
    )
    .map_err(|error| {
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
            eprintln!(
                "q4_prompt_projection_failed:role={role}:label={label}:batch={batch}:rows={rows}:cols={cols}:error={error}"
            );
        }
        Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
    })?;
    Ok(u64::from(receipt.launch_count))
}

#[cfg(target_os = "linux")]
fn q4_prompt_q8_scratch(
    base_device_address: u64,
    capacity_f32_values: u64,
    batch: usize,
    cols: usize,
) -> Result<lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ActivationScratch, i32> {
    use lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ActivationScratch;

    let values = batch
        .checked_mul(cols)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if values == 0 || values % 32 != 0 {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let scale_bytes = values
        .checked_div(32)
        .and_then(|groups| groups.checked_mul(size_of::<f32>()))
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let required_bytes = values
        .checked_add(scale_bytes)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let capacity_bytes = usize::try_from(capacity_f32_values)
        .ok()
        .and_then(|capacity| capacity.checked_mul(size_of::<f32>()))
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if required_bytes > capacity_bytes {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let scales_device_address = base_device_address
        .checked_add(
            u64::try_from(values).map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
        )
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    Ok(CudaQ4Q8ActivationScratch {
        values_device_address: base_device_address,
        scales_device_address,
        capacity_values: values,
    })
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn q4_prompt_q8_projection(
    functions: lokai_backend_cuda::CudaQ4Q6ProjectionFunctionTable,
    payload_device_address: u64,
    input_device_address: u64,
    output_device_address: u64,
    batch: usize,
    rows: usize,
    cols: usize,
    threads: u32,
    tile_rows: usize,
    vector_headers: bool,
    row_parallel4: bool,
    shared_tile8: bool,
    q8_activation_ready: bool,
    residual_fusion: Option<
        lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ResidualFusion,
    >,
    stream_address: u64,
    scratch: lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ActivationScratch,
    role: &'static str,
    label: &'static str,
) -> Result<u64, i32> {
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        launch_q4_q6_projection, CudaQ4Q6ProjectionExecutionRequest,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };

    let mut plan = q4_prompt_projection_plan(functions, batch, rows, cols, threads)?
        .with_q4_q8_activation_batch_tile(threads, tile_rows)
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    if vector_headers {
        if tile_rows != 4 {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        plan.kernel = lokai_backend_cuda::CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4;
    }
    if row_parallel4 {
        if !vector_headers || batch != 4 || tile_rows != 4 || threads != 128 {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
        }
        plan.grid_x =
            u32::try_from(rows).map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        plan.grid_y = 1;
    }
    if shared_tile8 {
        if vector_headers || row_parallel4 || tile_rows != 8 || !matches!(threads, 64 | 256) {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
        }
        let rows_per_cta = if threads == 64 { 1 } else { 4 };
        plan.grid_x = u32::try_from(rows.div_ceil(rows_per_cta))
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        plan.grid_y = u32::try_from(batch.div_ceil(8))
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    }
    if functions.function_handle(plan.kernel).is_none() {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    let receipt = launch_q4_q6_projection(
        CudaQ4Q6ProjectionExecutionRequest {
            function_table: functions,
            plan,
            payload_device_address,
            input_device_address,
            output_device_address,
            stream_address,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: Some(scratch),
            q8_activation_ready,
            q4_q8_residual_fusion: residual_fusion,
            role,
            label,
        },
        &mut observer,
    )
    .map_err(|error| {
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
            eprintln!(
                "q4_prompt_q8_projection_failed:role={role}:label={label}:batch={batch}:rows={rows}:cols={cols}:error={error}"
            );
        }
        Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
    })?;
    Ok(u64::from(receipt.launch_count))
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn q4_prompt_grouped_q8_projection(
    functions: lokai_backend_cuda::CudaQ4Q6ProjectionFunctionTable,
    payload_device_addresses: [u64; 4],
    input_device_address: u64,
    output_device_address: u64,
    batch: usize,
    output_rows: [u64; 4],
    projection_count: usize,
    cols: usize,
    threads: u32,
    stream_address: u64,
    scratch: lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ActivationScratch,
    role: &'static str,
    label: &'static str,
) -> Result<u64, i32> {
    use lokai_backend_cuda::raw_quant_projection_runtime::{
        launch_q4_grouped_projection, CudaQ4GroupedProjectionExecutionRequest,
        NoopCudaQ4Q6ProjectionLaunchObserver,
    };

    if !(2..=4).contains(&projection_count) || batch != 4 {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let max_rows = output_rows[..projection_count]
        .iter()
        .try_fold(0usize, |total, rows| {
            usize::try_from(*rows)
                .ok()
                .and_then(|rows| total.checked_add(rows))
        })
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let plan = lokai_backend_cuda::plan_q4_q8_grouped_vector_tile4_projection(
        lokai_backend_cuda::CudaQ4GroupedProjectionRequest {
            projection_count,
            batch_size: batch,
            max_rows,
            cols,
            threads,
        },
    )
    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
    if functions.function_handle(plan.kernel).is_none() {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let mut output_offsets = [0u64; 4];
    for index in 1..projection_count {
        output_offsets[index] = output_offsets[index - 1]
            .checked_add(output_rows[index - 1])
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    }
    let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
    let receipt = launch_q4_grouped_projection(
        CudaQ4GroupedProjectionExecutionRequest {
            function_table: functions,
            plan,
            payload_device_addresses,
            output_offsets,
            output_rows,
            input_device_address,
            output_device_address,
            stream_address,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: Some(scratch),
            q8_activation_ready: false,
            role,
            label,
        },
        &mut observer,
    )
    .map_err(|error| {
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
            eprintln!(
                "q4_prompt_grouped_q8_projection_failed:role={role}:label={label}:batch={batch}:projections={projection_count}:rows={output_rows:?}:cols={cols}:error={error}"
            );
        }
        Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
    })?;
    Ok(u64::from(receipt.launch_count))
}

#[cfg(target_os = "linux")]
fn q4_prompt_grouped_attention_requested() -> bool {
    matches!(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_GROUPED_ATTENTION_INPUT")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_f32_requested() -> bool {
    matches!(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_LARGE_BATCH_F32_GEMM")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_f32_min_rows() -> usize {
    std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_LARGE_BATCH_F32_MIN_ROWS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(224)
        .clamp(32, Q4_PROMPT_BODY_MAX_ROWS as usize)
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_f32_active(rows: usize) -> bool {
    q4_prompt_large_batch_f32_requested() && rows >= q4_prompt_large_batch_f32_min_rows()
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_f32_body_requested() -> bool {
    matches!(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_LARGE_BATCH_F32_BODY")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_f32_body_active(rows: usize) -> bool {
    q4_prompt_large_batch_f32_active(rows) && q4_prompt_large_batch_f32_body_requested()
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_f32_body_role(role: &str) -> bool {
    matches!(
        role,
        "linear_qkv"
            | "linear_z"
            | "linear_alpha"
            | "linear_beta"
            | "full_q"
            | "full_k"
            | "full_v"
            | "attention_output"
    )
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_bf16_requested() -> bool {
    matches!(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_bf16_role_allowed(role: &str, role_filter: &str) -> bool {
    if role_filter.trim().is_empty() {
        return true;
    }
    role_filter.split(',').any(|entry| {
        let candidate = entry.trim();
        candidate.eq_ignore_ascii_case("all")
            || candidate == "*"
            || candidate.eq_ignore_ascii_case(role)
    })
}

#[cfg(target_os = "linux")]
fn q4_prompt_large_batch_bf16_role_count(roles: &[&str]) -> u64 {
    if !q4_prompt_large_batch_bf16_requested() {
        return 0;
    }
    let role_filter =
        std::env::var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16_ROLES").unwrap_or_default();
    roles
        .iter()
        .filter(|role| q4_prompt_large_batch_bf16_role_allowed(role, &role_filter))
        .count() as u64
}

#[cfg(target_os = "linux")]
fn q4_prompt_diagnostic_stage(block_ordinal: usize, stage: &str) {
    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
        eprintln!("q4_prompt_block_stage:block={block_ordinal}:stage={stage}");
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn q4_prompt_large_batch_f32_projection(
    payload_device_address: u64,
    input_device_address: u64,
    output_device_address: u64,
    batch_rows: usize,
    weight_rows: usize,
    weight_cols: usize,
    stream_address: u64,
    source_lease_identity: [u8; 32],
    semantic_layer_index: Option<usize>,
    semantic_role: &'static str,
    label: &'static str,
) -> Result<u64, i32> {
    use lokai_backend_cuda::q4_large_batch_projection::{
        CudaQ4LargeBatchProjectionRequest, CudaQ4LargeBatchProjectionWorkspace,
    };
    let resources = q4_prompt_resources(stream_address)?;
    let mut guard = resources
        .lock()
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    if guard.projection.is_none() {
        let architecture = std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
            .unwrap_or_else(|_| "compute_86".to_string());
        let workspace =
            CudaQ4LargeBatchProjectionWorkspace::bind(&architecture).map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!(
                        "q4_prompt_large_batch_workspace_bind_failed:label={label}:error={error}"
                    );
                }
                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
            })?;
        guard.projection = Some(workspace);
    }
    let workspace = guard
        .projection.as_mut()
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    let receipt = workspace
        .execute(CudaQ4LargeBatchProjectionRequest {
            payload_device_address,
            input_device_address,
            output_device_address,
            batch_rows,
            weight_rows,
            weight_cols,
            stream_address,
            source_lease_identity,
            semantic_role,
            semantic_layer_index,
            label,
        })
        .map_err(|error| {
            if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                eprintln!("q4_prompt_large_batch_projection_failed:label={label}:error={error}");
            }
            Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
        })?;
    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_PROMPT_LARGE_BATCH_F32_RECEIPT").is_some() {
        eprintln!("q4_prompt_large_batch_projection:{}", receipt.receipt);
    }
    Ok(receipt.kernel_launch_count)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn q4_prompt_tiled_bf16_gemm_attention(
    kv_dtype: lokai_backend_cuda::kv_cache_dtype::KvCacheDtype,
    append_kv_rows_function_handle: u64,
    q_device_address: u64,
    k_device_address: u64,
    v_device_address: u64,
    q_norm_device_address: u64,
    k_norm_device_address: u64,
    k_cache_device_address: u64,
    v_cache_device_address: u64,
    output_device_address: u64,
    cache_rows_before: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    epsilon: f32,
    stream_address: u64,
) -> Result<u64, i32> {
    use lokai_backend_cuda::qwen35_tiled_bf16_gemm_attention_runtime::{
        Qwen35TiledAttentionOperandMode, Qwen35TiledBf16GemmAttentionRequest,
        Qwen35TiledBf16GemmAttentionSession,
    };
    let resources = q4_prompt_resources(stream_address)?;
    let mut owner = resources
        .lock()
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    let guard = &mut owner.attention;
    let key = kv_dtype as u32;
    if !guard.contains_key(&key) {
        let architecture = std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
            .unwrap_or_else(|_| "compute_86".to_string());
        let session = Qwen35TiledBf16GemmAttentionSession::bind_with_kv_dtype(
            &architecture,
            stream_address,
            kv_dtype,
        )
        .map_err(|error| {
            if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                eprintln!("q4_prompt_tiled_bf16_attention_bind_failed:error={error}");
            }
            Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE
        })?;
        guard.insert(key, session);
    }
    let session = guard
        .get_mut(&key)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    let receipt = session
        .execute(Qwen35TiledBf16GemmAttentionRequest {
            append_kv_rows_function_handle: usize::try_from(append_kv_rows_function_handle)
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
            kv_cache_ready: false,
            operand_mode: Qwen35TiledAttentionOperandMode::Bf16,
            direct_primary_kv: q4_prompt_direct_primary_bf16_kv_requested(kv_dtype),
            q_device_address,
            k_device_address,
            v_device_address,
            q_norm_device_address,
            k_norm_device_address,
            k_cache_device_address,
            v_cache_device_address,
            output_device_address,
            cache_rows_before,
            rows,
            heads,
            kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            epsilon,
            stream_address,
            label: "q4_prompt_body.tiled_bf16_gemm_attention",
        })
        .map_err(|error| {
            if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some()
                || std::env::var_os("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_BF16_GEMM_ATTENTION_RECEIPT")
                    .is_some()
            {
                eprintln!("q4_prompt_tiled_bf16_attention_failed:error={error}");
            }
            Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
        })?;
    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_BF16_GEMM_ATTENTION_RECEIPT").is_some() {
        let source_sha256 = receipt
            .source_sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        eprintln!(
            concat!(
                "q4_prompt_tiled_bf16_attention:",
                "{{\"rows\":{},\"prefix_rows\":{},\"kernel_launch_count\":{}",
                ",\"gemm_launch_count\":{},\"workspace_bytes\":{}",
                ",\"workspace_allocated\":{},\"submission_elapsed_us\":{}",
                ",\"direct_primary_kv\":{},\"packed_kv_bytes\":{}",
                ",\"source_sha256\":\"{}\"}}"
            ),
            receipt.rows,
            receipt.prefix_rows,
            receipt.kernel_launch_count,
            receipt.gemm_launch_count,
            receipt.workspace_bytes,
            receipt.workspace_allocated,
            receipt.elapsed_us,
            receipt.direct_primary_kv,
            receipt.packed_kv_bytes,
            source_sha256,
        );
    }
    Ok(receipt
        .kernel_launch_count
        .saturating_add(receipt.gemm_launch_count))
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q4PromptExecutionPolicy {
    linear_rows_enabled: bool,
    q8_ffn_enabled: bool,
    q8_ffn_gate_threads: u32,
    q8_ffn_down_threads: u32,
    q8_ffn_tile_rows: usize,
    q8_ffn_vector_gate_headers: bool,
    q8_ffn_vector_down_headers: bool,
    q8_ffn_row_parallel4: bool,
    q8_ffn_gate_up_role_parallel4: bool,
    q8_ffn_shared_tile8: bool,
    q8_attention_input_enabled: bool,
    grouped_attention_input_enabled: bool,
}

#[cfg(target_os = "linux")]
fn q4_prompt_variant_policy(
    body_variant: CudaQ4Q8BodyVariant,
) -> (bool, u32, u32, usize, bool, bool) {
    use CudaQ4Q8BodyVariant::*;

    match body_variant {
        Pb1VectorHeadersMmvqFfnMixerAttentionPromptTile8_4x128 => (true, 128, 128, 8, false, false),
        Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256 => {
            (true, 256, 256, 8, false, false)
        }
        Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64 => {
            (true, 64, 64, 8, false, false)
        }
        Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8 => {
            (true, 128, 128, 4, true, true)
        }
        Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8 => {
            (true, 64, 64, 4, true, true)
        }
        Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsHalfBroadcast4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsNarrowPairHeaders4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDownRowPair4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsCooperativeFfn4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGateUpOutputQ8_2x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsDecodeNarrowHeaders4x128
        | Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsFusedFullAttention4x128 => {
            (true, 128, 128, 4, true, true)
        }
        Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128 => {
            (true, 256, 256, 4, true, true)
        }
        Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128 => {
            (true, 256, 128, 4, true, true)
        }
        _ => (false, 128, 128, 4, false, false),
    }
}

#[cfg(target_os = "linux")]
unsafe fn q4_prompt_execution_policy(
    blocks: &[Q4TokenBodyBlockPlanV1],
    linear_conv_rows_function_handle: u64,
    linear_recurrent_rows_function_handle: u64,
) -> Result<Q4PromptExecutionPolicy, i32> {
    let mut body_variant = None;
    let mut attention_input_mode = None;
    for block in blocks {
        let (block_variant, block_attention_input_mode) = match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let session = unsafe {
                    (block.session_handle_address as usize as *const Q4LinearBlockSession)
                        .as_ref()
                        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                };
                (session.tail.body_variant, session.attention_input_mode)
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let session = unsafe {
                    (block.session_handle_address as usize as *const Q4FullBlockSession)
                        .as_ref()
                        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                };
                (session.tail.body_variant, session.attention_input_mode)
            }
            _ => return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
        };
        if body_variant.is_some_and(|value| value != block_variant)
            || attention_input_mode.is_some_and(|value| value != block_attention_input_mode)
        {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        body_variant = Some(block_variant);
        attention_input_mode = Some(block_attention_input_mode);
    }
    let body_variant = body_variant.ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let attention_input_mode =
        attention_input_mode.ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let (
        q8_ffn_enabled,
        q8_ffn_gate_threads,
        q8_ffn_down_threads,
        q8_ffn_tile_rows,
        gate_headers,
        down_headers,
    ) = q4_prompt_variant_policy(body_variant);
    Ok(Q4PromptExecutionPolicy {
        linear_rows_enabled: linear_conv_rows_function_handle != 0
            && linear_recurrent_rows_function_handle != 0,
        q8_ffn_enabled,
        q8_ffn_gate_threads,
        q8_ffn_down_threads,
        q8_ffn_tile_rows,
        q8_ffn_vector_gate_headers: gate_headers,
        q8_ffn_vector_down_headers: down_headers,
        q8_ffn_row_parallel4: body_variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128,
        q8_ffn_gate_up_role_parallel4: body_variant
            == CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128,
        q8_ffn_shared_tile8: matches!(
            body_variant,
            CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256
                | CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64
        ),
        q8_attention_input_enabled: attention_input_mode == Q4_ATTENTION_INPUT_GROUPED_Q8,
        grouped_attention_input_enabled: attention_input_mode == Q4_ATTENTION_INPUT_GROUPED_Q8
            && q4_prompt_grouped_attention_requested(),
    })
}

#[cfg(target_os = "linux")]
fn q4_prompt_tail(
    session: &Q4BlockTailSession,
    block_ordinal: usize,
    mixer_payload_device_address: u64,
    gate_payload_device_address: u64,
    up_payload_device_address: u64,
    down_payload_device_address: u64,
    post_norm_device_address: u64,
    post_norm_q8_function_handle: usize,
    buffers: &Q4PromptBlockBuffersV1,
    rows: usize,
    source_lease_identity: [u8; 32],
    q8_ffn_enabled: bool,
    q8_mixer_enabled: bool,
    mixer_prepared: bool,
    exact_pb1_gate_up: bool,
    exact_pb1_down: bool,
    fused_post_norm_q8_enabled: bool,
    fused_down_residual_enabled: bool,
    q8_ffn_gate_threads: u32,
    q8_ffn_down_threads: u32,
    q8_ffn_tile_rows: usize,
    q8_ffn_vector_gate_headers: bool,
    q8_ffn_vector_down_headers: bool,
    q8_ffn_row_parallel4: bool,
    q8_ffn_gate_up_role_parallel4: bool,
    q8_ffn_shared_tile8: bool,
    q8_projection_tile4_function_handle: u64,
    q8_gate_up_tile4_function_handle: u64,
    q8_gate_up_rows2_shared_function_handle: u64,
    q8_projection_tile8_function_handle: u64,
    q8_gate_up_tile8_function_handle: u64,
    q8_projection_vector_tile4_function_handle: u64,
    q8_gate_up_vector_tile4_function_handle: u64,
    q8_projection_vector_tile4_residual_function_handle: u64,
    mut device_timeline: Option<&mut lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline>,
) -> Result<(u64, u64), i32> {
    use lokai_backend_cuda::pointwise_runtime::{
        launch_ffn_activation_multiply, launch_resident_f32_add_scaled,
        launch_residual_rmsnorm_q8_pair_inplace, launch_rms_norm, launch_rms_norm_q8,
        CudaFfnActMulRequest, CudaFfnActivation, CudaResidentAddScaledRequest,
        CudaResidualRmsNormQ8PairRequest, CudaRmsNormQ8Request, CudaRmsNormRequest,
    };

    let threads = session.mixer_plan_f32.threads;
    if (q8_ffn_vector_gate_headers || q8_ffn_vector_down_headers)
        && (!q8_ffn_enabled || q8_ffn_tile_rows != 4)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    if q8_ffn_row_parallel4
        && (rows != 4 || q8_ffn_gate_threads != 128 || q8_ffn_down_threads != 128)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if q8_ffn_gate_up_role_parallel4 && (rows != 4 || q8_ffn_gate_threads != 256) {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if q8_ffn_shared_tile8
        && (!q8_ffn_enabled
            || q8_ffn_tile_rows != 8
            || !matches!(q8_ffn_gate_threads, 64 | 256)
            || q8_ffn_down_threads != q8_ffn_gate_threads
            || q8_ffn_vector_gate_headers
            || q8_ffn_vector_down_headers)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let mut projection_launches = 0u64;
    let mut pointwise_launches = 0u64;
    if fused_post_norm_q8_enabled
        && (!q8_ffn_enabled || rows != 4 || post_norm_q8_function_handle == 0)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if q8_mixer_enabled
        && (!q8_ffn_enabled || rows != 4 || q8_ffn_tile_rows != 4 || !q8_ffn_vector_down_headers)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if q8_mixer_enabled && mixer_prepared {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    if exact_pb1_gate_up
        && (!q8_ffn_enabled || rows != 4 || !mixer_prepared || !fused_post_norm_q8_enabled)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if exact_pb1_down && (!exact_pb1_gate_up || !fused_down_residual_enabled) {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if fused_down_residual_enabled
        && (!q8_ffn_enabled
            || rows != 4
            || !q8_ffn_vector_down_headers
            || q8_projection_vector_tile4_residual_function_handle == 0)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let gate_scratch = if q8_ffn_enabled {
        Some(q4_prompt_q8_scratch(
            buffers.gate_up_device_address,
            buffers.gate_up_capacity_values,
            rows,
            session.hidden,
        )?)
    } else {
        None
    };
    if mixer_prepared {
        // The caller has populated mixer_after_device_address with the exact
        // PB1 projection for every row on this stream.
    } else if q8_mixer_enabled {
        let mut q8_functions = session
            .functions
            .with_q4_q8_tile4_function_handles(
                usize::try_from(q8_projection_tile4_function_handle)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                usize::try_from(q8_gate_up_tile4_function_handle)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
            )
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        q8_functions = q8_functions
            .with_q4_q8_vector_tile4_function_handles(
                usize::try_from(q8_projection_vector_tile4_function_handle)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                usize::try_from(q8_gate_up_vector_tile4_function_handle)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
            )
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        let mixer_scratch = q4_prompt_q8_scratch(
            buffers.projection_device_address,
            buffers.projection_capacity_values,
            rows,
            Q4_PROMPT_CORE_VALUES_PER_ROW as usize,
        )?;
        projection_launches = projection_launches.saturating_add(q4_prompt_q8_projection(
            q8_functions,
            mixer_payload_device_address,
            buffers.core_device_address,
            buffers.mixer_after_device_address,
            rows,
            session.hidden,
            Q4_PROMPT_CORE_VALUES_PER_ROW as usize,
            threads,
            q8_ffn_tile_rows,
            true,
            q8_ffn_row_parallel4,
            false,
            false,
            None,
            session.stream_address,
            mixer_scratch,
            "attention_output",
            "q4_row_set_body.q8_mixer",
        )?);
    } else {
        projection_launches = projection_launches.saturating_add(q4_prompt_projection(
            session.functions,
            mixer_payload_device_address,
            buffers.core_device_address,
            buffers.mixer_after_device_address,
            rows,
            session.hidden,
            Q4_PROMPT_CORE_VALUES_PER_ROW as usize,
            threads,
            session.stream_address,
            source_lease_identity,
            Some(block_ordinal),
            "attention_output",
            "q4_prompt_body.mixer",
        )?);
    }
    if exact_stage_trace_enabled() {
        trace_exact_device_rows(
            "q4_prompt_body.mixer_output",
            session.stream_address,
            buffers.mixer_after_device_address,
            rows,
            session.hidden,
            session.hidden,
        )?;
    }
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .record()
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    }
    if fused_post_norm_q8_enabled {
        let scratch = gate_scratch.ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        if exact_pb1_gate_up {
            if session.residual_rmsnorm_q8_function_handle == 0 {
                return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
            }
            let receipt =
                launch_residual_rmsnorm_q8_pair_inplace(CudaResidualRmsNormQ8PairRequest {
                    function_handle: session.residual_rmsnorm_q8_function_handle,
                    current_device_address: buffers.input_device_address,
                    residual_device_address: buffers.mixer_after_device_address,
                    scale_device_address: post_norm_device_address,
                    output_device_address: buffers.ffn_input_device_address,
                    q8_values_device_address: scratch.values_device_address,
                    q8_scales_device_address: scratch.scales_device_address,
                    q8_capacity_values: scratch.capacity_values,
                    rows,
                    cols: session.hidden,
                    residual_scale: session.residual_scale,
                    epsilon: session.epsilon,
                    stream_address: session.stream_address,
                    label: "q4_prompt_body.exact_pb1_rows4_residual_rmsnorm_q8",
                })
                .map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!(
                            "q4_prompt_exact_pb1_rows4_residual_rmsnorm_q8_failed:error={error}"
                        );
                    }
                    Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                })?;
            pointwise_launches = pointwise_launches.saturating_add(u64::from(receipt.launch_count));
            if let Some(timeline) = device_timeline.as_mut() {
                timeline
                    .record()
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            }
        } else {
            pointwise_launches = pointwise_launches.saturating_add(u64::from(
                launch_resident_f32_add_scaled(CudaResidentAddScaledRequest {
                    function_handle: session.residual_add_function_handle,
                    lhs_device_address: buffers.input_device_address,
                    rhs_device_address: buffers.mixer_after_device_address,
                    output_device_address: buffers.mixer_after_device_address,
                    total: rows.saturating_mul(session.hidden),
                    scale: session.residual_scale,
                    stream_address: session.stream_address,
                    label: "q4_prompt_body.mixer_residual",
                })
                .map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!("q4_prompt_pointwise_failed:stage=mixer_residual:error={error}");
                    }
                    Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                })?
                .launch_count,
            ));
            if let Some(timeline) = device_timeline.as_mut() {
                timeline
                    .record()
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            }
            pointwise_launches = pointwise_launches.saturating_add(u64::from(
                launch_rms_norm_q8(CudaRmsNormQ8Request {
                    function_handle: post_norm_q8_function_handle,
                    input_device_address: buffers.mixer_after_device_address,
                    scale_device_address: post_norm_device_address,
                    output_device_address: buffers.ffn_input_device_address,
                    q8_values_device_address: scratch.values_device_address,
                    q8_scales_device_address: scratch.scales_device_address,
                    q8_capacity_values: scratch.capacity_values,
                    rows,
                    cols: session.hidden,
                    epsilon: session.epsilon,
                    stream_address: session.stream_address,
                    label: "q4_prompt_body.fused_post_attention_norm_q8",
                })
                .map_err(|error| {
                    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                        .is_some()
                    {
                        eprintln!(
                            "q4_prompt_pointwise_failed:stage=fused_post_attention_norm_q8:error={error}"
                        );
                    }
                    Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                })?
                .launch_count,
            ));
            if let Some(timeline) = device_timeline.as_mut() {
                timeline
                    .record()
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            }
        }
    } else {
        pointwise_launches = pointwise_launches.saturating_add(u64::from(
            launch_resident_f32_add_scaled(CudaResidentAddScaledRequest {
                function_handle: session.residual_add_function_handle,
                lhs_device_address: buffers.input_device_address,
                rhs_device_address: buffers.mixer_after_device_address,
                output_device_address: buffers.mixer_after_device_address,
                total: rows.saturating_mul(session.hidden),
                scale: session.residual_scale,
                stream_address: session.stream_address,
                label: "q4_prompt_body.mixer_residual",
            })
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("q4_prompt_pointwise_failed:stage=mixer_residual:error={error}");
                }
                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
            })?
            .launch_count,
        ));
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        }
        pointwise_launches = pointwise_launches.saturating_add(u64::from(
            launch_rms_norm(CudaRmsNormRequest {
                function_handle: session.rms_norm_function_handle,
                input_device_address: buffers.mixer_after_device_address,
                scale_device_address: post_norm_device_address,
                output_device_address: buffers.ffn_input_device_address,
                rows,
                cols: session.hidden,
                epsilon: session.epsilon,
                stream_address: session.stream_address,
                label: "q4_prompt_body.post_attention_norm",
            })
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("q4_prompt_pointwise_failed:stage=post_attention_norm:error={error}");
                }
                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
            })?
            .launch_count,
        ));
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        }
    }
    if exact_stage_trace_enabled() {
        trace_exact_device_rows(
            "q4_prompt_body.ffn_input_output",
            session.stream_address,
            buffers.ffn_input_device_address,
            rows,
            session.hidden,
            session.hidden,
        )?;
    }
    if q8_ffn_enabled {
        use lokai_backend_cuda::q4_gate_up_runtime::{
            launch_q4_gate_up_silu, CudaQ4GateUpExecutionRequest,
        };
        use lokai_backend_cuda::raw_quant_projection_runtime::NoopCudaQ4Q6ProjectionLaunchObserver;
        use lokai_backend_cuda::{
            plan_q4_gate_up_silu, CudaQ4GateUpSiluRequest, CudaQ4Q6ProjectionKernel,
        };

        let mut q8_functions = session
            .functions
            .with_q4_q8_tile4_function_handles(
                usize::try_from(q8_projection_tile4_function_handle)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                usize::try_from(q8_gate_up_tile4_function_handle)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
            )
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        if q8_gate_up_rows2_shared_function_handle != 0 {
            q8_functions = q8_functions
                .with_q4_gate_up_silu_q8_rows2_shared_function_handle(
                    usize::try_from(q8_gate_up_rows2_shared_function_handle)
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                )
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        }
        if q8_ffn_tile_rows == 8 {
            q8_functions = q8_functions
                .with_q4_q8_tile8_function_handles(
                    usize::try_from(q8_projection_tile8_function_handle)
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                    usize::try_from(q8_gate_up_tile8_function_handle)
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                )
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        }
        if q8_ffn_vector_gate_headers || q8_ffn_vector_down_headers {
            q8_functions = q8_functions
                .with_q4_q8_vector_tile4_function_handles(
                    usize::try_from(q8_projection_vector_tile4_function_handle)
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                    usize::try_from(q8_gate_up_vector_tile4_function_handle)
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                )
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        }
        if q8_projection_vector_tile4_residual_function_handle != 0 {
            q8_functions = q8_functions
                .with_q4_q8_vector_tile4_residual_function_handle(
                    usize::try_from(q8_projection_vector_tile4_residual_function_handle)
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                )
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        }
        let gate_scratch = gate_scratch.ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
        let gate_launches = if exact_pb1_gate_up {
            let mut gate_plan = session.gate_up_plan_q8;
            gate_plan.batch_size = rows;
            if q8_gate_up_rows2_shared_function_handle != 0 {
                gate_plan.kernel = CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8Rows2Shared;
                gate_plan.threads = 256;
                gate_plan.grid_y = 2;
            } else {
                gate_plan.grid_y = u32::try_from(rows)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
            }
            let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
            let receipt = launch_q4_gate_up_silu(
                CudaQ4GateUpExecutionRequest {
                    function_table: q8_functions,
                    plan: gate_plan,
                    gate_payload_device_address,
                    up_payload_device_address,
                    input_device_address: buffers.ffn_input_device_address,
                    output_device_address: buffers.activated_device_address,
                    stream_address: session.stream_address,
                    q8_activation: Some(gate_scratch),
                    q8_activation_ready: true,
                    role: "ffn_gate_up",
                    label: "q4_prompt_body.exact_pb1_rows4_gate_up",
                },
                &mut observer,
            )
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("q4_prompt_exact_pb1_rows4_gate_up_failed:error={error}");
                }
                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
            })?;
            u64::from(receipt.launch_count)
        } else {
            let mut gate_plan = plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
                batch_size: rows,
                rows: session.intermediate,
                cols: session.hidden,
                threads: q8_ffn_gate_threads,
                q8_activation_dp4a: true,
            })
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
            gate_plan.kernel = if q8_ffn_vector_gate_headers {
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4
            } else if q8_ffn_tile_rows == 8 {
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8
            } else {
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4
            };
            gate_plan.grid_y = u32::try_from(rows.div_ceil(q8_ffn_tile_rows))
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
            if q8_ffn_shared_tile8 {
                let rows_per_cta = if q8_ffn_gate_threads == 64 { 1 } else { 4 };
                gate_plan.grid_x = u32::try_from(session.intermediate.div_ceil(rows_per_cta))
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
            } else if q8_ffn_row_parallel4 {
                gate_plan.grid_x = u32::try_from(session.intermediate)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
                gate_plan.grid_y = 1;
            } else if q8_ffn_gate_up_role_parallel4 {
                gate_plan.grid_x = u32::try_from(session.intermediate.div_ceil(4))
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
                gate_plan.grid_y = 1;
            }
            if q8_functions.function_handle(gate_plan.kernel).is_none() {
                return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
            }
            let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
            let receipt = launch_q4_gate_up_silu(
                CudaQ4GateUpExecutionRequest {
                    function_table: q8_functions,
                    plan: gate_plan,
                    gate_payload_device_address,
                    up_payload_device_address,
                    input_device_address: buffers.ffn_input_device_address,
                    output_device_address: buffers.activated_device_address,
                    stream_address: session.stream_address,
                    q8_activation: Some(gate_scratch),
                    q8_activation_ready: fused_post_norm_q8_enabled,
                    role: "ffn_gate_up",
                    label: "q4_prompt_body.q8_gate_up",
                },
                &mut observer,
            )
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("q4_prompt_q8_gate_up_failed:error={error}");
                }
                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
            })?;
            u64::from(receipt.launch_count)
        };
        projection_launches = projection_launches.saturating_add(gate_launches);
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            timeline
                .record()
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            timeline
                .record()
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        }
        if exact_stage_trace_enabled() {
            trace_exact_device_rows(
                "q4_prompt_body.ffn_activated_output",
                session.stream_address,
                buffers.activated_device_address,
                rows,
                session.intermediate,
                session.intermediate,
            )?;
        }
        if exact_pb1_down {
            let mut down_plan = session.down_plan_q8;
            down_plan.batch_size = rows;
            down_plan.grid_y = u32::try_from(rows)
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
            let down_scratch = q4_prompt_q8_scratch(
                buffers.gate_up_device_address,
                buffers.gate_up_capacity_values,
                rows,
                session.intermediate,
            )?;
            let mut observer = NoopCudaQ4Q6ProjectionLaunchObserver::default();
            let receipt = lokai_backend_cuda::raw_quant_projection_runtime::launch_q4_q6_projection(
                lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q6ProjectionExecutionRequest {
                    function_table: session.functions,
                    plan: down_plan,
                    payload_device_address: down_payload_device_address,
                    input_device_address: buffers.activated_device_address,
                    output_device_address: buffers.output_device_address,
                    stream_address: session.stream_address,
                    alpha: 1.0,
                    beta: 0.0,
                    q8_activation: Some(down_scratch),
                    q8_activation_ready: false,
                    q4_q8_residual_fusion: Some(
                        lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ResidualFusion {
                            residual_device_address: buffers.mixer_after_device_address,
                            scale: 1.0,
                        },
                    ),
                    role: "ffn_down",
                    label: "q4_prompt_body.exact_pb1_rows4_down",
                },
                &mut observer,
            )
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("q4_prompt_exact_pb1_rows4_down_failed:error={error}");
                }
                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
            })?;
            projection_launches =
                projection_launches.saturating_add(u64::from(receipt.launch_count));
        } else {
            let down_scratch = q4_prompt_q8_scratch(
                buffers.gate_up_device_address,
                buffers.gate_up_capacity_values,
                rows,
                session.intermediate,
            )?;
            projection_launches = projection_launches.saturating_add(q4_prompt_q8_projection(
                q8_functions,
                down_payload_device_address,
                buffers.activated_device_address,
                buffers.output_device_address,
                rows,
                session.hidden,
                session.intermediate,
                q8_ffn_down_threads,
                q8_ffn_tile_rows,
                q8_ffn_vector_down_headers,
                q8_ffn_row_parallel4,
                q8_ffn_shared_tile8,
                false,
                fused_down_residual_enabled.then_some(
                    lokai_backend_cuda::raw_quant_projection_runtime::CudaQ4Q8ResidualFusion {
                        residual_device_address: buffers.mixer_after_device_address,
                        scale: 1.0,
                    },
                ),
                session.stream_address,
                down_scratch,
                "ffn_down",
                "q4_prompt_body.q8_down",
            )?);
        }
    } else {
        let up_device_address = q4_prompt_f32_address(
            buffers.gate_up_device_address,
            rows.saturating_mul(session.intermediate),
        )?;
        projection_launches = projection_launches.saturating_add(q4_prompt_projection(
            session.functions,
            gate_payload_device_address,
            buffers.ffn_input_device_address,
            buffers.gate_up_device_address,
            rows,
            session.intermediate,
            session.hidden,
            threads,
            session.stream_address,
            source_lease_identity,
            Some(block_ordinal),
            "ffn_gate",
            "q4_prompt_body.gate",
        )?);
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        }
        if exact_stage_trace_enabled() {
            trace_exact_device_rows(
                "q4_prompt_body.ffn_activated_output",
                session.stream_address,
                buffers.activated_device_address,
                rows,
                session.intermediate,
                session.intermediate,
            )?;
        }
        projection_launches = projection_launches.saturating_add(q4_prompt_projection(
            session.functions,
            up_payload_device_address,
            buffers.ffn_input_device_address,
            up_device_address,
            rows,
            session.intermediate,
            session.hidden,
            threads,
            session.stream_address,
            source_lease_identity,
            Some(block_ordinal),
            "ffn_up",
            "q4_prompt_body.up",
        )?);
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        }
        pointwise_launches = pointwise_launches.saturating_add(u64::from(
            launch_ffn_activation_multiply(CudaFfnActMulRequest {
                function_handle: session.ffn_activation_function_handle,
                gate_device_address: buffers.gate_up_device_address,
                up_device_address,
                output_device_address: buffers.activated_device_address,
                rows,
                cols: session.intermediate,
                activation: CudaFfnActivation::Silu,
                stream_address: session.stream_address,
                label: "q4_prompt_body.activation",
            })
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("q4_prompt_pointwise_failed:stage=activation:error={error}");
                }
                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
            })?
            .launch_count,
        ));
        if let Some(timeline) = device_timeline.as_mut() {
            timeline
                .record()
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        }
        projection_launches = projection_launches.saturating_add(q4_prompt_projection(
            session.functions,
            down_payload_device_address,
            buffers.activated_device_address,
            buffers.output_device_address,
            rows,
            session.hidden,
            session.intermediate,
            threads,
            session.stream_address,
            source_lease_identity,
            Some(block_ordinal),
            "ffn_down",
            "q4_prompt_body.down",
        )?);
    }
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .record()
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    }
    if !fused_down_residual_enabled {
        pointwise_launches = pointwise_launches.saturating_add(u64::from(
            launch_resident_f32_add_scaled(CudaResidentAddScaledRequest {
                function_handle: session.residual_add_function_handle,
                lhs_device_address: buffers.mixer_after_device_address,
                rhs_device_address: buffers.output_device_address,
                output_device_address: buffers.output_device_address,
                total: rows.saturating_mul(session.hidden),
                scale: 1.0,
                stream_address: session.stream_address,
                label: "q4_prompt_body.ffn_residual",
            })
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
                    eprintln!("q4_prompt_pointwise_failed:stage=ffn_residual:error={error}");
                }
                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
            })?
            .launch_count,
        ));
    }
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .record()
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    }
    if exact_stage_trace_enabled() {
        trace_exact_device_rows(
            "q4_prompt_body.block_output",
            session.stream_address,
            buffers.output_device_address,
            rows,
            session.hidden,
            session.hidden,
        )?;
    }
    Ok((projection_launches, pointwise_launches))
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct Q4PromptCustomRotary<'a> {
    cosine: &'a [f32],
    sine: &'a [f32],
}

#[cfg(target_os = "linux")]
struct Q4PromptBatchView<'a> {
    call: &'a Q4TokenBodyExecuteCallV1,
    blocks: &'a [Q4TokenBodyBlockPlanV1],
    linear_calls: &'a [Q4LinearBlockSessionExecuteV1],
    full_calls: &'a [Q4FullBlockSessionExecuteV1],
    row_start: usize,
    row_end: usize,
}

#[cfg(target_os = "linux")]
impl Q4PromptBatchView<'_> {
    fn rows(&self) -> usize {
        self.row_end.saturating_sub(self.row_start)
    }
}

#[cfg(target_os = "linux")]
fn q4_prompt_batch_fingerprint(calls: &[Q4TokenBodyExecuteCallV1], offsets: &[u64]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"lokai.qwen35.q4.prompt_batch.v1\0");
    digest.update((calls.len() as u64).to_le_bytes());
    for (ordinal, (call, rows)) in calls.iter().zip(offsets.windows(2)).enumerate() {
        digest.update((ordinal as u64).to_le_bytes());
        digest.update(call.role_plan_fingerprint_sha256);
        digest.update(call.token_plan_fingerprint_sha256);
        digest.update(call.cache_rows_before.to_le_bytes());
        digest.update(rows[0].to_le_bytes());
        digest.update(rows[1].to_le_bytes());
    }
    digest.finalize().into()
}

#[cfg(target_os = "linux")]
unsafe fn q4_prompt_batch_views<'a>(
    call: &'a Q4PromptBatchExecuteCallV1,
) -> Result<Vec<Q4PromptBatchView<'a>>, i32> {
    if !call.is_well_formed() {
        return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT);
    }
    let sequence_count = usize::try_from(call.sequence_count)
        .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?;
    let calls = unsafe {
        std::slice::from_raw_parts(
            call.sequence_calls_address as usize as *const Q4TokenBodyExecuteCallV1,
            sequence_count,
        )
    };
    let offsets = unsafe {
        std::slice::from_raw_parts(
            call.sequence_offsets_address as usize as *const u64,
            sequence_count.saturating_add(1),
        )
    };
    if offsets.first().copied() != Some(0)
        || offsets.last().copied() != Some(call.base_call.prompt_rows)
        || offsets.windows(2).any(|pair| pair[0] >= pair[1])
        || offsets
            .windows(2)
            .any(|pair| !(1..=256).contains(&(pair[1] - pair[0])))
        || call.base_call.token_body_call_address != call.sequence_calls_address
        || q4_prompt_batch_fingerprint(calls, offsets) != call.batch_fingerprint_sha256
    {
        return Err(Q4_PROMPT_BATCH_STATUS_NOT_APPLICABLE);
    }
    let mut views = Vec::with_capacity(sequence_count);
    let mut session_handles = std::collections::HashSet::new();
    for (ordinal, token_call) in calls.iter().enumerate() {
        if !token_call.is_well_formed()
            || token_call.diagnostic_flags != Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL
            || token_call.stream_address != calls[0].stream_address
            || token_call.role_plan_fingerprint_sha256 != calls[0].role_plan_fingerprint_sha256
        {
            return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT);
        }
        let (blocks, linear_calls, full_calls) = unsafe { token_body_slices(token_call) }
            .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?;
        unsafe { validate_q4_token_body(token_call, blocks, linear_calls, full_calls) }
            .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?;
        if blocks
            .iter()
            .any(|block| !session_handles.insert(block.session_handle_address))
        {
            return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT);
        }
        views.push(Q4PromptBatchView {
            call: token_call,
            blocks,
            linear_calls,
            full_calls,
            row_start: usize::try_from(offsets[ordinal])
                .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
            row_end: usize::try_from(offsets[ordinal + 1])
                .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
        });
    }
    let primary = views
        .first()
        .ok_or(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?;
    for view in views.iter().skip(1) {
        for block_ordinal in 0..Q4_TOKEN_BODY_BLOCK_COUNT as usize {
            let primary_block = &primary.blocks[block_ordinal];
            let block = &view.blocks[block_ordinal];
            if block.block_kind != primary_block.block_kind
                || block.call_index != primary_block.call_index
                || block.attention_norm_function_handle
                    != primary_block.attention_norm_function_handle
                || block.attention_norm_scale_device_address
                    != primary_block.attention_norm_scale_device_address
                || block.attention_norm_q8_function_handle()
                    != primary_block.attention_norm_q8_function_handle()
            {
                return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT);
            }
            match block.block_kind {
                Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                    let left = &primary.linear_calls[block.call_index as usize];
                    let right = &view.linear_calls[block.call_index as usize];
                    if left.attention_payload_device_addresses
                        != right.attention_payload_device_addresses
                        || left.mixer_payload_device_address != right.mixer_payload_device_address
                        || left.gate_payload_device_address != right.gate_payload_device_address
                        || left.up_payload_device_address != right.up_payload_device_address
                        || left.down_payload_device_address != right.down_payload_device_address
                    {
                        return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT);
                    }
                }
                Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                    let left = &primary.full_calls[block.call_index as usize];
                    let right = &view.full_calls[block.call_index as usize];
                    if left.attention_payload_device_addresses
                        != right.attention_payload_device_addresses
                        || left.mixer_payload_device_address != right.mixer_payload_device_address
                        || left.gate_payload_device_address != right.gate_payload_device_address
                        || left.up_payload_device_address != right.up_payload_device_address
                        || left.down_payload_device_address != right.down_payload_device_address
                    {
                        return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT);
                    }
                }
                _ => return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT),
            }
        }
    }
    Ok(views)
}

#[cfg(target_os = "linux")]
unsafe fn execute_q4_prompt_batch_linear_core(
    views: &[Q4PromptBatchView<'_>],
    block_ordinal: usize,
    qkv: u64,
    z: u64,
    alpha: u64,
    beta: u64,
    qkv_output: u64,
    output: u64,
    conv_rows_function_handle: u64,
    recurrent_rows_function_handle: u64,
) -> Result<u64, i32> {
    use lokai_backend_cuda::qwen35_linear_attention_runtime::{
        launch_linear_attention_rows, Qwen35LinearAttentionRowsRequest,
    };

    let mut launches = 0u64;
    for view in views {
        let block = &view.blocks[block_ordinal];
        let request = &view.linear_calls[block.call_index as usize];
        let session =
            unsafe { &mut *(block.session_handle_address as usize as *mut Q4LinearBlockSession) };
        if request.expected_cache_rows != view.call.cache_rows_before
            || request.state_identity_sha256 != session.state_identity_sha256
            || session.cache_rows != view.call.cache_rows_before
        {
            return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT);
        }
        let row_start = view.row_start;
        let rows = view.rows();
        let receipt = launch_linear_attention_rows(Qwen35LinearAttentionRowsRequest {
            conv_silu_qk_norm_rows_function_handle: usize::try_from(conv_rows_function_handle)
                .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
            recurrent_rows_function_handle: usize::try_from(recurrent_rows_function_handle)
                .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
            qkv_input_device_address: q4_prompt_f32_address(
                qkv,
                row_start.saturating_mul(session.qkv_size),
            )?,
            qkv_output_device_address: q4_prompt_f32_address(
                qkv_output,
                row_start.saturating_mul(session.qkv_size),
            )?,
            z_device_address: q4_prompt_f32_address(
                z,
                row_start.saturating_mul(session.num_v_heads.saturating_mul(session.head_v_dim)),
            )?,
            alpha_device_address: q4_prompt_f32_address(
                alpha,
                row_start.saturating_mul(session.num_v_heads),
            )?,
            beta_device_address: q4_prompt_f32_address(
                beta,
                row_start.saturating_mul(session.num_v_heads),
            )?,
            conv_tail_device_address: session.conv_tail_device_address,
            recurrent_state_device_address: session.recurrent_state_device_address,
            conv_device_address: session.conv_device_address,
            a_state_device_address: session.a_state_device_address,
            dt_bias_device_address: session.dt_bias_device_address,
            linear_norm_device_address: session.linear_norm_device_address,
            output_device_address: q4_prompt_f32_address(
                output,
                row_start.saturating_mul(Q4_PROMPT_CORE_VALUES_PER_ROW as usize),
            )?,
            rows,
            qkv_dim: session.qkv_size,
            num_k_heads: session.num_k_heads,
            num_v_heads: session.num_v_heads,
            head_k_dim: session.head_k_dim,
            head_v_dim: session.head_v_dim,
            conv_kernel: session.conv_kernel,
            tail_rows: session.conv_kernel.saturating_sub(1),
            direct_ssm_a: session.direct_ssm_a,
            fast_silu: session.fast_silu,
            kv_head_modulo_mapping: true,
            layer_index: Some(block_ordinal),
            parallel_state: false,
            tiled_recurrent_output: false,
            recurrent_numeric_policy: 1,
            conv_silu_numeric_policy: 0,
            epsilon: session.tail.epsilon,
            stream_address: session.tail.stream_address,
            label: "q4_prompt_batch.linear_attention_rows",
        })
        .map_err(|_| Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED)?;
        launches = launches.saturating_add(u64::from(receipt.launch_count));
    }
    Ok(launches)
}

#[cfg(target_os = "linux")]
unsafe fn execute_q4_prompt_batch_full_core(
    views: &[Q4PromptBatchView<'_>],
    block_ordinal: usize,
    q: u64,
    k: u64,
    v: u64,
    output: u64,
    append_rows4_function_handle: u64,
    attention_rows4_function_handle: u64,
    append_rows4_device_function_handle: u64,
    attention_segmented_rows4_function_handle: u64,
) -> Result<u64, i32> {
    use lokai_backend_cuda::qwen35_full_attention_runtime::{
        launch_full_attention_append, launch_full_attention_rows4_device_segmented,
        launch_full_attention_rows4_host_parity, launch_full_attention_source_order,
        Qwen35FullAttentionAppendRequest, Qwen35FullAttentionRows4Request,
        Qwen35FullAttentionSourceOrderRequest,
    };

    let mut launches = 0u64;
    for view in views {
        let block = &view.blocks[block_ordinal];
        let request = &view.full_calls[block.call_index as usize];
        let session =
            unsafe { &mut *(block.session_handle_address as usize as *mut Q4FullBlockSession) };
        if !(1..=256).contains(&view.rows())
            || request.expected_cache_rows != view.call.cache_rows_before
            || request.state_identity_sha256 != session.state_identity_sha256
            || session.cache_rows != view.call.cache_rows_before
            || view
                .call
                .cache_rows_before
                .saturating_add(view.rows() as u64)
                > session.cache_capacity_rows
        {
            return Err(Q4_PROMPT_BATCH_STATUS_NOT_APPLICABLE);
        }
        let row_start = view.row_start;
        if session.attention_threads == 256 && view.rows() == 4 {
            if append_rows4_function_handle == 0 || attention_rows4_function_handle == 0 {
                return Err(Q4_PROMPT_BATCH_STATUS_NOT_APPLICABLE);
            }
            let receipt =
                launch_full_attention_rows4_host_parity(Qwen35FullAttentionRows4Request {
                    append_kv_rows_function_handle: usize::try_from(append_rows4_function_handle)
                        .map_err(|_| {
                        Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT
                    })?,
                    attention_function_handle: usize::try_from(attention_rows4_function_handle)
                        .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
                    q_device_address: q4_prompt_f32_address(
                        q,
                        row_start.saturating_mul(session.query_size),
                    )?,
                    k_device_address: q4_prompt_f32_address(
                        k,
                        row_start.saturating_mul(session.kv_size),
                    )?,
                    v_device_address: q4_prompt_f32_address(
                        v,
                        row_start.saturating_mul(session.kv_size),
                    )?,
                    q_norm_device_address: session.q_norm_device_address,
                    k_norm_device_address: session.k_norm_device_address,
                    k_cache_device_address: session.k_cache_device_address,
                    v_cache_device_address: session.v_cache_device_address,
                    output_device_address: q4_prompt_f32_address(
                        output,
                        row_start.saturating_mul(Q4_PROMPT_CORE_VALUES_PER_ROW as usize),
                    )?,
                    cache_rows_before: usize::try_from(view.call.cache_rows_before)
                        .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
                    rows: 4,
                    heads: session.heads,
                    kv_heads: session.kv_heads,
                    attention_group_heads: 1,
                    attention_query_rows_per_block: 1,
                    head_dim: session.head_dim,
                    rope_dim: session.rope_dim,
                    rope_theta: session.rope_theta,
                    epsilon: session.tail.epsilon,
                    threads: session.attention_threads,
                    numeric_policy: q4_full_attention_numeric_policy(),
                    stream_address: session.tail.stream_address,
                    label: "q4_prompt_batch.full_attention_rows4",
                })
                .map_err(|_| Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED)?;
            launches = launches.saturating_add(u64::from(receipt.launch_count));
            continue;
        }
        if q4_prompt_batch_full_attention_rows4_requested() {
            if append_rows4_device_function_handle == 0
                || attention_segmented_rows4_function_handle == 0
            {
                return Err(Q4_PROMPT_BATCH_STATUS_NOT_APPLICABLE);
            }
            let receipt = launch_full_attention_rows4_device_segmented(
                Qwen35FullAttentionRows4Request {
                    append_kv_rows_function_handle: usize::try_from(
                        append_rows4_device_function_handle,
                    )
                    .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
                    attention_function_handle: usize::try_from(
                        attention_segmented_rows4_function_handle,
                    )
                    .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
                    q_device_address: q4_prompt_f32_address(
                        q,
                        row_start.saturating_mul(session.query_size),
                    )?,
                    k_device_address: q4_prompt_f32_address(
                        k,
                        row_start.saturating_mul(session.kv_size),
                    )?,
                    v_device_address: q4_prompt_f32_address(
                        v,
                        row_start.saturating_mul(session.kv_size),
                    )?,
                    q_norm_device_address: session.q_norm_device_address,
                    k_norm_device_address: session.k_norm_device_address,
                    k_cache_device_address: session.k_cache_device_address,
                    v_cache_device_address: session.v_cache_device_address,
                    output_device_address: q4_prompt_f32_address(
                        output,
                        row_start.saturating_mul(Q4_PROMPT_CORE_VALUES_PER_ROW as usize),
                    )?,
                    cache_rows_before: usize::try_from(view.call.cache_rows_before)
                        .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?,
                    rows: view.rows(),
                    heads: session.heads,
                    kv_heads: session.kv_heads,
                    attention_group_heads: 1,
                    attention_query_rows_per_block: 1,
                    head_dim: session.head_dim,
                    rope_dim: session.rope_dim,
                    rope_theta: session.rope_theta,
                    epsilon: session.tail.epsilon,
                    threads: session.attention_threads,
                    numeric_policy: q4_full_attention_numeric_policy(),
                    stream_address: session.tail.stream_address,
                    label: "q4_prompt_batch.full_attention_rows4_device",
                },
            )
            .map_err(|error| {
                if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                    .is_some()
                {
                    eprintln!(
                        "q4_prompt_batch_full_attention_rows4_failed:block={block_ordinal}:error={error:?}"
                    );
                }
                Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED
            })?;
            launches = launches.saturating_add(u64::from(receipt.launch_count));
            continue;
        }

        for local_row in 0..view.rows() {
            let row = row_start.saturating_add(local_row);
            let row_cache = usize::try_from(view.call.cache_rows_before)
                .map_err(|_| Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?
                .saturating_add(local_row);
            let append = launch_full_attention_append(Qwen35FullAttentionAppendRequest {
                append_kv_function_handle: session.append_kv_function_handle,
                k_device_address: q4_prompt_f32_address(k, row.saturating_mul(session.kv_size))?,
                v_device_address: q4_prompt_f32_address(v, row.saturating_mul(session.kv_size))?,
                k_norm_device_address: session.k_norm_device_address,
                k_cache_device_address: session.k_cache_device_address,
                v_cache_device_address: session.v_cache_device_address,
                cache_rows_before: row_cache,
                kv_heads: session.kv_heads,
                head_dim: session.head_dim,
                rope_dim: session.rope_dim,
                rope_theta: session.rope_theta,
                epsilon: session.tail.epsilon,
                stream_address: session.tail.stream_address,
                label: "q4_prompt_batch.full_append",
            })
            .map_err(|_| Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED)?;
            let attention =
                launch_full_attention_source_order(Qwen35FullAttentionSourceOrderRequest {
                    attention_function_handle: session.attention_function_handle,
                    q_device_address: q4_prompt_f32_address(
                        q,
                        row.saturating_mul(session.query_size),
                    )?,
                    q_norm_device_address: session.q_norm_device_address,
                    k_cache_device_address: session.k_cache_device_address,
                    v_cache_device_address: session.v_cache_device_address,
                    output_device_address: q4_prompt_f32_address(
                        output,
                        row.saturating_mul(Q4_PROMPT_CORE_VALUES_PER_ROW as usize),
                    )?,
                    cache_rows_before: row_cache,
                    heads: session.heads,
                    kv_heads: session.kv_heads,
                    head_dim: session.head_dim,
                    rope_dim: session.rope_dim,
                    rope_theta: session.rope_theta,
                    epsilon: session.tail.epsilon,
                    threads: session.attention_threads,
                    numeric_policy: q4_full_attention_numeric_policy(),
                    stream_address: session.tail.stream_address,
                    label: "q4_prompt_batch.full_attention_core",
                })
                .map_err(|_| Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED)?;
            launches = launches
                .saturating_add(u64::from(append.launch_count))
                .saturating_add(u64::from(attention.launch_count));
        }
    }
    Ok(launches)
}

#[cfg(target_os = "linux")]
unsafe fn q4_prompt_batch_expected_full_attention_launches(
    views: &[Q4PromptBatchView<'_>],
) -> Result<u64, i32> {
    use lokai_backend_cuda::qwen35_full_attention_runtime::qwen35_device_segmented_full_attention_launch_count;

    let mut launches = 0u64;
    for view in views {
        for block in view.blocks {
            if block.block_kind != Q4_TOKEN_BODY_BLOCK_KIND_FULL {
                continue;
            }
            let session =
                unsafe { &*(block.session_handle_address as usize as *const Q4FullBlockSession) };
            launches =
                launches.saturating_add(if session.attention_threads == 256 && view.rows() == 4 {
                    2
                } else if q4_prompt_batch_full_attention_rows4_requested() {
                    qwen35_device_segmented_full_attention_launch_count(view.rows())
                        .ok_or(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?
                } else {
                    2u64.saturating_mul(view.rows() as u64)
                });
        }
    }
    Ok(launches)
}

#[cfg(target_os = "linux")]
unsafe fn advance_q4_prompt_batch_sessions(
    views: &[Q4PromptBatchView<'_>],
    block_ordinal: usize,
) -> Result<(), i32> {
    for view in views {
        let block = &view.blocks[block_ordinal];
        let rows = view.rows() as u64;
        let cache_rows_after = view
            .call
            .cache_rows_before
            .checked_add(rows)
            .ok_or(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?;
        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let session = unsafe {
                    &mut *(block.session_handle_address as usize as *mut Q4LinearBlockSession)
                };
                session.cache_rows = cache_rows_after;
                session.execution_count = session.execution_count.saturating_add(rows);
                session.tail.execution_count = session.tail.execution_count.saturating_add(rows);
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let session = unsafe {
                    &mut *(block.session_handle_address as usize as *mut Q4FullBlockSession)
                };
                session.cache_rows = cache_rows_after;
                session.execution_count = session.execution_count.saturating_add(rows);
                session.tail.execution_count = session.tail.execution_count.saturating_add(rows);
            }
            _ => return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT),
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
unsafe fn execute_q4_prompt_body_inner(
    call: &Q4PromptBodyExecuteCallV1,
    custom_rotary: Option<Q4PromptCustomRotary<'_>>,
    independent_sequences: Option<&[Q4PromptBatchView<'_>]>,
    block_selection: Option<Q4PromptBlockSelection>,
) -> Result<Q4PromptBodyComponentResultV1, i32> {
    use lokai_backend_cuda::cuda_device_timeline::CudaDeviceTimeline;
    use lokai_backend_cuda::pointwise_runtime::{launch_rms_norm, CudaRmsNormRequest};
    use lokai_backend_cuda::qwen35_full_attention_runtime::{
        launch_full_attention_append, launch_full_attention_append_host_rotary,
        launch_full_attention_append_segmented_supplied_rotary,
        launch_full_attention_append_supplied_rotary, launch_full_attention_exact_source_order,
        launch_full_attention_exact_source_order_supplied_rotary,
        launch_full_attention_rows4_device_segmented, launch_full_attention_rows4_host_parity,
        launch_full_attention_rows4_supplied_rotary, launch_full_attention_source_order,
        Qwen35FullAttentionAppendRequest, Qwen35FullAttentionRows4Request,
        Qwen35FullAttentionSourceOrderRequest, Qwen35RotaryCoefficientRows4,
        Qwen35RotaryCoefficients,
    };
    use lokai_backend_cuda::qwen35_linear_attention_runtime::{
        launch_linear_attention_rows, Qwen35LinearAttentionRowsRequest,
    };
    use std::time::Instant;

    let diagnostic_block_ordinal = block_selection
        .as_ref()
        .map_or(usize::MAX, |selection| selection.ordinal);

    if !call.is_well_formed() {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    q4_prompt_diagnostic_stage(diagnostic_block_ordinal, "body_contract_complete");
    let token_call = unsafe {
        (call.token_body_call_address as usize as *const Q4TokenBodyExecuteCallV1)
            .as_ref()
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
    };
    if token_call.diagnostic_flags != Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL {
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
            eprintln!(
                "q4_prompt_execution_mode_not_applicable:actual={}:expected={}",
                token_call.diagnostic_flags, Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL
            );
        }
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    q4_prompt_diagnostic_stage(diagnostic_block_ordinal, "execution_mode_complete");
    let (blocks, linear_calls, full_calls) = unsafe { token_body_slices(token_call) }
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if let Some(selection) = block_selection {
        unsafe {
            validate_q4_prompt_selected_block(
                token_call,
                blocks,
                linear_calls,
                full_calls,
                selection,
            )
        }
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    } else {
        unsafe { validate_q4_token_body(token_call, blocks, linear_calls, full_calls) }
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    }
    q4_prompt_diagnostic_stage(
        diagnostic_block_ordinal,
        "selected_block_validation_complete",
    );
    let rows = usize::try_from(call.prompt_rows)
        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    let custom_rotary_values = rows
        .checked_mul(32)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if custom_rotary.is_some_and(|rotary| {
        rotary.cosine.len() != custom_rotary_values
            || rotary.sine.len() != custom_rotary_values
            || rotary
                .cosine
                .iter()
                .chain(rotary.sine)
                .any(|value| !value.is_finite())
    }) {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let custom_rotary_enabled = custom_rotary.is_some();
    if independent_sequences.is_some() && custom_rotary_enabled {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if independent_sequences.is_some() && block_selection.is_some() {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let primary_prompt_rows = independent_sequences
        .and_then(|sequences| sequences.first())
        .map(|sequence| sequence.rows() as u64)
        .unwrap_or(call.prompt_rows);
    let cache_rows_after = token_call
        .cache_rows_before
        .checked_add(primary_prompt_rows)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
    if cache_rows_after >= 65_536 {
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
            eprintln!("q4_prompt_cache_rows_not_applicable:{cache_rows_after}");
        }
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let buffers = unsafe {
        std::slice::from_raw_parts(
            call.block_buffers_address as usize as *const Q4PromptBlockBuffersV1,
            Q4_TOKEN_BODY_BLOCK_COUNT as usize,
        )
    };
    let mut expected_input = None;
    for buffers in buffers {
        if !buffers.is_well_formed(call.prompt_rows)
            || expected_input.is_some_and(|address| buffers.input_device_address != address)
            || buffers.input_device_address == buffers.output_device_address
        {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        expected_input = Some(buffers.output_device_address);
    }
    q4_prompt_diagnostic_stage(diagnostic_block_ordinal, "buffer_validation_complete");

    let started = Instant::now();
    let policy = unsafe {
        q4_prompt_execution_policy(
            blocks,
            call.linear_conv_rows_function_handle,
            call.linear_recurrent_rows_function_handle,
        )?
    };
    q4_prompt_diagnostic_stage(diagnostic_block_ordinal, "execution_policy_complete");
    let linear_rows_enabled = policy.linear_rows_enabled;
    let profile_requested = matches!(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_DEVICE_PROFILE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    );
    let large_batch_f32_ffn_enabled = q4_prompt_large_batch_f32_active(rows);
    let large_batch_f32_body_enabled = q4_prompt_large_batch_f32_body_active(rows);
    let q8_ffn_enabled = policy.q8_ffn_enabled && !large_batch_f32_ffn_enabled;
    let q8_attention_input_enabled =
        policy.q8_attention_input_enabled && !large_batch_f32_body_enabled;
    let q8_ffn_vector_gate_headers = q8_ffn_enabled && policy.q8_ffn_vector_gate_headers;
    let q8_ffn_vector_down_headers = q8_ffn_enabled && policy.q8_ffn_vector_down_headers;
    let q8_ffn_row_parallel4 = q8_ffn_enabled && policy.q8_ffn_row_parallel4 && rows == 4;
    let q8_ffn_gate_up_role_parallel4 =
        q8_ffn_enabled && policy.q8_ffn_gate_up_role_parallel4 && rows == 4;
    let q8_ffn_shared_tile8 = q8_ffn_enabled && policy.q8_ffn_shared_tile8;
    let grouped_attention_input_enabled =
        q8_attention_input_enabled && policy.grouped_attention_input_enabled && rows == 4;
    let fused_post_norm_q8_enabled =
        q8_ffn_enabled && rows == 4 && q4_prompt_fused_post_norm_q8_requested();
    let fused_down_residual_enabled = q8_ffn_enabled
        && rows == 4
        && q8_ffn_vector_down_headers
        && q4_prompt_fused_down_residual_requested();
    let grouped_full_attention_rows4_enabled = independent_sequences.is_none()
        && !custom_rotary_enabled
        && rows == 4
        && q4_prompt_grouped_full_attention_rows4_requested()
        && call.full_attention_append_kv_rows4_host_parity_function_handle != 0
        && call.full_attention_source_order_rows4_host_parity_function_handle != 0;
    let tiled_bf16_gemm_attention_enabled = independent_sequences.is_none()
        && !custom_rotary_enabled
        && rows >= q4_prompt_tiled_bf16_gemm_attention_min_rows()
        && q4_prompt_tiled_bf16_gemm_attention_requested()
        && call.full_attention_append_kv_rows4_device_function_handle != 0;
    let custom_full_attention_rows4_requested =
        custom_rotary_enabled && q4_prompt_multimodal_full_attention_rows4_requested();
    if custom_full_attention_rows4_requested
        && (call.full_attention_append_kv_rows4_host_parity_function_handle == 0
            || call.full_attention_source_order_rows4_host_parity_function_handle == 0)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let custom_full_attention_rows4_enabled = custom_full_attention_rows4_requested;
    let custom_full_attention_rows4_groups = if custom_full_attention_rows4_enabled {
        rows / 4
    } else {
        0
    };
    let tiled_full_attention_rows4_requested = independent_sequences.is_none()
        && !custom_rotary_enabled
        && q4_prompt_tiled_full_attention_rows4_requested();
    let tiled_full_attention_warp8_requested = independent_sequences.is_none()
        && !custom_rotary_enabled
        && q4_prompt_tiled_full_attention_warp8_requested();
    let tiled_full_attention_gqa3_requested = independent_sequences.is_none()
        && !custom_rotary_enabled
        && q4_prompt_tiled_full_attention_gqa3_requested();
    let tiled_full_attention_group_heads = parse_q4_prompt_tiled_full_attention_group_heads(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_GROUP_HEADS")
            .ok()
            .as_deref(),
        tiled_full_attention_gqa3_requested,
    )?;
    let tiled_full_attention_query_rows = parse_q4_prompt_tiled_full_attention_query_rows(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_FULL_ATTENTION_QUERY_ROWS")
            .ok()
            .as_deref(),
    )?;
    if tiled_full_attention_warp8_requested && !tiled_full_attention_rows4_requested {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if tiled_full_attention_group_heads > 1
        && (!tiled_full_attention_rows4_requested || tiled_full_attention_warp8_requested)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let tiled_full_attention_plan = q4_prompt_tiled_full_attention_groups(
        rows,
        tiled_full_attention_rows4_requested,
        call.full_attention_append_kv_rows4_device_function_handle != 0
            && call.full_attention_segmented_rows4_function_handle != 0,
    )?;
    let tiled_full_attention_warp8_enabled =
        tiled_full_attention_warp8_requested && tiled_full_attention_plan.is_some();
    let tiled_full_attention_gqa3_enabled =
        tiled_full_attention_group_heads == 3 && tiled_full_attention_plan.is_some();
    let tiled_full_attention_grouped_enabled =
        tiled_full_attention_group_heads > 1 && tiled_full_attention_plan.is_some();
    if tiled_full_attention_grouped_enabled
        && tiled_full_attention_plan.is_none_or(|(_, tile_rows)| {
            !q4_prompt_grouped_full_attention_tile_rows_admitted(tile_rows)
        })
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    let tiled_full_attention_query2_enabled = tiled_full_attention_query_rows == 2
        && tiled_full_attention_plan.is_some()
        && tiled_full_attention_group_heads == 2
        && !tiled_full_attention_warp8_enabled;
    if tiled_full_attention_query_rows == 2
        && (!tiled_full_attention_query2_enabled
            || tiled_full_attention_plan.is_none_or(|(_, tile_rows)| tile_rows != 256))
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    q4_prompt_diagnostic_stage(diagnostic_block_ordinal, "attention_plan_complete");
    if (q8_ffn_vector_gate_headers || q8_ffn_vector_down_headers) && !q8_ffn_enabled {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    if grouped_attention_input_enabled && call.q8_grouped_projection_function_handle == 0 {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    if (linear_rows_enabled || independent_sequences.is_some())
        && (call.linear_conv_rows_function_handle == 0
            || call.linear_recurrent_rows_function_handle == 0)
    {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
    }
    q4_prompt_diagnostic_stage(diagnostic_block_ordinal, "preloop_admission_complete");
    const PROMPT_PROFILE_EVENTS_PER_BLOCK: usize = 11;
    let executed_block_count = if block_selection.is_some() {
        1usize
    } else {
        Q4_TOKEN_BODY_BLOCK_COUNT as usize
    };
    let prompt_profile_event_count =
        1usize.saturating_add(executed_block_count.saturating_mul(PROMPT_PROFILE_EVENTS_PER_BLOCK));
    let mut device_timeline = if profile_requested {
        Some(
            CudaDeviceTimeline::new(token_call.stream_address, prompt_profile_event_count)
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
        )
    } else {
        None
    };
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .record()
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    }
    let mut projection_launch_count = 0u64;
    let mut attention_launch_count = 0u64;
    let mut pointwise_launch_count = 0u64;
    let mut tiled_bf16_gemm_attention_executed_blocks = 0u64;
    let mut expected_tiled_bf16_gemm_attention_launches = 0u64;
    for (block_ordinal, (block, buffers)) in blocks.iter().zip(buffers).enumerate() {
        if block_selection.is_some_and(|selection| selection.ordinal != block_ordinal) {
            continue;
        }
        q4_prompt_diagnostic_stage(block_ordinal, "begin");
        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let request = &linear_calls[block.call_index as usize];
                let session = unsafe {
                    &mut *(block.session_handle_address as usize as *mut Q4LinearBlockSession)
                };
                if request.block_ordinal as usize != block_ordinal
                    || request.expected_cache_rows != token_call.cache_rows_before
                    || request.state_identity_sha256 != session.state_identity_sha256
                    || session.block_ordinal as usize != block_ordinal
                    || session.cache_rows != token_call.cache_rows_before
                {
                    return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                pointwise_launch_count = pointwise_launch_count.saturating_add(u64::from(
                    launch_rms_norm(CudaRmsNormRequest {
                        function_handle: usize::try_from(block.attention_norm_function_handle)
                            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        input_device_address: buffers.input_device_address,
                        scale_device_address: block.attention_norm_scale_device_address,
                        output_device_address: buffers.normalized_device_address,
                        rows,
                        cols: session.tail.hidden,
                        epsilon: session.tail.epsilon,
                        stream_address: session.tail.stream_address,
                        label: "q4_prompt_body.linear_attention_norm",
                    })
                    .map_err(|error| {
                        if std::env::var_os(
                            "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                        )
                        .is_some()
                        {
                            eprintln!(
                                "q4_prompt_linear_attention_norm_failed:block={block_ordinal}:error={error}"
                            );
                        }
                        Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                    })?
                    .launch_count,
                ));
                q4_prompt_diagnostic_stage(block_ordinal, "linear_attention_norm_complete");
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let qkv = buffers.projection_device_address;
                let z = q4_prompt_f32_address(qkv, rows.saturating_mul(session.qkv_size))?;
                let alpha = q4_prompt_f32_address(
                    z,
                    rows.saturating_mul(session.num_v_heads.saturating_mul(session.head_v_dim)),
                )?;
                let beta = q4_prompt_f32_address(alpha, rows.saturating_mul(session.num_v_heads))?;
                let attention_projections = [
                    (
                        request.attention_payload_device_addresses[0],
                        qkv,
                        session.qkv_size,
                        "linear_qkv",
                        "q4_prompt_body.linear_qkv",
                    ),
                    (
                        request.attention_payload_device_addresses[1],
                        z,
                        session.num_v_heads.saturating_mul(session.head_v_dim),
                        "linear_z",
                        "q4_prompt_body.linear_z",
                    ),
                    (
                        request.attention_payload_device_addresses[2],
                        alpha,
                        session.num_v_heads,
                        "linear_alpha",
                        "q4_prompt_body.linear_alpha",
                    ),
                    (
                        request.attention_payload_device_addresses[3],
                        beta,
                        session.num_v_heads,
                        "linear_beta",
                        "q4_prompt_body.linear_beta",
                    ),
                ];
                if q8_attention_input_enabled {
                    let functions = session
                        .tail
                        .functions
                        .with_q4_q8_vector_tile4_function_handles(
                            usize::try_from(call.q8_projection_vector_tile4_function_handle)
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                            usize::try_from(call.q8_gate_up_vector_tile4_function_handle)
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        )
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?
                        .with_q4_q8_grouped_vector_header_tile4_function_handle(
                            usize::try_from(call.q8_grouped_projection_function_handle)
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        )
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
                    let scratch = q4_prompt_q8_scratch(
                        buffers.gate_up_device_address,
                        buffers.gate_up_capacity_values,
                        rows,
                        session.tail.hidden,
                    )?;
                    if grouped_attention_input_enabled {
                        projection_launch_count = projection_launch_count.saturating_add(
                            q4_prompt_grouped_q8_projection(
                                functions,
                                request.attention_payload_device_addresses,
                                buffers.normalized_device_address,
                                qkv,
                                rows,
                                [
                                    session.qkv_size as u64,
                                    session.num_v_heads.saturating_mul(session.head_v_dim) as u64,
                                    session.num_v_heads as u64,
                                    session.num_v_heads as u64,
                                ],
                                4,
                                session.tail.hidden,
                                session.tail.mixer_plan_f32.threads,
                                session.tail.stream_address,
                                scratch,
                                "linear_attention_inputs",
                                "q4_prompt_body.linear_attention_inputs_grouped",
                            )?,
                        );
                    } else {
                        for (ordinal, (payload, output, output_rows, role, label)) in
                            attention_projections.into_iter().enumerate()
                        {
                            projection_launch_count =
                                projection_launch_count.saturating_add(q4_prompt_q8_projection(
                                    functions,
                                    payload,
                                    buffers.normalized_device_address,
                                    output,
                                    rows,
                                    output_rows,
                                    session.tail.hidden,
                                    session.tail.mixer_plan_f32.threads,
                                    4,
                                    true,
                                    false,
                                    false,
                                    ordinal != 0,
                                    None,
                                    session.tail.stream_address,
                                    scratch,
                                    role,
                                    label,
                                )?);
                        }
                    }
                } else {
                    for (payload, output, output_rows, role, label) in attention_projections {
                        projection_launch_count =
                            projection_launch_count.saturating_add(q4_prompt_projection(
                                session.tail.functions,
                                payload,
                                buffers.normalized_device_address,
                                output,
                                rows,
                                output_rows,
                                session.tail.hidden,
                                session.tail.mixer_plan_f32.threads,
                                session.tail.stream_address,
                                token_call.token_plan_fingerprint_sha256,
                                Some(block_ordinal),
                                role,
                                label,
                            )?);
                    }
                }
                q4_prompt_diagnostic_stage(block_ordinal, "linear_attention_projection_complete");
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                if let Some(sequences) = independent_sequences {
                    attention_launch_count = attention_launch_count.saturating_add(unsafe {
                        execute_q4_prompt_batch_linear_core(
                            sequences,
                            block_ordinal,
                            qkv,
                            z,
                            alpha,
                            beta,
                            buffers.gate_up_device_address,
                            buffers.core_device_address,
                            call.linear_conv_rows_function_handle,
                            call.linear_recurrent_rows_function_handle,
                        )?
                    });
                } else if linear_rows_enabled {
                    let receipt = launch_linear_attention_rows(Qwen35LinearAttentionRowsRequest {
                    conv_silu_qk_norm_rows_function_handle: usize::try_from(
                        call.linear_conv_rows_function_handle,
                    )
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                    recurrent_rows_function_handle: usize::try_from(
                        call.linear_recurrent_rows_function_handle,
                    )
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                    qkv_input_device_address: qkv,
                    qkv_output_device_address: buffers.gate_up_device_address,
                    z_device_address: z,
                    alpha_device_address: alpha,
                    beta_device_address: beta,
                    conv_tail_device_address: session.conv_tail_device_address,
                    recurrent_state_device_address: session.recurrent_state_device_address,
                    conv_device_address: session.conv_device_address,
                    a_state_device_address: session.a_state_device_address,
                    dt_bias_device_address: session.dt_bias_device_address,
                    linear_norm_device_address: session.linear_norm_device_address,
                    output_device_address: buffers.core_device_address,
                    rows,
                    qkv_dim: session.qkv_size,
                    num_k_heads: session.num_k_heads,
                    num_v_heads: session.num_v_heads,
                    head_k_dim: session.head_k_dim,
                    head_v_dim: session.head_v_dim,
                    conv_kernel: session.conv_kernel,
                    tail_rows: session.conv_kernel.saturating_sub(1),
                    direct_ssm_a: session.direct_ssm_a,
                    fast_silu: session.fast_silu,
                    kv_head_modulo_mapping: true,
                    layer_index: Some(block_ordinal),
                    parallel_state: q4_prompt_linear_recurrent_parallel_state_requested(),
                    tiled_recurrent_output: q4_prompt_linear_recurrent_tiled_output_requested(),
                    recurrent_numeric_policy: 1,
                    conv_silu_numeric_policy: 0,
                    epsilon: session.tail.epsilon,
                    stream_address: session.tail.stream_address,
                    label: "q4_prompt_body.linear_attention_rows",
                    })
                    .map_err(|error| {
                        if std::env::var_os(
                            "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                        )
                        .is_some()
                        {
                            eprintln!(
                                "q4_prompt_linear_attention_rows_failed:block={block_ordinal}:error={error:?}"
                            );
                        }
                        Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                    })?;
                    attention_launch_count =
                        attention_launch_count.saturating_add(u64::from(receipt.launch_count));
                } else {
                    for row in 0..rows {
                        let receipt = lokai_backend_cuda::qwen35_linear_attention_runtime::launch_linear_attention_step(
                            lokai_backend_cuda::qwen35_linear_attention_runtime::Qwen35LinearAttentionStepRequest {
                                conv_silu_qk_norm_function_handle: session.conv_silu_qk_norm_function_handle,
                                recurrent_function_handle: session.recurrent_function_handle,
                                recurrent_finalize_function_handle: 0,
                                recurrent_launch_mode: lokai_backend_cuda::qwen35_linear_attention_runtime::Qwen35RecurrentLaunchMode::Compatibility,
                                qkv_device_address: q4_prompt_f32_address(qkv, row.saturating_mul(session.qkv_size))?,
                                z_device_address: q4_prompt_f32_address(z, row.saturating_mul(session.num_v_heads.saturating_mul(session.head_v_dim)))?,
                                alpha_device_address: q4_prompt_f32_address(alpha, row.saturating_mul(session.num_v_heads))?,
                                beta_device_address: q4_prompt_f32_address(beta, row.saturating_mul(session.num_v_heads))?,
                                conv_tail_device_address: session.conv_tail_device_address,
                                recurrent_state_device_address: session.recurrent_state_device_address,
                                conv_device_address: session.conv_device_address,
                                a_state_device_address: session.a_state_device_address,
                                dt_bias_device_address: session.dt_bias_device_address,
                                linear_norm_device_address: session.linear_norm_device_address,
                                output_device_address: q4_prompt_f32_address(buffers.core_device_address, row.saturating_mul(Q4_PROMPT_CORE_VALUES_PER_ROW as usize))?,
                                qkv_dim: session.qkv_size,
                                num_k_heads: session.num_k_heads,
                                num_v_heads: session.num_v_heads,
                                head_k_dim: session.head_k_dim,
                                head_v_dim: session.head_v_dim,
                                conv_kernel: session.conv_kernel,
                                tail_rows: session.conv_kernel.saturating_sub(1),
                                direct_ssm_a: session.direct_ssm_a,
                                fast_silu: session.fast_silu,
                                epsilon: session.tail.epsilon,
                                stream_address: session.tail.stream_address,
                                label: "q4_prompt_body.linear_attention_core",
                            },
                        )
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                        attention_launch_count =
                            attention_launch_count.saturating_add(u64::from(receipt.launch_count));
                    }
                }
                q4_prompt_diagnostic_stage(block_ordinal, "linear_attention_core_complete");
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let (tail_projection, tail_pointwise) = q4_prompt_tail(
                    &session.tail,
                    block_ordinal,
                    request.mixer_payload_device_address,
                    request.gate_payload_device_address,
                    request.up_payload_device_address,
                    request.down_payload_device_address,
                    session.post_norm_device_address,
                    usize::try_from(block.attention_norm_q8_function_handle().unwrap_or(0))
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                    buffers,
                    rows,
                    token_call.token_plan_fingerprint_sha256,
                    q8_ffn_enabled,
                    false,
                    false,
                    false,
                    false,
                    fused_post_norm_q8_enabled,
                    fused_down_residual_enabled,
                    policy.q8_ffn_gate_threads,
                    policy.q8_ffn_down_threads,
                    policy.q8_ffn_tile_rows,
                    q8_ffn_vector_gate_headers,
                    q8_ffn_vector_down_headers,
                    q8_ffn_row_parallel4,
                    q8_ffn_gate_up_role_parallel4,
                    q8_ffn_shared_tile8,
                    call.q8_projection_tile4_function_handle,
                    call.q8_gate_up_tile4_function_handle,
                    0,
                    call.q8_projection_tile8_function_handle,
                    call.q8_gate_up_tile8_function_handle,
                    call.q8_projection_vector_tile4_function_handle,
                    call.q8_gate_up_vector_tile4_function_handle,
                    call.q8_projection_vector_tile4_residual_function_handle,
                    device_timeline.as_mut(),
                )?;
                q4_prompt_diagnostic_stage(block_ordinal, "linear_tail_complete");
                projection_launch_count = projection_launch_count.saturating_add(tail_projection);
                pointwise_launch_count = pointwise_launch_count.saturating_add(tail_pointwise);
                session.cache_rows = cache_rows_after;
                session.execution_count =
                    session.execution_count.saturating_add(primary_prompt_rows);
                session.tail.execution_count = session
                    .tail
                    .execution_count
                    .saturating_add(primary_prompt_rows);
                if let Some(sequences) = independent_sequences {
                    unsafe { advance_q4_prompt_batch_sessions(&sequences[1..], block_ordinal)? };
                }
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let request = &full_calls[block.call_index as usize];
                let session = unsafe {
                    &mut *(block.session_handle_address as usize as *mut Q4FullBlockSession)
                };
                if request.block_ordinal as usize != block_ordinal
                    || request.expected_cache_rows != token_call.cache_rows_before
                    || request.state_identity_sha256 != session.state_identity_sha256
                    || session.block_ordinal as usize != block_ordinal
                    || session.cache_rows != token_call.cache_rows_before
                    || cache_rows_after > session.cache_capacity_rows
                {
                    return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                pointwise_launch_count = pointwise_launch_count.saturating_add(u64::from(
                    launch_rms_norm(CudaRmsNormRequest {
                        function_handle: usize::try_from(block.attention_norm_function_handle)
                            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        input_device_address: buffers.input_device_address,
                        scale_device_address: block.attention_norm_scale_device_address,
                        output_device_address: buffers.normalized_device_address,
                        rows,
                        cols: session.tail.hidden,
                        epsilon: session.tail.epsilon,
                        stream_address: session.tail.stream_address,
                        label: "q4_prompt_body.full_attention_norm",
                    })
                    .map_err(|error| {
                        if std::env::var_os(
                            "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                        )
                        .is_some()
                        {
                            eprintln!(
                                "q4_prompt_full_attention_norm_failed:block={block_ordinal}:error={error}"
                            );
                        }
                        Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                    })?
                    .launch_count,
                ));
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let q = buffers.projection_device_address;
                let k = q4_prompt_f32_address(q, rows.saturating_mul(session.query_size))?;
                let v = q4_prompt_f32_address(k, rows.saturating_mul(session.kv_size))?;
                let attention_projections = [
                    (
                        request.attention_payload_device_addresses[0],
                        q,
                        session.query_size,
                        "full_q",
                        "q4_prompt_body.full_q",
                    ),
                    (
                        request.attention_payload_device_addresses[1],
                        k,
                        session.kv_size,
                        "full_k",
                        "q4_prompt_body.full_k",
                    ),
                    (
                        request.attention_payload_device_addresses[2],
                        v,
                        session.kv_size,
                        "full_v",
                        "q4_prompt_body.full_v",
                    ),
                ];
                if q8_attention_input_enabled {
                    let functions = session
                        .tail
                        .functions
                        .with_q4_q8_vector_tile4_function_handles(
                            usize::try_from(call.q8_projection_vector_tile4_function_handle)
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                            usize::try_from(call.q8_gate_up_vector_tile4_function_handle)
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        )
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?
                        .with_q4_q8_grouped_vector_header_tile4_function_handle(
                            usize::try_from(call.q8_grouped_projection_function_handle)
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        )
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)?;
                    let scratch = q4_prompt_q8_scratch(
                        buffers.gate_up_device_address,
                        buffers.gate_up_capacity_values,
                        rows,
                        session.tail.hidden,
                    )?;
                    if grouped_attention_input_enabled {
                        projection_launch_count = projection_launch_count.saturating_add(
                            q4_prompt_grouped_q8_projection(
                                functions,
                                [
                                    request.attention_payload_device_addresses[0],
                                    request.attention_payload_device_addresses[1],
                                    request.attention_payload_device_addresses[2],
                                    0,
                                ],
                                buffers.normalized_device_address,
                                q,
                                rows,
                                [
                                    session.query_size as u64,
                                    session.kv_size as u64,
                                    session.kv_size as u64,
                                    0,
                                ],
                                3,
                                session.tail.hidden,
                                session.tail.mixer_plan_f32.threads,
                                session.tail.stream_address,
                                scratch,
                                "full_attention_inputs",
                                "q4_prompt_body.full_attention_inputs_grouped",
                            )?,
                        );
                    } else {
                        for (ordinal, (payload, output, output_rows, role, label)) in
                            attention_projections.into_iter().enumerate()
                        {
                            projection_launch_count =
                                projection_launch_count.saturating_add(q4_prompt_q8_projection(
                                    functions,
                                    payload,
                                    buffers.normalized_device_address,
                                    output,
                                    rows,
                                    output_rows,
                                    session.tail.hidden,
                                    session.tail.mixer_plan_f32.threads,
                                    4,
                                    true,
                                    false,
                                    false,
                                    ordinal != 0,
                                    None,
                                    session.tail.stream_address,
                                    scratch,
                                    role,
                                    label,
                                )?);
                        }
                    }
                } else {
                    for (payload, output, output_rows, role, label) in attention_projections {
                        projection_launch_count =
                            projection_launch_count.saturating_add(q4_prompt_projection(
                                session.tail.functions,
                                payload,
                                buffers.normalized_device_address,
                                output,
                                rows,
                                output_rows,
                                session.tail.hidden,
                                session.tail.mixer_plan_f32.threads,
                                session.tail.stream_address,
                                token_call.token_plan_fingerprint_sha256,
                                Some(block_ordinal),
                                role,
                                label,
                            )?);
                    }
                }
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let tiled_bf16_gemm_attention_launches = if tiled_bf16_gemm_attention_enabled {
                    match q4_prompt_tiled_bf16_gemm_attention(
                        session.kv_dtype,
                        call.full_attention_append_kv_rows4_device_function_handle,
                        q,
                        k,
                        v,
                        session.q_norm_device_address,
                        session.k_norm_device_address,
                        session.k_cache_device_address,
                        session.v_cache_device_address,
                        buffers.core_device_address,
                        usize::try_from(token_call.cache_rows_before)
                            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                        rows,
                        session.heads,
                        session.kv_heads,
                        session.head_dim,
                        session.rope_dim,
                        session.rope_theta,
                        session.tail.epsilon,
                        session.tail.stream_address,
                    ) {
                        Ok(launches) => Some(launches),
                        Err(status) => {
                            if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS")
                                .is_some()
                                || std::env::var_os(
                                    "LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_BF16_GEMM_ATTENTION_RECEIPT",
                                )
                                .is_some()
                            {
                                eprintln!(
                                    "q4_prompt_tiled_bf16_attention_rollback:block={block_ordinal}:status={status}"
                                );
                            }
                            None
                        }
                    }
                } else {
                    None
                };
                if let Some(sequences) = independent_sequences {
                    attention_launch_count = attention_launch_count.saturating_add(unsafe {
                        execute_q4_prompt_batch_full_core(
                            sequences,
                            block_ordinal,
                            q,
                            k,
                            v,
                            buffers.core_device_address,
                            call.full_attention_append_kv_rows4_host_parity_function_handle,
                            call.full_attention_source_order_rows4_host_parity_function_handle,
                            call.full_attention_append_kv_rows4_device_function_handle,
                            call.full_attention_segmented_rows4_function_handle,
                        )?
                    });
                } else if let Some(launches) = tiled_bf16_gemm_attention_launches {
                    attention_launch_count = attention_launch_count.saturating_add(launches);
                    tiled_bf16_gemm_attention_executed_blocks =
                        tiled_bf16_gemm_attention_executed_blocks.saturating_add(1);
                    expected_tiled_bf16_gemm_attention_launches =
                        expected_tiled_bf16_gemm_attention_launches.saturating_add(
                            q4_prompt_tiled_bf16_gemm_attention_launch_count(
                                session.kv_heads,
                                q4_prompt_direct_primary_bf16_kv_requested(session.kv_dtype),
                            )?,
                        );
                } else if grouped_full_attention_rows4_enabled {
                    if session.attention_threads != 256 {
                        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE);
                    }
                    let receipt = launch_full_attention_rows4_host_parity(
                        Qwen35FullAttentionRows4Request {
                            append_kv_rows_function_handle: usize::try_from(
                                call.full_attention_append_kv_rows4_host_parity_function_handle,
                            )
                            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                            attention_function_handle: usize::try_from(
                                call.full_attention_source_order_rows4_host_parity_function_handle,
                            )
                            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                            q_device_address: q,
                            k_device_address: k,
                            v_device_address: v,
                            q_norm_device_address: session.q_norm_device_address,
                            k_norm_device_address: session.k_norm_device_address,
                            k_cache_device_address: session.k_cache_device_address,
                            v_cache_device_address: session.v_cache_device_address,
                            output_device_address: buffers.core_device_address,
                            cache_rows_before: usize::try_from(token_call.cache_rows_before)
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                            rows,
                            heads: session.heads,
                            kv_heads: session.kv_heads,
                            attention_group_heads: 1,
                            attention_query_rows_per_block: 1,
                            head_dim: session.head_dim,
                            rope_dim: session.rope_dim,
                            rope_theta: session.rope_theta,
                            epsilon: session.tail.epsilon,
                            threads: session.attention_threads,
                            numeric_policy: q4_full_attention_numeric_policy(),
                            stream_address: session.tail.stream_address,
                            label: "q4_prompt_body.full_attention_rows4",
                        },
                    )
                    .map_err(|error| {
                        if std::env::var_os(
                            "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                        )
                        .is_some()
                        {
                            eprintln!(
                                "q4_prompt_full_attention_rows4_failed:block={block_ordinal}:error={error:?}"
                            );
                        }
                        Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                    })?;
                    attention_launch_count =
                        attention_launch_count.saturating_add(u64::from(receipt.launch_count));
                } else {
                    let scalar_row_start = if custom_full_attention_rows4_enabled {
                        for group_ordinal in 0..custom_full_attention_rows4_groups {
                            let row_offset = group_ordinal.saturating_mul(4);
                            let rotary_start = row_offset.saturating_mul(32);
                            let rotary_end = rotary_start.saturating_add(4 * 32);
                            let rotary = custom_rotary
                                .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
                            let supplied_rotary = Qwen35RotaryCoefficientRows4::bind(
                                &rotary.cosine[rotary_start..rotary_end],
                                &rotary.sine[rotary_start..rotary_end],
                            )
                            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
                            let receipt = launch_full_attention_rows4_supplied_rotary(
                                Qwen35FullAttentionRows4Request {
                                    append_kv_rows_function_handle: usize::try_from(
                                        call.full_attention_append_kv_rows4_host_parity_function_handle,
                                    )
                                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                                    attention_function_handle: usize::try_from(
                                        call.full_attention_source_order_rows4_host_parity_function_handle,
                                    )
                                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                                    q_device_address: q4_prompt_f32_address(
                                        q,
                                        row_offset.saturating_mul(session.query_size),
                                    )?,
                                    k_device_address: q4_prompt_f32_address(
                                        k,
                                        row_offset.saturating_mul(session.kv_size),
                                    )?,
                                    v_device_address: q4_prompt_f32_address(
                                        v,
                                        row_offset.saturating_mul(session.kv_size),
                                    )?,
                                    q_norm_device_address: session.q_norm_device_address,
                                    k_norm_device_address: session.k_norm_device_address,
                                    k_cache_device_address: session.k_cache_device_address,
                                    v_cache_device_address: session.v_cache_device_address,
                                    output_device_address: q4_prompt_f32_address(
                                        buffers.core_device_address,
                                        row_offset.saturating_mul(
                                            Q4_PROMPT_CORE_VALUES_PER_ROW as usize,
                                        ),
                                    )?,
                                    cache_rows_before: usize::try_from(
                                        token_call.cache_rows_before,
                                    )
                                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                                    .saturating_add(row_offset),
                                    rows: 4,
                                    heads: session.heads,
                                    kv_heads: session.kv_heads,
                                    attention_group_heads: 1,
                                    attention_query_rows_per_block: 1,
                                    head_dim: session.head_dim,
                                    rope_dim: session.rope_dim,
                                    rope_theta: session.rope_theta,
                                    epsilon: session.tail.epsilon,
                                    threads: 256,
                                    numeric_policy: q4_full_attention_numeric_policy(),
                                    stream_address: session.tail.stream_address,
                                    label: "q4_prompt_body.full_attention_multimodal_rows4",
                                },
                                supplied_rotary,
                            )
                            .map_err(|error| {
                                if std::env::var_os(
                                    "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                                )
                                .is_some()
                                {
                                    eprintln!(
                                        "q4_prompt_multimodal_full_attention_rows4_failed:block={block_ordinal}:group={group_ordinal}:error={error:?}"
                                    );
                                }
                                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                            })?;
                            attention_launch_count = attention_launch_count
                                .saturating_add(u64::from(receipt.launch_count));
                        }
                        custom_full_attention_rows4_groups.saturating_mul(4)
                    } else if let Some((group_count, tile_rows)) = tiled_full_attention_plan {
                        for group_ordinal in 0..group_count {
                            let row_offset = group_ordinal.saturating_mul(tile_rows);
                            let receipt = launch_full_attention_rows4_device_segmented(
                                Qwen35FullAttentionRows4Request {
                                    append_kv_rows_function_handle: usize::try_from(
                                        call.full_attention_append_kv_rows4_device_function_handle,
                                    )
                                    .map_err(|_| {
                                        Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT
                                    })?,
                                    attention_function_handle: usize::try_from(
                                        call.full_attention_segmented_rows4_function_handle,
                                    )
                                    .map_err(|_| {
                                        Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT
                                    })?,
                                    q_device_address: q4_prompt_f32_address(
                                        q,
                                        row_offset.saturating_mul(session.query_size),
                                    )?,
                                    k_device_address: q4_prompt_f32_address(
                                        k,
                                        row_offset.saturating_mul(session.kv_size),
                                    )?,
                                    v_device_address: q4_prompt_f32_address(
                                        v,
                                        row_offset.saturating_mul(session.kv_size),
                                    )?,
                                    q_norm_device_address: session.q_norm_device_address,
                                    k_norm_device_address: session.k_norm_device_address,
                                    k_cache_device_address: session.k_cache_device_address,
                                    v_cache_device_address: session.v_cache_device_address,
                                    output_device_address: q4_prompt_f32_address(
                                        buffers.core_device_address,
                                        row_offset.saturating_mul(
                                            Q4_PROMPT_CORE_VALUES_PER_ROW as usize,
                                        ),
                                    )?,
                                    cache_rows_before: usize::try_from(
                                        token_call.cache_rows_before,
                                    )
                                    .map_err(|_| {
                                        Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT
                                    })?
                                    .saturating_add(row_offset),
                                    rows: tile_rows,
                                    heads: session.heads,
                                    kv_heads: session.kv_heads,
                                    attention_group_heads: if tiled_full_attention_grouped_enabled {
                                        tiled_full_attention_group_heads
                                    } else {
                                        1
                                    },
                                    attention_query_rows_per_block: if tiled_full_attention_query2_enabled {
                                        2
                                    } else {
                                        1
                                    },
                                    head_dim: session.head_dim,
                                    rope_dim: session.rope_dim,
                                    rope_theta: session.rope_theta,
                                    epsilon: session.tail.epsilon,
                                    threads: if tiled_full_attention_warp8_enabled
                                        || tiled_full_attention_grouped_enabled
                                    {
                                        256
                                    } else {
                                        session.attention_threads
                                    },
                                    numeric_policy: q4_full_attention_numeric_policy(),
                                    stream_address: session.tail.stream_address,
                                    label: "q4_prompt_body.full_attention_tiled_rows4_device",
                                },
                            )
                            .map_err(|error| {
                                if std::env::var_os(
                                    "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                                )
                                .is_some()
                                {
                                    eprintln!(
                                        "q4_prompt_full_attention_tiled_rows4_failed:block={block_ordinal}:group={group_ordinal}:error={error:?}"
                                    );
                                }
                                Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                            })?;
                            attention_launch_count = attention_launch_count
                                .saturating_add(u64::from(receipt.launch_count));
                        }
                        group_count.saturating_mul(tile_rows)
                    } else {
                        0
                    };
                    let tiled_tail_rows = if tiled_full_attention_plan.is_some() {
                        rows.saturating_sub(scalar_row_start)
                    } else {
                        0
                    };
                    if tiled_tail_rows > 0 {
                        let receipt = launch_full_attention_rows4_device_segmented(
                            Qwen35FullAttentionRows4Request {
                                append_kv_rows_function_handle: usize::try_from(
                                    call.full_attention_append_kv_rows4_device_function_handle,
                                )
                                .map_err(|_| {
                                    Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT
                                })?,
                                attention_function_handle: usize::try_from(
                                    call.full_attention_segmented_rows4_function_handle,
                                )
                                .map_err(|_| {
                                    Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT
                                })?,
                                q_device_address: q4_prompt_f32_address(
                                    q,
                                    scalar_row_start.saturating_mul(session.query_size),
                                )?,
                                k_device_address: q4_prompt_f32_address(
                                    k,
                                    scalar_row_start.saturating_mul(session.kv_size),
                                )?,
                                v_device_address: q4_prompt_f32_address(
                                    v,
                                    scalar_row_start.saturating_mul(session.kv_size),
                                )?,
                                q_norm_device_address: session.q_norm_device_address,
                                k_norm_device_address: session.k_norm_device_address,
                                k_cache_device_address: session.k_cache_device_address,
                                v_cache_device_address: session.v_cache_device_address,
                                output_device_address: q4_prompt_f32_address(
                                    buffers.core_device_address,
                                    scalar_row_start.saturating_mul(
                                        Q4_PROMPT_CORE_VALUES_PER_ROW as usize,
                                    ),
                                )?,
                                cache_rows_before: usize::try_from(
                                    token_call.cache_rows_before,
                                )
                                .map_err(|_| {
                                    Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT
                                })?
                                .saturating_add(scalar_row_start),
                                rows: tiled_tail_rows,
                                heads: session.heads,
                                kv_heads: session.kv_heads,
                                attention_group_heads: if tiled_full_attention_grouped_enabled {
                                    tiled_full_attention_group_heads
                                } else {
                                    1
                                },
                                attention_query_rows_per_block: if tiled_full_attention_query2_enabled {
                                    2
                                } else {
                                    1
                                },
                                head_dim: session.head_dim,
                                rope_dim: session.rope_dim,
                                rope_theta: session.rope_theta,
                                epsilon: session.tail.epsilon,
                                threads: if tiled_full_attention_warp8_enabled
                                    || tiled_full_attention_grouped_enabled
                                {
                                    256
                                } else {
                                    session.attention_threads
                                },
                                numeric_policy: q4_full_attention_numeric_policy(),
                                stream_address: session.tail.stream_address,
                                label: "q4_prompt_body.full_attention_tiled_tail_device",
                            },
                        )
                        .map_err(|error| {
                            if std::env::var_os(
                                "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                            )
                            .is_some()
                            {
                                eprintln!(
                                    "q4_prompt_full_attention_tiled_tail_failed:block={block_ordinal}:row_start={scalar_row_start}:rows={tiled_tail_rows}:error={error:?}"
                                );
                            }
                            Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                        })?;
                        attention_launch_count =
                            attention_launch_count.saturating_add(u64::from(receipt.launch_count));
                    } else {
                        for row in scalar_row_start..rows {
                            let row_cache = usize::try_from(token_call.cache_rows_before)
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                                .saturating_add(row);
                            let supplied_rotary = custom_rotary
                                .map(|rotary| {
                                    let start = row.saturating_mul(32);
                                    Qwen35RotaryCoefficients::bind(
                                        &rotary.cosine[start..start + 32],
                                        &rotary.sine[start..start + 32],
                                    )
                                })
                                .transpose()
                                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
                            let append_request = Qwen35FullAttentionAppendRequest {
                                append_kv_function_handle: session.append_kv_function_handle,
                                k_device_address: q4_prompt_f32_address(
                                    k,
                                    row.saturating_mul(session.kv_size),
                                )?,
                                v_device_address: q4_prompt_f32_address(
                                    v,
                                    row.saturating_mul(session.kv_size),
                                )?,
                                k_norm_device_address: session.k_norm_device_address,
                                k_cache_device_address: session.k_cache_device_address,
                                v_cache_device_address: session.v_cache_device_address,
                                cache_rows_before: row_cache,
                                kv_heads: session.kv_heads,
                                head_dim: session.head_dim,
                                rope_dim: session.rope_dim,
                                rope_theta: session.rope_theta,
                                epsilon: session.tail.epsilon,
                                stream_address: session.tail.stream_address,
                                label: "q4_prompt_body.full_append",
                            };
                            let append = if let Some(rotary) = supplied_rotary {
                                if session.attention_threads == 768 {
                                    launch_full_attention_append_segmented_supplied_rotary(
                                        append_request,
                                        rotary,
                                    )
                                } else {
                                    launch_full_attention_append_supplied_rotary(
                                        append_request,
                                        rotary,
                                    )
                                }
                            } else if session.attention_threads == 256 {
                                launch_full_attention_append_host_rotary(append_request)
                            } else {
                                launch_full_attention_append(append_request)
                            }
                            .map_err(|error| {
                            if std::env::var_os(
                                "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                            )
                            .is_some()
                            {
                                eprintln!(
                                    "q4_prompt_full_append_failed:block={block_ordinal}:row={row}:error={error:?}"
                                );
                            }
                            Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                        })?;
                            let attention_request = Qwen35FullAttentionSourceOrderRequest {
                                attention_function_handle: session.attention_function_handle,
                                q_device_address: q4_prompt_f32_address(
                                    q,
                                    row.saturating_mul(session.query_size),
                                )?,
                                q_norm_device_address: session.q_norm_device_address,
                                k_cache_device_address: session.k_cache_device_address,
                                v_cache_device_address: session.v_cache_device_address,
                                output_device_address: q4_prompt_f32_address(
                                    buffers.core_device_address,
                                    row.saturating_mul(Q4_PROMPT_CORE_VALUES_PER_ROW as usize),
                                )?,
                                cache_rows_before: row_cache,
                                heads: session.heads,
                                kv_heads: session.kv_heads,
                                head_dim: session.head_dim,
                                rope_dim: session.rope_dim,
                                rope_theta: session.rope_theta,
                                epsilon: session.tail.epsilon,
                                threads: session.attention_threads,
                                numeric_policy: q4_full_attention_numeric_policy(),
                                stream_address: session.tail.stream_address,
                                label: "q4_prompt_body.full_attention_core",
                            };
                            let attention = if let Some(rotary) = supplied_rotary {
                                launch_full_attention_exact_source_order_supplied_rotary(
                                    attention_request,
                                    rotary,
                                )
                            } else if session.attention_threads == 256 {
                                launch_full_attention_exact_source_order(attention_request)
                            } else {
                                launch_full_attention_source_order(attention_request)
                            }
                            .map_err(|error| {
                            if std::env::var_os(
                                "LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS",
                            )
                            .is_some()
                            {
                                eprintln!(
                                    "q4_prompt_full_attention_core_failed:block={block_ordinal}:row={row}:error={error:?}"
                                );
                            }
                            Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
                        })?;
                            attention_launch_count = attention_launch_count
                                .saturating_add(u64::from(append.launch_count))
                                .saturating_add(u64::from(attention.launch_count));
                        }
                    }
                }
                if let Some(timeline) = device_timeline.as_mut() {
                    timeline
                        .record()
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
                }
                let (tail_projection, tail_pointwise) = q4_prompt_tail(
                    &session.tail,
                    block_ordinal,
                    request.mixer_payload_device_address,
                    request.gate_payload_device_address,
                    request.up_payload_device_address,
                    request.down_payload_device_address,
                    session.post_norm_device_address,
                    usize::try_from(block.attention_norm_q8_function_handle().unwrap_or(0))
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                    buffers,
                    rows,
                    token_call.token_plan_fingerprint_sha256,
                    q8_ffn_enabled,
                    false,
                    false,
                    false,
                    false,
                    fused_post_norm_q8_enabled,
                    fused_down_residual_enabled,
                    policy.q8_ffn_gate_threads,
                    policy.q8_ffn_down_threads,
                    policy.q8_ffn_tile_rows,
                    q8_ffn_vector_gate_headers,
                    q8_ffn_vector_down_headers,
                    q8_ffn_row_parallel4,
                    q8_ffn_gate_up_role_parallel4,
                    q8_ffn_shared_tile8,
                    call.q8_projection_tile4_function_handle,
                    call.q8_gate_up_tile4_function_handle,
                    0,
                    call.q8_projection_tile8_function_handle,
                    call.q8_gate_up_tile8_function_handle,
                    call.q8_projection_vector_tile4_function_handle,
                    call.q8_gate_up_vector_tile4_function_handle,
                    call.q8_projection_vector_tile4_residual_function_handle,
                    device_timeline.as_mut(),
                )?;
                projection_launch_count = projection_launch_count.saturating_add(tail_projection);
                pointwise_launch_count = pointwise_launch_count.saturating_add(tail_pointwise);
                session.cache_rows = cache_rows_after;
                session.execution_count =
                    session.execution_count.saturating_add(primary_prompt_rows);
                session.tail.execution_count = session
                    .tail
                    .execution_count
                    .saturating_add(primary_prompt_rows);
                if let Some(sequences) = independent_sequences {
                    unsafe { advance_q4_prompt_batch_sessions(&sequences[1..], block_ordinal)? };
                }
            }
            _ => return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
        }
    }
    let executed_linear_blocks = block_selection
        .map_or(Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT, |value| {
            u64::from(value.expected_kind == Q4_TOKEN_BODY_BLOCK_KIND_LINEAR)
        });
    let executed_full_blocks = block_selection.map_or(Q4_TOKEN_BODY_FULL_BLOCK_COUNT, |value| {
        u64::from(value.expected_kind == Q4_TOKEN_BODY_BLOCK_KIND_FULL)
    });
    let executed_blocks = executed_linear_blocks.saturating_add(executed_full_blocks);
    let expected_projection_launches_without_dequant = executed_linear_blocks
        .saturating_mul(8)
        .saturating_add(executed_full_blocks.saturating_mul(7))
        .saturating_add(u64::from(q8_ffn_enabled) * executed_blocks)
        .saturating_add(u64::from(q8_attention_input_enabled) * executed_blocks)
        .saturating_sub(u64::from(fused_post_norm_q8_enabled) * executed_blocks)
        .saturating_sub(if grouped_attention_input_enabled {
            3 * executed_linear_blocks + 2 * executed_full_blocks
        } else {
            0
        });
    let expected_projection_dequant_launches =
        (u64::from(large_batch_f32_ffn_enabled) * 3 * executed_blocks).saturating_add(
            u64::from(large_batch_f32_body_enabled)
                * (5 * executed_linear_blocks + 4 * executed_full_blocks),
        );
    let expected_projection_bf16_input_converts = if large_batch_f32_ffn_enabled {
        executed_blocks.saturating_mul(q4_prompt_large_batch_bf16_role_count(&[
            "ffn_gate", "ffn_up", "ffn_down",
        ]))
    } else {
        0
    }
    .saturating_add(if large_batch_f32_body_enabled {
        executed_linear_blocks
            .saturating_mul(q4_prompt_large_batch_bf16_role_count(&[
                "linear_qkv",
                "linear_z",
                "linear_alpha",
                "linear_beta",
                "attention_output",
            ]))
            .saturating_add(executed_full_blocks.saturating_mul(
                q4_prompt_large_batch_bf16_role_count(&[
                    "full_q",
                    "full_k",
                    "full_v",
                    "attention_output",
                ]),
            ))
    } else {
        0
    });
    let expected_projection_launches_without_dequant = expected_projection_launches_without_dequant
        .saturating_add(expected_projection_bf16_input_converts);
    let expected_projection_launches = expected_projection_launches_without_dequant
        .saturating_add(expected_projection_dequant_launches);
    let expanded_source_cache_requested = q4_prompt_expanded_source_cache_requested();
    let projection_launch_count_valid =
        if expanded_source_cache_requested && expected_projection_dequant_launches > 0 {
            (expected_projection_launches_without_dequant..=expected_projection_launches)
                .contains(&projection_launch_count)
        } else {
            projection_launch_count == expected_projection_launches
        };
    let independent_sequence_count = independent_sequences
        .map(|sequences| sequences.len() as u64)
        .unwrap_or(0);
    let expected_linear_attention_launches = if independent_sequences.is_some() {
        independent_sequence_count.saturating_mul(2 * executed_linear_blocks)
    } else if linear_rows_enabled {
        blocks.iter().enumerate()
            .filter(|(ordinal, block)| block.block_kind == Q4_TOKEN_BODY_BLOCK_KIND_LINEAR
                && block_selection.is_none_or(|selection| selection.ordinal == *ordinal))
            .map(|(ordinal, _)| u64::from(
                lokai_backend_cuda::qwen35_linear_attention_runtime::linear_prompt_rows_expected_launch_count(
                    rows, q4_prompt_linear_recurrent_tiled_output_requested(), Some(ordinal)
                )
            ))
            .sum()
    } else {
        call.prompt_rows.saturating_mul(2 * executed_linear_blocks)
    };
    let fallback_full_attention_blocks = executed_full_blocks
        .checked_sub(tiled_bf16_gemm_attention_executed_blocks)
        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
    let expected_legacy_full_attention_launches = if independent_sequences.is_some() {
        unsafe {
            q4_prompt_batch_expected_full_attention_launches(
                independent_sequences.ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
            )?
        }
    } else if grouped_full_attention_rows4_enabled {
        2 * fallback_full_attention_blocks
    } else if custom_full_attention_rows4_enabled {
        2u64.saturating_mul(
            u64::try_from(custom_full_attention_rows4_groups)
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                .saturating_add(
                    u64::try_from(rows % 4)
                        .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?,
                ),
        )
        .saturating_mul(fallback_full_attention_blocks)
    } else if let Some((_, tile_rows)) = tiled_full_attention_plan {
        q4_prompt_tiled_full_attention_launch_count(rows, tile_rows)?
            .saturating_mul(fallback_full_attention_blocks)
    } else {
        call.prompt_rows
            .saturating_mul(2 * fallback_full_attention_blocks)
    };
    let expected_full_attention_launches = expected_legacy_full_attention_launches
        .saturating_add(expected_tiled_bf16_gemm_attention_launches);
    let expected_attention_launches =
        expected_linear_attention_launches.saturating_add(expected_full_attention_launches);
    let expected_pointwise_per_block =
        (if q8_ffn_enabled { 4 } else { 5 }) - u64::from(fused_down_residual_enabled);
    let expected_pointwise_launches = executed_blocks.saturating_mul(expected_pointwise_per_block);
    if !projection_launch_count_valid
        || attention_launch_count != expected_attention_launches
        || pointwise_launch_count != expected_pointwise_launches
    {
        if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
            eprintln!(
                "q4_prompt_launch_count_mismatch:projection={projection_launch_count}/{expected_projection_launches_without_dequant}..={expected_projection_launches}:expanded_source_cache_requested={expanded_source_cache_requested}:attention={attention_launch_count}/{expected_attention_launches}:pointwise={pointwise_launch_count}/{expected_pointwise_launches}"
            );
        }
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
    }
    let kernel_launch_count = projection_launch_count
        .saturating_add(attention_launch_count)
        .saturating_add(pointwise_launch_count);
    if let Some(timeline) = device_timeline.as_mut() {
        timeline
            .synchronize_last()
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        if timeline.recorded_count() != prompt_profile_event_count {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED);
        }
        let mut norm_ns = 0u64;
        let mut linear_projection_ns = 0u64;
        let mut linear_core_ns = 0u64;
        let mut linear_tail_ns = 0u64;
        let mut full_projection_ns = 0u64;
        let mut full_core_ns = 0u64;
        let mut full_tail_ns = 0u64;
        let mut mixer_projection_ns = 0u64;
        let mut mixer_residual_ns = 0u64;
        let mut post_attention_norm_ns = 0u64;
        let mut ffn_gate_ns = 0u64;
        let mut ffn_up_ns = 0u64;
        let mut ffn_activation_ns = 0u64;
        let mut ffn_down_ns = 0u64;
        let mut ffn_residual_ns = 0u64;
        for (profile_ordinal, (_, block)) in blocks
            .iter()
            .enumerate()
            .filter(|(ordinal, _)| {
                block_selection.is_none_or(|selection| selection.ordinal == *ordinal)
            })
            .enumerate()
        {
            let start = profile_ordinal * PROMPT_PROFILE_EVENTS_PER_BLOCK;
            let after_norm = start + 1;
            let after_projection = start + 2;
            let after_core = start + 3;
            let after_mixer_projection = start + 4;
            let after_mixer_residual = start + 5;
            let after_post_attention_norm = start + 6;
            let after_ffn_gate = start + 7;
            let after_ffn_up = start + 8;
            let after_ffn_activation = start + 9;
            let after_ffn_down = start + 10;
            let after_ffn_residual = start + 11;
            norm_ns = norm_ns.saturating_add(
                timeline
                    .elapsed_ns(start, after_norm)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            let projection_ns = timeline
                .elapsed_ns(after_norm, after_projection)
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            let core_ns = timeline
                .elapsed_ns(after_projection, after_core)
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            let tail_ns = timeline
                .elapsed_ns(after_core, after_ffn_residual)
                .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
            mixer_projection_ns = mixer_projection_ns.saturating_add(
                timeline
                    .elapsed_ns(after_core, after_mixer_projection)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            mixer_residual_ns = mixer_residual_ns.saturating_add(
                timeline
                    .elapsed_ns(after_mixer_projection, after_mixer_residual)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            post_attention_norm_ns = post_attention_norm_ns.saturating_add(
                timeline
                    .elapsed_ns(after_mixer_residual, after_post_attention_norm)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            ffn_gate_ns = ffn_gate_ns.saturating_add(
                timeline
                    .elapsed_ns(after_post_attention_norm, after_ffn_gate)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            ffn_up_ns = ffn_up_ns.saturating_add(
                timeline
                    .elapsed_ns(after_ffn_gate, after_ffn_up)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            ffn_activation_ns = ffn_activation_ns.saturating_add(
                timeline
                    .elapsed_ns(after_ffn_up, after_ffn_activation)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            ffn_down_ns = ffn_down_ns.saturating_add(
                timeline
                    .elapsed_ns(after_ffn_activation, after_ffn_down)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            ffn_residual_ns = ffn_residual_ns.saturating_add(
                timeline
                    .elapsed_ns(after_ffn_down, after_ffn_residual)
                    .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?,
            );
            match block.block_kind {
                Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                    linear_projection_ns = linear_projection_ns.saturating_add(projection_ns);
                    linear_core_ns = linear_core_ns.saturating_add(core_ns);
                    linear_tail_ns = linear_tail_ns.saturating_add(tail_ns);
                }
                Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                    full_projection_ns = full_projection_ns.saturating_add(projection_ns);
                    full_core_ns = full_core_ns.saturating_add(core_ns);
                    full_tail_ns = full_tail_ns.saturating_add(tail_ns);
                }
                _ => return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED),
            }
        }
        let device_total_ns = timeline
            .elapsed_ns(0, timeline.recorded_count() - 1)
            .map_err(|_| Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED)?;
        eprintln!(
            concat!(
                "q4_prompt_body_device_stage_profile:",
                "{{\"schema_version\":\"lokai.q4_prompt_body_device_stage_profile.v1\"",
                ",\"prompt_rows\":{}",
                ",\"linear_rows_enabled\":{}",
                ",\"linear_recurrent_parallel_state_enabled\":{}",
                ",\"linear_recurrent_tiled_output_enabled\":{}",
                ",\"q8_ffn_enabled\":{}",
                ",\"large_batch_f32_ffn_enabled\":{}",
                ",\"large_batch_f32_body_enabled\":{}",
                ",\"large_batch_bf16_requested\":{}",
                ",\"large_batch_f32_ffn_min_rows\":{}",
                ",\"q8_ffn_gate_threads\":{}",
                ",\"q8_ffn_down_threads\":{}",
                ",\"q8_ffn_vector_gate_headers\":{}",
                ",\"q8_ffn_vector_down_headers\":{}",
                ",\"q8_ffn_row_parallel4\":{}",
                ",\"q8_ffn_gate_up_role_parallel4\":{}",
                ",\"q8_ffn_shared_tile8\":{}",
                ",\"q8_ffn_tile_rows\":{}",
                ",\"q8_attention_input_enabled\":{}",
                ",\"grouped_full_attention_rows4_enabled\":{}",
                ",\"custom_full_attention_rows4_enabled\":{}",
                ",\"custom_full_attention_rows4_groups\":{}",
                ",\"tiled_full_attention_rows4_groups\":{}",
                ",\"tiled_full_attention_tile_rows\":{}",
                ",\"tiled_full_attention_warp8_enabled\":{}",
                ",\"tiled_full_attention_gqa3_enabled\":{}",
                ",\"tiled_full_attention_group_heads\":{}",
                ",\"tiled_full_attention_query_rows\":{}",
                ",\"tiled_full_attention_threads\":{}",
                ",\"fused_post_norm_q8_enabled\":{}",
                ",\"fused_down_residual_enabled\":{}",
                ",\"event_record_count\":{}",
                ",\"device_total_ns\":{}",
                ",\"attention_norm_ns\":{}",
                ",\"linear_projection_ns\":{}",
                ",\"linear_core_ns\":{}",
                ",\"linear_tail_ns\":{}",
                ",\"full_projection_ns\":{}",
                ",\"full_core_ns\":{}",
                ",\"full_tail_ns\":{}",
                ",\"mixer_projection_ns\":{}",
                ",\"mixer_residual_ns\":{}",
                ",\"post_attention_norm_ns\":{}",
                ",\"ffn_gate_ns\":{}",
                ",\"ffn_up_ns\":{}",
                ",\"ffn_activation_ns\":{}",
                ",\"ffn_down_ns\":{}",
                ",\"ffn_residual_ns\":{}",
                ",\"device_sync_count\":1",
                ",\"diagnostic_only\":true}}"
            ),
            call.prompt_rows,
            linear_rows_enabled,
            linear_rows_enabled && q4_prompt_linear_recurrent_parallel_state_requested(),
            linear_rows_enabled && q4_prompt_linear_recurrent_tiled_output_requested(),
            q8_ffn_enabled,
            large_batch_f32_ffn_enabled,
            large_batch_f32_body_enabled,
            q4_prompt_large_batch_bf16_requested(),
            q4_prompt_large_batch_f32_min_rows(),
            if q8_ffn_enabled {
                policy.q8_ffn_gate_threads
            } else {
                0
            },
            if q8_ffn_enabled {
                policy.q8_ffn_down_threads
            } else {
                0
            },
            q8_ffn_vector_gate_headers,
            q8_ffn_vector_down_headers,
            q8_ffn_row_parallel4,
            q8_ffn_gate_up_role_parallel4,
            q8_ffn_shared_tile8,
            if q8_ffn_enabled {
                policy.q8_ffn_tile_rows
            } else {
                0
            },
            q8_attention_input_enabled,
            grouped_full_attention_rows4_enabled,
            custom_full_attention_rows4_enabled,
            custom_full_attention_rows4_groups,
            tiled_full_attention_plan.map_or(0, |(groups, _)| groups),
            tiled_full_attention_plan.map_or(0, |(_, tile_rows)| tile_rows),
            tiled_full_attention_warp8_enabled,
            tiled_full_attention_gqa3_enabled,
            if tiled_full_attention_grouped_enabled {
                tiled_full_attention_group_heads
            } else {
                1
            },
            if tiled_full_attention_plan.is_some() {
                tiled_full_attention_query_rows
            } else {
                0
            },
            if tiled_full_attention_plan.is_some() {
                if tiled_full_attention_warp8_enabled || tiled_full_attention_grouped_enabled {
                    256
                } else {
                    768
                }
            } else {
                0
            },
            fused_post_norm_q8_enabled,
            fused_down_residual_enabled,
            timeline.recorded_count(),
            device_total_ns,
            norm_ns,
            linear_projection_ns,
            linear_core_ns,
            linear_tail_ns,
            full_projection_ns,
            full_core_ns,
            full_tail_ns,
            mixer_projection_ns,
            mixer_residual_ns,
            post_attention_norm_ns,
            ffn_gate_ns,
            ffn_up_ns,
            ffn_activation_ns,
            ffn_down_ns,
            ffn_residual_ns,
        );
    }
    let operation = if block_selection.is_some() {
        Q4_PROMPT_BLOCK_PREFILL_OPERATION
    } else {
        1
    };
    let output_rows_device_address = if let Some(selection) = block_selection {
        buffers
            .get(selection.ordinal)
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
            .output_device_address
    } else {
        buffers
            .last()
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
            .output_device_address
    };
    Ok(Q4PromptBodyComponentResultV1 {
        status: Q4_PROMPT_BODY_COMPONENT_STATUS_OK,
        operation,
        prompt_rows: call.prompt_rows,
        blocks_executed: executed_blocks,
        linear_blocks_executed: executed_linear_blocks,
        full_blocks_executed: executed_full_blocks,
        cache_rows_after,
        output_rows_device_address,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        projection_launch_count,
        attention_launch_count,
        pointwise_launch_count,
        kernel_launch_count,
        host_submission_count: kernel_launch_count,
        completion_count: 1,
        component_entry_count: 1,
        ..Q4PromptBodyComponentResultV1::empty(operation)
    })
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn execute_q4_prompt_body(
    call: *const Q4PromptBodyExecuteCallV1,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32 {
    if call.is_null() || result.is_null() {
        return Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        execute_q4_prompt_body_inner(call, None, None, None)
    }))
    .unwrap_or(Err(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4PromptBodyComponentResultV1 {
        status,
        ..Q4PromptBodyComponentResultV1::empty(1)
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn execute_q4_prompt_body(
    _call: *const Q4PromptBodyExecuteCallV1,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4PromptBodyComponentResultV1 {
                status: Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                ..Q4PromptBodyComponentResultV1::empty(1)
            }
        };
    }
    Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_block_prefill_v1(
    call: *const Q4PromptBlockPrefillCallV1,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32 {
    if call.is_null() || result.is_null() {
        return Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        if !call.is_well_formed() {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        q4_prompt_diagnostic_stage(call.block_ordinal as usize, "entry_contract_complete");
        execute_q4_prompt_body_inner(
            &call.base_call,
            None,
            None,
            Some(Q4PromptBlockSelection {
                ordinal: call.block_ordinal as usize,
                expected_kind: call.expected_block_kind,
                expected_cache_rows: call.expected_cache_rows,
                token_plan_fingerprint_sha256: call.token_plan_fingerprint_sha256,
            }),
        )
    }));
    if std::env::var_os("LOKAI_ENGINE_CUDA_Q4_TOKEN_BODY_DIAGNOSTIC_ERRORS").is_some() {
        match &outcome {
            Ok(Ok(_)) => eprintln!("q4_prompt_block_entrypoint:status=ok"),
            Ok(Err(status)) => eprintln!("q4_prompt_block_entrypoint:status={status}"),
            Err(_) => eprintln!("q4_prompt_block_entrypoint:panic_caught=true"),
        }
    }
    let outcome = outcome.unwrap_or(Err(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4PromptBodyComponentResultV1 {
        status,
        ..Q4PromptBodyComponentResultV1::empty(Q4_PROMPT_BLOCK_PREFILL_OPERATION)
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(not(target_os = "linux"))]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_block_prefill_v1(
    _call: *const Q4PromptBlockPrefillCallV1,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4PromptBodyComponentResultV1 {
                status: Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                ..Q4PromptBodyComponentResultV1::empty(Q4_PROMPT_BLOCK_PREFILL_OPERATION)
            }
        };
    }
    Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
unsafe fn execute_q4_prompt_batch_inner(
    call: &Q4PromptBatchExecuteCallV1,
    sequence_results: *mut Q4PromptBatchSequenceResultV1,
) -> Result<Q4PromptBatchResultV1, i32> {
    if sequence_results.is_null() {
        return Err(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT);
    }
    let views = unsafe { q4_prompt_batch_views(call)? };
    let body = unsafe { execute_q4_prompt_body_inner(&call.base_call, None, Some(&views), None)? };
    let output_base = body.output_rows_device_address;
    for (ordinal, view) in views.iter().enumerate() {
        let prompt_rows = view.rows() as u64;
        let cache_rows_after = view
            .call
            .cache_rows_before
            .checked_add(prompt_rows)
            .ok_or(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?;
        let terminal_row = view
            .row_end
            .checked_sub(1)
            .ok_or(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?;
        let terminal_output_device_address = q4_prompt_f32_address(
            output_base,
            terminal_row.saturating_mul(Q4_PROMPT_HIDDEN_SIZE as usize),
        )?;
        unsafe {
            *sequence_results.add(ordinal) = Q4PromptBatchSequenceResultV1 {
                status: Q4_PROMPT_BATCH_STATUS_OK,
                prompt_rows,
                cache_rows_before: view.call.cache_rows_before,
                cache_rows_after,
                terminal_output_device_address,
                ..Q4PromptBatchSequenceResultV1::empty(ordinal as u32)
            };
        }
    }
    Ok(Q4PromptBatchResultV1 {
        status: Q4_PROMPT_BATCH_STATUS_OK,
        sequences_executed: views.len() as u64,
        total_prompt_rows: call.base_call.prompt_rows,
        blocks_executed: body.blocks_executed,
        linear_blocks_executed: body.linear_blocks_executed,
        full_blocks_executed: body.full_blocks_executed,
        elapsed_us: body.elapsed_us,
        projection_launch_count: body.projection_launch_count,
        attention_launch_count: body.attention_launch_count,
        pointwise_launch_count: body.pointwise_launch_count,
        kernel_launch_count: body.kernel_launch_count,
        host_submission_count: body.host_submission_count,
        completion_count: body.completion_count,
        component_entry_count: body.component_entry_count,
        shared_projection_rows: call.base_call.prompt_rows,
        ..Q4PromptBatchResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_batch_execute_v1(
    call: *const Q4PromptBatchExecuteCallV1,
    sequence_results: *mut Q4PromptBatchSequenceResultV1,
    result: *mut Q4PromptBatchResultV1,
) -> i32 {
    if call.is_null() || sequence_results.is_null() || result.is_null() {
        return Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT)?;
        execute_q4_prompt_batch_inner(call, sequence_results)
    }))
    .unwrap_or(Err(Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4PromptBatchResultV1 {
        status,
        ..Q4PromptBatchResultV1::empty()
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(not(target_os = "linux"))]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_batch_execute_v1(
    _call: *const Q4PromptBatchExecuteCallV1,
    _sequence_results: *mut Q4PromptBatchSequenceResultV1,
    result: *mut Q4PromptBatchResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4PromptBatchResultV1 {
                status: Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED,
                ..Q4PromptBatchResultV1::empty()
            }
        };
    }
    Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_body_execute_v2(
    call: *const Q4PromptBodyExecuteCallV2,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32 {
    if call.is_null() || result.is_null() {
        return Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        if !call.is_well_formed()
            || call.rotary_cos_f32_host_address % std::mem::align_of::<f32>() as u64 != 0
            || call.rotary_sin_f32_host_address % std::mem::align_of::<f32>() as u64 != 0
        {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        let values = call
            .rotary_rows
            .checked_mul(call.rotary_half_dim)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        let cosine = std::slice::from_raw_parts(
            call.rotary_cos_f32_host_address as usize as *const f32,
            values,
        );
        let sine = std::slice::from_raw_parts(
            call.rotary_sin_f32_host_address as usize as *const f32,
            values,
        );
        execute_q4_prompt_body_inner(
            &call.base_call,
            Some(Q4PromptCustomRotary { cosine, sine }),
            None,
            None,
        )
    }))
    .unwrap_or(Err(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4PromptBodyComponentResultV1 {
        status,
        ..Q4PromptBodyComponentResultV1::empty(1)
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(not(target_os = "linux"))]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_body_execute_v2(
    _call: *const Q4PromptBodyExecuteCallV2,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4PromptBodyComponentResultV1 {
                status: Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                ..Q4PromptBodyComponentResultV1::empty(1)
            }
        };
    }
    Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
unsafe fn rewind_q4_prompt_body_sessions_inner(
    call: &Q4PromptBodyRewindCallV1,
) -> Result<Q4PromptBodyRewindResultV1, i32> {
    use std::collections::HashSet;
    use std::time::Instant;

    if !call.is_well_formed() {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let blocks = unsafe {
        std::slice::from_raw_parts(
            call.block_plan_address as usize as *const Q4TokenBodyBlockPlanV1,
            call.block_count as usize,
        )
    };
    let mut handles = HashSet::with_capacity(blocks.len());
    let mut linear = 0u64;
    let mut full = 0u64;
    for (ordinal, block) in blocks.iter().enumerate() {
        if !block.is_well_formed(ordinal) || !handles.insert(block.session_handle_address) {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        let header = unsafe {
            (block.session_handle_address as usize as *const Q4BlockSessionHeader)
                .as_ref()
                .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
        };
        if header.magic != Q4_BLOCK_SESSION_MAGIC
            || header.block_kind != block.block_kind
            || header.block_ordinal != block.block_ordinal
        {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let session = unsafe {
                    (block.session_handle_address as usize as *const Q4LinearBlockSession)
                        .as_ref()
                        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                };
                if session.cache_rows != call.expected_cache_rows {
                    return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                linear = linear.saturating_add(1);
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let session = unsafe {
                    (block.session_handle_address as usize as *const Q4FullBlockSession)
                        .as_ref()
                        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                };
                if session.cache_rows != call.expected_cache_rows
                    || call.target_cache_rows > session.cache_capacity_rows
                {
                    return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                full = full.saturating_add(1);
            }
            _ => return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
        }
    }
    if linear != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT || full != Q4_TOKEN_BODY_FULL_BLOCK_COUNT {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }

    let started = Instant::now();
    for block in blocks {
        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => unsafe {
                (*(block.session_handle_address as usize as *mut Q4LinearBlockSession))
                    .cache_rows = call.target_cache_rows;
            },
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => unsafe {
                let session =
                    &mut *(block.session_handle_address as usize as *mut Q4FullBlockSession);
                // A rewind invalidates the derived BF16 decode cache. Retiring
                // it here also returns its VRAM before the next wide prefill.
                if call.target_cache_rows < call.expected_cache_rows {
                    release_q4_decode_bf16_gemm_attention_session(session.k_cache_device_address);
                }
                session.cache_rows = call.target_cache_rows;
            },
            _ => unreachable!("block kinds were validated before mutation"),
        }
    }
    Ok(Q4PromptBodyRewindResultV1 {
        status: Q4_PROMPT_BODY_COMPONENT_STATUS_OK,
        blocks_rewound: blocks.len() as u64,
        linear_blocks_rewound: linear,
        full_blocks_rewound: full,
        cache_rows_before: call.expected_cache_rows,
        cache_rows_after: call.target_cache_rows,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        ..Q4PromptBodyRewindResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_body_rewind_v1(
    call: *const Q4PromptBodyRewindCallV1,
    result: *mut Q4PromptBodyRewindResultV1,
) -> i32 {
    if call.is_null() || result.is_null() {
        return Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        rewind_q4_prompt_body_sessions_inner(call)
    }))
    .unwrap_or(Err(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4PromptBodyRewindResultV1 {
        status,
        ..Q4PromptBodyRewindResultV1::empty()
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(not(target_os = "linux"))]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_body_rewind_v1(
    _call: *const Q4PromptBodyRewindCallV1,
    result: *mut Q4PromptBodyRewindResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4PromptBodyRewindResultV1 {
                status: Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                ..Q4PromptBodyRewindResultV1::empty()
            }
        };
    }
    Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
unsafe fn adopt_q4_prompt_body_session_rows_inner(
    call: &Q4PromptBodyAdoptRowsCallV1,
) -> Result<Q4PromptBodyAdoptRowsResultV1, i32> {
    use std::collections::HashSet;
    use std::time::Instant;

    if !call.is_well_formed() {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }
    let blocks = unsafe {
        std::slice::from_raw_parts(
            call.block_plan_address as usize as *const Q4TokenBodyBlockPlanV1,
            call.block_count as usize,
        )
    };
    let mut handles = HashSet::with_capacity(blocks.len());
    let mut linear = 0u64;
    let mut full = 0u64;
    for (ordinal, block) in blocks.iter().enumerate() {
        if !block.is_well_formed(ordinal) || !handles.insert(block.session_handle_address) {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        let header = unsafe {
            (block.session_handle_address as usize as *const Q4BlockSessionHeader)
                .as_ref()
                .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
        };
        if header.magic != Q4_BLOCK_SESSION_MAGIC
            || header.block_kind != block.block_kind
            || header.block_ordinal != block.block_ordinal
        {
            return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => {
                let session = unsafe {
                    (block.session_handle_address as usize as *const Q4LinearBlockSession)
                        .as_ref()
                        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                };
                if session.cache_rows != call.expected_cache_rows {
                    return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                linear = linear.saturating_add(1);
            }
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => {
                let session = unsafe {
                    (block.session_handle_address as usize as *const Q4FullBlockSession)
                        .as_ref()
                        .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?
                };
                if session.cache_rows != call.expected_cache_rows
                    || call.target_cache_rows >= session.cache_capacity_rows
                {
                    return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
                }
                full = full.saturating_add(1);
            }
            _ => return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT),
        }
    }
    if linear != Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT || full != Q4_TOKEN_BODY_FULL_BLOCK_COUNT {
        return Err(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
    }

    let started = Instant::now();
    for block in blocks {
        match block.block_kind {
            Q4_TOKEN_BODY_BLOCK_KIND_LINEAR => unsafe {
                (*(block.session_handle_address as usize as *mut Q4LinearBlockSession))
                    .cache_rows = call.target_cache_rows;
            },
            Q4_TOKEN_BODY_BLOCK_KIND_FULL => unsafe {
                (*(block.session_handle_address as usize as *mut Q4FullBlockSession)).cache_rows =
                    call.target_cache_rows;
            },
            _ => unreachable!("block kinds were validated before mutation"),
        }
    }
    Ok(Q4PromptBodyAdoptRowsResultV1 {
        status: Q4_PROMPT_BODY_COMPONENT_STATUS_OK,
        blocks_adopted: blocks.len() as u64,
        linear_blocks_adopted: linear,
        full_blocks_adopted: full,
        cache_rows_before: call.expected_cache_rows,
        cache_rows_after: call.target_cache_rows,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        ..Q4PromptBodyAdoptRowsResultV1::empty()
    })
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_body_adopt_rows_v1(
    call: *const Q4PromptBodyAdoptRowsCallV1,
    result: *mut Q4PromptBodyAdoptRowsResultV1,
) -> i32 {
    if call.is_null() || result.is_null() {
        return Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        adopt_q4_prompt_body_session_rows_inner(call)
    }))
    .unwrap_or(Err(Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4PromptBodyAdoptRowsResultV1 {
        status,
        ..Q4PromptBodyAdoptRowsResultV1::empty()
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(not(target_os = "linux"))]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_prompt_body_adopt_rows_v1(
    _call: *const Q4PromptBodyAdoptRowsCallV1,
    result: *mut Q4PromptBodyAdoptRowsResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4PromptBodyAdoptRowsResultV1 {
                status: Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                ..Q4PromptBodyAdoptRowsResultV1::empty()
            }
        };
    }
    Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn execute_q4_token_body(
    call: *const Q4TokenBodyExecuteCallV1,
    result: *mut Q4TokenBodyComponentResultV1,
) -> i32 {
    if call.is_null() || result.is_null() {
        return Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        execute_q4_token_body_inner(call, None)
    }))
    .unwrap_or(Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4TokenBodyComponentResultV1 {
        status,
        ..Q4TokenBodyComponentResultV1::empty(1)
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_token_body_execute_v2(
    call: *const Q4TokenBodyExecuteCallV2,
    result: *mut Q4TokenBodyComponentResultV1,
) -> i32 {
    if call.is_null() || result.is_null() {
        return Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let call = call
            .as_ref()
            .ok_or(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        if !call.is_well_formed() {
            return Err(Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT);
        }
        let values = usize::try_from(call.rotary_half_dim)
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        let cosine = std::slice::from_raw_parts(
            call.rotary_cos_f32_host_address as usize as *const f32,
            values,
        );
        let sine = std::slice::from_raw_parts(
            call.rotary_sin_f32_host_address as usize as *const f32,
            values,
        );
        let rotary =
            lokai_backend_cuda::qwen35_full_attention_runtime::Qwen35RotaryCoefficients::bind(
                cosine, sine,
            )
            .map_err(|_| Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)?;
        execute_q4_token_body_inner(&call.base_call, Some(rotary))
    }))
    .unwrap_or(Err(Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED));
    let value = outcome.unwrap_or_else(|status| Q4TokenBodyComponentResultV1 {
        status,
        ..Q4TokenBodyComponentResultV1::empty(1)
    });
    let status = value.status;
    unsafe { *result = value };
    status
}

#[cfg(not(target_os = "linux"))]
#[no_mangle]
pub unsafe extern "C" fn lokai_cuda_q4_token_body_execute_v2(
    _call: *const Q4TokenBodyExecuteCallV2,
    result: *mut Q4TokenBodyComponentResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4TokenBodyComponentResultV1 {
                status: Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                ..Q4TokenBodyComponentResultV1::empty(1)
            }
        };
    }
    Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
}

#[cfg(not(target_os = "linux"))]
unsafe extern "C" fn execute_q4_token_body(
    _call: *const Q4TokenBodyExecuteCallV1,
    result: *mut Q4TokenBodyComponentResultV1,
) -> i32 {
    if !result.is_null() {
        unsafe {
            *result = Q4TokenBodyComponentResultV1 {
                status: Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
                ..Q4TokenBodyComponentResultV1::empty(1)
            }
        };
    }
    Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED
}

static mut COMPONENT: Q4FfnBodyComponentV1 = Q4FfnBodyComponentV1 {
    abi_version: Q4_FFN_BODY_COMPONENT_ABI_V1,
    struct_size: size_of::<Q4FfnBodyComponentV1>() as u32,
    module_id_ptr: MODULE_ID.as_ptr(),
    module_id_len: MODULE_ID.len() as u64,
    capability_flags: Q4_FFN_BODY_COMPONENT_CAP_PB1_Q4_Q8,
    execute: Some(execute_q4_ffn_body),
    reserved: [0; 8],
};

static mut BLOCK_TAIL_COMPONENT: Q4BlockTailComponentV1 = Q4BlockTailComponentV1 {
    abi_version: Q4_BLOCK_TAIL_COMPONENT_ABI_V1,
    struct_size: size_of::<Q4BlockTailComponentV1>() as u32,
    module_id_ptr: BLOCK_TAIL_MODULE_ID.as_ptr(),
    module_id_len: BLOCK_TAIL_MODULE_ID.len() as u64,
    capability_flags: Q4_BLOCK_TAIL_COMPONENT_CAP_PB1_Q4_Q8,
    execute: Some(execute_q4_block_tail),
    reserved: [0; 8],
};

static mut BLOCK_TAIL_SESSION_COMPONENT: Q4BlockTailSessionComponentV1 =
    Q4BlockTailSessionComponentV1 {
        abi_version: Q4_BLOCK_TAIL_SESSION_ABI_V1,
        struct_size: size_of::<Q4BlockTailSessionComponentV1>() as u32,
        module_id_ptr: BLOCK_TAIL_SESSION_MODULE_ID.as_ptr(),
        module_id_len: BLOCK_TAIL_SESSION_MODULE_ID.len() as u64,
        capability_flags: Q4_BLOCK_TAIL_SESSION_CAP_PB1_Q4_Q8,
        create_session: Some(create_q4_block_tail_session),
        execute_session: Some(execute_q4_block_tail_session),
        destroy_session: Some(destroy_q4_block_tail_session),
        reserved: [0; 8],
    };

static mut LINEAR_BLOCK_SESSION_COMPONENT: Q4LinearBlockSessionComponentV1 =
    Q4LinearBlockSessionComponentV1 {
        abi_version: Q4_LINEAR_BLOCK_SESSION_ABI_V1,
        struct_size: size_of::<Q4LinearBlockSessionComponentV1>() as u32,
        module_id_ptr: LINEAR_BLOCK_SESSION_MODULE_ID.as_ptr(),
        module_id_len: LINEAR_BLOCK_SESSION_MODULE_ID.len() as u64,
        capability_flags: Q4_LINEAR_BLOCK_SESSION_CAPABILITIES,
        create_session: Some(create_q4_linear_block_session),
        execute_session: Some(execute_q4_linear_block_session),
        destroy_session: Some(destroy_q4_linear_block_session),
        reserved: [0; 8],
    };

static mut FULL_BLOCK_SESSION_COMPONENT: Q4FullBlockSessionComponentV1 =
    Q4FullBlockSessionComponentV1 {
        abi_version: Q4_FULL_BLOCK_SESSION_ABI_V1,
        struct_size: size_of::<Q4FullBlockSessionComponentV1>() as u32,
        module_id_ptr: FULL_BLOCK_SESSION_MODULE_ID.as_ptr(),
        module_id_len: FULL_BLOCK_SESSION_MODULE_ID.len() as u64,
        capability_flags: Q4_FULL_BLOCK_SESSION_CAPABILITIES
            | Q4_FULL_BLOCK_SESSION_CAP_PRIMARY_BF16_KV,
        create_session: Some(create_q4_full_block_session),
        execute_session: Some(execute_q4_full_block_session),
        destroy_session: Some(destroy_q4_full_block_session),
        reserved: [0; 8],
    };

static mut TOKEN_BODY_COMPONENT: Q4TokenBodyComponentV1 = Q4TokenBodyComponentV1 {
    abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
    struct_size: size_of::<Q4TokenBodyComponentV1>() as u32,
    module_id_ptr: TOKEN_BODY_MODULE_ID.as_ptr(),
    module_id_len: TOKEN_BODY_MODULE_ID.len() as u64,
    capability_flags: Q4_TOKEN_BODY_COMPONENT_CAP_PB1_EXACT_64_BLOCK,
    execute: Some(execute_q4_token_body),
    reserved: [0; 8],
};

static mut ROW_SET_BODY_COMPONENT: Q4RowSetBodyComponentV1 = Q4RowSetBodyComponentV1 {
    abi_version: Q4_ROW_SET_BODY_COMPONENT_ABI_V1,
    struct_size: size_of::<Q4RowSetBodyComponentV1>() as u32,
    module_id_ptr: ROW_SET_BODY_MODULE_ID.as_ptr(),
    module_id_len: ROW_SET_BODY_MODULE_ID.len() as u64,
    capability_flags: Q4_ROW_SET_BODY_COMPONENT_CAPABILITIES,
    execute: Some(execute_q4_row_set_body),
    reserved: [0; 8],
};

static mut PROMPT_BODY_COMPONENT: Q4PromptBodyComponentV1 = Q4PromptBodyComponentV1 {
    abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
    struct_size: size_of::<Q4PromptBodyComponentV1>() as u32,
    module_id_ptr: PROMPT_BODY_MODULE_ID.as_ptr(),
    module_id_len: PROMPT_BODY_MODULE_ID.len() as u64,
    capability_flags: Q4_PROMPT_BODY_COMPONENT_CAP_EXACT_BLOCK_MAJOR_Q4,
    execute: Some(execute_q4_prompt_body),
    reserved: [0; 8],
};

#[no_mangle]
pub extern "C" fn lokai_cuda_q4_ffn_body_component_v1(
    host_abi_version: u32,
) -> *const Q4FfnBodyComponentV1 {
    if host_abi_version != Q4_FFN_BODY_COMPONENT_ABI_V1 {
        return ptr::null();
    }
    ptr::addr_of!(COMPONENT)
}

#[no_mangle]
pub extern "C" fn lokai_cuda_q4_block_tail_component_v1(
    host_abi_version: u32,
) -> *const Q4BlockTailComponentV1 {
    if host_abi_version != Q4_BLOCK_TAIL_COMPONENT_ABI_V1 {
        return ptr::null();
    }
    ptr::addr_of!(BLOCK_TAIL_COMPONENT)
}

#[no_mangle]
pub extern "C" fn lokai_cuda_q4_block_tail_session_component_v1(
    host_abi_version: u32,
) -> *const Q4BlockTailSessionComponentV1 {
    if host_abi_version != Q4_BLOCK_TAIL_SESSION_ABI_V1 {
        return ptr::null();
    }
    ptr::addr_of!(BLOCK_TAIL_SESSION_COMPONENT)
}

#[no_mangle]
pub extern "C" fn lokai_cuda_q4_full_block_session_component_v1(
    host_abi_version: u32,
) -> *const Q4FullBlockSessionComponentV1 {
    if host_abi_version != Q4_FULL_BLOCK_SESSION_ABI_V1 {
        return ptr::null();
    }
    ptr::addr_of!(FULL_BLOCK_SESSION_COMPONENT)
}

#[no_mangle]
pub extern "C" fn lokai_cuda_q4_linear_block_session_component_v1(
    host_abi_version: u32,
) -> *const Q4LinearBlockSessionComponentV1 {
    if host_abi_version != Q4_LINEAR_BLOCK_SESSION_ABI_V1 {
        return ptr::null();
    }
    ptr::addr_of!(LINEAR_BLOCK_SESSION_COMPONENT)
}

#[no_mangle]
pub extern "C" fn lokai_cuda_q4_token_body_component_v1(
    host_abi_version: u32,
) -> *const Q4TokenBodyComponentV1 {
    if host_abi_version != Q4_TOKEN_BODY_COMPONENT_ABI_V1 {
        return ptr::null();
    }
    ptr::addr_of!(TOKEN_BODY_COMPONENT)
}

#[no_mangle]
pub extern "C" fn lokai_cuda_q4_row_set_body_component_v1(
    host_abi_version: u32,
) -> *const Q4RowSetBodyComponentV1 {
    if host_abi_version != Q4_ROW_SET_BODY_COMPONENT_ABI_V1 {
        return ptr::null();
    }
    ptr::addr_of!(ROW_SET_BODY_COMPONENT)
}

#[no_mangle]
pub extern "C" fn lokai_cuda_q4_prompt_body_component_v1(
    host_abi_version: u32,
) -> *const Q4PromptBodyComponentV1 {
    if host_abi_version != Q4_PROMPT_BODY_COMPONENT_ABI_V1 {
        return ptr::null();
    }
    ptr::addr_of!(PROMPT_BODY_COMPONENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_bf16_gemm_attention_capacity_is_banded_and_bounded() {
        assert_eq!(
            q4_decode_bf16_gemm_attention_capacity_rows(32_768, 114, true, 4_096),
            Ok(4_096)
        );
        assert_eq!(
            q4_decode_bf16_gemm_attention_capacity_rows(32_768, 18_775, true, 4_096),
            Ok(20_480)
        );
        assert_eq!(
            q4_decode_bf16_gemm_attention_capacity_rows(32_768, 32_768, true, 4_096),
            Ok(32_768)
        );
    }

    #[test]
    fn decode_bf16_gemm_attention_capacity_preserves_rollback_and_rejects_invalid() {
        assert_eq!(
            q4_decode_bf16_gemm_attention_capacity_rows(32_768, 114, false, 0),
            Ok(32_768)
        );
        assert_eq!(
            q4_decode_bf16_gemm_attention_capacity_rows(32_768, 0, true, 4_096),
            Err(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)
        );
        assert_eq!(
            q4_decode_bf16_gemm_attention_capacity_rows(4_096, 4_097, true, 4_096),
            Err(Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_code10_variant_is_source_bound_without_environment_state() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(u32::MAX),
                source_sha256,
            ),
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        );
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                [0; 32],
            ),
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_fused_norm_q8_variant_keeps_code10_mmvq_body_family() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionFusedNormQ8_4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 64, Some(variant)),
            Err(Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_ffn8x256_variant_overrides_only_ffn_launch_geometry() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn8x256MixerAttentionPromptVectorTile4FusedNormQ8;
        let source_sha256 = projection_source_sha256(variant);
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(8))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_ffn2x64_variant_overrides_only_ffn_launch_geometry() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfn2x64MixerAttentionPromptVectorTile4FusedNormQ8;
        let source_sha256 = projection_source_sha256(variant);
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(2))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_recurrent_update_output_variant_keeps_code20_projection_geometry() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentUpdateOutput;
        let source_sha256 = projection_source_sha256(variant);
        assert_eq!(
            source_sha256,
            projection_source_sha256(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
            )
        );
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_recurrent_split64_variant_keeps_code20_projection_geometry() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64;
        let source_sha256 = projection_source_sha256(variant);
        assert_eq!(
            source_sha256,
            projection_source_sha256(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
            )
        );
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_compact_down_sums_variant_owns_exact_code20_geometry() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8CompactDownSums4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(
            source_sha256,
            projection_source_sha256(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8_4x128
            )
        );
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_precomputed_sums_enabled(source_sha256, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 128, 128, 4, true, true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_prompt_row_parallel4_variant_owns_exact_rows4_policy() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptRowParallel4FusedNormQ8PairFactors4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(
            source_sha256,
            projection_source_sha256(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
            )
        );
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 128, 128, 4, true, true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_prompt_gate_up_role_parallel4_variant_owns_exact_rows4_policy() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptGateUpRoleParallel4FusedNormQ8PairFactors4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(
            source_sha256,
            projection_source_sha256(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
            )
        );
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 256, 256, 4, true, true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_prompt_all_pair_factors_variant_owns_exact_code26_geometry() {
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8AllPairFactors4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(
            source_sha256,
            projection_source_sha256(
                CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128
            )
        );
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 128, 128, 4, true, true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_decode_pair_factors_variant_owns_exact_code26_geometry() {
        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8DecodePairFactors4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(source_sha256, projection_source_sha256(control));
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 128, 128, 4, true, true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_prompt_split_gate_down_geometry_preserves_code26_math_source() {
        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsGate8x256Down4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_eq!(source_sha256, projection_source_sha256(control));
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 256, 128, 4, true, true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_prompt_shared_tile8_variant_owns_exact_shared_geometry() {
        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSharedTile8FusedNormQ8PairFactors8x256;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(source_sha256, projection_source_sha256(control));
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 256, 256, 8, false, false)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_prompt_source_row_tile8_variant_owns_two_warp_geometry() {
        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptSourceRowTile8FusedNormQ8PairFactors2x64;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(source_sha256, projection_source_sha256(control));
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 64, 64, 8, false, false)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn tiled_prompt_attention_admits_bounded_tiles_with_scalar_tails() {
        assert_eq!(
            parse_q4_prompt_tiled_full_attention_group_heads(None, false),
            Ok(1)
        );
        assert_eq!(
            parse_q4_prompt_tiled_full_attention_group_heads(None, true),
            Ok(3)
        );
        assert_eq!(
            parse_q4_prompt_tiled_full_attention_group_heads(Some("2"), false),
            Ok(2)
        );
        assert_eq!(
            parse_q4_prompt_tiled_full_attention_group_heads(Some("2"), true),
            Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)
        );
        assert_eq!(
            parse_q4_prompt_tiled_full_attention_group_heads(Some("4"), false),
            Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)
        );
        assert_eq!(parse_q4_prompt_tiled_full_attention_query_rows(None), Ok(1));
        assert_eq!(
            parse_q4_prompt_tiled_full_attention_query_rows(Some("2")),
            Ok(2)
        );
        assert_eq!(
            parse_q4_prompt_tiled_full_attention_query_rows(Some("3")),
            Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)
        );
        assert_eq!(parse_q4_prompt_full_attention_tile_rows(None), Ok(4));
        assert!(!q4_prompt_grouped_full_attention_tile_rows_admitted(128));
        assert!(q4_prompt_grouped_full_attention_tile_rows_admitted(256));
        assert!(q4_prompt_grouped_full_attention_tile_rows_admitted(512));
        assert!(!q4_prompt_grouped_full_attention_tile_rows_admitted(1024));
        assert_eq!(
            parse_q4_prompt_full_attention_tile_rows(Some("256")),
            Ok(256)
        );
        assert_eq!(
            parse_q4_prompt_full_attention_tile_rows(Some("3")),
            Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)
        );
        assert_eq!(
            parse_q4_prompt_full_attention_tile_rows(Some("12")),
            Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)
        );
        let previous = std::env::var_os("LOKAI_ENGINE_CUDA_Q4_PROMPT_FULL_ATTENTION_TILE_ROWS");
        std::env::set_var(
            "LOKAI_ENGINE_CUDA_Q4_PROMPT_FULL_ATTENTION_TILE_ROWS",
            "256",
        );
        assert_eq!(
            q4_prompt_tiled_full_attention_groups(4_096, true, true),
            Ok(Some((16, 256)))
        );
        assert_eq!(
            q4_prompt_tiled_full_attention_groups(127, false, true),
            Ok(None)
        );
        assert_eq!(
            q4_prompt_tiled_full_attention_groups(3, true, false),
            Ok(None)
        );
        assert_eq!(
            q4_prompt_tiled_full_attention_groups(128, true, false),
            Err(Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE)
        );
        assert_eq!(q4_prompt_tiled_full_attention_launch_count(318, 4), Ok(160));
        assert_eq!(q4_prompt_tiled_full_attention_launch_count(318, 8), Ok(80));
        assert_eq!(q4_prompt_tiled_full_attention_launch_count(318, 256), Ok(4));
        assert_eq!(
            q4_prompt_tiled_bf16_gemm_attention_launch_count(4, false),
            Ok(25)
        );
        assert_eq!(
            q4_prompt_tiled_bf16_gemm_attention_launch_count(4, true),
            Ok(21)
        );
        if let Some(value) = previous {
            std::env::set_var(
                "LOKAI_ENGINE_CUDA_Q4_PROMPT_FULL_ATTENTION_TILE_ROWS",
                value,
            );
        } else {
            std::env::remove_var("LOKAI_ENGINE_CUDA_Q4_PROMPT_FULL_ATTENTION_TILE_ROWS");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn expanded_source_cache_request_is_disabled_by_default_and_bounded() {
        assert_eq!(parse_q4_prompt_expanded_source_cache_mb(None), 0);
        assert_eq!(parse_q4_prompt_expanded_source_cache_mb(Some("")), 0);
        assert_eq!(parse_q4_prompt_expanded_source_cache_mb(Some("invalid")), 0);
        assert_eq!(parse_q4_prompt_expanded_source_cache_mb(Some("1600")), 1600);
        assert_eq!(parse_q4_prompt_expanded_source_cache_mb(Some("8192")), 4096);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn large_batch_f32_body_route_is_limited_to_prompt_projection_roles() {
        for role in [
            "linear_qkv",
            "linear_z",
            "linear_alpha",
            "linear_beta",
            "full_q",
            "full_k",
            "full_v",
            "attention_output",
        ] {
            assert!(q4_prompt_large_batch_f32_body_role(role), "{role}");
        }
        for role in [
            "ffn_gate",
            "ffn_up",
            "ffn_down",
            "linear_attention_inputs",
            "full_attention_inputs",
            "output_head",
        ] {
            assert!(!q4_prompt_large_batch_f32_body_role(role), "{role}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn large_batch_bf16_role_filter_is_explicit_and_bounded() {
        assert!(q4_prompt_large_batch_bf16_role_allowed("ffn_gate", ""));
        assert!(q4_prompt_large_batch_bf16_role_allowed("ffn_gate", "all"));
        assert!(q4_prompt_large_batch_bf16_role_allowed("ffn_gate", "*"));
        assert!(q4_prompt_large_batch_bf16_role_allowed(
            "ffn_gate",
            "linear_qkv, ffn_gate"
        ));
        assert!(!q4_prompt_large_batch_bf16_role_allowed(
            "ffn_gate",
            "linear_qkv,full_q"
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_sequential_rows2_variant_halves_both_decode_ffn_grids() {
        use lokai_backend_cuda::{
            plan_q4_gate_up_silu, plan_q4_q6_projection, CudaQ4GateUpSiluRequest,
            CudaQ4Q6ProjectionRequest, CudaQ4Q6Quantization,
        };

        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsSequentialRows2_4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(source_sha256, projection_source_sha256(control));
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            (true, 128, 128, 4, true, true)
        );

        let gate_rows = 17_409usize;
        let gate_plan = plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
            batch_size: 1,
            rows: gate_rows,
            cols: 5_120,
            threads: 128,
            q8_activation_dp4a: true,
        })
        .unwrap();
        let gate_plan = q4_gate_up_plan(gate_plan, source_sha256, Some(variant)).unwrap();
        assert_eq!(gate_plan.rows_per_block, 2);
        assert_eq!(gate_plan.grid_x, gate_rows.div_ceil(2) as u32);

        let down_rows = 5_121usize;
        let down_plan = plan_q4_q6_projection(CudaQ4Q6ProjectionRequest {
            quantization: CudaQ4Q6Quantization::Q4K,
            batch_size: 1,
            rows: down_rows,
            cols: 17_408,
            threads: 128,
            row_tile: 1,
            q4_batch_tile_enabled: false,
            q4_batch_tile_strict: false,
            q4_batch_tile_rows: 4,
            q4_batch_warp_tile4_enabled: false,
            q4_batch_warp_tile4_strict: false,
            q4_batch_warp_tile8_enabled: false,
            q4_batch_warp_tile8_strict: false,
            q4_multi_warp_row_enabled: false,
            q4_multi_warp_row_strict: false,
            q4_multi_warps_per_row: 4,
            q4_warp_row_enabled: true,
            q4_warp_row_strict: true,
        })
        .unwrap();
        let down_plan = q4_down_plan(down_plan, 128, source_sha256, Some(variant)).unwrap();
        assert_eq!(down_plan.q4_warp_rows_per_block, 2);
        assert_eq!(down_plan.grid_x, down_rows.div_ceil(2) as u32);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_launch_bounds14_variant_preserves_code26_launch_geometry() {
        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsLaunchBounds14_4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(source_sha256, projection_source_sha256(control));
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            q4_prompt_variant_policy(control)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_streaming_load_variant_preserves_code26_launch_geometry() {
        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let variant = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsStreamingLoads4x128;
        let source_sha256 = projection_source_sha256(variant);
        assert_ne!(source_sha256, projection_source_sha256(control));
        assert_eq!(
            sealed_q4_body_variant(
                Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
                Some(variant.code()),
                source_sha256,
            ),
            Ok(variant)
        );
        assert_eq!(
            q4_prompt_variant_policy(variant),
            q4_prompt_variant_policy(control)
        );
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(variant)),
            Ok(Some(4))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(variant)),
            Ok(true)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parallel_state_variant_changes_only_recurrent_scheduling_policy() {
        let control = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactors4x128;
        let candidate = CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8PairFactorsParallelState4x128;
        let source_sha256 = projection_source_sha256(control);

        assert_eq!(source_sha256, projection_source_sha256(candidate));
        assert_eq!(
            q4_mmvq_ffn_warps(source_sha256, 128, Some(control)),
            q4_mmvq_ffn_warps(source_sha256, 128, Some(candidate))
        );
        assert_eq!(
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(control)),
            q4_mmvq_mixer_enabled(source_sha256, 128, Some(candidate))
        );
        assert_eq!(
            q4_mmvq_attention_enabled(source_sha256, 128, Some(control)),
            q4_mmvq_attention_enabled(source_sha256, 128, Some(candidate))
        );
        assert_eq!(
            q4_prompt_variant_policy(control),
            q4_prompt_variant_policy(candidate)
        );
    }

    #[test]
    fn entrypoint_is_fail_closed_and_reports_exact_identity() {
        assert!(lokai_cuda_q4_ffn_body_component_v1(0).is_null());
        let component = unsafe {
            lokai_cuda_q4_ffn_body_component_v1(Q4_FFN_BODY_COMPONENT_ABI_V1)
                .as_ref()
                .unwrap()
        };
        assert!(component.is_well_formed());
        let module_id = unsafe {
            std::slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize)
        };
        assert_eq!(module_id, MODULE_ID);
    }

    #[test]
    fn block_tail_entrypoint_is_fail_closed_and_reports_exact_identity() {
        assert!(lokai_cuda_q4_block_tail_component_v1(0).is_null());
        let component = unsafe {
            lokai_cuda_q4_block_tail_component_v1(Q4_BLOCK_TAIL_COMPONENT_ABI_V1)
                .as_ref()
                .unwrap()
        };
        assert!(component.is_well_formed());
        let module_id = unsafe {
            std::slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize)
        };
        assert_eq!(module_id, BLOCK_TAIL_MODULE_ID);
    }

    #[test]
    fn block_tail_session_entrypoint_is_fail_closed_and_reports_exact_identity() {
        assert!(lokai_cuda_q4_block_tail_session_component_v1(0).is_null());
        let component = unsafe {
            lokai_cuda_q4_block_tail_session_component_v1(Q4_BLOCK_TAIL_SESSION_ABI_V1)
                .as_ref()
                .unwrap()
        };
        assert!(component.is_well_formed());
        let module_id = unsafe {
            std::slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize)
        };
        assert_eq!(module_id, BLOCK_TAIL_SESSION_MODULE_ID);
    }

    #[test]
    fn linear_block_session_entrypoint_is_fail_closed_and_reports_exact_identity() {
        assert!(lokai_cuda_q4_linear_block_session_component_v1(0).is_null());
        let component = unsafe {
            lokai_cuda_q4_linear_block_session_component_v1(Q4_LINEAR_BLOCK_SESSION_ABI_V1)
                .as_ref()
                .unwrap()
        };
        assert!(component.is_well_formed());
        let module_id = unsafe {
            std::slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize)
        };
        assert_eq!(module_id, LINEAR_BLOCK_SESSION_MODULE_ID);
    }

    #[test]
    fn full_block_session_entrypoint_is_fail_closed_and_reports_exact_identity() {
        assert!(lokai_cuda_q4_full_block_session_component_v1(0).is_null());
        let component = unsafe {
            lokai_cuda_q4_full_block_session_component_v1(Q4_FULL_BLOCK_SESSION_ABI_V1)
                .as_ref()
                .unwrap()
        };
        assert!(component.is_well_formed());
        let module_id = unsafe {
            std::slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize)
        };
        assert_eq!(module_id, FULL_BLOCK_SESSION_MODULE_ID);
    }

    #[test]
    fn token_body_entrypoint_is_fail_closed_and_reports_exact_identity() {
        assert!(lokai_cuda_q4_token_body_component_v1(0).is_null());
        let component = unsafe {
            lokai_cuda_q4_token_body_component_v1(Q4_TOKEN_BODY_COMPONENT_ABI_V1)
                .as_ref()
                .unwrap()
        };
        assert!(component.is_well_formed());
        let module_id = unsafe {
            std::slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize)
        };
        assert_eq!(module_id, TOKEN_BODY_MODULE_ID);
    }

    #[test]
    fn row_set_body_entrypoint_is_fail_closed_and_reports_exact_identity() {
        assert!(lokai_cuda_q4_row_set_body_component_v1(0).is_null());
        let component = unsafe {
            lokai_cuda_q4_row_set_body_component_v1(Q4_ROW_SET_BODY_COMPONENT_ABI_V1)
                .as_ref()
                .unwrap()
        };
        assert!(component.is_well_formed());
        let module_id = unsafe {
            std::slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize)
        };
        assert_eq!(module_id, ROW_SET_BODY_MODULE_ID);
    }

    #[test]
    fn prompt_body_entrypoint_is_fail_closed_and_reports_exact_identity() {
        assert!(lokai_cuda_q4_prompt_body_component_v1(0).is_null());
        let component = unsafe {
            lokai_cuda_q4_prompt_body_component_v1(Q4_PROMPT_BODY_COMPONENT_ABI_V1)
                .as_ref()
                .unwrap()
        };
        assert!(component.is_well_formed());
        let module_id = unsafe {
            std::slice::from_raw_parts(component.module_id_ptr, component.module_id_len as usize)
        };
        assert_eq!(module_id, PROMPT_BODY_MODULE_ID);
    }
}
