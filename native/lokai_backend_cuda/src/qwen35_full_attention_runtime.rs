//! Backend-owned launch mechanics for one Qwen3.5 PB1 full-attention step.
//!
//! Model policy selects the qualified kernel above this layer. This module owns
//! exact CUDA argument packing and ordered submission so both the compatibility
//! engine and independently linked body components use one launch contract.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_uint, c_void};
use serde::{Deserialize, Serialize};
use std::mem::size_of;
use std::sync::OnceLock;
use std::time::Instant;

type CudaFunction = *mut c_void;
type CudaStream = *mut c_void;
type CuLaunchKernel = unsafe extern "C" fn(
    CudaFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CudaStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

const QWEN35_HEADS: usize = 24;
const QWEN35_KV_HEADS: usize = 4;
const QWEN35_HEAD_DIM: usize = 256;
const QWEN35_ROPE_DIM: usize = 64;
const QWEN35_MAX_ROWS: usize = 65_536;
const QWEN35_HOST_PARITY_GROUPED_FULL_ATTENTION_ROWS: usize = 4;
const QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_MAX_ROWS: usize = 8_192;
// The append kernel owns one independent block per (row, K/V head), so a
// complete prompt tile can be submitted without changing per-row arithmetic.
const QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_APPEND_ROWS_PER_LAUNCH: usize = 256;

pub fn qwen35_device_segmented_full_attention_launch_count(rows: usize) -> Option<u64> {
    (rows > 0 && rows <= QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_MAX_ROWS).then(|| {
        rows.div_ceil(QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_APPEND_ROWS_PER_LAUNCH)
            .saturating_add(1) as u64
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen35RotaryCoefficients {
    cosine: [f32; QWEN35_ROPE_DIM / 2],
    sine: [f32; QWEN35_ROPE_DIM / 2],
}

impl Qwen35RotaryCoefficients {
    pub fn bind(cosine: &[f32], sine: &[f32]) -> Result<Self, Qwen35FullAttentionRuntimeError> {
        if cosine.len() != QWEN35_ROPE_DIM / 2
            || sine.len() != QWEN35_ROPE_DIM / 2
            || cosine.iter().chain(sine).any(|value| !value.is_finite())
        {
            return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
        }
        let mut result = Self {
            cosine: [0.0; QWEN35_ROPE_DIM / 2],
            sine: [0.0; QWEN35_ROPE_DIM / 2],
        };
        result.cosine.copy_from_slice(cosine);
        result.sine.copy_from_slice(sine);
        Ok(result)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen35RotaryCoefficientRows4 {
    rows: [Qwen35RotaryCoefficients; QWEN35_HOST_PARITY_GROUPED_FULL_ATTENTION_ROWS],
}

impl Qwen35RotaryCoefficientRows4 {
    pub fn bind(cosine: &[f32], sine: &[f32]) -> Result<Self, Qwen35FullAttentionRuntimeError> {
        let values = QWEN35_HOST_PARITY_GROUPED_FULL_ATTENTION_ROWS * QWEN35_ROPE_DIM / 2;
        if cosine.len() != values || sine.len() != values {
            return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
        }
        let first = Qwen35RotaryCoefficients::bind(
            &cosine[..QWEN35_ROPE_DIM / 2],
            &sine[..QWEN35_ROPE_DIM / 2],
        )?;
        let mut result = Self {
            rows: [first; QWEN35_HOST_PARITY_GROUPED_FULL_ATTENTION_ROWS],
        };
        for row in 1..QWEN35_HOST_PARITY_GROUPED_FULL_ATTENTION_ROWS {
            let start = row * QWEN35_ROPE_DIM / 2;
            let end = start + QWEN35_ROPE_DIM / 2;
            result.rows[row] =
                Qwen35RotaryCoefficients::bind(&cosine[start..end], &sine[start..end])?;
        }
        Ok(result)
    }
}

fn host_rotary_coefficients(
    position: usize,
    rope_dim: usize,
    rope_theta: f32,
) -> Result<Qwen35RotaryCoefficients, Qwen35FullAttentionRuntimeError> {
    if rope_dim != QWEN35_ROPE_DIM || !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
    }
    let mut coefficients = Qwen35RotaryCoefficients {
        cosine: [0.0; QWEN35_ROPE_DIM / 2],
        sine: [0.0; QWEN35_ROPE_DIM / 2],
    };
    for dim in 0..(rope_dim / 2) {
        let inverse_frequency = 1.0f32 / rope_theta.powf((2 * dim) as f32 / rope_dim as f32);
        let angle = position as f32 * inverse_frequency;
        coefficients.cosine[dim] = angle.cos();
        coefficients.sine[dim] = angle.sin();
    }
    Ok(coefficients)
}

fn host_rotary_coefficient_rows4(
    position: usize,
    rows: usize,
    rope_dim: usize,
    rope_theta: f32,
) -> Result<Qwen35RotaryCoefficientRows4, Qwen35FullAttentionRuntimeError> {
    if rows == 0 || rows > QWEN35_HOST_PARITY_GROUPED_FULL_ATTENTION_ROWS {
        return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
    }
    let first = host_rotary_coefficients(position, rope_dim, rope_theta)?;
    let mut coefficients = Qwen35RotaryCoefficientRows4 {
        rows: [first; QWEN35_HOST_PARITY_GROUPED_FULL_ATTENTION_ROWS],
    };
    for row in 1..rows {
        coefficients.rows[row] =
            host_rotary_coefficients(position.saturating_add(row), rope_dim, rope_theta)?;
    }
    Ok(coefficients)
}

pub const QWEN35_FULL_ATTENTION_NUMERIC_POLICY_CUDA_EXPF: u32 = 0;
pub const QWEN35_FULL_ATTENTION_NUMERIC_POLICY_F64_EXPF_CAST_F32: u32 = 2;
pub const QWEN35_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF: u32 = 4;
pub const QWEN35_FULL_ATTENTION_NUMERIC_POLICY_SOURCE_PARALLEL_DOT: u32 = 16;
const QWEN35_FULL_ATTENTION_NUMERIC_POLICY_BASE_MASK: u32 =
    QWEN35_FULL_ATTENTION_NUMERIC_POLICY_F64_EXPF_CAST_F32
        | QWEN35_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF;
const QWEN35_FULL_ATTENTION_NUMERIC_POLICY_ALLOWED_MASK: u32 =
    QWEN35_FULL_ATTENTION_NUMERIC_POLICY_BASE_MASK
        | QWEN35_FULL_ATTENTION_NUMERIC_POLICY_SOURCE_PARALLEL_DOT;

fn numeric_policy_is_supported(policy: u32) -> bool {
    if policy & !QWEN35_FULL_ATTENTION_NUMERIC_POLICY_ALLOWED_MASK != 0 {
        return false;
    }
    matches!(
        policy & QWEN35_FULL_ATTENTION_NUMERIC_POLICY_BASE_MASK,
        QWEN35_FULL_ATTENTION_NUMERIC_POLICY_CUDA_EXPF
            | QWEN35_FULL_ATTENTION_NUMERIC_POLICY_F64_EXPF_CAST_F32
            | QWEN35_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF
    )
}

#[derive(Clone, Copy)]
struct DriverApi {
    _handle: usize,
    launch_kernel: CuLaunchKernel,
}

unsafe impl Send for DriverApi {}
unsafe impl Sync for DriverApi {}

static DRIVER: OnceLock<Result<DriverApi, String>> = OnceLock::new();

fn driver_api() -> Result<DriverApi, Qwen35FullAttentionRuntimeError> {
    DRIVER
        .get_or_init(|| {
            let handle = open_first(&["libcuda.so.1", "libcuda.so"])?;
            unsafe {
                Ok(DriverApi {
                    _handle: handle,
                    launch_kernel: symbol(handle, "cuLaunchKernel")?,
                })
            }
        })
        .clone()
        .map_err(Qwen35FullAttentionRuntimeError::DriverUnavailable)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35FullAttentionAppendRequest<'a> {
    pub append_kv_function_handle: usize,
    pub k_device_address: u64,
    pub v_device_address: u64,
    pub k_norm_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub cache_rows_before: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

impl Qwen35FullAttentionAppendRequest<'_> {
    fn validate(&self) -> Result<(), Qwen35FullAttentionRuntimeError> {
        validate_common(
            self.append_kv_function_handle,
            &[
                self.k_device_address,
                self.v_device_address,
                self.k_norm_device_address,
                self.k_cache_device_address,
                self.v_cache_device_address,
            ],
            self.cache_rows_before,
            self.kv_heads,
            self.head_dim,
            self.rope_dim,
            self.rope_theta,
            self.epsilon,
            self.stream_address,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35FullAttentionSourceOrderRequest<'a> {
    pub attention_function_handle: usize,
    pub q_device_address: u64,
    pub q_norm_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub output_device_address: u64,
    pub cache_rows_before: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub epsilon: f32,
    pub threads: u32,
    pub numeric_policy: u32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35FullAttentionAppendSourceOrderRequest<'a> {
    pub attention_function_handle: usize,
    pub q_device_address: u64,
    pub k_device_address: u64,
    pub v_device_address: u64,
    pub q_norm_device_address: u64,
    pub k_norm_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub output_device_address: u64,
    pub cache_rows_before: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub epsilon: f32,
    pub threads: u32,
    pub numeric_policy: u32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35FullAttentionRows4Request<'a> {
    pub append_kv_rows_function_handle: usize,
    pub attention_function_handle: usize,
    pub q_device_address: u64,
    pub k_device_address: u64,
    pub v_device_address: u64,
    pub q_norm_device_address: u64,
    pub k_norm_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub output_device_address: u64,
    pub cache_rows_before: usize,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub attention_group_heads: usize,
    pub attention_query_rows_per_block: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub epsilon: f32,
    pub threads: u32,
    pub numeric_policy: u32,
    pub stream_address: u64,
    pub label: &'a str,
}

impl Qwen35FullAttentionRows4Request<'_> {
    fn validate(&self) -> Result<(), Qwen35FullAttentionRuntimeError> {
        validate_common(
            self.append_kv_rows_function_handle,
            &[
                self.q_device_address,
                self.k_device_address,
                self.v_device_address,
                self.q_norm_device_address,
                self.k_norm_device_address,
                self.k_cache_device_address,
                self.v_cache_device_address,
                self.output_device_address,
            ],
            self.cache_rows_before,
            self.kv_heads,
            self.head_dim,
            self.rope_dim,
            self.rope_theta,
            self.epsilon,
            self.stream_address,
        )?;
        if self.attention_function_handle == 0
            || self.rows == 0
            || self.rows > QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_MAX_ROWS
            || self
                .cache_rows_before
                .checked_add(self.rows)
                .is_none_or(|rows| rows > QWEN35_MAX_ROWS)
            || self.heads != QWEN35_HEADS
            || !matches!(self.attention_query_rows_per_block, 1 | 2)
            || (self.attention_query_rows_per_block == 2
                && (self.attention_group_heads != 2 || self.threads != 256))
            || segmented_attention_grid_x(
                self.heads,
                self.kv_heads,
                self.attention_group_heads,
                self.threads,
            )
            .is_none()
            || !numeric_policy_is_supported(self.numeric_policy)
        {
            return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
        }
        Ok(())
    }
}

fn segmented_attention_grid_x(
    heads: usize,
    kv_heads: usize,
    group_heads: usize,
    threads: u32,
) -> Option<u32> {
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || group_heads == 0 {
        return None;
    }
    let query_heads_per_kv = heads / kv_heads;
    if query_heads_per_kv % group_heads != 0
        || !matches!((group_heads, threads), (1, 256 | 768) | (2 | 3, 256))
    {
        return None;
    }
    let groups_per_kv = query_heads_per_kv / group_heads;
    u32::try_from(kv_heads.checked_mul(groups_per_kv)?).ok()
}

impl Qwen35FullAttentionSourceOrderRequest<'_> {
    fn validate(&self) -> Result<(), Qwen35FullAttentionRuntimeError> {
        validate_common(
            self.attention_function_handle,
            &[
                self.q_device_address,
                self.q_norm_device_address,
                self.k_cache_device_address,
                self.v_cache_device_address,
                self.output_device_address,
            ],
            self.cache_rows_before,
            self.kv_heads,
            self.head_dim,
            self.rope_dim,
            self.rope_theta,
            self.epsilon,
            self.stream_address,
        )?;
        if self.heads != QWEN35_HEADS
            || !matches!(self.threads, 256 | 512 | 768)
            || !numeric_policy_is_supported(self.numeric_policy)
        {
            return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
        }
        Ok(())
    }
}

impl Qwen35FullAttentionAppendSourceOrderRequest<'_> {
    fn validate(&self) -> Result<(), Qwen35FullAttentionRuntimeError> {
        validate_common(
            self.attention_function_handle,
            &[
                self.q_device_address,
                self.k_device_address,
                self.v_device_address,
                self.q_norm_device_address,
                self.k_norm_device_address,
                self.k_cache_device_address,
                self.v_cache_device_address,
                self.output_device_address,
            ],
            self.cache_rows_before,
            self.kv_heads,
            self.head_dim,
            self.rope_dim,
            self.rope_theta,
            self.epsilon,
            self.stream_address,
        )?;
        if self.heads != QWEN35_HEADS
            || self.threads != QWEN35_HEAD_DIM as u32
            || !numeric_policy_is_supported(self.numeric_policy)
        {
            return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
        }
        Ok(())
    }
}

fn validate_common(
    function_handle: usize,
    addresses: &[u64],
    cache_rows_before: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    epsilon: f32,
    stream_address: u64,
) -> Result<(), Qwen35FullAttentionRuntimeError> {
    if function_handle == 0 {
        return Err(Qwen35FullAttentionRuntimeError::MissingFunction);
    }
    if stream_address == 0 || addresses.contains(&0) {
        return Err(Qwen35FullAttentionRuntimeError::InvalidPointer);
    }
    if cache_rows_before >= QWEN35_MAX_ROWS
        || kv_heads != QWEN35_KV_HEADS
        || head_dim != QWEN35_HEAD_DIM
        || rope_dim != QWEN35_ROPE_DIM
        || !rope_theta.is_finite()
        || rope_theta <= 0.0
        || epsilon.to_bits() != 1.0e-6f32.to_bits()
    {
        return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen35FullAttentionLaunchReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub stage: &'static str,
    pub elapsed_us: u64,
    pub launch_count: u32,
    pub cache_rows_after: usize,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen35FullAttentionRuntimeError {
    DriverUnavailable(String),
    MissingFunction,
    InvalidPointer,
    InvalidGeometry,
    LaunchFailed { stage: &'static str, status: i32 },
}

pub fn launch_full_attention_append(
    request: Qwen35FullAttentionAppendRequest<'_>,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    launch_full_attention_append_impl(request, None, true)
}

pub fn launch_full_attention_append_host_rotary(
    request: Qwen35FullAttentionAppendRequest<'_>,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    let rotary = host_rotary_coefficients(
        request.cache_rows_before,
        request.rope_dim,
        request.rope_theta,
    )?;
    launch_full_attention_append_impl(request, Some(rotary), false)
}

pub fn launch_full_attention_append_supplied_rotary(
    request: Qwen35FullAttentionAppendRequest<'_>,
    rotary: Qwen35RotaryCoefficients,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    launch_full_attention_append_impl(request, Some(rotary), false)
}

pub fn launch_full_attention_append_segmented_supplied_rotary(
    request: Qwen35FullAttentionAppendRequest<'_>,
    rotary: Qwen35RotaryCoefficients,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    launch_full_attention_append_impl(request, Some(rotary), true)
}

fn launch_full_attention_append_impl(
    request: Qwen35FullAttentionAppendRequest<'_>,
    supplied_rotary: Option<Qwen35RotaryCoefficients>,
    segmented_signature: bool,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    request.validate()?;
    let driver = driver_api()?;
    let started = Instant::now();
    let stream = request.stream_address as usize as CudaStream;
    let mut k = request.k_device_address as usize as *const f32;
    let mut v = request.v_device_address as usize as *const f32;
    let mut k_norm = request.k_norm_device_address as usize as *const f32;
    let mut k_cache = request.k_cache_device_address as usize as *mut f32;
    let mut v_cache = request.v_cache_device_address as usize as *mut f32;
    let mut row = request.cache_rows_before as u64;
    let mut kv_heads = request.kv_heads as u64;
    let mut head_dim = request.head_dim as u64;
    let mut rope_dim = request.rope_dim as u64;
    let mut rope_theta = request.rope_theta;
    let mut epsilon = request.epsilon;
    let mut rotary = supplied_rotary.unwrap_or(Qwen35RotaryCoefficients {
        cosine: [0.0; QWEN35_ROPE_DIM / 2],
        sine: [0.0; QWEN35_ROPE_DIM / 2],
    });
    let mut use_supplied_rotary = u32::from(supplied_rotary.is_some());
    let mut base_args = [
        (&mut k as *mut *const f32).cast::<c_void>(),
        (&mut v as *mut *const f32).cast::<c_void>(),
        (&mut k_norm as *mut *const f32).cast::<c_void>(),
        (&mut k_cache as *mut *mut f32).cast::<c_void>(),
        (&mut v_cache as *mut *mut f32).cast::<c_void>(),
        (&mut row as *mut u64).cast::<c_void>(),
        (&mut kv_heads as *mut u64).cast::<c_void>(),
        (&mut head_dim as *mut u64).cast::<c_void>(),
        (&mut rope_dim as *mut u64).cast::<c_void>(),
        (&mut rope_theta as *mut f32).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
    ];
    let mut host_rotary_args = [
        base_args[0],
        base_args[1],
        base_args[2],
        base_args[3],
        base_args[4],
        base_args[5],
        base_args[6],
        base_args[7],
        base_args[8],
        base_args[9],
        base_args[10],
        (&mut rotary as *mut Qwen35RotaryCoefficients).cast::<c_void>(),
    ];
    let mut segmented_args = [
        base_args[0],
        base_args[1],
        base_args[2],
        base_args[3],
        base_args[4],
        base_args[5],
        base_args[6],
        base_args[7],
        base_args[8],
        base_args[9],
        base_args[10],
        (&mut use_supplied_rotary as *mut u32).cast::<c_void>(),
        (&mut rotary as *mut Qwen35RotaryCoefficients).cast::<c_void>(),
    ];
    let args = if segmented_signature {
        segmented_args.as_mut_ptr()
    } else if supplied_rotary.is_some() {
        host_rotary_args.as_mut_ptr()
    } else {
        base_args.as_mut_ptr()
    };
    let status = unsafe {
        (driver.launch_kernel)(
            request.append_kv_function_handle as CudaFunction,
            request.kv_heads as u32,
            1,
            1,
            1,
            1,
            1,
            0,
            stream,
            args,
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(Qwen35FullAttentionRuntimeError::LaunchFailed {
            stage: "append_kv",
            status,
        });
    }
    let _ = request.label;
    Ok(receipt("append_kv", started, request.cache_rows_before + 1))
}

pub fn launch_full_attention_source_order(
    request: Qwen35FullAttentionSourceOrderRequest<'_>,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    launch_full_attention(request, None, None)
}

/// Launch a segmented GQA kernel with one CTA for each group of query heads
/// sharing a KV head. The kernel preserves per-head online-softmax state while
/// avoiding redundant K/V loads across the grouped query heads.
pub fn launch_full_attention_grouped_query(
    request: Qwen35FullAttentionSourceOrderRequest<'_>,
    query_heads_per_cta: usize,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    request.validate()?;
    if request.threads != 256 {
        return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
    }
    let grid_blocks =
        grouped_query_grid_blocks(request.heads, request.kv_heads, query_heads_per_cta)
            .ok_or(Qwen35FullAttentionRuntimeError::InvalidGeometry)?;
    launch_full_attention(request, None, Some(grid_blocks))
}

fn grouped_query_grid_blocks(
    heads: usize,
    kv_heads: usize,
    query_heads_per_cta: usize,
) -> Option<u32> {
    if !matches!(query_heads_per_cta, 2 | 3) || kv_heads == 0 || heads % kv_heads != 0 {
        return None;
    }
    let groups_per_kv = (heads / kv_heads).div_ceil(query_heads_per_cta);
    kv_heads
        .checked_mul(groups_per_kv)
        .and_then(|blocks| u32::try_from(blocks).ok())
        .filter(|blocks| *blocks > 0)
}

/// Launch the exact source-order PB1 kernel with its required dynamic scratch.
/// Segmented attention deliberately uses the zero-scratch entrypoint above.
pub fn launch_full_attention_exact_source_order(
    request: Qwen35FullAttentionSourceOrderRequest<'_>,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    let rotary = host_rotary_coefficients(
        request.cache_rows_before,
        request.rope_dim,
        request.rope_theta,
    )?;
    launch_full_attention(request, Some(rotary), None)
}

pub fn launch_full_attention_exact_source_order_supplied_rotary(
    request: Qwen35FullAttentionSourceOrderRequest<'_>,
    rotary: Qwen35RotaryCoefficients,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    launch_full_attention(request, Some(rotary), None)
}

pub fn launch_full_attention_append_exact_source_order(
    request: Qwen35FullAttentionAppendSourceOrderRequest<'_>,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    let rotary = host_rotary_coefficients(
        request.cache_rows_before,
        request.rope_dim,
        request.rope_theta,
    )?;
    launch_full_attention_append_exact_source_order_inner(request, rotary)
}

pub fn launch_full_attention_append_exact_source_order_supplied_rotary(
    request: Qwen35FullAttentionAppendSourceOrderRequest<'_>,
    rotary: Qwen35RotaryCoefficients,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    launch_full_attention_append_exact_source_order_inner(request, rotary)
}

fn launch_full_attention_append_exact_source_order_inner(
    request: Qwen35FullAttentionAppendSourceOrderRequest<'_>,
    mut rotary: Qwen35RotaryCoefficients,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    request.validate()?;
    let driver = driver_api()?;
    let started = Instant::now();
    let stream = request.stream_address as usize as CudaStream;
    let mut q = request.q_device_address as usize as *const f32;
    let mut k = request.k_device_address as usize as *const f32;
    let mut v = request.v_device_address as usize as *const f32;
    let mut canonical_q: *const f32 = std::ptr::null();
    let mut q_norm = request.q_norm_device_address as usize as *const f32;
    let mut k_norm = request.k_norm_device_address as usize as *const f32;
    let mut k_cache = request.k_cache_device_address as usize as *mut f32;
    let mut v_cache = request.v_cache_device_address as usize as *mut f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut cache_rows_before = request.cache_rows_before as u64;
    let mut one_row = 1u64;
    let mut heads = request.heads as u64;
    let mut kv_heads = request.kv_heads as u64;
    let mut head_dim = request.head_dim as u64;
    let mut rope_dim = request.rope_dim as u64;
    let mut rope_theta = request.rope_theta;
    let mut epsilon = request.epsilon;
    let mut numeric_policy = request.numeric_policy;
    let dynamic_shared_bytes = request
        .head_dim
        .checked_mul(2)
        .and_then(|values| values.checked_add(request.cache_rows_before.saturating_add(1)))
        .and_then(|values| values.checked_add(request.threads as usize))
        .and_then(|values| values.checked_mul(size_of::<f32>()))
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or(Qwen35FullAttentionRuntimeError::InvalidGeometry)?;
    let mut args = [
        (&mut q as *mut *const f32).cast::<c_void>(),
        (&mut k as *mut *const f32).cast::<c_void>(),
        (&mut v as *mut *const f32).cast::<c_void>(),
        (&mut canonical_q as *mut *const f32).cast::<c_void>(),
        (&mut q_norm as *mut *const f32).cast::<c_void>(),
        (&mut k_norm as *mut *const f32).cast::<c_void>(),
        (&mut k_cache as *mut *mut f32).cast::<c_void>(),
        (&mut v_cache as *mut *mut f32).cast::<c_void>(),
        (&mut output as *mut *mut f32).cast::<c_void>(),
        (&mut cache_rows_before as *mut u64).cast::<c_void>(),
        (&mut one_row as *mut u64).cast::<c_void>(),
        (&mut heads as *mut u64).cast::<c_void>(),
        (&mut kv_heads as *mut u64).cast::<c_void>(),
        (&mut head_dim as *mut u64).cast::<c_void>(),
        (&mut rope_dim as *mut u64).cast::<c_void>(),
        (&mut rope_theta as *mut f32).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
        (&mut numeric_policy as *mut u32).cast::<c_void>(),
        (&mut rotary as *mut Qwen35RotaryCoefficients).cast::<c_void>(),
    ];
    let status = unsafe {
        (driver.launch_kernel)(
            request.attention_function_handle as CudaFunction,
            request.heads as u32,
            1,
            1,
            request.threads,
            1,
            1,
            dynamic_shared_bytes,
            stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(Qwen35FullAttentionRuntimeError::LaunchFailed {
            stage: "append_exact_source_order_attention",
            status,
        });
    }
    let _ = request.label;
    Ok(receipt(
        "append_exact_source_order_attention",
        started,
        request.cache_rows_before + 1,
    ))
}

pub fn launch_full_attention_rows4_host_parity(
    request: Qwen35FullAttentionRows4Request<'_>,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    let rotary = host_rotary_coefficient_rows4(
        request.cache_rows_before,
        request.rows,
        request.rope_dim,
        request.rope_theta,
    )?;
    launch_full_attention_rows4_host_parity_inner(request, rotary)
}

pub fn launch_full_attention_rows4_supplied_rotary(
    request: Qwen35FullAttentionRows4Request<'_>,
    rotary: Qwen35RotaryCoefficientRows4,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    launch_full_attention_rows4_host_parity_inner(request, rotary)
}

fn launch_full_attention_rows4_host_parity_inner(
    request: Qwen35FullAttentionRows4Request<'_>,
    mut rotary: Qwen35RotaryCoefficientRows4,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    request.validate()?;
    if request.rows != QWEN35_HOST_PARITY_GROUPED_FULL_ATTENTION_ROWS
        || request.threads != QWEN35_HEAD_DIM as u32
        || request.attention_group_heads != 1
    {
        return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
    }
    let driver = driver_api()?;
    let started = Instant::now();
    let stream = request.stream_address as usize as CudaStream;
    let mut q = request.q_device_address as usize as *const f32;
    let mut k = request.k_device_address as usize as *const f32;
    let mut v = request.v_device_address as usize as *const f32;
    let mut canonical_q: *const f32 = std::ptr::null();
    let mut q_norm = request.q_norm_device_address as usize as *const f32;
    let mut k_norm = request.k_norm_device_address as usize as *const f32;
    let mut k_cache = request.k_cache_device_address as usize as *mut f32;
    let mut v_cache = request.v_cache_device_address as usize as *mut f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut cache_rows_before = request.cache_rows_before as u64;
    let mut rows = request.rows as u64;
    let mut heads = request.heads as u64;
    let mut kv_heads = request.kv_heads as u64;
    let mut head_dim = request.head_dim as u64;
    let mut rope_dim = request.rope_dim as u64;
    let mut rope_theta = request.rope_theta;
    let mut epsilon = request.epsilon;
    let mut numeric_policy = request.numeric_policy;
    let mut append_args = [
        (&mut k as *mut *const f32).cast::<c_void>(),
        (&mut v as *mut *const f32).cast::<c_void>(),
        (&mut k_norm as *mut *const f32).cast::<c_void>(),
        (&mut k_cache as *mut *mut f32).cast::<c_void>(),
        (&mut v_cache as *mut *mut f32).cast::<c_void>(),
        (&mut cache_rows_before as *mut u64).cast::<c_void>(),
        (&mut rows as *mut u64).cast::<c_void>(),
        (&mut kv_heads as *mut u64).cast::<c_void>(),
        (&mut head_dim as *mut u64).cast::<c_void>(),
        (&mut rope_dim as *mut u64).cast::<c_void>(),
        (&mut rope_theta as *mut f32).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
        (&mut rotary as *mut Qwen35RotaryCoefficientRows4).cast::<c_void>(),
    ];
    let append_status = unsafe {
        (driver.launch_kernel)(
            request.append_kv_rows_function_handle as CudaFunction,
            request.kv_heads as u32,
            request.rows as u32,
            1,
            1,
            1,
            1,
            0,
            stream,
            append_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if append_status != 0 {
        return Err(Qwen35FullAttentionRuntimeError::LaunchFailed {
            stage: "append_kv_rows4_host_parity",
            status: append_status,
        });
    }

    let dynamic_shared_bytes = request
        .head_dim
        .checked_add(request.cache_rows_before.saturating_add(request.rows))
        .and_then(|values| values.checked_add(request.threads as usize))
        .and_then(|values| values.checked_mul(size_of::<f32>()))
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or(Qwen35FullAttentionRuntimeError::InvalidGeometry)?;
    let mut attention_args = [
        (&mut q as *mut *const f32).cast::<c_void>(),
        (&mut canonical_q as *mut *const f32).cast::<c_void>(),
        (&mut q_norm as *mut *const f32).cast::<c_void>(),
        (&mut k_cache as *mut *mut f32).cast::<c_void>(),
        (&mut v_cache as *mut *mut f32).cast::<c_void>(),
        (&mut output as *mut *mut f32).cast::<c_void>(),
        (&mut cache_rows_before as *mut u64).cast::<c_void>(),
        (&mut rows as *mut u64).cast::<c_void>(),
        (&mut heads as *mut u64).cast::<c_void>(),
        (&mut kv_heads as *mut u64).cast::<c_void>(),
        (&mut head_dim as *mut u64).cast::<c_void>(),
        (&mut rope_dim as *mut u64).cast::<c_void>(),
        (&mut rope_theta as *mut f32).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
        (&mut numeric_policy as *mut u32).cast::<c_void>(),
        (&mut rotary as *mut Qwen35RotaryCoefficientRows4).cast::<c_void>(),
    ];
    let attention_status = unsafe {
        (driver.launch_kernel)(
            request.attention_function_handle as CudaFunction,
            request.heads as u32,
            request.rows as u32,
            1,
            request.threads,
            1,
            1,
            dynamic_shared_bytes,
            stream,
            attention_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if attention_status != 0 {
        return Err(Qwen35FullAttentionRuntimeError::LaunchFailed {
            stage: "attention_rows4_host_parity",
            status: attention_status,
        });
    }
    let _ = request.label;
    let mut result = receipt(
        "append_and_attention_rows4_host_parity",
        started,
        request.cache_rows_before + request.rows,
    );
    result.launch_count = 2;
    Ok(result)
}

pub fn launch_full_attention_rows4_device_segmented(
    request: Qwen35FullAttentionRows4Request<'_>,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    request.validate()?;
    let attention_grid_x = segmented_attention_grid_x(
        request.heads,
        request.kv_heads,
        request.attention_group_heads,
        request.threads,
    )
    .ok_or(Qwen35FullAttentionRuntimeError::InvalidGeometry)?;
    let driver = driver_api()?;
    let started = Instant::now();
    let stream = request.stream_address as usize as CudaStream;
    let mut q = request.q_device_address as usize as *const f32;
    let k = request.k_device_address as usize as *const f32;
    let v = request.v_device_address as usize as *const f32;
    let mut canonical_q: *const f32 = std::ptr::null();
    let mut q_norm = request.q_norm_device_address as usize as *const f32;
    let mut k_norm = request.k_norm_device_address as usize as *const f32;
    let mut k_cache = request.k_cache_device_address as usize as *mut f32;
    let mut v_cache = request.v_cache_device_address as usize as *mut f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut cache_rows_before = request.cache_rows_before as u64;
    let mut rows = request.rows as u64;
    let mut heads = request.heads as u64;
    let mut kv_heads = request.kv_heads as u64;
    let mut head_dim = request.head_dim as u64;
    let mut rope_dim = request.rope_dim as u64;
    let mut rope_theta = request.rope_theta;
    let mut epsilon = request.epsilon;
    let mut numeric_policy = request.numeric_policy;
    let mut use_supplied_rotary = 0u32;
    let mut rotary = Qwen35RotaryCoefficients {
        cosine: [0.0; QWEN35_ROPE_DIM / 2],
        sine: [0.0; QWEN35_ROPE_DIM / 2],
    };

    let kv_values_per_row = request
        .kv_heads
        .checked_mul(request.head_dim)
        .ok_or(Qwen35FullAttentionRuntimeError::InvalidGeometry)?;
    let mut append_launch_count = 0u32;
    for row_start in
        (0..request.rows).step_by(QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_APPEND_ROWS_PER_LAUNCH)
    {
        let group_rows = request
            .rows
            .saturating_sub(row_start)
            .min(QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_APPEND_ROWS_PER_LAUNCH);
        let kv_offset = row_start
            .checked_mul(kv_values_per_row)
            .ok_or(Qwen35FullAttentionRuntimeError::InvalidGeometry)?;
        let mut group_k = k.wrapping_add(kv_offset);
        let mut group_v = v.wrapping_add(kv_offset);
        let mut group_cache_rows_before = cache_rows_before
            .checked_add(row_start as u64)
            .ok_or(Qwen35FullAttentionRuntimeError::InvalidGeometry)?;
        let mut group_rows_u64 = group_rows as u64;
        let mut append_args = [
            (&mut group_k as *mut *const f32).cast::<c_void>(),
            (&mut group_v as *mut *const f32).cast::<c_void>(),
            (&mut k_norm as *mut *const f32).cast::<c_void>(),
            (&mut k_cache as *mut *mut f32).cast::<c_void>(),
            (&mut v_cache as *mut *mut f32).cast::<c_void>(),
            (&mut group_cache_rows_before as *mut u64).cast::<c_void>(),
            (&mut group_rows_u64 as *mut u64).cast::<c_void>(),
            (&mut kv_heads as *mut u64).cast::<c_void>(),
            (&mut head_dim as *mut u64).cast::<c_void>(),
            (&mut rope_dim as *mut u64).cast::<c_void>(),
            (&mut rope_theta as *mut f32).cast::<c_void>(),
            (&mut epsilon as *mut f32).cast::<c_void>(),
        ];
        let append_status = unsafe {
            (driver.launch_kernel)(
                request.append_kv_rows_function_handle as CudaFunction,
                request.kv_heads as u32,
                group_rows as u32,
                1,
                1,
                1,
                1,
                0,
                stream,
                append_args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if append_status != 0 {
            return Err(Qwen35FullAttentionRuntimeError::LaunchFailed {
                stage: "append_kv_rows4_device",
                status: append_status,
            });
        }
        append_launch_count = append_launch_count.saturating_add(1);
    }

    let mut attention_args = [
        (&mut q as *mut *const f32).cast::<c_void>(),
        (&mut canonical_q as *mut *const f32).cast::<c_void>(),
        (&mut q_norm as *mut *const f32).cast::<c_void>(),
        (&mut k_cache as *mut *mut f32).cast::<c_void>(),
        (&mut v_cache as *mut *mut f32).cast::<c_void>(),
        (&mut output as *mut *mut f32).cast::<c_void>(),
        (&mut cache_rows_before as *mut u64).cast::<c_void>(),
        (&mut rows as *mut u64).cast::<c_void>(),
        (&mut heads as *mut u64).cast::<c_void>(),
        (&mut kv_heads as *mut u64).cast::<c_void>(),
        (&mut head_dim as *mut u64).cast::<c_void>(),
        (&mut rope_dim as *mut u64).cast::<c_void>(),
        (&mut rope_theta as *mut f32).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
        (&mut numeric_policy as *mut u32).cast::<c_void>(),
    ];
    let mut warp24_attention_args = [
        attention_args[0],
        attention_args[1],
        attention_args[2],
        attention_args[3],
        attention_args[4],
        attention_args[5],
        attention_args[6],
        attention_args[7],
        attention_args[8],
        attention_args[9],
        attention_args[10],
        attention_args[11],
        attention_args[12],
        attention_args[13],
        attention_args[14],
        (&mut use_supplied_rotary as *mut u32).cast::<c_void>(),
        (&mut rotary as *mut Qwen35RotaryCoefficients).cast::<c_void>(),
    ];
    let attention_args_ptr = if request.threads == 768 {
        warp24_attention_args.as_mut_ptr()
    } else {
        attention_args.as_mut_ptr()
    };
    let attention_status = unsafe {
        (driver.launch_kernel)(
            request.attention_function_handle as CudaFunction,
            attention_grid_x,
            request
                .rows
                .div_ceil(request.attention_query_rows_per_block) as u32,
            1,
            request.threads,
            1,
            1,
            0,
            stream,
            attention_args_ptr,
            std::ptr::null_mut(),
        )
    };
    if attention_status != 0 {
        return Err(Qwen35FullAttentionRuntimeError::LaunchFailed {
            stage: "attention_rows4_device_segmented",
            status: attention_status,
        });
    }
    let _ = request.label;
    let mut result = receipt(
        "append_and_attention_rows4_device_segmented",
        started,
        request.cache_rows_before + request.rows,
    );
    result.launch_count = append_launch_count.saturating_add(1);
    Ok(result)
}

fn launch_full_attention(
    request: Qwen35FullAttentionSourceOrderRequest<'_>,
    supplied_rotary: Option<Qwen35RotaryCoefficients>,
    grouped_grid_blocks: Option<u32>,
) -> Result<Qwen35FullAttentionLaunchReceipt, Qwen35FullAttentionRuntimeError> {
    request.validate()?;
    let segmented_warp24 = request.threads == 768;
    let exact_source_order = supplied_rotary.is_some() && !segmented_warp24;
    if supplied_rotary.is_some() && !matches!(request.threads, 256 | 768) {
        return Err(Qwen35FullAttentionRuntimeError::InvalidGeometry);
    }
    let driver = driver_api()?;
    let started = Instant::now();
    let stream = request.stream_address as usize as CudaStream;
    let mut q = request.q_device_address as usize as *const f32;
    let mut canonical_q: *const f32 = std::ptr::null();
    let mut q_norm = request.q_norm_device_address as usize as *const f32;
    let mut k_cache = request.k_cache_device_address as usize as *const f32;
    let mut v_cache = request.v_cache_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut cache_rows_before = request.cache_rows_before as u64;
    let mut one_row = 1u64;
    let mut heads = request.heads as u64;
    let mut kv_heads = request.kv_heads as u64;
    let mut head_dim = request.head_dim as u64;
    let mut rope_dim = request.rope_dim as u64;
    let mut rope_theta = request.rope_theta;
    let mut epsilon = request.epsilon;
    let mut numeric_policy = request.numeric_policy;
    let mut rotary = supplied_rotary.unwrap_or(Qwen35RotaryCoefficients {
        cosine: [0.0; QWEN35_ROPE_DIM / 2],
        sine: [0.0; QWEN35_ROPE_DIM / 2],
    });
    let mut use_supplied_rotary = u32::from(supplied_rotary.is_some());
    let dynamic_shared_bytes = if exact_source_order {
        request
            .head_dim
            .checked_add(request.cache_rows_before.saturating_add(1))
            .and_then(|values| values.checked_add(request.threads as usize))
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .and_then(|bytes| u32::try_from(bytes).ok())
            .ok_or(Qwen35FullAttentionRuntimeError::InvalidGeometry)?
    } else {
        0
    };
    let mut base_args = [
        (&mut q as *mut *const f32).cast::<c_void>(),
        (&mut canonical_q as *mut *const f32).cast::<c_void>(),
        (&mut q_norm as *mut *const f32).cast::<c_void>(),
        (&mut k_cache as *mut *const f32).cast::<c_void>(),
        (&mut v_cache as *mut *const f32).cast::<c_void>(),
        (&mut output as *mut *mut f32).cast::<c_void>(),
        (&mut cache_rows_before as *mut u64).cast::<c_void>(),
        (&mut one_row as *mut u64).cast::<c_void>(),
        (&mut heads as *mut u64).cast::<c_void>(),
        (&mut kv_heads as *mut u64).cast::<c_void>(),
        (&mut head_dim as *mut u64).cast::<c_void>(),
        (&mut rope_dim as *mut u64).cast::<c_void>(),
        (&mut rope_theta as *mut f32).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
        (&mut numeric_policy as *mut u32).cast::<c_void>(),
    ];
    let mut exact_args = [
        base_args[0],
        base_args[1],
        base_args[2],
        base_args[3],
        base_args[4],
        base_args[5],
        base_args[6],
        base_args[7],
        base_args[8],
        base_args[9],
        base_args[10],
        base_args[11],
        base_args[12],
        base_args[13],
        base_args[14],
        (&mut rotary as *mut Qwen35RotaryCoefficients).cast::<c_void>(),
    ];
    let mut segmented_args = [
        base_args[0],
        base_args[1],
        base_args[2],
        base_args[3],
        base_args[4],
        base_args[5],
        base_args[6],
        base_args[7],
        base_args[8],
        base_args[9],
        base_args[10],
        base_args[11],
        base_args[12],
        base_args[13],
        base_args[14],
        (&mut use_supplied_rotary as *mut u32).cast::<c_void>(),
        (&mut rotary as *mut Qwen35RotaryCoefficients).cast::<c_void>(),
    ];
    let args = if segmented_warp24 {
        segmented_args.as_mut_ptr()
    } else if exact_source_order {
        exact_args.as_mut_ptr()
    } else {
        base_args.as_mut_ptr()
    };
    let status = unsafe {
        (driver.launch_kernel)(
            request.attention_function_handle as CudaFunction,
            grouped_grid_blocks.unwrap_or(request.heads as u32),
            1,
            1,
            request.threads,
            1,
            1,
            dynamic_shared_bytes,
            stream,
            args,
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(Qwen35FullAttentionRuntimeError::LaunchFailed {
            stage: if exact_source_order {
                "exact_source_order_attention"
            } else if grouped_grid_blocks.is_some() {
                "segmented_grouped_attention"
            } else {
                "segmented_attention"
            },
            status,
        });
    }
    let _ = request.label;
    Ok(receipt(
        if exact_source_order {
            "exact_source_order_attention"
        } else if grouped_grid_blocks.is_some() {
            "segmented_grouped_attention"
        } else {
            "segmented_attention"
        },
        started,
        request.cache_rows_before + 1,
    ))
}

fn receipt(
    stage: &'static str,
    started: Instant,
    cache_rows_after: usize,
) -> Qwen35FullAttentionLaunchReceipt {
    Qwen35FullAttentionLaunchReceipt {
        schema_version: "lokai.qwen35_full_attention_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::qwen35_full_attention_runtime",
        stage,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        launch_count: 1,
        cache_rows_after,
        completion_deferred_to_caller: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn append() -> Qwen35FullAttentionAppendRequest<'static> {
        Qwen35FullAttentionAppendRequest {
            append_kv_function_handle: 1,
            k_device_address: 2,
            v_device_address: 3,
            k_norm_device_address: 4,
            k_cache_device_address: 5,
            v_cache_device_address: 6,
            cache_rows_before: 31,
            kv_heads: 4,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000.0,
            epsilon: 1.0e-6,
            stream_address: 7,
            label: "test",
        }
    }

    fn source_order() -> Qwen35FullAttentionSourceOrderRequest<'static> {
        Qwen35FullAttentionSourceOrderRequest {
            attention_function_handle: 1,
            q_device_address: 2,
            q_norm_device_address: 3,
            k_cache_device_address: 4,
            v_cache_device_address: 5,
            output_device_address: 6,
            cache_rows_before: 31,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000.0,
            epsilon: 1.0e-6,
            threads: 768,
            numeric_policy: 0,
            stream_address: 7,
            label: "test",
        }
    }

    fn rows4() -> Qwen35FullAttentionRows4Request<'static> {
        Qwen35FullAttentionRows4Request {
            append_kv_rows_function_handle: 1,
            attention_function_handle: 2,
            q_device_address: 3,
            k_device_address: 4,
            v_device_address: 5,
            q_norm_device_address: 6,
            k_norm_device_address: 7,
            k_cache_device_address: 8,
            v_cache_device_address: 9,
            output_device_address: 10,
            cache_rows_before: 31,
            rows: 4,
            heads: 24,
            kv_heads: 4,
            attention_group_heads: 1,
            attention_query_rows_per_block: 1,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000.0,
            epsilon: 1.0e-6,
            threads: 256,
            numeric_policy: QWEN35_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF,
            stream_address: 11,
            label: "test_rows4",
        }
    }

    #[test]
    fn exact_qwen35_geometry_is_accepted_before_driver_use() {
        assert_eq!(append().validate(), Ok(()));
        assert_eq!(source_order().validate(), Ok(()));
        assert_eq!(rows4().validate(), Ok(()));
    }

    #[test]
    fn supplied_rows4_rotary_requires_four_complete_finite_rows() {
        let cosine = vec![1.0f32; 4 * 32];
        let sine = vec![0.0f32; 4 * 32];
        let bound = Qwen35RotaryCoefficientRows4::bind(&cosine, &sine).unwrap();
        assert_eq!(bound.rows[3].cosine, [1.0; 32]);
        assert_eq!(bound.rows[3].sine, [0.0; 32]);

        assert!(matches!(
            Qwen35RotaryCoefficientRows4::bind(&cosine[..127], &sine),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        ));
        let mut nonfinite = sine;
        nonfinite[95] = f32::NAN;
        assert!(matches!(
            Qwen35RotaryCoefficientRows4::bind(&cosine, &nonfinite),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        ));
    }

    #[test]
    fn device_segmented_full_attention_admits_prompt_tiles_and_known_thread_shapes() {
        assert_eq!(
            qwen35_device_segmented_full_attention_launch_count(256),
            Some(2)
        );
        assert_eq!(
            qwen35_device_segmented_full_attention_launch_count(257),
            Some(3)
        );
        assert_eq!(qwen35_device_segmented_full_attention_launch_count(0), None);
        assert_eq!(
            256usize.div_ceil(QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_APPEND_ROWS_PER_LAUNCH),
            1
        );
        assert_eq!(
            257usize.div_ceil(QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_APPEND_ROWS_PER_LAUNCH),
            2
        );
        for rows in [1, 4, 256, QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_MAX_ROWS] {
            let mut value = rows4();
            value.rows = rows;
            assert_eq!(value.validate(), Ok(()));
            value.threads = 768;
            assert_eq!(value.validate(), Ok(()));
        }
        for rows in [0, QWEN35_DEVICE_SEGMENTED_FULL_ATTENTION_MAX_ROWS + 1] {
            let mut value = rows4();
            value.rows = rows;
            assert_eq!(
                value.validate(),
                Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
            );
        }
        let mut value = rows4();
        value.threads = 512;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        );
        value = rows4();
        value.attention_group_heads = 3;
        value.threads = 256;
        assert_eq!(value.validate(), Ok(()));
        assert_eq!(segmented_attention_grid_x(24, 4, 3, 256), Some(8));
        value.attention_group_heads = 2;
        assert_eq!(value.validate(), Ok(()));
        assert_eq!(segmented_attention_grid_x(24, 4, 2, 256), Some(12));
        value.attention_query_rows_per_block = 2;
        assert_eq!(value.validate(), Ok(()));
        value.attention_group_heads = 3;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        );
        value.attention_group_heads = 2;
        value.threads = 768;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        );
        value.threads = 256;
        value.attention_query_rows_per_block = 3;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        );
        value.attention_query_rows_per_block = 1;
        value.attention_group_heads = 4;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        );
        value = rows4();
        value.attention_function_handle = 0;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        );
    }

    #[test]
    fn malformed_rows_threads_and_stream_fail_closed() {
        let mut value = append();
        value.cache_rows_before = QWEN35_MAX_ROWS;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        );
        let mut value = source_order();
        value.threads = 384;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
        );
        value = source_order();
        value.stream_address = 0;
        assert_eq!(
            value.validate(),
            Err(Qwen35FullAttentionRuntimeError::InvalidPointer)
        );
    }

    #[test]
    fn implemented_exponential_policies_are_admitted_and_unknown_bits_fail_closed() {
        for numeric_policy in [
            QWEN35_FULL_ATTENTION_NUMERIC_POLICY_CUDA_EXPF,
            QWEN35_FULL_ATTENTION_NUMERIC_POLICY_F64_EXPF_CAST_F32,
            QWEN35_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF,
            QWEN35_FULL_ATTENTION_NUMERIC_POLICY_SOURCE_PARALLEL_DOT,
            QWEN35_FULL_ATTENTION_NUMERIC_POLICY_F64_EXPF_CAST_F32
                | QWEN35_FULL_ATTENTION_NUMERIC_POLICY_SOURCE_PARALLEL_DOT,
            QWEN35_FULL_ATTENTION_NUMERIC_POLICY_HOST_PARITY_EXPF
                | QWEN35_FULL_ATTENTION_NUMERIC_POLICY_SOURCE_PARALLEL_DOT,
        ] {
            let mut value = source_order();
            value.numeric_policy = numeric_policy;
            assert_eq!(value.validate(), Ok(()));
        }

        for numeric_policy in [1, 3, 6, 8, u32::MAX] {
            let mut value = source_order();
            value.numeric_policy = numeric_policy;
            assert_eq!(
                value.validate(),
                Err(Qwen35FullAttentionRuntimeError::InvalidGeometry)
            );
        }
    }

    #[test]
    fn grouped_query_grid_reuses_each_kv_head_without_idle_ctas() {
        assert_eq!(grouped_query_grid_blocks(24, 4, 2), Some(12));
        assert_eq!(grouped_query_grid_blocks(24, 4, 3), Some(8));
        assert_eq!(grouped_query_grid_blocks(24, 4, 1), None);
        assert_eq!(grouped_query_grid_blocks(24, 0, 2), None);
        assert_eq!(grouped_query_grid_blocks(24, 5, 2), None);
    }
}
