//! CUDA-owned pointwise launch lifecycle for resident model-body activations.
//!
//! Callers retain kernel-module discovery and model policy. This layer owns
//! pointer/shape validation, CUDA argument packing, ordered submission, launch
//! errors, and backend-local execution receipts.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_uint, c_void};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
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

#[derive(Clone, Copy)]
struct DriverApi {
    _handle: usize,
    launch_kernel: CuLaunchKernel,
}

unsafe impl Send for DriverApi {}
unsafe impl Sync for DriverApi {}

static DRIVER: OnceLock<Result<DriverApi, String>> = OnceLock::new();
static ACT_MUL_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static ACT_MUL_SUCCESSES: AtomicU64 = AtomicU64::new(0);
static ACT_MUL_FAILURES: AtomicU64 = AtomicU64::new(0);
static ADD_SCALED_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static ADD_SCALED_SUCCESSES: AtomicU64 = AtomicU64::new(0);
static ADD_SCALED_FAILURES: AtomicU64 = AtomicU64::new(0);
static RMSNORM_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static RMSNORM_SUCCESSES: AtomicU64 = AtomicU64::new(0);
static RMSNORM_FAILURES: AtomicU64 = AtomicU64::new(0);
static RESIDUAL_RMSNORM_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static RESIDUAL_RMSNORM_SUCCESSES: AtomicU64 = AtomicU64::new(0);
static RESIDUAL_RMSNORM_FAILURES: AtomicU64 = AtomicU64::new(0);
static LAUNCH_ELAPSED_US: AtomicU64 = AtomicU64::new(0);

fn driver_api() -> Result<DriverApi, CudaPointwiseRuntimeError> {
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
        .map_err(CudaPointwiseRuntimeError::DriverUnavailable)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaFfnActivation {
    Silu,
    GeluTanh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaFfnActMulRequest<'a> {
    pub function_handle: usize,
    pub gate_device_address: u64,
    pub up_device_address: u64,
    pub output_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub activation: CudaFfnActivation,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaFfnActMulBf16Request<'a> {
    pub function_handle: usize,
    pub gate_device_address: u64,
    pub up_device_address: u64,
    pub output_bf16_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaMtpPromptAttentionRequest<'a> {
    pub append_function_handle: usize,
    pub attention_function_handle: usize,
    pub q_device_address: u64,
    pub k_device_address: u64,
    pub v_device_address: u64,
    pub q_norm_weight_device_address: u64,
    pub k_norm_weight_device_address: u64,
    pub rotary_cos_device_address: u64,
    pub rotary_sin_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub output_bf16_device_address: u64,
    pub rows: usize,
    pub prior_rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaMtpPreFcNormConcatRequest<'a> {
    pub function_handle: usize,
    pub embedding_device_address: u64,
    pub hidden_device_address: u64,
    pub embedding_scale_device_address: u64,
    pub hidden_scale_device_address: u64,
    pub output_bf16_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaMtpRmsNormBf16Request<'a> {
    pub function_handle: usize,
    pub input_device_address: u64,
    pub scale_device_address: u64,
    pub output_bf16_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaMtpResidualRmsNormRequest<'a> {
    pub function_handle: usize,
    pub left_device_address: u64,
    pub right_device_address: u64,
    pub scale_device_address: u64,
    pub residual_device_address: u64,
    pub output_device_address: u64,
    pub output_bf16: bool,
    pub rows: usize,
    pub cols: usize,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaResidentAddScaledRequest<'a> {
    pub function_handle: usize,
    pub lhs_device_address: u64,
    pub rhs_device_address: u64,
    pub output_device_address: u64,
    pub total: usize,
    pub scale: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaRmsNormRequest<'a> {
    pub function_handle: usize,
    pub input_device_address: u64,
    pub scale_device_address: u64,
    pub output_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaRmsNormQ8Request<'a> {
    pub function_handle: usize,
    pub input_device_address: u64,
    pub scale_device_address: u64,
    pub output_device_address: u64,
    pub q8_values_device_address: u64,
    pub q8_scales_device_address: u64,
    pub q8_capacity_values: usize,
    pub rows: usize,
    pub cols: usize,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaResidualRmsNormPairRequest<'a> {
    pub function_handle: usize,
    pub current_device_address: u64,
    pub residual_device_address: u64,
    pub scale_device_address: u64,
    pub output_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub residual_scale: f32,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaResidualRmsNormQ8PairRequest<'a> {
    pub function_handle: usize,
    pub current_device_address: u64,
    pub residual_device_address: u64,
    pub scale_device_address: u64,
    pub output_device_address: u64,
    pub q8_values_device_address: u64,
    pub q8_scales_device_address: u64,
    pub q8_capacity_values: usize,
    pub rows: usize,
    pub cols: usize,
    pub residual_scale: f32,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPointwiseLaunchReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub operation: &'static str,
    pub elapsed_us: u64,
    pub launch_count: u32,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaPointwiseRuntimeStats {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub act_mul_attempts: u64,
    pub act_mul_successes: u64,
    pub act_mul_failures: u64,
    pub add_scaled_attempts: u64,
    pub add_scaled_successes: u64,
    pub add_scaled_failures: u64,
    pub rmsnorm_attempts: u64,
    pub rmsnorm_successes: u64,
    pub rmsnorm_failures: u64,
    pub residual_rmsnorm_attempts: u64,
    pub residual_rmsnorm_successes: u64,
    pub residual_rmsnorm_failures: u64,
    pub launch_elapsed_us: u64,
}

pub fn stats_snapshot() -> CudaPointwiseRuntimeStats {
    CudaPointwiseRuntimeStats {
        schema_version: "lokai.cuda_pointwise_runtime_stats.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        act_mul_attempts: ACT_MUL_ATTEMPTS.load(Ordering::Relaxed),
        act_mul_successes: ACT_MUL_SUCCESSES.load(Ordering::Relaxed),
        act_mul_failures: ACT_MUL_FAILURES.load(Ordering::Relaxed),
        add_scaled_attempts: ADD_SCALED_ATTEMPTS.load(Ordering::Relaxed),
        add_scaled_successes: ADD_SCALED_SUCCESSES.load(Ordering::Relaxed),
        add_scaled_failures: ADD_SCALED_FAILURES.load(Ordering::Relaxed),
        rmsnorm_attempts: RMSNORM_ATTEMPTS.load(Ordering::Relaxed),
        rmsnorm_successes: RMSNORM_SUCCESSES.load(Ordering::Relaxed),
        rmsnorm_failures: RMSNORM_FAILURES.load(Ordering::Relaxed),
        residual_rmsnorm_attempts: RESIDUAL_RMSNORM_ATTEMPTS.load(Ordering::Relaxed),
        residual_rmsnorm_successes: RESIDUAL_RMSNORM_SUCCESSES.load(Ordering::Relaxed),
        residual_rmsnorm_failures: RESIDUAL_RMSNORM_FAILURES.load(Ordering::Relaxed),
        launch_elapsed_us: LAUNCH_ELAPSED_US.load(Ordering::Relaxed),
    }
}

pub fn stats_reset() {
    ACT_MUL_ATTEMPTS.store(0, Ordering::Relaxed);
    ACT_MUL_SUCCESSES.store(0, Ordering::Relaxed);
    ACT_MUL_FAILURES.store(0, Ordering::Relaxed);
    ADD_SCALED_ATTEMPTS.store(0, Ordering::Relaxed);
    ADD_SCALED_SUCCESSES.store(0, Ordering::Relaxed);
    ADD_SCALED_FAILURES.store(0, Ordering::Relaxed);
    RMSNORM_ATTEMPTS.store(0, Ordering::Relaxed);
    RMSNORM_SUCCESSES.store(0, Ordering::Relaxed);
    RMSNORM_FAILURES.store(0, Ordering::Relaxed);
    RESIDUAL_RMSNORM_ATTEMPTS.store(0, Ordering::Relaxed);
    RESIDUAL_RMSNORM_SUCCESSES.store(0, Ordering::Relaxed);
    RESIDUAL_RMSNORM_FAILURES.store(0, Ordering::Relaxed);
    LAUNCH_ELAPSED_US.store(0, Ordering::Relaxed);
}

#[derive(Clone, Debug, PartialEq)]
pub enum CudaPointwiseRuntimeError {
    EmptyLabel,
    NullDeviceAddress(&'static str),
    EmptyShape,
    InvalidQ8Shape,
    Q8ScratchTooSmall {
        required: usize,
        available: usize,
    },
    NonFiniteScale,
    NonFiniteEpsilon,
    MissingFunction,
    GridOverflow,
    DriverUnavailable(String),
    LaunchFailed {
        operation: &'static str,
        status: i32,
    },
}

impl fmt::Display for CudaPointwiseRuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for CudaPointwiseRuntimeError {}

fn checked_address(address: u64, name: &'static str) -> Result<usize, CudaPointwiseRuntimeError> {
    if address == 0 {
        return Err(CudaPointwiseRuntimeError::NullDeviceAddress(name));
    }
    usize::try_from(address).map_err(|_| CudaPointwiseRuntimeError::GridOverflow)
}

fn checked_grid(value: usize, block: u32) -> Result<u32, CudaPointwiseRuntimeError> {
    let value = u64::try_from(value).map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let grid = value.div_ceil(u64::from(block)).clamp(1, 65_535);
    u32::try_from(grid).map_err(|_| CudaPointwiseRuntimeError::GridOverflow)
}

pub fn launch_ffn_activation_multiply(
    request: CudaFfnActMulRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    ACT_MUL_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_ffn_activation_multiply_inner(request);
    match &result {
        Ok(receipt) => {
            ACT_MUL_SUCCESSES.fetch_add(1, Ordering::Relaxed);
            LAUNCH_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
        }
        Err(_) => {
            ACT_MUL_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

pub fn launch_ffn_activation_multiply_bf16(
    request: CudaFfnActMulBf16Request<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    ACT_MUL_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_ffn_activation_multiply_bf16_inner(request);
    match &result {
        Ok(receipt) => {
            ACT_MUL_SUCCESSES.fetch_add(1, Ordering::Relaxed);
            LAUNCH_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
        }
        Err(_) => {
            ACT_MUL_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

fn launch_ffn_activation_multiply_bf16_inner(
    request: CudaFfnActMulBf16Request<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    checked_address(request.gate_device_address, "gate")?;
    checked_address(request.up_device_address, "up")?;
    checked_address(request.output_bf16_device_address, "output_bf16")?;
    checked_address(request.stream_address, "stream")?;
    let driver = driver_api()?;
    let mut gate = request.gate_device_address as usize as *const f32;
    let mut up = request.up_device_address as usize as *const f32;
    let mut output = request.output_bf16_device_address as usize as *mut u16;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut gate_s0 = request.cols as u64;
    let mut gate_s1 = 1u64;
    let mut up_s0 = request.cols as u64;
    let mut up_s1 = 1u64;
    let mut output_s0 = request.cols as u64;
    let mut output_s1 = 1u64;
    let mut args = [
        (&mut gate as *mut *const f32).cast(),
        (&mut up as *mut *const f32).cast(),
        (&mut output as *mut *mut u16).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut gate_s0 as *mut u64).cast(),
        (&mut gate_s1 as *mut u64).cast(),
        (&mut up_s0 as *mut u64).cast(),
        (&mut up_s1 as *mut u64).cast(),
        (&mut output_s0 as *mut u64).cast(),
        (&mut output_s1 as *mut u64).cast(),
    ];
    let block = 256u32;
    let grid_x = checked_grid(request.cols, block)?;
    let grid_y = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            grid_y,
            1,
            block,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "ffn_activation_multiply_bf16",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "silu_multiply_bf16_rne",
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

pub fn launch_mtp_prompt_attention(
    request: CudaMtpPromptAttentionRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.append_function_handle == 0 || request.attention_function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0
        || request.rows > 256
        || request.prior_rows.saturating_add(request.rows) > 256
        || request.heads != 24
        || request.kv_heads != 4
        || request.head_dim != 256
        || request.rope_dim != 64
    {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if !request.epsilon.is_finite() || request.epsilon <= 0.0 {
        return Err(CudaPointwiseRuntimeError::NonFiniteEpsilon);
    }
    for (address, label) in [
        (request.q_device_address, "q"),
        (request.k_device_address, "k"),
        (request.v_device_address, "v"),
        (request.q_norm_weight_device_address, "q_norm_weight"),
        (request.k_norm_weight_device_address, "k_norm_weight"),
        (request.rotary_cos_device_address, "rotary_cos"),
        (request.rotary_sin_device_address, "rotary_sin"),
        (request.k_cache_device_address, "k_cache"),
        (request.v_cache_device_address, "v_cache"),
        (request.output_bf16_device_address, "output_bf16"),
        (request.stream_address, "stream"),
    ] {
        checked_address(address, label)?;
    }
    let driver = driver_api()?;
    let stream = request.stream_address as usize as CudaStream;
    let mut k = request.k_device_address as usize as *const f32;
    let mut v = request.v_device_address as usize as *const f32;
    let mut k_norm = request.k_norm_weight_device_address as usize as *const f32;
    let mut rotary_cos = request.rotary_cos_device_address as usize as *const f32;
    let mut rotary_sin = request.rotary_sin_device_address as usize as *const f32;
    let mut k_cache = request.k_cache_device_address as usize as *mut f32;
    let mut v_cache = request.v_cache_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut kv_heads = request.kv_heads as u64;
    let mut head_dim = request.head_dim as u64;
    let mut rope_dim = request.rope_dim as u64;
    let mut prior_rows = request.prior_rows as u64;
    let mut epsilon = request.epsilon;
    let mut append_args = [
        (&mut k as *mut *const f32).cast(),
        (&mut v as *mut *const f32).cast(),
        (&mut k_norm as *mut *const f32).cast(),
        (&mut rotary_cos as *mut *const f32).cast(),
        (&mut rotary_sin as *mut *const f32).cast(),
        (&mut k_cache as *mut *mut f32).cast(),
        (&mut v_cache as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut kv_heads as *mut u64).cast(),
        (&mut head_dim as *mut u64).cast(),
        (&mut rope_dim as *mut u64).cast(),
        (&mut prior_rows as *mut u64).cast(),
        (&mut epsilon as *mut f32).cast(),
    ];
    let started = Instant::now();
    let append_status = unsafe {
        (driver.launch_kernel)(
            request.append_function_handle as CudaFunction,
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
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "mtp_append_kv_rows_host_rotary",
            status: append_status,
        });
    }

    let mut q = request.q_device_address as usize as *const f32;
    let mut q_norm = request.q_norm_weight_device_address as usize as *const f32;
    let mut output = request.output_bf16_device_address as usize as *mut u16;
    let mut heads = request.heads as u64;
    let mut attention_args = [
        (&mut q as *mut *const f32).cast(),
        (&mut q_norm as *mut *const f32).cast(),
        (&mut rotary_cos as *mut *const f32).cast(),
        (&mut rotary_sin as *mut *const f32).cast(),
        (&mut k_cache as *mut *mut f32).cast(),
        (&mut v_cache as *mut *mut f32).cast(),
        (&mut output as *mut *mut u16).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut heads as *mut u64).cast(),
        (&mut kv_heads as *mut u64).cast(),
        (&mut head_dim as *mut u64).cast(),
        (&mut rope_dim as *mut u64).cast(),
        (&mut prior_rows as *mut u64).cast(),
        (&mut epsilon as *mut f32).cast(),
    ];
    let attention_status = unsafe {
        (driver.launch_kernel)(
            request.attention_function_handle as CudaFunction,
            request.heads as u32,
            request.rows as u32,
            1,
            1,
            1,
            1,
            0,
            stream,
            attention_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if attention_status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "mtp_attention_rows_host_parity_bf16",
            status: attention_status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "mtp_prompt_attention_host_parity_bf16",
        elapsed_us: started.elapsed().as_micros() as u64,
        launch_count: 2,
        completion_deferred_to_caller: true,
    })
}

pub fn launch_mtp_prefc_norm_concat(
    request: CudaMtpPreFcNormConcatRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if !request.epsilon.is_finite() || request.epsilon <= 0.0 {
        return Err(CudaPointwiseRuntimeError::NonFiniteEpsilon);
    }
    for (address, label) in [
        (request.embedding_device_address, "embedding"),
        (request.hidden_device_address, "hidden"),
        (request.embedding_scale_device_address, "embedding_scale"),
        (request.hidden_scale_device_address, "hidden_scale"),
        (request.output_bf16_device_address, "output_bf16"),
        (request.stream_address, "stream"),
    ] {
        checked_address(address, label)?;
    }
    let driver = driver_api()?;
    let mut embedding = request.embedding_device_address as usize as *const f32;
    let mut hidden = request.hidden_device_address as usize as *const f32;
    let mut embedding_scale = request.embedding_scale_device_address as usize as *const f32;
    let mut hidden_scale = request.hidden_scale_device_address as usize as *const f32;
    let mut output = request.output_bf16_device_address as usize as *mut u16;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut epsilon = request.epsilon;
    let mut args = [
        (&mut embedding as *mut *const f32).cast(),
        (&mut hidden as *mut *const f32).cast(),
        (&mut embedding_scale as *mut *const f32).cast(),
        (&mut hidden_scale as *mut *const f32).cast(),
        (&mut output as *mut *mut u16).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut epsilon as *mut f32).cast(),
    ];
    let grid_x = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            1,
            1,
            256,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "mtp_prefc_norm_concat_host_parity_bf16",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "mtp_prefc_norm_concat_host_parity_bf16",
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

pub fn launch_mtp_rmsnorm_bf16(
    request: CudaMtpRmsNormBf16Request<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if !request.epsilon.is_finite() || request.epsilon <= 0.0 {
        return Err(CudaPointwiseRuntimeError::NonFiniteEpsilon);
    }
    for (address, label) in [
        (request.input_device_address, "input"),
        (request.scale_device_address, "scale"),
        (request.output_bf16_device_address, "output_bf16"),
        (request.stream_address, "stream"),
    ] {
        checked_address(address, label)?;
    }
    let driver = driver_api()?;
    let mut input = request.input_device_address as usize as *const f32;
    let mut scale = request.scale_device_address as usize as *const f32;
    let mut output = request.output_bf16_device_address as usize as *mut u16;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut epsilon = request.epsilon;
    let mut args = [
        (&mut input as *mut *const f32).cast(),
        (&mut scale as *mut *const f32).cast(),
        (&mut output as *mut *mut u16).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut epsilon as *mut f32).cast(),
    ];
    let grid_x = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            1,
            1,
            256,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "mtp_rmsnorm_host_parity_bf16",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "mtp_rmsnorm_host_parity_bf16",
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

pub fn launch_mtp_residual_rmsnorm(
    request: CudaMtpResidualRmsNormRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if !request.epsilon.is_finite() || request.epsilon <= 0.0 {
        return Err(CudaPointwiseRuntimeError::NonFiniteEpsilon);
    }
    for (address, label) in [
        (request.left_device_address, "left"),
        (request.right_device_address, "right"),
        (request.scale_device_address, "scale"),
        (request.residual_device_address, "residual"),
        (request.output_device_address, "output"),
        (request.stream_address, "stream"),
    ] {
        checked_address(address, label)?;
    }
    let driver = driver_api()?;
    let mut left = request.left_device_address as usize as *const f32;
    let mut right = request.right_device_address as usize as *const f32;
    let mut scale = request.scale_device_address as usize as *const f32;
    let mut residual = request.residual_device_address as usize as *mut f32;
    let mut output = request.output_device_address as usize as *mut c_void;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut epsilon = request.epsilon;
    let mut args = [
        (&mut left as *mut *const f32).cast(),
        (&mut right as *mut *const f32).cast(),
        (&mut scale as *mut *const f32).cast(),
        (&mut residual as *mut *mut f32).cast(),
        (&mut output as *mut *mut c_void).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut epsilon as *mut f32).cast(),
    ];
    let grid_x = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let operation = if request.output_bf16 {
        "mtp_residual_rmsnorm_host_parity_bf16"
    } else {
        "mtp_residual_rmsnorm_host_parity_f32"
    };
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            1,
            1,
            256,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed { operation, status });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation,
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

fn launch_ffn_activation_multiply_inner(
    request: CudaFfnActMulRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    checked_address(request.gate_device_address, "gate")?;
    checked_address(request.up_device_address, "up")?;
    checked_address(request.output_device_address, "output")?;
    let driver = driver_api()?;
    let mut gate = request.gate_device_address as usize as *const f32;
    let mut up = request.up_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut gate_s0 = request.cols as u64;
    let mut gate_s1 = 1u64;
    let mut up_s0 = request.cols as u64;
    let mut up_s1 = 1u64;
    let mut output_s0 = request.cols as u64;
    let mut output_s1 = 1u64;
    let mut args = [
        (&mut gate as *mut *const f32).cast(),
        (&mut up as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut gate_s0 as *mut u64).cast(),
        (&mut gate_s1 as *mut u64).cast(),
        (&mut up_s0 as *mut u64).cast(),
        (&mut up_s1 as *mut u64).cast(),
        (&mut output_s0 as *mut u64).cast(),
        (&mut output_s1 as *mut u64).cast(),
    ];
    let block = 256u32;
    let grid_x = checked_grid(request.cols, block)?;
    let grid_y = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            grid_y,
            1,
            block,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "ffn_activation_multiply",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: match request.activation {
            CudaFfnActivation::Silu => "silu_multiply",
            CudaFfnActivation::GeluTanh => "gelu_tanh_multiply",
        },
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

pub fn launch_resident_f32_add_scaled(
    request: CudaResidentAddScaledRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    ADD_SCALED_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_resident_f32_add_scaled_inner(request);
    match &result {
        Ok(receipt) => record_external_add_scaled_execution(receipt),
        Err(_) => {
            ADD_SCALED_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

pub fn launch_rms_norm(
    request: CudaRmsNormRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    RMSNORM_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_rms_norm_inner(request);
    match &result {
        Ok(receipt) => {
            RMSNORM_SUCCESSES.fetch_add(1, Ordering::Relaxed);
            LAUNCH_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
        }
        Err(_) => {
            RMSNORM_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

pub fn launch_rms_norm_q8(
    request: CudaRmsNormQ8Request<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    RMSNORM_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_rms_norm_q8_inner(request);
    match &result {
        Ok(receipt) => {
            RMSNORM_SUCCESSES.fetch_add(1, Ordering::Relaxed);
            LAUNCH_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
        }
        Err(_) => {
            RMSNORM_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

fn launch_rms_norm_q8_inner(
    request: CudaRmsNormQ8Request<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if request.cols % 32 != 0 {
        return Err(CudaPointwiseRuntimeError::InvalidQ8Shape);
    }
    let required = request
        .rows
        .checked_mul(request.cols)
        .ok_or(CudaPointwiseRuntimeError::GridOverflow)?;
    if request.q8_capacity_values < required {
        return Err(CudaPointwiseRuntimeError::Q8ScratchTooSmall {
            required,
            available: request.q8_capacity_values,
        });
    }
    if !request.epsilon.is_finite() || request.epsilon <= 0.0 {
        return Err(CudaPointwiseRuntimeError::NonFiniteEpsilon);
    }
    checked_address(request.input_device_address, "input")?;
    checked_address(request.scale_device_address, "scale")?;
    checked_address(request.output_device_address, "output")?;
    checked_address(request.q8_values_device_address, "q8_values")?;
    checked_address(request.q8_scales_device_address, "q8_scales")?;

    let driver = driver_api()?;
    let mut input = request.input_device_address as usize as *const f32;
    let mut scale = request.scale_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut q8_values = request.q8_values_device_address as usize as *mut i8;
    let mut q8_scales = request.q8_scales_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut input_s0 = request.cols as u64;
    let mut input_s1 = 1u64;
    let mut scale_rows = 1u64;
    let mut scale_s0 = request.cols as u64;
    let mut scale_s1 = 1u64;
    let mut epsilon = request.epsilon;
    let mut use_scale = 1i32;
    let mut args = [
        (&mut input as *mut *const f32).cast(),
        (&mut scale as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut q8_values as *mut *mut i8).cast(),
        (&mut q8_scales as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut input_s0 as *mut u64).cast(),
        (&mut input_s1 as *mut u64).cast(),
        (&mut scale_rows as *mut u64).cast(),
        (&mut scale_s0 as *mut u64).cast(),
        (&mut scale_s1 as *mut u64).cast(),
        (&mut epsilon as *mut f32).cast(),
        (&mut use_scale as *mut i32).cast(),
    ];
    let grid_x = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            1,
            1,
            1024,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "rms_norm_q8",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "rms_norm_q8",
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

fn launch_rms_norm_inner(
    request: CudaRmsNormRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if !request.epsilon.is_finite() || request.epsilon <= 0.0 {
        return Err(CudaPointwiseRuntimeError::NonFiniteEpsilon);
    }
    checked_address(request.input_device_address, "input")?;
    checked_address(request.scale_device_address, "scale")?;
    checked_address(request.output_device_address, "output")?;

    let driver = driver_api()?;
    let mut input = request.input_device_address as usize as *const f32;
    let mut scale = request.scale_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut input_s0 = request.cols as u64;
    let mut input_s1 = 1u64;
    let mut scale_rows = 1u64;
    let mut scale_s0 = request.cols as u64;
    let mut scale_s1 = 1u64;
    let mut epsilon = request.epsilon;
    let mut use_scale = 1i32;
    let mut args = [
        (&mut input as *mut *const f32).cast(),
        (&mut scale as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut input_s0 as *mut u64).cast(),
        (&mut input_s1 as *mut u64).cast(),
        (&mut scale_rows as *mut u64).cast(),
        (&mut scale_s0 as *mut u64).cast(),
        (&mut scale_s1 as *mut u64).cast(),
        (&mut epsilon as *mut f32).cast(),
        (&mut use_scale as *mut i32).cast(),
    ];
    let block = 256u32;
    let grid_x = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            1,
            1,
            block,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "rms_norm",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "rms_norm",
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

pub fn launch_residual_rmsnorm_pair_inplace(
    request: CudaResidualRmsNormPairRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    RESIDUAL_RMSNORM_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_residual_rmsnorm_pair_inplace_inner(request);
    match &result {
        Ok(receipt) => {
            RESIDUAL_RMSNORM_SUCCESSES.fetch_add(1, Ordering::Relaxed);
            LAUNCH_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
        }
        Err(_) => {
            RESIDUAL_RMSNORM_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

pub fn launch_residual_rmsnorm_q8_pair_inplace(
    request: CudaResidualRmsNormQ8PairRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    RESIDUAL_RMSNORM_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_residual_rmsnorm_q8_pair_inplace_inner(request);
    match &result {
        Ok(receipt) => {
            RESIDUAL_RMSNORM_SUCCESSES.fetch_add(1, Ordering::Relaxed);
            LAUNCH_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
        }
        Err(_) => {
            RESIDUAL_RMSNORM_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

fn launch_residual_rmsnorm_q8_pair_inplace_inner(
    request: CudaResidualRmsNormQ8PairRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if request.cols % 32 != 0 {
        return Err(CudaPointwiseRuntimeError::InvalidQ8Shape);
    }
    let required = request
        .rows
        .checked_mul(request.cols)
        .ok_or(CudaPointwiseRuntimeError::GridOverflow)?;
    if request.q8_capacity_values < required {
        return Err(CudaPointwiseRuntimeError::Q8ScratchTooSmall {
            required,
            available: request.q8_capacity_values,
        });
    }
    if !request.residual_scale.is_finite() {
        return Err(CudaPointwiseRuntimeError::NonFiniteScale);
    }
    if !request.epsilon.is_finite() || request.epsilon <= 0.0 {
        return Err(CudaPointwiseRuntimeError::NonFiniteEpsilon);
    }
    checked_address(request.current_device_address, "current")?;
    checked_address(request.residual_device_address, "residual")?;
    checked_address(request.scale_device_address, "scale")?;
    checked_address(request.output_device_address, "output")?;
    checked_address(request.q8_values_device_address, "q8_values")?;
    checked_address(request.q8_scales_device_address, "q8_scales")?;

    let driver = driver_api()?;
    let mut current = request.current_device_address as usize as *const f32;
    let mut residual = request.residual_device_address as usize as *mut f32;
    let mut scale = request.scale_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut q8_values = request.q8_values_device_address as usize as *mut i8;
    let mut q8_scales = request.q8_scales_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut current_s0 = cols;
    let mut current_s1 = 1u64;
    let mut residual_s0 = cols;
    let mut residual_s1 = 1u64;
    let mut scale_rows = 1u64;
    let mut scale_s0 = cols;
    let mut scale_s1 = 1u64;
    let mut residual_scale = request.residual_scale;
    let mut epsilon = request.epsilon;
    let mut use_scale = 1i32;
    let mut args = [
        (&mut current as *mut *const f32).cast(),
        (&mut residual as *mut *mut f32).cast(),
        (&mut scale as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut q8_values as *mut *mut i8).cast(),
        (&mut q8_scales as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut current_s0 as *mut u64).cast(),
        (&mut current_s1 as *mut u64).cast(),
        (&mut residual_s0 as *mut u64).cast(),
        (&mut residual_s1 as *mut u64).cast(),
        (&mut scale_rows as *mut u64).cast(),
        (&mut scale_s0 as *mut u64).cast(),
        (&mut scale_s1 as *mut u64).cast(),
        (&mut residual_scale as *mut f32).cast(),
        (&mut epsilon as *mut f32).cast(),
        (&mut use_scale as *mut i32).cast(),
    ];
    let grid_x = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            1,
            1,
            1024,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "residual_rmsnorm_q8_pair_inplace",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "residual_rmsnorm_q8_pair_inplace",
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

fn launch_residual_rmsnorm_pair_inplace_inner(
    request: CudaResidualRmsNormPairRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if !request.residual_scale.is_finite() {
        return Err(CudaPointwiseRuntimeError::NonFiniteScale);
    }
    if !request.epsilon.is_finite() || request.epsilon <= 0.0 {
        return Err(CudaPointwiseRuntimeError::NonFiniteEpsilon);
    }
    checked_address(request.current_device_address, "current")?;
    checked_address(request.residual_device_address, "residual")?;
    checked_address(request.scale_device_address, "scale")?;
    checked_address(request.output_device_address, "output")?;

    let driver = driver_api()?;
    let mut current = request.current_device_address as usize as *const f32;
    let mut residual = request.residual_device_address as usize as *mut f32;
    let mut scale = request.scale_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut current_s0 = request.cols as u64;
    let mut current_s1 = 1u64;
    let mut residual_s0 = request.cols as u64;
    let mut residual_s1 = 1u64;
    let mut scale_rows = 1u64;
    let mut scale_s0 = request.cols as u64;
    let mut scale_s1 = 1u64;
    let mut residual_scale = request.residual_scale;
    let mut epsilon = request.epsilon;
    let mut use_scale = 1i32;
    let mut args = [
        (&mut current as *mut *const f32).cast(),
        (&mut residual as *mut *mut f32).cast(),
        (&mut scale as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut current_s0 as *mut u64).cast(),
        (&mut current_s1 as *mut u64).cast(),
        (&mut residual_s0 as *mut u64).cast(),
        (&mut residual_s1 as *mut u64).cast(),
        (&mut scale_rows as *mut u64).cast(),
        (&mut scale_s0 as *mut u64).cast(),
        (&mut scale_s1 as *mut u64).cast(),
        (&mut residual_scale as *mut f32).cast(),
        (&mut epsilon as *mut f32).cast(),
        (&mut use_scale as *mut i32).cast(),
    ];
    let block = 256u32;
    let grid_x = u32::try_from(request.rows.min(65_535))
        .map_err(|_| CudaPointwiseRuntimeError::GridOverflow)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            1,
            1,
            block,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "residual_rmsnorm_pair_inplace",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "residual_rmsnorm_pair_inplace",
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

/// Mirrors an add-scaled launch owned by an independently linked component.
pub fn record_external_add_scaled_execution(receipt: &CudaPointwiseLaunchReceipt) {
    ADD_SCALED_SUCCESSES.fetch_add(1, Ordering::Relaxed);
    LAUNCH_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
}

pub fn record_component_add_scaled_execution(receipt: &CudaPointwiseLaunchReceipt) {
    ADD_SCALED_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    record_external_add_scaled_execution(receipt);
}

fn launch_resident_f32_add_scaled_inner(
    request: CudaResidentAddScaledRequest<'_>,
) -> Result<CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaPointwiseRuntimeError::EmptyLabel);
    }
    if request.function_handle == 0 {
        return Err(CudaPointwiseRuntimeError::MissingFunction);
    }
    if request.total == 0 {
        return Err(CudaPointwiseRuntimeError::EmptyShape);
    }
    if !request.scale.is_finite() {
        return Err(CudaPointwiseRuntimeError::NonFiniteScale);
    }
    checked_address(request.lhs_device_address, "lhs")?;
    checked_address(request.rhs_device_address, "rhs")?;
    checked_address(request.output_device_address, "output")?;
    let driver = driver_api()?;
    let mut lhs = request.lhs_device_address as usize as *const f32;
    let mut rhs = request.rhs_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut total = request.total as u64;
    let mut scale = request.scale;
    let mut args = [
        (&mut lhs as *mut *const f32).cast(),
        (&mut rhs as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut total as *mut u64).cast(),
        (&mut scale as *mut f32).cast(),
    ];
    let block = 256u32;
    let grid_x = checked_grid(request.total, block)?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            request.function_handle as CudaFunction,
            grid_x,
            1,
            1,
            block,
            1,
            1,
            0,
            request.stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    if status != 0 {
        return Err(CudaPointwiseRuntimeError::LaunchFailed {
            operation: "resident_f32_add_scaled",
            status,
        });
    }
    Ok(CudaPointwiseLaunchReceipt {
        schema_version: "lokai.cuda_pointwise_launch_receipt.v1",
        control_owner: "lokai_backend_cuda::pointwise_runtime",
        operation: "resident_f32_add_scaled",
        elapsed_us,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn activation_request() -> CudaFfnActMulRequest<'static> {
        CudaFfnActMulRequest {
            function_handle: 1,
            gate_device_address: 1,
            up_device_address: 2,
            output_device_address: 3,
            rows: 1,
            cols: 128,
            activation: CudaFfnActivation::Silu,
            stream_address: 0,
            label: "test",
        }
    }

    fn activation_bf16_request() -> CudaFfnActMulBf16Request<'static> {
        CudaFfnActMulBf16Request {
            function_handle: 1,
            gate_device_address: 1,
            up_device_address: 2,
            output_bf16_device_address: 3,
            rows: 1,
            cols: 128,
            stream_address: 4,
            label: "test",
        }
    }

    fn residual_request() -> CudaResidentAddScaledRequest<'static> {
        CudaResidentAddScaledRequest {
            function_handle: 1,
            lhs_device_address: 1,
            rhs_device_address: 2,
            output_device_address: 3,
            total: 128,
            scale: 1.0,
            stream_address: 0,
            label: "test",
        }
    }

    fn residual_rmsnorm_request() -> CudaResidualRmsNormPairRequest<'static> {
        CudaResidualRmsNormPairRequest {
            function_handle: 1,
            current_device_address: 1,
            residual_device_address: 2,
            scale_device_address: 3,
            output_device_address: 4,
            rows: 1,
            cols: 128,
            residual_scale: 1.0,
            epsilon: 1.0e-6,
            stream_address: 0,
            label: "test",
        }
    }

    fn residual_rmsnorm_q8_request() -> CudaResidualRmsNormQ8PairRequest<'static> {
        CudaResidualRmsNormQ8PairRequest {
            function_handle: 1,
            current_device_address: 1,
            residual_device_address: 2,
            scale_device_address: 3,
            output_device_address: 4,
            q8_values_device_address: 5,
            q8_scales_device_address: 6,
            q8_capacity_values: 128,
            rows: 1,
            cols: 128,
            residual_scale: 1.0,
            epsilon: 1.0e-6,
            stream_address: 0,
            label: "test",
        }
    }

    fn rmsnorm_request() -> CudaRmsNormRequest<'static> {
        CudaRmsNormRequest {
            function_handle: 1,
            input_device_address: 1,
            scale_device_address: 2,
            output_device_address: 3,
            rows: 1,
            cols: 128,
            epsilon: 1.0e-6,
            stream_address: 0,
            label: "test",
        }
    }

    #[test]
    fn activation_validation_rejects_missing_function_and_empty_shape() {
        let mut request = activation_request();
        request.function_handle = 0;
        assert_eq!(
            launch_ffn_activation_multiply_inner(request),
            Err(CudaPointwiseRuntimeError::MissingFunction)
        );
        request = activation_request();
        request.rows = 0;
        assert_eq!(
            launch_ffn_activation_multiply_inner(request),
            Err(CudaPointwiseRuntimeError::EmptyShape)
        );
    }

    #[test]
    fn activation_validation_rejects_null_device_identity() {
        let mut request = activation_request();
        request.gate_device_address = 0;
        assert_eq!(
            launch_ffn_activation_multiply_inner(request),
            Err(CudaPointwiseRuntimeError::NullDeviceAddress("gate"))
        );
    }

    #[test]
    fn activation_bf16_validation_rejects_invalid_contract_before_cuda() {
        let mut request = activation_bf16_request();
        request.function_handle = 0;
        assert_eq!(
            launch_ffn_activation_multiply_bf16_inner(request),
            Err(CudaPointwiseRuntimeError::MissingFunction)
        );
        request = activation_bf16_request();
        request.rows = 0;
        assert_eq!(
            launch_ffn_activation_multiply_bf16_inner(request),
            Err(CudaPointwiseRuntimeError::EmptyShape)
        );
        request = activation_bf16_request();
        request.output_bf16_device_address = 0;
        assert_eq!(
            launch_ffn_activation_multiply_bf16_inner(request),
            Err(CudaPointwiseRuntimeError::NullDeviceAddress("output_bf16"))
        );
    }

    #[test]
    fn residual_validation_rejects_nonfinite_scale_and_null_output() {
        let mut request = residual_request();
        request.scale = f32::NAN;
        assert_eq!(
            launch_resident_f32_add_scaled_inner(request),
            Err(CudaPointwiseRuntimeError::NonFiniteScale)
        );
        request = residual_request();
        request.output_device_address = 0;
        assert_eq!(
            launch_resident_f32_add_scaled_inner(request),
            Err(CudaPointwiseRuntimeError::NullDeviceAddress("output"))
        );
    }

    #[test]
    fn residual_rmsnorm_validation_rejects_bad_contract_before_cuda() {
        let mut request = residual_rmsnorm_request();
        request.epsilon = 0.0;
        assert_eq!(
            launch_residual_rmsnorm_pair_inplace_inner(request),
            Err(CudaPointwiseRuntimeError::NonFiniteEpsilon)
        );
        request = residual_rmsnorm_request();
        request.scale_device_address = 0;
        assert_eq!(
            launch_residual_rmsnorm_pair_inplace_inner(request),
            Err(CudaPointwiseRuntimeError::NullDeviceAddress("scale"))
        );
    }

    #[test]
    fn fused_residual_rmsnorm_q8_requires_aligned_sufficient_scratch() {
        let mut request = residual_rmsnorm_q8_request();
        request.cols = 127;
        assert_eq!(
            launch_residual_rmsnorm_q8_pair_inplace_inner(request),
            Err(CudaPointwiseRuntimeError::InvalidQ8Shape)
        );
        request = residual_rmsnorm_q8_request();
        request.q8_capacity_values = 127;
        assert_eq!(
            launch_residual_rmsnorm_q8_pair_inplace_inner(request),
            Err(CudaPointwiseRuntimeError::Q8ScratchTooSmall {
                required: 128,
                available: 127,
            })
        );
        request = residual_rmsnorm_q8_request();
        request.q8_scales_device_address = 0;
        assert_eq!(
            launch_residual_rmsnorm_q8_pair_inplace_inner(request),
            Err(CudaPointwiseRuntimeError::NullDeviceAddress("q8_scales"))
        );
    }

    #[test]
    fn rmsnorm_validation_rejects_bad_contract_before_cuda() {
        let mut request = rmsnorm_request();
        request.epsilon = 0.0;
        assert_eq!(
            launch_rms_norm_inner(request),
            Err(CudaPointwiseRuntimeError::NonFiniteEpsilon)
        );
        request = rmsnorm_request();
        request.scale_device_address = 0;
        assert_eq!(
            launch_rms_norm_inner(request),
            Err(CudaPointwiseRuntimeError::NullDeviceAddress("scale"))
        );
    }
}
