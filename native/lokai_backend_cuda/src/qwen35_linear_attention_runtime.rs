//! Backend-owned launch lifecycle for one Qwen3.5 linear-attention state step.
//!
//! Projection and model policy remain above this layer. This module owns the
//! exact CUDA argument packing and ordered submission for the fused causal
//! convolution/QK-normalization kernel followed by the recurrent state update.

use crate::cuda_device_timeline::CudaDeviceTimeline;
use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_uint, c_void};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub fn linear_prompt_parallel_conv_rows_requested(rows: usize) -> bool {
    rows > 1
        && std::env::var("LOKAI_ENGINE_CUDA_LINEAR_PROMPT_PARALLEL_CONV_ROWS")
            .ok()
            .is_some_and(|value| matches!(value.trim(), "1" | "true" | "on"))
}

#[derive(Clone, Copy, Default)]
struct RecurrentRowsPlan {
    parallel_conv_rows: bool,
    register_warp_output: bool,
    keyhead_exact_output: bool,
    valuehead_output: bool,
    keyhead_output: bool,
    tiled_output: bool,
    prepared_gates: bool,
}

impl RecurrentRowsPlan {
    fn uses_tiled_output(self) -> bool {
        self.register_warp_output || self.keyhead_exact_output || self.valuehead_output
            || self.keyhead_output || self.tiled_output
    }

    fn launch_count(self) -> u32 {
        (if self.uses_tiled_output() { 3 } else { 2 })
            + u32::from(self.parallel_conv_rows)
            + u32::from(self.register_warp_output && self.prepared_gates)
    }
}

fn recurrent_rows_plan(rows: usize, tiled_output: bool, layer_index: Option<usize>) -> RecurrentRowsPlan {
    let enabled = |key| std::env::var(key).ok()
        .is_some_and(|value| matches!(value.trim(), "1" | "true" | "on"));
    let register_warp_output = rows > 1
        && enabled("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_REGISTER_WARP_ROWS");
    let keyhead_exact_output = rows > 1 && !tiled_output
        && enabled("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_KEYHEAD_EXACT_ROWS");
    let valuehead_output = rows > 1 && !tiled_output && !keyhead_exact_output
        && enabled("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_VALUEHEAD_ROWS");
    let keyhead_output = rows > 1 && !tiled_output && !keyhead_exact_output && !valuehead_output
        && enabled("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_KEYHEAD_ROWS")
        && layer_selected_by_env("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_KEYHEAD_LAYERS", layer_index);
    RecurrentRowsPlan {
        parallel_conv_rows: linear_prompt_parallel_conv_rows_requested(rows),
        register_warp_output,
        keyhead_exact_output,
        valuehead_output,
        keyhead_output,
        tiled_output,
        prepared_gates: matches!(
            std::env::var("LOKAI_ENGINE_CUDA_LINEAR_RECURRENT_PREPARED_GATES").as_deref(),
            Ok("1" | "true" | "on")
        ),
    }
}

/// Account for the same recurrent path that the shared launcher selects.
pub fn linear_prompt_rows_expected_launch_count(rows: usize, tiled_output: bool, layer_index: Option<usize>) -> u32 {
    recurrent_rows_plan(rows, tiled_output, layer_index).launch_count()
}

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

fn driver_api() -> Result<DriverApi, Qwen35LinearAttentionRuntimeError> {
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
        .map_err(Qwen35LinearAttentionRuntimeError::DriverUnavailable)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35RecurrentLaunchMode {
    Compatibility,
    Split64,
    ParallelState,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35LinearAttentionStepRequest<'a> {
    pub conv_silu_qk_norm_function_handle: usize,
    pub recurrent_function_handle: usize,
    pub recurrent_finalize_function_handle: usize,
    pub recurrent_launch_mode: Qwen35RecurrentLaunchMode,
    pub qkv_device_address: u64,
    pub z_device_address: u64,
    pub alpha_device_address: u64,
    pub beta_device_address: u64,
    pub conv_tail_device_address: u64,
    pub recurrent_state_device_address: u64,
    pub conv_device_address: u64,
    pub a_state_device_address: u64,
    pub dt_bias_device_address: u64,
    pub linear_norm_device_address: u64,
    pub output_device_address: u64,
    pub qkv_dim: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub tail_rows: usize,
    pub direct_ssm_a: bool,
    pub fast_silu: bool,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

impl Qwen35LinearAttentionStepRequest<'_> {
    fn validate(&self) -> Result<(), Qwen35LinearAttentionRuntimeError> {
        if self.conv_silu_qk_norm_function_handle == 0 || self.recurrent_function_handle == 0 {
            return Err(Qwen35LinearAttentionRuntimeError::MissingFunction);
        }
        if [
            self.qkv_device_address,
            self.z_device_address,
            self.alpha_device_address,
            self.beta_device_address,
            self.conv_tail_device_address,
            self.recurrent_state_device_address,
            self.conv_device_address,
            self.a_state_device_address,
            self.dt_bias_device_address,
            self.linear_norm_device_address,
            self.output_device_address,
        ]
        .contains(&0)
        {
            return Err(Qwen35LinearAttentionRuntimeError::InvalidPointer);
        }
        let key_dim = self
            .num_k_heads
            .checked_mul(self.head_k_dim)
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        let value_dim = self
            .num_v_heads
            .checked_mul(self.head_v_dim)
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        let expected_qkv = key_dim
            .checked_mul(2)
            .and_then(|value| value.checked_add(value_dim))
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        if self.qkv_dim != expected_qkv
            || self.num_k_heads == 0
            || self.num_v_heads == 0
            || self.head_k_dim == 0
            || self.head_v_dim == 0
            || self.head_k_dim > 1024
            || self.head_v_dim > 1024
            || self.conv_kernel == 0
            || self.tail_rows != self.conv_kernel.saturating_sub(1)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry);
        }
        // The bundled exact PB1 kernels consume log-domain SSM-A and the
        // reference SiLU implementation. Other numeric modes require their
        // own kernel ABI rather than extra arguments appended to this one.
        if self.direct_ssm_a || self.fast_silu {
            return Err(Qwen35LinearAttentionRuntimeError::UnsupportedSemanticMode);
        }
        match self.recurrent_launch_mode {
            Qwen35RecurrentLaunchMode::Compatibility => {
                if self.recurrent_finalize_function_handle != 0 {
                    return Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry);
                }
            }
            Qwen35RecurrentLaunchMode::Split64 => {
                if self.recurrent_finalize_function_handle == 0 || self.head_v_dim != 128 {
                    return Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry);
                }
            }
            Qwen35RecurrentLaunchMode::ParallelState => {
                if self.recurrent_finalize_function_handle != 0
                    || self.head_k_dim != 128
                    || self.head_v_dim != 128
                {
                    return Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry);
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen35LinearAttentionStepReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub elapsed_us: u64,
    pub launch_count: u32,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35LinearAttentionRowsRequest<'a> {
    pub conv_silu_qk_norm_rows_function_handle: usize,
    pub recurrent_rows_function_handle: usize,
    pub qkv_input_device_address: u64,
    pub qkv_output_device_address: u64,
    pub z_device_address: u64,
    pub alpha_device_address: u64,
    pub beta_device_address: u64,
    pub conv_tail_device_address: u64,
    pub recurrent_state_device_address: u64,
    pub conv_device_address: u64,
    pub a_state_device_address: u64,
    pub dt_bias_device_address: u64,
    pub linear_norm_device_address: u64,
    pub output_device_address: u64,
    pub rows: usize,
    pub qkv_dim: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub tail_rows: usize,
    pub direct_ssm_a: bool,
    pub fast_silu: bool,
    pub kv_head_modulo_mapping: bool,
    pub layer_index: Option<usize>,
    pub parallel_state: bool,
    pub tiled_recurrent_output: bool,
    pub recurrent_numeric_policy: u64,
    pub conv_silu_numeric_policy: u64,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35LinearAttentionPrefillBatchRequest<'a> {
    pub conv_silu_qk_norm_sequence_rows_function_handle: usize,
    pub recurrent_sequence_rows_function_handle: usize,
    pub qkv_input_device_address: u64,
    pub qkv_output_device_address: u64,
    pub z_device_address: u64,
    pub alpha_device_address: u64,
    pub beta_device_address: u64,
    pub row_offsets_device_address: u64,
    pub row_lengths_device_address: u64,
    pub conv_tail_device_address: u64,
    pub recurrent_state_device_address: u64,
    pub conv_device_address: u64,
    pub a_state_device_address: u64,
    pub dt_bias_device_address: u64,
    pub linear_norm_device_address: u64,
    pub output_device_address: u64,
    pub total_rows: usize,
    pub sequences: usize,
    pub qkv_dim: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub tail_rows: usize,
    pub direct_ssm_a: bool,
    pub kv_head_modulo_mapping: bool,
    pub recurrent_numeric_policy: u64,
    pub conv_silu_numeric_policy: u64,
    pub epsilon: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

impl Qwen35LinearAttentionPrefillBatchRequest<'_> {
    fn validate(&self) -> Result<(), Qwen35LinearAttentionRuntimeError> {
        if self.conv_silu_qk_norm_sequence_rows_function_handle == 0
            || self.recurrent_sequence_rows_function_handle == 0
        {
            return Err(Qwen35LinearAttentionRuntimeError::MissingFunction);
        }
        if [
            self.qkv_input_device_address,
            self.qkv_output_device_address,
            self.z_device_address,
            self.alpha_device_address,
            self.beta_device_address,
            self.row_offsets_device_address,
            self.row_lengths_device_address,
            self.conv_tail_device_address,
            self.recurrent_state_device_address,
            self.conv_device_address,
            self.a_state_device_address,
            self.dt_bias_device_address,
            self.linear_norm_device_address,
            self.output_device_address,
        ]
        .contains(&0)
        {
            return Err(Qwen35LinearAttentionRuntimeError::InvalidPointer);
        }
        let key_dim = self
            .num_k_heads
            .checked_mul(self.head_k_dim)
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        let value_dim = self
            .num_v_heads
            .checked_mul(self.head_v_dim)
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        let expected_qkv = key_dim
            .checked_mul(2)
            .and_then(|value| value.checked_add(value_dim))
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        if self.total_rows == 0
            || self.sequences == 0
            || self.sequences > 65_535
            || self.qkv_dim != expected_qkv
            || self.num_k_heads == 0
            || self.num_v_heads == 0
            || self.num_v_heads % self.num_k_heads != 0
            || self.head_k_dim == 0
            || self.head_v_dim == 0
            || self.head_k_dim > 1024
            || self.head_v_dim > 1024
            || self.conv_kernel == 0
            || self.tail_rows != self.conv_kernel.saturating_sub(1)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry);
        }
        if self.recurrent_numeric_policy & !15 != 0 || self.conv_silu_numeric_policy > 1 {
            return Err(Qwen35LinearAttentionRuntimeError::UnsupportedSemanticMode);
        }
        Ok(())
    }
}

impl Qwen35LinearAttentionRowsRequest<'_> {
    fn conv_silu_kernel_policy(&self) -> u64 {
        self.conv_silu_numeric_policy
    }

    fn validate(&self) -> Result<(), Qwen35LinearAttentionRuntimeError> {
        if self.conv_silu_qk_norm_rows_function_handle == 0
            || self.recurrent_rows_function_handle == 0
        {
            return Err(Qwen35LinearAttentionRuntimeError::MissingFunction);
        }
        if [
            self.qkv_input_device_address,
            self.qkv_output_device_address,
            self.z_device_address,
            self.alpha_device_address,
            self.beta_device_address,
            self.conv_tail_device_address,
            self.recurrent_state_device_address,
            self.conv_device_address,
            self.a_state_device_address,
            self.dt_bias_device_address,
            self.linear_norm_device_address,
            self.output_device_address,
        ]
        .contains(&0)
        {
            return Err(Qwen35LinearAttentionRuntimeError::InvalidPointer);
        }
        let key_dim = self
            .num_k_heads
            .checked_mul(self.head_k_dim)
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        let value_dim = self
            .num_v_heads
            .checked_mul(self.head_v_dim)
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        let expected_qkv = key_dim
            .checked_mul(2)
            .and_then(|value| value.checked_add(value_dim))
            .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)?;
        if self.rows == 0
            || self.qkv_dim != expected_qkv
            || self.num_k_heads == 0
            || self.num_v_heads == 0
            || self.head_k_dim == 0
            || self.head_v_dim == 0
            || self.head_k_dim > 1024
            || self.head_v_dim > 1024
            || self.conv_kernel == 0
            || self.tail_rows != self.conv_kernel.saturating_sub(1)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry);
        }
        if self.fast_silu {
            return Err(Qwen35LinearAttentionRuntimeError::UnsupportedSemanticMode);
        }
        if (self.parallel_state || self.tiled_recurrent_output)
            && (self.head_k_dim != 128 || self.head_v_dim != 128)
        {
            return Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry);
        }
        if self.parallel_state && self.tiled_recurrent_output {
            return Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry);
        }
        if self.recurrent_numeric_policy & !15 != 0 || self.conv_silu_numeric_policy > 2 {
            return Err(Qwen35LinearAttentionRuntimeError::UnsupportedSemanticMode);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen35LinearAttentionRuntimeError {
    DriverUnavailable(String),
    MissingFunction,
    InvalidPointer,
    InvalidGeometry,
    UnsupportedSemanticMode,
    Timeline(String),
    LaunchFailed { stage: &'static str, status: i32 },
}

pub fn launch_linear_attention_step(
    request: Qwen35LinearAttentionStepRequest<'_>,
) -> Result<Qwen35LinearAttentionStepReceipt, Qwen35LinearAttentionRuntimeError> {
    launch_linear_attention_step_profiled(request, None)
}

pub fn launch_linear_attention_step_profiled(
    request: Qwen35LinearAttentionStepRequest<'_>,
    mut timeline: Option<&mut CudaDeviceTimeline>,
) -> Result<Qwen35LinearAttentionStepReceipt, Qwen35LinearAttentionRuntimeError> {
    request.validate()?;
    let driver = driver_api()?;
    let started = Instant::now();
    let stream = request.stream_address as usize as CudaStream;
    let key_dim = request.num_k_heads * request.head_k_dim;

    let mut qkv = request.qkv_device_address as usize as *mut f32;
    let mut conv_tail = request.conv_tail_device_address as usize as *mut f32;
    let mut conv = request.conv_device_address as usize as *const f32;
    let mut qkv_dim = request.qkv_dim as u64;
    let mut conv_kernel = request.conv_kernel as u64;
    let mut tail_rows = request.tail_rows as u64;
    let mut key_dim_arg = key_dim as u64;
    let mut num_k_heads = request.num_k_heads as u64;
    let mut num_v_heads = request.num_v_heads as u64;
    let mut head_k_dim = request.head_k_dim as u64;
    let mut head_v_dim = request.head_v_dim as u64;
    let mut fast_silu = u64::from(request.fast_silu);
    let fused_threads = request
        .head_k_dim
        .max(request.head_v_dim)
        .next_power_of_two();
    let fused_grid = 2usize
        .saturating_mul(request.num_k_heads)
        .saturating_add(request.num_v_heads);
    let mut fused_args = [
        (&mut qkv as *mut *mut f32).cast::<c_void>(),
        (&mut conv_tail as *mut *mut f32).cast::<c_void>(),
        (&mut conv as *mut *const f32).cast::<c_void>(),
        (&mut qkv_dim as *mut u64).cast::<c_void>(),
        (&mut conv_kernel as *mut u64).cast::<c_void>(),
        (&mut tail_rows as *mut u64).cast::<c_void>(),
        (&mut key_dim_arg as *mut u64).cast::<c_void>(),
        (&mut num_k_heads as *mut u64).cast::<c_void>(),
        (&mut num_v_heads as *mut u64).cast::<c_void>(),
        (&mut head_k_dim as *mut u64).cast::<c_void>(),
        (&mut head_v_dim as *mut u64).cast::<c_void>(),
        (&mut fast_silu as *mut u64).cast::<c_void>(),
    ];
    let fused_status = unsafe {
        (driver.launch_kernel)(
            request.conv_silu_qk_norm_function_handle as CudaFunction,
            fused_grid.clamp(1, 65_535) as u32,
            1,
            1,
            fused_threads as u32,
            1,
            1,
            fused_threads.saturating_mul(4) as u32,
            stream,
            fused_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if fused_status != 0 {
        return Err(Qwen35LinearAttentionRuntimeError::LaunchFailed {
            stage: "conv_silu_qk_norm",
            status: fused_status,
        });
    }
    if let Some(timeline) = timeline.as_deref_mut() {
        timeline
            .record()
            .map_err(Qwen35LinearAttentionRuntimeError::Timeline)?;
    }

    let mut qkv_core = request.qkv_device_address as usize as *const f32;
    let mut z = request.z_device_address as usize as *const f32;
    let mut alpha = request.alpha_device_address as usize as *const f32;
    let mut beta = request.beta_device_address as usize as *const f32;
    let mut recurrent = request.recurrent_state_device_address as usize as *mut f32;
    let mut a_state = request.a_state_device_address as usize as *const f32;
    let mut dt_bias = request.dt_bias_device_address as usize as *const f32;
    let mut linear_norm = request.linear_norm_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut epsilon = request.epsilon;
    let mut recurrent_args = [
        (&mut qkv_core as *mut *const f32).cast::<c_void>(),
        (&mut z as *mut *const f32).cast::<c_void>(),
        (&mut alpha as *mut *const f32).cast::<c_void>(),
        (&mut beta as *mut *const f32).cast::<c_void>(),
        (&mut recurrent as *mut *mut f32).cast::<c_void>(),
        (&mut a_state as *mut *const f32).cast::<c_void>(),
        (&mut dt_bias as *mut *const f32).cast::<c_void>(),
        (&mut linear_norm as *mut *const f32).cast::<c_void>(),
        (&mut output as *mut *mut f32).cast::<c_void>(),
        (&mut num_k_heads as *mut u64).cast::<c_void>(),
        (&mut num_v_heads as *mut u64).cast::<c_void>(),
        (&mut head_k_dim as *mut u64).cast::<c_void>(),
        (&mut head_v_dim as *mut u64).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
    ];
    let split_recurrent = request.recurrent_launch_mode == Qwen35RecurrentLaunchMode::Split64;
    let parallel_state = request.recurrent_launch_mode == Qwen35RecurrentLaunchMode::ParallelState;
    let recurrent_grid = if split_recurrent {
        request.num_v_heads.saturating_mul(2)
    } else {
        request.num_v_heads
    };
    let recurrent_threads = if split_recurrent {
        64
    } else if parallel_state {
        1024
    } else {
        request.head_v_dim
    };
    let recurrent_shared_bytes = if split_recurrent {
        2 * size_of::<f32>()
    } else if parallel_state {
        request
            .head_v_dim
            .saturating_mul(2)
            .saturating_add(request.head_k_dim.saturating_mul(2))
            .saturating_add(3)
            .saturating_mul(size_of::<f32>())
    } else {
        request
            .head_v_dim
            .saturating_add(3)
            .saturating_mul(size_of::<f32>())
    };
    let recurrent_status = unsafe {
        (driver.launch_kernel)(
            request.recurrent_function_handle as CudaFunction,
            recurrent_grid.clamp(1, 65_535) as u32,
            1,
            1,
            recurrent_threads as u32,
            1,
            1,
            recurrent_shared_bytes as u32,
            stream,
            recurrent_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if recurrent_status != 0 {
        return Err(Qwen35LinearAttentionRuntimeError::LaunchFailed {
            stage: "recurrent",
            status: recurrent_status,
        });
    }
    if split_recurrent {
        let finalize_status = unsafe {
            (driver.launch_kernel)(
                request.recurrent_finalize_function_handle as CudaFunction,
                request.num_v_heads.clamp(1, 65_535) as u32,
                1,
                1,
                request.head_v_dim as u32,
                1,
                1,
                request.head_v_dim.saturating_add(1).saturating_mul(4) as u32,
                stream,
                recurrent_args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if finalize_status != 0 {
            return Err(Qwen35LinearAttentionRuntimeError::LaunchFailed {
                stage: "recurrent_finalize",
                status: finalize_status,
            });
        }
    }
    let _ = request.label;
    Ok(Qwen35LinearAttentionStepReceipt {
        schema_version: "lokai.qwen35_linear_attention_step_receipt.v1",
        control_owner: "lokai_backend_cuda::qwen35_linear_attention_runtime",
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        launch_count: if split_recurrent { 3 } else { 2 },
        completion_deferred_to_caller: true,
    })
}

fn prompt_conv_grid(
    groups: usize,
    rows: usize,
    parallel: bool,
) -> Result<u32, Qwen35LinearAttentionRuntimeError> {
    let blocks = if parallel {
        groups.checked_mul(rows)
    } else {
        Some(groups)
    };
    blocks
        .filter(|&value| value > 0)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or(Qwen35LinearAttentionRuntimeError::InvalidGeometry)
}

pub fn launch_linear_attention_rows(
    request: Qwen35LinearAttentionRowsRequest<'_>,
) -> Result<Qwen35LinearAttentionStepReceipt, Qwen35LinearAttentionRuntimeError> {
    request.validate()?;
    let driver = driver_api()?;
    let started = Instant::now();
    let stream = request.stream_address as usize as CudaStream;
    let key_dim = request.num_k_heads * request.head_k_dim;

    let mut qkv_input = request.qkv_input_device_address as usize as *const f32;
    let mut qkv_output = request.qkv_output_device_address as usize as *mut f32;
    let mut conv_tail = request.conv_tail_device_address as usize as *mut f32;
    let mut conv = request.conv_device_address as usize as *const f32;
    let mut rows = request.rows as u64;
    let mut qkv_dim = request.qkv_dim as u64;
    let mut conv_kernel = request.conv_kernel as u64;
    let mut tail_rows = request.tail_rows as u64;
    let mut key_dim_arg = key_dim as u64;
    let mut num_k_heads = request.num_k_heads as u64;
    let mut num_v_heads = request.num_v_heads as u64;
    let mut head_k_dim = request.head_k_dim as u64;
    let mut head_v_dim = request.head_v_dim as u64;
    let mut conv_silu_numeric_policy = request.conv_silu_kernel_policy();
    let recurrent_plan = recurrent_rows_plan(request.rows, request.tiled_recurrent_output, request.layer_index);
    let parallel_conv_rows = recurrent_plan.parallel_conv_rows;
    if parallel_conv_rows {
        conv_silu_numeric_policy |= 4;
    }
    let threads = request
        .head_k_dim
        .max(request.head_v_dim)
        .next_power_of_two();
    let grid = 2usize
        .saturating_mul(request.num_k_heads)
        .saturating_add(request.num_v_heads);
    let conv_grid = prompt_conv_grid(grid, request.rows, parallel_conv_rows)?;
    let mut conv_args = [
        (&mut qkv_input as *mut *const f32).cast::<c_void>(),
        (&mut qkv_output as *mut *mut f32).cast::<c_void>(),
        (&mut conv_tail as *mut *mut f32).cast::<c_void>(),
        (&mut conv as *mut *const f32).cast::<c_void>(),
        (&mut rows as *mut u64).cast::<c_void>(),
        (&mut qkv_dim as *mut u64).cast::<c_void>(),
        (&mut conv_kernel as *mut u64).cast::<c_void>(),
        (&mut tail_rows as *mut u64).cast::<c_void>(),
        (&mut key_dim_arg as *mut u64).cast::<c_void>(),
        (&mut num_k_heads as *mut u64).cast::<c_void>(),
        (&mut num_v_heads as *mut u64).cast::<c_void>(),
        (&mut head_k_dim as *mut u64).cast::<c_void>(),
        (&mut head_v_dim as *mut u64).cast::<c_void>(),
        (&mut conv_silu_numeric_policy as *mut u64).cast::<c_void>(),
    ];
    let conv_status = unsafe {
        (driver.launch_kernel)(
            request.conv_silu_qk_norm_rows_function_handle as CudaFunction,
            conv_grid,
            1,
            1,
            threads as u32,
            1,
            1,
            threads.saturating_mul(4) as u32,
            stream,
            conv_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if conv_status != 0 {
        return Err(Qwen35LinearAttentionRuntimeError::LaunchFailed {
            stage: "conv_silu_qk_norm_rows",
            status: conv_status,
        });
    }
    if parallel_conv_rows {
        let mut tail_policy = request.conv_silu_kernel_policy() | 8;
        conv_args[13] = (&mut tail_policy as *mut u64).cast::<c_void>();
        let status = unsafe {
            (driver.launch_kernel)(
                request.conv_silu_qk_norm_rows_function_handle as CudaFunction,
                prompt_conv_grid(request.qkv_dim.div_ceil(256), 1, false)?,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                conv_args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(Qwen35LinearAttentionRuntimeError::LaunchFailed {
                stage: "conv_prompt_tail_finalize",
                status,
            });
        }
    }

    let mut recurrent_qkv = request.qkv_output_device_address as usize as *const f32;
    let mut z = request.z_device_address as usize as *const f32;
    let mut alpha = request.alpha_device_address as usize as *const f32;
    let mut beta = request.beta_device_address as usize as *const f32;
    let mut recurrent = request.recurrent_state_device_address as usize as *mut f32;
    let mut a_state = request.a_state_device_address as usize as *const f32;
    let mut dt_bias = request.dt_bias_device_address as usize as *const f32;
    let mut linear_norm = request.linear_norm_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut direct_ssm_a = u64::from(request.direct_ssm_a);
    let mut kv_head_modulo_mapping = u64::from(request.kv_head_modulo_mapping);
    let mut epsilon = request.epsilon;
    let mut numeric_policy = request.recurrent_numeric_policy;
    let mut recurrent_args = [
        (&mut recurrent_qkv as *mut *const f32).cast::<c_void>(),
        (&mut z as *mut *const f32).cast::<c_void>(),
        (&mut alpha as *mut *const f32).cast::<c_void>(),
        (&mut beta as *mut *const f32).cast::<c_void>(),
        (&mut recurrent as *mut *mut f32).cast::<c_void>(),
        (&mut a_state as *mut *const f32).cast::<c_void>(),
        (&mut dt_bias as *mut *const f32).cast::<c_void>(),
        (&mut linear_norm as *mut *const f32).cast::<c_void>(),
        (&mut output as *mut *mut f32).cast::<c_void>(),
        (&mut rows as *mut u64).cast::<c_void>(),
        (&mut num_k_heads as *mut u64).cast::<c_void>(),
        (&mut num_v_heads as *mut u64).cast::<c_void>(),
        (&mut head_k_dim as *mut u64).cast::<c_void>(),
        (&mut head_v_dim as *mut u64).cast::<c_void>(),
        (&mut direct_ssm_a as *mut u64).cast::<c_void>(),
        (&mut kv_head_modulo_mapping as *mut u64).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
        (&mut numeric_policy as *mut u64).cast::<c_void>(),
    ];
    let register_warp_output = recurrent_plan.register_warp_output;
    let keyhead_exact_recurrent_output = recurrent_plan.keyhead_exact_output;
    let valuehead_recurrent_output = recurrent_plan.valuehead_output;
    let keyhead_recurrent_output = recurrent_plan.keyhead_output;
    if keyhead_exact_recurrent_output
        || register_warp_output
        || valuehead_recurrent_output
        || keyhead_recurrent_output
        || request.tiled_recurrent_output
    {
        use crate::qwen35_tiled_recurrent_runtime::{
            Qwen35TiledRecurrentRowsRequest, Qwen35TiledRecurrentRowsSession,
        };

        static SESSIONS: OnceLock<
            Mutex<HashMap<String, Result<Qwen35TiledRecurrentRowsSession, String>>>,
        > = OnceLock::new();
        let architecture = std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
            .unwrap_or_else(|_| "compute_86".to_string());
        let sessions = SESSIONS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut sessions = sessions.lock().map_err(|_| {
            Qwen35LinearAttentionRuntimeError::DriverUnavailable(
                "qwen35_tiled_recurrent_session_lock_poisoned".into(),
            )
        })?;
        if !sessions.contains_key(&architecture) {
            sessions.insert(
                architecture.clone(),
                Qwen35TiledRecurrentRowsSession::bind(&architecture),
            );
        }
        let session = sessions
            .get(&architecture)
            .ok_or_else(|| {
                Qwen35LinearAttentionRuntimeError::DriverUnavailable(
                    "qwen35_tiled_recurrent_session_missing".into(),
                )
            })?
            .as_ref()
            .map_err(|error| Qwen35LinearAttentionRuntimeError::DriverUnavailable(error.clone()))?;
        let tile_cols = std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_RECURRENT_TILE_COLS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(1, request.head_v_dim);
        let maximum_key_slices = (1024usize / tile_cols).max(1);
        let key_slices = std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_TILED_RECURRENT_KEY_SLICES")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, request.head_k_dim.min(maximum_key_slices));
        let recurrent_request = Qwen35TiledRecurrentRowsRequest {
            qkv_device_address: request.qkv_output_device_address,
            z_device_address: request.z_device_address,
            alpha_device_address: request.alpha_device_address,
            beta_device_address: request.beta_device_address,
            recurrent_state_device_address: request.recurrent_state_device_address,
            a_state_device_address: request.a_state_device_address,
            dt_bias_device_address: request.dt_bias_device_address,
            linear_norm_device_address: request.linear_norm_device_address,
            output_device_address: request.output_device_address,
            rows: request.rows,
            num_k_heads: request.num_k_heads,
            num_v_heads: request.num_v_heads,
            head_k_dim: request.head_k_dim,
            head_v_dim: request.head_v_dim,
            direct_ssm_a: request.direct_ssm_a,
            kv_head_modulo_mapping: request.kv_head_modulo_mapping,
            epsilon: request.epsilon,
            numeric_policy: request.recurrent_numeric_policy,
            tile_cols,
            key_slices,
            stream_address: request.stream_address,
            label: request.label,
        };
        if register_warp_output {
            if std::env::var("LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_REGISTER_WARP_NATIVE_GATES")
                .ok()
                .is_some_and(|value| matches!(value.trim(), "1" | "true" | "on"))
            {
                session.execute_register_warp_native_gates(recurrent_request)
            } else {
                session.execute_register_warp(recurrent_request)
            }
        } else if keyhead_exact_recurrent_output {
            session.execute_keyhead_exact(recurrent_request)
        } else if valuehead_recurrent_output {
            session.execute_valuehead(recurrent_request)
        } else if keyhead_recurrent_output {
            session.execute_keyhead(recurrent_request)
        } else {
            session.execute(recurrent_request)
        }
        .map_err(Qwen35LinearAttentionRuntimeError::DriverUnavailable)?;
        let _ = request.label;
        return Ok(Qwen35LinearAttentionStepReceipt {
            schema_version: "lokai.qwen35_linear_attention_step_receipt.v1",
            control_owner: "lokai_backend_cuda::qwen35_linear_attention_runtime",
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            launch_count: recurrent_plan.launch_count(),
            completion_deferred_to_caller: true,
        });
    }

    let recurrent_threads = if request.parallel_state {
        1024
    } else {
        request.head_v_dim
    };
    let recurrent_shared_values = if request.parallel_state {
        request
            .head_v_dim
            .saturating_mul(2)
            .saturating_add(request.head_k_dim.saturating_mul(2))
            .saturating_add(3)
    } else {
        request.head_v_dim.saturating_add(3)
    };
    let recurrent_status = unsafe {
        (driver.launch_kernel)(
            request.recurrent_rows_function_handle as CudaFunction,
            request.num_v_heads.clamp(1, 65_535) as u32,
            1,
            1,
            recurrent_threads as u32,
            1,
            1,
            recurrent_shared_values.saturating_mul(4) as u32,
            stream,
            recurrent_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if recurrent_status != 0 {
        return Err(Qwen35LinearAttentionRuntimeError::LaunchFailed {
            stage: "recurrent_rows",
            status: recurrent_status,
        });
    }
    let _ = request.label;
    Ok(Qwen35LinearAttentionStepReceipt {
        schema_version: "lokai.qwen35_linear_attention_step_receipt.v1",
        control_owner: "lokai_backend_cuda::qwen35_linear_attention_runtime",
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        launch_count: recurrent_plan.launch_count(),
        completion_deferred_to_caller: true,
    })
}

pub fn launch_linear_attention_prefill_batch(
    request: Qwen35LinearAttentionPrefillBatchRequest<'_>,
) -> Result<Qwen35LinearAttentionStepReceipt, Qwen35LinearAttentionRuntimeError> {
    request.validate()?;
    let driver = driver_api()?;
    let started = Instant::now();
    let stream = request.stream_address as usize as CudaStream;
    let key_dim = request.num_k_heads * request.head_k_dim;

    let mut qkv_input = request.qkv_input_device_address as usize as *const f32;
    let mut qkv_output = request.qkv_output_device_address as usize as *mut f32;
    let mut row_offsets = request.row_offsets_device_address as usize as *const u64;
    let mut row_lengths = request.row_lengths_device_address as usize as *const u64;
    let mut conv_tail = request.conv_tail_device_address as usize as *mut f32;
    let mut conv = request.conv_device_address as usize as *const f32;
    let mut sequences = request.sequences as u64;
    let mut qkv_dim = request.qkv_dim as u64;
    let mut conv_kernel = request.conv_kernel as u64;
    let mut tail_rows = request.tail_rows as u64;
    let mut key_dim_arg = key_dim as u64;
    let mut num_k_heads = request.num_k_heads as u64;
    let mut num_v_heads = request.num_v_heads as u64;
    let mut head_k_dim = request.head_k_dim as u64;
    let mut head_v_dim = request.head_v_dim as u64;
    let mut conv_numeric_policy = request.conv_silu_numeric_policy;
    let threads = request
        .head_k_dim
        .max(request.head_v_dim)
        .next_power_of_two();
    let groups = 2usize
        .saturating_mul(request.num_k_heads)
        .saturating_add(request.num_v_heads);
    let mut conv_args = [
        (&mut qkv_input as *mut *const f32).cast::<c_void>(),
        (&mut qkv_output as *mut *mut f32).cast::<c_void>(),
        (&mut row_offsets as *mut *const u64).cast::<c_void>(),
        (&mut row_lengths as *mut *const u64).cast::<c_void>(),
        (&mut conv_tail as *mut *mut f32).cast::<c_void>(),
        (&mut conv as *mut *const f32).cast::<c_void>(),
        (&mut sequences as *mut u64).cast::<c_void>(),
        (&mut qkv_dim as *mut u64).cast::<c_void>(),
        (&mut conv_kernel as *mut u64).cast::<c_void>(),
        (&mut tail_rows as *mut u64).cast::<c_void>(),
        (&mut key_dim_arg as *mut u64).cast::<c_void>(),
        (&mut num_k_heads as *mut u64).cast::<c_void>(),
        (&mut num_v_heads as *mut u64).cast::<c_void>(),
        (&mut head_k_dim as *mut u64).cast::<c_void>(),
        (&mut head_v_dim as *mut u64).cast::<c_void>(),
        (&mut conv_numeric_policy as *mut u64).cast::<c_void>(),
    ];
    let conv_status = unsafe {
        (driver.launch_kernel)(
            request.conv_silu_qk_norm_sequence_rows_function_handle as CudaFunction,
            groups.clamp(1, 65_535) as u32,
            request.sequences as u32,
            1,
            threads as u32,
            1,
            1,
            threads.saturating_mul(size_of::<f32>()) as u32,
            stream,
            conv_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if conv_status != 0 {
        return Err(Qwen35LinearAttentionRuntimeError::LaunchFailed {
            stage: "conv_silu_qk_norm_sequence_rows",
            status: conv_status,
        });
    }

    let mut recurrent_qkv = request.qkv_output_device_address as usize as *const f32;
    let mut z = request.z_device_address as usize as *const f32;
    let mut alpha = request.alpha_device_address as usize as *const f32;
    let mut beta = request.beta_device_address as usize as *const f32;
    let mut recurrent = request.recurrent_state_device_address as usize as *mut f32;
    let mut a_state = request.a_state_device_address as usize as *const f32;
    let mut dt_bias = request.dt_bias_device_address as usize as *const f32;
    let mut linear_norm = request.linear_norm_device_address as usize as *const f32;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut direct_ssm_a = u64::from(request.direct_ssm_a);
    let mut kv_head_modulo_mapping = u64::from(request.kv_head_modulo_mapping);
    let mut epsilon = request.epsilon;
    let mut numeric_policy = request.recurrent_numeric_policy;
    let mut recurrent_args = [
        (&mut recurrent_qkv as *mut *const f32).cast::<c_void>(),
        (&mut z as *mut *const f32).cast::<c_void>(),
        (&mut alpha as *mut *const f32).cast::<c_void>(),
        (&mut beta as *mut *const f32).cast::<c_void>(),
        (&mut row_offsets as *mut *const u64).cast::<c_void>(),
        (&mut row_lengths as *mut *const u64).cast::<c_void>(),
        (&mut recurrent as *mut *mut f32).cast::<c_void>(),
        (&mut a_state as *mut *const f32).cast::<c_void>(),
        (&mut dt_bias as *mut *const f32).cast::<c_void>(),
        (&mut linear_norm as *mut *const f32).cast::<c_void>(),
        (&mut output as *mut *mut f32).cast::<c_void>(),
        (&mut sequences as *mut u64).cast::<c_void>(),
        (&mut num_k_heads as *mut u64).cast::<c_void>(),
        (&mut num_v_heads as *mut u64).cast::<c_void>(),
        (&mut head_k_dim as *mut u64).cast::<c_void>(),
        (&mut head_v_dim as *mut u64).cast::<c_void>(),
        (&mut direct_ssm_a as *mut u64).cast::<c_void>(),
        (&mut kv_head_modulo_mapping as *mut u64).cast::<c_void>(),
        (&mut epsilon as *mut f32).cast::<c_void>(),
        (&mut numeric_policy as *mut u64).cast::<c_void>(),
    ];
    let recurrent_status = unsafe {
        (driver.launch_kernel)(
            request.recurrent_sequence_rows_function_handle as CudaFunction,
            request.num_v_heads.clamp(1, 65_535) as u32,
            request.sequences as u32,
            1,
            request.head_v_dim as u32,
            1,
            1,
            request
                .head_v_dim
                .saturating_add(3)
                .saturating_mul(size_of::<f32>()) as u32,
            stream,
            recurrent_args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if recurrent_status != 0 {
        return Err(Qwen35LinearAttentionRuntimeError::LaunchFailed {
            stage: "recurrent_sequence_rows",
            status: recurrent_status,
        });
    }
    let _ = request.label;
    Ok(Qwen35LinearAttentionStepReceipt {
        schema_version: "lokai.qwen35_linear_attention_prefill_batch_receipt.v1",
        control_owner: "lokai_backend_cuda::qwen35_linear_attention_runtime",
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        launch_count: 2,
        completion_deferred_to_caller: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_launch_count_includes_prepared_register_gates() {
        let plan = RecurrentRowsPlan {
            register_warp_output: true,
            prepared_gates: true,
            ..Default::default()
        };
        assert_eq!(plan.launch_count(), 4);
        assert_eq!(RecurrentRowsPlan { parallel_conv_rows: true, ..plan }.launch_count(), 5);
        assert_eq!(RecurrentRowsPlan { prepared_gates: false, ..plan }.launch_count(), 3);
    }

    #[test]
    fn rows_launch_count_covers_all_recurrent_output_paths() {
        assert_eq!(RecurrentRowsPlan::default().launch_count(), 2);
        for plan in [
            RecurrentRowsPlan { tiled_output: true, ..Default::default() },
            RecurrentRowsPlan { keyhead_exact_output: true, ..Default::default() },
            RecurrentRowsPlan { valuehead_output: true, ..Default::default() },
            RecurrentRowsPlan { keyhead_output: true, ..Default::default() },
        ] {
            assert_eq!(plan.launch_count(), 3);
            assert_eq!(RecurrentRowsPlan { parallel_conv_rows: true, ..plan }.launch_count(), 4);
            assert_eq!(RecurrentRowsPlan { prepared_gates: true, ..plan }.launch_count(), 3);
        }
    }

    #[test]
    fn parallel_prompt_conv_grid_covers_every_row_without_decode_expansion() {
        assert_eq!(prompt_conv_grid(80, 1, false).unwrap(), 80);
        assert_eq!(prompt_conv_grid(80, 4096, true).unwrap(), 327680);
        assert!(prompt_conv_grid(80, usize::MAX, true).is_err());
        assert!(prompt_conv_grid(0, 1, false).is_err());
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "requires CUDA device and NVRTC"]
    fn parallel_prompt_conv_preserves_all_rows_and_short_history_tail() {
        use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode};
        use crate::qwen35_block_tail_runtime::{
            allocate, copy_device_to_host, copy_host_to_device, synchronize_stream,
            DeviceAllocation,
        };
        fn upload(values: &[f32]) -> DeviceAllocation {
            let allocation = allocate(std::mem::size_of_val(values), "parallel_conv_test").unwrap();
            copy_host_to_device(
                allocation.pointer,
                values.as_ptr().cast(),
                allocation.bytes,
                "parallel_conv_upload",
            )
            .unwrap();
            allocation
        }
        let _context_seed = upload(&[0.0]);
        let module = bind_bundled_cuda_module(
            "parallel_conv_test",
            "q1_q8_ffn_runtime.cu",
            "compute_86",
            include_str!("q1_q8_ffn_runtime.cu"),
            CudaNvrtcMathMode::Strict,
        )
        .unwrap();
        let function = module
            .required_function("qwen35_linear_conv_silu_qk_norm_host_order_rows_f32")
            .unwrap();
        for head_dim in [64usize, 128] {
            let qkv_dim = 8 * head_dim;
            let weights = upload(
                &(0..qkv_dim * 4)
                    .map(|i| (i % 19) as f32 * 0.07 - 0.63)
                    .collect::<Vec<_>>(),
            );
            let history: Vec<f32> = (0..qkv_dim * 3)
                .map(|i| (i % 31) as f32 * 0.03 - 0.45)
                .collect();
            for rows in [1usize, 2, 3, 33, 257, 4096] {
                let input = upload(
                    &(0..qkv_dim * rows)
                        .map(|i| (i % 37) as f32 * 0.04 - 0.72)
                        .collect::<Vec<_>>(),
                );
                let mut results = Vec::new();
                for parallel in [false, true] {
                    let tail = upload(&history);
                    let output = upload(&vec![0.0; qkv_dim * rows]);
                    let mut values = [
                        input.pointer as u64,
                        output.pointer as u64,
                        tail.pointer as u64,
                        weights.pointer as u64,
                        rows as u64,
                        qkv_dim as u64,
                        4,
                        3,
                        (2 * head_dim) as u64,
                        2,
                        4,
                        head_dim as u64,
                        head_dim as u64,
                        if parallel { 4 } else { 0 },
                    ];
                    let mut args: [*mut c_void; 14] =
                        std::array::from_fn(|i| (&mut values[i] as *mut u64).cast());
                    unsafe {
                        module
                            .launch_function(
                                function,
                                [prompt_conv_grid(8, rows, parallel).unwrap(), 1, 1],
                                [head_dim as u32, 1, 1],
                                (head_dim * 4) as u32,
                                0,
                                &mut args,
                            )
                            .unwrap();
                    }
                    if parallel {
                        let mut tail_phase = 8u64;
                        args[13] = (&mut tail_phase as *mut u64).cast();
                        unsafe {
                            module
                                .launch_function(
                                    function,
                                    [qkv_dim.div_ceil(256) as u32, 1, 1],
                                    [256, 1, 1],
                                    0,
                                    0,
                                    &mut args,
                                )
                                .unwrap();
                        }
                    }
                    synchronize_stream(0, "parallel_conv_test").unwrap();
                    let mut output_bits = vec![0u32; qkv_dim * rows];
                    let mut tail_bits = vec![0u32; history.len()];
                    copy_device_to_host(
                        output_bits.as_mut_ptr().cast(),
                        output.pointer,
                        output.bytes,
                        "parallel_conv_output",
                    )
                    .unwrap();
                    copy_device_to_host(
                        tail_bits.as_mut_ptr().cast(),
                        tail.pointer,
                        tail.bytes,
                        "parallel_conv_tail",
                    )
                    .unwrap();
                    results.push((output_bits, tail_bits));
                }
                assert_eq!(results[0], results[1], "rows={rows}, head_dim={head_dim}");
            }
        }
    }

    fn request() -> Qwen35LinearAttentionStepRequest<'static> {
        Qwen35LinearAttentionStepRequest {
            conv_silu_qk_norm_function_handle: 1,
            recurrent_function_handle: 2,
            recurrent_finalize_function_handle: 0,
            recurrent_launch_mode: Qwen35RecurrentLaunchMode::Compatibility,
            qkv_device_address: 3,
            z_device_address: 4,
            alpha_device_address: 5,
            beta_device_address: 6,
            conv_tail_device_address: 7,
            recurrent_state_device_address: 8,
            conv_device_address: 9,
            a_state_device_address: 10,
            dt_bias_device_address: 11,
            linear_norm_device_address: 12,
            output_device_address: 13,
            qkv_dim: 10_240,
            num_k_heads: 16,
            num_v_heads: 48,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel: 4,
            tail_rows: 3,
            direct_ssm_a: false,
            fast_silu: false,
            epsilon: 1.0e-6,
            stream_address: 0,
            label: "test",
        }
    }

    fn prefill_batch_request() -> Qwen35LinearAttentionPrefillBatchRequest<'static> {
        Qwen35LinearAttentionPrefillBatchRequest {
            conv_silu_qk_norm_sequence_rows_function_handle: 1,
            recurrent_sequence_rows_function_handle: 2,
            qkv_input_device_address: 3,
            qkv_output_device_address: 4,
            z_device_address: 5,
            alpha_device_address: 6,
            beta_device_address: 7,
            row_offsets_device_address: 8,
            row_lengths_device_address: 9,
            conv_tail_device_address: 10,
            recurrent_state_device_address: 11,
            conv_device_address: 12,
            a_state_device_address: 13,
            dt_bias_device_address: 14,
            linear_norm_device_address: 15,
            output_device_address: 16,
            total_rows: 768,
            sequences: 64,
            qkv_dim: 10_240,
            num_k_heads: 16,
            num_v_heads: 48,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel: 4,
            tail_rows: 3,
            direct_ssm_a: false,
            kv_head_modulo_mapping: false,
            recurrent_numeric_policy: 1,
            conv_silu_numeric_policy: 1,
            epsilon: 1.0e-6,
            stream_address: 0,
            label: "test.prefill_batch",
        }
    }

    #[test]
    fn exact_qwen35_geometry_is_accepted_before_driver_use() {
        assert_eq!(request().validate(), Ok(()));
    }

    #[test]
    fn malformed_geometry_or_pointer_fails_closed() {
        let mut value = request();
        value.qkv_dim = 10_239;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry)
        );
        value = request();
        value.recurrent_state_device_address = 0;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::InvalidPointer)
        );
    }

    #[test]
    fn unsupported_numeric_modes_fail_closed_before_driver_use() {
        let mut value = request();
        value.direct_ssm_a = true;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::UnsupportedSemanticMode)
        );
        value = request();
        value.fast_silu = true;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::UnsupportedSemanticMode)
        );
    }

    #[test]
    fn recurrent_launch_modes_fail_closed_on_mismatched_geometry() {
        let mut value = request();
        value.recurrent_launch_mode = Qwen35RecurrentLaunchMode::ParallelState;
        assert_eq!(value.validate(), Ok(()));
        value.head_k_dim = 64;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry)
        );
        value = request();
        value.recurrent_launch_mode = Qwen35RecurrentLaunchMode::Split64;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry)
        );
        value.recurrent_finalize_function_handle = 3;
        assert_eq!(value.validate(), Ok(()));
    }

    #[test]
    fn exact_multirow_geometry_is_accepted_before_driver_use() {
        let mut value = Qwen35LinearAttentionRowsRequest {
            conv_silu_qk_norm_rows_function_handle: 1,
            recurrent_rows_function_handle: 2,
            qkv_input_device_address: 3,
            qkv_output_device_address: 4,
            z_device_address: 5,
            alpha_device_address: 6,
            beta_device_address: 7,
            conv_tail_device_address: 8,
            recurrent_state_device_address: 9,
            conv_device_address: 10,
            a_state_device_address: 11,
            dt_bias_device_address: 12,
            linear_norm_device_address: 13,
            output_device_address: 14,
            rows: 35,
            qkv_dim: 10_240,
            num_k_heads: 16,
            num_v_heads: 48,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel: 4,
            tail_rows: 3,
            direct_ssm_a: false,
            fast_silu: false,
            kv_head_modulo_mapping: true,
            layer_index: None,
            parallel_state: false,
            tiled_recurrent_output: false,
            recurrent_numeric_policy: 1,
            conv_silu_numeric_policy: 0,
            epsilon: 1.0e-6,
            stream_address: 0,
            label: "test.rows",
        };
        assert_eq!(value.validate(), Ok(()));
        value.conv_silu_numeric_policy = 2;
        assert_eq!(value.validate(), Ok(()));
        assert_eq!(value.conv_silu_kernel_policy(), 2);

        value.parallel_state = true;
        assert_eq!(value.validate(), Ok(()));
        value.head_k_dim = 64;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry)
        );
        value.head_k_dim = 128;

        value.tiled_recurrent_output = true;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry)
        );
        value.parallel_state = false;
        assert_eq!(value.validate(), Ok(()));

        value.direct_ssm_a = true;
        value.recurrent_numeric_policy = 9;
        assert_eq!(value.validate(), Ok(()));
        value.recurrent_numeric_policy = 16;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::UnsupportedSemanticMode)
        );
    }

    #[test]
    fn sequence_aware_prefill_batch_contract_is_bounded() {
        assert_eq!(prefill_batch_request().validate(), Ok(()));
        let mut value = prefill_batch_request();
        value.sequences = 65_536;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::InvalidGeometry)
        );
        value = prefill_batch_request();
        value.row_lengths_device_address = 0;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::InvalidPointer)
        );
        value = prefill_batch_request();
        value.conv_silu_numeric_policy = 2;
        assert_eq!(
            value.validate(),
            Err(Qwen35LinearAttentionRuntimeError::UnsupportedSemanticMode)
        );
    }
}

fn layer_selected_by_env(name: &str, layer_index: Option<usize>) -> bool {
    let Ok(selection) = std::env::var(name) else {
        return true;
    };
    let Some(layer_index) = layer_index else {
        return false;
    };
    selection.split(',').any(|item| {
        let item = item.trim();
        if matches!(item, "*" | "all") {
            return true;
        }
        if let Some((start, end)) = item.split_once('-') {
            let Some(start) = start.trim().parse::<usize>().ok() else {
                return false;
            };
            let Some(end) = end.trim().parse::<usize>().ok() else {
                return false;
            };
            return start <= layer_index && layer_index <= end;
        }
        item.parse::<usize>().ok() == Some(layer_index)
    })
}
