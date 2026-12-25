//! CUDA launch ownership for exact Q4 token-boundary kernels.

use crate::q4_projection_module_runtime::Q4TokenIoKernelHandles;
use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_uint, c_void};
use serde::{Deserialize, Serialize};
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

fn driver_api() -> Result<DriverApi, String> {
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Q4TokenIoLaunchReceipt {
    pub schema_version: &'static str,
    pub operation: &'static str,
    pub grid_x: u32,
    pub threads: u32,
    pub elapsed_us: u64,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4EmbeddingLaunch {
    pub payload_device_address: u64,
    pub output_device_address: u64,
    pub token_id: u64,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub stream_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16EmbeddingLaunch {
    pub payload_device_address: u64,
    pub output_device_address: u64,
    pub token_id: u64,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub stream_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4TopkStageLaunch {
    pub input_values_device_address: u64,
    pub input_indices_device_address: Option<u64>,
    pub output_values_device_address: u64,
    pub output_indices_device_address: u64,
    pub nonfinite_count_device_address: u64,
    pub rows: u64,
    pub input_columns: u64,
    pub segment_columns: u64,
    pub top_k: u64,
    pub check_nonfinite: bool,
    pub stream_address: u64,
}

pub fn launch_embedding(
    handles: Q4TokenIoKernelHandles,
    request: Q4EmbeddingLaunch,
) -> Result<Q4TokenIoLaunchReceipt, String> {
    if !handles.has_q4_embedding()
        || request.payload_device_address == 0
        || request.output_device_address == 0
        || request.hidden_size == 0
        || request.vocab_size == 0
        || request.token_id >= request.vocab_size
        || request.stream_address == 0
    {
        return Err("q4_token_io_embedding_request_invalid".into());
    }
    let grid = request.hidden_size.div_ceil(256).clamp(1, 65_535);
    let grid_x = u32::try_from(grid).map_err(|_| "q4_token_io_embedding_grid_overflow")?;
    let driver = driver_api()?;
    let mut payload = request.payload_device_address as usize as *const u8;
    let mut token_id = request.token_id;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut vocab = request.vocab_size;
    let mut hidden = request.hidden_size;
    let mut args = [
        (&mut payload as *mut *const u8).cast(),
        (&mut token_id as *mut u64).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut vocab as *mut u64).cast(),
        (&mut hidden as *mut u64).cast(),
    ];
    launch(
        driver,
        handles.token_embedding,
        grid_x,
        256,
        request.stream_address,
        &mut args,
        "embedding",
    )
}

pub fn launch_bf16_embedding(
    handles: Q4TokenIoKernelHandles,
    request: Bf16EmbeddingLaunch,
) -> Result<Q4TokenIoLaunchReceipt, String> {
    if !handles.has_bf16_embedding()
        || request.payload_device_address == 0
        || request.output_device_address == 0
        || request.hidden_size == 0
        || request.vocab_size == 0
        || request.token_id >= request.vocab_size
        || request.stream_address == 0
    {
        return Err("bf16_token_io_embedding_request_invalid".into());
    }
    let grid = request.hidden_size.div_ceil(256).clamp(1, 65_535);
    let grid_x = u32::try_from(grid).map_err(|_| "bf16_token_io_embedding_grid_overflow")?;
    let driver = driver_api()?;
    let mut payload = request.payload_device_address as usize as *const u16;
    let mut token_id = request.token_id;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut vocab = request.vocab_size;
    let mut hidden = request.hidden_size;
    let mut args = [
        (&mut payload as *mut *const u16).cast(),
        (&mut token_id as *mut u64).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut vocab as *mut u64).cast(),
        (&mut hidden as *mut u64).cast(),
    ];
    launch(
        driver,
        handles.bf16_token_embedding,
        grid_x,
        256,
        request.stream_address,
        &mut args,
        "bf16_embedding",
    )
}

pub fn launch_zero_u64(
    handles: Q4TokenIoKernelHandles,
    address: u64,
    stream_address: u64,
) -> Result<Q4TokenIoLaunchReceipt, String> {
    if !handles.has_selector() || address == 0 || stream_address == 0 {
        return Err("q4_token_io_zero_request_invalid".into());
    }
    let driver = driver_api()?;
    let mut output = address as usize as *mut u64;
    let mut args = [(&mut output as *mut *mut u64).cast()];
    launch(
        driver,
        handles.zero_u64,
        1,
        1,
        stream_address,
        &mut args,
        "zero_u64",
    )
}

pub fn launch_topk_stage(
    handles: Q4TokenIoKernelHandles,
    request: Q4TopkStageLaunch,
) -> Result<Q4TokenIoLaunchReceipt, String> {
    if !handles.has_selector()
        || request.input_values_device_address == 0
        || request.output_values_device_address == 0
        || request.output_indices_device_address == 0
        || request.nonfinite_count_device_address == 0
        || request.rows == 0
        || request.input_columns == 0
        || request.segment_columns == 0
        || request.top_k == 0
        || request.top_k > 256
        || request.stream_address == 0
    {
        return Err("q4_token_io_topk_request_invalid".into());
    }
    let segments = request.input_columns.div_ceil(request.segment_columns);
    let blocks = request
        .rows
        .checked_mul(segments)
        .ok_or_else(|| "q4_token_io_topk_grid_overflow".to_string())?;
    let grid_x = u32::try_from(blocks).map_err(|_| "q4_token_io_topk_grid_exceeds_u32")?;
    let driver = driver_api()?;
    let mut input_values = request.input_values_device_address as usize as *mut f32;
    let mut input_indices = request
        .input_indices_device_address
        .map(|address| address as usize as *const i64)
        .unwrap_or(std::ptr::null());
    let mut output_values = request.output_values_device_address as usize as *mut f32;
    let mut output_indices = request.output_indices_device_address as usize as *mut i64;
    let mut nonfinite = request.nonfinite_count_device_address as usize as *mut u64;
    let mut rows = request.rows;
    let mut input_columns = request.input_columns;
    let mut segment_columns = request.segment_columns;
    let mut top_k = request.top_k;
    let mut check_nonfinite = i32::from(request.check_nonfinite);
    let mut args = [
        (&mut input_values as *mut *mut f32).cast(),
        (&mut input_indices as *mut *const i64).cast(),
        (&mut output_values as *mut *mut f32).cast(),
        (&mut output_indices as *mut *mut i64).cast(),
        (&mut nonfinite as *mut *mut u64).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut input_columns as *mut u64).cast(),
        (&mut segment_columns as *mut u64).cast(),
        (&mut top_k as *mut u64).cast(),
        (&mut check_nonfinite as *mut i32).cast(),
    ];
    launch(
        driver,
        handles.rowmajor_topk_inplace,
        grid_x,
        256,
        request.stream_address,
        &mut args,
        "topk_stage",
    )
}

fn launch(
    driver: DriverApi,
    function: u64,
    grid_x: u32,
    threads: u32,
    stream_address: u64,
    args: &mut [*mut c_void],
    operation: &'static str,
) -> Result<Q4TokenIoLaunchReceipt, String> {
    if function == 0 {
        return Err(format!("q4_token_io_function_missing:{operation}"));
    }
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            function as usize as CudaFunction,
            grid_x,
            1,
            1,
            threads,
            1,
            1,
            0,
            stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let elapsed_us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
    if status != 0 {
        return Err(format!(
            "q4_token_io_launch_failed:{operation}:status={status}"
        ));
    }
    Ok(Q4TokenIoLaunchReceipt {
        schema_version: "lokai.cuda.q4_token_io_launch.v1",
        operation,
        grid_x,
        threads,
        elapsed_us,
        completion_deferred_to_caller: true,
    })
}
