//! Sealed cooperative cached-token FFN launch support.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::sync::OnceLock;
use std::time::Instant;

const KERNEL_SYMBOL: &str = "lokai_mlf_q4_k_q8_1_cooperative_ffn_island_f32";
const COOPERATIVE_LAUNCH_ATTRIBUTE: c_int = 95;
const MULTIPROCESSOR_COUNT_ATTRIBUTE: c_int = 16;
const BLOCK_THREADS: c_int = 128;

type CudaFunction = *mut c_void;
type CudaModule = *mut c_void;
type CudaStream = *mut c_void;
type CudaDevice = c_int;
type CuModuleGetFunction =
    unsafe extern "C" fn(*mut CudaFunction, CudaModule, *const c_char) -> c_int;
type CuCtxGetDevice = unsafe extern "C" fn(*mut CudaDevice) -> c_int;
type CuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CudaDevice) -> c_int;
type CuOccupancyMaxActiveBlocksPerMultiprocessor =
    unsafe extern "C" fn(*mut c_int, CudaFunction, c_int, usize) -> c_int;
type CuLaunchCooperativeKernel = unsafe extern "C" fn(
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
) -> c_int;

#[derive(Clone, Copy)]
struct DriverApi {
    _handle: usize,
    module_get_function: CuModuleGetFunction,
    ctx_get_device: CuCtxGetDevice,
    device_get_attribute: CuDeviceGetAttribute,
    occupancy_max_active_blocks_per_multiprocessor: CuOccupancyMaxActiveBlocksPerMultiprocessor,
    launch_cooperative_kernel: CuLaunchCooperativeKernel,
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
                    module_get_function: symbol(handle, "cuModuleGetFunction")?,
                    ctx_get_device: symbol(handle, "cuCtxGetDevice")?,
                    device_get_attribute: symbol(handle, "cuDeviceGetAttribute")?,
                    occupancy_max_active_blocks_per_multiprocessor: symbol(
                        handle,
                        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                    )?,
                    launch_cooperative_kernel: symbol(handle, "cuLaunchCooperativeKernel")?,
                })
            }
        })
        .clone()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQ4CooperativeFfnPlan {
    pub function_handle: usize,
    pub grid_blocks: u32,
    pub blocks_per_multiprocessor: u32,
    pub multiprocessor_count: u32,
}

pub fn bind_q4_cooperative_ffn_plan(
    module_handle: usize,
) -> Result<CudaQ4CooperativeFfnPlan, String> {
    if module_handle == 0 {
        return Err("q4_cooperative_ffn_module_missing".into());
    }
    let api = driver_api()?;
    let symbol_name = CString::new(KERNEL_SYMBOL).map_err(|error| error.to_string())?;
    let mut function = std::ptr::null_mut();
    let status = unsafe {
        (api.module_get_function)(
            &mut function,
            module_handle as CudaModule,
            symbol_name.as_ptr(),
        )
    };
    if status != 0 || function.is_null() {
        return Err(format!("q4_cooperative_ffn_symbol:{status}"));
    }
    let mut device = 0;
    let status = unsafe { (api.ctx_get_device)(&mut device) };
    if status != 0 {
        return Err(format!("q4_cooperative_ffn_context_device:{status}"));
    }
    let mut cooperative = 0;
    let status = unsafe {
        (api.device_get_attribute)(&mut cooperative, COOPERATIVE_LAUNCH_ATTRIBUTE, device)
    };
    if status != 0 || cooperative == 0 {
        return Err(format!(
            "q4_cooperative_ffn_unsupported:{status}:{cooperative}"
        ));
    }
    let mut multiprocessors = 0;
    let status = unsafe {
        (api.device_get_attribute)(&mut multiprocessors, MULTIPROCESSOR_COUNT_ATTRIBUTE, device)
    };
    if status != 0 || multiprocessors <= 0 {
        return Err(format!(
            "q4_cooperative_ffn_multiprocessors:{status}:{multiprocessors}"
        ));
    }
    let mut active_blocks = 0;
    let status = unsafe {
        (api.occupancy_max_active_blocks_per_multiprocessor)(
            &mut active_blocks,
            function,
            BLOCK_THREADS,
            0,
        )
    };
    if status != 0 || active_blocks <= 0 {
        return Err(format!(
            "q4_cooperative_ffn_occupancy:{status}:{active_blocks}"
        ));
    }
    let grid_blocks = active_blocks
        .checked_mul(multiprocessors)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| "q4_cooperative_ffn_grid_overflow".to_string())?;
    Ok(CudaQ4CooperativeFfnPlan {
        function_handle: function as usize,
        grid_blocks,
        blocks_per_multiprocessor: active_blocks as u32,
        multiprocessor_count: multiprocessors as u32,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaQ4CooperativeFfnRequest {
    pub plan: CudaQ4CooperativeFfnPlan,
    pub q8_values_device_address: u64,
    pub q8_scales_device_address: u64,
    pub gate_payload_device_address: u64,
    pub up_payload_device_address: u64,
    pub activated_device_address: u64,
    pub down_payload_device_address: u64,
    pub residual_device_address: u64,
    pub output_device_address: u64,
    pub hidden: usize,
    pub intermediate: usize,
    pub residual_scale: f32,
    pub stream_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQ4CooperativeFfnReceipt {
    pub launch_count: u32,
    pub elapsed_us: u64,
    pub grid_blocks: u32,
}

pub fn launch_q4_cooperative_ffn(
    request: CudaQ4CooperativeFfnRequest,
) -> Result<CudaQ4CooperativeFfnReceipt, String> {
    if request.plan.function_handle == 0
        || request.plan.grid_blocks == 0
        || request.q8_values_device_address == 0
        || request.q8_scales_device_address == 0
        || request.gate_payload_device_address == 0
        || request.up_payload_device_address == 0
        || request.activated_device_address == 0
        || request.down_payload_device_address == 0
        || request.residual_device_address == 0
        || request.output_device_address == 0
        || request.hidden != 5120
        || request.intermediate != 17408
        || request.stream_address == 0
    {
        return Err("q4_cooperative_ffn_request_invalid".into());
    }
    let api = driver_api()?;
    let mut q8_values = request.q8_values_device_address as *mut c_void;
    let mut q8_scales = request.q8_scales_device_address as *mut c_void;
    let mut gate_payload = request.gate_payload_device_address as *mut c_void;
    let mut up_payload = request.up_payload_device_address as *mut c_void;
    let mut activated = request.activated_device_address as *mut c_void;
    let mut down_payload = request.down_payload_device_address as *mut c_void;
    let mut residual = request.residual_device_address as *mut c_void;
    let mut output = request.output_device_address as *mut c_void;
    let mut hidden = request.hidden as u64;
    let mut intermediate = request.intermediate as u64;
    let mut residual_scale = request.residual_scale;
    let mut arguments = [
        &mut q8_values as *mut _ as *mut c_void,
        &mut q8_scales as *mut _ as *mut c_void,
        &mut gate_payload as *mut _ as *mut c_void,
        &mut up_payload as *mut _ as *mut c_void,
        &mut activated as *mut _ as *mut c_void,
        &mut down_payload as *mut _ as *mut c_void,
        &mut residual as *mut _ as *mut c_void,
        &mut output as *mut _ as *mut c_void,
        &mut hidden as *mut _ as *mut c_void,
        &mut intermediate as *mut _ as *mut c_void,
        &mut residual_scale as *mut _ as *mut c_void,
    ];
    let started = Instant::now();
    let status = unsafe {
        (api.launch_cooperative_kernel)(
            request.plan.function_handle as CudaFunction,
            request.plan.grid_blocks,
            1,
            1,
            BLOCK_THREADS as u32,
            1,
            1,
            0,
            request.stream_address as CudaStream,
            arguments.as_mut_ptr(),
        )
    };
    if status != 0 {
        return Err(format!("q4_cooperative_ffn_launch:{status}"));
    }
    Ok(CudaQ4CooperativeFfnReceipt {
        launch_count: 1,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        grid_blocks: request.plan.grid_blocks,
    })
}
