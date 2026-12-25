//! Cached-token gate/up execution that emits exact f32 and Q8_1 outputs.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::sync::OnceLock;
use std::time::Instant;

const KERNEL_SYMBOL: &str = "lokai_mlf_q4_k_gate_up_silu_q8_1_group32_f32_q8";
const BLOCK_THREADS: u32 = 256;

type CudaFunction = *mut c_void;
type CudaModule = *mut c_void;
type CudaStream = *mut c_void;
type CuModuleGetFunction =
    unsafe extern "C" fn(*mut CudaFunction, CudaModule, *const c_char) -> c_int;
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
    module_get_function: CuModuleGetFunction,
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
                    module_get_function: symbol(handle, "cuModuleGetFunction")?,
                    launch_kernel: symbol(handle, "cuLaunchKernel")?,
                })
            }
        })
        .clone()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQ4GateUpOutputQuantPlan {
    pub function_handle: usize,
    pub grid_blocks: u32,
}

pub fn bind_q4_gate_up_output_quant_plan(
    module_handle: usize,
    intermediate: usize,
) -> Result<CudaQ4GateUpOutputQuantPlan, String> {
    if module_handle == 0 || intermediate == 0 || intermediate % 32 != 0 {
        return Err("q4_gate_up_output_quant_bind_invalid".into());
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
        return Err(format!("q4_gate_up_output_quant_symbol:{status}"));
    }
    let grid_blocks = u32::try_from(intermediate / 32)
        .map_err(|_| "q4_gate_up_output_quant_grid_overflow".to_string())?;
    Ok(CudaQ4GateUpOutputQuantPlan {
        function_handle: function as usize,
        grid_blocks,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQ4GateUpOutputQuantRequest {
    pub plan: CudaQ4GateUpOutputQuantPlan,
    pub input_q8_values_device_address: u64,
    pub input_q8_scales_device_address: u64,
    pub gate_payload_device_address: u64,
    pub up_payload_device_address: u64,
    pub activated_device_address: u64,
    pub output_q8_values_device_address: u64,
    pub output_q8_scales_device_address: u64,
    pub hidden: usize,
    pub intermediate: usize,
    pub stream_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQ4GateUpOutputQuantReceipt {
    pub launch_count: u32,
    pub elapsed_us: u64,
    pub grid_blocks: u32,
}

pub fn launch_q4_gate_up_output_quant(
    request: CudaQ4GateUpOutputQuantRequest,
) -> Result<CudaQ4GateUpOutputQuantReceipt, String> {
    if request.plan.function_handle == 0
        || request.plan.grid_blocks == 0
        || request.input_q8_values_device_address == 0
        || request.input_q8_scales_device_address == 0
        || request.gate_payload_device_address == 0
        || request.up_payload_device_address == 0
        || request.activated_device_address == 0
        || request.output_q8_values_device_address == 0
        || request.output_q8_scales_device_address == 0
        || request.input_q8_values_device_address == request.output_q8_values_device_address
        || request.input_q8_scales_device_address == request.output_q8_scales_device_address
        || request.hidden != 5120
        || request.intermediate != 17408
        || request.stream_address == 0
    {
        return Err("q4_gate_up_output_quant_request_invalid".into());
    }
    let api = driver_api()?;
    let mut input_q8 = request.input_q8_values_device_address as *const c_void;
    let mut input_scales = request.input_q8_scales_device_address as *const c_void;
    let mut gate_payload = request.gate_payload_device_address as *const c_void;
    let mut up_payload = request.up_payload_device_address as *const c_void;
    let mut activated = request.activated_device_address as *mut c_void;
    let mut output_q8 = request.output_q8_values_device_address as *mut c_void;
    let mut output_scales = request.output_q8_scales_device_address as *mut c_void;
    let mut batch = 1u64;
    let mut rows = request.intermediate as u64;
    let mut cols = request.hidden as u64;
    let mut arguments = [
        &mut input_q8 as *mut _ as *mut c_void,
        &mut input_scales as *mut _ as *mut c_void,
        &mut gate_payload as *mut _ as *mut c_void,
        &mut up_payload as *mut _ as *mut c_void,
        &mut activated as *mut _ as *mut c_void,
        &mut output_q8 as *mut _ as *mut c_void,
        &mut output_scales as *mut _ as *mut c_void,
        &mut batch as *mut _ as *mut c_void,
        &mut rows as *mut _ as *mut c_void,
        &mut cols as *mut _ as *mut c_void,
    ];
    let started = Instant::now();
    let status = unsafe {
        (api.launch_kernel)(
            request.plan.function_handle as CudaFunction,
            request.plan.grid_blocks,
            1,
            1,
            BLOCK_THREADS,
            1,
            1,
            0,
            request.stream_address as CudaStream,
            arguments.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(format!("q4_gate_up_output_quant_launch:{status}"));
    }
    Ok(CudaQ4GateUpOutputQuantReceipt {
        launch_count: 1,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        grid_blocks: request.plan.grid_blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_rejects_aliasing_q8_buffers() {
        let request = CudaQ4GateUpOutputQuantRequest {
            plan: CudaQ4GateUpOutputQuantPlan {
                function_handle: 1,
                grid_blocks: 544,
            },
            input_q8_values_device_address: 2,
            input_q8_scales_device_address: 3,
            gate_payload_device_address: 4,
            up_payload_device_address: 5,
            activated_device_address: 6,
            output_q8_values_device_address: 2,
            output_q8_scales_device_address: 7,
            hidden: 5120,
            intermediate: 17408,
            stream_address: 8,
        };
        assert_eq!(
            launch_q4_gate_up_output_quant(request),
            Err("q4_gate_up_output_quant_request_invalid".into())
        );
    }
}
