//! Same-stream pointwise launch ownership for the modular Flux joint FFN.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_uint, c_void};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxF32ToBf16Request<'a> {
    pub function_handle: usize,
    pub input_f32_device_address: u64,
    pub output_bf16_device_address: u64,
    pub values: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxBf16ToF32Request<'a> {
    pub function_handle: usize,
    pub input_bf16_device_address: u64,
    pub output_f32_device_address: u64,
    pub values: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxBiasGeluBf16Request<'a> {
    pub function_handle: usize,
    pub input_f32_device_address: u64,
    pub bias_bf16_device_address: u64,
    pub output_bf16_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxBiasGatedResidualRequest<'a> {
    pub function_handle: usize,
    pub residual_f32_device_address: u64,
    pub update_f32_device_address: u64,
    pub bias_bf16_device_address: u64,
    pub gate_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub gate_rows: usize,
    pub rows_per_gate: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxBiasAddF32Request<'a> {
    pub function_handle: usize,
    pub output_f32_device_address: u64,
    pub bias_f32_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxGeluTanhF32Request<'a> {
    pub function_handle: usize,
    pub input_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxGatedResidualF32Request<'a> {
    pub function_handle: usize,
    pub residual_f32_device_address: u64,
    pub update_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub gate_rows: usize,
    pub rows_per_gate: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxLayerNormF32Request<'a> {
    pub function_handle: usize,
    pub input_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub eps: f32,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxAdalnAffineF32Request<'a> {
    pub function_handle: usize,
    pub input_f32_device_address: u64,
    pub scale_f32_device_address: u64,
    pub shift_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub mod_rows: usize,
    pub rows_per_mod: usize,
    pub stream_address: u64,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxJointFfnPointwiseReceipt {
    pub operation: &'static str,
    pub elapsed_us: u64,
    pub launch_count: u64,
    pub completion_deferred_to_caller: bool,
}

pub fn launch_f32_to_bf16(
    request: FluxF32ToBf16Request<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    validate_common(
        request.function_handle,
        request.stream_address,
        request.values,
        request.label,
    )?;
    validate_address(request.input_f32_device_address, "input_f32")?;
    validate_address(request.output_bf16_device_address, "output_bf16")?;
    let mut input = request.input_f32_device_address as usize as *const f32;
    let mut output = request.output_bf16_device_address as usize as *mut u16;
    let mut values = request.values as u64;
    let mut args = [
        (&mut input as *mut *const f32).cast(),
        (&mut output as *mut *mut u16).cast(),
        (&mut values as *mut u64).cast(),
    ];
    launch_1d(
        request.function_handle,
        request.stream_address,
        request.values,
        "flux_f32_to_bf16",
        &mut args,
    )
}

pub fn launch_bf16_to_f32(
    request: FluxBf16ToF32Request<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    validate_common(
        request.function_handle,
        request.stream_address,
        request.values,
        request.label,
    )?;
    validate_address(request.input_bf16_device_address, "input_bf16")?;
    validate_address(request.output_f32_device_address, "output_f32")?;
    let mut input = request.input_bf16_device_address as usize as *const u16;
    let mut output = request.output_f32_device_address as usize as *mut f32;
    let mut values = request.values as u64;
    let mut args = [
        (&mut input as *mut *const u16).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut values as *mut u64).cast(),
    ];
    launch_1d(
        request.function_handle,
        request.stream_address,
        request.values,
        "flux_bf16_to_f32",
        &mut args,
    )
}

pub fn launch_bias_gelu_bf16(
    request: FluxBiasGeluBf16Request<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let total = checked_total(request.rows, request.cols, request.label)?;
    validate_common(
        request.function_handle,
        request.stream_address,
        total,
        request.label,
    )?;
    validate_address(request.input_f32_device_address, "input_f32")?;
    validate_address(request.bias_bf16_device_address, "bias_bf16")?;
    validate_address(request.output_bf16_device_address, "output_bf16")?;
    let mut input = request.input_f32_device_address as usize as *const f32;
    let mut bias = request.bias_bf16_device_address as usize as *const u16;
    let mut output = request.output_bf16_device_address as usize as *mut u16;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut args = [
        (&mut input as *mut *const f32).cast(),
        (&mut bias as *mut *const u16).cast(),
        (&mut output as *mut *mut u16).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
    ];
    launch_1d(
        request.function_handle,
        request.stream_address,
        total,
        "flux_bias_gelu_bf16",
        &mut args,
    )
}

pub fn launch_bias_gated_residual(
    request: FluxBiasGatedResidualRequest<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let total = checked_total(request.rows, request.cols, request.label)?;
    let covered_rows = request
        .gate_rows
        .checked_mul(request.rows_per_gate)
        .ok_or_else(|| format!("flux_gate_coverage_overflow:{}", request.label))?;
    if request.gate_rows == 0 || request.rows_per_gate == 0 || covered_rows < request.rows {
        return Err(format!(
            "flux_gate_coverage_invalid:{}:{covered_rows}<{}",
            request.label, request.rows
        ));
    }
    validate_common(
        request.function_handle,
        request.stream_address,
        total,
        request.label,
    )?;
    validate_address(request.residual_f32_device_address, "residual_f32")?;
    validate_address(request.update_f32_device_address, "update_f32")?;
    validate_address(request.bias_bf16_device_address, "bias_bf16")?;
    validate_address(request.gate_f32_device_address, "gate_f32")?;
    validate_address(request.output_f32_device_address, "output_f32")?;
    let mut residual = request.residual_f32_device_address as usize as *const f32;
    let mut update = request.update_f32_device_address as usize as *const f32;
    let mut bias = request.bias_bf16_device_address as usize as *const u16;
    let mut gate = request.gate_f32_device_address as usize as *const f32;
    let mut output = request.output_f32_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut gate_rows = request.gate_rows as u64;
    let mut rows_per_gate = request.rows_per_gate as u64;
    let mut args = [
        (&mut residual as *mut *const f32).cast(),
        (&mut update as *mut *const f32).cast(),
        (&mut bias as *mut *const u16).cast(),
        (&mut gate as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut gate_rows as *mut u64).cast(),
        (&mut rows_per_gate as *mut u64).cast(),
    ];
    launch_1d(
        request.function_handle,
        request.stream_address,
        total,
        "flux_bias_gated_residual",
        &mut args,
    )
}

pub fn launch_bias_add_f32(
    request: FluxBiasAddF32Request<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let total = checked_total(request.rows, request.cols, request.label)?;
    validate_common(
        request.function_handle,
        request.stream_address,
        total,
        request.label,
    )?;
    validate_address(request.output_f32_device_address, "output_f32")?;
    validate_address(request.bias_f32_device_address, "bias_f32")?;
    let mut output = request.output_f32_device_address as usize as *mut f32;
    let mut bias = request.bias_f32_device_address as usize as *const f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut args = [
        (&mut output as *mut *mut f32).cast(),
        (&mut bias as *mut *const f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
    ];
    launch_1d(
        request.function_handle,
        request.stream_address,
        total,
        "flux_bias_add_f32",
        &mut args,
    )
}

pub fn launch_gelu_tanh_f32(
    request: FluxGeluTanhF32Request<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let total = checked_total(request.rows, request.cols, request.label)?;
    validate_common(
        request.function_handle,
        request.stream_address,
        total,
        request.label,
    )?;
    validate_address(request.input_f32_device_address, "input_f32")?;
    validate_address(request.output_f32_device_address, "output_f32")?;
    let mut input = request.input_f32_device_address as usize as *const f32;
    let mut output = request.output_f32_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut input_stride_row = request.cols as u64;
    let mut input_stride_col = 1u64;
    let mut output_stride_row = request.cols as u64;
    let mut output_stride_col = 1u64;
    let mut args = [
        (&mut input as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut input_stride_row as *mut u64).cast(),
        (&mut input_stride_col as *mut u64).cast(),
        (&mut output_stride_row as *mut u64).cast(),
        (&mut output_stride_col as *mut u64).cast(),
    ];
    launch_2d_rows_cols(
        request.function_handle,
        request.stream_address,
        request.rows,
        request.cols,
        "flux_gelu_tanh_f32",
        &mut args,
    )
}

pub fn launch_gated_residual_f32(
    request: FluxGatedResidualF32Request<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let total = checked_total(request.rows, request.cols, request.label)?;
    let covered_rows = request
        .gate_rows
        .checked_mul(request.rows_per_gate)
        .ok_or_else(|| format!("flux_gate_coverage_overflow:{}", request.label))?;
    if request.gate_rows == 0 || request.rows_per_gate == 0 || covered_rows < request.rows {
        return Err(format!(
            "flux_gate_coverage_invalid:{}:{covered_rows}<{}",
            request.label, request.rows
        ));
    }
    validate_common(
        request.function_handle,
        request.stream_address,
        total,
        request.label,
    )?;
    validate_address(request.residual_f32_device_address, "residual_f32")?;
    validate_address(request.update_f32_device_address, "update_f32")?;
    validate_address(request.gate_f32_device_address, "gate_f32")?;
    validate_address(request.output_f32_device_address, "output_f32")?;
    let mut residual = request.residual_f32_device_address as usize as *const f32;
    let mut update = request.update_f32_device_address as usize as *const f32;
    let mut gate = request.gate_f32_device_address as usize as *const f32;
    let mut output = request.output_f32_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut gate_rows = request.gate_rows as u64;
    let mut rows_per_gate = request.rows_per_gate as u64;
    let mut args = [
        (&mut residual as *mut *const f32).cast(),
        (&mut update as *mut *const f32).cast(),
        (&mut gate as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut gate_rows as *mut u64).cast(),
        (&mut rows_per_gate as *mut u64).cast(),
    ];
    launch_1d(
        request.function_handle,
        request.stream_address,
        total,
        "flux_gated_residual_f32",
        &mut args,
    )
}

pub fn launch_layer_norm_f32(
    request: FluxLayerNormF32Request<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    checked_total(request.rows, request.cols, request.label)?;
    if !request.eps.is_finite() || request.eps <= 0.0 {
        return Err(format!("flux_layer_norm_eps_invalid:{}", request.label));
    }
    validate_common(
        request.function_handle,
        request.stream_address,
        request.rows,
        request.label,
    )?;
    validate_address(request.input_f32_device_address, "input_f32")?;
    validate_address(request.output_f32_device_address, "output_f32")?;
    let mut input = request.input_f32_device_address as usize as *const f32;
    let mut output = request.output_f32_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut eps = request.eps;
    let mut args = [
        (&mut input as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut eps as *mut f32).cast(),
    ];
    launch_rows(
        request.function_handle,
        request.stream_address,
        request.rows,
        "flux_layer_norm_f32",
        &mut args,
    )
}

pub fn launch_adaln_affine_f32(
    request: FluxAdalnAffineF32Request<'_>,
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let total = checked_total(request.rows, request.cols, request.label)?;
    let covered_rows = request
        .mod_rows
        .checked_mul(request.rows_per_mod)
        .ok_or_else(|| format!("flux_adaln_coverage_overflow:{}", request.label))?;
    if request.mod_rows == 0 || request.rows_per_mod == 0 || covered_rows < request.rows {
        return Err(format!(
            "flux_adaln_coverage_invalid:{}:{covered_rows}<{}",
            request.label, request.rows
        ));
    }
    validate_common(
        request.function_handle,
        request.stream_address,
        total,
        request.label,
    )?;
    validate_address(request.input_f32_device_address, "input_f32")?;
    validate_address(request.scale_f32_device_address, "scale_f32")?;
    validate_address(request.shift_f32_device_address, "shift_f32")?;
    validate_address(request.output_f32_device_address, "output_f32")?;
    let mut input = request.input_f32_device_address as usize as *const f32;
    let mut scale = request.scale_f32_device_address as usize as *const f32;
    let mut shift = request.shift_f32_device_address as usize as *const f32;
    let mut output = request.output_f32_device_address as usize as *mut f32;
    let mut rows = request.rows as u64;
    let mut cols = request.cols as u64;
    let mut mod_rows = request.mod_rows as u64;
    let mut rows_per_mod = request.rows_per_mod as u64;
    let mut args = [
        (&mut input as *mut *const f32).cast(),
        (&mut scale as *mut *const f32).cast(),
        (&mut shift as *mut *const f32).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut mod_rows as *mut u64).cast(),
        (&mut rows_per_mod as *mut u64).cast(),
    ];
    launch_1d(
        request.function_handle,
        request.stream_address,
        total,
        "flux_adaln_affine_f32",
        &mut args,
    )
}

fn launch_1d(
    function_handle: usize,
    stream_address: u64,
    values: usize,
    operation: &'static str,
    args: &mut [*mut c_void],
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let driver = driver_api()?;
    let block = 256u32;
    let grid = u32::try_from((values as u64).div_ceil(u64::from(block)).clamp(1, 65_535))
        .map_err(|_| format!("{operation}_grid_overflow"))?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            function_handle as CudaFunction,
            grid,
            1,
            1,
            block,
            1,
            1,
            0,
            stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(format!("{operation}_launch_failed:{status}"));
    }
    Ok(FluxJointFfnPointwiseReceipt {
        operation,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

fn launch_rows(
    function_handle: usize,
    stream_address: u64,
    rows: usize,
    operation: &'static str,
    args: &mut [*mut c_void],
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let driver = driver_api()?;
    let block = 256u32;
    let grid = u32::try_from((rows as u64).clamp(1, 65_535))
        .map_err(|_| format!("{operation}_grid_overflow"))?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            function_handle as CudaFunction,
            grid,
            1,
            1,
            block,
            1,
            1,
            0,
            stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(format!("{operation}_launch_failed:{status}"));
    }
    Ok(FluxJointFfnPointwiseReceipt {
        operation,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

fn launch_2d_rows_cols(
    function_handle: usize,
    stream_address: u64,
    rows: usize,
    cols: usize,
    operation: &'static str,
    args: &mut [*mut c_void],
) -> Result<FluxJointFfnPointwiseReceipt, String> {
    let driver = driver_api()?;
    let block = 256u32;
    let grid_x = u32::try_from((cols as u64).div_ceil(u64::from(block)).clamp(1, 65_535))
        .map_err(|_| format!("{operation}_grid_x_overflow"))?;
    let grid_y = u32::try_from((rows as u64).clamp(1, 65_535))
        .map_err(|_| format!("{operation}_grid_y_overflow"))?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            function_handle as CudaFunction,
            grid_x,
            grid_y,
            1,
            block,
            1,
            1,
            0,
            stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(format!("{operation}_launch_failed:{status}"));
    }
    Ok(FluxJointFfnPointwiseReceipt {
        operation,
        elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        launch_count: 1,
        completion_deferred_to_caller: true,
    })
}

fn checked_total(rows: usize, cols: usize, label: &str) -> Result<usize, String> {
    if rows == 0 || cols == 0 {
        return Err(format!("flux_pointwise_empty_shape:{label}"));
    }
    rows.checked_mul(cols)
        .ok_or_else(|| format!("flux_pointwise_shape_overflow:{label}"))
}

fn validate_common(
    function_handle: usize,
    _stream_address: u64,
    values: usize,
    label: &str,
) -> Result<(), String> {
    if label.trim().is_empty() {
        return Err("flux_pointwise_empty_label".into());
    }
    // A zero CUDA stream address is the valid borrowed process-default stream.
    if function_handle == 0 || values == 0 {
        return Err(format!("flux_pointwise_invalid_launch:{label}"));
    }
    Ok(())
}

fn validate_address(address: u64, name: &str) -> Result<(), String> {
    if address == 0 {
        Err(format!("flux_pointwise_null_address:{name}"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gated_residual_rejects_insufficient_gate_coverage_before_driver_use() {
        let result = launch_bias_gated_residual(FluxBiasGatedResidualRequest {
            function_handle: 1,
            residual_f32_device_address: 1,
            update_f32_device_address: 2,
            bias_bf16_device_address: 3,
            gate_f32_device_address: 4,
            output_f32_device_address: 5,
            rows: 8,
            cols: 32,
            gate_rows: 1,
            rows_per_gate: 4,
            stream_address: 6,
            label: "test",
        });
        assert!(matches!(result, Err(error) if error.contains("gate_coverage_invalid")));
    }

    #[test]
    fn conversion_rejects_null_addresses_before_driver_use() {
        let result = launch_f32_to_bf16(FluxF32ToBf16Request {
            function_handle: 1,
            input_f32_device_address: 0,
            output_bf16_device_address: 2,
            values: 32,
            stream_address: 3,
            label: "test",
        });
        assert!(matches!(result, Err(error) if error.contains("null_address:input_f32")));

        let result = launch_bf16_to_f32(FluxBf16ToF32Request {
            function_handle: 1,
            input_bf16_device_address: 2,
            output_f32_device_address: 0,
            values: 32,
            stream_address: 3,
            label: "test",
        });
        assert!(matches!(result, Err(error) if error.contains("null_address:output_f32")));
    }

    #[test]
    fn borrowed_f32_requests_reject_invalid_inputs_before_driver_use() {
        let bias = launch_bias_add_f32(FluxBiasAddF32Request {
            function_handle: 1,
            output_f32_device_address: 0,
            bias_f32_device_address: 2,
            rows: 1,
            cols: 8,
            stream_address: 0,
            label: "test",
        });
        assert!(matches!(bias, Err(error) if error.contains("null_address:output_f32")));

        let gated = launch_gated_residual_f32(FluxGatedResidualF32Request {
            function_handle: 1,
            residual_f32_device_address: 1,
            update_f32_device_address: 2,
            gate_f32_device_address: 3,
            output_f32_device_address: 4,
            rows: 8,
            cols: 32,
            gate_rows: 1,
            rows_per_gate: 4,
            stream_address: 0,
            label: "test",
        });
        assert!(matches!(gated, Err(error) if error.contains("gate_coverage_invalid")));
    }
}
