//! CUDA-owned launch lifecycle for fused Q4 gate/up/SiLU projections.
//!
//! The caller retains model policy, payload leases, and completion ownership.
//! This layer validates the complete fused request, owns CUDA argument packing,
//! and submits quantization plus the fused body kernel in deterministic order.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use crate::raw_quant_projection_runtime::{
    CudaQ4Q6ProjectionLaunchObserver, CudaQ4Q6ProjectionLaunchSpec, CudaQ4Q8ActivationScratch,
};
use crate::{
    CudaQ4GateUpSiluLaunchReceipt, CudaQ4GateUpSiluPlan, CudaQ4Q6ProjectionFunctionTable,
    CudaQ4Q6ProjectionKernel,
};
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
static EXECUTION_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static EXECUTION_SUCCESSES: AtomicU64 = AtomicU64::new(0);
static EXECUTION_FAILURES: AtomicU64 = AtomicU64::new(0);
static FUSED_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static Q8_QUANTIZE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static LAUNCHES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static EXECUTION_ELAPSED_US: AtomicU64 = AtomicU64::new(0);
static QUANTIZE_ELAPSED_US: AtomicU64 = AtomicU64::new(0);

fn driver_api() -> Result<DriverApi, CudaQ4GateUpRuntimeError> {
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
        .map_err(CudaQ4GateUpRuntimeError::DriverUnavailable)
}

#[derive(Clone, Copy)]
pub struct CudaQ4GateUpExecutionRequest<'a> {
    pub function_table: CudaQ4Q6ProjectionFunctionTable,
    pub plan: CudaQ4GateUpSiluPlan,
    pub gate_payload_device_address: u64,
    pub up_payload_device_address: u64,
    pub input_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub q8_activation: Option<CudaQ4Q8ActivationScratch>,
    pub q8_activation_ready: bool,
    pub role: &'a str,
    pub label: &'a str,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4GateUpExecutionReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub launch: CudaQ4GateUpSiluLaunchReceipt,
    pub elapsed_us: u64,
    pub quantize_us: u64,
    pub launch_count: u32,
    pub launches_avoided: usize,
    pub q8_activation_used: bool,
    pub q8_activation_quantized: bool,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4GateUpRuntimeStats {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub execution_attempts: u64,
    pub execution_successes: u64,
    pub execution_failures: u64,
    pub fused_launches: u64,
    pub q8_quantize_launches: u64,
    pub launches_avoided: u64,
    pub execution_elapsed_us: u64,
    pub quantize_elapsed_us: u64,
}

pub fn stats_snapshot() -> CudaQ4GateUpRuntimeStats {
    CudaQ4GateUpRuntimeStats {
        schema_version: "lokai.cuda_q4_gate_up_runtime_stats.v1",
        control_owner: "lokai_backend_cuda::q4_gate_up_runtime",
        execution_attempts: EXECUTION_ATTEMPTS.load(Ordering::Relaxed),
        execution_successes: EXECUTION_SUCCESSES.load(Ordering::Relaxed),
        execution_failures: EXECUTION_FAILURES.load(Ordering::Relaxed),
        fused_launches: FUSED_LAUNCHES.load(Ordering::Relaxed),
        q8_quantize_launches: Q8_QUANTIZE_LAUNCHES.load(Ordering::Relaxed),
        launches_avoided: LAUNCHES_AVOIDED.load(Ordering::Relaxed),
        execution_elapsed_us: EXECUTION_ELAPSED_US.load(Ordering::Relaxed),
        quantize_elapsed_us: QUANTIZE_ELAPSED_US.load(Ordering::Relaxed),
    }
}

pub fn stats_reset() {
    EXECUTION_ATTEMPTS.store(0, Ordering::Relaxed);
    EXECUTION_SUCCESSES.store(0, Ordering::Relaxed);
    EXECUTION_FAILURES.store(0, Ordering::Relaxed);
    FUSED_LAUNCHES.store(0, Ordering::Relaxed);
    Q8_QUANTIZE_LAUNCHES.store(0, Ordering::Relaxed);
    LAUNCHES_AVOIDED.store(0, Ordering::Relaxed);
    EXECUTION_ELAPSED_US.store(0, Ordering::Relaxed);
    QUANTIZE_ELAPSED_US.store(0, Ordering::Relaxed);
}

#[derive(Clone, Debug, PartialEq)]
pub enum CudaQ4GateUpRuntimeError {
    EmptyLabel,
    EmptyRole,
    NullDeviceAddress(&'static str),
    EmptyShape,
    GridOverflow,
    UnsupportedKernel(CudaQ4Q6ProjectionKernel),
    FunctionMissing(CudaQ4Q6ProjectionKernel),
    Q8ScratchUnexpected,
    Q8ActivationReadyUnexpected,
    Q8ScratchMissing,
    Q8ScratchTooSmall { required: usize, available: usize },
    Q8FunctionMissing,
    DriverUnavailable(String),
    Observer(String),
    LaunchFailed { stage: &'static str, status: i32 },
}

impl fmt::Display for CudaQ4GateUpRuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for CudaQ4GateUpRuntimeError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValidatedRequest {
    fused_function: usize,
    quantize_function: Option<usize>,
    scratch: Option<CudaQ4Q8ActivationScratch>,
}

fn checked_address(address: u64, name: &'static str) -> Result<(), CudaQ4GateUpRuntimeError> {
    if address == 0 {
        return Err(CudaQ4GateUpRuntimeError::NullDeviceAddress(name));
    }
    usize::try_from(address)
        .map(|_| ())
        .map_err(|_| CudaQ4GateUpRuntimeError::GridOverflow)
}

fn kernel_uses_q8(kernel: CudaQ4Q6ProjectionKernel) -> Option<bool> {
    match kernel {
        CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluWarpRow
        | CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluBatchWarpTile4PackedFactors => Some(false),
        CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow
        | CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8Rows2Shared
        | CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4
        | CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8
        | CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4 => Some(true),
        _ => None,
    }
}

fn validate_request(
    request: &CudaQ4GateUpExecutionRequest<'_>,
) -> Result<ValidatedRequest, CudaQ4GateUpRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaQ4GateUpRuntimeError::EmptyLabel);
    }
    if request.role.is_empty() {
        return Err(CudaQ4GateUpRuntimeError::EmptyRole);
    }
    if request.plan.batch_size == 0 || request.plan.rows == 0 || request.plan.cols == 0 {
        return Err(CudaQ4GateUpRuntimeError::EmptyShape);
    }
    checked_address(request.gate_payload_device_address, "gate_payload")?;
    checked_address(request.up_payload_device_address, "up_payload")?;
    checked_address(request.input_device_address, "input")?;
    checked_address(request.output_device_address, "output")?;
    let q8 = kernel_uses_q8(request.plan.kernel).ok_or(
        CudaQ4GateUpRuntimeError::UnsupportedKernel(request.plan.kernel),
    )?;
    let fused_function = request
        .function_table
        .function_handle(request.plan.kernel)
        .ok_or(CudaQ4GateUpRuntimeError::FunctionMissing(
            request.plan.kernel,
        ))?;
    let required = request
        .plan
        .batch_size
        .checked_mul(request.plan.cols)
        .ok_or(CudaQ4GateUpRuntimeError::GridOverflow)?;
    let (quantize_function, scratch) = if q8 {
        let scratch = request
            .q8_activation
            .ok_or(CudaQ4GateUpRuntimeError::Q8ScratchMissing)?;
        checked_address(scratch.values_device_address, "q8_values")?;
        checked_address(scratch.scales_device_address, "q8_scales")?;
        if scratch.capacity_values < required {
            return Err(CudaQ4GateUpRuntimeError::Q8ScratchTooSmall {
                required,
                available: scratch.capacity_values,
            });
        }
        let quantize_function = if request.q8_activation_ready {
            None
        } else {
            Some(
                request
                    .function_table
                    .q8_activation_quantize_function_handle()
                    .ok_or(CudaQ4GateUpRuntimeError::Q8FunctionMissing)?,
            )
        };
        (quantize_function, Some(scratch))
    } else {
        if request.q8_activation_ready {
            return Err(CudaQ4GateUpRuntimeError::Q8ActivationReadyUnexpected);
        }
        if request.q8_activation.is_some() {
            return Err(CudaQ4GateUpRuntimeError::Q8ScratchUnexpected);
        }
        (None, None)
    };
    Ok(ValidatedRequest {
        fused_function,
        quantize_function,
        scratch,
    })
}

pub fn launch_q4_gate_up_silu(
    request: CudaQ4GateUpExecutionRequest<'_>,
    observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<CudaQ4GateUpExecutionReceipt, CudaQ4GateUpRuntimeError> {
    EXECUTION_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_q4_gate_up_silu_inner(request, observer);
    match &result {
        Ok(receipt) => record_external_execution(receipt),
        Err(_) => {
            EXECUTION_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

/// Mirrors an execution owned by an independently linked component into the
/// host-visible counters without relaunching any device work.
pub fn record_external_execution(receipt: &CudaQ4GateUpExecutionReceipt) {
    EXECUTION_SUCCESSES.fetch_add(1, Ordering::Relaxed);
    FUSED_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Q8_QUANTIZE_LAUNCHES.fetch_add(
        u64::from(receipt.q8_activation_quantized),
        Ordering::Relaxed,
    );
    LAUNCHES_AVOIDED.fetch_add(receipt.launches_avoided as u64, Ordering::Relaxed);
    EXECUTION_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
    QUANTIZE_ELAPSED_US.fetch_add(receipt.quantize_us, Ordering::Relaxed);
}

pub fn record_component_execution(receipt: &CudaQ4GateUpExecutionReceipt) {
    EXECUTION_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    record_external_execution(receipt);
}

fn launch_q4_gate_up_silu_inner(
    request: CudaQ4GateUpExecutionRequest<'_>,
    observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<CudaQ4GateUpExecutionReceipt, CudaQ4GateUpRuntimeError> {
    let validated = validate_request(&request)?;
    let driver = driver_api()?;
    let plan = request.plan;
    let stream = request.stream_address as usize as CudaStream;
    let mut input = request.input_device_address as usize as *const f32;
    let mut gate_payload = request.gate_payload_device_address as usize as *const u8;
    let mut up_payload = request.up_payload_device_address as usize as *const u8;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut batch = plan.batch_size as u64;
    let mut rows = plan.rows as u64;
    let mut cols = plan.cols as u64;
    let started = Instant::now();
    let mut quantize_us = 0;
    let mut launch_count = 1;

    let status = if let Some(scratch) = validated.scratch {
        if !request.q8_activation_ready {
            let groups = plan
                .batch_size
                .checked_mul(plan.cols)
                .ok_or(CudaQ4GateUpRuntimeError::GridOverflow)?
                / 32;
            let warps = (plan.threads / 32) as usize;
            if warps == 0 {
                return Err(CudaQ4GateUpRuntimeError::GridOverflow);
            }
            let grid = u32::try_from(groups.div_ceil(warps))
                .map_err(|_| CudaQ4GateUpRuntimeError::GridOverflow)?;
            let mut values = scratch.values_device_address as usize as *mut i8;
            let mut scales = scratch.scales_device_address as usize as *mut f32;
            let mut quantize_args = [
                (&mut input as *mut *const f32).cast(),
                (&mut values as *mut *mut i8).cast(),
                (&mut scales as *mut *mut f32).cast(),
                (&mut batch as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
            ];
            let spec = CudaQ4Q6ProjectionLaunchSpec {
                stage: "q8_activation_quantize",
                role: "quantize",
                kernel: "q8_activation_warp",
                stream_address: request.stream_address,
                batch_size: plan.batch_size,
                rows: groups,
                cols: 32,
            };
            let token = observer
                .begin(spec)
                .map_err(CudaQ4GateUpRuntimeError::Observer)?;
            let quantize_started = Instant::now();
            let quantize_status = unsafe {
                (driver.launch_kernel)(
                    validated.quantize_function.expect("validated Q8 function") as CudaFunction,
                    grid,
                    1,
                    1,
                    plan.threads,
                    1,
                    1,
                    0,
                    stream,
                    quantize_args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            quantize_us = quantize_started.elapsed().as_micros() as u64;
            observer
                .finish(token, quantize_status)
                .map_err(CudaQ4GateUpRuntimeError::Observer)?;
            if quantize_status != 0 {
                return Err(CudaQ4GateUpRuntimeError::LaunchFailed {
                    stage: "q8_activation_quantize",
                    status: quantize_status,
                });
            }
            launch_count += 1;
        }
        let mut values = scratch.values_device_address as usize as *const i8;
        let mut scales = scratch.scales_device_address as usize as *const f32;
        let mut args = [
            (&mut values as *mut *const i8).cast(),
            (&mut scales as *mut *const f32).cast(),
            (&mut gate_payload as *mut *const u8).cast(),
            (&mut up_payload as *mut *const u8).cast(),
            (&mut output as *mut *mut f32).cast(),
            (&mut batch as *mut u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut cols as *mut u64).cast(),
        ];
        launch_fused(
            &driver,
            validated.fused_function,
            &request,
            args.as_mut_ptr(),
            stream,
            observer,
        )?
    } else {
        let mut tile = 4u32;
        let mut args = [
            (&mut input as *mut *const f32).cast(),
            (&mut gate_payload as *mut *const u8).cast(),
            (&mut up_payload as *mut *const u8).cast(),
            (&mut output as *mut *mut f32).cast(),
            (&mut batch as *mut u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut cols as *mut u64).cast(),
            std::ptr::null_mut(),
        ];
        if plan.kernel == CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluBatchWarpTile4PackedFactors {
            args[7] = (&mut tile as *mut u32).cast();
        }
        launch_fused(
            &driver,
            validated.fused_function,
            &request,
            args.as_mut_ptr(),
            stream,
            observer,
        )?
    };
    if status != 0 {
        return Err(CudaQ4GateUpRuntimeError::LaunchFailed {
            stage: "q4_gate_up_silu",
            status,
        });
    }
    let elapsed_us = started.elapsed().as_micros() as u64;
    Ok(CudaQ4GateUpExecutionReceipt {
        schema_version: "lokai.cuda_q4_gate_up_execution.v1",
        control_owner: "lokai_backend_cuda::q4_gate_up_runtime",
        launch: CudaQ4GateUpSiluLaunchReceipt::from_launch(
            request.function_table,
            plan,
            elapsed_us,
        ),
        elapsed_us,
        quantize_us,
        launch_count,
        launches_avoided: plan.launches_avoided,
        q8_activation_used: validated.scratch.is_some(),
        q8_activation_quantized: validated.scratch.is_some() && !request.q8_activation_ready,
        completion_deferred_to_caller: true,
    })
}

fn launch_fused(
    driver: &DriverApi,
    function: usize,
    request: &CudaQ4GateUpExecutionRequest<'_>,
    args: *mut *mut c_void,
    stream: CudaStream,
    observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<i32, CudaQ4GateUpRuntimeError> {
    let plan = request.plan;
    let spec = CudaQ4Q6ProjectionLaunchSpec {
        stage: "q4_gate_up_silu",
        role: request.role,
        kernel: plan.kernel.symbol(),
        stream_address: request.stream_address,
        batch_size: plan.batch_size,
        rows: plan.rows,
        cols: plan.cols,
    };
    let token = observer
        .begin(spec)
        .map_err(CudaQ4GateUpRuntimeError::Observer)?;
    let status = unsafe {
        (driver.launch_kernel)(
            function as CudaFunction,
            plan.grid_x,
            plan.grid_y,
            1,
            plan.threads,
            1,
            1,
            0,
            stream,
            args,
            std::ptr::null_mut(),
        )
    };
    observer
        .finish(token, status)
        .map_err(CudaQ4GateUpRuntimeError::Observer)?;
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{plan_q4_gate_up_silu, CudaQ4GateUpSiluRequest, CudaQ4Q6ProjectionModuleSource};

    fn table() -> CudaQ4Q6ProjectionFunctionTable {
        CudaQ4Q6ProjectionFunctionTable::new(
            1,
            CudaQ4Q6ProjectionModuleSource::LegacySharedModule,
            [11, 12, 13, 14, 15, 16],
        )
        .unwrap()
        .with_q4_gate_up_silu_warp_row_function_handle(21)
        .unwrap()
        .with_q4_gate_up_silu_q8_warp_row_function_handle(22)
        .unwrap()
        .with_q4_q8_warp_row_function_handles(23, 24)
        .unwrap()
    }

    fn plan(q8: bool) -> CudaQ4GateUpSiluPlan {
        plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
            batch_size: 1,
            rows: 64,
            cols: 256,
            threads: 128,
            q8_activation_dp4a: q8,
        })
        .unwrap()
    }

    fn request(q8: bool) -> CudaQ4GateUpExecutionRequest<'static> {
        CudaQ4GateUpExecutionRequest {
            function_table: table(),
            plan: plan(q8),
            gate_payload_device_address: 1,
            up_payload_device_address: 2,
            input_device_address: 3,
            output_device_address: 4,
            stream_address: 0,
            q8_activation: q8.then_some(CudaQ4Q8ActivationScratch {
                values_device_address: 5,
                scales_device_address: 6,
                capacity_values: 256,
            }),
            q8_activation_ready: false,
            role: "ffn_gate_up",
            label: "test.ffn_gate_up",
        }
    }

    #[test]
    fn q4_and_q8_fused_requests_validate_without_host_objects() {
        for q8 in [false, true] {
            let validated = validate_request(&request(q8)).unwrap();
            assert_ne!(validated.fused_function, 0);
            assert_eq!(validated.scratch.is_some(), q8);
            assert_eq!(validated.quantize_function.is_some(), q8);
        }
    }

    #[test]
    fn prequantized_q8_skips_only_the_quantizer() {
        let mut candidate = request(true);
        candidate.q8_activation_ready = true;
        let validated = validate_request(&candidate).unwrap();
        assert!(validated.scratch.is_some());
        assert!(validated.quantize_function.is_none());

        candidate = request(false);
        candidate.q8_activation_ready = true;
        assert_eq!(
            validate_request(&candidate),
            Err(CudaQ4GateUpRuntimeError::Q8ActivationReadyUnexpected)
        );
    }

    #[test]
    fn pointer_identity_and_scratch_capacity_fail_closed() {
        let mut candidate = request(false);
        candidate.gate_payload_device_address = 0;
        assert_eq!(
            validate_request(&candidate),
            Err(CudaQ4GateUpRuntimeError::NullDeviceAddress("gate_payload"))
        );
        candidate = request(true);
        candidate.q8_activation.as_mut().unwrap().capacity_values = 255;
        assert_eq!(
            validate_request(&candidate),
            Err(CudaQ4GateUpRuntimeError::Q8ScratchTooSmall {
                required: 256,
                available: 255,
            })
        );
    }

    #[test]
    fn scratch_and_plan_quantization_must_match() {
        let mut candidate = request(false);
        candidate.q8_activation = Some(CudaQ4Q8ActivationScratch {
            values_device_address: 5,
            scales_device_address: 6,
            capacity_values: 256,
        });
        assert_eq!(
            validate_request(&candidate),
            Err(CudaQ4GateUpRuntimeError::Q8ScratchUnexpected)
        );
        candidate = request(true);
        candidate.q8_activation = None;
        assert_eq!(
            validate_request(&candidate),
            Err(CudaQ4GateUpRuntimeError::Q8ScratchMissing)
        );
    }
}
