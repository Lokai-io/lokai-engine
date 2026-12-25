//! Rust-owned launch lifecycle for attested Q4_K/Q6_K CUDA projections.
//!
//! Callers retain model policy and source/payload ownership. This layer owns
//! pointer validation, kernel binding, argument packing, ordered submission,
//! and launch failure semantics without depending on Python or tensor objects.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use crate::{
    CudaQ4GroupedProjectionLaunchReceipt, CudaQ4GroupedProjectionPlan,
    CudaQ4Q6ProjectionFunctionTable, CudaQ4Q6ProjectionKernel, CudaQ4Q6ProjectionLaunchReceipt,
    CudaQ4Q6ProjectionPlan, CudaQ4Q6Quantization,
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
static Q4_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static Q6_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static Q8_ACTIVATION_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static Q8_ACTIVATION_REUSES: AtomicU64 = AtomicU64::new(0);
static Q4_Q8_RESIDUAL_FUSED_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static PROJECTION_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static QUANTIZE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static EXECUTION_ELAPSED_US: AtomicU64 = AtomicU64::new(0);
static QUANTIZE_ELAPSED_US: AtomicU64 = AtomicU64::new(0);

fn driver_api() -> Result<DriverApi, CudaQ4Q6ProjectionRuntimeError> {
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
        .map_err(CudaQ4Q6ProjectionRuntimeError::DriverUnavailable)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQ4Q8ActivationScratch {
    pub values_device_address: u64,
    pub scales_device_address: u64,
    pub capacity_values: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaQ4Q8ResidualFusion {
    pub residual_device_address: u64,
    pub scale: f32,
}

#[derive(Clone, Copy)]
pub struct CudaQ4Q6ProjectionExecutionRequest<'a> {
    pub function_table: CudaQ4Q6ProjectionFunctionTable,
    pub plan: CudaQ4Q6ProjectionPlan,
    pub payload_device_address: u64,
    pub input_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub alpha: f32,
    pub beta: f32,
    pub q8_activation: Option<CudaQ4Q8ActivationScratch>,
    pub q8_activation_ready: bool,
    pub q4_q8_residual_fusion: Option<CudaQ4Q8ResidualFusion>,
    pub role: &'a str,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQ4Q6ProjectionLaunchSpec<'a> {
    pub stage: &'static str,
    pub role: &'a str,
    pub kernel: &'static str,
    pub stream_address: u64,
    pub batch_size: usize,
    pub rows: usize,
    pub cols: usize,
}

pub trait CudaQ4Q6ProjectionLaunchObserver {
    fn begin(&mut self, spec: CudaQ4Q6ProjectionLaunchSpec<'_>) -> Result<u64, String>;
    fn finish(&mut self, token: u64, launch_status: i32) -> Result<(), String>;
}

#[derive(Default)]
pub struct NoopCudaQ4Q6ProjectionLaunchObserver {
    next_token: u64,
}

impl CudaQ4Q6ProjectionLaunchObserver for NoopCudaQ4Q6ProjectionLaunchObserver {
    fn begin(&mut self, _spec: CudaQ4Q6ProjectionLaunchSpec<'_>) -> Result<u64, String> {
        self.next_token = self.next_token.saturating_add(1);
        Ok(self.next_token)
    }

    fn finish(&mut self, _token: u64, _launch_status: i32) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CudaQ4Q6ProjectionExecutionReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub launch: CudaQ4Q6ProjectionLaunchReceipt,
    pub elapsed_us: u64,
    pub quantize_us: u64,
    pub launch_count: u32,
    pub q8_activation_used: bool,
    pub q8_activation_reused: bool,
    pub q4_q8_residual_fused: bool,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy)]
pub struct CudaQ4GroupedProjectionExecutionRequest<'a> {
    pub function_table: CudaQ4Q6ProjectionFunctionTable,
    pub plan: CudaQ4GroupedProjectionPlan,
    pub payload_device_addresses: [u64; 4],
    pub output_offsets: [u64; 4],
    pub output_rows: [u64; 4],
    pub input_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub alpha: f32,
    pub beta: f32,
    pub q8_activation: Option<CudaQ4Q8ActivationScratch>,
    pub q8_activation_ready: bool,
    pub role: &'a str,
    pub label: &'a str,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CudaQ4GroupedProjectionExecutionReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub launch: CudaQ4GroupedProjectionLaunchReceipt,
    pub elapsed_us: u64,
    pub quantize_us: u64,
    pub launch_count: u32,
    pub projection_count: u32,
    pub launches_avoided: u32,
    pub q8_activation_used: bool,
    pub q8_activation_reused: bool,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4Q6ProjectionRuntimeStats {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub execution_attempts: u64,
    pub execution_successes: u64,
    pub execution_failures: u64,
    pub q4_executions: u64,
    pub q6_executions: u64,
    pub q8_activation_executions: u64,
    pub q8_activation_reuses: u64,
    pub q4_q8_residual_fused_executions: u64,
    pub projection_launches: u64,
    pub quantize_launches: u64,
    pub execution_elapsed_us: u64,
    pub quantize_elapsed_us: u64,
}

pub fn stats_snapshot() -> CudaQ4Q6ProjectionRuntimeStats {
    CudaQ4Q6ProjectionRuntimeStats {
        schema_version: "lokai.cuda_q4_q6_projection_runtime_stats.v1",
        control_owner: "lokai_backend_cuda::raw_quant_projection_runtime",
        execution_attempts: EXECUTION_ATTEMPTS.load(Ordering::Relaxed),
        execution_successes: EXECUTION_SUCCESSES.load(Ordering::Relaxed),
        execution_failures: EXECUTION_FAILURES.load(Ordering::Relaxed),
        q4_executions: Q4_EXECUTIONS.load(Ordering::Relaxed),
        q6_executions: Q6_EXECUTIONS.load(Ordering::Relaxed),
        q8_activation_executions: Q8_ACTIVATION_EXECUTIONS.load(Ordering::Relaxed),
        q8_activation_reuses: Q8_ACTIVATION_REUSES.load(Ordering::Relaxed),
        q4_q8_residual_fused_executions: Q4_Q8_RESIDUAL_FUSED_EXECUTIONS.load(Ordering::Relaxed),
        projection_launches: PROJECTION_LAUNCHES.load(Ordering::Relaxed),
        quantize_launches: QUANTIZE_LAUNCHES.load(Ordering::Relaxed),
        execution_elapsed_us: EXECUTION_ELAPSED_US.load(Ordering::Relaxed),
        quantize_elapsed_us: QUANTIZE_ELAPSED_US.load(Ordering::Relaxed),
    }
}

pub fn stats_reset() {
    EXECUTION_ATTEMPTS.store(0, Ordering::Relaxed);
    EXECUTION_SUCCESSES.store(0, Ordering::Relaxed);
    EXECUTION_FAILURES.store(0, Ordering::Relaxed);
    Q4_EXECUTIONS.store(0, Ordering::Relaxed);
    Q6_EXECUTIONS.store(0, Ordering::Relaxed);
    Q8_ACTIVATION_EXECUTIONS.store(0, Ordering::Relaxed);
    Q8_ACTIVATION_REUSES.store(0, Ordering::Relaxed);
    Q4_Q8_RESIDUAL_FUSED_EXECUTIONS.store(0, Ordering::Relaxed);
    PROJECTION_LAUNCHES.store(0, Ordering::Relaxed);
    QUANTIZE_LAUNCHES.store(0, Ordering::Relaxed);
    EXECUTION_ELAPSED_US.store(0, Ordering::Relaxed);
    QUANTIZE_ELAPSED_US.store(0, Ordering::Relaxed);
}

#[derive(Clone, Debug, PartialEq)]
pub enum CudaQ4Q6ProjectionRuntimeError {
    EmptyLabel,
    EmptyRole,
    NullDeviceAddress(&'static str),
    EmptyShape,
    NonFiniteScale,
    GridOverflow,
    PlanKernelMismatch,
    GroupedSpecMismatch,
    GroupedOutputOverlap,
    FunctionMissing(CudaQ4Q6ProjectionKernel),
    Q8UnsupportedQuantization,
    Q8PlanRequired,
    Q8ScratchMissing,
    Q8ScratchTooSmall { required: usize, available: usize },
    Q8FunctionMissing,
    Q4Q8ResidualFusionUnsupported,
    DriverUnavailable(String),
    Observer(String),
    LaunchFailed { stage: &'static str, status: i32 },
}

impl fmt::Display for CudaQ4Q6ProjectionRuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for CudaQ4Q6ProjectionRuntimeError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValidatedProjection {
    function: usize,
    kernel: CudaQ4Q6ProjectionKernel,
    quantize_function: Option<usize>,
    scratch: Option<CudaQ4Q8ActivationScratch>,
}

fn is_q8_kernel(kernel: CudaQ4Q6ProjectionKernel) -> bool {
    matches!(
        kernel,
        CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow
            | CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4
            | CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8
            | CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4
    )
}

fn checked_address(
    address: u64,
    name: &'static str,
) -> Result<usize, CudaQ4Q6ProjectionRuntimeError> {
    if address == 0 {
        return Err(CudaQ4Q6ProjectionRuntimeError::NullDeviceAddress(name));
    }
    usize::try_from(address).map_err(|_| CudaQ4Q6ProjectionRuntimeError::GridOverflow)
}

fn validate_request(
    request: &CudaQ4Q6ProjectionExecutionRequest<'_>,
) -> Result<ValidatedProjection, CudaQ4Q6ProjectionRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaQ4Q6ProjectionRuntimeError::EmptyLabel);
    }
    if request.role.is_empty() {
        return Err(CudaQ4Q6ProjectionRuntimeError::EmptyRole);
    }
    checked_address(request.payload_device_address, "payload")?;
    checked_address(request.input_device_address, "input")?;
    checked_address(request.output_device_address, "output")?;
    if request.plan.batch_size == 0 || request.plan.rows == 0 || request.plan.cols == 0 {
        return Err(CudaQ4Q6ProjectionRuntimeError::EmptyShape);
    }
    if request.plan.batch_size > u32::MAX as usize || request.plan.rows > u32::MAX as usize {
        return Err(CudaQ4Q6ProjectionRuntimeError::GridOverflow);
    }
    if !request.alpha.is_finite() || !request.beta.is_finite() {
        return Err(CudaQ4Q6ProjectionRuntimeError::NonFiniteScale);
    }
    let q8_requested = request.q8_activation.is_some();
    if q8_requested != is_q8_kernel(request.plan.kernel) {
        return Err(CudaQ4Q6ProjectionRuntimeError::Q8PlanRequired);
    }
    let projection_kernel = if request.q4_q8_residual_fusion.is_some() {
        if request.plan.quantization != CudaQ4Q6Quantization::Q4K || request.beta != 0.0 {
            return Err(CudaQ4Q6ProjectionRuntimeError::Q4Q8ResidualFusionUnsupported);
        }
        let fusion = request
            .q4_q8_residual_fusion
            .expect("checked residual fusion");
        checked_address(fusion.residual_device_address, "residual")?;
        if !fusion.scale.is_finite() {
            return Err(CudaQ4Q6ProjectionRuntimeError::NonFiniteScale);
        }
        match request.plan.kernel {
            CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow => {
                CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual
            }
            CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4 => {
                CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual
            }
            _ => return Err(CudaQ4Q6ProjectionRuntimeError::Q4Q8ResidualFusionUnsupported),
        }
    } else {
        request.plan.kernel
    };
    let function = request
        .function_table
        .function_handle(projection_kernel)
        .ok_or(CudaQ4Q6ProjectionRuntimeError::FunctionMissing(
            projection_kernel,
        ))?;
    if function == 0 {
        return Err(CudaQ4Q6ProjectionRuntimeError::FunctionMissing(
            request.plan.kernel,
        ));
    }
    let (quantize_function, scratch) = match request.q8_activation {
        Some(scratch) => {
            if request.plan.quantization != CudaQ4Q6Quantization::Q4K {
                return Err(CudaQ4Q6ProjectionRuntimeError::Q8UnsupportedQuantization);
            }
            checked_address(scratch.values_device_address, "q8_values")?;
            checked_address(scratch.scales_device_address, "q8_scales")?;
            let required = request
                .plan
                .batch_size
                .checked_mul(request.plan.cols)
                .ok_or(CudaQ4Q6ProjectionRuntimeError::GridOverflow)?;
            if scratch.capacity_values < required {
                return Err(CudaQ4Q6ProjectionRuntimeError::Q8ScratchTooSmall {
                    required,
                    available: scratch.capacity_values,
                });
            }
            let quantize = request
                .function_table
                .q8_activation_quantize_function_handle()
                .ok_or(CudaQ4Q6ProjectionRuntimeError::Q8FunctionMissing)?;
            (Some(quantize), Some(scratch))
        }
        None => (None, None),
    };
    Ok(ValidatedProjection {
        function,
        kernel: projection_kernel,
        quantize_function,
        scratch,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValidatedGroupedProjection {
    function: usize,
    quantize_function: Option<usize>,
    scratch: Option<CudaQ4Q8ActivationScratch>,
}

fn validate_grouped_request(
    request: &CudaQ4GroupedProjectionExecutionRequest<'_>,
) -> Result<ValidatedGroupedProjection, CudaQ4Q6ProjectionRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaQ4Q6ProjectionRuntimeError::EmptyLabel);
    }
    if request.role.is_empty() {
        return Err(CudaQ4Q6ProjectionRuntimeError::EmptyRole);
    }
    checked_address(request.input_device_address, "input")?;
    checked_address(request.output_device_address, "output")?;
    let q8 = match request.plan.kernel {
        CudaQ4Q6ProjectionKernel::Q4DirectGroupedWarpRowFixed4 => false,
        CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4
        | CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4
        | CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedMmvq4x128 => true,
        _ => return Err(CudaQ4Q6ProjectionRuntimeError::PlanKernelMismatch),
    };
    if !(2..=4).contains(&request.plan.projection_count)
        || request.plan.batch_size == 0
        || request.plan.max_rows == 0
        || request.plan.cols == 0
    {
        return Err(CudaQ4Q6ProjectionRuntimeError::PlanKernelMismatch);
    }
    if !request.alpha.is_finite() || !request.beta.is_finite() {
        return Err(CudaQ4Q6ProjectionRuntimeError::NonFiniteScale);
    }
    let projection_count = request.plan.projection_count;
    let mut previous_end = 0u64;
    let mut total_rows = 0u64;
    for index in 0..projection_count {
        checked_address(request.payload_device_addresses[index], "grouped_payload")?;
        let rows = request.output_rows[index];
        if rows == 0 || rows > request.plan.max_rows as u64 {
            return Err(CudaQ4Q6ProjectionRuntimeError::GroupedSpecMismatch);
        }
        let offset = request.output_offsets[index];
        if index > 0 && offset < previous_end {
            return Err(CudaQ4Q6ProjectionRuntimeError::GroupedOutputOverlap);
        }
        if q8 && offset != total_rows {
            return Err(CudaQ4Q6ProjectionRuntimeError::GroupedSpecMismatch);
        }
        previous_end = offset
            .checked_add(rows)
            .ok_or(CudaQ4Q6ProjectionRuntimeError::GridOverflow)?;
        total_rows = total_rows
            .checked_add(rows)
            .ok_or(CudaQ4Q6ProjectionRuntimeError::GridOverflow)?;
    }
    if total_rows != request.plan.max_rows as u64 {
        return Err(CudaQ4Q6ProjectionRuntimeError::GroupedSpecMismatch);
    }
    if q8 && (request.alpha.to_bits() != 1.0f32.to_bits() || request.beta != 0.0) {
        return Err(CudaQ4Q6ProjectionRuntimeError::GroupedSpecMismatch);
    }
    let function = request
        .function_table
        .function_handle(request.plan.kernel)
        .filter(|handle| *handle != 0)
        .ok_or(CudaQ4Q6ProjectionRuntimeError::FunctionMissing(
            request.plan.kernel,
        ))?;
    let (quantize_function, scratch) = if q8 {
        let scratch = request
            .q8_activation
            .ok_or(CudaQ4Q6ProjectionRuntimeError::Q8ScratchMissing)?;
        checked_address(scratch.values_device_address, "q8_values")?;
        checked_address(scratch.scales_device_address, "q8_scales")?;
        let required = request
            .plan
            .batch_size
            .checked_mul(request.plan.cols)
            .ok_or(CudaQ4Q6ProjectionRuntimeError::GridOverflow)?;
        if scratch.capacity_values < required {
            return Err(CudaQ4Q6ProjectionRuntimeError::Q8ScratchTooSmall {
                required,
                available: scratch.capacity_values,
            });
        }
        let quantize = request
            .function_table
            .q8_activation_quantize_function_handle()
            .filter(|handle| *handle != 0)
            .ok_or(CudaQ4Q6ProjectionRuntimeError::Q8FunctionMissing)?;
        (Some(quantize), Some(scratch))
    } else {
        if request.q8_activation.is_some() || request.q8_activation_ready {
            return Err(CudaQ4Q6ProjectionRuntimeError::Q8PlanRequired);
        }
        (None, None)
    };
    Ok(ValidatedGroupedProjection {
        function,
        quantize_function,
        scratch,
    })
}

pub fn launch_q4_grouped_projection(
    request: CudaQ4GroupedProjectionExecutionRequest<'_>,
    observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<CudaQ4GroupedProjectionExecutionReceipt, CudaQ4Q6ProjectionRuntimeError> {
    EXECUTION_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_q4_grouped_projection_inner(request, observer);
    match &result {
        Ok(receipt) => {
            EXECUTION_SUCCESSES.fetch_add(1, Ordering::Relaxed);
            Q4_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
            PROJECTION_LAUNCHES.fetch_add(1, Ordering::Relaxed);
            if receipt.q8_activation_used {
                Q8_ACTIVATION_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
                Q8_ACTIVATION_REUSES
                    .fetch_add(u64::from(receipt.q8_activation_reused), Ordering::Relaxed);
                QUANTIZE_LAUNCHES
                    .fetch_add(u64::from(!receipt.q8_activation_reused), Ordering::Relaxed);
                QUANTIZE_ELAPSED_US.fetch_add(receipt.quantize_us, Ordering::Relaxed);
            }
            EXECUTION_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
        }
        Err(_) => {
            EXECUTION_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

fn launch_q4_grouped_projection_inner(
    request: CudaQ4GroupedProjectionExecutionRequest<'_>,
    observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<CudaQ4GroupedProjectionExecutionReceipt, CudaQ4Q6ProjectionRuntimeError> {
    let validated = validate_grouped_request(&request)?;
    let driver = driver_api()?;
    let plan = request.plan;
    let stream = request.stream_address as usize as CudaStream;
    let mut input = request.input_device_address as usize as *const f32;
    let [payload0_address, payload1_address, payload2_address, payload3_address] =
        request.payload_device_addresses;
    let mut payload0 = payload0_address as usize as *const u8;
    let mut payload1 = payload1_address as usize as *const u8;
    let mut payload2 = payload2_address as usize as *const u8;
    let mut payload3 = payload3_address as usize as *const u8;
    let [mut offset0, mut offset1, mut offset2, mut offset3] = request.output_offsets;
    let [mut rows0, mut rows1, mut rows2, mut rows3] = request.output_rows;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut projection_count = plan.projection_count as u64;
    let mut batch = plan.batch_size as u64;
    let mut max_rows = plan.max_rows as u64;
    let mut cols = plan.cols as u64;
    let mut alpha = request.alpha;
    let mut beta = request.beta;
    let mut exact_args = [
        (&mut input as *mut *const f32).cast(),
        (&mut payload0 as *mut *const u8).cast(),
        (&mut payload1 as *mut *const u8).cast(),
        (&mut payload2 as *mut *const u8).cast(),
        (&mut payload3 as *mut *const u8).cast(),
        (&mut offset0 as *mut u64).cast(),
        (&mut offset1 as *mut u64).cast(),
        (&mut offset2 as *mut u64).cast(),
        (&mut offset3 as *mut u64).cast(),
        (&mut rows0 as *mut u64).cast(),
        (&mut rows1 as *mut u64).cast(),
        (&mut rows2 as *mut u64).cast(),
        (&mut rows3 as *mut u64).cast(),
        (&mut output as *mut *mut f32).cast(),
        (&mut projection_count as *mut u64).cast(),
        (&mut batch as *mut u64).cast(),
        (&mut max_rows as *mut u64).cast(),
        (&mut cols as *mut u64).cast(),
        (&mut alpha as *mut f32).cast(),
        (&mut beta as *mut f32).cast(),
    ];
    let started = Instant::now();
    let mut quantize_us = 0;
    let mut launch_count = 1;
    if let Some(scratch) = validated.scratch {
        if !request.q8_activation_ready {
            let groups = plan
                .batch_size
                .checked_mul(plan.cols)
                .ok_or(CudaQ4Q6ProjectionRuntimeError::GridOverflow)?
                / 32;
            let warps = (plan.threads / 32) as usize;
            if warps == 0 {
                return Err(CudaQ4Q6ProjectionRuntimeError::GridOverflow);
            }
            let grid = u32::try_from(groups.div_ceil(warps))
                .map_err(|_| CudaQ4Q6ProjectionRuntimeError::GridOverflow)?;
            let mut q8_values = scratch.values_device_address as usize as *mut i8;
            let mut q8_scales = scratch.scales_device_address as usize as *mut f32;
            let mut quantize_args = [
                (&mut input as *mut *const f32).cast(),
                (&mut q8_values as *mut *mut i8).cast(),
                (&mut q8_scales as *mut *mut f32).cast(),
                (&mut batch as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
            ];
            let quantize_spec = CudaQ4Q6ProjectionLaunchSpec {
                stage: "q8_activation_quantize",
                role: request.role,
                kernel: "q8_activation_warp",
                stream_address: request.stream_address,
                batch_size: plan.batch_size,
                rows: groups,
                cols: 32,
            };
            let token = observer
                .begin(quantize_spec)
                .map_err(CudaQ4Q6ProjectionRuntimeError::Observer)?;
            let quantize_started = Instant::now();
            let status = unsafe {
                (driver.launch_kernel)(
                    validated
                        .quantize_function
                        .expect("validated grouped Q8 quantizer")
                        as CudaFunction,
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
                .finish(token, status)
                .map_err(CudaQ4Q6ProjectionRuntimeError::Observer)?;
            if status != 0 {
                return Err(CudaQ4Q6ProjectionRuntimeError::LaunchFailed {
                    stage: "q8_activation_quantize",
                    status,
                });
            }
            launch_count += 1;
        }
    }
    let spec = CudaQ4Q6ProjectionLaunchSpec {
        stage: "grouped_projection",
        role: request.role,
        kernel: plan.kernel.symbol(),
        stream_address: request.stream_address,
        batch_size: plan.batch_size,
        rows: plan.max_rows,
        cols: plan.cols,
    };
    let token = observer
        .begin(spec)
        .map_err(CudaQ4Q6ProjectionRuntimeError::Observer)?;
    let status = if let Some(scratch) = validated.scratch {
        let mut q8_values = scratch.values_device_address as usize as *const i8;
        let mut q8_scales = scratch.scales_device_address as usize as *const f32;
        let mut q8_args = [
            (&mut q8_values as *mut *const i8).cast(),
            (&mut q8_scales as *mut *const f32).cast(),
            (&mut payload0 as *mut *const u8).cast(),
            (&mut payload1 as *mut *const u8).cast(),
            (&mut payload2 as *mut *const u8).cast(),
            (&mut payload3 as *mut *const u8).cast(),
            (&mut output as *mut *mut f32).cast(),
            (&mut rows0 as *mut u64).cast(),
            (&mut rows1 as *mut u64).cast(),
            (&mut rows2 as *mut u64).cast(),
            (&mut rows3 as *mut u64).cast(),
            (&mut projection_count as *mut u64).cast(),
            (&mut cols as *mut u64).cast(),
        ];
        unsafe {
            (driver.launch_kernel)(
                validated.function as CudaFunction,
                plan.grid_x,
                plan.grid_y,
                plan.grid_z,
                plan.threads,
                1,
                1,
                0,
                stream,
                q8_args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
    } else {
        unsafe {
            (driver.launch_kernel)(
                validated.function as CudaFunction,
                plan.grid_x,
                plan.grid_y,
                plan.grid_z,
                plan.threads,
                1,
                1,
                0,
                stream,
                exact_args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
    };
    let elapsed_us = started.elapsed().as_micros() as u64;
    observer
        .finish(token, status)
        .map_err(CudaQ4Q6ProjectionRuntimeError::Observer)?;
    if status != 0 {
        return Err(CudaQ4Q6ProjectionRuntimeError::LaunchFailed {
            stage: "grouped_projection",
            status,
        });
    }
    Ok(CudaQ4GroupedProjectionExecutionReceipt {
        schema_version: "lokai.cuda_q4_grouped_projection_execution.v1",
        control_owner: "lokai_backend_cuda::raw_quant_projection_runtime",
        launch: CudaQ4GroupedProjectionLaunchReceipt::from_launch(
            request.function_table,
            plan,
            elapsed_us,
        ),
        elapsed_us,
        quantize_us,
        launch_count,
        projection_count: plan.projection_count as u32,
        launches_avoided: plan.launches_avoided as u32,
        q8_activation_used: validated.scratch.is_some(),
        q8_activation_reused: validated.scratch.is_some() && request.q8_activation_ready,
        completion_deferred_to_caller: true,
    })
}

pub fn launch_q4_q6_projection(
    request: CudaQ4Q6ProjectionExecutionRequest<'_>,
    observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<CudaQ4Q6ProjectionExecutionReceipt, CudaQ4Q6ProjectionRuntimeError> {
    EXECUTION_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let quantization = request.plan.quantization;
    let result = launch_q4_q6_projection_inner(request, observer);
    match &result {
        Ok(receipt) => record_external_execution(quantization, receipt),
        Err(_) => {
            EXECUTION_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

/// Mirrors an execution owned by an independently linked component into the
/// host-visible counters without relaunching any device work.
pub fn record_external_execution(
    quantization: CudaQ4Q6Quantization,
    receipt: &CudaQ4Q6ProjectionExecutionReceipt,
) {
    EXECUTION_SUCCESSES.fetch_add(1, Ordering::Relaxed);
    match quantization {
        CudaQ4Q6Quantization::Q4K => {
            Q4_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
        }
        CudaQ4Q6Quantization::Q6K => {
            Q6_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
        }
    }
    if receipt.q8_activation_used {
        Q8_ACTIVATION_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    }
    if receipt.q8_activation_reused {
        Q8_ACTIVATION_REUSES.fetch_add(1, Ordering::Relaxed);
    }
    if receipt.q4_q8_residual_fused {
        Q4_Q8_RESIDUAL_FUSED_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    }
    PROJECTION_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    QUANTIZE_LAUNCHES.fetch_add(
        u64::from(receipt.q8_activation_used && !receipt.q8_activation_reused),
        Ordering::Relaxed,
    );
    EXECUTION_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
    QUANTIZE_ELAPSED_US.fetch_add(receipt.quantize_us, Ordering::Relaxed);
}

pub fn record_component_execution(
    quantization: CudaQ4Q6Quantization,
    receipt: &CudaQ4Q6ProjectionExecutionReceipt,
) {
    EXECUTION_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    record_external_execution(quantization, receipt);
}

fn launch_q4_q6_projection_inner(
    request: CudaQ4Q6ProjectionExecutionRequest<'_>,
    observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<CudaQ4Q6ProjectionExecutionReceipt, CudaQ4Q6ProjectionRuntimeError> {
    let validated = validate_request(&request)?;
    let driver = driver_api()?;
    let plan = request.plan;
    let stream = request.stream_address as usize as CudaStream;
    let mut input = request.input_device_address as usize as *const f32;
    let mut payload = request.payload_device_address as usize as *const u8;
    let mut output = request.output_device_address as usize as *mut f32;
    let mut batch = plan.batch_size as u64;
    let mut rows = plan.rows as u64;
    let mut cols = plan.cols as u64;
    let mut alpha = request.alpha;
    let mut beta = request.beta;
    let mut row_tile = plan.row_tile;
    let mut batch_tile = plan.q4_batch_tile_rows as u32;
    let started = Instant::now();
    let mut quantize_us = 0;
    let mut launch_count = 1;

    if let Some(scratch) = validated.scratch {
        if !request.q8_activation_ready {
            let groups = plan
                .batch_size
                .checked_mul(plan.cols)
                .ok_or(CudaQ4Q6ProjectionRuntimeError::GridOverflow)?
                / 32;
            let warps = (plan.threads / 32) as usize;
            if warps == 0 {
                return Err(CudaQ4Q6ProjectionRuntimeError::PlanKernelMismatch);
            }
            let grid = groups.div_ceil(warps);
            let grid =
                u32::try_from(grid).map_err(|_| CudaQ4Q6ProjectionRuntimeError::GridOverflow)?;
            let mut values = scratch.values_device_address as usize as *mut i8;
            let mut scales = scratch.scales_device_address as usize as *mut f32;
            let mut args = [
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
                .map_err(CudaQ4Q6ProjectionRuntimeError::Observer)?;
            let quantize_started = Instant::now();
            let status = unsafe {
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
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            quantize_us = quantize_started.elapsed().as_micros() as u64;
            observer
                .finish(token, status)
                .map_err(CudaQ4Q6ProjectionRuntimeError::Observer)?;
            if status != 0 {
                return Err(CudaQ4Q6ProjectionRuntimeError::LaunchFailed {
                    stage: "q8_activation_quantize",
                    status,
                });
            }
            launch_count += 1;
        }

        let mut values = scratch.values_device_address as usize as *const i8;
        let mut scales = scratch.scales_device_address as usize as *const f32;
        if let Some(fusion) = request.q4_q8_residual_fusion {
            let mut residual = fusion.residual_device_address as usize as *const f32;
            let mut residual_scale = fusion.scale;
            let mut args = [
                (&mut values as *mut *const i8).cast(),
                (&mut scales as *mut *const f32).cast(),
                (&mut payload as *mut *const u8).cast(),
                (&mut residual as *mut *const f32).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut batch as *mut u64).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
                (&mut alpha as *mut f32).cast(),
                (&mut residual_scale as *mut f32).cast(),
            ];
            launch_projection(
                &driver,
                validated.function,
                &plan,
                validated.kernel.symbol(),
                stream,
                args.as_mut_ptr(),
                0,
                request.role,
                request.stream_address,
                observer,
            )?;
        } else {
            let mut args = [
                (&mut values as *mut *const i8).cast(),
                (&mut scales as *mut *const f32).cast(),
                (&mut payload as *mut *const u8).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut batch as *mut u64).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut cols as *mut u64).cast(),
                (&mut alpha as *mut f32).cast(),
                (&mut beta as *mut f32).cast(),
            ];
            launch_projection(
                &driver,
                validated.function,
                &plan,
                plan.kernel.symbol(),
                stream,
                args.as_mut_ptr(),
                0,
                request.role,
                request.stream_address,
                observer,
            )?;
        }
    } else {
        let mut args = [
            (&mut input as *mut *const f32).cast(),
            (&mut payload as *mut *const u8).cast(),
            (&mut output as *mut *mut f32).cast(),
            (&mut batch as *mut u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut cols as *mut u64).cast(),
            (&mut alpha as *mut f32).cast(),
            (&mut beta as *mut f32).cast(),
            std::ptr::null_mut(),
        ];
        if plan.q4_batch_tile_used {
            args[8] = (&mut batch_tile as *mut u32).cast();
        } else if plan.row_tile_used {
            args[8] = (&mut row_tile as *mut u32).cast();
        }
        launch_projection(
            &driver,
            validated.function,
            &plan,
            plan.kernel.symbol(),
            stream,
            args.as_mut_ptr(),
            plan.shared_bytes,
            request.role,
            request.stream_address,
            observer,
        )?;
    }

    let elapsed_us = started.elapsed().as_micros() as u64;
    Ok(CudaQ4Q6ProjectionExecutionReceipt {
        schema_version: "lokai.cuda_q4_q6_projection_execution.v1",
        control_owner: "lokai_backend_cuda::raw_quant_projection_runtime",
        launch: CudaQ4Q6ProjectionLaunchReceipt::from_launch(
            request.function_table,
            plan,
            elapsed_us,
        ),
        elapsed_us,
        quantize_us,
        launch_count,
        q8_activation_used: validated.scratch.is_some(),
        q8_activation_reused: validated.scratch.is_some() && request.q8_activation_ready,
        q4_q8_residual_fused: request.q4_q8_residual_fusion.is_some(),
        completion_deferred_to_caller: true,
    })
}

#[allow(clippy::too_many_arguments)]
fn launch_projection(
    driver: &DriverApi,
    function: usize,
    plan: &CudaQ4Q6ProjectionPlan,
    kernel_symbol: &'static str,
    stream: CudaStream,
    args: *mut *mut c_void,
    shared_bytes: u32,
    role: &str,
    stream_address: u64,
    observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<(), CudaQ4Q6ProjectionRuntimeError> {
    let spec = CudaQ4Q6ProjectionLaunchSpec {
        stage: "projection",
        role,
        kernel: kernel_symbol,
        stream_address,
        batch_size: plan.batch_size,
        rows: plan.rows,
        cols: plan.cols,
    };
    let token = observer
        .begin(spec)
        .map_err(CudaQ4Q6ProjectionRuntimeError::Observer)?;
    let status = unsafe {
        (driver.launch_kernel)(
            function as CudaFunction,
            plan.grid_x,
            plan.grid_y,
            1,
            plan.threads,
            1,
            1,
            shared_bytes,
            stream,
            args,
            std::ptr::null_mut(),
        )
    };
    observer
        .finish(token, status)
        .map_err(CudaQ4Q6ProjectionRuntimeError::Observer)?;
    if status != 0 {
        return Err(CudaQ4Q6ProjectionRuntimeError::LaunchFailed {
            stage: "projection",
            status,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        plan_q4_grouped_projection, plan_q4_q6_projection, plan_q4_q8_grouped_flat_projection,
        CudaQ4GroupedProjectionRequest, CudaQ4Q6ProjectionModuleSource, CudaQ4Q6ProjectionRequest,
    };

    fn table() -> CudaQ4Q6ProjectionFunctionTable {
        CudaQ4Q6ProjectionFunctionTable::new(
            1,
            CudaQ4Q6ProjectionModuleSource::LegacySharedModule,
            [11, 12, 13, 14, 15, 16],
        )
        .unwrap()
    }

    fn plan(quantization: CudaQ4Q6Quantization) -> CudaQ4Q6ProjectionPlan {
        plan_q4_q6_projection(CudaQ4Q6ProjectionRequest {
            quantization,
            batch_size: 1,
            rows: 64,
            cols: 256,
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
            q4_multi_warps_per_row: 1,
            q4_warp_row_enabled: false,
            q4_warp_row_strict: false,
        })
        .unwrap()
    }

    fn request<'a>(
        plan: CudaQ4Q6ProjectionPlan,
        table: CudaQ4Q6ProjectionFunctionTable,
    ) -> CudaQ4Q6ProjectionExecutionRequest<'a> {
        CudaQ4Q6ProjectionExecutionRequest {
            function_table: table,
            plan,
            payload_device_address: 1,
            input_device_address: 2,
            output_device_address: 3,
            stream_address: 0,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: None,
            q8_activation_ready: false,
            q4_q8_residual_fusion: None,
            role: "ffn_down",
            label: "test.ffn_down",
        }
    }

    #[test]
    fn plain_q4_and_q6_requests_bind_without_host_objects() {
        for quantization in [CudaQ4Q6Quantization::Q4K, CudaQ4Q6Quantization::Q6K] {
            let request = request(plan(quantization), table());
            let validated = validate_request(&request).unwrap();
            assert_ne!(validated.function, 0);
            assert!(validated.quantize_function.is_none());
            assert!(validated.scratch.is_none());
        }
    }

    fn grouped_request() -> CudaQ4GroupedProjectionExecutionRequest<'static> {
        let function_table = table()
            .with_q4_grouped_warp_row_fixed4_function_handle(31)
            .unwrap();
        CudaQ4GroupedProjectionExecutionRequest {
            function_table,
            plan: plan_q4_grouped_projection(CudaQ4GroupedProjectionRequest {
                projection_count: 4,
                batch_size: 1,
                max_rows: 16_480,
                cols: 5_120,
                threads: 256,
            })
            .unwrap(),
            payload_device_addresses: [1, 2, 3, 4],
            output_offsets: [0, 10_240, 16_384, 16_432],
            output_rows: [10_240, 6_144, 48, 48],
            input_device_address: 5,
            output_device_address: 6,
            stream_address: 0,
            alpha: 1.0,
            beta: 0.0,
            q8_activation: None,
            q8_activation_ready: false,
            role: "linear_attention_input",
            label: "test.linear_attention_grouped",
        }
    }

    #[test]
    fn grouped_projection_validates_exact_fixed_four_geometry() {
        assert_eq!(
            validate_grouped_request(&grouped_request())
                .unwrap()
                .function,
            31
        );
    }

    #[test]
    fn grouped_q8_projection_requires_bound_symbol_quantizer_and_exact_scratch() {
        let function_table = table()
            .with_q4_q8_grouped_flat_warp_row_fixed4_function_handle(32)
            .unwrap()
            .with_q4_q8_warp_row_function_handles(33, 34)
            .unwrap();
        let mut request = grouped_request();
        request.function_table = function_table;
        request.plan = plan_q4_q8_grouped_flat_projection(CudaQ4GroupedProjectionRequest {
            projection_count: 4,
            batch_size: 1,
            max_rows: 16_480,
            cols: 5_120,
            threads: 256,
        })
        .unwrap();
        assert_eq!(
            validate_grouped_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::Q8ScratchMissing)
        );
        request.q8_activation = Some(CudaQ4Q8ActivationScratch {
            values_device_address: 7,
            scales_device_address: 8,
            capacity_values: 5_120,
        });
        let validated = validate_grouped_request(&request).unwrap();
        assert_eq!(validated.function, 32);
        assert_eq!(validated.quantize_function, Some(34));
        assert_eq!(validated.scratch, request.q8_activation);
    }

    #[test]
    fn grouped_projection_rejects_overlapping_outputs_and_missing_payloads() {
        let mut request = grouped_request();
        request.output_offsets[2] = 16_000;
        assert_eq!(
            validate_grouped_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::GroupedOutputOverlap)
        );
        request = grouped_request();
        request.payload_device_addresses[3] = 0;
        assert_eq!(
            validate_grouped_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::NullDeviceAddress(
                "grouped_payload"
            ))
        );
    }

    #[test]
    fn null_addresses_and_nonfinite_scales_fail_before_driver_use() {
        let mut request = request(plan(CudaQ4Q6Quantization::Q4K), table());
        request.input_device_address = 0;
        assert_eq!(
            validate_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::NullDeviceAddress("input"))
        );
        request.input_device_address = 2;
        request.alpha = f32::NAN;
        assert_eq!(
            validate_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::NonFiniteScale)
        );
    }

    #[test]
    fn q8_scratch_requires_a_q8_plan_and_exact_capacity() {
        let mut request = request(plan(CudaQ4Q6Quantization::Q4K), table());
        request.q8_activation = Some(CudaQ4Q8ActivationScratch {
            values_device_address: 4,
            scales_device_address: 5,
            capacity_values: 256,
        });
        assert_eq!(
            validate_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::Q8PlanRequired)
        );
    }

    #[test]
    fn q8_kernel_without_scratch_fails_closed() {
        let table = table()
            .with_q4_q8_warp_row_function_handles(21, 22)
            .unwrap();
        let plan = plan(CudaQ4Q6Quantization::Q4K)
            .with_q4_q8_activation_warp_rows(128)
            .unwrap();
        let request = request(plan, table);
        assert_eq!(
            validate_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::Q8PlanRequired)
        );
    }

    fn q4_q8_request(
        table: CudaQ4Q6ProjectionFunctionTable,
    ) -> CudaQ4Q6ProjectionExecutionRequest<'static> {
        let plan = plan(CudaQ4Q6Quantization::Q4K)
            .with_q4_q8_activation_warp_rows(128)
            .unwrap();
        let mut request = request(plan, table);
        request.q8_activation = Some(CudaQ4Q8ActivationScratch {
            values_device_address: 4,
            scales_device_address: 5,
            capacity_values: 256,
        });
        request.q4_q8_residual_fusion = Some(CudaQ4Q8ResidualFusion {
            residual_device_address: 6,
            scale: 1.0,
        });
        request
    }

    fn q4_q8_vector_tile4_request(
        table: CudaQ4Q6ProjectionFunctionTable,
    ) -> CudaQ4Q6ProjectionExecutionRequest<'static> {
        let mut plan = plan_q4_q6_projection(CudaQ4Q6ProjectionRequest {
            quantization: CudaQ4Q6Quantization::Q4K,
            batch_size: 4,
            rows: 64,
            cols: 256,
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
            q4_multi_warps_per_row: 1,
            q4_warp_row_enabled: false,
            q4_warp_row_strict: false,
        })
        .unwrap()
        .with_q4_q8_activation_batch_tile(128, 4)
        .unwrap();
        plan.kernel = CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4;
        let mut request = request(plan, table);
        request.q8_activation = Some(CudaQ4Q8ActivationScratch {
            values_device_address: 4,
            scales_device_address: 5,
            capacity_values: 4 * 256,
        });
        request.q4_q8_residual_fusion = Some(CudaQ4Q8ResidualFusion {
            residual_device_address: 6,
            scale: 1.0,
        });
        request
    }

    #[test]
    fn q4_q8_residual_fusion_binds_the_dedicated_function() {
        let table = table()
            .with_q4_q8_warp_row_function_handles(21, 22)
            .unwrap()
            .with_q4_q8_warp_row_residual_function_handle(23)
            .unwrap();
        let validated = validate_request(&q4_q8_request(table)).unwrap();
        assert_eq!(validated.function, 23);
        assert_eq!(validated.quantize_function, Some(22));
        assert!(validated.scratch.is_some());
    }

    #[test]
    fn q4_q8_residual_fusion_fails_closed_without_its_symbol() {
        let table = table()
            .with_q4_q8_warp_row_function_handles(21, 22)
            .unwrap();
        assert_eq!(
            validate_request(&q4_q8_request(table)),
            Err(CudaQ4Q6ProjectionRuntimeError::FunctionMissing(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual
            ))
        );
    }

    #[test]
    fn q4_q8_vector_tile4_residual_fusion_binds_the_dedicated_function() {
        let table = table()
            .with_q4_q8_warp_row_function_handles(21, 22)
            .unwrap()
            .with_q4_q8_vector_tile4_function_handles(31, 32)
            .unwrap()
            .with_q4_q8_vector_tile4_residual_function_handle(33)
            .unwrap();
        let validated = validate_request(&q4_q8_vector_tile4_request(table)).unwrap();
        assert_eq!(validated.function, 33);
        assert_eq!(validated.quantize_function, Some(22));
        assert!(validated.scratch.is_some());
    }

    #[test]
    fn q4_q8_vector_tile4_residual_fusion_fails_closed_without_its_symbol() {
        let table = table()
            .with_q4_q8_warp_row_function_handles(21, 22)
            .unwrap()
            .with_q4_q8_vector_tile4_function_handles(31, 32)
            .unwrap();
        assert_eq!(
            validate_request(&q4_q8_vector_tile4_request(table)),
            Err(CudaQ4Q6ProjectionRuntimeError::FunctionMissing(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual
            ))
        );
    }

    #[test]
    fn q4_q8_residual_fusion_rejects_nonzero_beta_and_invalid_residual() {
        let table = table()
            .with_q4_q8_warp_row_function_handles(21, 22)
            .unwrap()
            .with_q4_q8_warp_row_residual_function_handle(23)
            .unwrap();
        let mut request = q4_q8_request(table);
        request.beta = 1.0;
        assert_eq!(
            validate_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::Q4Q8ResidualFusionUnsupported)
        );

        request.beta = 0.0;
        request.q4_q8_residual_fusion = Some(CudaQ4Q8ResidualFusion {
            residual_device_address: 0,
            scale: 1.0,
        });
        assert_eq!(
            validate_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::NullDeviceAddress(
                "residual"
            ))
        );

        request.q4_q8_residual_fusion = Some(CudaQ4Q8ResidualFusion {
            residual_device_address: 6,
            scale: f32::NAN,
        });
        assert_eq!(
            validate_request(&request),
            Err(CudaQ4Q6ProjectionRuntimeError::NonFiniteScale)
        );
    }
}
