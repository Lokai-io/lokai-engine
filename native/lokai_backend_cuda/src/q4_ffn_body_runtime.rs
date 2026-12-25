//! One backend-owned Q4 FFN submission transaction.
//!
//! Model policy and exact source admission remain above this boundary. Once
//! admitted, input quantization, fused gate/up/SiLU, down projection, and the
//! residual update are validated as one same-stream operation and submitted
//! without returning control to the compatibility host between stages.

use crate::pointwise_runtime::{
    launch_resident_f32_add_scaled, CudaPointwiseLaunchReceipt, CudaPointwiseRuntimeError,
    CudaResidentAddScaledRequest,
};
use crate::q4_gate_up_runtime::{
    launch_q4_gate_up_silu, CudaQ4GateUpExecutionReceipt, CudaQ4GateUpExecutionRequest,
    CudaQ4GateUpRuntimeError,
};
use crate::raw_quant_projection_runtime::{
    launch_q4_q6_projection, CudaQ4Q6ProjectionExecutionReceipt,
    CudaQ4Q6ProjectionExecutionRequest, CudaQ4Q6ProjectionLaunchObserver,
    CudaQ4Q6ProjectionRuntimeError,
};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static EXECUTION_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static EXECUTION_SUCCESSES: AtomicU64 = AtomicU64::new(0);
static EXECUTION_FAILURES: AtomicU64 = AtomicU64::new(0);
static STAGE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static HOST_STAGE_RETURNS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static DOWN_RESIDUAL_FUSED_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static EXECUTION_ELAPSED_US: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
pub struct CudaQ4FfnBodyExecutionRequest<'a> {
    pub gate_up: CudaQ4GateUpExecutionRequest<'a>,
    pub down: CudaQ4Q6ProjectionExecutionRequest<'a>,
    pub residual: CudaResidentAddScaledRequest<'a>,
    pub label: &'a str,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CudaQ4FfnBodyExecutionReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub gate_up: CudaQ4GateUpExecutionReceipt,
    pub down: CudaQ4Q6ProjectionExecutionReceipt,
    pub residual: Option<CudaPointwiseLaunchReceipt>,
    pub elapsed_us: u64,
    pub launch_count: u32,
    pub host_stage_returns_avoided: u32,
    pub down_residual_fused: bool,
    pub same_stream: bool,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4FfnBodyRuntimeStats {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub execution_attempts: u64,
    pub execution_successes: u64,
    pub execution_failures: u64,
    pub stage_launches: u64,
    pub host_stage_returns_avoided: u64,
    pub down_residual_fused_executions: u64,
    pub execution_elapsed_us: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CudaQ4FfnBodyRuntimeError {
    EmptyLabel,
    StreamMismatch,
    GateUpDownChainMismatch,
    DownResidualChainMismatch,
    ResidualOutputMismatch,
    ShapeMismatch,
    GateUp(CudaQ4GateUpRuntimeError),
    Down(CudaQ4Q6ProjectionRuntimeError),
    Residual(CudaPointwiseRuntimeError),
    StageCompletedEarly(&'static str),
}

impl fmt::Display for CudaQ4FfnBodyRuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for CudaQ4FfnBodyRuntimeError {}

pub fn stats_snapshot() -> CudaQ4FfnBodyRuntimeStats {
    CudaQ4FfnBodyRuntimeStats {
        schema_version: "lokai.cuda_q4_ffn_body_runtime_stats.v1",
        control_owner: "lokai_backend_cuda::q4_ffn_body_runtime",
        execution_attempts: EXECUTION_ATTEMPTS.load(Ordering::Relaxed),
        execution_successes: EXECUTION_SUCCESSES.load(Ordering::Relaxed),
        execution_failures: EXECUTION_FAILURES.load(Ordering::Relaxed),
        stage_launches: STAGE_LAUNCHES.load(Ordering::Relaxed),
        host_stage_returns_avoided: HOST_STAGE_RETURNS_AVOIDED.load(Ordering::Relaxed),
        down_residual_fused_executions: DOWN_RESIDUAL_FUSED_EXECUTIONS.load(Ordering::Relaxed),
        execution_elapsed_us: EXECUTION_ELAPSED_US.load(Ordering::Relaxed),
    }
}

pub fn stats_reset() {
    EXECUTION_ATTEMPTS.store(0, Ordering::Relaxed);
    EXECUTION_SUCCESSES.store(0, Ordering::Relaxed);
    EXECUTION_FAILURES.store(0, Ordering::Relaxed);
    STAGE_LAUNCHES.store(0, Ordering::Relaxed);
    HOST_STAGE_RETURNS_AVOIDED.store(0, Ordering::Relaxed);
    DOWN_RESIDUAL_FUSED_EXECUTIONS.store(0, Ordering::Relaxed);
    EXECUTION_ELAPSED_US.store(0, Ordering::Relaxed);
}

fn validate_request(
    request: &CudaQ4FfnBodyExecutionRequest<'_>,
) -> Result<(), CudaQ4FfnBodyRuntimeError> {
    if request.label.is_empty() {
        return Err(CudaQ4FfnBodyRuntimeError::EmptyLabel);
    }
    let stream = request.gate_up.stream_address;
    if request.down.stream_address != stream || request.residual.stream_address != stream {
        return Err(CudaQ4FfnBodyRuntimeError::StreamMismatch);
    }
    if request.gate_up.output_device_address != request.down.input_device_address {
        return Err(CudaQ4FfnBodyRuntimeError::GateUpDownChainMismatch);
    }
    if request.down.output_device_address != request.residual.rhs_device_address {
        return Err(CudaQ4FfnBodyRuntimeError::DownResidualChainMismatch);
    }
    if request.down.output_device_address != request.residual.output_device_address {
        return Err(CudaQ4FfnBodyRuntimeError::ResidualOutputMismatch);
    }
    if request.gate_up.plan.batch_size != request.down.plan.batch_size
        || request.gate_up.plan.rows != request.down.plan.cols
        || request.gate_up.plan.cols != request.down.plan.rows
        || request.residual.total
            != request
                .down
                .plan
                .batch_size
                .saturating_mul(request.down.plan.rows)
    {
        return Err(CudaQ4FfnBodyRuntimeError::ShapeMismatch);
    }
    Ok(())
}

pub fn launch_q4_ffn_body(
    request: CudaQ4FfnBodyExecutionRequest<'_>,
    gate_up_observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
    down_observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<CudaQ4FfnBodyExecutionReceipt, CudaQ4FfnBodyRuntimeError> {
    EXECUTION_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let result = launch_q4_ffn_body_inner(request, gate_up_observer, down_observer);
    match &result {
        Ok(receipt) => record_external_execution(receipt),
        Err(_) => {
            EXECUTION_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

/// Mirrors one component-owned body transaction into host-visible counters.
pub fn record_external_execution(receipt: &CudaQ4FfnBodyExecutionReceipt) {
    EXECUTION_SUCCESSES.fetch_add(1, Ordering::Relaxed);
    STAGE_LAUNCHES.fetch_add(u64::from(receipt.launch_count), Ordering::Relaxed);
    HOST_STAGE_RETURNS_AVOIDED.fetch_add(
        u64::from(receipt.host_stage_returns_avoided),
        Ordering::Relaxed,
    );
    if receipt.down_residual_fused {
        DOWN_RESIDUAL_FUSED_EXECUTIONS.fetch_add(1, Ordering::Relaxed);
    }
    EXECUTION_ELAPSED_US.fetch_add(receipt.elapsed_us, Ordering::Relaxed);
}

pub fn record_component_execution(receipt: &CudaQ4FfnBodyExecutionReceipt) {
    EXECUTION_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    record_external_execution(receipt);
}

fn launch_q4_ffn_body_inner(
    request: CudaQ4FfnBodyExecutionRequest<'_>,
    gate_up_observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
    down_observer: &mut dyn CudaQ4Q6ProjectionLaunchObserver,
) -> Result<CudaQ4FfnBodyExecutionReceipt, CudaQ4FfnBodyRuntimeError> {
    validate_request(&request)?;
    let started = Instant::now();
    let gate_up = launch_q4_gate_up_silu(request.gate_up, gate_up_observer)
        .map_err(CudaQ4FfnBodyRuntimeError::GateUp)?;
    if !gate_up.completion_deferred_to_caller {
        return Err(CudaQ4FfnBodyRuntimeError::StageCompletedEarly("gate_up"));
    }
    let down = launch_q4_q6_projection(request.down, down_observer)
        .map_err(CudaQ4FfnBodyRuntimeError::Down)?;
    if !down.completion_deferred_to_caller {
        return Err(CudaQ4FfnBodyRuntimeError::StageCompletedEarly("down"));
    }
    let down_residual_fused = down.q4_q8_residual_fused;
    let residual = if down_residual_fused {
        None
    } else {
        let residual = launch_resident_f32_add_scaled(request.residual)
            .map_err(CudaQ4FfnBodyRuntimeError::Residual)?;
        if !residual.completion_deferred_to_caller {
            return Err(CudaQ4FfnBodyRuntimeError::StageCompletedEarly("residual"));
        }
        Some(residual)
    };
    let launch_count = gate_up
        .launch_count
        .saturating_add(down.launch_count)
        .saturating_add(residual.as_ref().map_or(0, |receipt| receipt.launch_count));
    Ok(CudaQ4FfnBodyExecutionReceipt {
        schema_version: "lokai.cuda_q4_ffn_body_execution.v1",
        control_owner: "lokai_backend_cuda::q4_ffn_body_runtime",
        gate_up,
        down,
        residual,
        elapsed_us: started.elapsed().as_micros() as u64,
        launch_count,
        host_stage_returns_avoided: 2,
        down_residual_fused,
        same_stream: true,
        completion_deferred_to_caller: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pointwise_runtime::CudaResidentAddScaledRequest;
    use crate::q4_gate_up_runtime::CudaQ4GateUpExecutionRequest;
    use crate::raw_quant_projection_runtime::{
        CudaQ4Q6ProjectionExecutionRequest, CudaQ4Q8ActivationScratch,
    };
    use crate::{
        plan_q4_gate_up_silu, plan_q4_q6_projection, CudaQ4GateUpSiluRequest,
        CudaQ4Q6ProjectionFunctionTable, CudaQ4Q6ProjectionRequest, CudaQ4Q6Quantization,
    };

    fn request() -> CudaQ4FfnBodyExecutionRequest<'static> {
        let functions = CudaQ4Q6ProjectionFunctionTable::new_attested_bundled(
            1,
            [1; 32],
            1,
            [11, 12, 13, 14, 15, 16],
        )
        .expect("valid base function table")
        .with_q4_gate_up_silu_q8_warp_row_function_handle(17)
        .expect("valid Q8 gate/up handle")
        .with_q4_q8_warp_row_function_handles(18, 19)
        .expect("valid Q8 projection handles");
        let scratch = CudaQ4Q8ActivationScratch {
            values_device_address: 11,
            scales_device_address: 12,
            capacity_values: 512,
        };
        let gate_up_plan = plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
            batch_size: 1,
            rows: 512,
            cols: 256,
            threads: 256,
            q8_activation_dp4a: true,
        })
        .expect("valid gate/up plan");
        let down_plan = plan_q4_q6_projection(CudaQ4Q6ProjectionRequest {
            quantization: CudaQ4Q6Quantization::Q4K,
            batch_size: 1,
            rows: 256,
            cols: 512,
            threads: 256,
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
        .expect("valid down plan")
        .with_q4_q8_activation_warp_rows(256)
        .expect("valid Q8 down plan");
        CudaQ4FfnBodyExecutionRequest {
            gate_up: CudaQ4GateUpExecutionRequest {
                function_table: functions,
                plan: gate_up_plan,
                gate_payload_device_address: 1,
                up_payload_device_address: 2,
                input_device_address: 3,
                output_device_address: 4,
                stream_address: 9,
                q8_activation: Some(scratch),
                q8_activation_ready: false,
                role: "ffn_gate_up",
                label: "body.gate_up",
            },
            down: CudaQ4Q6ProjectionExecutionRequest {
                function_table: functions,
                plan: down_plan,
                payload_device_address: 5,
                input_device_address: 4,
                output_device_address: 6,
                stream_address: 9,
                alpha: 1.0,
                beta: 0.0,
                q8_activation: Some(scratch),
                q8_activation_ready: false,
                q4_q8_residual_fusion: None,
                role: "ffn_down",
                label: "body.down",
            },
            residual: CudaResidentAddScaledRequest {
                function_handle: 7,
                lhs_device_address: 8,
                rhs_device_address: 6,
                output_device_address: 6,
                total: 256,
                scale: 1.0,
                stream_address: 9,
                label: "body.residual",
            },
            label: "body",
        }
    }

    #[test]
    fn body_contract_accepts_one_same_stream_chain() {
        assert_eq!(validate_request(&request()), Ok(()));
    }

    #[test]
    fn body_contract_rejects_cross_stream_submission() {
        let mut request = request();
        request.down.stream_address = 10;
        assert_eq!(
            validate_request(&request),
            Err(CudaQ4FfnBodyRuntimeError::StreamMismatch)
        );
    }

    #[test]
    fn body_contract_rejects_broken_pointer_chain() {
        let mut body_request = request();
        body_request.down.input_device_address = 10;
        assert_eq!(
            validate_request(&body_request),
            Err(CudaQ4FfnBodyRuntimeError::GateUpDownChainMismatch)
        );
        body_request = request();
        body_request.residual.rhs_device_address = 10;
        assert_eq!(
            validate_request(&body_request),
            Err(CudaQ4FfnBodyRuntimeError::DownResidualChainMismatch)
        );
    }
}
