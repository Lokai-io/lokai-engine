//! Cross-platform admission contract for the protected Bonsai Q1/Q8 CUDA FFN island.
//!
//! Planning remains testable without CUDA. Device pointers, streams, kernel
//! loading, scratch, and event ownership stay in the Linux runtime module.

use serde::{Deserialize, Serialize};
use std::mem::size_of;

pub const Q1_Q8_FFN_HIDDEN_SIZE: usize = 5_120;
pub const Q1_Q8_FFN_INTERMEDIATE_SIZE: usize = 17_408;
pub const Q1_Q8_FFN_SCRATCH_BYTES: usize = 158_848;
pub const Q1_Q8_FFN_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_Q8_FFN_COMPONENT_CAP_PAIR: u64 = 1 << 0;
pub const Q1_Q8_FFN_COMPONENT_CAP_DOWN: u64 = 1 << 1;
pub const Q1_Q8_FFN_COMPONENT_CAP_BODY: u64 = 1 << 2;
pub const Q1_Q8_FFN_COMPONENT_STATUS_OK: i32 = 0;
pub const Q1_Q8_FFN_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_Q8_FFN_COMPONENT_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q1_Q8_FFN_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1Q8FfnPairCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub batch_size: u64,
    pub rows: u64,
    pub cols: u64,
    pub gate_offset: u64,
    pub up_offset: u64,
    pub alpha: f32,
    pub beta: f32,
    pub activated_output: u32,
    pub reserved_u32: u32,
    pub gate_device_address: u64,
    pub up_device_address: u64,
    pub input_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub reserved: [u64; 8],
}

impl Q1Q8FfnPairCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_Q8_FFN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.activated_output <= 1
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1Q8FfnDownCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub batch_size: u64,
    pub rows: u64,
    pub cols: u64,
    pub scale: f32,
    pub reserved_u32: u32,
    pub weight_device_address: u64,
    pub gate_device_address: u64,
    pub up_device_address: u64,
    pub residual_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub reserved: [u64; 8],
}

impl Q1Q8FfnDownCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_Q8_FFN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
    }
}

/// One complete PB1 FFN lifecycle. The component owns gate/up projection,
/// activation, down projection, residual addition, and completion signaling.
/// Device addresses are process-local and valid only for the admitted CUDA
/// context and stream lifetime.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1Q8FfnBodyCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub batch_size: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub scale: f32,
    pub reserved_u32: u32,
    pub gate_weight_device_address: u64,
    pub up_weight_device_address: u64,
    pub down_weight_device_address: u64,
    pub input_device_address: u64,
    pub gate_output_device_address: u64,
    pub up_output_device_address: u64,
    pub residual_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub reserved: [u64; 8],
}

impl Q1Q8FfnBodyCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_Q8_FFN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.batch_size == 1
            && self.hidden_size == Q1_Q8_FFN_HIDDEN_SIZE as u64
            && self.intermediate_size == Q1_Q8_FFN_INTERMEDIATE_SIZE as u64
            && self.scale.is_finite()
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1Q8FfnComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub elapsed_us: u64,
    pub reserved: [u64; 8],
}

impl Q1Q8FfnComponentResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q1_Q8_FFN_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_Q8_FFN_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation: 0,
            elapsed_us: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_Q8_FFN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && matches!(self.operation, 1 | 2 | 3)
            && self.reserved == [0; 8]
    }
}

/// Optional read-only report exported separately from the stable execution
/// entrypoint. Older hosts can ignore this symbol while canary harnesses and
/// newer loaders inspect compiler-cache behavior without entering CUDA work.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1Q8FfnComponentRuntimeReportV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub ptx_cache_requested: u32,
    pub ptx_cache_strict: u32,
    pub ptx_cache_hits: u64,
    pub ptx_cache_misses: u64,
    pub ptx_cache_writes: u64,
    pub ptx_cache_read_bytes: u64,
    pub ptx_cache_invalid_entries: u64,
    pub ptx_cache_io_errors: u64,
    pub reserved: [u64; 8],
}

impl Q1Q8FfnComponentRuntimeReportV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q1_Q8_FFN_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            ptx_cache_requested: 0,
            ptx_cache_strict: 0,
            ptx_cache_hits: 0,
            ptx_cache_misses: 0,
            ptx_cache_writes: 0,
            ptx_cache_read_bytes: 0,
            ptx_cache_invalid_entries: 0,
            ptx_cache_io_errors: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_Q8_FFN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.ptx_cache_requested <= 1
            && self.ptx_cache_strict <= 1
            && self.reserved == [0; 8]
    }
}

/// Optional read-only lifecycle counters for the component's internal CUDA
/// completion event. This is a separate symbol so ABI-v1 execution hosts do
/// not need to change when observability grows.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1Q8FfnEventLifecycleReportV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub deferred_completion_enabled: u32,
    pub pending_submission: u32,
    pub completion_event_records: u64,
    pub handoff_completion_event_records: u64,
    pub deferred_completion_event_records_avoided: u64,
    pub stream_handoffs: u64,
    pub reserved: [u64; 8],
}

impl Q1Q8FfnEventLifecycleReportV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q1_Q8_FFN_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            deferred_completion_enabled: 0,
            pending_submission: 0,
            completion_event_records: 0,
            handoff_completion_event_records: 0,
            deferred_completion_event_records_avoided: 0,
            stream_handoffs: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_Q8_FFN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.deferred_completion_enabled <= 1
            && self.pending_submission <= 1
            && self.handoff_completion_event_records <= self.completion_event_records
            && self.reserved == [0; 8]
    }
}

pub type Q1Q8FfnExecutePairV1 = unsafe extern "C" fn(
    call: *const Q1Q8FfnPairCallV1,
    result: *mut Q1Q8FfnComponentResultV1,
) -> i32;
pub type Q1Q8FfnExecuteDownV1 = unsafe extern "C" fn(
    call: *const Q1Q8FfnDownCallV1,
    result: *mut Q1Q8FfnComponentResultV1,
) -> i32;
pub type Q1Q8FfnExecuteBodyV1 = unsafe extern "C" fn(
    call: *const Q1Q8FfnBodyCallV1,
    result: *mut Q1Q8FfnComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1Q8FfnComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute_pair: Option<Q1Q8FfnExecutePairV1>,
    pub execute_down: Option<Q1Q8FfnExecuteDownV1>,
    pub execute_body: Option<Q1Q8FfnExecuteBodyV1>,
    pub reserved: [u64; 8],
}

impl Q1Q8FfnComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_Q8_FFN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags
                == (Q1_Q8_FFN_COMPONENT_CAP_PAIR
                    | Q1_Q8_FFN_COMPONENT_CAP_DOWN
                    | Q1_Q8_FFN_COMPONENT_CAP_BODY)
            && self.execute_pair.is_some()
            && self.execute_down.is_some()
            && self.execute_body.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1Q8FfnComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1Q8FfnComponentV1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Q1Q8FfnOperation {
    GateUpPair,
    DownSiluResidual,
    FullBody,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Q1Q8FfnPlan {
    pub schema_version: &'static str,
    pub operation: Q1Q8FfnOperation,
    pub batch_size: usize,
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub scratch_bytes: usize,
    pub launches: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q1Q8PairPlanRequest {
    pub batch_size: usize,
    pub rows: usize,
    pub cols: usize,
    pub gate_offset: usize,
    pub up_offset: usize,
    pub alpha: f32,
    pub beta: f32,
    pub activated_output: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q1Q8DownPlanRequest {
    pub batch_size: usize,
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q1Q8FfnPlanError {
    PairOffsets,
    PairAccumulation,
    PairOutputAlreadyActivated,
    NonFiniteScale,
}

impl std::fmt::Display for Q1Q8FfnPlanError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for Q1Q8FfnPlanError {}

pub fn plan_pair(request: Q1Q8PairPlanRequest) -> Result<Option<Q1Q8FfnPlan>, Q1Q8FfnPlanError> {
    if request.batch_size != 1
        || request.rows != Q1_Q8_FFN_INTERMEDIATE_SIZE
        || request.cols != Q1_Q8_FFN_HIDDEN_SIZE
    {
        return Ok(None);
    }
    if request.gate_offset != 0 || request.up_offset != request.rows {
        return Err(Q1Q8FfnPlanError::PairOffsets);
    }
    if request.alpha != 1.0 || request.beta != 0.0 {
        return Err(Q1Q8FfnPlanError::PairAccumulation);
    }
    if request.activated_output {
        return Err(Q1Q8FfnPlanError::PairOutputAlreadyActivated);
    }
    Ok(Some(Q1Q8FfnPlan {
        schema_version: "lokai.cuda_q1_q8_ffn_plan.v1",
        operation: Q1Q8FfnOperation::GateUpPair,
        batch_size: request.batch_size,
        rows: request.rows,
        cols: request.cols,
        scale: 1.0,
        scratch_bytes: Q1_Q8_FFN_SCRATCH_BYTES,
        launches: 2,
    }))
}

pub fn plan_down(request: Q1Q8DownPlanRequest) -> Result<Option<Q1Q8FfnPlan>, Q1Q8FfnPlanError> {
    if request.batch_size != 1
        || request.rows != Q1_Q8_FFN_HIDDEN_SIZE
        || request.cols != Q1_Q8_FFN_INTERMEDIATE_SIZE
    {
        return Ok(None);
    }
    if !request.scale.is_finite() {
        return Err(Q1Q8FfnPlanError::NonFiniteScale);
    }
    Ok(Some(Q1Q8FfnPlan {
        schema_version: "lokai.cuda_q1_q8_ffn_plan.v1",
        operation: Q1Q8FfnOperation::DownSiluResidual,
        batch_size: request.batch_size,
        rows: request.rows,
        cols: request.cols,
        scale: request.scale,
        scratch_bytes: Q1_Q8_FFN_SCRATCH_BYTES,
        launches: 2,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair_request() -> Q1Q8PairPlanRequest {
        Q1Q8PairPlanRequest {
            batch_size: 1,
            rows: Q1_Q8_FFN_INTERMEDIATE_SIZE,
            cols: Q1_Q8_FFN_HIDDEN_SIZE,
            gate_offset: 0,
            up_offset: Q1_Q8_FFN_INTERMEDIATE_SIZE,
            alpha: 1.0,
            beta: 0.0,
            activated_output: false,
        }
    }

    #[test]
    fn pair_plan_binds_the_exact_bonsai_shape() {
        let plan = plan_pair(pair_request()).unwrap().unwrap();
        assert_eq!(plan.operation, Q1Q8FfnOperation::GateUpPair);
        assert_eq!(plan.scratch_bytes, Q1_Q8_FFN_SCRATCH_BYTES);
        assert_eq!(plan.launches, 2);

        let mut unrelated = pair_request();
        unrelated.batch_size = 4;
        assert_eq!(plan_pair(unrelated), Ok(None));
    }

    #[test]
    fn pair_plan_fails_closed_after_shape_admission() {
        let mut request = pair_request();
        request.up_offset = 0;
        assert_eq!(plan_pair(request), Err(Q1Q8FfnPlanError::PairOffsets));

        let mut request = pair_request();
        request.activated_output = true;
        assert_eq!(
            plan_pair(request),
            Err(Q1Q8FfnPlanError::PairOutputAlreadyActivated)
        );
    }

    #[test]
    fn down_plan_separates_unowned_shapes_from_invalid_scale() {
        let request = Q1Q8DownPlanRequest {
            batch_size: 1,
            rows: Q1_Q8_FFN_HIDDEN_SIZE,
            cols: Q1_Q8_FFN_INTERMEDIATE_SIZE,
            scale: 0.125,
        };
        let plan = plan_down(request).unwrap().unwrap();
        assert_eq!(plan.operation, Q1Q8FfnOperation::DownSiluResidual);
        assert_eq!(plan.scale, 0.125);

        assert_eq!(
            plan_down(Q1Q8DownPlanRequest {
                scale: f32::NAN,
                ..request
            }),
            Err(Q1Q8FfnPlanError::NonFiniteScale)
        );
        assert_eq!(
            plan_down(Q1Q8DownPlanRequest {
                rows: 4_096,
                ..request
            }),
            Ok(None)
        );
    }

    #[test]
    fn component_calls_are_versioned_and_reserved_space_is_fail_closed() {
        let mut pair = Q1Q8FfnPairCallV1 {
            abi_version: Q1_Q8_FFN_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1Q8FfnPairCallV1>() as u32,
            batch_size: 1,
            rows: Q1_Q8_FFN_INTERMEDIATE_SIZE as u64,
            cols: Q1_Q8_FFN_HIDDEN_SIZE as u64,
            gate_offset: 0,
            up_offset: Q1_Q8_FFN_INTERMEDIATE_SIZE as u64,
            alpha: 1.0,
            beta: 0.0,
            activated_output: 0,
            reserved_u32: 0,
            gate_device_address: 1,
            up_device_address: 2,
            input_device_address: 3,
            output_device_address: 4,
            stream_address: 0,
            reserved: [0; 8],
        };
        assert!(pair.is_well_formed());
        pair.activated_output = 2;
        assert!(!pair.is_well_formed());
        pair.activated_output = 0;
        pair.reserved[3] = 1;
        assert!(!pair.is_well_formed());
    }

    #[test]
    fn full_body_call_binds_the_complete_pb1_shape() {
        let mut call = Q1Q8FfnBodyCallV1 {
            abi_version: Q1_Q8_FFN_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1Q8FfnBodyCallV1>() as u32,
            batch_size: 1,
            hidden_size: Q1_Q8_FFN_HIDDEN_SIZE as u64,
            intermediate_size: Q1_Q8_FFN_INTERMEDIATE_SIZE as u64,
            scale: 1.0,
            reserved_u32: 0,
            gate_weight_device_address: 1,
            up_weight_device_address: 2,
            down_weight_device_address: 3,
            input_device_address: 4,
            gate_output_device_address: 5,
            up_output_device_address: 6,
            residual_device_address: 7,
            output_device_address: 8,
            stream_address: 9,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.batch_size = 2;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn full_body_result_is_a_well_formed_component_receipt() {
        let result = Q1Q8FfnComponentResultV1 {
            abi_version: Q1_Q8_FFN_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1Q8FfnComponentResultV1>() as u32,
            status: Q1_Q8_FFN_COMPONENT_STATUS_OK,
            operation: 3,
            elapsed_us: 17,
            reserved: [0; 8],
        };
        assert!(result.is_well_formed());
    }
}
