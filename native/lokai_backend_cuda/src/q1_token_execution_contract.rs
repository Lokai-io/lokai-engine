//! Stable private ABI for one exact Bonsai Q1 PB1 token transaction.
//!
//! This extends the 64-block body transaction through final RMSNorm and the
//! packed full-vocabulary output head. All addresses are process-local and
//! valid only for the admitted CUDA context, stream, leases, and scratch
//! lifetime. Calls and results must never be serialized.

use crate::q1_q8_ffn_contract::Q1_Q8_FFN_HIDDEN_SIZE;
use crate::q1_token_body_contract::{
    Q1TokenBodyComponentResultV1, Q1TokenBodyExecuteCallV1, Q1_TOKEN_BODY_COMPONENT_STATUS_OK,
};
use std::mem::size_of;

pub const Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_TOKEN_EXECUTION_COMPONENT_CAP_PB1_EXACT_Q1_TOP2: u64 = 1 << 0;
pub const Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK: i32 = 0;
pub const Q1_TOKEN_EXECUTION_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_TOKEN_EXECUTION_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q1_TOKEN_EXECUTION_OUTPUT_KERNEL_LAUNCH_COUNT: u64 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenExecutionCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub token_body_call_address: u64,
    pub output_norm_device_address: u64,
    pub output_weight_payload_device_address: u64,
    pub normed_hidden_device_address: u64,
    pub stage_values_device_address: u64,
    pub stage_indices_device_address: u64,
    pub output_values_device_address: u64,
    pub output_indices_device_address: u64,
    pub nonfinite_count_device_address: u64,
    pub stream_address: u64,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub top_k: u32,
    pub threads: u32,
    pub stage_candidate_capacity: u64,
    pub rms_epsilon: f32,
    pub reserved_u32: u32,
    pub output_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 4],
}

impl Q1TokenExecutionCallV1 {
    pub fn required_stage_candidates(&self) -> Option<u64> {
        if self.threads < 32 || self.threads > 1024 || self.threads % 32 != 0 {
            return None;
        }
        let warps = u64::from(self.threads / 32);
        self.vocab_size
            .checked_add(warps.checked_sub(1)?)?
            .checked_div(warps)?
            .checked_mul(u64::from(self.top_k))
    }

    pub fn is_well_formed(&self) -> bool {
        let addresses = [
            self.token_body_call_address,
            self.output_norm_device_address,
            self.output_weight_payload_device_address,
            self.normed_hidden_device_address,
            self.stage_values_device_address,
            self.stage_indices_device_address,
            self.output_values_device_address,
            self.output_indices_device_address,
            self.nonfinite_count_device_address,
            self.stream_address,
        ];
        self.abi_version == Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && addresses.iter().all(|address| *address != 0)
            && self.vocab_size > 0
            && self.hidden_size == Q1_Q8_FFN_HIDDEN_SIZE as u64
            && matches!(self.top_k, 1 | 2)
            && self
                .required_stage_candidates()
                .map(|required| self.stage_candidate_capacity >= required)
                .unwrap_or(false)
            && self.rms_epsilon.is_finite()
            && self.rms_epsilon > 0.0
            && self.reserved_u32 == 0
            && self.output_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 4]
    }

    /// The nested body call is caller-owned for the complete component call.
    pub unsafe fn token_body_call(&self) -> Option<&Q1TokenBodyExecuteCallV1> {
        unsafe {
            (self.token_body_call_address as usize as *const Q1TokenBodyExecuteCallV1).as_ref()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenExecutionComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub body: Q1TokenBodyComponentResultV1,
    pub output_kernel_launch_count: u64,
    pub completion_count: u64,
    pub stage_candidate_count: u64,
    pub selected_token_device_address: u64,
    pub elapsed_us: u64,
    pub host_sync_count: u64,
    pub reserved: [u64; 4],
}

impl Q1TokenExecutionComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_TOKEN_EXECUTION_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation,
            body: Q1TokenBodyComponentResultV1::empty(1),
            output_kernel_launch_count: Q1_TOKEN_EXECUTION_OUTPUT_KERNEL_LAUNCH_COUNT,
            completion_count: 1,
            stage_candidate_count: 0,
            selected_token_device_address: 0,
            elapsed_us: 0,
            host_sync_count: 0,
            reserved: [0; 4],
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        self.abi_version == Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == operation
            && self.body.is_well_formed(1)
            && self.output_kernel_launch_count == Q1_TOKEN_EXECUTION_OUTPUT_KERNEL_LAUNCH_COUNT
            && self.completion_count == 1
            && self.host_sync_count == 0
            && self.reserved == [0; 4]
            && (self.status != Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK
                || (self.body.status == Q1_TOKEN_BODY_COMPONENT_STATUS_OK
                    && self.stage_candidate_count > 0
                    && self.selected_token_device_address != 0))
    }
}

pub type Q1TokenExecutionExecuteV1 = unsafe extern "C" fn(
    call: *const Q1TokenExecutionCallV1,
    result: *mut Q1TokenExecutionComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1TokenExecutionComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q1TokenExecutionExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q1TokenExecutionComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_TOKEN_EXECUTION_COMPONENT_CAP_PB1_EXACT_Q1_TOP2
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1TokenExecutionComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1TokenExecutionComponentV1;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q1_token_body_contract::Q1_TOKEN_BODY_COMPONENT_ABI_V1;

    fn valid_call(body: &Q1TokenBodyExecuteCallV1) -> Q1TokenExecutionCallV1 {
        Q1TokenExecutionCallV1 {
            abi_version: Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenExecutionCallV1>() as u32,
            token_body_call_address: body as *const _ as usize as u64,
            output_norm_device_address: 2,
            output_weight_payload_device_address: 3,
            normed_hidden_device_address: 4,
            stage_values_device_address: 5,
            stage_indices_device_address: 6,
            output_values_device_address: 7,
            output_indices_device_address: 8,
            nonfinite_count_device_address: 9,
            stream_address: 10,
            vocab_size: 151_936,
            hidden_size: 5_120,
            top_k: 2,
            threads: 256,
            stage_candidate_capacity: 37_984,
            rms_epsilon: 1.0e-6,
            reserved_u32: 0,
            output_plan_fingerprint_sha256: [11; 32],
            reserved: [0; 4],
        }
    }

    fn body_call() -> Q1TokenBodyExecuteCallV1 {
        Q1TokenBodyExecuteCallV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
            block_plan_address: 1,
            block_count: 64,
            linear_calls_address: 2,
            linear_call_count: 48,
            full_calls_address: 3,
            full_call_count: 16,
            stream_address: 10,
            cache_rows_before: 4,
            initial_hidden_device_address: 12,
            final_hidden_device_address: 13,
            role_plan_fingerprint_sha256: [14; 32],
            token_plan_fingerprint_sha256: [15; 32],
            execution_policy_flags: 0,
            reserved: [0; 7],
        }
    }

    #[test]
    fn token_execution_binds_complete_body_and_output_shape() {
        let body = body_call();
        let mut call = valid_call(&body);
        assert!(call.is_well_formed());
        assert_eq!(call.required_stage_candidates(), Some(37_984));
        assert_eq!(
            unsafe { call.token_body_call() }.unwrap().stream_address,
            10
        );
        call.stage_candidate_capacity -= 1;
        assert!(!call.is_well_formed());
        call.stage_candidate_capacity += 1;
        call.hidden_size = 4096;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn successful_result_requires_device_token_and_no_host_sync() {
        let mut result = Q1TokenExecutionComponentResultV1::empty(1);
        result.status = Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK;
        result.body.status = Q1_TOKEN_BODY_COMPONENT_STATUS_OK;
        result.stage_candidate_count = 37_984;
        result.selected_token_device_address = 9;
        assert!(result.is_well_formed(1));
        result.host_sync_count = 1;
        assert!(!result.is_well_formed(1));
    }
}
