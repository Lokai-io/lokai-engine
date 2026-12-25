//! Stable private ABI for a bounded exact Bonsai Q1 PB1 token chain.
//!
//! The independently linked component owns repeated token execution, selected
//! token history, and the device-only selected-token-to-embedding transition.
//! Phase A and Warden retain authority at the checkpoint returned by this call.
//! All addresses are process-local and must never be serialized.

use crate::q1_q8_ffn_contract::Q1_Q8_FFN_HIDDEN_SIZE;
use crate::q1_token_body_contract::Q1_TOKEN_BODY_MAX_CONTEXT_ROWS;
use crate::q1_token_execution_contract::Q1TokenExecutionCallV1;
use std::mem::size_of;

pub const Q1_TOKEN_CHAIN_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_TOKEN_CHAIN_COMPONENT_CAP_PB1_EXACT_Q1_BOUNDED: u64 = 1 << 0;
pub const Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK: i32 = 0;
pub const Q1_TOKEN_CHAIN_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_TOKEN_CHAIN_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q1_TOKEN_CHAIN_MAX_STEPS: u64 = 255;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenChainCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub token_execution_call_address: u64,
    pub embedding_payload_device_address: u64,
    pub stream_address: u64,
    pub cache_rows_before: u64,
    pub requested_steps: u64,
    pub history_capacity_steps: u64,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub chain_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 6],
}

impl Q1TokenChainCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_TOKEN_CHAIN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.token_execution_call_address != 0
            && self.embedding_payload_device_address != 0
            && self.stream_address != 0
            && self.requested_steps > 0
            && self.requested_steps <= Q1_TOKEN_CHAIN_MAX_STEPS
            && self.history_capacity_steps >= self.requested_steps
            && self.history_capacity_steps <= Q1_TOKEN_CHAIN_MAX_STEPS
            && self
                .cache_rows_before
                .checked_add(self.requested_steps)
                .is_some_and(|rows| rows <= Q1_TOKEN_BODY_MAX_CONTEXT_ROWS as u64)
            && self.vocab_size > 0
            && self.hidden_size == Q1_Q8_FFN_HIDDEN_SIZE as u64
            && self.chain_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 6]
            && unsafe { self.token_execution_call() }.is_some_and(|token| {
                token.is_well_formed()
                    && token.stream_address == self.stream_address
                    && token.vocab_size == self.vocab_size
                    && token.hidden_size == self.hidden_size
                    && unsafe { token.token_body_call() }
                        .is_some_and(|body| body.cache_rows_before == self.cache_rows_before)
            })
    }

    /// The template remains caller-owned for the complete component call.
    pub unsafe fn token_execution_call(&self) -> Option<&Q1TokenExecutionCallV1> {
        unsafe {
            (self.token_execution_call_address as usize as *const Q1TokenExecutionCallV1).as_ref()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenChainComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub physical_steps: u64,
    pub cache_rows_after: u64,
    pub token_execution_count: u64,
    pub output_kernel_launch_count: u64,
    pub continuation_kernel_launch_count: u64,
    pub host_submission_count: u64,
    pub host_sync_count: u64,
    pub selected_token_history_device_address: u64,
    pub selected_token_history_count: u64,
    pub selected_token_history_capacity: u64,
    pub selected_token_device_address: u64,
    pub elapsed_us: u64,
    pub reserved: [u64; 4],
}

impl Q1TokenChainComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q1_TOKEN_CHAIN_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_TOKEN_CHAIN_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation,
            physical_steps: 0,
            cache_rows_after: 0,
            token_execution_count: 0,
            output_kernel_launch_count: 0,
            continuation_kernel_launch_count: 0,
            host_submission_count: 0,
            host_sync_count: 0,
            selected_token_history_device_address: 0,
            selected_token_history_count: 0,
            selected_token_history_capacity: 0,
            selected_token_device_address: 0,
            elapsed_us: 0,
            reserved: [0; 4],
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        self.abi_version == Q1_TOKEN_CHAIN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == operation
            && self.host_sync_count == 0
            && self.reserved == [0; 4]
            && (self.status != Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK
                || (self.physical_steps > 0
                    && self.token_execution_count == self.physical_steps
                    && self.continuation_kernel_launch_count == self.physical_steps
                    && self.selected_token_history_device_address != 0
                    && self.selected_token_history_count == self.physical_steps
                    && self.selected_token_history_capacity >= self.physical_steps
                    && self.selected_token_device_address != 0))
    }
}

pub type Q1TokenChainExecuteV1 = unsafe extern "C" fn(
    call: *const Q1TokenChainCallV1,
    result: *mut Q1TokenChainComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1TokenChainComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q1TokenChainExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q1TokenChainComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_TOKEN_CHAIN_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_TOKEN_CHAIN_COMPONENT_CAP_PB1_EXACT_Q1_BOUNDED
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1TokenChainComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1TokenChainComponentV1;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q1_token_body_contract::{Q1TokenBodyExecuteCallV1, Q1_TOKEN_BODY_COMPONENT_ABI_V1};
    use crate::q1_token_execution_contract::Q1_TOKEN_EXECUTION_COMPONENT_ABI_V1;
    use crate::q1_token_execution_contract::Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK;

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

    fn token_call(body: &Q1TokenBodyExecuteCallV1) -> Q1TokenExecutionCallV1 {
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

    #[test]
    fn chain_binds_exact_token_template_and_bounded_rows() {
        let body = body_call();
        let token = token_call(&body);
        let mut call = Q1TokenChainCallV1 {
            abi_version: Q1_TOKEN_CHAIN_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenChainCallV1>() as u32,
            token_execution_call_address: &token as *const _ as usize as u64,
            embedding_payload_device_address: 21,
            stream_address: 10,
            cache_rows_before: 4,
            requested_steps: 8,
            history_capacity_steps: 8,
            vocab_size: 151_936,
            hidden_size: 5_120,
            chain_plan_fingerprint_sha256: [22; 32],
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
        call.requested_steps = Q1_TOKEN_CHAIN_MAX_STEPS + 1;
        call.history_capacity_steps = Q1_TOKEN_CHAIN_MAX_STEPS;
        assert!(!call.is_well_formed());
        call.requested_steps = 8;
        call.history_capacity_steps = 7;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn chain_accepts_grounded_context_and_rejects_context_overflow() {
        let mut body = body_call();
        body.cache_rows_before = 269;
        let token = token_call(&body);
        let mut call = Q1TokenChainCallV1 {
            abi_version: Q1_TOKEN_CHAIN_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenChainCallV1>() as u32,
            token_execution_call_address: &token as *const _ as usize as u64,
            embedding_payload_device_address: 21,
            stream_address: 10,
            cache_rows_before: 269,
            requested_steps: 1,
            history_capacity_steps: 1,
            vocab_size: 151_936,
            hidden_size: 5_120,
            chain_plan_fingerprint_sha256: [22; 32],
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
        body.cache_rows_before =
            crate::q1_prompt_prefill_contract::Q1_PROMPT_PREFILL_MAX_ROWS as u64;
        call.cache_rows_before = body.cache_rows_before;
        assert!(call.is_well_formed());
        body.cache_rows_before = Q1_TOKEN_BODY_MAX_CONTEXT_ROWS as u64 - 1;
        call.cache_rows_before = body.cache_rows_before;
        call.requested_steps = 2;
        call.history_capacity_steps = 2;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn successful_chain_result_requires_device_history_without_host_sync() {
        let mut result = Q1TokenChainComponentResultV1::empty(1);
        result.status = Q1_TOKEN_CHAIN_COMPONENT_STATUS_OK;
        result.physical_steps = 4;
        result.cache_rows_after = 8;
        result.token_execution_count = 4;
        result.output_kernel_launch_count = 16;
        result.continuation_kernel_launch_count = 4;
        result.selected_token_history_device_address = 30;
        result.selected_token_history_count = 4;
        result.selected_token_history_capacity = 8;
        result.selected_token_device_address = 31;
        assert!(result.is_well_formed(1));
        result.host_sync_count = 1;
        assert!(!result.is_well_formed(1));
    }

    #[test]
    fn execution_status_contract_remains_zero_for_success() {
        assert_eq!(Q1_TOKEN_EXECUTION_COMPONENT_STATUS_OK, 0);
    }
}
