//! Stable private ABI for diagnostic Q1 token-chain device timing.
//!
//! Profiling is armed before a bounded chain and collected only after the
//! caller's existing stream completion boundary. The profiler never inserts a
//! host synchronization into the token-chain hot path.

use crate::q1_token_chain_contract::Q1_TOKEN_CHAIN_MAX_STEPS;
use std::mem::size_of;

pub const Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_TOKEN_CHAIN_PROFILE_COMPONENT_CAP_DEVICE_TIMELINE: u64 = 1 << 0;
pub const Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM: u32 = 1;
pub const Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT: u32 = 2;
pub const Q1_TOKEN_CHAIN_PROFILE_STATUS_OK: i32 = 0;
pub const Q1_TOKEN_CHAIN_PROFILE_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_TOKEN_CHAIN_PROFILE_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q1_TOKEN_CHAIN_PROFILE_STATUS_NOT_READY: i32 = -4;
pub const Q1_TOKEN_CHAIN_PROFILE_EVENTS_PER_STEP: u64 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenChainProfileCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub operation: u32,
    pub reserved_u32: u32,
    pub stream_address: u64,
    pub expected_steps: u64,
    pub chain_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 6],
}

impl Q1TokenChainProfileCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && matches!(
                self.operation,
                Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM | Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT
            )
            && self.reserved_u32 == 0
            && self.stream_address != 0
            && self.expected_steps > 0
            && self.expected_steps <= Q1_TOKEN_CHAIN_MAX_STEPS
            && self.chain_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 6]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenChainProfileResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub expected_steps: u64,
    pub recorded_steps: u64,
    pub event_record_count: u64,
    pub host_sync_count: u64,
    pub body_device_ns: u64,
    pub output_head_device_ns: u64,
    pub continuation_device_ns: u64,
    pub inter_step_gap_device_ns: u64,
    pub chain_device_ns: u64,
    pub reserved: [u64; 6],
}

impl Q1TokenChainProfileResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_TOKEN_CHAIN_PROFILE_STATUS_INVALID_ARGUMENT,
            operation,
            expected_steps: 0,
            recorded_steps: 0,
            event_record_count: 0,
            host_sync_count: 0,
            body_device_ns: 0,
            output_head_device_ns: 0,
            continuation_device_ns: 0,
            inter_step_gap_device_ns: 0,
            chain_device_ns: 0,
            reserved: [0; 6],
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        if self.abi_version != Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.operation != operation
            || self.host_sync_count != 0
            || self.reserved != [0; 6]
        {
            return false;
        }
        if self.status != Q1_TOKEN_CHAIN_PROFILE_STATUS_OK {
            return true;
        }
        let expected_events = self
            .expected_steps
            .checked_mul(Q1_TOKEN_CHAIN_PROFILE_EVENTS_PER_STEP);
        match operation {
            Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM => {
                self.expected_steps > 0
                    && self.recorded_steps == 0
                    && expected_events == Some(self.event_record_count)
                    && self.body_device_ns == 0
                    && self.output_head_device_ns == 0
                    && self.continuation_device_ns == 0
                    && self.inter_step_gap_device_ns == 0
                    && self.chain_device_ns == 0
            }
            Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT => {
                self.expected_steps > 0
                    && self.recorded_steps == self.expected_steps
                    && expected_events == Some(self.event_record_count)
                    && self.chain_device_ns
                        == self
                            .body_device_ns
                            .saturating_add(self.output_head_device_ns)
                            .saturating_add(self.continuation_device_ns)
                            .saturating_add(self.inter_step_gap_device_ns)
            }
            _ => false,
        }
    }
}

pub type Q1TokenChainProfileExecuteV1 = unsafe extern "C" fn(
    call: *const Q1TokenChainProfileCallV1,
    result: *mut Q1TokenChainProfileResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1TokenChainProfileComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q1TokenChainProfileExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q1TokenChainProfileComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_TOKEN_CHAIN_PROFILE_COMPONENT_CAP_DEVICE_TIMELINE
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1TokenChainProfileComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1TokenChainProfileComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn call(operation: u32) -> Q1TokenChainProfileCallV1 {
        Q1TokenChainProfileCallV1 {
            abi_version: Q1_TOKEN_CHAIN_PROFILE_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenChainProfileCallV1>() as u32,
            operation,
            reserved_u32: 0,
            stream_address: 10,
            expected_steps: 4,
            chain_plan_fingerprint_sha256: [11; 32],
            reserved: [0; 6],
        }
    }

    #[test]
    fn profile_call_is_bounded_and_identity_bound() {
        assert!(call(Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM).is_well_formed());
        assert!(call(Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT).is_well_formed());
        let mut invalid = call(Q1_TOKEN_CHAIN_PROFILE_OPERATION_ARM);
        invalid.expected_steps = Q1_TOKEN_CHAIN_MAX_STEPS + 1;
        assert!(!invalid.is_well_formed());
        invalid.expected_steps = 4;
        invalid.chain_plan_fingerprint_sha256 = [0; 32];
        assert!(!invalid.is_well_formed());
    }

    #[test]
    fn collected_timeline_must_account_for_the_complete_device_span() {
        let mut result =
            Q1TokenChainProfileResultV1::empty(Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT);
        result.status = Q1_TOKEN_CHAIN_PROFILE_STATUS_OK;
        result.expected_steps = 4;
        result.recorded_steps = 4;
        result.event_record_count = 16;
        result.body_device_ns = 70;
        result.output_head_device_ns = 20;
        result.continuation_device_ns = 5;
        result.inter_step_gap_device_ns = 5;
        result.chain_device_ns = 100;
        assert!(result.is_well_formed(Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT));
        result.chain_device_ns = 99;
        assert!(!result.is_well_formed(Q1_TOKEN_CHAIN_PROFILE_OPERATION_COLLECT));
    }
}
