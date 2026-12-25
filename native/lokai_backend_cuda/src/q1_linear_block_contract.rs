//! Stable private ABI for one exact Bonsai Q1 PB1 linear block transaction.
//!
//! Calls contain process-local CUDA addresses. They are valid only for the
//! admitted process, CUDA context, stream, and source-plan lifetime and must
//! never be serialized.

use std::mem::size_of;

pub const Q1_LINEAR_BLOCK_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_LINEAR_BLOCK_COMPONENT_CAP_PB1_EXACT: u64 = 1 << 0;
pub const Q1_LINEAR_BLOCK_COMPONENT_STATUS_OK: i32 = 0;
pub const Q1_LINEAR_BLOCK_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_LINEAR_BLOCK_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;

pub const Q1_LINEAR_BLOCK_HIDDEN_SIZE: u64 = 5_120;
pub const Q1_LINEAR_BLOCK_ATTENTION_INPUT_SIZE: u64 = 5_120;
pub const Q1_LINEAR_BLOCK_ATTENTION_CORE_SIZE: u64 = 6_144;
pub const Q1_LINEAR_BLOCK_INTERMEDIATE_SIZE: u64 = 17_408;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1LinearBlockExecuteCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub state_handle: u64,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub attention_payload_device_addresses: [u64; 4],
    pub ssm_out_payload_device_address: u64,
    pub ffn_payload_device_addresses: [u64; 3],
    pub attention_input_device_address: u64,
    pub attention_core_output_device_address: u64,
    pub residual_device_address: u64,
    pub post_attention_norm_device_address: u64,
    pub mixer_after_device_address: u64,
    pub ffn_input_device_address: u64,
    pub gate_output_device_address: u64,
    pub up_output_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub tail_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Q1LinearBlockExecuteCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_LINEAR_BLOCK_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.state_handle != 0
            && self.block_ordinal < 64
            && self.reserved_u32 == 0
            && self
                .attention_payload_device_addresses
                .iter()
                .all(|address| *address != 0)
            && self.ssm_out_payload_device_address != 0
            && self
                .ffn_payload_device_addresses
                .iter()
                .all(|address| *address != 0)
            && self.attention_input_device_address != 0
            && self.attention_core_output_device_address != 0
            && self.residual_device_address != 0
            && self.post_attention_norm_device_address != 0
            && self.mixer_after_device_address != 0
            && self.ffn_input_device_address != 0
            && self.gate_output_device_address != 0
            && self.up_output_device_address != 0
            && self.output_device_address != 0
            && self.stream_address != 0
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.tail_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1LinearBlockComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub state_handle: u64,
    pub state_bytes: u64,
    pub cache_rows: u64,
    pub elapsed_us: u64,
    pub projection_count: u64,
    pub kernel_launch_count: u64,
    pub reserved: [u64; 8],
}

impl Q1LinearBlockComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q1_LINEAR_BLOCK_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_LINEAR_BLOCK_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation,
            state_handle: 0,
            state_bytes: 0,
            cache_rows: 0,
            elapsed_us: 0,
            projection_count: 8,
            kernel_launch_count: 9,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        self.abi_version == Q1_LINEAR_BLOCK_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == operation
            && self.projection_count == 8
            && self.kernel_launch_count == 9
            && self.reserved == [0; 8]
    }
}

pub type Q1LinearBlockExecuteV1 = unsafe extern "C" fn(
    call: *const Q1LinearBlockExecuteCallV1,
    result: *mut Q1LinearBlockComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1LinearBlockComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q1LinearBlockExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q1LinearBlockComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_LINEAR_BLOCK_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_LINEAR_BLOCK_COMPONENT_CAP_PB1_EXACT
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1LinearBlockComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1LinearBlockComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_call() -> Q1LinearBlockExecuteCallV1 {
        Q1LinearBlockExecuteCallV1 {
            abi_version: Q1_LINEAR_BLOCK_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1LinearBlockExecuteCallV1>() as u32,
            state_handle: 1,
            block_ordinal: 0,
            reserved_u32: 0,
            attention_payload_device_addresses: [2, 3, 4, 5],
            ssm_out_payload_device_address: 6,
            ffn_payload_device_addresses: [7, 8, 9],
            attention_input_device_address: 10,
            attention_core_output_device_address: 11,
            residual_device_address: 12,
            post_attention_norm_device_address: 13,
            mixer_after_device_address: 14,
            ffn_input_device_address: 15,
            gate_output_device_address: 16,
            up_output_device_address: 17,
            output_device_address: 18,
            stream_address: 19,
            role_plan_fingerprint_sha256: [20; 32],
            tail_plan_fingerprint_sha256: [21; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn execute_contract_binds_every_block_stage_and_identity() {
        let mut call = valid_call();
        assert!(call.is_well_formed());
        call.ssm_out_payload_device_address = 0;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.tail_plan_fingerprint_sha256 = [0; 32];
        assert!(!call.is_well_formed());
        call = valid_call();
        call.reserved[0] = 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn result_contract_is_fixed_and_compact() {
        let result = Q1LinearBlockComponentResultV1::empty(1);
        assert!(result.is_well_formed(1));
        assert_eq!(result.projection_count, 8);
        assert_eq!(result.kernel_launch_count, 9);
    }
}
