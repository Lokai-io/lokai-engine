//! Stable private ABI for one bounded Q4 cached-body row wave.
//!
//! Each row owns independent mutable attention state and scratch. Immutable
//! model sources may be shared. The component consumes all admitted rows in
//! block-major order under one native entry and one completion boundary.

use std::mem::size_of;

use crate::q4_token_body_contract::{
    Q4TokenBodyComponentResultV1, Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED,
    Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL,
};

pub const Q4_ROW_SET_BODY_COMPONENT_ABI_V1: u32 = 1;
pub const Q4_ROW_SET_BODY_COMPONENT_CAP_BLOCK_MAJOR_PB2_PB8: u64 = 1 << 0;
pub const Q4_ROW_SET_BODY_COMPONENT_CAP_PHYSICAL_Q8_TAIL_PB4: u64 = 1 << 1;
pub const Q4_ROW_SET_BODY_COMPONENT_CAPABILITIES: u64 =
    Q4_ROW_SET_BODY_COMPONENT_CAP_BLOCK_MAJOR_PB2_PB8
        | Q4_ROW_SET_BODY_COMPONENT_CAP_PHYSICAL_Q8_TAIL_PB4;
pub const Q4_ROW_SET_BODY_STATUS_OK: i32 = 0;
pub const Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q4_ROW_SET_BODY_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_ROW_SET_BODY_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q4_ROW_SET_BODY_MIN_ROWS: u64 = 2;
pub const Q4_ROW_SET_BODY_MAX_ROWS: u64 = 8;
pub const Q4_ROW_SET_BODY_ORDER_BLOCK_MAJOR: u32 = 1;
pub const Q4_ROW_SET_BODY_PHYSICAL_TAIL_NONE: u32 = 0;
pub const Q4_ROW_SET_BODY_PHYSICAL_TAIL_Q8_PB4: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4RowSetBodyExecuteCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub execution_order: u32,
    pub physical_tail_mode: u32,
    pub row_calls_address: u64,
    pub row_count: u64,
    pub stream_address: u64,
    pub shared_block_buffers_address: u64,
    pub shared_block_buffer_count: u64,
    pub q8_projection_tile4_function_handle: u64,
    pub q8_gate_up_tile4_function_handle: u64,
    pub q8_gate_up_rows2_shared_function_handle: u64,
    pub q8_projection_vector_tile4_function_handle: u64,
    pub q8_gate_up_vector_tile4_function_handle: u64,
    pub q8_projection_vector_tile4_residual_function_handle: u64,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub row_set_fingerprint_sha256: [u8; 32],
    pub diagnostic_flags: u64,
    pub reserved: [u64; 4],
}

impl Q4RowSetBodyExecuteCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_ROW_SET_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.execution_order == Q4_ROW_SET_BODY_ORDER_BLOCK_MAJOR
            && self.row_calls_address != 0
            && (Q4_ROW_SET_BODY_MIN_ROWS..=Q4_ROW_SET_BODY_MAX_ROWS).contains(&self.row_count)
            && self.stream_address != 0
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.row_set_fingerprint_sha256 != [0; 32]
            && self.diagnostic_flags
                & !(Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL | Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED)
                == 0
            && self.diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL == 0
            && match self.physical_tail_mode {
                Q4_ROW_SET_BODY_PHYSICAL_TAIL_NONE => {
                    self.shared_block_buffers_address == 0
                        && self.shared_block_buffer_count == 0
                        && self.q8_projection_tile4_function_handle == 0
                        && self.q8_gate_up_tile4_function_handle == 0
                        && self.q8_gate_up_rows2_shared_function_handle == 0
                        && self.q8_projection_vector_tile4_function_handle == 0
                        && self.q8_gate_up_vector_tile4_function_handle == 0
                        && self.q8_projection_vector_tile4_residual_function_handle == 0
                }
                Q4_ROW_SET_BODY_PHYSICAL_TAIL_Q8_PB4 => {
                    self.row_count == 4
                        && self.diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED == 0
                        && self.shared_block_buffers_address != 0
                        && self.shared_block_buffer_count == 64
                        && self.q8_projection_tile4_function_handle != 0
                        && self.q8_gate_up_tile4_function_handle != 0
                        && self.q8_gate_up_rows2_shared_function_handle != 0
                        && self.q8_projection_vector_tile4_function_handle != 0
                        && self.q8_gate_up_vector_tile4_function_handle != 0
                        && self.q8_projection_vector_tile4_residual_function_handle != 0
                }
                _ => false,
            }
            && self.reserved == [0; 4]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4RowSetBodyComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub execution_order: u32,
    pub rows_executed: u64,
    pub blocks_executed: u64,
    pub linear_blocks_executed: u64,
    pub full_blocks_executed: u64,
    pub elapsed_us: u64,
    pub kernel_launch_count: u64,
    pub host_submission_count: u64,
    pub completion_count: u64,
    pub component_entry_count: u64,
    pub sequential_pb1_fallback_count: u64,
    pub device_copy_submission_count: u64,
    pub physical_tail_blocks_executed: u64,
    pub shared_tail_launch_count: u64,
    pub shared_weight_row_reuses: u64,
    pub static_plan_reuses: u64,
    pub host_stage_returns_avoided: u64,
    pub reserved: [u64; 4],
}

impl Q4RowSetBodyComponentResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_ROW_SET_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_ROW_SET_BODY_STATUS_INVALID_ARGUMENT,
            execution_order: Q4_ROW_SET_BODY_ORDER_BLOCK_MAJOR,
            rows_executed: 0,
            blocks_executed: 0,
            linear_blocks_executed: 0,
            full_blocks_executed: 0,
            elapsed_us: 0,
            kernel_launch_count: 0,
            host_submission_count: 0,
            completion_count: 1,
            component_entry_count: 1,
            sequential_pb1_fallback_count: 0,
            device_copy_submission_count: 0,
            physical_tail_blocks_executed: 0,
            shared_tail_launch_count: 0,
            shared_weight_row_reuses: 0,
            static_plan_reuses: 0,
            host_stage_returns_avoided: 0,
            reserved: [0; 4],
        }
    }

    pub fn is_well_formed(&self, expected_rows: u64) -> bool {
        self.abi_version == Q4_ROW_SET_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.execution_order == Q4_ROW_SET_BODY_ORDER_BLOCK_MAJOR
            && self.rows_executed <= expected_rows
            && self.host_submission_count
                == self
                    .kernel_launch_count
                    .saturating_add(self.device_copy_submission_count)
            && self.completion_count == 1
            && self.component_entry_count == 1
            && self.sequential_pb1_fallback_count == 0
            && self.physical_tail_blocks_executed <= self.blocks_executed
            && self.shared_tail_launch_count <= self.kernel_launch_count
            && self.reserved == [0; 4]
    }
}

pub type Q4RowSetBodyExecuteV1 = unsafe extern "C" fn(
    call: *const Q4RowSetBodyExecuteCallV1,
    row_results: *mut Q4TokenBodyComponentResultV1,
    result: *mut Q4RowSetBodyComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4RowSetBodyComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q4RowSetBodyExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q4RowSetBodyComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_ROW_SET_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q4_ROW_SET_BODY_COMPONENT_CAPABILITIES
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q4RowSetBodyComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q4RowSetBodyComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_admits_only_bounded_block_major_cached_waves() {
        let mut call = Q4RowSetBodyExecuteCallV1 {
            abi_version: Q4_ROW_SET_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4RowSetBodyExecuteCallV1>() as u32,
            execution_order: Q4_ROW_SET_BODY_ORDER_BLOCK_MAJOR,
            physical_tail_mode: Q4_ROW_SET_BODY_PHYSICAL_TAIL_NONE,
            row_calls_address: 1,
            row_count: 2,
            stream_address: 2,
            shared_block_buffers_address: 0,
            shared_block_buffer_count: 0,
            q8_projection_tile4_function_handle: 0,
            q8_gate_up_tile4_function_handle: 0,
            q8_gate_up_rows2_shared_function_handle: 0,
            q8_projection_vector_tile4_function_handle: 0,
            q8_gate_up_vector_tile4_function_handle: 0,
            q8_projection_vector_tile4_residual_function_handle: 0,
            role_plan_fingerprint_sha256: [3; 32],
            row_set_fingerprint_sha256: [4; 32],
            diagnostic_flags: 0,
            reserved: [0; 4],
        };
        assert!(call.is_well_formed());
        call.row_count = 1;
        assert!(!call.is_well_formed());
        call.row_count = 8;
        assert!(call.is_well_formed());
        call.row_count = 9;
        assert!(!call.is_well_formed());
        call.row_count = 2;
        call.diagnostic_flags = Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL;
        assert!(!call.is_well_formed());
        call.diagnostic_flags = 0;
        call.row_count = 4;
        call.physical_tail_mode = Q4_ROW_SET_BODY_PHYSICAL_TAIL_Q8_PB4;
        call.shared_block_buffers_address = 5;
        call.shared_block_buffer_count = 64;
        call.q8_projection_tile4_function_handle = 6;
        call.q8_gate_up_tile4_function_handle = 7;
        call.q8_gate_up_rows2_shared_function_handle = 8;
        call.q8_projection_vector_tile4_function_handle = 10;
        call.q8_gate_up_vector_tile4_function_handle = 11;
        call.q8_projection_vector_tile4_residual_function_handle = 12;
        assert!(call.is_well_formed());
        call.q8_gate_up_rows2_shared_function_handle = 0;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn aggregate_result_forbids_sequential_pb1_fallback() {
        let mut result = Q4RowSetBodyComponentResultV1 {
            status: Q4_ROW_SET_BODY_STATUS_OK,
            rows_executed: 2,
            blocks_executed: 128,
            linear_blocks_executed: 96,
            full_blocks_executed: 32,
            ..Q4RowSetBodyComponentResultV1::empty()
        };
        assert!(result.is_well_formed(2));
        result.sequential_pb1_fallback_count = 1;
        assert!(!result.is_well_formed(2));
    }
}
