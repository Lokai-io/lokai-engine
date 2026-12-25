//! Stable private ABI for one bounded Bonsai Q1 cached-body row wave.
//!
//! Each row owns independent mutable attention, KV, hidden, and scratch state.
//! Immutable packed model sources are shared. The component consumes every
//! admitted row in block-major order under one native entry and completion.

use std::mem::size_of;

use crate::q1_token_body_contract::{Q1TokenBodyComponentResultV1, Q1_TOKEN_BODY_BLOCK_COUNT};

pub const Q1_ROW_SET_BODY_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_ROW_SET_BODY_COMPONENT_CAP_BLOCK_MAJOR_PB2_PB8: u64 = 1 << 0;
pub const Q1_ROW_SET_BODY_COMPONENT_CAP_BLOCK_MAJOR_PB2_PB32: u64 = 1 << 1;
#[cfg(not(feature = "q1-wide-row-set"))]
pub const Q1_ROW_SET_BODY_COMPONENT_CAPABILITIES: u64 =
    Q1_ROW_SET_BODY_COMPONENT_CAP_BLOCK_MAJOR_PB2_PB8;
#[cfg(feature = "q1-wide-row-set")]
pub const Q1_ROW_SET_BODY_COMPONENT_CAPABILITIES: u64 =
    Q1_ROW_SET_BODY_COMPONENT_CAP_BLOCK_MAJOR_PB2_PB8
        | Q1_ROW_SET_BODY_COMPONENT_CAP_BLOCK_MAJOR_PB2_PB32;
pub const Q1_ROW_SET_BODY_STATUS_OK: i32 = 0;
pub const Q1_ROW_SET_BODY_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_ROW_SET_BODY_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q1_ROW_SET_BODY_MIN_ROWS: u64 = 2;
#[cfg(not(feature = "q1-wide-row-set"))]
pub const Q1_ROW_SET_BODY_MAX_ROWS: u64 = 8;
#[cfg(feature = "q1-wide-row-set")]
pub const Q1_ROW_SET_BODY_MAX_ROWS: u64 = 32;
pub const Q1_ROW_SET_BODY_ORDER_BLOCK_MAJOR: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1RowSetBodyExecuteCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub execution_order: u32,
    pub reserved_u32: u32,
    pub row_calls_address: u64,
    pub row_count: u64,
    pub stream_address: u64,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub row_set_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 6],
}

impl Q1RowSetBodyExecuteCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_ROW_SET_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.execution_order == Q1_ROW_SET_BODY_ORDER_BLOCK_MAJOR
            && self.reserved_u32 == 0
            && self.row_calls_address != 0
            && (Q1_ROW_SET_BODY_MIN_ROWS..=Q1_ROW_SET_BODY_MAX_ROWS).contains(&self.row_count)
            && self.stream_address != 0
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.row_set_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 6]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1RowSetBodyComponentResultV1 {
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
    pub shared_weight_row_reuses: u64,
    pub static_plan_reuses: u64,
    pub host_stage_returns_avoided: u64,
    pub reserved: [u64; 5],
}

impl Q1RowSetBodyComponentResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q1_ROW_SET_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_ROW_SET_BODY_STATUS_INVALID_ARGUMENT,
            execution_order: Q1_ROW_SET_BODY_ORDER_BLOCK_MAJOR,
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
            shared_weight_row_reuses: 0,
            static_plan_reuses: 0,
            host_stage_returns_avoided: 0,
            reserved: [0; 5],
        }
    }

    pub fn is_well_formed(&self, expected_rows: u64) -> bool {
        self.abi_version == Q1_ROW_SET_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.execution_order == Q1_ROW_SET_BODY_ORDER_BLOCK_MAJOR
            && self.rows_executed <= expected_rows
            && self.blocks_executed <= expected_rows.saturating_mul(Q1_TOKEN_BODY_BLOCK_COUNT)
            && self.host_submission_count == self.kernel_launch_count
            && self.completion_count == 1
            && self.component_entry_count == 1
            && self.sequential_pb1_fallback_count == 0
            && self.reserved == [0; 5]
    }
}

pub type Q1RowSetBodyExecuteV1 = unsafe extern "C" fn(
    call: *const Q1RowSetBodyExecuteCallV1,
    row_results: *mut Q1TokenBodyComponentResultV1,
    result: *mut Q1RowSetBodyComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1RowSetBodyComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q1RowSetBodyExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q1RowSetBodyComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_ROW_SET_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_ROW_SET_BODY_COMPONENT_CAPABILITIES
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1RowSetBodyComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1RowSetBodyComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_admits_only_bounded_block_major_waves() {
        let mut call = Q1RowSetBodyExecuteCallV1 {
            abi_version: Q1_ROW_SET_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1RowSetBodyExecuteCallV1>() as u32,
            execution_order: Q1_ROW_SET_BODY_ORDER_BLOCK_MAJOR,
            reserved_u32: 0,
            row_calls_address: 1,
            row_count: 2,
            stream_address: 2,
            role_plan_fingerprint_sha256: [3; 32],
            row_set_fingerprint_sha256: [4; 32],
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
        call.row_count = 1;
        assert!(!call.is_well_formed());
        call.row_count = 8;
        assert!(call.is_well_formed());
        call.row_count = Q1_ROW_SET_BODY_MAX_ROWS;
        assert!(call.is_well_formed());
        call.row_count = Q1_ROW_SET_BODY_MAX_ROWS + 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn wide_capacity_is_explicit_not_default_admission() {
        assert_eq!(
            Q1_ROW_SET_BODY_MAX_ROWS,
            if cfg!(feature = "q1-wide-row-set") {
                32
            } else {
                8
            }
        );
        assert_eq!(
            Q1_ROW_SET_BODY_COMPONENT_CAPABILITIES
                & Q1_ROW_SET_BODY_COMPONENT_CAP_BLOCK_MAJOR_PB2_PB32
                != 0,
            cfg!(feature = "q1-wide-row-set"),
        );
    }

    #[test]
    fn aggregate_result_forbids_pb1_fallback() {
        let mut result = Q1RowSetBodyComponentResultV1 {
            status: Q1_ROW_SET_BODY_STATUS_OK,
            rows_executed: 2,
            blocks_executed: 128,
            linear_blocks_executed: 96,
            full_blocks_executed: 32,
            kernel_launch_count: 1_280,
            host_submission_count: 1_280,
            ..Q1RowSetBodyComponentResultV1::empty()
        };
        assert!(result.is_well_formed(2));
        result.sequential_pb1_fallback_count = 1;
        assert!(!result.is_well_formed(2));
    }
}
