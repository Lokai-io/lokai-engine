//! Stable private ABI for one exact Bonsai Q1 PB1 token-body transaction.
//!
//! The transaction composes all 64 decoder blocks under one CUDA lifecycle.
//! Every address is process-local and valid only for the admitted context,
//! stream, source leases, and state lifetime. Calls must never be serialized.

use std::mem::size_of;

pub const Q1_TOKEN_BODY_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_TOKEN_BODY_COMPONENT_CAP_PB1_EXACT_64_BLOCK: u64 = 1 << 0;
pub const Q1_TOKEN_BODY_COMPONENT_STATUS_OK: i32 = 0;
pub const Q1_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH: u64 = 1 << 0;
pub const Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH: u64 = 1 << 1;
pub const Q1_TOKEN_BODY_EXECUTION_POLICY_MASK: u64 =
    Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH | Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH;

pub const Q1_TOKEN_BODY_BLOCK_COUNT: u64 = 64;
pub const Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT: u64 = 48;
pub const Q1_TOKEN_BODY_FULL_BLOCK_COUNT: u64 = 16;
pub const Q1_TOKEN_BODY_BLOCK_KIND_LINEAR: u32 = 1;
pub const Q1_TOKEN_BODY_BLOCK_KIND_FULL: u32 = 2;
pub const Q1_TOKEN_BODY_PROJECTION_COUNT: u64 =
    Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT * 8 + Q1_TOKEN_BODY_FULL_BLOCK_COUNT * 7;
pub const Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT: u64 = Q1_TOKEN_BODY_BLOCK_COUNT * 10;
/// Maximum accumulated rows retained by one Q1 conversation session.
///
/// This is deliberately independent from the maximum rows accepted by one
/// prompt-prefill transaction. A bounded append may advance an existing
/// session beyond the per-call prefill width without making a single request
/// allocate an unbounded prompt workspace.
/// This describes representable state. Each launch must still satisfy the
/// selected attention algorithm and the actual allocation's capacity.
pub const Q1_TOKEN_BODY_MAX_CONTEXT_ROWS: usize =
    crate::q1_full_block_contract::Q1_FULL_BLOCK_MAX_TILED_ROWS as usize;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenBodyBlockPlanV1 {
    pub block_ordinal: u32,
    pub block_kind: u32,
    pub call_index: u32,
    pub reserved_u32: u32,
    pub attention_norm_device_address: u64,
    pub current_device_address: u64,
    pub attention_input_device_address: u64,
    pub reserved: [u64; 4],
}

impl Q1TokenBodyBlockPlanV1 {
    pub fn is_well_formed(&self, expected_ordinal: usize) -> bool {
        self.block_ordinal as usize == expected_ordinal
            && matches!(
                self.block_kind,
                Q1_TOKEN_BODY_BLOCK_KIND_LINEAR | Q1_TOKEN_BODY_BLOCK_KIND_FULL
            )
            && self.reserved_u32 == 0
            && self.attention_norm_device_address != 0
            && self.current_device_address != 0
            && self.attention_input_device_address != 0
            && self.current_device_address != self.attention_input_device_address
            && self.reserved == [0; 4]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenBodyExecuteCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_plan_address: u64,
    pub block_count: u64,
    pub linear_calls_address: u64,
    pub linear_call_count: u64,
    pub full_calls_address: u64,
    pub full_call_count: u64,
    pub stream_address: u64,
    pub cache_rows_before: u64,
    pub initial_hidden_device_address: u64,
    pub final_hidden_device_address: u64,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub token_plan_fingerprint_sha256: [u8; 32],
    pub execution_policy_flags: u64,
    pub reserved: [u64; 7],
}

impl Q1TokenBodyExecuteCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_TOKEN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_plan_address != 0
            && self.block_count == Q1_TOKEN_BODY_BLOCK_COUNT
            && self.linear_calls_address != 0
            && self.linear_call_count == Q1_TOKEN_BODY_LINEAR_BLOCK_COUNT
            && self.full_calls_address != 0
            && self.full_call_count == Q1_TOKEN_BODY_FULL_BLOCK_COUNT
            && self.stream_address != 0
            && self.cache_rows_before < Q1_TOKEN_BODY_MAX_CONTEXT_ROWS as u64
            && (self.cache_rows_before < crate::q1_full_block_contract::Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS
                || self.execution_policy_flags & Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH == 0)
            && self.initial_hidden_device_address != 0
            && self.final_hidden_device_address != 0
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.token_plan_fingerprint_sha256 != [0; 32]
            && self.execution_policy_flags.count_ones() <= 1
            && self.reserved == [0; 7]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1TokenBodyComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub blocks_executed: u64,
    pub linear_blocks_executed: u64,
    pub full_blocks_executed: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub projection_count: u64,
    pub kernel_launch_count: u64,
    pub completion_count: u64,
    pub requested_policy_flags: u64,
    pub effective_policy_flags: u64,
    pub host_submission_count: u64,
    pub graph_capture_count: u64,
    pub graph_launch_count: u64,
    pub graph_node_count: u64,
    pub reserved: [u64; 2],
}

impl Q1TokenBodyComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation,
            blocks_executed: 0,
            linear_blocks_executed: 0,
            full_blocks_executed: 0,
            cache_rows_after: 0,
            elapsed_us: 0,
            projection_count: Q1_TOKEN_BODY_PROJECTION_COUNT,
            kernel_launch_count: Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT,
            completion_count: 1,
            requested_policy_flags: 0,
            effective_policy_flags: 0,
            host_submission_count: 0,
            graph_capture_count: 0,
            graph_launch_count: 0,
            graph_node_count: 0,
            reserved: [0; 2],
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        self.abi_version == Q1_TOKEN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == operation
            && self.projection_count == Q1_TOKEN_BODY_PROJECTION_COUNT
            && self.kernel_launch_count == Q1_TOKEN_BODY_KERNEL_LAUNCH_COUNT
            && self.completion_count == 1
            && self.requested_policy_flags.count_ones() <= 1
            && self.effective_policy_flags & !self.requested_policy_flags == 0
            && self.reserved == [0; 2]
    }
}

pub type Q1TokenBodyExecuteV1 = unsafe extern "C" fn(
    call: *const Q1TokenBodyExecuteCallV1,
    result: *mut Q1TokenBodyComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1TokenBodyComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q1TokenBodyExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q1TokenBodyComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_TOKEN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_TOKEN_BODY_COMPONENT_CAP_PB1_EXACT_64_BLOCK
            && self.execute.is_some()
            && self.reserved[1..] == [0; 7]
    }
}

pub type Q1TokenBodyComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1TokenBodyComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_body_context_boundary_matches_the_tiled_kv_contract() {
        assert_eq!(Q1_TOKEN_BODY_MAX_CONTEXT_ROWS, 262_144);
    }

    #[test]
    fn token_call_requires_the_complete_frozen_body() {
        let mut call = Q1TokenBodyExecuteCallV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyExecuteCallV1>() as u32,
            block_plan_address: 1,
            block_count: 64,
            linear_calls_address: 2,
            linear_call_count: 48,
            full_calls_address: 3,
            full_call_count: 16,
            stream_address: 4,
            cache_rows_before: 31,
            initial_hidden_device_address: 5,
            final_hidden_device_address: 6,
            role_plan_fingerprint_sha256: [7; 32],
            token_plan_fingerprint_sha256: [8; 32],
            execution_policy_flags: Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH,
            reserved: [0; 7],
        };
        assert!(call.is_well_formed());
        call.linear_call_count = 47;
        assert!(!call.is_well_formed());
        call.linear_call_count = 48;
        call.cache_rows_before =
            crate::q1_prompt_prefill_contract::Q1_PROMPT_PREFILL_MAX_ROWS as u64;
        assert!(call.is_well_formed());
        call.cache_rows_before = Q1_TOKEN_BODY_MAX_CONTEXT_ROWS as u64 - 1;
        assert!(call.is_well_formed());
        call.execution_policy_flags = Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH;
        assert!(!call.is_well_formed());
        call.execution_policy_flags = 0;
        call.cache_rows_before = Q1_TOKEN_BODY_MAX_CONTEXT_ROWS as u64;
        assert!(!call.is_well_formed());
        call.cache_rows_before = 31;
        call.execution_policy_flags = Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH
            | Q1_TOKEN_BODY_EXECUTION_POLICY_WHOLE_GRAPH;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn block_plan_binds_norm_current_and_input() {
        let mut block = Q1TokenBodyBlockPlanV1 {
            block_ordinal: 3,
            block_kind: Q1_TOKEN_BODY_BLOCK_KIND_FULL,
            call_index: 0,
            reserved_u32: 0,
            attention_norm_device_address: 1,
            current_device_address: 2,
            attention_input_device_address: 3,
            reserved: [0; 4],
        };
        assert!(block.is_well_formed(3));
        block.current_device_address = 3;
        assert!(!block.is_well_formed(3));
    }

    #[test]
    fn result_contract_has_one_governed_completion() {
        let result = Q1TokenBodyComponentResultV1::empty(1);
        assert!(result.is_well_formed(1));
        assert_eq!(result.projection_count, 496);
        assert_eq!(result.kernel_launch_count, 640);
        assert_eq!(result.completion_count, 1);
    }

    #[test]
    fn host_contract_relay_accepts_one_future_policy_bit() {
        let mut result = Q1TokenBodyComponentResultV1::empty(1);
        result.requested_policy_flags = 1 << 17;
        result.effective_policy_flags = 1 << 17;
        assert!(result.is_well_formed(1));
        result.requested_policy_flags |= Q1_TOKEN_BODY_EXECUTION_POLICY_LINEAR_GRAPH;
        assert!(!result.is_well_formed(1));
    }

    #[test]
    fn component_advertises_policies_without_changing_abi_layout() {
        let mut component = Q1TokenBodyComponentV1 {
            abi_version: Q1_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1TokenBodyComponentV1>() as u32,
            module_id_ptr: b"q1".as_ptr(),
            module_id_len: 2,
            capability_flags: Q1_TOKEN_BODY_COMPONENT_CAP_PB1_EXACT_64_BLOCK,
            execute: Some(dummy_execute),
            reserved: [Q1_TOKEN_BODY_EXECUTION_POLICY_MASK, 0, 0, 0, 0, 0, 0, 0],
        };
        assert!(component.is_well_formed());
        component.reserved[1] = 1;
        assert!(!component.is_well_formed());
    }

    unsafe extern "C" fn dummy_execute(
        _call: *const Q1TokenBodyExecuteCallV1,
        _result: *mut Q1TokenBodyComponentResultV1,
    ) -> i32 {
        Q1_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT
    }
}
