//! Stable private ABI for one exact Q4 Qwen3.5 PB1 token-body transaction.
//!
//! The transaction consumes the already-qualified persistent linear/full block
//! sessions in decoder order. Handles and CUDA addresses are process-local and
//! valid only while the owning model worker keeps every source and state lease
//! alive. Calls must never be serialized or replayed in another process.

use std::mem::size_of;

pub const Q4_TOKEN_BODY_COMPONENT_ABI_V1: u32 = 1;
pub const Q4_TOKEN_BODY_MULTIMODAL_ABI_V2: u32 = 2;
pub const Q4_TOKEN_BODY_COMPONENT_CAP_PB1_EXACT_64_BLOCK: u64 = 1 << 0;
pub const Q4_TOKEN_BODY_COMPONENT_STATUS_OK: i32 = 0;
pub const Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q4_TOKEN_BODY_COMPONENT_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_TOKEN_BODY_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q4_ACTIVATION_RANGE_OBSERVATION_ABI_V1: u32 = 1;

pub const Q4_TOKEN_BODY_BLOCK_COUNT: u64 = 64;
pub const Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT: u64 = 48;
pub const Q4_TOKEN_BODY_FULL_BLOCK_COUNT: u64 = 16;
pub const Q4_TOKEN_BODY_BLOCK_KIND_LINEAR: u32 = 1;
pub const Q4_TOKEN_BODY_BLOCK_KIND_FULL: u32 = 2;
pub const Q4_TOKEN_BODY_ATTENTION_NORM_Q8_PLAN_MARKER: u64 = 0x5141_544E_3852_4D53;
pub const Q4_TOKEN_BODY_PROJECTION_COUNT: u64 =
    Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT * 8 + Q4_TOKEN_BODY_FULL_BLOCK_COUNT * 7;
pub const Q4_TOKEN_BODY_KERNEL_LAUNCH_COUNT: u64 = Q4_TOKEN_BODY_BLOCK_COUNT * 11;
pub const Q4_TOKEN_BODY_EXACT_PREFILL_KERNEL_LAUNCH_COUNT: u64 = Q4_TOKEN_BODY_BLOCK_COUNT * 12;
pub const Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE: u64 = 1 << 0;
pub const Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL: u64 = 1 << 1;
pub const Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED: u64 = 1 << 2;
pub const Q4_TOKEN_BODY_DIAGNOSTIC_PREFIX_SHIFT: u32 = 8;
pub const Q4_TOKEN_BODY_DIAGNOSTIC_PREFIX_MASK: u64 = 0x7f << Q4_TOKEN_BODY_DIAGNOSTIC_PREFIX_SHIFT;
pub const Q4_TOKEN_BODY_DIAGNOSTIC_MASK: u64 =
    Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE | Q4_TOKEN_BODY_DIAGNOSTIC_PREFIX_MASK;
pub const Q4_TOKEN_BODY_CONTROL_MASK: u64 = Q4_TOKEN_BODY_DIAGNOSTIC_MASK
    | Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL
    | Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED;
pub const Q4_TOKEN_BODY_DEVICE_PROFILE_EVENT_COUNT: u64 = 1 + Q4_TOKEN_BODY_BLOCK_COUNT * 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4ActivationRangeObservationV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub position: u64,
    pub stream_address: u64,
    pub activated_device_address: u64,
    pub value_count: u64,
    pub lineage_digest: [u8; 32],
    pub reserved: [u64; 4],
}

impl Q4ActivationRangeObservationV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_ACTIVATION_RANGE_OBSERVATION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && u64::from(self.block_ordinal) < Q4_TOKEN_BODY_BLOCK_COUNT
            && self.reserved_u32 == 0
            && self.stream_address != 0
            && self.activated_device_address != 0
            && (1..=16 * 1024 * 1024).contains(&self.value_count)
            && self.lineage_digest != [0; 32]
            && self.reserved == [0; 4]
    }
}

pub type Q4ActivationRangeObserverV1 =
    unsafe extern "C" fn(observation: *const Q4ActivationRangeObservationV1) -> i32;

pub fn q4_token_body_diagnostic_prefix_blocks(flags: u64) -> Option<u64> {
    let blocks =
        (flags & Q4_TOKEN_BODY_DIAGNOSTIC_PREFIX_MASK) >> Q4_TOKEN_BODY_DIAGNOSTIC_PREFIX_SHIFT;
    (blocks > 0).then_some(blocks)
}

pub fn q4_token_body_diagnostic_prefix_flags(blocks: u64) -> Result<u64, String> {
    if blocks == 0 || blocks >= Q4_TOKEN_BODY_BLOCK_COUNT {
        return Err(format!("q4_token_body_diagnostic_prefix_blocks:{blocks}"));
    }
    Ok(blocks << Q4_TOKEN_BODY_DIAGNOSTIC_PREFIX_SHIFT)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4TokenBodyBlockPlanV1 {
    pub block_ordinal: u32,
    pub block_kind: u32,
    pub call_index: u32,
    pub reserved_u32: u32,
    pub session_handle_address: u64,
    pub current_device_address: u64,
    pub output_device_address: u64,
    pub attention_norm_function_handle: u64,
    pub attention_norm_scale_device_address: u64,
    pub reserved: [u64; 3],
}

impl Q4TokenBodyBlockPlanV1 {
    pub fn attention_norm_q8_function_handle(&self) -> Option<u64> {
        (self.reserved[0] != 0
            && self.reserved[1] == Q4_TOKEN_BODY_ATTENTION_NORM_Q8_PLAN_MARKER
            && self.reserved[2] == 0)
            .then_some(self.reserved[0])
    }

    pub fn is_well_formed(&self, expected_ordinal: usize) -> bool {
        self.block_ordinal as usize == expected_ordinal
            && matches!(
                self.block_kind,
                Q4_TOKEN_BODY_BLOCK_KIND_LINEAR | Q4_TOKEN_BODY_BLOCK_KIND_FULL
            )
            && self.reserved_u32 == 0
            && self.session_handle_address != 0
            && self.current_device_address != 0
            && self.output_device_address != 0
            && self.current_device_address != self.output_device_address
            && self.attention_norm_function_handle != 0
            && self.attention_norm_scale_device_address != 0
            && (self.reserved == [0; 3] || self.attention_norm_q8_function_handle().is_some())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4TokenBodyExecuteCallV1 {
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
    pub diagnostic_flags: u64,
    pub reserved: [u64; 7],
}

impl Q4TokenBodyExecuteCallV1 {
    pub fn activation_range_observer_address(&self) -> Option<u64> {
        (self.reserved[0] != 0).then_some(self.reserved[0])
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_TOKEN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_plan_address != 0
            && self.block_count == Q4_TOKEN_BODY_BLOCK_COUNT
            && self.linear_calls_address != 0
            && self.linear_call_count == Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            && self.full_calls_address != 0
            && self.full_call_count == Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            && self.stream_address != 0
            && self.cache_rows_before < 65_536
            && self.initial_hidden_device_address != 0
            && self.final_hidden_device_address != 0
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.token_plan_fingerprint_sha256 != [0; 32]
            && self.diagnostic_flags & !Q4_TOKEN_BODY_CONTROL_MASK == 0
            && q4_token_body_diagnostic_prefix_blocks(self.diagnostic_flags)
                .is_none_or(|blocks| blocks < Q4_TOKEN_BODY_BLOCK_COUNT)
            && !(self.diagnostic_flags & Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE != 0
                && q4_token_body_diagnostic_prefix_blocks(self.diagnostic_flags).is_some())
            && self.reserved[1..].iter().all(|value| *value == 0)
    }
}

/// Additive cached-token call that decouples physical KV placement from the
/// logical Qwen multimodal rotary position. The embedded V1 transaction keeps
/// all existing body, cache, and source identities authoritative.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4TokenBodyExecuteCallV2 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub base_call: Q4TokenBodyExecuteCallV1,
    pub rotary_cos_f32_host_address: u64,
    pub rotary_sin_f32_host_address: u64,
    pub rotary_half_dim: u64,
    pub logical_position: u64,
    pub prompt_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 6],
}

impl Q4TokenBodyExecuteCallV2 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_TOKEN_BODY_MULTIMODAL_ABI_V2
            && self.struct_size as usize == size_of::<Self>()
            && self.base_call.is_well_formed()
            && self.base_call.diagnostic_flags & Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL == 0
            && self.rotary_cos_f32_host_address != 0
            && self.rotary_cos_f32_host_address % 4 == 0
            && self.rotary_sin_f32_host_address != 0
            && self.rotary_sin_f32_host_address % 4 == 0
            && self.rotary_half_dim == 32
            && self.logical_position < 65_536
            && self.prompt_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 6]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4TokenBodyComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub blocks_executed: u64,
    pub linear_blocks_executed: u64,
    pub full_blocks_executed: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub linear_elapsed_us: u64,
    pub full_elapsed_us: u64,
    pub projection_count: u64,
    pub kernel_launch_count: u64,
    pub completion_count: u64,
    pub component_entry_count: u64,
    pub host_stage_returns_avoided: u64,
    pub static_plan_reuses: u64,
    pub attention_norm_elapsed_us: u64,
    pub device_body_ns: u64,
    pub device_attention_norm_ns: u64,
    pub device_linear_block_ns: u64,
    pub device_full_block_ns: u64,
    pub device_event_record_count: u64,
    pub device_sync_count: u64,
}

impl Q4TokenBodyComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_TOKEN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation,
            blocks_executed: 0,
            linear_blocks_executed: 0,
            full_blocks_executed: 0,
            cache_rows_after: 0,
            elapsed_us: 0,
            linear_elapsed_us: 0,
            full_elapsed_us: 0,
            projection_count: Q4_TOKEN_BODY_PROJECTION_COUNT,
            kernel_launch_count: 0,
            completion_count: 1,
            component_entry_count: 1,
            host_stage_returns_avoided: 0,
            static_plan_reuses: 0,
            attention_norm_elapsed_us: 0,
            device_body_ns: 0,
            device_attention_norm_ns: 0,
            device_linear_block_ns: 0,
            device_full_block_ns: 0,
            device_event_record_count: 0,
            device_sync_count: 0,
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        self.abi_version == Q4_TOKEN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == operation
            && self.projection_count == Q4_TOKEN_BODY_PROJECTION_COUNT
            && self.completion_count == 1
            && self.component_entry_count == 1
            && ((self.device_event_record_count == 0
                && self.device_sync_count == 0
                && self.device_body_ns == 0
                && self.device_attention_norm_ns == 0
                && self.device_linear_block_ns == 0
                && self.device_full_block_ns == 0)
                || (self.device_event_record_count == Q4_TOKEN_BODY_DEVICE_PROFILE_EVENT_COUNT
                    && self.device_sync_count == 1
                    && self.device_body_ns
                        >= self
                            .device_attention_norm_ns
                            .saturating_add(self.device_linear_block_ns)
                            .saturating_add(self.device_full_block_ns)))
    }
}

pub type Q4TokenBodyExecuteV1 = unsafe extern "C" fn(
    call: *const Q4TokenBodyExecuteCallV1,
    result: *mut Q4TokenBodyComponentResultV1,
) -> i32;

pub type Q4TokenBodyExecuteV2 = unsafe extern "C" fn(
    call: *const Q4TokenBodyExecuteCallV2,
    result: *mut Q4TokenBodyComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4TokenBodyComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q4TokenBodyExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q4TokenBodyComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_TOKEN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q4_TOKEN_BODY_COMPONENT_CAP_PB1_EXACT_64_BLOCK
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q4TokenBodyComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q4TokenBodyComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_call_requires_the_complete_q4_body() {
        let mut call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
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
            diagnostic_flags: 0,
            reserved: [0; 7],
        };
        assert!(call.is_well_formed());
        call.full_call_count = 15;
        assert!(!call.is_well_formed());
        call.full_call_count = 16;
        call.cache_rows_before = 65_535;
        assert!(call.is_well_formed());
        call.cache_rows_before = 65_536;
        assert!(!call.is_well_formed());
        call.cache_rows_before = 31;
        call.reserved[0] = 9;
        assert_eq!(call.activation_range_observer_address(), Some(9));
        assert!(call.is_well_formed());
        call.reserved[1] = 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn multimodal_token_call_keeps_physical_and_logical_positions_separate() {
        let base_call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: 1,
            block_count: 64,
            linear_calls_address: 2,
            linear_call_count: 48,
            full_calls_address: 3,
            full_call_count: 16,
            stream_address: 4,
            cache_rows_before: 1_411,
            initial_hidden_device_address: 5,
            final_hidden_device_address: 6,
            role_plan_fingerprint_sha256: [7; 32],
            token_plan_fingerprint_sha256: [8; 32],
            diagnostic_flags: Q4_TOKEN_BODY_EXECUTION_EXACT_CACHED,
            reserved: [0; 7],
        };
        let mut call = Q4TokenBodyExecuteCallV2 {
            abi_version: Q4_TOKEN_BODY_MULTIMODAL_ABI_V2,
            struct_size: size_of::<Q4TokenBodyExecuteCallV2>() as u32,
            base_call,
            rotary_cos_f32_host_address: 12,
            rotary_sin_f32_host_address: 16,
            rotary_half_dim: 32,
            logical_position: 61,
            prompt_plan_fingerprint_sha256: [9; 32],
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
        call.logical_position = 65_535;
        assert!(call.is_well_formed());
        call.logical_position = 65_536;
        assert!(!call.is_well_formed());
        call.logical_position = 61;
        call.base_call.diagnostic_flags = Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn block_plan_binds_session_and_hidden_chain() {
        let mut block = Q4TokenBodyBlockPlanV1 {
            block_ordinal: 3,
            block_kind: Q4_TOKEN_BODY_BLOCK_KIND_FULL,
            call_index: 0,
            reserved_u32: 0,
            session_handle_address: 1,
            current_device_address: 2,
            output_device_address: 3,
            attention_norm_function_handle: 4,
            attention_norm_scale_device_address: 5,
            reserved: [0; 3],
        };
        assert!(block.is_well_formed(3));
        block.output_device_address = 2;
        assert!(!block.is_well_formed(3));
        block.output_device_address = 3;
        block.attention_norm_function_handle = 0;
        assert!(!block.is_well_formed(3));
    }

    #[test]
    fn result_contract_has_one_governed_component_entry() {
        let result = Q4TokenBodyComponentResultV1::empty(1);
        assert!(result.is_well_formed(1));
        assert_eq!(result.projection_count, 496);
        assert_eq!(Q4_TOKEN_BODY_KERNEL_LAUNCH_COUNT, 704);
        assert_eq!(Q4_TOKEN_BODY_EXACT_PREFILL_KERNEL_LAUNCH_COUNT, 768);
        assert_eq!(result.completion_count, 1);
        assert_eq!(result.component_entry_count, 1);
    }

    #[test]
    fn diagnostic_prefix_is_bounded_and_excludes_device_profile() {
        let flags = q4_token_body_diagnostic_prefix_flags(17).unwrap();
        assert_eq!(q4_token_body_diagnostic_prefix_blocks(flags), Some(17));
        assert!(q4_token_body_diagnostic_prefix_flags(0).is_err());
        assert!(q4_token_body_diagnostic_prefix_flags(64).is_err());

        let mut call = Q4TokenBodyExecuteCallV1 {
            abi_version: Q4_TOKEN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4TokenBodyExecuteCallV1>() as u32,
            block_plan_address: 1,
            block_count: 64,
            linear_calls_address: 2,
            linear_call_count: 48,
            full_calls_address: 3,
            full_call_count: 16,
            stream_address: 4,
            cache_rows_before: 0,
            initial_hidden_device_address: 5,
            final_hidden_device_address: 6,
            role_plan_fingerprint_sha256: [7; 32],
            token_plan_fingerprint_sha256: [8; 32],
            diagnostic_flags: flags,
            reserved: [0; 7],
        };
        assert!(call.is_well_formed());
        call.diagnostic_flags |= Q4_TOKEN_BODY_EXECUTION_EXACT_PREFILL;
        assert!(call.is_well_formed());
        call.diagnostic_flags |= Q4_TOKEN_BODY_DIAGNOSTIC_DEVICE_PROFILE;
        assert!(!call.is_well_formed());
    }
}
