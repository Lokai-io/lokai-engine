//! Stable private ABI for one exact block-major Q4 prompt-body transaction.
//!
//! The call borrows an already-validated token-body plan and device buffers
//! from the owning model session. All addresses are process-local and must not
//! be serialized, persisted, or replayed outside that session.

use std::mem::size_of;

use crate::q4_token_body_contract::{
    Q4TokenBodyExecuteCallV1, Q4_TOKEN_BODY_BLOCK_COUNT, Q4_TOKEN_BODY_FULL_BLOCK_COUNT,
    Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT,
};

pub const Q4_PROMPT_BODY_COMPONENT_ABI_V1: u32 = 1;
pub const Q4_PROMPT_BODY_MULTIMODAL_ABI_V2: u32 = 2;
pub const Q4_PROMPT_BLOCK_PREFILL_ABI_V1: u32 = 1;
pub const Q4_PROMPT_BODY_COMPONENT_CAP_EXACT_BLOCK_MAJOR_Q4: u64 = 1 << 0;
pub const Q4_PROMPT_BODY_COMPONENT_STATUS_OK: i32 = 0;
pub const Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q4_PROMPT_BODY_COMPONENT_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_PROMPT_BODY_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q4_PROMPT_BODY_MAX_ROWS: u64 = 8_192;

pub const Q4_PROMPT_HIDDEN_SIZE: u64 = 5_120;
pub const Q4_PROMPT_PROJECTION_VALUES_PER_ROW: u64 = 16_480;
pub const Q4_PROMPT_CORE_VALUES_PER_ROW: u64 = 6_144;
pub const Q4_PROMPT_INTERMEDIATE_SIZE: u64 = 17_408;
pub const Q4_PROMPT_BODY_REWIND_OPERATION: u32 = 2;
pub const Q4_PROMPT_BODY_ADOPT_ROWS_OPERATION: u32 = 3;
pub const Q4_PROMPT_BLOCK_PREFILL_OPERATION: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4PromptBlockBuffersV1 {
    pub input_device_address: u64,
    pub normalized_device_address: u64,
    pub normalized_capacity_values: u64,
    pub projection_device_address: u64,
    pub projection_capacity_values: u64,
    pub core_device_address: u64,
    pub core_capacity_values: u64,
    pub mixer_after_device_address: u64,
    pub mixer_after_capacity_values: u64,
    pub ffn_input_device_address: u64,
    pub ffn_input_capacity_values: u64,
    pub gate_up_device_address: u64,
    pub gate_up_capacity_values: u64,
    pub activated_device_address: u64,
    pub activated_capacity_values: u64,
    pub output_device_address: u64,
    pub output_capacity_values: u64,
    pub reserved: [u64; 4],
}

impl Q4PromptBlockBuffersV1 {
    pub fn is_well_formed(&self, rows: u64) -> bool {
        let hidden = rows.checked_mul(Q4_PROMPT_HIDDEN_SIZE);
        let projection = rows.checked_mul(Q4_PROMPT_PROJECTION_VALUES_PER_ROW);
        let core = rows.checked_mul(Q4_PROMPT_CORE_VALUES_PER_ROW);
        let gate_up = rows.checked_mul(2 * Q4_PROMPT_INTERMEDIATE_SIZE);
        let activated = rows.checked_mul(Q4_PROMPT_INTERMEDIATE_SIZE);
        [
            self.input_device_address,
            self.normalized_device_address,
            self.projection_device_address,
            self.core_device_address,
            self.mixer_after_device_address,
            self.ffn_input_device_address,
            self.gate_up_device_address,
            self.activated_device_address,
            self.output_device_address,
        ]
        .iter()
        .all(|address| *address != 0)
            && hidden.is_some_and(|required| {
                self.normalized_capacity_values >= required
                    && self.mixer_after_capacity_values >= required
                    && self.ffn_input_capacity_values >= required
                    && self.output_capacity_values >= required
            })
            && projection.is_some_and(|required| self.projection_capacity_values >= required)
            && core.is_some_and(|required| self.core_capacity_values >= required)
            && gate_up.is_some_and(|required| self.gate_up_capacity_values >= required)
            && activated.is_some_and(|required| self.activated_capacity_values >= required)
            && self.reserved == [0; 4]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBodyExecuteCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub token_body_call_address: u64,
    pub prompt_rows: u64,
    pub block_buffers_address: u64,
    pub block_buffer_count: u64,
    pub linear_conv_rows_function_handle: u64,
    pub linear_recurrent_rows_function_handle: u64,
    pub q8_projection_tile4_function_handle: u64,
    pub q8_gate_up_tile4_function_handle: u64,
    pub q8_projection_tile8_function_handle: u64,
    pub q8_gate_up_tile8_function_handle: u64,
    pub q8_projection_vector_tile4_function_handle: u64,
    pub q8_gate_up_vector_tile4_function_handle: u64,
    pub q8_projection_vector_tile4_residual_function_handle: u64,
    pub q8_grouped_projection_function_handle: u64,
    pub full_attention_append_kv_rows4_host_parity_function_handle: u64,
    pub full_attention_source_order_rows4_host_parity_function_handle: u64,
    pub full_attention_append_kv_rows4_device_function_handle: u64,
    pub full_attention_segmented_rows4_function_handle: u64,
}

impl Q4PromptBodyExecuteCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.token_body_call_address != 0
            && (1..=Q4_PROMPT_BODY_MAX_ROWS).contains(&self.prompt_rows)
            && self.block_buffers_address != 0
            && self.block_buffer_count == Q4_TOKEN_BODY_BLOCK_COUNT
            && ((self.linear_conv_rows_function_handle == 0
                && self.linear_recurrent_rows_function_handle == 0)
                || (self.linear_conv_rows_function_handle != 0
                    && self.linear_recurrent_rows_function_handle != 0))
            && self.q8_projection_tile4_function_handle != 0
            && self.q8_gate_up_tile4_function_handle != 0
            && ((self.q8_projection_tile8_function_handle == 0
                && self.q8_gate_up_tile8_function_handle == 0)
                || (self.q8_projection_tile8_function_handle != 0
                    && self.q8_gate_up_tile8_function_handle != 0))
            && ((self.q8_projection_vector_tile4_function_handle == 0
                && self.q8_gate_up_vector_tile4_function_handle == 0)
                || (self.q8_projection_vector_tile4_function_handle != 0
                    && self.q8_gate_up_vector_tile4_function_handle != 0))
            && ((self.full_attention_append_kv_rows4_host_parity_function_handle == 0
                && self.full_attention_source_order_rows4_host_parity_function_handle == 0)
                || (self.full_attention_append_kv_rows4_host_parity_function_handle != 0
                    && self.full_attention_source_order_rows4_host_parity_function_handle != 0))
            && ((self.full_attention_append_kv_rows4_device_function_handle == 0
                && self.full_attention_segmented_rows4_function_handle == 0)
                || (self.full_attention_append_kv_rows4_device_function_handle != 0
                    && self.full_attention_segmented_rows4_function_handle != 0))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBodyComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub prompt_rows: u64,
    pub blocks_executed: u64,
    pub linear_blocks_executed: u64,
    pub full_blocks_executed: u64,
    pub cache_rows_after: u64,
    pub output_rows_device_address: u64,
    pub elapsed_us: u64,
    pub projection_launch_count: u64,
    pub attention_launch_count: u64,
    pub pointwise_launch_count: u64,
    pub kernel_launch_count: u64,
    pub host_submission_count: u64,
    pub completion_count: u64,
    pub component_entry_count: u64,
    pub reserved: [u64; 6],
}

impl Q4PromptBodyComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation,
            prompt_rows: 0,
            blocks_executed: 0,
            linear_blocks_executed: 0,
            full_blocks_executed: 0,
            cache_rows_after: 0,
            output_rows_device_address: 0,
            elapsed_us: 0,
            projection_launch_count: 0,
            attention_launch_count: 0,
            pointwise_launch_count: 0,
            kernel_launch_count: 0,
            host_submission_count: 0,
            completion_count: 1,
            component_entry_count: 1,
            reserved: [0; 6],
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == operation
            && self.prompt_rows <= Q4_PROMPT_BODY_MAX_ROWS
            && self.blocks_executed <= Q4_TOKEN_BODY_BLOCK_COUNT
            && self.linear_blocks_executed <= Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            && self.full_blocks_executed <= Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            && self.kernel_launch_count
                == self
                    .projection_launch_count
                    .saturating_add(self.attention_launch_count)
                    .saturating_add(self.pointwise_launch_count)
            && self.host_submission_count == self.kernel_launch_count
            && self.completion_count == 1
            && self.component_entry_count == 1
            && self.reserved == [0; 6]
    }
}

pub type Q4PromptBodyExecuteV1 = unsafe extern "C" fn(
    call: *const Q4PromptBodyExecuteCallV1,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32;

/// Additive multimodal prompt call. The embedded V1 call preserves the
/// qualified body contract while the borrowed host tables replace scalar
/// text RoPE for exactly this prompt chunk.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBodyExecuteCallV2 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub base_call: Q4PromptBodyExecuteCallV1,
    pub rotary_cos_f32_host_address: u64,
    pub rotary_sin_f32_host_address: u64,
    pub rotary_rows: u64,
    pub rotary_half_dim: u64,
    pub prompt_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 6],
}

impl Q4PromptBodyExecuteCallV2 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_MULTIMODAL_ABI_V2
            && self.struct_size as usize == size_of::<Self>()
            && self.base_call.is_well_formed()
            && self.rotary_cos_f32_host_address != 0
            && self.rotary_sin_f32_host_address != 0
            && self.rotary_rows == self.base_call.prompt_rows
            && self.rotary_half_dim == 32
            && self.prompt_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 6]
    }
}

pub type Q4PromptBodyExecuteV2 = unsafe extern "C" fn(
    call: *const Q4PromptBodyExecuteCallV2,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32;

/// Additive one-block prompt transaction used by block-major prefill. The
/// embedded V1 call retains the qualified kernel handles and the complete
/// token-plan identity, while `block_ordinal` selects the only session that is
/// permitted to advance. Other block sessions may intentionally be at
/// different cache positions during this operation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBlockPrefillCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub base_call: Q4PromptBodyExecuteCallV1,
    pub block_ordinal: u32,
    pub expected_block_kind: u32,
    pub expected_cache_rows: u64,
    pub token_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 4],
}

impl Q4PromptBlockPrefillCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BLOCK_PREFILL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.base_call.is_well_formed()
            && u64::from(self.block_ordinal) < Q4_TOKEN_BODY_BLOCK_COUNT
            && matches!(self.expected_block_kind, 1 | 2)
            && self.expected_cache_rows < 65_536
            && self.token_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 4]
    }
}

pub type Q4PromptBlockPrefillV1 = unsafe extern "C" fn(
    call: *const Q4PromptBlockPrefillCallV1,
    result: *mut Q4PromptBodyComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBodyRewindCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_plan_address: u64,
    pub block_count: u64,
    pub expected_cache_rows: u64,
    pub target_cache_rows: u64,
    pub token_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 6],
}

impl Q4PromptBodyRewindCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_plan_address != 0
            && self.block_count == Q4_TOKEN_BODY_BLOCK_COUNT
            && self.target_cache_rows <= self.expected_cache_rows
            && self.expected_cache_rows < 65_536
            && self.token_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 6]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBodyRewindResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub blocks_rewound: u64,
    pub linear_blocks_rewound: u64,
    pub full_blocks_rewound: u64,
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub reserved: [u64; 6],
}

impl Q4PromptBodyRewindResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation: Q4_PROMPT_BODY_REWIND_OPERATION,
            blocks_rewound: 0,
            linear_blocks_rewound: 0,
            full_blocks_rewound: 0,
            cache_rows_before: 0,
            cache_rows_after: 0,
            elapsed_us: 0,
            reserved: [0; 6],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == Q4_PROMPT_BODY_REWIND_OPERATION
            && self.blocks_rewound <= Q4_TOKEN_BODY_BLOCK_COUNT
            && self.linear_blocks_rewound <= Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            && self.full_blocks_rewound <= Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            && self
                .linear_blocks_rewound
                .saturating_add(self.full_blocks_rewound)
                == self.blocks_rewound
            && self.cache_rows_after <= self.cache_rows_before
            && self.reserved == [0; 6]
    }
}

pub type Q4PromptBodyRewindV1 = unsafe extern "C" fn(
    call: *const Q4PromptBodyRewindCallV1,
    result: *mut Q4PromptBodyRewindResultV1,
) -> i32;

/// Advance only the host-visible row authority of a fresh block-session set
/// after its mutable recurrent and K/V state has been restored on device.
/// The caller owns and verifies the device copies before entering this ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBodyAdoptRowsCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_plan_address: u64,
    pub block_count: u64,
    pub expected_cache_rows: u64,
    pub target_cache_rows: u64,
    pub token_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 6],
}

impl Q4PromptBodyAdoptRowsCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_plan_address != 0
            && self.block_count == Q4_TOKEN_BODY_BLOCK_COUNT
            && self.expected_cache_rows == 0
            && self.target_cache_rows > self.expected_cache_rows
            && self.target_cache_rows < 65_536
            && self.token_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 6]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBodyAdoptRowsResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub blocks_adopted: u64,
    pub linear_blocks_adopted: u64,
    pub full_blocks_adopted: u64,
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub reserved: [u64; 6],
}

impl Q4PromptBodyAdoptRowsResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation: Q4_PROMPT_BODY_ADOPT_ROWS_OPERATION,
            blocks_adopted: 0,
            linear_blocks_adopted: 0,
            full_blocks_adopted: 0,
            cache_rows_before: 0,
            cache_rows_after: 0,
            elapsed_us: 0,
            reserved: [0; 6],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == Q4_PROMPT_BODY_ADOPT_ROWS_OPERATION
            && self.blocks_adopted <= Q4_TOKEN_BODY_BLOCK_COUNT
            && self.linear_blocks_adopted <= Q4_TOKEN_BODY_LINEAR_BLOCK_COUNT
            && self.full_blocks_adopted <= Q4_TOKEN_BODY_FULL_BLOCK_COUNT
            && self
                .linear_blocks_adopted
                .saturating_add(self.full_blocks_adopted)
                == self.blocks_adopted
            && self.cache_rows_before == 0
            && self.cache_rows_after > self.cache_rows_before
            && self.reserved == [0; 6]
    }
}

pub type Q4PromptBodyAdoptRowsV1 = unsafe extern "C" fn(
    call: *const Q4PromptBodyAdoptRowsCallV1,
    result: *mut Q4PromptBodyAdoptRowsResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4PromptBodyComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q4PromptBodyExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q4PromptBodyComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q4_PROMPT_BODY_COMPONENT_CAP_EXACT_BLOCK_MAJOR_Q4
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q4PromptBodyComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q4PromptBodyComponentV1;

pub fn borrowed_token_body_call(
    call: &Q4PromptBodyExecuteCallV1,
) -> Option<&Q4TokenBodyExecuteCallV1> {
    if !call.is_well_formed() {
        return None;
    }
    unsafe { (call.token_body_call_address as usize as *const Q4TokenBodyExecuteCallV1).as_ref() }
}

pub const Q4_PROMPT_LARGE_BATCH_WORKSPACE_RELEASE_OPERATION: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptLargeBatchWorkspaceReleaseCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub reserved: [u64; 6],
}

impl Q4PromptLargeBatchWorkspaceReleaseCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.stream_address != 0
            && self.reserved.iter().all(|&v| v == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptLargeBatchWorkspaceReleaseResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub released_stream_address: u64,
    pub workspace_removed: u32,
    pub reserved_u32: u32,
    pub reserved: [u64; 6],
}

impl Q4PromptLargeBatchWorkspaceReleaseResultV1 {
    pub fn empty() -> Self {
        Self {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            released_stream_address: 0,
            workspace_removed: 0,
            reserved_u32: 0,
            reserved: [0; 6],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.released_stream_address != 0
            && (self.workspace_removed == 0 || self.workspace_removed == 1)
            && self.reserved_u32 == 0
            && self.reserved.iter().all(|&v| v == 0)
    }
}

pub type Q4PromptLargeBatchWorkspaceReleaseV1 = unsafe extern "C" fn(
    call: *const Q4PromptLargeBatchWorkspaceReleaseCallV1,
    result: *mut Q4PromptLargeBatchWorkspaceReleaseResultV1,
) -> i32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_buffers_require_complete_multirow_capacity() {
        let rows = 8;
        let mut buffers = Q4PromptBlockBuffersV1 {
            input_device_address: 1,
            normalized_device_address: 2,
            normalized_capacity_values: rows * Q4_PROMPT_HIDDEN_SIZE,
            projection_device_address: 3,
            projection_capacity_values: rows * Q4_PROMPT_PROJECTION_VALUES_PER_ROW,
            core_device_address: 4,
            core_capacity_values: rows * Q4_PROMPT_CORE_VALUES_PER_ROW,
            mixer_after_device_address: 5,
            mixer_after_capacity_values: rows * Q4_PROMPT_HIDDEN_SIZE,
            ffn_input_device_address: 6,
            ffn_input_capacity_values: rows * Q4_PROMPT_HIDDEN_SIZE,
            gate_up_device_address: 7,
            gate_up_capacity_values: rows * 2 * Q4_PROMPT_INTERMEDIATE_SIZE,
            activated_device_address: 8,
            activated_capacity_values: rows * Q4_PROMPT_INTERMEDIATE_SIZE,
            output_device_address: 9,
            output_capacity_values: rows * Q4_PROMPT_HIDDEN_SIZE,
            reserved: [0; 4],
        };
        assert!(buffers.is_well_formed(rows));
        buffers.projection_capacity_values -= 1;
        assert!(!buffers.is_well_formed(rows));
    }

    #[test]
    fn prompt_call_is_bounded_to_one_complete_body() {
        let mut call = Q4PromptBodyExecuteCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyExecuteCallV1>() as u32,
            token_body_call_address: 1,
            prompt_rows: 47,
            block_buffers_address: 2,
            block_buffer_count: Q4_TOKEN_BODY_BLOCK_COUNT,
            linear_conv_rows_function_handle: 3,
            linear_recurrent_rows_function_handle: 4,
            q8_projection_tile4_function_handle: 5,
            q8_gate_up_tile4_function_handle: 6,
            q8_projection_tile8_function_handle: 0,
            q8_gate_up_tile8_function_handle: 0,
            q8_projection_vector_tile4_function_handle: 0,
            q8_gate_up_vector_tile4_function_handle: 0,
            q8_projection_vector_tile4_residual_function_handle: 0,
            q8_grouped_projection_function_handle: 11,
            full_attention_append_kv_rows4_host_parity_function_handle: 12,
            full_attention_source_order_rows4_host_parity_function_handle: 13,
            full_attention_append_kv_rows4_device_function_handle: 14,
            full_attention_segmented_rows4_function_handle: 15,
        };
        assert!(call.is_well_formed());
        call.q8_projection_tile8_function_handle = 7;
        assert!(!call.is_well_formed());
        call.q8_gate_up_tile8_function_handle = 8;
        assert!(call.is_well_formed());
        call.q8_projection_vector_tile4_function_handle = 9;
        assert!(!call.is_well_formed());
        call.q8_gate_up_vector_tile4_function_handle = 10;
        assert!(call.is_well_formed());
        call.q8_grouped_projection_function_handle = 0;
        assert!(call.is_well_formed());
        call.q8_grouped_projection_function_handle = 11;
        call.full_attention_source_order_rows4_host_parity_function_handle = 0;
        assert!(!call.is_well_formed());
        call.full_attention_source_order_rows4_host_parity_function_handle = 13;
        call.full_attention_segmented_rows4_function_handle = 0;
        assert!(!call.is_well_formed());
        call.full_attention_segmented_rows4_function_handle = 15;
        call.prompt_rows = Q4_PROMPT_BODY_MAX_ROWS + 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn rewind_contract_is_monotonic_and_fingerprint_bound() {
        let mut call = Q4PromptBodyRewindCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyRewindCallV1>() as u32,
            block_plan_address: 1,
            block_count: Q4_TOKEN_BODY_BLOCK_COUNT,
            expected_cache_rows: 42,
            target_cache_rows: 39,
            token_plan_fingerprint_sha256: [7; 32],
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
        call.target_cache_rows = 43;
        assert!(!call.is_well_formed());
        call.target_cache_rows = 39;
        call.token_plan_fingerprint_sha256 = [0; 32];
        assert!(!call.is_well_formed());
    }

    #[test]
    fn adopted_rows_require_a_fresh_fingerprint_bound_session() {
        let mut call = Q4PromptBodyAdoptRowsCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyAdoptRowsCallV1>() as u32,
            block_plan_address: 1,
            block_count: Q4_TOKEN_BODY_BLOCK_COUNT,
            expected_cache_rows: 0,
            target_cache_rows: 42,
            token_plan_fingerprint_sha256: [7; 32],
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
        call.expected_cache_rows = 1;
        assert!(!call.is_well_formed());
        call.expected_cache_rows = 0;
        call.target_cache_rows = 0;
        assert!(!call.is_well_formed());
        call.target_cache_rows = 42;
        call.token_plan_fingerprint_sha256 = [0; 32];
        assert!(!call.is_well_formed());
    }

    #[test]
    fn multimodal_call_is_additive_and_fingerprint_bound() {
        let base_call = Q4PromptBodyExecuteCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyExecuteCallV1>() as u32,
            token_body_call_address: 1,
            prompt_rows: 4,
            block_buffers_address: 2,
            block_buffer_count: Q4_TOKEN_BODY_BLOCK_COUNT,
            linear_conv_rows_function_handle: 3,
            linear_recurrent_rows_function_handle: 4,
            q8_projection_tile4_function_handle: 5,
            q8_gate_up_tile4_function_handle: 6,
            q8_projection_tile8_function_handle: 0,
            q8_gate_up_tile8_function_handle: 0,
            q8_projection_vector_tile4_function_handle: 0,
            q8_gate_up_vector_tile4_function_handle: 0,
            q8_projection_vector_tile4_residual_function_handle: 0,
            q8_grouped_projection_function_handle: 0,
            full_attention_append_kv_rows4_host_parity_function_handle: 0,
            full_attention_source_order_rows4_host_parity_function_handle: 0,
            full_attention_append_kv_rows4_device_function_handle: 0,
            full_attention_segmented_rows4_function_handle: 0,
        };
        let mut call = Q4PromptBodyExecuteCallV2 {
            abi_version: Q4_PROMPT_BODY_MULTIMODAL_ABI_V2,
            struct_size: size_of::<Q4PromptBodyExecuteCallV2>() as u32,
            base_call,
            rotary_cos_f32_host_address: 7,
            rotary_sin_f32_host_address: 8,
            rotary_rows: 4,
            rotary_half_dim: 32,
            prompt_plan_fingerprint_sha256: [9; 32],
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
        call.rotary_rows = 3;
        assert!(!call.is_well_formed());
        call.rotary_rows = 4;
        call.prompt_plan_fingerprint_sha256 = [0; 32];
        assert!(!call.is_well_formed());
    }

    #[test]
    fn block_prefill_call_is_single_block_and_fingerprint_bound() {
        let base_call = Q4PromptBodyExecuteCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptBodyExecuteCallV1>() as u32,
            token_body_call_address: 1,
            prompt_rows: 4,
            block_buffers_address: 2,
            block_buffer_count: Q4_TOKEN_BODY_BLOCK_COUNT,
            linear_conv_rows_function_handle: 3,
            linear_recurrent_rows_function_handle: 4,
            q8_projection_tile4_function_handle: 5,
            q8_gate_up_tile4_function_handle: 6,
            q8_projection_tile8_function_handle: 0,
            q8_gate_up_tile8_function_handle: 0,
            q8_projection_vector_tile4_function_handle: 0,
            q8_gate_up_vector_tile4_function_handle: 0,
            q8_projection_vector_tile4_residual_function_handle: 0,
            q8_grouped_projection_function_handle: 0,
            full_attention_append_kv_rows4_host_parity_function_handle: 0,
            full_attention_source_order_rows4_host_parity_function_handle: 0,
            full_attention_append_kv_rows4_device_function_handle: 0,
            full_attention_segmented_rows4_function_handle: 0,
        };
        let mut call = Q4PromptBlockPrefillCallV1 {
            abi_version: Q4_PROMPT_BLOCK_PREFILL_ABI_V1,
            struct_size: size_of::<Q4PromptBlockPrefillCallV1>() as u32,
            base_call,
            block_ordinal: 63,
            expected_block_kind: 2,
            expected_cache_rows: 0,
            token_plan_fingerprint_sha256: [7; 32],
            reserved: [0; 4],
        };
        assert!(call.is_well_formed());
        call.block_ordinal = Q4_TOKEN_BODY_BLOCK_COUNT as u32;
        assert!(!call.is_well_formed());
        call.block_ordinal = 63;
        call.expected_block_kind = 0;
        assert!(!call.is_well_formed());
        call.expected_block_kind = 2;
        call.token_plan_fingerprint_sha256 = [0; 32];
        assert!(!call.is_well_formed());
    }

    #[test]
    fn large_batch_workspace_release_call_valid() {
        let call = Q4PromptLargeBatchWorkspaceReleaseCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptLargeBatchWorkspaceReleaseCallV1>() as u32,
            stream_address: 0xdeadbeef,
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
    }

    #[test]
    fn large_batch_workspace_release_call_rejects_zero_stream() {
        let mut call = Q4PromptLargeBatchWorkspaceReleaseCallV1 {
            abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4PromptLargeBatchWorkspaceReleaseCallV1>() as u32,
            stream_address: 0,
            reserved: [0; 6],
        };
        assert!(!call.is_well_formed());
        call.stream_address = 1;
        call.reserved[0] = 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn large_batch_workspace_release_result_valid() {
        let mut result = Q4PromptLargeBatchWorkspaceReleaseResultV1::empty();
        result.released_stream_address = 0x12345678;
        result.workspace_removed = 1;
        assert!(result.is_well_formed());
    }

    #[test]
    fn large_batch_workspace_release_result_rejects_invalid() {
        let mut result = Q4PromptLargeBatchWorkspaceReleaseResultV1::empty();
        assert!(
            !result.is_well_formed(),
            "zero released_stream_address must be rejected"
        );
        result.released_stream_address = 0x12345678;
        result.workspace_removed = 2;
        assert!(!result.is_well_formed());
        result.workspace_removed = 1;
        result.reserved_u32 = 1;
        assert!(!result.is_well_formed());
        result.reserved_u32 = 0;
        result.reserved[3] = 1;
        assert!(!result.is_well_formed());
    }
}
