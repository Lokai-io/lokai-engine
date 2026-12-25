//! Stable private ABI for one exact independent-sequence Q4 prompt batch.
//!
//! Token rows are flattened only for immutable-weight projection and FFN work.
//! Sequence offsets keep recurrent and KV state independently owned, preventing
//! one lineage from attending to or mutating another lineage.

use std::mem::size_of;

use crate::q4_prompt_body_contract::{
    Q4PromptBodyExecuteCallV1, Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT,
};

pub const Q4_PROMPT_BATCH_ABI_V1: u32 = 1;
pub const Q4_PROMPT_BATCH_STATUS_OK: i32 = 0;
pub const Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT: i32 =
    Q4_PROMPT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT;
pub const Q4_PROMPT_BATCH_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_PROMPT_BATCH_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q4_PROMPT_BATCH_MIN_SEQUENCES: u64 = 2;
pub const Q4_PROMPT_BATCH_MAX_SEQUENCES: u64 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PromptBatchExecuteCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub base_call: Q4PromptBodyExecuteCallV1,
    pub sequence_calls_address: u64,
    pub sequence_offsets_address: u64,
    pub sequence_count: u64,
    pub batch_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 6],
}

impl Q4PromptBatchExecuteCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_PROMPT_BATCH_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.base_call.is_well_formed()
            && self.sequence_calls_address != 0
            && self.sequence_offsets_address != 0
            && (Q4_PROMPT_BATCH_MIN_SEQUENCES..=Q4_PROMPT_BATCH_MAX_SEQUENCES)
                .contains(&self.sequence_count)
            && self.base_call.prompt_rows >= self.sequence_count
            && self.batch_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 6]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4PromptBatchSequenceResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub sequence_ordinal: u32,
    pub prompt_rows: u64,
    pub cache_rows_before: u64,
    pub cache_rows_after: u64,
    pub terminal_output_device_address: u64,
    pub reserved: [u64; 4],
}

impl Q4PromptBatchSequenceResultV1 {
    pub const fn empty(sequence_ordinal: u32) -> Self {
        Self {
            abi_version: Q4_PROMPT_BATCH_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT,
            sequence_ordinal,
            prompt_rows: 0,
            cache_rows_before: 0,
            cache_rows_after: 0,
            terminal_output_device_address: 0,
            reserved: [0; 4],
        }
    }

    pub fn is_well_formed(&self, expected_ordinal: usize) -> bool {
        self.abi_version == Q4_PROMPT_BATCH_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.sequence_ordinal as usize == expected_ordinal
            && self.prompt_rows > 0
            && self.cache_rows_after == self.cache_rows_before.saturating_add(self.prompt_rows)
            && self.terminal_output_device_address != 0
            && self.reserved == [0; 4]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4PromptBatchResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub sequences_executed: u64,
    pub total_prompt_rows: u64,
    pub blocks_executed: u64,
    pub linear_blocks_executed: u64,
    pub full_blocks_executed: u64,
    pub elapsed_us: u64,
    pub projection_launch_count: u64,
    pub attention_launch_count: u64,
    pub pointwise_launch_count: u64,
    pub kernel_launch_count: u64,
    pub host_submission_count: u64,
    pub completion_count: u64,
    pub component_entry_count: u64,
    pub shared_projection_rows: u64,
    pub reserved: [u64; 4],
}

impl Q4PromptBatchResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_PROMPT_BATCH_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_PROMPT_BATCH_STATUS_INVALID_ARGUMENT,
            operation: 1,
            sequences_executed: 0,
            total_prompt_rows: 0,
            blocks_executed: 0,
            linear_blocks_executed: 0,
            full_blocks_executed: 0,
            elapsed_us: 0,
            projection_launch_count: 0,
            attention_launch_count: 0,
            pointwise_launch_count: 0,
            kernel_launch_count: 0,
            host_submission_count: 0,
            completion_count: 1,
            component_entry_count: 1,
            shared_projection_rows: 0,
            reserved: [0; 4],
        }
    }

    pub fn is_well_formed(&self, expected_sequences: u64, expected_rows: u64) -> bool {
        self.abi_version == Q4_PROMPT_BATCH_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == 1
            && self.sequences_executed <= expected_sequences
            && self.total_prompt_rows <= expected_rows
            && self.kernel_launch_count
                == self
                    .projection_launch_count
                    .saturating_add(self.attention_launch_count)
                    .saturating_add(self.pointwise_launch_count)
            && self.host_submission_count == self.kernel_launch_count
            && self.completion_count == 1
            && self.component_entry_count == 1
            && self.shared_projection_rows <= self.total_prompt_rows
            && self.reserved == [0; 4]
    }
}

pub type Q4PromptBatchExecuteV1 = unsafe extern "C" fn(
    call: *const Q4PromptBatchExecuteCallV1,
    sequence_results: *mut Q4PromptBatchSequenceResultV1,
    result: *mut Q4PromptBatchResultV1,
) -> i32;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4_prompt_body_contract::Q4_PROMPT_BODY_COMPONENT_ABI_V1;

    fn call() -> Q4PromptBatchExecuteCallV1 {
        Q4PromptBatchExecuteCallV1 {
            abi_version: Q4_PROMPT_BATCH_ABI_V1,
            struct_size: size_of::<Q4PromptBatchExecuteCallV1>() as u32,
            base_call: Q4PromptBodyExecuteCallV1 {
                abi_version: Q4_PROMPT_BODY_COMPONENT_ABI_V1,
                struct_size: size_of::<Q4PromptBodyExecuteCallV1>() as u32,
                token_body_call_address: 1,
                prompt_rows: 16,
                block_buffers_address: 2,
                block_buffer_count: 64,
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
            },
            sequence_calls_address: 7,
            sequence_offsets_address: 8,
            sequence_count: 4,
            batch_fingerprint_sha256: [9; 32],
            reserved: [0; 6],
        }
    }

    #[test]
    fn batch_call_binds_multiple_sequences_and_flattened_rows() {
        let mut value = call();
        assert!(value.is_well_formed());
        value.sequence_count = 1;
        assert!(!value.is_well_formed());
        value.sequence_count = 4;
        value.base_call.prompt_rows = 3;
        assert!(!value.is_well_formed());
        value.base_call.prompt_rows = 16;
        value.batch_fingerprint_sha256 = [0; 32];
        assert!(!value.is_well_formed());
    }

    #[test]
    fn sequence_result_requires_exact_row_advance() {
        let mut value = Q4PromptBatchSequenceResultV1 {
            status: Q4_PROMPT_BATCH_STATUS_OK,
            prompt_rows: 4,
            cache_rows_before: 8,
            cache_rows_after: 12,
            terminal_output_device_address: 1,
            ..Q4PromptBatchSequenceResultV1::empty(0)
        };
        assert!(value.is_well_formed(0));
        value.cache_rows_after = 13;
        assert!(!value.is_well_formed(0));
    }
}
