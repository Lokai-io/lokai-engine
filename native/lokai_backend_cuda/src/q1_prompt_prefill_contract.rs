//! Process-local contract for publishing an exact packed-Q1 prompt matrix.
//!
//! Token IDs remain host-owned immutable input for the duration of the call.
//! The CUDA backend publishes every embedding row on the session stream under
//! one native lifecycle; no Python loop or per-row synchronization is allowed.

use crate::q1_q8_ffn_contract::Q1_Q8_FFN_HIDDEN_SIZE;
use std::mem::size_of;

pub const Q1_PROMPT_PREFILL_ABI_V1: u32 = 1;
// Storage for the normal Q8 path and the reference geometry for BF16 plans.
// The upper bound below is for an individual matrix, not a context limit.
pub const Q1_PROMPT_PREFILL_BASE_ROWS: usize = 1_024;
pub const Q1_PROMPT_PREFILL_MAX_ROWS: usize = 4 * Q1_PROMPT_PREFILL_BASE_ROWS;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1PromptPrefillCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub embedding_payload_device_address: u64,
    pub token_ids_host_address: u64,
    pub output_hidden_rows_device_address: u64,
    pub stream_address: u64,
    pub row_count: u64,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub embedding_identity_sha256: [u8; 32],
    pub reserved: [u64; 4],
}

impl Q1PromptPrefillCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_PROMPT_PREFILL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.embedding_payload_device_address != 0
            && self.token_ids_host_address != 0
            && self.output_hidden_rows_device_address != 0
            && self.stream_address != 0
            && self.row_count > 0
            && self.row_count <= Q1_PROMPT_PREFILL_MAX_ROWS as u64
            && self.vocab_size > 0
            && self.hidden_size == Q1_Q8_FFN_HIDDEN_SIZE as u64
            && self.embedding_identity_sha256 != [0; 32]
            && self.reserved == [0; 4]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q1PromptPrefillReceipt {
    pub rows_published: u64,
    pub kernel_launch_count: u64,
    pub host_sync_count: u64,
    pub elapsed_us: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_call() -> Q1PromptPrefillCallV1 {
        Q1PromptPrefillCallV1 {
            abi_version: Q1_PROMPT_PREFILL_ABI_V1,
            struct_size: size_of::<Q1PromptPrefillCallV1>() as u32,
            embedding_payload_device_address: 1,
            token_ids_host_address: 2,
            output_hidden_rows_device_address: 3,
            stream_address: 4,
            row_count: 29,
            vocab_size: 248_320,
            hidden_size: 5_120,
            embedding_identity_sha256: [5; 32],
            reserved: [0; 4],
        }
    }

    #[test]
    fn prompt_prefill_binds_rows_source_and_stream() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn prompt_prefill_rejects_empty_and_unbounded_work() {
        let mut call = valid_call();
        call.row_count = 0;
        assert!(!call.is_well_formed());
        call.row_count = Q1_PROMPT_PREFILL_MAX_ROWS as u64 + 1;
        assert!(!call.is_well_formed());
    }
}
