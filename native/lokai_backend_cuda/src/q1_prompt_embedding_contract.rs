//! Stable private ABI for publishing one exact packed Q1 embedding row.
//!
//! The token ID is a scalar launch argument. No host token staging allocation
//! or host/device synchronization is required before the model body consumes
//! the resulting hidden row on the same CUDA stream.

use crate::q1_q8_ffn_contract::Q1_Q8_FFN_HIDDEN_SIZE;
use std::mem::size_of;

pub const Q1_PROMPT_EMBEDDING_ABI_V1: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1PromptEmbeddingCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub embedding_payload_device_address: u64,
    pub output_hidden_device_address: u64,
    pub stream_address: u64,
    pub token_id: u64,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub embedding_identity_sha256: [u8; 32],
    pub reserved: [u64; 4],
}

impl Q1PromptEmbeddingCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_PROMPT_EMBEDDING_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.embedding_payload_device_address != 0
            && self.output_hidden_device_address != 0
            && self.stream_address != 0
            && self.token_id < self.vocab_size
            && self.hidden_size == Q1_Q8_FFN_HIDDEN_SIZE as u64
            && self.embedding_identity_sha256 != [0; 32]
            && self.reserved == [0; 4]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_embedding_binds_exact_source_and_token_geometry() {
        let mut call = Q1PromptEmbeddingCallV1 {
            abi_version: Q1_PROMPT_EMBEDDING_ABI_V1,
            struct_size: size_of::<Q1PromptEmbeddingCallV1>() as u32,
            embedding_payload_device_address: 1,
            output_hidden_device_address: 2,
            stream_address: 3,
            token_id: 314,
            vocab_size: 248_320,
            hidden_size: 5_120,
            embedding_identity_sha256: [4; 32],
            reserved: [0; 4],
        };
        assert!(call.is_well_formed());
        call.token_id = call.vocab_size;
        assert!(!call.is_well_formed());
    }
}
