//! Stable ABI for standard-Qwen3 BF16 embedding and full-vocabulary selection.

use std::mem::size_of;

pub const QWEN3_BF16_TERMINAL_ABI_V1: u32 = 1;
pub const QWEN3_BF16_TERMINAL_CAP_RESIDENT_TIED_HEAD: u64 = 1 << 0;
pub const QWEN3_BF16_TERMINAL_STATUS_OK: i32 = 0;
pub const QWEN3_BF16_TERMINAL_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN3_BF16_TERMINAL_STATUS_NOT_APPLICABLE: i32 = -2;
pub const QWEN3_BF16_TERMINAL_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Qwen3Bf16TerminalSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Bf16TerminalSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub cuda_architecture: u32,
    pub reserved_u32: u32,
    pub stream_address: u64,
    pub hidden_size: u64,
    pub vocabulary_size: u64,
    pub topk_segment_columns: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen3Bf16TerminalSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN3_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.cuda_architecture >= 50
            && self.reserved_u32 == 0
            && self.stream_address != 0
            && self.hidden_size > 0
            && self.vocabulary_size > 0
            && self.topk_segment_columns >= 256
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Bf16TerminalEmbeddingCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub token_id: u64,
    pub embedding_bf16_device_address: u64,
    pub hidden_f32_device_address: u64,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen3Bf16TerminalEmbeddingCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN3_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.embedding_bf16_device_address != 0
            && self.hidden_f32_device_address != 0
            && self.stream_address != 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Bf16TerminalOutputCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub top_k: u32,
    pub reserved_u32: u32,
    pub hidden_f32_device_address: u64,
    pub final_norm_bf16_device_address: u64,
    pub normalized_hidden_bf16_device_address: u64,
    pub output_head_bf16_device_address: u64,
    pub logits_f32_device_address: u64,
    pub stage_values_device_addresses: [u64; 2],
    pub stage_indices_device_addresses: [u64; 2],
    pub stage_capacity_values: u64,
    pub nonfinite_count_device_address: u64,
    pub stream_address: u64,
    pub epsilon: f32,
    pub reserved_f32: f32,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen3Bf16TerminalOutputCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN3_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.top_k > 0
            && self.top_k <= 256
            && self.reserved_u32 == 0
            && [
                self.hidden_f32_device_address,
                self.final_norm_bf16_device_address,
                self.normalized_hidden_bf16_device_address,
                self.output_head_bf16_device_address,
                self.logits_f32_device_address,
                self.stage_values_device_addresses[0],
                self.stage_values_device_addresses[1],
                self.stage_indices_device_addresses[0],
                self.stage_indices_device_addresses[1],
                self.nonfinite_count_device_address,
                self.stream_address,
            ]
            .iter()
            .all(|address| *address != 0)
            && self.stage_values_device_addresses[0] != self.stage_values_device_addresses[1]
            && self.stage_indices_device_addresses[0] != self.stage_indices_device_addresses[1]
            && self.stage_capacity_values > 0
            && self.epsilon.is_finite()
            && self.epsilon > 0.0
            && self.reserved_f32.to_bits() == 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Bf16TerminalResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub topk_stage_count: u32,
    pub completion_deferred_to_caller: u32,
    pub final_values_device_address: u64,
    pub final_indices_device_address: u64,
    pub execution_ordinal: u64,
    pub submission_elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen3Bf16TerminalResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN3_BF16_TERMINAL_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN3_BF16_TERMINAL_STATUS_EXECUTION_FAILED,
            launch_count: 0,
            topk_stage_count: 0,
            completion_deferred_to_caller: 0,
            final_values_device_address: 0,
            final_indices_device_address: 0,
            execution_ordinal: 0,
            submission_elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_success(&self) -> bool {
        self.abi_version == QWEN3_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.status == QWEN3_BF16_TERMINAL_STATUS_OK
            && self.launch_count > 0
            && self.completion_deferred_to_caller == 1
            && self.execution_ordinal > 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

pub type Qwen3Bf16TerminalCreateSessionV1 = unsafe extern "C" fn(
    *const Qwen3Bf16TerminalSessionOpenV1,
    *mut Qwen3Bf16TerminalSessionHandleV1,
) -> i32;
pub type Qwen3Bf16TerminalPublishEmbeddingV1 = unsafe extern "C" fn(
    Qwen3Bf16TerminalSessionHandleV1,
    *const Qwen3Bf16TerminalEmbeddingCallV1,
    *mut Qwen3Bf16TerminalResultV1,
) -> i32;
pub type Qwen3Bf16TerminalSelectTokenV1 = unsafe extern "C" fn(
    Qwen3Bf16TerminalSessionHandleV1,
    *const Qwen3Bf16TerminalOutputCallV1,
    *mut Qwen3Bf16TerminalResultV1,
) -> i32;
pub type Qwen3Bf16TerminalDestroySessionV1 = unsafe extern "C" fn(Qwen3Bf16TerminalSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen3Bf16TerminalComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen3Bf16TerminalCreateSessionV1>,
    pub publish_embedding: Option<Qwen3Bf16TerminalPublishEmbeddingV1>,
    pub select_token: Option<Qwen3Bf16TerminalSelectTokenV1>,
    pub destroy_session: Option<Qwen3Bf16TerminalDestroySessionV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Qwen3Bf16TerminalComponentV1 {}

impl Qwen3Bf16TerminalComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN3_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags & QWEN3_BF16_TERMINAL_CAP_RESIDENT_TIED_HEAD != 0
            && self.create_session.is_some()
            && self.publish_embedding.is_some()
            && self.select_token.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_contract_rejects_empty_geometry_and_identity() {
        let mut open = Qwen3Bf16TerminalSessionOpenV1 {
            abi_version: QWEN3_BF16_TERMINAL_ABI_V1,
            struct_size: size_of::<Qwen3Bf16TerminalSessionOpenV1>() as u32,
            cuda_architecture: 86,
            reserved_u32: 0,
            stream_address: 1,
            hidden_size: 2_560,
            vocabulary_size: 151_936,
            topk_segment_columns: 1_024,
            execution_contract_sha256: [1; 32],
            reserved: [0; 8],
        };
        assert!(open.is_well_formed());
        open.hidden_size = 0;
        assert!(!open.is_well_formed());
    }
}
