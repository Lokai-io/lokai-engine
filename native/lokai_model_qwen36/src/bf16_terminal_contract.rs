//! Stable private ABI for Qwen dense BF16 token publication and selection.

use std::mem::size_of;

pub const QWEN36_BF16_TERMINAL_ABI_V1: u32 = 1;
pub const QWEN36_BF16_TERMINAL_CAP_PB1_EXACT: u64 = 1 << 0;
pub const QWEN36_BF16_TERMINAL_STATUS_OK: i32 = 0;
pub const QWEN36_BF16_TERMINAL_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN36_BF16_TERMINAL_STATUS_NOT_APPLICABLE: i32 = -2;
pub const QWEN36_BF16_TERMINAL_STATUS_EXECUTION_FAILED: i32 = -3;
pub const QWEN36_BF16_TERMINAL_HIDDEN_SIZE: u64 = 5_120;
pub const QWEN36_BF16_TERMINAL_VOCAB_SIZE: u64 = 248_320;
pub const QWEN36_BF16_TERMINAL_TOPK_SEGMENT_COLUMNS: u64 = 1_024;

pub type Qwen36Bf16TerminalSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16TerminalSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub bf16_embedding_function_handle: u64,
    pub zero_u64_function_handle: u64,
    pub topk_function_handle: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16TerminalSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.stream_address != 0
            && self.bf16_embedding_function_handle != 0
            && self.zero_u64_function_handle != 0
            && self.topk_function_handle != 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16TerminalEmbeddingCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub token_id: u64,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub embedding_bf16_device_address: u64,
    pub hidden_f32_device_address: u64,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16TerminalEmbeddingCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.token_id < self.vocab_size
            && self.vocab_size == QWEN36_BF16_TERMINAL_VOCAB_SIZE
            && self.hidden_size == QWEN36_BF16_TERMINAL_HIDDEN_SIZE
            && self.embedding_bf16_device_address != 0
            && self.hidden_f32_device_address != 0
            && self.stream_address != 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16TerminalEmbeddingResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub reserved_u32: u32,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16TerminalEmbeddingResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN36_BF16_TERMINAL_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN36_BF16_TERMINAL_STATUS_EXECUTION_FAILED,
            launch_count: 0,
            completion_deferred_to_caller: 0,
            reserved_u32: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_success(&self) -> bool {
        self.abi_version == QWEN36_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.status == QWEN36_BF16_TERMINAL_STATUS_OK
            && self.launch_count == 1
            && self.completion_deferred_to_caller == 1
            && self.reserved_u32 == 0
            && self.execution_ordinal > 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16TerminalOutputCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub top_k: u32,
    pub reserved_u32: u32,
    pub hidden_size: u64,
    pub vocab_size: u64,
    pub stage_capacity_values: u64,
    pub hidden_f32_device_address: u64,
    pub final_norm_f32_device_address: u64,
    pub normalized_hidden_bf16_device_address: u64,
    pub output_head_bf16_device_address: u64,
    pub logits_f32_device_address: u64,
    pub stage_values_device_addresses: [u64; 2],
    pub stage_indices_device_addresses: [u64; 2],
    pub nonfinite_count_device_address: u64,
    pub rmsnorm_bf16_function_handle: u64,
    pub stream_address: u64,
    pub epsilon: f32,
    pub reserved_f32: f32,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16TerminalOutputCallV1 {
    pub fn required_stage_capacity_values(&self) -> Option<u64> {
        self.vocab_size
            .div_ceil(QWEN36_BF16_TERMINAL_TOPK_SEGMENT_COLUMNS)
            .checked_mul(u64::from(self.top_k))
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.top_k > 0
            && self.top_k <= 256
            && self.reserved_u32 == 0
            && self.hidden_size == QWEN36_BF16_TERMINAL_HIDDEN_SIZE
            && self.vocab_size == QWEN36_BF16_TERMINAL_VOCAB_SIZE
            && self
                .required_stage_capacity_values()
                .map(|required| self.stage_capacity_values >= required)
                .unwrap_or(false)
            && self.hidden_f32_device_address != 0
            && self.final_norm_f32_device_address != 0
            && self.normalized_hidden_bf16_device_address != 0
            && self.output_head_bf16_device_address != 0
            && self.logits_f32_device_address != 0
            && self
                .stage_values_device_addresses
                .iter()
                .all(|value| *value != 0)
            && self
                .stage_indices_device_addresses
                .iter()
                .all(|value| *value != 0)
            && self.stage_values_device_addresses[0] != self.stage_values_device_addresses[1]
            && self.stage_indices_device_addresses[0] != self.stage_indices_device_addresses[1]
            && self.nonfinite_count_device_address != 0
            && self.rmsnorm_bf16_function_handle != 0
            && self.stream_address != 0
            && self.epsilon.is_finite()
            && self.epsilon > 0.0
            && self.reserved_f32.to_bits() == 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16TerminalOutputResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub projection_launch_count: u32,
    pub pointwise_launch_count: u32,
    pub selector_launch_count: u32,
    pub topk_stage_count: u32,
    pub completion_deferred_to_caller: u32,
    pub final_values_device_address: u64,
    pub final_indices_device_address: u64,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16TerminalOutputResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN36_BF16_TERMINAL_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN36_BF16_TERMINAL_STATUS_EXECUTION_FAILED,
            projection_launch_count: 0,
            pointwise_launch_count: 0,
            selector_launch_count: 0,
            topk_stage_count: 0,
            completion_deferred_to_caller: 0,
            final_values_device_address: 0,
            final_indices_device_address: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_success(&self) -> bool {
        self.abi_version == QWEN36_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.status == QWEN36_BF16_TERMINAL_STATUS_OK
            && self.projection_launch_count == 1
            && self.pointwise_launch_count == 1
            && self.selector_launch_count == self.topk_stage_count.saturating_add(1)
            && self.topk_stage_count > 0
            && self.completion_deferred_to_caller == 1
            && self.final_values_device_address != 0
            && self.final_indices_device_address != 0
            && self.execution_ordinal > 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

pub type Qwen36Bf16TerminalCreateSessionV1 = unsafe extern "C" fn(
    *const Qwen36Bf16TerminalSessionOpenV1,
    *mut Qwen36Bf16TerminalSessionHandleV1,
) -> i32;
pub type Qwen36Bf16TerminalPublishEmbeddingV1 = unsafe extern "C" fn(
    Qwen36Bf16TerminalSessionHandleV1,
    *const Qwen36Bf16TerminalEmbeddingCallV1,
    *mut Qwen36Bf16TerminalEmbeddingResultV1,
) -> i32;
pub type Qwen36Bf16TerminalSelectTokenV1 = unsafe extern "C" fn(
    Qwen36Bf16TerminalSessionHandleV1,
    *const Qwen36Bf16TerminalOutputCallV1,
    *mut Qwen36Bf16TerminalOutputResultV1,
) -> i32;
pub type Qwen36Bf16TerminalDestroySessionV1 =
    unsafe extern "C" fn(Qwen36Bf16TerminalSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen36Bf16TerminalComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen36Bf16TerminalCreateSessionV1>,
    pub publish_embedding: Option<Qwen36Bf16TerminalPublishEmbeddingV1>,
    pub select_token: Option<Qwen36Bf16TerminalSelectTokenV1>,
    pub destroy_session: Option<Qwen36Bf16TerminalDestroySessionV1>,
    pub reserved: [u64; 8],
}

pub type Qwen36Bf16TerminalComponentEntrypointV1 =
    unsafe extern "C" fn(u32) -> *const Qwen36Bf16TerminalComponentV1;

unsafe impl Sync for Qwen36Bf16TerminalComponentV1 {}

impl Qwen36Bf16TerminalComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_TERMINAL_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags & QWEN36_BF16_TERMINAL_CAP_PB1_EXACT != 0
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
    fn output_contract_requires_exact_geometry_and_scratch_capacity() {
        let mut call = Qwen36Bf16TerminalOutputCallV1 {
            abi_version: QWEN36_BF16_TERMINAL_ABI_V1,
            struct_size: size_of::<Qwen36Bf16TerminalOutputCallV1>() as u32,
            top_k: 8,
            reserved_u32: 0,
            hidden_size: QWEN36_BF16_TERMINAL_HIDDEN_SIZE,
            vocab_size: QWEN36_BF16_TERMINAL_VOCAB_SIZE,
            stage_capacity_values: 248_320u64.div_ceil(1_024) * 8,
            hidden_f32_device_address: 1,
            final_norm_f32_device_address: 2,
            normalized_hidden_bf16_device_address: 3,
            output_head_bf16_device_address: 4,
            logits_f32_device_address: 5,
            stage_values_device_addresses: [6, 7],
            stage_indices_device_addresses: [8, 9],
            nonfinite_count_device_address: 10,
            rmsnorm_bf16_function_handle: 11,
            stream_address: 12,
            epsilon: 1.0e-6,
            reserved_f32: 0.0,
            execution_contract_sha256: [13; 32],
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.stage_capacity_values -= 1;
        assert!(!call.is_well_formed());
    }
}
