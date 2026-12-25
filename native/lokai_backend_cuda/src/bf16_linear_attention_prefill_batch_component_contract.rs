//! Stable private ABI for the Qwen3.6 BF16 sequence-aware prefill core.
//!
//! All addresses are process-local CUDA addresses. The caller retains tensor,
//! row packing, cache, and completion authority. The component owns exactly
//! one convolution/normalization launch and one recurrent launch across the
//! admitted independent sequence set.

use std::mem::size_of;

pub const BF16_LINEAR_ATTENTION_PREFILL_BATCH_ABI_V1: u32 = 1;
pub const BF16_LINEAR_ATTENTION_PREFILL_BATCH_CAP_EXACT_SEQUENCE_ROWS: u64 = 1 << 0;
pub const BF16_LINEAR_ATTENTION_PREFILL_BATCH_STATUS_OK: i32 = 0;
pub const BF16_LINEAR_ATTENTION_PREFILL_BATCH_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const BF16_LINEAR_ATTENTION_PREFILL_BATCH_STATUS_NOT_APPLICABLE: i32 = -2;
pub const BF16_LINEAR_ATTENTION_PREFILL_BATCH_STATUS_EXECUTION_FAILED: i32 = -3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bf16LinearAttentionPrefillBatchCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub sequences: u32,
    pub total_rows: u64,
    pub qkv_input_device_address: u64,
    pub qkv_output_device_address: u64,
    pub z_device_address: u64,
    pub alpha_device_address: u64,
    pub beta_device_address: u64,
    pub row_offsets_device_address: u64,
    pub row_lengths_device_address: u64,
    pub conv_tail_device_address: u64,
    pub recurrent_state_device_address: u64,
    pub conv_device_address: u64,
    pub a_state_device_address: u64,
    pub dt_bias_device_address: u64,
    pub linear_norm_device_address: u64,
    pub output_device_address: u64,
    pub qkv_dim: u64,
    pub num_k_heads: u64,
    pub num_v_heads: u64,
    pub head_k_dim: u64,
    pub head_v_dim: u64,
    pub conv_kernel: u64,
    pub tail_rows: u64,
    pub direct_ssm_a: u32,
    pub kv_head_modulo_mapping: u32,
    pub recurrent_numeric_policy: u32,
    pub conv_silu_numeric_policy: u32,
    pub epsilon: f32,
    pub reserved_f32: f32,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Bf16LinearAttentionPrefillBatchCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let key_dim = self.num_k_heads.checked_mul(self.head_k_dim);
        let value_dim = self.num_v_heads.checked_mul(self.head_v_dim);
        let expected_qkv = key_dim
            .and_then(|value| value.checked_mul(2))
            .and_then(|value| value_dim.and_then(|tail| value.checked_add(tail)));
        self.abi_version == BF16_LINEAR_ATTENTION_PREFILL_BATCH_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_ordinal < 64
            && (1..=65_535).contains(&self.sequences)
            && (self.sequences as u64..=1_048_576).contains(&self.total_rows)
            && [
                self.qkv_input_device_address,
                self.qkv_output_device_address,
                self.z_device_address,
                self.alpha_device_address,
                self.beta_device_address,
                self.row_offsets_device_address,
                self.row_lengths_device_address,
                self.conv_tail_device_address,
                self.recurrent_state_device_address,
                self.conv_device_address,
                self.a_state_device_address,
                self.dt_bias_device_address,
                self.linear_norm_device_address,
                self.output_device_address,
            ]
            .iter()
            .all(|address| *address != 0)
            && expected_qkv == Some(self.qkv_dim)
            && self.num_k_heads > 0
            && self.num_v_heads > 0
            && self.num_v_heads % self.num_k_heads == 0
            && (1..=1024).contains(&self.head_k_dim)
            && (1..=1024).contains(&self.head_v_dim)
            && self.conv_kernel > 0
            && self.tail_rows == self.conv_kernel.saturating_sub(1)
            && self.direct_ssm_a == 0
            && self.kv_head_modulo_mapping <= 1
            && self.recurrent_numeric_policy <= 15
            && self.conv_silu_numeric_policy <= 1
            && self.epsilon.is_finite()
            && self.epsilon > 0.0
            && self.reserved_f32 == 0.0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bf16LinearAttentionPrefillBatchResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub block_ordinal: u32,
    pub sequences: u32,
    pub completion_deferred_to_caller: u32,
    pub reserved_u32: u32,
    pub total_rows: u64,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub recurrent_numeric_policy: u32,
    pub conv_silu_numeric_policy: u32,
    pub kv_head_modulo_mapping: u32,
    pub reserved_policy: u32,
    pub reserved: [u64; 8],
}

impl Bf16LinearAttentionPrefillBatchResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: BF16_LINEAR_ATTENTION_PREFILL_BATCH_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: BF16_LINEAR_ATTENTION_PREFILL_BATCH_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            block_ordinal: 0,
            sequences: 0,
            completion_deferred_to_caller: 0,
            reserved_u32: 0,
            total_rows: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            recurrent_numeric_policy: 0,
            conv_silu_numeric_policy: 0,
            kv_head_modulo_mapping: 0,
            reserved_policy: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_LINEAR_ATTENTION_PREFILL_BATCH_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.launch_count <= 2
            && self.completion_deferred_to_caller <= 1
            && self.reserved_u32 == 0
            && self.recurrent_numeric_policy <= 15
            && self.conv_silu_numeric_policy <= 1
            && self.kv_head_modulo_mapping <= 1
            && self.reserved_policy == 0
            && self.reserved == [0; 8]
    }
}

pub type Bf16LinearAttentionPrefillBatchExecuteFnV1 = unsafe extern "C" fn(
    call: *const Bf16LinearAttentionPrefillBatchCallV1,
    result: *mut Bf16LinearAttentionPrefillBatchResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bf16LinearAttentionPrefillBatchComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Bf16LinearAttentionPrefillBatchExecuteFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Bf16LinearAttentionPrefillBatchComponentV1 {}

impl Bf16LinearAttentionPrefillBatchComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_LINEAR_ATTENTION_PREFILL_BATCH_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == BF16_LINEAR_ATTENTION_PREFILL_BATCH_CAP_EXACT_SEQUENCE_ROWS
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Bf16LinearAttentionPrefillBatchComponentEntrypointV1 =
    unsafe extern "C" fn(
        host_abi_version: u32,
    ) -> *const Bf16LinearAttentionPrefillBatchComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_call() -> Bf16LinearAttentionPrefillBatchCallV1 {
        Bf16LinearAttentionPrefillBatchCallV1 {
            abi_version: BF16_LINEAR_ATTENTION_PREFILL_BATCH_ABI_V1,
            struct_size: size_of::<Bf16LinearAttentionPrefillBatchCallV1>() as u32,
            block_ordinal: 1,
            sequences: 64,
            total_rows: 768,
            qkv_input_device_address: 1,
            qkv_output_device_address: 2,
            z_device_address: 3,
            alpha_device_address: 4,
            beta_device_address: 5,
            row_offsets_device_address: 6,
            row_lengths_device_address: 7,
            conv_tail_device_address: 8,
            recurrent_state_device_address: 9,
            conv_device_address: 10,
            a_state_device_address: 11,
            dt_bias_device_address: 12,
            linear_norm_device_address: 13,
            output_device_address: 14,
            qkv_dim: 10_240,
            num_k_heads: 16,
            num_v_heads: 48,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel: 4,
            tail_rows: 3,
            direct_ssm_a: 0,
            kv_head_modulo_mapping: 0,
            recurrent_numeric_policy: 1,
            conv_silu_numeric_policy: 1,
            epsilon: 1.0e-6,
            reserved_f32: 0.0,
            stream_address: 0,
            execution_contract_sha256: [36; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn exact_sequence_batch_is_admitted() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn empty_or_unbounded_sequence_sets_are_rejected() {
        let mut call = valid_call();
        call.sequences = 0;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.sequences = 65_536;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.total_rows = 63;
        assert!(!call.is_well_formed());
    }
}
