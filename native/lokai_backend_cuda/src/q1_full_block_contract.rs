//! Stable private ABI for one exact Bonsai Q1 PB1 full-attention block.
//!
//! The component borrows an already-qualified full-attention KV state. Device
//! addresses are process-local and valid only for the admitted CUDA context,
//! stream, and source-plan lifetime. They must never be serialized.

use std::mem::size_of;

pub const Q1_FULL_BLOCK_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_FULL_BLOCK_COMPONENT_CAP_PB1_EXACT_BORROWED_STATE: u64 = 1 << 0;
pub const Q1_FULL_BLOCK_COMPONENT_STATUS_OK: i32 = 0;
pub const Q1_FULL_BLOCK_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_FULL_BLOCK_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;

pub const Q1_FULL_BLOCK_HIDDEN_SIZE: u64 = 5_120;
pub const Q1_FULL_BLOCK_QUERY_SIZE: u64 = 12_288;
pub const Q1_FULL_BLOCK_KV_SIZE: u64 = 1_024;
pub const Q1_FULL_BLOCK_ATTENTION_OUTPUT_SIZE: u64 = 6_144;
pub const Q1_FULL_BLOCK_INTERMEDIATE_SIZE: u64 = 17_408;
pub const Q1_FULL_BLOCK_HEADS: u64 = 24;
pub const Q1_FULL_BLOCK_KV_HEADS: u64 = 4;
pub const Q1_FULL_BLOCK_HEAD_DIM: u64 = 256;
pub const Q1_FULL_BLOCK_ROPE_DIM: u64 = 64;
pub const Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS: u64 = 8_192;
/// Private tiled-prompt and source-split decode capacity. This does not
/// change the limit for the single-CTA kernels or the release contract.
pub const Q1_FULL_BLOCK_MAX_F32_TILED_ROWS: u64 = 65_536;
pub const Q1_FULL_BLOCK_MAX_TILED_ROWS: u64 = 262_144;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1FullBlockExecuteCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub attention_payload_device_addresses: [u64; 3],
    pub attention_output_payload_device_address: u64,
    pub ffn_payload_device_addresses: [u64; 3],
    pub attention_input_device_address: u64,
    pub attention_core_output_device_address: u64,
    pub residual_device_address: u64,
    pub post_attention_norm_device_address: u64,
    pub mixer_after_device_address: u64,
    pub ffn_input_device_address: u64,
    pub gate_output_device_address: u64,
    pub up_output_device_address: u64,
    pub output_device_address: u64,
    pub q_norm_device_address: u64,
    pub k_norm_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub cache_rows_before: u64,
    pub cache_capacity_rows: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub stream_address: u64,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub tail_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Q1FullBlockExecuteCallV1 {
    // Zero retains the V1 float ABI. The page layout has BF16 input and
    // recent rows, but must never be handed to a flat BF16 implementation.
    pub fn is_primary_bf16(&self) -> bool {
        matches!(self.reserved_u32, 2 | 3)
    }

    pub fn has_q8_history(&self) -> bool {
        self.reserved_u32 == 3
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_FULL_BLOCK_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_ordinal < 64
            && match self.reserved_u32 {
                0 => true,
                2 => self.cache_capacity_rows > Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS,
                3 => self.cache_capacity_rows >= 65_536,
                _ => false,
            }
            && self
                .attention_payload_device_addresses
                .iter()
                .all(|address| *address != 0)
            && self.attention_output_payload_device_address != 0
            && self
                .ffn_payload_device_addresses
                .iter()
                .all(|address| *address != 0)
            && [
                self.attention_input_device_address,
                self.attention_core_output_device_address,
                self.residual_device_address,
                self.post_attention_norm_device_address,
                self.mixer_after_device_address,
                self.ffn_input_device_address,
                self.gate_output_device_address,
                self.up_output_device_address,
                self.output_device_address,
                self.q_norm_device_address,
                self.k_norm_device_address,
                self.k_cache_device_address,
                self.v_cache_device_address,
                self.stream_address,
            ]
            .iter()
            .all(|address| *address != 0)
            && self.cache_rows_before < self.cache_capacity_rows
            && self.cache_capacity_rows <= if self.is_primary_bf16() { Q1_FULL_BLOCK_MAX_TILED_ROWS } else { Q1_FULL_BLOCK_MAX_F32_TILED_ROWS }
            && self.rope_theta.is_finite()
            && self.rope_theta > 0.0
            && self.eps.to_bits() == 1.0e-6f32.to_bits()
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.tail_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1FullBlockComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub projection_count: u64,
    pub kernel_launch_count: u64,
    pub reserved: [u64; 8],
}

impl Q1FullBlockComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q1_FULL_BLOCK_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_FULL_BLOCK_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation,
            cache_rows_after: 0,
            elapsed_us: 0,
            projection_count: 7,
            kernel_launch_count: 9,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        self.abi_version == Q1_FULL_BLOCK_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == operation
            && self.projection_count == 7
            && self.kernel_launch_count == 9
            && self.reserved == [0; 8]
    }
}

pub type Q1FullBlockExecuteV1 = unsafe extern "C" fn(
    call: *const Q1FullBlockExecuteCallV1,
    result: *mut Q1FullBlockComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1FullBlockComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q1FullBlockExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q1FullBlockComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_FULL_BLOCK_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_FULL_BLOCK_COMPONENT_CAP_PB1_EXACT_BORROWED_STATE
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1FullBlockComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1FullBlockComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_call() -> Q1FullBlockExecuteCallV1 {
        Q1FullBlockExecuteCallV1 {
            abi_version: Q1_FULL_BLOCK_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1FullBlockExecuteCallV1>() as u32,
            block_ordinal: 3,
            reserved_u32: 0,
            attention_payload_device_addresses: [1, 2, 3],
            attention_output_payload_device_address: 4,
            ffn_payload_device_addresses: [5, 6, 7],
            attention_input_device_address: 8,
            attention_core_output_device_address: 9,
            residual_device_address: 10,
            post_attention_norm_device_address: 11,
            mixer_after_device_address: 12,
            ffn_input_device_address: 13,
            gate_output_device_address: 14,
            up_output_device_address: 15,
            output_device_address: 16,
            q_norm_device_address: 17,
            k_norm_device_address: 18,
            k_cache_device_address: 19,
            v_cache_device_address: 20,
            cache_rows_before: 31,
            cache_capacity_rows: 256,
            rope_theta: 10_000.0,
            eps: 1.0e-6,
            stream_address: 21,
            role_plan_fingerprint_sha256: [22; 32],
            tail_plan_fingerprint_sha256: [23; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn execute_contract_binds_borrowed_state_and_every_block_stage() {
        let mut call = valid_call();
        assert!(call.is_well_formed());
        call.k_cache_device_address = 0;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.cache_rows_before = call.cache_capacity_rows;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.reserved_u32 = 2;
        call.cache_capacity_rows = Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS;
        call.cache_rows_before = 1;
        assert!(!call.is_well_formed());
        call.cache_capacity_rows = Q1_FULL_BLOCK_MAX_TILED_ROWS;
        assert!(call.is_well_formed());
        call.reserved_u32 = 1;
        assert!(!call.is_well_formed());
        call.reserved_u32 = 0;
        assert!(!call.is_well_formed());
        call.cache_capacity_rows = Q1_FULL_BLOCK_MAX_F32_TILED_ROWS;
        call.cache_rows_before = Q1_FULL_BLOCK_MAX_QUALIFIED_ROWS;
        assert!(call.is_well_formed());
        call.reserved_u32 = 2;
        call.cache_capacity_rows = Q1_FULL_BLOCK_MAX_TILED_ROWS;
        assert!(call.is_well_formed());
        call.cache_rows_before = Q1_FULL_BLOCK_MAX_TILED_ROWS - 1;
        assert!(call.is_well_formed());
        call.cache_capacity_rows += 1;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.eps = 1.0e-5;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn result_contract_is_fixed_and_compact() {
        let result = Q1FullBlockComponentResultV1::empty(1);
        assert!(result.is_well_formed(1));
        assert_eq!(result.projection_count, 7);
        assert_eq!(result.kernel_launch_count, 9);
    }
}
