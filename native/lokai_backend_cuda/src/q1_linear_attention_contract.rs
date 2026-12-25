//! Stable private ABI for the exact Bonsai Q1 PB1 linear-attention island.
//!
//! Calls carry process-local host and CUDA addresses. They are valid only
//! inside one admitted runtime process and must never be serialized.

use std::mem::size_of;

pub const Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_LINEAR_ATTENTION_COMPONENT_CAP_PB1_EXACT: u64 = 1 << 0;
pub const Q1_LINEAR_ATTENTION_COMPONENT_STATUS_OK: i32 = 0;
pub const Q1_LINEAR_ATTENTION_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_LINEAR_ATTENTION_COMPONENT_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q1_LINEAR_ATTENTION_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;

pub const Q1_LINEAR_HIDDEN_SIZE: u64 = 5_120;
pub const Q1_LINEAR_NUM_K_HEADS: u64 = 16;
pub const Q1_LINEAR_NUM_V_HEADS: u64 = 48;
pub const Q1_LINEAR_HEAD_K_DIM: u64 = 128;
pub const Q1_LINEAR_HEAD_V_DIM: u64 = 128;
pub const Q1_LINEAR_CONV_KERNEL: u64 = 4;
pub const Q1_LINEAR_QKV_DIM: u64 = 10_240;
pub const Q1_LINEAR_VALUE_DIM: u64 = 6_144;
pub const Q1_LINEAR_RECURRENT_VALUES: u64 = 786_432;
pub const Q1_LINEAR_PROJECTION_VALUES: u64 = 16_480;
pub const Q1_LINEAR_ATTENTION_SOURCE_HOST_CANONICAL: u32 = 0;
pub const Q1_LINEAR_ATTENTION_SOURCE_DEVICE_PREPARED: u32 = 1;
pub const Q1_LINEAR_ATTENTION_SOURCE_HOST_MLF_NATIVE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1LinearAttentionCreateCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub direct_ssm_a: u32,
    pub fast_silu: u32,
    pub source_memory: u32,
    pub cache_rows: u64,
    pub conv_tail_host_address: u64,
    pub conv_tail_values: u64,
    pub recurrent_host_address: u64,
    pub recurrent_values: u64,
    pub conv_host_address: u64,
    pub conv_values: u64,
    pub ssm_a_host_address: u64,
    pub ssm_a_values: u64,
    pub dt_bias_host_address: u64,
    pub dt_bias_values: u64,
    pub linear_norm_host_address: u64,
    pub linear_norm_values: u64,
    pub stream_address: u64,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Q1LinearAttentionCreateCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let tail_rows = self.cache_rows.min(Q1_LINEAR_CONV_KERNEL - 1);
        let expected_tail_values = match self.source_memory {
            Q1_LINEAR_ATTENTION_SOURCE_HOST_CANONICAL
            | Q1_LINEAR_ATTENTION_SOURCE_HOST_MLF_NATIVE => tail_rows * Q1_LINEAR_QKV_DIM,
            Q1_LINEAR_ATTENTION_SOURCE_DEVICE_PREPARED => {
                (Q1_LINEAR_CONV_KERNEL - 1) * Q1_LINEAR_QKV_DIM
            }
            _ => return false,
        };
        self.abi_version == Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_ordinal < 64
            && self.direct_ssm_a == 0
            && self.fast_silu == 0
            && self.conv_tail_values == expected_tail_values
            && ((self.conv_tail_values == 0 && self.conv_tail_host_address == 0)
                || (self.conv_tail_values > 0 && self.conv_tail_host_address != 0))
            && self.recurrent_host_address != 0
            && self.recurrent_values == Q1_LINEAR_RECURRENT_VALUES
            && self.conv_host_address != 0
            && self.conv_values == Q1_LINEAR_CONV_KERNEL * Q1_LINEAR_QKV_DIM
            && self.ssm_a_host_address != 0
            && self.ssm_a_values == Q1_LINEAR_NUM_V_HEADS
            && self.dt_bias_host_address != 0
            && self.dt_bias_values == Q1_LINEAR_NUM_V_HEADS
            && self.linear_norm_host_address != 0
            && self.linear_norm_values == Q1_LINEAR_HEAD_V_DIM
            && self.stream_address != 0
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1LinearAttentionExecuteCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub state_handle: u64,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub payload_device_addresses: [u64; 4],
    pub input_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Q1LinearAttentionExecuteCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.state_handle != 0
            && self.block_ordinal < 64
            && self.reserved_u32 == 0
            && self
                .payload_device_addresses
                .iter()
                .all(|address| *address != 0)
            && self.input_device_address != 0
            && self.output_device_address != 0
            && self.stream_address != 0
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1LinearAttentionDestroyCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub state_handle: u64,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub role_plan_fingerprint_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Q1LinearAttentionDestroyCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.state_handle != 0
            && self.block_ordinal < 64
            && self.reserved_u32 == 0
            && self.role_plan_fingerprint_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1LinearAttentionComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub state_handle: u64,
    pub state_bytes: u64,
    pub cache_rows: u64,
    pub elapsed_us: u64,
    pub reserved: [u64; 8],
}

impl Q1LinearAttentionComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_LINEAR_ATTENTION_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation,
            state_handle: 0,
            state_bytes: 0,
            cache_rows: 0,
            elapsed_us: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self, operation: u32) -> bool {
        self.abi_version == Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == operation
            && self.reserved == [0; 8]
    }
}

pub type Q1LinearAttentionCreateStateV1 = unsafe extern "C" fn(
    call: *const Q1LinearAttentionCreateCallV1,
    result: *mut Q1LinearAttentionComponentResultV1,
) -> i32;
pub type Q1LinearAttentionExecuteV1 = unsafe extern "C" fn(
    call: *const Q1LinearAttentionExecuteCallV1,
    result: *mut Q1LinearAttentionComponentResultV1,
) -> i32;
pub type Q1LinearAttentionDestroyStateV1 = unsafe extern "C" fn(
    call: *const Q1LinearAttentionDestroyCallV1,
    result: *mut Q1LinearAttentionComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1LinearAttentionComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_state: Option<Q1LinearAttentionCreateStateV1>,
    pub execute: Option<Q1LinearAttentionExecuteV1>,
    pub destroy_state: Option<Q1LinearAttentionDestroyStateV1>,
    pub reserved: [u64; 8],
}

impl Q1LinearAttentionComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_LINEAR_ATTENTION_COMPONENT_CAP_PB1_EXACT
            && self.create_state.is_some()
            && self.execute.is_some()
            && self.destroy_state.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1LinearAttentionComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1LinearAttentionComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_create() -> Q1LinearAttentionCreateCallV1 {
        Q1LinearAttentionCreateCallV1 {
            abi_version: Q1_LINEAR_ATTENTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1LinearAttentionCreateCallV1>() as u32,
            block_ordinal: 0,
            direct_ssm_a: 0,
            fast_silu: 0,
            source_memory: Q1_LINEAR_ATTENTION_SOURCE_HOST_CANONICAL,
            cache_rows: 0,
            conv_tail_host_address: 0,
            conv_tail_values: 0,
            recurrent_host_address: 1,
            recurrent_values: Q1_LINEAR_RECURRENT_VALUES,
            conv_host_address: 2,
            conv_values: Q1_LINEAR_CONV_KERNEL * Q1_LINEAR_QKV_DIM,
            ssm_a_host_address: 3,
            ssm_a_values: Q1_LINEAR_NUM_V_HEADS,
            dt_bias_host_address: 4,
            dt_bias_values: Q1_LINEAR_NUM_V_HEADS,
            linear_norm_host_address: 5,
            linear_norm_values: Q1_LINEAR_HEAD_V_DIM,
            stream_address: 6,
            role_plan_fingerprint_sha256: [7; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn create_contract_requires_exact_geometry_and_nonzero_identity() {
        let mut call = valid_create();
        assert!(call.is_well_formed());
        call.recurrent_values -= 1;
        assert!(!call.is_well_formed());
        call = valid_create();
        call.role_plan_fingerprint_sha256 = [0; 32];
        assert!(!call.is_well_formed());
    }

    #[test]
    fn warm_tail_contract_matches_cache_rows() {
        let mut call = valid_create();
        call.cache_rows = 2;
        call.conv_tail_host_address = 9;
        call.conv_tail_values = 2 * Q1_LINEAR_QKV_DIM;
        assert!(call.is_well_formed());
        call.conv_tail_values = Q1_LINEAR_QKV_DIM;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn prepared_device_source_requires_a_full_padded_tail() {
        let mut call = valid_create();
        call.source_memory = Q1_LINEAR_ATTENTION_SOURCE_DEVICE_PREPARED;
        call.cache_rows = 34;
        call.conv_tail_host_address = 9;
        call.conv_tail_values = (Q1_LINEAR_CONV_KERNEL - 1) * Q1_LINEAR_QKV_DIM;
        assert!(call.is_well_formed());
        call.conv_tail_values = Q1_LINEAR_QKV_DIM;
        assert!(!call.is_well_formed());
        call = valid_create();
        call.source_memory = 3;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn host_mlf_native_source_uses_the_host_tail_contract() {
        let mut call = valid_create();
        call.source_memory = Q1_LINEAR_ATTENTION_SOURCE_HOST_MLF_NATIVE;
        call.cache_rows = 2;
        call.conv_tail_host_address = 9;
        call.conv_tail_values = 2 * Q1_LINEAR_QKV_DIM;
        assert!(call.is_well_formed());
    }
}
