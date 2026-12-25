//! Stable private ABI for one Qwen dense BF16 cached linear-attention row core.

use std::mem::{align_of, size_of};

pub const QWEN36_BF16_LINEAR_ROW_CORE_ABI_V1: u32 = 1;
pub const QWEN36_BF16_LINEAR_ROW_CORE_CAP_EXACT_F32: u64 = 1 << 0;
pub const QWEN36_BF16_LINEAR_ROW_CORE_STATUS_OK: i32 = 0;
pub const QWEN36_BF16_LINEAR_ROW_CORE_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN36_BF16_LINEAR_ROW_CORE_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Qwen36Bf16LinearRowCoreSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearRowCoreSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearRowCoreSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_ROW_CORE_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearRowCoreCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub projected_qkv_address: u64,
    pub projected_qkv_len: u64,
    pub projected_z_address: u64,
    pub projected_z_len: u64,
    pub projected_a_address: u64,
    pub projected_a_len: u64,
    pub projected_b_address: u64,
    pub projected_b_len: u64,
    pub conv1d_address: u64,
    pub conv1d_len: u64,
    pub a_log_address: u64,
    pub a_log_len: u64,
    pub dt_bias_address: u64,
    pub dt_bias_len: u64,
    pub linear_norm_address: u64,
    pub linear_norm_len: u64,
    pub conv_tail_address: u64,
    pub conv_tail_len: u64,
    pub recurrent_state_address: u64,
    pub recurrent_state_len: u64,
    pub output_address: u64,
    pub output_len: u64,
    pub cache_rows_before: u64,
    pub row_ordinal: u32,
    pub block_ordinal: u32,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub head_k_dim: u32,
    pub head_v_dim: u32,
    pub conv_kernel: u32,
    pub reserved_u32: u32,
    pub epsilon: f32,
    pub reserved_f32: f32,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearRowCoreCallV1 {
    pub fn is_well_formed(&self) -> bool {
        if self.abi_version != QWEN36_BF16_LINEAR_ROW_CORE_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.execution_contract_sha256 == [0; 32]
            || self.reserved_u32 != 0
            || self.reserved_f32 != 0.0
            || self.reserved != [0; 8]
            || self.block_ordinal >= 64
            || self.num_k_heads == 0
            || self.num_v_heads == 0
            || self.num_v_heads % self.num_k_heads != 0
            || self.head_k_dim == 0
            || self.head_v_dim == 0
            || self.conv_kernel == 0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return false;
        }
        let key_dim = u64::from(self.num_k_heads).checked_mul(u64::from(self.head_k_dim));
        let value_dim = u64::from(self.num_v_heads).checked_mul(u64::from(self.head_v_dim));
        let qkv_dim = key_dim
            .and_then(|value| value.checked_mul(2))
            .and_then(|value| value.checked_add(value_dim?));
        let state_len = u64::from(self.num_v_heads)
            .checked_mul(u64::from(self.head_k_dim))
            .and_then(|value| value.checked_mul(u64::from(self.head_v_dim)));
        let conv_len = qkv_dim.and_then(|value| value.checked_mul(u64::from(self.conv_kernel)));
        let max_tail_len = qkv_dim
            .and_then(|value| value.checked_mul(u64::from(self.conv_kernel.saturating_sub(1))));
        let Some((key_dim, value_dim, qkv_dim, state_len, conv_len, max_tail_len)) = key_dim
            .zip(value_dim)
            .zip(qkv_dim)
            .zip(state_len)
            .zip(conv_len)
            .zip(max_tail_len)
            .map(
                |(((((key_dim, value_dim), qkv_dim), state_len), conv_len), max_tail_len)| {
                    (
                        key_dim,
                        value_dim,
                        qkv_dim,
                        state_len,
                        conv_len,
                        max_tail_len,
                    )
                },
            )
        else {
            return false;
        };
        let _ = key_dim;
        let spans = [
            (self.projected_qkv_address, self.projected_qkv_len),
            (self.projected_z_address, self.projected_z_len),
            (self.projected_a_address, self.projected_a_len),
            (self.projected_b_address, self.projected_b_len),
            (self.conv1d_address, self.conv1d_len),
            (self.a_log_address, self.a_log_len),
            (self.dt_bias_address, self.dt_bias_len),
            (self.linear_norm_address, self.linear_norm_len),
            (self.conv_tail_address, self.conv_tail_len),
            (self.recurrent_state_address, self.recurrent_state_len),
            (self.output_address, self.output_len),
        ];
        let spans_are_valid = spans.iter().all(|(address, len)| {
            *address != 0
                && *address % align_of::<f32>() as u64 == 0
                && len
                    .checked_mul(size_of::<f32>() as u64)
                    .and_then(|bytes| address.checked_add(bytes))
                    .is_some()
        });
        let overlaps = |left: (u64, u64), right: (u64, u64)| {
            let left_end = left.0 + left.1 * size_of::<f32>() as u64;
            let right_end = right.0 + right.1 * size_of::<f32>() as u64;
            left.0 < right_end && right.0 < left_end
        };
        let mutable_spans = [spans[8], spans[9], spans[10]];
        let mutable_spans_are_disjoint = mutable_spans.iter().enumerate().all(|(index, span)| {
            spans[..8].iter().all(|input| !overlaps(*span, *input))
                && mutable_spans[index + 1..]
                    .iter()
                    .all(|other| !overlaps(*span, *other))
        });
        spans_are_valid
            && mutable_spans_are_disjoint
            && self.projected_qkv_len == qkv_dim
            && self.projected_z_len == value_dim
            && self.projected_a_len == u64::from(self.num_v_heads)
            && self.projected_b_len == u64::from(self.num_v_heads)
            && self.conv1d_len == conv_len
            && self.a_log_len == u64::from(self.num_v_heads)
            && self.dt_bias_len == u64::from(self.num_v_heads)
            && self.linear_norm_len == u64::from(self.head_v_dim)
            && self.conv_tail_len <= max_tail_len
            && self.conv_tail_len % qkv_dim == 0
            && self.recurrent_state_len == state_len
            && self.output_len == value_dim
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearRowCoreResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub reserved_i32: i32,
    pub cache_rows_after: u64,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearRowCoreResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN36_BF16_LINEAR_ROW_CORE_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN36_BF16_LINEAR_ROW_CORE_STATUS_INVALID_ARGUMENT,
            reserved_i32: 0,
            cache_rows_after: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_ROW_CORE_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.reserved_i32 == 0
            && self.reserved == [0; 8]
            && (self.status != QWEN36_BF16_LINEAR_ROW_CORE_STATUS_OK
                || (self.cache_rows_after > 0
                    && self.execution_ordinal > 0
                    && self.execution_contract_sha256 != [0; 32]))
    }
}

pub type Qwen36Bf16LinearRowCoreCreateFnV1 = unsafe extern "C" fn(
    request: *const Qwen36Bf16LinearRowCoreSessionOpenV1,
    session_out: *mut Qwen36Bf16LinearRowCoreSessionHandleV1,
) -> i32;
pub type Qwen36Bf16LinearRowCoreExecuteFnV1 = unsafe extern "C" fn(
    session: Qwen36Bf16LinearRowCoreSessionHandleV1,
    call: *const Qwen36Bf16LinearRowCoreCallV1,
    result: *mut Qwen36Bf16LinearRowCoreResultV1,
) -> i32;
pub type Qwen36Bf16LinearRowCoreDestroyFnV1 =
    unsafe extern "C" fn(session: Qwen36Bf16LinearRowCoreSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen36Bf16LinearRowCoreComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen36Bf16LinearRowCoreCreateFnV1>,
    pub execute_row: Option<Qwen36Bf16LinearRowCoreExecuteFnV1>,
    pub destroy_session: Option<Qwen36Bf16LinearRowCoreDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Qwen36Bf16LinearRowCoreComponentV1 {}

impl Qwen36Bf16LinearRowCoreComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_ROW_CORE_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == QWEN36_BF16_LINEAR_ROW_CORE_CAP_EXACT_F32
            && self.create_session.is_some()
            && self.execute_row.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Qwen36Bf16LinearRowCoreComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Qwen36Bf16LinearRowCoreComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_call() -> Qwen36Bf16LinearRowCoreCallV1 {
        Qwen36Bf16LinearRowCoreCallV1 {
            abi_version: QWEN36_BF16_LINEAR_ROW_CORE_ABI_V1,
            struct_size: size_of::<Qwen36Bf16LinearRowCoreCallV1>() as u32,
            projected_qkv_address: 4,
            projected_qkv_len: 8,
            projected_z_address: 40,
            projected_z_len: 4,
            projected_a_address: 60,
            projected_a_len: 2,
            projected_b_address: 72,
            projected_b_len: 2,
            conv1d_address: 84,
            conv1d_len: 16,
            a_log_address: 152,
            a_log_len: 2,
            dt_bias_address: 164,
            dt_bias_len: 2,
            linear_norm_address: 176,
            linear_norm_len: 2,
            conv_tail_address: 188,
            conv_tail_len: 8,
            recurrent_state_address: 224,
            recurrent_state_len: 8,
            output_address: 260,
            output_len: 4,
            cache_rows_before: 3,
            row_ordinal: 0,
            block_ordinal: 1,
            num_k_heads: 1,
            num_v_heads: 2,
            head_k_dim: 2,
            head_v_dim: 2,
            conv_kernel: 2,
            reserved_u32: 0,
            epsilon: 1.0e-6,
            reserved_f32: 0.0,
            execution_contract_sha256: [7; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn exact_caller_owned_shape_is_admitted() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn malformed_or_aliased_buffers_fail_closed() {
        let mut call = valid_call();
        call.conv_tail_len = 7;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.output_address = call.recurrent_state_address;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.output_address = call.projected_qkv_address + 4;
        assert!(!call.is_well_formed());
    }
}
