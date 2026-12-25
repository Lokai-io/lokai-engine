//! Stable private ABI for same-stream packed-QKV noncausal attention.
//!
//! Device addresses and stream handles are process-local capabilities. They
//! must never be persisted in ASR plans, receipts, or public metadata.

use std::ffi::c_void;
use std::mem::size_of;

pub const NONCAUSAL_ATTENTION_ABI_V1: u32 = 1;
pub const NONCAUSAL_ATTENTION_CAP_PACKED_QKV_F32: u64 = 1 << 0;
pub const NONCAUSAL_ATTENTION_CAP_ROTARY_F32: u64 = 1 << 1;
pub const NONCAUSAL_ATTENTION_CAP_VARIABLE_SEQUENCES: u64 = 1 << 2;
pub const NONCAUSAL_ATTENTION_CAP_TILED_ONLINE_SOFTMAX: u64 = 1 << 3;
pub const NONCAUSAL_ATTENTION_CAPABILITIES_V1: u64 = NONCAUSAL_ATTENTION_CAP_PACKED_QKV_F32
    | NONCAUSAL_ATTENTION_CAP_ROTARY_F32
    | NONCAUSAL_ATTENTION_CAP_TILED_ONLINE_SOFTMAX;
pub const NONCAUSAL_ATTENTION_STATUS_OK: i32 = 0;
pub const NONCAUSAL_ATTENTION_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const NONCAUSAL_ATTENTION_STATUS_NOT_APPLICABLE: i32 = -2;
pub const NONCAUSAL_ATTENTION_STATUS_EXECUTION_FAILED: i32 = -3;
pub const NONCAUSAL_ATTENTION_MAX_ROWS_V1: u64 = 12_000;

pub type NoncausalAttentionSessionHandleV1 = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NoncausalAttentionSessionCreateV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub compute_capability_major: u32,
    pub compute_capability_minor: u32,
    pub reserved: [u64; 8],
}

impl NoncausalAttentionSessionCreateV1 {
    pub const fn new(stream_address: u64, major: u32, minor: u32) -> Self {
        Self {
            abi_version: NONCAUSAL_ATTENTION_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            stream_address,
            compute_capability_major: major,
            compute_capability_minor: minor,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == NONCAUSAL_ATTENTION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && (5..=12).contains(&self.compute_capability_major)
            && self.compute_capability_minor <= 9
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NoncausalAttentionExecuteV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub packed_qkv_f32_device_address: u64,
    pub rotary_cos_f32_device_address: u64,
    pub rotary_sin_f32_device_address: u64,
    pub sequence_offsets_i32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: u64,
    pub sequence_count: u64,
    pub head_count: u64,
    pub head_dim: u64,
    pub scale: f32,
    pub block_threads: u32,
    pub reserved: [u64; 8],
}

impl NoncausalAttentionExecuteV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == NONCAUSAL_ATTENTION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.packed_qkv_f32_device_address != 0
            && self.rotary_cos_f32_device_address != 0
            && self.rotary_sin_f32_device_address != 0
            && self.sequence_offsets_i32_device_address != 0
            && self.output_f32_device_address != 0
            && self.rows > 0
            && self.rows <= NONCAUSAL_ATTENTION_MAX_ROWS_V1
            // The v1 tiled body shares one sequence's K/V tiles across all
            // query warps in a block. Multi-sequence planning belongs above
            // this kernel until a sequence-aligned launch ABI is qualified.
            && self.sequence_count == 1
            && self.head_count > 0
            && self.head_count <= 256
            && self.head_dim >= 2
            && self.head_dim <= 256
            && self.head_dim % 2 == 0
            && self.scale.is_finite()
            && self.scale > 0.0
            && matches!(self.block_threads, 64 | 128 | 256)
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NoncausalAttentionResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub reserved_u32: u32,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub dynamic_shared_bytes: u64,
    pub reserved: [u64; 8],
}

impl NoncausalAttentionResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: NONCAUSAL_ATTENTION_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: NONCAUSAL_ATTENTION_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            completion_deferred_to_caller: 0,
            reserved_u32: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            dynamic_shared_bytes: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == NONCAUSAL_ATTENTION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.completion_deferred_to_caller <= 1
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
    }
}

pub type NoncausalAttentionCreateFnV1 = unsafe extern "C" fn(
    request: *const NoncausalAttentionSessionCreateV1,
    session_out: *mut NoncausalAttentionSessionHandleV1,
) -> i32;
pub type NoncausalAttentionExecuteFnV1 = unsafe extern "C" fn(
    session: NoncausalAttentionSessionHandleV1,
    request: *const NoncausalAttentionExecuteV1,
    result: *mut NoncausalAttentionResultV1,
) -> i32;
pub type NoncausalAttentionDestroyFnV1 =
    unsafe extern "C" fn(session: NoncausalAttentionSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NoncausalAttentionComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<NoncausalAttentionCreateFnV1>,
    pub execute: Option<NoncausalAttentionExecuteFnV1>,
    pub destroy_session: Option<NoncausalAttentionDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for NoncausalAttentionComponentV1 {}

impl NoncausalAttentionComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == NONCAUSAL_ATTENTION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == NONCAUSAL_ATTENTION_CAPABILITIES_V1
            && self.create_session.is_some()
            && self.execute.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type NoncausalAttentionComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const NoncausalAttentionComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_rejects_invalid_geometry() {
        let mut request = NoncausalAttentionExecuteV1 {
            abi_version: NONCAUSAL_ATTENTION_ABI_V1,
            struct_size: size_of::<NoncausalAttentionExecuteV1>() as u32,
            packed_qkv_f32_device_address: 1,
            rotary_cos_f32_device_address: 2,
            rotary_sin_f32_device_address: 3,
            sequence_offsets_i32_device_address: 4,
            output_f32_device_address: 5,
            rows: 196,
            sequence_count: 1,
            head_count: 16,
            head_dim: 72,
            scale: 72.0f32.sqrt().recip(),
            block_threads: 128,
            reserved: [0; 8],
        };
        assert!(request.is_well_formed());
        request.head_dim = 71;
        assert!(!request.is_well_formed());
        request.head_dim = 72;
        request.rows = NONCAUSAL_ATTENTION_MAX_ROWS_V1 + 1;
        assert!(!request.is_well_formed());
        request.rows = 196;
        request.sequence_count = 2;
        assert!(!request.is_well_formed());
    }
}
