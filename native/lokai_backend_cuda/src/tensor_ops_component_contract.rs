//! Stable private ABI for same-stream CUDA tensor operations.
//!
//! Device addresses and stream handles are process-local capabilities. They
//! must never be persisted in ASR plans, receipts, or public metadata.

use std::ffi::c_void;
use std::mem::size_of;

pub const TENSOR_OPS_ABI_V1: u32 = 1;
pub const TENSOR_OP_F32_TO_BF16: u32 = 1;
pub const TENSOR_OP_BIAS_ADD_F32: u32 = 2;
pub const TENSOR_OP_BIAS_RESIDUAL_F32: u32 = 3;
pub const TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16: u32 = 4;
pub const TENSOR_OP_BIAS_GELU_F32_TO_BF16: u32 = 5;

pub const TENSOR_OPS_CAP_F32_TO_BF16: u64 = 1 << 0;
pub const TENSOR_OPS_CAP_BIAS_ADD_F32: u64 = 1 << 1;
pub const TENSOR_OPS_CAP_BIAS_RESIDUAL_F32: u64 = 1 << 2;
pub const TENSOR_OPS_CAP_LAYER_NORM_AFFINE_BF16: u64 = 1 << 3;
pub const TENSOR_OPS_CAP_BIAS_GELU_BF16: u64 = 1 << 4;
pub const TENSOR_OPS_CAPABILITIES_V1: u64 = TENSOR_OPS_CAP_F32_TO_BF16
    | TENSOR_OPS_CAP_BIAS_ADD_F32
    | TENSOR_OPS_CAP_BIAS_RESIDUAL_F32
    | TENSOR_OPS_CAP_LAYER_NORM_AFFINE_BF16
    | TENSOR_OPS_CAP_BIAS_GELU_BF16;

pub const TENSOR_OPS_STATUS_OK: i32 = 0;
pub const TENSOR_OPS_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const TENSOR_OPS_STATUS_NOT_APPLICABLE: i32 = -2;
pub const TENSOR_OPS_STATUS_EXECUTION_FAILED: i32 = -3;
pub const TENSOR_OPS_MAX_VALUES_V1: u64 = 128 * 1024 * 1024;

pub type TensorOpsSessionHandleV1 = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TensorOpsSessionCreateV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub compute_capability_major: u32,
    pub compute_capability_minor: u32,
    pub reserved: [u64; 8],
}

impl TensorOpsSessionCreateV1 {
    pub const fn new(stream_address: u64, major: u32, minor: u32) -> Self {
        Self {
            abi_version: TENSOR_OPS_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            stream_address,
            compute_capability_major: major,
            compute_capability_minor: minor,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == TENSOR_OPS_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.stream_address != 0
            && (5..=12).contains(&self.compute_capability_major)
            && self.compute_capability_minor <= 9
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TensorOpsExecuteV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub operation: u32,
    pub block_threads: u32,
    pub input0_device_address: u64,
    pub input1_device_address: u64,
    pub input2_device_address: u64,
    pub output_device_address: u64,
    pub rows: u64,
    pub cols: u64,
    pub eps: f32,
    pub reserved_u32: u32,
    pub reserved: [u64; 8],
}

impl TensorOpsExecuteV1 {
    pub fn is_well_formed(&self) -> bool {
        let Some(values) = self.rows.checked_mul(self.cols) else {
            return false;
        };
        if self.abi_version != TENSOR_OPS_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.input0_device_address == 0
            || self.output_device_address == 0
            || self.rows == 0
            || self.cols == 0
            || values > TENSOR_OPS_MAX_VALUES_V1
            || !matches!(self.block_threads, 64 | 128 | 256)
            || self.reserved_u32 != 0
            || self.reserved != [0; 8]
        {
            return false;
        }
        match self.operation {
            TENSOR_OP_F32_TO_BF16 => {
                self.input1_device_address == 0
                    && self.input2_device_address == 0
                    && self.eps == 0.0
            }
            TENSOR_OP_BIAS_ADD_F32 | TENSOR_OP_BIAS_GELU_F32_TO_BF16 => {
                self.input1_device_address != 0
                    && self.input2_device_address == 0
                    && self.eps == 0.0
            }
            TENSOR_OP_BIAS_RESIDUAL_F32 => {
                self.input1_device_address != 0
                    && self.input2_device_address != 0
                    && self.eps == 0.0
            }
            TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16 => {
                self.input1_device_address != 0
                    && self.input2_device_address != 0
                    && self.eps.is_finite()
                    && self.eps > 0.0
            }
            _ => false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TensorOpsResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub dynamic_shared_bytes: u64,
    pub reserved: [u64; 8],
}

impl TensorOpsResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: TENSOR_OPS_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: TENSOR_OPS_STATUS_INVALID_ARGUMENT,
            operation: 0,
            launch_count: 0,
            completion_deferred_to_caller: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            dynamic_shared_bytes: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == TENSOR_OPS_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.completion_deferred_to_caller <= 1
            && self.reserved == [0; 8]
    }
}

pub type TensorOpsCreateFnV1 = unsafe extern "C" fn(
    request: *const TensorOpsSessionCreateV1,
    session_out: *mut TensorOpsSessionHandleV1,
) -> i32;
pub type TensorOpsExecuteFnV1 = unsafe extern "C" fn(
    session: TensorOpsSessionHandleV1,
    request: *const TensorOpsExecuteV1,
    result: *mut TensorOpsResultV1,
) -> i32;
pub type TensorOpsDestroyFnV1 = unsafe extern "C" fn(session: TensorOpsSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TensorOpsComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<TensorOpsCreateFnV1>,
    pub execute: Option<TensorOpsExecuteFnV1>,
    pub destroy_session: Option<TensorOpsDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for TensorOpsComponentV1 {}

impl TensorOpsComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == TENSOR_OPS_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == TENSOR_OPS_CAPABILITIES_V1
            && self.create_session.is_some()
            && self.execute.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type TensorOpsComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const TensorOpsComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn request(operation: u32) -> TensorOpsExecuteV1 {
        TensorOpsExecuteV1 {
            abi_version: TENSOR_OPS_ABI_V1,
            struct_size: size_of::<TensorOpsExecuteV1>() as u32,
            operation,
            block_threads: 256,
            input0_device_address: 1,
            input1_device_address: 2,
            input2_device_address: 3,
            output_device_address: 4,
            rows: 16,
            cols: 72,
            eps: 1.0e-6,
            reserved_u32: 0,
            reserved: [0; 8],
        }
    }

    #[test]
    fn validates_operation_specific_addresses() {
        assert!(request(TENSOR_OP_LAYER_NORM_AFFINE_F32_TO_BF16).is_well_formed());
        let mut convert = request(TENSOR_OP_F32_TO_BF16);
        convert.input1_device_address = 0;
        convert.input2_device_address = 0;
        convert.eps = 0.0;
        assert!(convert.is_well_formed());
        convert.input1_device_address = 2;
        assert!(!convert.is_well_formed());
    }
}
