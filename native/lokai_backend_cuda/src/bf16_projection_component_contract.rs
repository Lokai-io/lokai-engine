//! Stable private ABI for a persistent direct-BF16 CUDA projection session.
//!
//! Device addresses and the stream handle are valid only inside one admitted
//! process and CUDA-context lifetime. They must never enter ASR plans,
//! persisted traces, or public extension metadata.

use std::ffi::c_void;
use std::mem::size_of;

pub const BF16_PROJECTION_SESSION_ABI_V1: u32 = 1;
pub const BF16_PROJECTION_SESSION_CAP_DIRECT_BF16_F32_OUTPUT: u64 = 1;
pub const BF16_PROJECTION_WORKSPACE_CAP_REUSABLE_F32_OUTPUT: u64 = 1;
pub const BF16_PROJECTION_SESSION_STATUS_OK: i32 = 0;
pub const BF16_PROJECTION_SESSION_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const BF16_PROJECTION_SESSION_STATUS_NOT_APPLICABLE: i32 = -2;
pub const BF16_PROJECTION_SESSION_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Bf16ProjectionSessionHandleV1 = *mut c_void;
pub type Bf16ProjectionWorkspaceHandleV1 = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bf16ProjectionSessionCreateV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub reserved: [u64; 8],
}

impl Bf16ProjectionSessionCreateV1 {
    pub const fn new(stream_address: u64) -> Self {
        Self {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            stream_address,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_PROJECTION_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            // CUDA defines zero as the valid default stream.
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bf16ProjectionSessionExecuteV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub input_bf16_device_address: u64,
    pub weight_bf16_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub output_size: u64,
    pub reserved: [u64; 8],
}

impl Bf16ProjectionSessionExecuteV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_PROJECTION_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.input_bf16_device_address != 0
            && self.weight_bf16_device_address != 0
            && self.output_f32_device_address != 0
            && self.rows > 0
            && self.rows <= i32::MAX as u64
            && self.input_size > 0
            && self.input_size <= i32::MAX as u64
            && self.output_size > 0
            && self.output_size <= i32::MAX as u64
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bf16ProjectionSessionResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub reserved_u32: u32,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub reserved: [u64; 8],
}

impl Bf16ProjectionSessionResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: BF16_PROJECTION_SESSION_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            completion_deferred_to_caller: 0,
            reserved_u32: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_PROJECTION_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.completion_deferred_to_caller <= 1
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
    }
}

pub type Bf16ProjectionSessionCreateFnV1 = unsafe extern "C" fn(
    request: *const Bf16ProjectionSessionCreateV1,
    session_out: *mut Bf16ProjectionSessionHandleV1,
) -> i32;
pub type Bf16ProjectionSessionExecuteFnV1 = unsafe extern "C" fn(
    session: Bf16ProjectionSessionHandleV1,
    request: *const Bf16ProjectionSessionExecuteV1,
    result: *mut Bf16ProjectionSessionResultV1,
) -> i32;
pub type Bf16ProjectionSessionDestroyFnV1 =
    unsafe extern "C" fn(session: Bf16ProjectionSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bf16ProjectionSessionComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Bf16ProjectionSessionCreateFnV1>,
    pub execute_session: Option<Bf16ProjectionSessionExecuteFnV1>,
    pub destroy_session: Option<Bf16ProjectionSessionDestroyFnV1>,
    pub reserved: [u64; 8],
}

// The table contains immutable function pointers and static module metadata.
unsafe impl Sync for Bf16ProjectionSessionComponentV1 {}

impl Bf16ProjectionSessionComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_PROJECTION_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == BF16_PROJECTION_SESSION_CAP_DIRECT_BF16_F32_OUTPUT
            && self.create_session.is_some()
            && self.execute_session.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Bf16ProjectionSessionComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Bf16ProjectionSessionComponentV1;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bf16ProjectionWorkspaceExecuteV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub input_bf16_device_address: u64,
    pub weight_bf16_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub output_size: u64,
    pub reserved: [u64; 8],
}

impl Bf16ProjectionWorkspaceExecuteV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_PROJECTION_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.input_bf16_device_address != 0
            && self.weight_bf16_device_address != 0
            && self.rows > 0
            && self.rows <= i32::MAX as u64
            && self.input_size > 0
            && self.input_size <= i32::MAX as u64
            && self.output_size > 0
            && self.output_size <= i32::MAX as u64
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bf16ProjectionWorkspaceResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub workspace_allocated: u32,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub output_f32_device_address: u64,
    pub output_values: u64,
    pub workspace_capacity_bytes: u64,
    pub reserved: [u64; 8],
}

impl Bf16ProjectionWorkspaceResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: BF16_PROJECTION_SESSION_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            completion_deferred_to_caller: 0,
            workspace_allocated: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            output_f32_device_address: 0,
            output_values: 0,
            workspace_capacity_bytes: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_PROJECTION_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.completion_deferred_to_caller <= 1
            && self.workspace_allocated <= 1
            && (self.status != BF16_PROJECTION_SESSION_STATUS_OK
                || (self.output_f32_device_address != 0
                    && self.output_values > 0
                    && self.workspace_capacity_bytes
                        >= self.output_values.saturating_mul(size_of::<f32>() as u64)))
            && self.reserved == [0; 8]
    }
}

pub type Bf16ProjectionWorkspaceCreateFnV1 = Bf16ProjectionSessionCreateFnV1;
pub type Bf16ProjectionWorkspaceExecuteFnV1 = unsafe extern "C" fn(
    session: Bf16ProjectionWorkspaceHandleV1,
    request: *const Bf16ProjectionWorkspaceExecuteV1,
    result: *mut Bf16ProjectionWorkspaceResultV1,
) -> i32;
pub type Bf16ProjectionWorkspaceDestroyFnV1 = Bf16ProjectionSessionDestroyFnV1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bf16ProjectionWorkspaceComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Bf16ProjectionWorkspaceCreateFnV1>,
    pub execute_workspace: Option<Bf16ProjectionWorkspaceExecuteFnV1>,
    pub destroy_session: Option<Bf16ProjectionWorkspaceDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Bf16ProjectionWorkspaceComponentV1 {}

impl Bf16ProjectionWorkspaceComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == BF16_PROJECTION_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == BF16_PROJECTION_WORKSPACE_CAP_REUSABLE_F32_OUTPUT
            && self.create_session.is_some()
            && self.execute_workspace.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Bf16ProjectionWorkspaceComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Bf16ProjectionWorkspaceComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_accepts_default_and_non_default_streams() {
        assert!(Bf16ProjectionSessionCreateV1::new(0).is_well_formed());
        assert!(Bf16ProjectionSessionCreateV1::new(7).is_well_formed());
    }

    #[test]
    fn execute_rejects_null_addresses_and_unrepresentable_shapes() {
        let mut call = Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: 1,
            weight_bf16_device_address: 2,
            output_f32_device_address: 3,
            rows: 1,
            input_size: 5_120,
            output_size: 6_144,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.weight_bf16_device_address = 0;
        assert!(!call.is_well_formed());
        call.weight_bf16_device_address = 2;
        call.output_size = i32::MAX as u64 + 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn workspace_execute_and_result_fail_closed() {
        let mut call = Bf16ProjectionWorkspaceExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionWorkspaceExecuteV1>() as u32,
            input_bf16_device_address: 1,
            weight_bf16_device_address: 2,
            rows: 1,
            input_size: 5_120,
            output_size: 6_144,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.input_bf16_device_address = 0;
        assert!(!call.is_well_formed());
        let mut result = Bf16ProjectionWorkspaceResultV1::empty();
        assert!(result.is_well_formed());
        result.status = BF16_PROJECTION_SESSION_STATUS_OK;
        assert!(!result.is_well_formed());
    }
}
