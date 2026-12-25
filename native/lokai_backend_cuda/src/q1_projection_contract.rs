//! Stable private ABI for exact Q1 CUDA projection components.
//!
//! The ABI carries process-local CUDA addresses. It is only valid inside one
//! admitted runtime process and must never be serialized into ASR plans or
//! durable receipts.

use std::mem::size_of;

pub const Q1_PROJECTION_COMPONENT_ABI_V1: u32 = 1;
pub const Q1_PROJECTION_COMPONENT_CAP_GROUPED_F32: u64 = 1 << 0;
pub const Q1_PROJECTION_COMPONENT_STATUS_OK: i32 = 0;
pub const Q1_PROJECTION_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q1_PROJECTION_COMPONENT_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q1_PROJECTION_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1ProjectionGroupedF32CallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub spec_count: u32,
    pub reserved_u32: u32,
    pub batch_size: u64,
    pub max_rows: u64,
    pub cols: u64,
    pub alpha: f32,
    pub beta: f32,
    pub payload_device_addresses: [u64; 4],
    pub output_offsets: [u64; 4],
    pub output_rows: [u64; 4],
    pub input_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub reserved: [u64; 8],
}

impl Q1ProjectionGroupedF32CallV1 {
    pub fn is_well_formed(&self) -> bool {
        let spec_count = self.spec_count as usize;
        self.abi_version == Q1_PROJECTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && (2..=4).contains(&spec_count)
            && self.reserved_u32 == 0
            && self.batch_size == 1
            && self.max_rows > 0
            && self.cols == 5_120
            && self.alpha.is_finite()
            && self.beta.is_finite()
            && self.payload_device_addresses[..spec_count]
                .iter()
                .all(|address| *address != 0)
            && self.payload_device_addresses[spec_count..]
                .iter()
                .all(|address| *address == 0)
            && self.output_rows[..spec_count]
                .iter()
                .all(|rows| *rows > 0 && *rows <= self.max_rows)
            && self.output_rows[spec_count..].iter().all(|rows| *rows == 0)
            && self.input_device_address != 0
            && self.output_device_address != 0
            && self.stream_address != 0
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q1ProjectionComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub elapsed_us: u64,
    pub reserved: [u64; 8],
}

impl Q1ProjectionComponentResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q1_PROJECTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q1_PROJECTION_COMPONENT_STATUS_INVALID_ARGUMENT,
            operation: 0,
            elapsed_us: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_PROJECTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.operation == 1
            && self.reserved == [0; 8]
    }
}

pub type Q1ProjectionExecuteGroupedF32V1 = unsafe extern "C" fn(
    call: *const Q1ProjectionGroupedF32CallV1,
    result: *mut Q1ProjectionComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q1ProjectionComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute_grouped_f32: Option<Q1ProjectionExecuteGroupedF32V1>,
    pub reserved: [u64; 8],
}

impl Q1ProjectionComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q1_PROJECTION_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q1_PROJECTION_COMPONENT_CAP_GROUPED_F32
            && self.execute_grouped_f32.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q1ProjectionComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q1ProjectionComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_contract_rejects_non_pb1_and_unused_payload_addresses() {
        let mut call = Q1ProjectionGroupedF32CallV1 {
            abi_version: Q1_PROJECTION_COMPONENT_ABI_V1,
            struct_size: size_of::<Q1ProjectionGroupedF32CallV1>() as u32,
            spec_count: 2,
            reserved_u32: 0,
            batch_size: 1,
            max_rows: 32,
            cols: 5_120,
            alpha: 1.0,
            beta: 0.0,
            payload_device_addresses: [1, 2, 0, 0],
            output_offsets: [0, 16, 0, 0],
            output_rows: [16, 16, 0, 0],
            input_device_address: 3,
            output_device_address: 4,
            stream_address: 5,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.batch_size = 2;
        assert!(!call.is_well_formed());
        call.batch_size = 1;
        call.payload_device_addresses[3] = 9;
        assert!(!call.is_well_formed());
    }
}
