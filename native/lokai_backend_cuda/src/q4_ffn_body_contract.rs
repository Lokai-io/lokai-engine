//! Stable private ABI for an independently linked Q4/Q8 CUDA FFN body.
//!
//! The contract carries process-local CUDA handles and device addresses. It is
//! valid only inside one admitted process/context lifetime and must never be
//! persisted in an ASR plan, trace, or public extension package.

use std::mem::size_of;

pub const Q4_FFN_BODY_COMPONENT_ABI_V1: u32 = 1;
pub const Q4_FFN_BODY_COMPONENT_CAP_PB1_Q4_Q8: u64 = 1 << 0;
pub const Q4_FFN_BODY_COMPONENT_STATUS_OK: i32 = 0;
pub const Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q4_FFN_BODY_COMPONENT_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_FFN_BODY_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;

pub const Q4_FFN_BODY_MODULE_SOURCE_LEGACY: u32 = 0;
pub const Q4_FFN_BODY_MODULE_SOURCE_BUNDLED: u32 = 1;
pub const Q4_FFN_BODY_MODULE_SOURCE_EXTERNAL: u32 = 2;
pub const Q4_FFN_BODY_MODULE_SOURCE_PACK: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4FfnBodyCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_source: u32,
    pub fuse_down_residual: u32,
    pub threads: u32,
    pub reserved_u32: u32,
    pub batch_size: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub module_handle: u64,
    pub source_bytes: u64,
    pub source_sha256: [u8; 32],
    pub base_function_handles: [u64; 6],
    pub gate_up_q8_function_handle: u64,
    pub down_q8_function_handle: u64,
    pub down_q8_residual_function_handle: u64,
    pub q8_quantize_function_handle: u64,
    pub residual_add_function_handle: u64,
    pub gate_payload_device_address: u64,
    pub up_payload_device_address: u64,
    pub down_payload_device_address: u64,
    pub input_device_address: u64,
    pub activated_device_address: u64,
    pub residual_device_address: u64,
    pub output_device_address: u64,
    pub q8_values_device_address: u64,
    pub q8_scales_device_address: u64,
    pub q8_capacity_values: u64,
    pub stream_address: u64,
    pub reserved: [u64; 8],
}

impl Q4FfnBodyCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let source_attested = match self.module_source {
            Q4_FFN_BODY_MODULE_SOURCE_LEGACY => true,
            Q4_FFN_BODY_MODULE_SOURCE_BUNDLED
            | Q4_FFN_BODY_MODULE_SOURCE_EXTERNAL
            | Q4_FFN_BODY_MODULE_SOURCE_PACK => {
                self.source_bytes > 0 && self.source_sha256 != [0; 32]
            }
            _ => false,
        };
        let required_scratch = self
            .batch_size
            .checked_mul(self.hidden_size.max(self.intermediate_size));
        self.abi_version == Q4_FFN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.fuse_down_residual <= 1
            && self.reserved_u32 == 0
            && self.batch_size == 1
            && self.hidden_size > 0
            && self.intermediate_size > 0
            && self.hidden_size % 256 == 0
            && self.intermediate_size % 256 == 0
            && (32..=1024).contains(&self.threads)
            && self.threads % 32 == 0
            && self.module_handle != 0
            && source_attested
            && self.base_function_handles.iter().all(|handle| *handle != 0)
            && self.gate_up_q8_function_handle != 0
            && self.down_q8_function_handle != 0
            && (self.fuse_down_residual == 0 || self.down_q8_residual_function_handle != 0)
            && self.q8_quantize_function_handle != 0
            && (self.fuse_down_residual != 0 || self.residual_add_function_handle != 0)
            && [
                self.gate_payload_device_address,
                self.up_payload_device_address,
                self.down_payload_device_address,
                self.input_device_address,
                self.activated_device_address,
                self.residual_device_address,
                self.output_device_address,
                self.q8_values_device_address,
                self.q8_scales_device_address,
            ]
            .iter()
            .all(|address| *address != 0)
            // CUDA defines a null CUstream as the valid default stream.
            // Unlike device addresses, zero here does not mean "missing".
            && required_scratch.is_some_and(|required| self.q8_capacity_values >= required)
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4FfnBodyComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub down_residual_fused: u32,
    pub reserved_u32: u32,
    pub elapsed_us: u64,
    pub gate_up_elapsed_us: u64,
    pub gate_up_quantize_us: u64,
    pub down_elapsed_us: u64,
    pub down_quantize_us: u64,
    pub residual_elapsed_us: u64,
    pub reserved: [u64; 8],
}

impl Q4FfnBodyComponentResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_FFN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_FFN_BODY_COMPONENT_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            down_residual_fused: 0,
            reserved_u32: 0,
            elapsed_us: 0,
            gate_up_elapsed_us: 0,
            gate_up_quantize_us: 0,
            down_elapsed_us: 0,
            down_quantize_us: 0,
            residual_elapsed_us: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_FFN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.down_residual_fused <= 1
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
    }
}

pub type Q4FfnBodyExecuteV1 = unsafe extern "C" fn(
    call: *const Q4FfnBodyCallV1,
    result: *mut Q4FfnBodyComponentResultV1,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4FfnBodyComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q4FfnBodyExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q4FfnBodyComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_FFN_BODY_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q4_FFN_BODY_COMPONENT_CAP_PB1_Q4_Q8
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q4FfnBodyComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q4FfnBodyComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn call() -> Q4FfnBodyCallV1 {
        Q4FfnBodyCallV1 {
            abi_version: Q4_FFN_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4FfnBodyCallV1>() as u32,
            module_source: Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
            fuse_down_residual: 1,
            threads: 256,
            reserved_u32: 0,
            batch_size: 1,
            hidden_size: 5_120,
            intermediate_size: 17_408,
            module_handle: 1,
            source_bytes: 1,
            source_sha256: [1; 32],
            base_function_handles: [1; 6],
            gate_up_q8_function_handle: 1,
            down_q8_function_handle: 1,
            down_q8_residual_function_handle: 1,
            q8_quantize_function_handle: 1,
            residual_add_function_handle: 0,
            gate_payload_device_address: 1,
            up_payload_device_address: 1,
            down_payload_device_address: 1,
            input_device_address: 1,
            activated_device_address: 1,
            residual_device_address: 1,
            output_device_address: 1,
            q8_values_device_address: 1,
            q8_scales_device_address: 1,
            q8_capacity_values: 17_408,
            stream_address: 1,
            reserved: [0; 8],
        }
    }

    #[test]
    fn contract_accepts_the_attested_pb1_shape() {
        assert!(call().is_well_formed());
    }

    #[test]
    fn contract_accepts_the_cuda_default_stream() {
        let mut value = call();
        value.stream_address = 0;
        assert!(value.is_well_formed());
    }

    #[test]
    fn contract_rejects_unattested_or_undersized_calls() {
        let mut value = call();
        value.source_sha256 = [0; 32];
        assert!(!value.is_well_formed());
        value = call();
        value.q8_capacity_values = 5_120;
        assert!(!value.is_well_formed());
        value = call();
        value.batch_size = 2;
        assert!(!value.is_well_formed());
    }
}
