//! Stable private ABI for one device-resident Qwen3.5/Qwen3.6 Q4 block tail.
//!
//! The call owns mixer projection, residual/RMSNorm, Q4 FFN execution, and the
//! final residual update as one ordered CUDA lifecycle. All handles and device
//! addresses are process-local and must never be persisted in ASR artifacts.

use std::mem::size_of;

pub const Q4_BLOCK_TAIL_COMPONENT_ABI_V1: u32 = 1;
pub const Q4_BLOCK_TAIL_COMPONENT_CAP_PB1_Q4_Q8: u64 = 1 << 0;
pub const Q4_BLOCK_TAIL_COMPONENT_STATUS_OK: i32 = 0;
pub const Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q4_BLOCK_TAIL_COMPONENT_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_BLOCK_TAIL_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4BlockTailCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_source: u32,
    pub threads: u32,
    pub batch_size: u64,
    pub hidden_size: u64,
    pub mixer_input_size: u64,
    pub intermediate_size: u64,
    pub module_handle: u64,
    pub source_bytes: u64,
    pub source_sha256: [u8; 32],
    pub base_function_handles: [u64; 6],
    pub gate_up_q8_function_handle: u64,
    pub projection_q8_function_handle: u64,
    pub projection_q8_residual_function_handle: u64,
    pub q8_quantize_function_handle: u64,
    pub residual_rmsnorm_function_handle: u64,
    pub mixer_payload_device_address: u64,
    pub gate_payload_device_address: u64,
    pub up_payload_device_address: u64,
    pub down_payload_device_address: u64,
    pub current_device_address: u64,
    pub mixer_input_device_address: u64,
    pub mixer_after_device_address: u64,
    pub post_norm_device_address: u64,
    pub ffn_input_device_address: u64,
    pub activated_device_address: u64,
    pub output_device_address: u64,
    pub q8_values_device_address: u64,
    pub q8_scales_device_address: u64,
    pub q8_capacity_values: u64,
    pub stream_address: u64,
    pub epsilon: f32,
    pub residual_scale: f32,
    pub reserved_u32: [u32; 2],
    pub reserved: [u64; 8],
}

impl Q4BlockTailCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let source_attested = match self.module_source {
            crate::q4_ffn_body_contract::Q4_FFN_BODY_MODULE_SOURCE_LEGACY => true,
            crate::q4_ffn_body_contract::Q4_FFN_BODY_MODULE_SOURCE_BUNDLED
            | crate::q4_ffn_body_contract::Q4_FFN_BODY_MODULE_SOURCE_EXTERNAL
            | crate::q4_ffn_body_contract::Q4_FFN_BODY_MODULE_SOURCE_PACK => {
                self.source_bytes > 0 && self.source_sha256 != [0; 32]
            }
            _ => false,
        };
        let required_scratch = self
            .batch_size
            .checked_mul(self.hidden_size.max(self.intermediate_size));
        self.abi_version == Q4_BLOCK_TAIL_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.batch_size == 1
            && self.hidden_size > 0
            && self.mixer_input_size > 0
            && self.intermediate_size > 0
            && self.hidden_size % 256 == 0
            && self.mixer_input_size % 256 == 0
            && self.intermediate_size % 256 == 0
            && (32..=1024).contains(&self.threads)
            && self.threads % 32 == 0
            && self.module_handle != 0
            && source_attested
            && self.base_function_handles.iter().all(|handle| *handle != 0)
            && self.gate_up_q8_function_handle != 0
            && self.projection_q8_function_handle != 0
            && self.projection_q8_residual_function_handle != 0
            && self.q8_quantize_function_handle != 0
            && self.residual_rmsnorm_function_handle != 0
            && [
                self.mixer_payload_device_address,
                self.gate_payload_device_address,
                self.up_payload_device_address,
                self.down_payload_device_address,
                self.current_device_address,
                self.mixer_input_device_address,
                self.mixer_after_device_address,
                self.post_norm_device_address,
                self.ffn_input_device_address,
                self.activated_device_address,
                self.output_device_address,
                self.q8_values_device_address,
                self.q8_scales_device_address,
            ]
            .iter()
            .all(|address| *address != 0)
            && required_scratch.is_some_and(|required| self.q8_capacity_values >= required)
            && self.epsilon.is_finite()
            && self.epsilon > 0.0
            && self.residual_scale.is_finite()
            && self.reserved_u32 == [0; 2]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4BlockTailResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub elapsed_us: u64,
    pub mixer_elapsed_us: u64,
    pub mixer_quantize_us: u64,
    pub residual_rmsnorm_elapsed_us: u64,
    pub ffn_elapsed_us: u64,
    pub gate_up_elapsed_us: u64,
    pub gate_up_quantize_us: u64,
    pub down_elapsed_us: u64,
    pub down_quantize_us: u64,
    pub host_stage_returns_avoided: u32,
    pub down_residual_fused: u32,
    pub reserved: [u64; 8],
}

impl Q4BlockTailResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_BLOCK_TAIL_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_BLOCK_TAIL_COMPONENT_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            elapsed_us: 0,
            mixer_elapsed_us: 0,
            mixer_quantize_us: 0,
            residual_rmsnorm_elapsed_us: 0,
            ffn_elapsed_us: 0,
            gate_up_elapsed_us: 0,
            gate_up_quantize_us: 0,
            down_elapsed_us: 0,
            down_quantize_us: 0,
            host_stage_returns_avoided: 0,
            down_residual_fused: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_BLOCK_TAIL_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.down_residual_fused <= 1
            && self.reserved == [0; 8]
    }
}

pub type Q4BlockTailExecuteV1 =
    unsafe extern "C" fn(call: *const Q4BlockTailCallV1, result: *mut Q4BlockTailResultV1) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4BlockTailComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub execute: Option<Q4BlockTailExecuteV1>,
    pub reserved: [u64; 8],
}

impl Q4BlockTailComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_BLOCK_TAIL_COMPONENT_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q4_BLOCK_TAIL_COMPONENT_CAP_PB1_Q4_Q8
            && self.execute.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q4BlockTailComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q4BlockTailComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn call() -> Q4BlockTailCallV1 {
        Q4BlockTailCallV1 {
            abi_version: Q4_BLOCK_TAIL_COMPONENT_ABI_V1,
            struct_size: size_of::<Q4BlockTailCallV1>() as u32,
            module_source: crate::q4_ffn_body_contract::Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
            threads: 256,
            batch_size: 1,
            hidden_size: 5120,
            mixer_input_size: 6144,
            intermediate_size: 17408,
            module_handle: 1,
            source_bytes: 1,
            source_sha256: [1; 32],
            base_function_handles: [1; 6],
            gate_up_q8_function_handle: 1,
            projection_q8_function_handle: 1,
            projection_q8_residual_function_handle: 1,
            q8_quantize_function_handle: 1,
            residual_rmsnorm_function_handle: 1,
            mixer_payload_device_address: 1,
            gate_payload_device_address: 1,
            up_payload_device_address: 1,
            down_payload_device_address: 1,
            current_device_address: 1,
            mixer_input_device_address: 1,
            mixer_after_device_address: 1,
            post_norm_device_address: 1,
            ffn_input_device_address: 1,
            activated_device_address: 1,
            output_device_address: 1,
            q8_values_device_address: 1,
            q8_scales_device_address: 1,
            q8_capacity_values: 17408,
            stream_address: 0,
            epsilon: 1.0e-6,
            residual_scale: 1.0,
            reserved_u32: [0; 2],
            reserved: [0; 8],
        }
    }

    #[test]
    fn contract_accepts_exact_pb1_q4_tail() {
        assert!(call().is_well_formed());
    }

    #[test]
    fn contract_rejects_missing_norm_or_bad_geometry() {
        let mut value = call();
        value.residual_rmsnorm_function_handle = 0;
        assert!(!value.is_well_formed());
        value = call();
        value.mixer_input_size = 6143;
        assert!(!value.is_well_formed());
    }
}
