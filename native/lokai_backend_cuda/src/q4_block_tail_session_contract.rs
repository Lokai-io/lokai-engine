//! Stable private ABI for a persistent Q4 cached-decode block-tail session.

use std::ffi::c_void;
use std::mem::size_of;

pub const Q4_BLOCK_TAIL_SESSION_ABI_V1: u32 = 1;
pub const Q4_BLOCK_TAIL_SESSION_CAP_PB1_Q4_Q8: u64 = 1;
pub const Q4_BLOCK_TAIL_SESSION_STATUS_OK: i32 = 0;
pub const Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q4_BLOCK_TAIL_SESSION_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_BLOCK_TAIL_SESSION_STATUS_EXECUTION_FAILED: i32 = -3;
pub const Q4_BLOCK_EXECUTION_CACHED_Q8: u32 = 0;
pub const Q4_BLOCK_EXECUTION_EXACT_PREFILL_F32: u32 = 1;
pub const Q4_BLOCK_EXECUTION_EXACT_CACHED_F32: u32 = 2;

pub fn q4_block_execution_mode_is_valid(mode: u32) -> bool {
    matches!(
        mode,
        Q4_BLOCK_EXECUTION_CACHED_Q8
            | Q4_BLOCK_EXECUTION_EXACT_PREFILL_F32
            | Q4_BLOCK_EXECUTION_EXACT_CACHED_F32
    )
}

pub fn q4_block_execution_mode_is_exact_f32(mode: u32) -> bool {
    matches!(
        mode,
        Q4_BLOCK_EXECUTION_EXACT_PREFILL_F32 | Q4_BLOCK_EXECUTION_EXACT_CACHED_F32
    )
}

pub type Q4BlockTailSessionHandleV1 = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4BlockTailSessionCreateV1 {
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
    pub gate_up_f32_function_handle: u64,
    pub gate_up_q8_function_handle: u64,
    pub projection_q8_function_handle: u64,
    pub projection_q8_residual_function_handle: u64,
    pub q8_quantize_function_handle: u64,
    pub projection_q4_warp_row_function_handle: u64,
    pub ffn_activation_function_handle: u64,
    pub rms_norm_function_handle: u64,
    pub residual_rmsnorm_function_handle: u64,
    pub residual_rmsnorm_q8_function_handle: u64,
    pub residual_add_function_handle: u64,
    pub q8_values_device_address: u64,
    pub q8_scales_device_address: u64,
    pub q8_capacity_values: u64,
    pub stream_address: u64,
    pub epsilon: f32,
    pub residual_scale: f32,
    pub reserved_u32: [u32; 2],
    pub projection_q4_batch_warp_tile4_function_handle: u64,
    pub projection_q4_batch_warp_tile8_function_handle: u64,
    pub reserved: [u64; 4],
}

impl Q4BlockTailSessionCreateV1 {
    pub fn body_variant_code(&self) -> Option<u32> {
        crate::q4_q8_body_source::CudaQ4Q8BodyVariant::from_code(self.reserved_u32[0])
            .map(|variant| variant.code())
            .filter(|_| self.reserved_u32[1] == 0)
    }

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
        self.abi_version == Q4_BLOCK_TAIL_SESSION_ABI_V1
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
            && self.gate_up_f32_function_handle != 0
            && self.gate_up_q8_function_handle != 0
            && self.projection_q8_function_handle != 0
            && self.projection_q8_residual_function_handle != 0
            && self.q8_quantize_function_handle != 0
            && self.projection_q4_warp_row_function_handle != 0
            && self.projection_q4_batch_warp_tile4_function_handle != 0
            && self.projection_q4_batch_warp_tile8_function_handle != 0
            && self.ffn_activation_function_handle != 0
            && self.rms_norm_function_handle != 0
            && self.residual_rmsnorm_function_handle != 0
            && self.residual_add_function_handle != 0
            && self.q8_values_device_address != 0
            && self.q8_scales_device_address != 0
            && required_scratch.is_some_and(|required| self.q8_capacity_values >= required)
            && self.epsilon.is_finite()
            && self.epsilon > 0.0
            && self.residual_scale.is_finite()
            && self.body_variant_code().is_some()
            && self.reserved == [0; 4]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4BlockTailSessionExecuteV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub mixer_payload_device_address: u64,
    pub gate_payload_device_address: u64,
    pub up_payload_device_address: u64,
    pub down_payload_device_address: u64,
    pub current_device_address: u64,
    pub mixer_input_device_address: u64,
    pub mixer_after_device_address: u64,
    pub post_norm_device_address: u64,
    pub ffn_input_device_address: u64,
    pub gate_up_device_address: u64,
    pub activated_device_address: u64,
    pub output_device_address: u64,
    pub execution_mode: u32,
    pub reserved_u32: u32,
    pub reserved: [u64; 7],
}

impl Q4BlockTailSessionExecuteV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_BLOCK_TAIL_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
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
                self.gate_up_device_address,
                self.activated_device_address,
                self.output_device_address,
            ]
            .iter()
            .all(|address| *address != 0)
            && q4_block_execution_mode_is_valid(self.execution_mode)
            && self.reserved_u32 == 0
            && self.reserved == [0; 7]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4BlockTailSessionResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub execution_ordinal: u64,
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
    pub static_plan_reuses: u32,
    pub reserved_u32: u32,
    pub reserved: [u64; 8],
}

impl Q4BlockTailSessionResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_BLOCK_TAIL_SESSION_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_BLOCK_TAIL_SESSION_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            execution_ordinal: 0,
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
            static_plan_reuses: 0,
            reserved_u32: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_BLOCK_TAIL_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.down_residual_fused <= 1
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
    }
}

pub type Q4BlockTailSessionCreateFnV1 = unsafe extern "C" fn(
    request: *const Q4BlockTailSessionCreateV1,
    session_out: *mut Q4BlockTailSessionHandleV1,
) -> i32;
pub type Q4BlockTailSessionExecuteFnV1 = unsafe extern "C" fn(
    session: Q4BlockTailSessionHandleV1,
    request: *const Q4BlockTailSessionExecuteV1,
    result: *mut Q4BlockTailSessionResultV1,
) -> i32;
pub type Q4BlockTailSessionDestroyFnV1 = unsafe extern "C" fn(session: Q4BlockTailSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4BlockTailSessionComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Q4BlockTailSessionCreateFnV1>,
    pub execute_session: Option<Q4BlockTailSessionExecuteFnV1>,
    pub destroy_session: Option<Q4BlockTailSessionDestroyFnV1>,
    pub reserved: [u64; 8],
}

impl Q4BlockTailSessionComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_BLOCK_TAIL_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q4_BLOCK_TAIL_SESSION_CAP_PB1_Q4_Q8
            && self.create_session.is_some()
            && self.execute_session.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q4BlockTailSessionComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q4BlockTailSessionComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn create() -> Q4BlockTailSessionCreateV1 {
        Q4BlockTailSessionCreateV1 {
            abi_version: Q4_BLOCK_TAIL_SESSION_ABI_V1,
            struct_size: size_of::<Q4BlockTailSessionCreateV1>() as u32,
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
            gate_up_f32_function_handle: 1,
            gate_up_q8_function_handle: 1,
            projection_q8_function_handle: 1,
            projection_q8_residual_function_handle: 1,
            q8_quantize_function_handle: 1,
            projection_q4_warp_row_function_handle: 1,
            ffn_activation_function_handle: 1,
            rms_norm_function_handle: 1,
            residual_rmsnorm_function_handle: 1,
            residual_rmsnorm_q8_function_handle: 0,
            residual_add_function_handle: 1,
            q8_values_device_address: 1,
            q8_scales_device_address: 1,
            q8_capacity_values: 17408,
            stream_address: 0,
            epsilon: 1.0e-6,
            residual_scale: 1.0,
            reserved_u32: [0; 2],
            projection_q4_batch_warp_tile4_function_handle: 1,
            projection_q4_batch_warp_tile8_function_handle: 1,
            reserved: [0; 4],
        }
    }

    #[test]
    fn session_create_accepts_default_stream_and_exact_geometry() {
        assert!(create().is_well_formed());
        let mut value = create();
        value.reserved_u32 = [
            crate::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                .code(),
            0,
        ];
        assert_eq!(value.body_variant_code(), Some(10));
        assert!(value.is_well_formed());
        value.reserved_u32 = [u32::MAX, 0];
        assert_eq!(value.body_variant_code(), None);
        assert!(!value.is_well_formed());
    }

    #[test]
    fn session_create_rejects_missing_scratch_or_source_attestation() {
        let mut value = create();
        value.q8_values_device_address = 0;
        assert!(!value.is_well_formed());
        value = create();
        value.source_sha256 = [0; 32];
        assert!(!value.is_well_formed());
    }
}
