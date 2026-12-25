//! Stable private ABI for a persistent Q4 Qwen3.5 PB1 linear-block session.

use std::ffi::c_void;
use std::mem::size_of;

pub const Q4_LINEAR_BLOCK_SESSION_ABI_V1: u32 = 1;
pub const Q4_LINEAR_BLOCK_SESSION_CAP_PB1_Q4_Q8: u64 = 1;
pub const Q4_LINEAR_BLOCK_SESSION_CAP_DIRECT_Q4_ATTENTION: u64 = 1 << 1;
pub const Q4_LINEAR_BLOCK_SESSION_CAP_GROUPED_Q4_ATTENTION: u64 = 1 << 2;
pub const Q4_LINEAR_BLOCK_SESSION_CAP_EXACT_CACHED_RECURRENCE: u64 = 1 << 3;
pub const Q4_LINEAR_BLOCK_SESSION_CAP_GROUPED_Q4_Q8_ATTENTION: u64 = 1 << 4;
pub const Q4_LINEAR_BLOCK_SESSION_CAPABILITIES: u64 = Q4_LINEAR_BLOCK_SESSION_CAP_PB1_Q4_Q8
    | Q4_LINEAR_BLOCK_SESSION_CAP_DIRECT_Q4_ATTENTION
    | Q4_LINEAR_BLOCK_SESSION_CAP_GROUPED_Q4_ATTENTION
    | Q4_LINEAR_BLOCK_SESSION_CAP_EXACT_CACHED_RECURRENCE
    | Q4_LINEAR_BLOCK_SESSION_CAP_GROUPED_Q4_Q8_ATTENTION;
pub const Q4_ATTENTION_INPUT_EXACT_F32: u32 = 0;
pub const Q4_ATTENTION_INPUT_GROUPED_Q8: u32 = 1;

pub fn q4_attention_input_mode_is_valid(mode: u32) -> bool {
    matches!(
        mode,
        Q4_ATTENTION_INPUT_EXACT_F32 | Q4_ATTENTION_INPUT_GROUPED_Q8
    )
}
pub const Q4_LINEAR_BLOCK_SESSION_STATUS_OK: i32 = 0;
pub const Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q4_LINEAR_BLOCK_SESSION_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_LINEAR_BLOCK_SESSION_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Q4LinearBlockSessionHandleV1 = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4LinearBlockSessionCreateV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_source: u32,
    pub threads: u32,
    pub block_ordinal: u32,
    pub direct_ssm_a: u32,
    pub fast_silu: u32,
    pub attention_input_mode: u32,
    pub cache_rows: u64,
    pub hidden_size: u64,
    pub qkv_size: u64,
    pub value_size: u64,
    pub intermediate_size: u64,
    pub num_k_heads: u64,
    pub num_v_heads: u64,
    pub head_k_dim: u64,
    pub head_v_dim: u64,
    pub conv_kernel: u64,
    pub module_handle: u64,
    pub source_bytes: u64,
    pub source_sha256: [u8; 32],
    pub state_identity_sha256: [u8; 32],
    pub base_function_handles: [u64; 6],
    pub gate_up_f32_function_handle: u64,
    pub gate_up_q8_function_handle: u64,
    pub projection_q8_function_handle: u64,
    pub projection_q8_residual_function_handle: u64,
    pub q8_quantize_function_handle: u64,
    pub projection_q4_warp_row_function_handle: u64,
    pub projection_q4_grouped_fixed4_function_handle: u64,
    pub projection_q4_q8_grouped_fixed4_function_handle: u64,
    pub ffn_activation_function_handle: u64,
    pub rms_norm_function_handle: u64,
    pub residual_rmsnorm_function_handle: u64,
    pub residual_rmsnorm_q8_function_handle: u64,
    pub residual_add_function_handle: u64,
    pub conv_silu_qk_norm_function_handle: u64,
    pub recurrent_function_handle: u64,
    pub cached_recurrent_function_handle: u64,
    pub cached_recurrent_finalize_function_handle: u64,
    pub conv_tail_device_address: u64,
    pub recurrent_state_device_address: u64,
    pub conv_device_address: u64,
    pub a_state_device_address: u64,
    pub dt_bias_device_address: u64,
    pub linear_norm_device_address: u64,
    pub post_norm_device_address: u64,
    pub q8_values_device_address: u64,
    pub q8_scales_device_address: u64,
    pub q8_capacity_values: u64,
    pub stream_address: u64,
    pub epsilon: f32,
    pub residual_scale: f32,
    pub projection_q4_batch_warp_tile4_function_handle: u64,
    pub projection_q4_batch_warp_tile8_function_handle: u64,
    pub reserved: [u64; 1],
}

impl Q4LinearBlockSessionCreateV1 {
    pub fn body_variant_code(&self) -> Option<u32> {
        u32::try_from(self.reserved[0]).ok().filter(|code| {
            crate::q4_q8_body_source::CudaQ4Q8BodyVariant::from_code(*code).is_some()
        })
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
        let key_size = self.num_k_heads.checked_mul(self.head_k_dim);
        let expected_qkv = key_size
            .and_then(|value| value.checked_mul(2))
            .and_then(|value| value.checked_add(self.value_size));
        let expected_value = self.num_v_heads.checked_mul(self.head_v_dim);
        let required_scratch = self.hidden_size.max(self.intermediate_size);
        self.abi_version == Q4_LINEAR_BLOCK_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_ordinal < 64
            && self.direct_ssm_a <= 1
            && self.fast_silu <= 1
            && q4_attention_input_mode_is_valid(self.attention_input_mode)
            && self.hidden_size == 5_120
            && self.qkv_size == 10_240
            && self.value_size == 6_144
            && self.intermediate_size == 17_408
            && self.num_k_heads == 16
            && self.num_v_heads == 48
            && self.head_k_dim == 128
            && self.head_v_dim == 128
            && self.conv_kernel == 4
            && expected_qkv == Some(self.qkv_size)
            && expected_value == Some(self.value_size)
            && (32..=1024).contains(&self.threads)
            && self.threads % 32 == 0
            && self.module_handle != 0
            && source_attested
            && self.state_identity_sha256 != [0; 32]
            && self.base_function_handles.iter().all(|handle| *handle != 0)
            && [
                self.gate_up_f32_function_handle,
                self.gate_up_q8_function_handle,
                self.projection_q8_function_handle,
                self.projection_q8_residual_function_handle,
                self.q8_quantize_function_handle,
                self.projection_q4_warp_row_function_handle,
                self.projection_q4_grouped_fixed4_function_handle,
                self.projection_q4_q8_grouped_fixed4_function_handle,
                self.projection_q4_batch_warp_tile4_function_handle,
                self.projection_q4_batch_warp_tile8_function_handle,
                self.ffn_activation_function_handle,
                self.rms_norm_function_handle,
                self.residual_rmsnorm_function_handle,
                self.residual_add_function_handle,
                self.conv_silu_qk_norm_function_handle,
                self.recurrent_function_handle,
                self.cached_recurrent_function_handle,
                self.conv_tail_device_address,
                self.recurrent_state_device_address,
                self.conv_device_address,
                self.a_state_device_address,
                self.dt_bias_device_address,
                self.linear_norm_device_address,
                self.post_norm_device_address,
                self.q8_values_device_address,
                self.q8_scales_device_address,
            ]
            .iter()
            .all(|value| *value != 0)
            && self.q8_capacity_values >= required_scratch
            && self.epsilon.is_finite()
            && self.epsilon > 0.0
            && self.residual_scale.is_finite()
            && match self.body_variant_code() {
                Some(code)
                    if code
                        == crate::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                            .code() =>
                {
                    self.cached_recurrent_finalize_function_handle != 0
                }
                Some(_) => self.cached_recurrent_finalize_function_handle == 0,
                None => false,
            }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4LinearBlockSessionExecuteV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub execution_mode: u32,
    pub expected_cache_rows: u64,
    pub state_identity_sha256: [u8; 32],
    pub attention_payload_device_addresses: [u64; 4],
    pub mixer_payload_device_address: u64,
    pub gate_payload_device_address: u64,
    pub up_payload_device_address: u64,
    pub down_payload_device_address: u64,
    pub attention_input_device_address: u64,
    pub qkv_output_device_address: u64,
    pub z_output_device_address: u64,
    pub alpha_output_device_address: u64,
    pub beta_output_device_address: u64,
    pub attention_core_output_device_address: u64,
    pub current_device_address: u64,
    pub mixer_after_device_address: u64,
    pub ffn_input_device_address: u64,
    pub gate_up_device_address: u64,
    pub activated_device_address: u64,
    pub output_device_address: u64,
    pub reserved: [u64; 8],
}

impl Q4LinearBlockSessionExecuteV1 {
    pub fn q8_activation_ready(&self) -> bool {
        self.reserved[0] == 1
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_LINEAR_BLOCK_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_ordinal < 64
            && crate::q4_block_tail_session_contract::q4_block_execution_mode_is_valid(
                self.execution_mode,
            )
            && self.state_identity_sha256 != [0; 32]
            && self
                .attention_payload_device_addresses
                .iter()
                .all(|address| *address != 0)
            && [
                self.mixer_payload_device_address,
                self.gate_payload_device_address,
                self.up_payload_device_address,
                self.down_payload_device_address,
                self.attention_input_device_address,
                self.qkv_output_device_address,
                self.z_output_device_address,
                self.alpha_output_device_address,
                self.beta_output_device_address,
                self.attention_core_output_device_address,
                self.current_device_address,
                self.mixer_after_device_address,
                self.ffn_input_device_address,
                self.gate_up_device_address,
                self.activated_device_address,
                self.output_device_address,
            ]
            .iter()
            .all(|address| *address != 0)
            && self.reserved[0] <= 1
            && self.reserved[1..].iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4LinearBlockSessionResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub execution_ordinal: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub attention_projection_elapsed_us: u64,
    pub attention_projection_quantize_us: u64,
    pub attention_core_elapsed_us: u64,
    pub tail_elapsed_us: u64,
    pub host_stage_returns_avoided: u32,
    pub static_plan_reuses: u32,
    pub reserved: [u64; 8],
}

impl Q4LinearBlockSessionResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_LINEAR_BLOCK_SESSION_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_LINEAR_BLOCK_SESSION_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            execution_ordinal: 0,
            cache_rows_after: 0,
            elapsed_us: 0,
            attention_projection_elapsed_us: 0,
            attention_projection_quantize_us: 0,
            attention_core_elapsed_us: 0,
            tail_elapsed_us: 0,
            host_stage_returns_avoided: 0,
            static_plan_reuses: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_LINEAR_BLOCK_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.reserved == [0; 8]
    }
}

pub type Q4LinearBlockSessionCreateFnV1 = unsafe extern "C" fn(
    request: *const Q4LinearBlockSessionCreateV1,
    session_out: *mut Q4LinearBlockSessionHandleV1,
) -> i32;
pub type Q4LinearBlockSessionExecuteFnV1 = unsafe extern "C" fn(
    session: Q4LinearBlockSessionHandleV1,
    request: *const Q4LinearBlockSessionExecuteV1,
    result: *mut Q4LinearBlockSessionResultV1,
) -> i32;
pub type Q4LinearBlockSessionDestroyFnV1 =
    unsafe extern "C" fn(session: Q4LinearBlockSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4LinearBlockSessionComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Q4LinearBlockSessionCreateFnV1>,
    pub execute_session: Option<Q4LinearBlockSessionExecuteFnV1>,
    pub destroy_session: Option<Q4LinearBlockSessionDestroyFnV1>,
    pub reserved: [u64; 8],
}

impl Q4LinearBlockSessionComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_LINEAR_BLOCK_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == Q4_LINEAR_BLOCK_SESSION_CAPABILITIES
            && self.create_session.is_some()
            && self.execute_session.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q4LinearBlockSessionComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q4LinearBlockSessionComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    fn create() -> Q4LinearBlockSessionCreateV1 {
        Q4LinearBlockSessionCreateV1 {
            abi_version: Q4_LINEAR_BLOCK_SESSION_ABI_V1,
            struct_size: size_of::<Q4LinearBlockSessionCreateV1>() as u32,
            module_source: crate::q4_ffn_body_contract::Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
            threads: 256,
            block_ordinal: 1,
            direct_ssm_a: 0,
            fast_silu: 0,
            attention_input_mode: Q4_ATTENTION_INPUT_EXACT_F32,
            cache_rows: 4,
            hidden_size: 5_120,
            qkv_size: 10_240,
            value_size: 6_144,
            intermediate_size: 17_408,
            num_k_heads: 16,
            num_v_heads: 48,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel: 4,
            module_handle: 1,
            source_bytes: 1,
            source_sha256: [1; 32],
            state_identity_sha256: [2; 32],
            base_function_handles: [3; 6],
            gate_up_f32_function_handle: 4,
            gate_up_q8_function_handle: 4,
            projection_q8_function_handle: 5,
            projection_q8_residual_function_handle: 6,
            q8_quantize_function_handle: 7,
            projection_q4_warp_row_function_handle: 8,
            projection_q4_grouped_fixed4_function_handle: 9,
            projection_q4_q8_grouped_fixed4_function_handle: 10,
            ffn_activation_function_handle: 10,
            rms_norm_function_handle: 11,
            residual_rmsnorm_function_handle: 12,
            residual_rmsnorm_q8_function_handle: 0,
            residual_add_function_handle: 13,
            conv_silu_qk_norm_function_handle: 14,
            recurrent_function_handle: 15,
            cached_recurrent_function_handle: 16,
            cached_recurrent_finalize_function_handle: 0,
            conv_tail_device_address: 17,
            recurrent_state_device_address: 18,
            conv_device_address: 19,
            a_state_device_address: 20,
            dt_bias_device_address: 21,
            linear_norm_device_address: 22,
            post_norm_device_address: 23,
            q8_values_device_address: 23,
            q8_scales_device_address: 24,
            q8_capacity_values: 17_408,
            stream_address: 0,
            epsilon: 1.0e-6,
            residual_scale: 1.0,
            projection_q4_batch_warp_tile4_function_handle: 25,
            projection_q4_batch_warp_tile8_function_handle: 26,
            reserved: [0; 1],
        }
    }

    #[test]
    fn exact_session_identity_and_geometry_are_required() {
        assert!(create().is_well_formed());
        let mut value = create();
        value.reserved = [
            crate::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                .code() as u64,
        ];
        assert_eq!(value.body_variant_code(), Some(10));
        assert!(value.is_well_formed());
        value.reserved = [u32::MAX as u64];
        assert_eq!(value.body_variant_code(), None);
        assert!(!value.is_well_formed());
        value = create();
        value.state_identity_sha256 = [0; 32];
        assert!(!value.is_well_formed());
        value = create();
        value.value_size = 6_143;
        assert!(!value.is_well_formed());
        value = create();
        value.reserved = [
            crate::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttentionPromptVectorTile4FusedNormQ8RecurrentSplit64
                .code() as u64,
        ];
        assert!(!value.is_well_formed());
        value.cached_recurrent_finalize_function_handle = 27;
        assert!(value.is_well_formed());
    }
}
