//! Stable private ABI for a persistent Q4 Qwen3.5 PB1 full-attention block session.

use std::ffi::c_void;
use std::mem::size_of;

pub const Q4_FULL_BLOCK_SESSION_ABI_V1: u32 = 1;
pub const Q4_FULL_BLOCK_SESSION_CAP_PB1_Q4_Q8: u64 = 1;
pub const Q4_FULL_BLOCK_SESSION_CAP_GROUPED_QKV: u64 = 1 << 1;
pub const Q4_FULL_BLOCK_SESSION_CAP_WARP24_ATTENTION: u64 = 1 << 2;
pub const Q4_FULL_BLOCK_SESSION_CAP_SOURCE_ORDER_ATTENTION: u64 = 1 << 3;
pub const Q4_FULL_BLOCK_SESSION_CAP_GROUPED_Q4_Q8_ATTENTION: u64 = 1 << 4;
pub const Q4_FULL_BLOCK_SESSION_CAP_FUSED_APPEND_SOURCE_ORDER_ATTENTION: u64 = 1 << 5;
pub const Q4_FULL_BLOCK_SESSION_CAP_GROUPED_QUERY_ATTENTION: u64 = 1 << 6;
pub const Q4_FULL_BLOCK_SESSION_CAP_PRIMARY_BF16_KV: u64 = 1 << 7;
pub const Q4_FULL_BLOCK_SESSION_CAPABILITIES: u64 = Q4_FULL_BLOCK_SESSION_CAP_PB1_Q4_Q8
    | Q4_FULL_BLOCK_SESSION_CAP_GROUPED_QKV
    | Q4_FULL_BLOCK_SESSION_CAP_WARP24_ATTENTION
    | Q4_FULL_BLOCK_SESSION_CAP_SOURCE_ORDER_ATTENTION
    | Q4_FULL_BLOCK_SESSION_CAP_GROUPED_Q4_Q8_ATTENTION
    | Q4_FULL_BLOCK_SESSION_CAP_FUSED_APPEND_SOURCE_ORDER_ATTENTION
    | Q4_FULL_BLOCK_SESSION_CAP_GROUPED_QUERY_ATTENTION;
pub const Q4_FULL_BLOCK_SESSION_STATUS_OK: i32 = 0;
pub const Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const Q4_FULL_BLOCK_SESSION_STATUS_NOT_APPLICABLE: i32 = -2;
pub const Q4_FULL_BLOCK_SESSION_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Q4FullBlockSessionHandleV1 = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4FullBlockSessionCreateV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_source: u32,
    pub projection_threads: u32,
    pub attention_threads: u32,
    pub block_ordinal: u32,
    pub attention_input_mode: u32,
    pub reserved_u32: u32,
    pub cache_rows: u64,
    pub cache_capacity_rows: u64,
    pub hidden_size: u64,
    pub query_size: u64,
    pub kv_size: u64,
    pub value_size: u64,
    pub intermediate_size: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rope_dim: u64,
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
    pub append_kv_function_handle: u64,
    pub attention_function_handle: u64,
    pub fused_append_attention_function_handle: u64,
    pub q_norm_device_address: u64,
    pub k_norm_device_address: u64,
    pub k_cache_device_address: u64,
    pub v_cache_device_address: u64,
    pub post_norm_device_address: u64,
    pub q8_values_device_address: u64,
    pub q8_scales_device_address: u64,
    pub q8_capacity_values: u64,
    pub stream_address: u64,
    pub rope_theta: f32,
    pub epsilon: f32,
    pub residual_scale: f32,
    pub reserved_f32: f32,
    pub projection_q4_batch_warp_tile4_function_handle: u64,
    pub projection_q4_batch_warp_tile8_function_handle: u64,
    pub reserved: [u64; 1],
}

impl Q4FullBlockSessionCreateV1 {
    /// The reserved V1 word now admits an additive grouped-query geometry.
    /// Zero retains the original one-query-head-per-CTA contract.
    pub fn attention_group_heads(&self) -> Option<u32> {
        if self.reserved_u32 & !0x103 != 0 {
            return None;
        }
        match self.reserved_u32 & 0xff {
            0 | 1 => Some(1),
            2 | 3 => Some(self.reserved_u32 & 0xff),
            _ => None,
        }
    }

    pub fn kv_dtype(&self) -> crate::kv_cache_dtype::KvCacheDtype {
        if self.reserved_u32 & 0x100 != 0 {
            crate::kv_cache_dtype::KvCacheDtype::Bf16
        } else {
            crate::kv_cache_dtype::KvCacheDtype::F32
        }
    }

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
        self.abi_version == Q4_FULL_BLOCK_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.block_ordinal < 64
            && crate::q4_linear_block_session_contract::q4_attention_input_mode_is_valid(
                self.attention_input_mode,
            )
            && self.attention_group_heads().is_some()
            && self.cache_rows < self.cache_capacity_rows
            && self.cache_capacity_rows <= 65_536
            && self.hidden_size == 5_120
            && self.query_size == 12_288
            && self.kv_size == 1_024
            && self.value_size == 6_144
            && self.intermediate_size == 17_408
            && self.heads == 24
            && self.kv_heads == 4
            && self.head_dim == 256
            && self.rope_dim == 64
            && (32..=1024).contains(&self.projection_threads)
            && self.projection_threads % 32 == 0
            && match self.attention_group_heads() {
                Some(1) => matches!(self.attention_threads, 256 | 768),
                Some(2 | 3) => self.attention_threads == 256,
                _ => false,
            }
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
                self.append_kv_function_handle,
                self.attention_function_handle,
                self.fused_append_attention_function_handle,
                self.q_norm_device_address,
                self.k_norm_device_address,
                self.k_cache_device_address,
                self.v_cache_device_address,
                self.post_norm_device_address,
                self.q8_values_device_address,
                self.q8_scales_device_address,
                self.stream_address,
            ]
            .iter()
            .all(|value| *value != 0)
            && self.q8_capacity_values >= self.intermediate_size
            && self.rope_theta.is_finite()
            && self.rope_theta > 0.0
            && self.epsilon.to_bits() == 1.0e-6f32.to_bits()
            && self.residual_scale.is_finite()
            && self.reserved_f32 == 0.0
            && self.body_variant_code().is_some()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4FullBlockSessionExecuteV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub execution_mode: u32,
    pub expected_cache_rows: u64,
    pub state_identity_sha256: [u8; 32],
    pub attention_payload_device_addresses: [u64; 3],
    pub mixer_payload_device_address: u64,
    pub gate_payload_device_address: u64,
    pub up_payload_device_address: u64,
    pub down_payload_device_address: u64,
    pub attention_input_device_address: u64,
    pub qkv_output_device_address: u64,
    pub attention_core_output_device_address: u64,
    pub current_device_address: u64,
    pub mixer_after_device_address: u64,
    pub ffn_input_device_address: u64,
    pub gate_up_device_address: u64,
    pub activated_device_address: u64,
    pub output_device_address: u64,
    pub reserved: [u64; 8],
}

impl Q4FullBlockSessionExecuteV1 {
    pub fn q8_activation_ready(&self) -> bool {
        self.reserved[0] == 1
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_FULL_BLOCK_SESSION_ABI_V1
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
pub struct Q4FullBlockSessionResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub launch_count: u32,
    pub execution_ordinal: u64,
    pub cache_rows_after: u64,
    pub elapsed_us: u64,
    pub attention_projection_elapsed_us: u64,
    pub append_elapsed_us: u64,
    pub attention_core_elapsed_us: u64,
    pub tail_elapsed_us: u64,
    pub host_stage_returns_avoided: u32,
    pub static_plan_reuses: u32,
    pub reserved: [u64; 8],
}

impl Q4FullBlockSessionResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: Q4_FULL_BLOCK_SESSION_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: Q4_FULL_BLOCK_SESSION_STATUS_INVALID_ARGUMENT,
            launch_count: 0,
            execution_ordinal: 0,
            cache_rows_after: 0,
            elapsed_us: 0,
            attention_projection_elapsed_us: 0,
            append_elapsed_us: 0,
            attention_core_elapsed_us: 0,
            tail_elapsed_us: 0,
            host_stage_returns_avoided: 0,
            static_plan_reuses: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_FULL_BLOCK_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.reserved == [0; 8]
    }
}

pub type Q4FullBlockSessionCreateFnV1 = unsafe extern "C" fn(
    request: *const Q4FullBlockSessionCreateV1,
    session_out: *mut Q4FullBlockSessionHandleV1,
) -> i32;
pub type Q4FullBlockSessionExecuteFnV1 = unsafe extern "C" fn(
    session: Q4FullBlockSessionHandleV1,
    request: *const Q4FullBlockSessionExecuteV1,
    result: *mut Q4FullBlockSessionResultV1,
) -> i32;
pub type Q4FullBlockSessionDestroyFnV1 = unsafe extern "C" fn(session: Q4FullBlockSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4FullBlockSessionComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Q4FullBlockSessionCreateFnV1>,
    pub execute_session: Option<Q4FullBlockSessionExecuteFnV1>,
    pub destroy_session: Option<Q4FullBlockSessionDestroyFnV1>,
    pub reserved: [u64; 8],
}

impl Q4FullBlockSessionComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == Q4_FULL_BLOCK_SESSION_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags & Q4_FULL_BLOCK_SESSION_CAPABILITIES
                == Q4_FULL_BLOCK_SESSION_CAPABILITIES
            && self.capability_flags
                & !(Q4_FULL_BLOCK_SESSION_CAPABILITIES | Q4_FULL_BLOCK_SESSION_CAP_PRIMARY_BF16_KV)
                == 0
            && self.create_session.is_some()
            && self.execute_session.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Q4FullBlockSessionComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Q4FullBlockSessionComponentV1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_bf16_is_explicit_and_unknown_flag_bits_fail() {
        let mut value = create();
        value.attention_threads = 256;
        value.reserved_u32 = 0x102;
        assert_eq!(value.attention_group_heads(), Some(2));
        assert_eq!(value.kv_dtype(), crate::kv_cache_dtype::KvCacheDtype::Bf16);
        assert!(value.is_well_formed());
        value.reserved_u32 = 0x202;
        assert_eq!(value.attention_group_heads(), None);
    }

    fn create() -> Q4FullBlockSessionCreateV1 {
        Q4FullBlockSessionCreateV1 {
            abi_version: Q4_FULL_BLOCK_SESSION_ABI_V1,
            struct_size: size_of::<Q4FullBlockSessionCreateV1>() as u32,
            module_source: crate::q4_ffn_body_contract::Q4_FFN_BODY_MODULE_SOURCE_BUNDLED,
            projection_threads: 256,
            attention_threads: 768,
            block_ordinal: 3,
            attention_input_mode:
                crate::q4_linear_block_session_contract::Q4_ATTENTION_INPUT_EXACT_F32,
            reserved_u32: 0,
            cache_rows: 4,
            cache_capacity_rows: 128,
            hidden_size: 5_120,
            query_size: 12_288,
            kv_size: 1_024,
            value_size: 6_144,
            intermediate_size: 17_408,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            rope_dim: 64,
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
            append_kv_function_handle: 14,
            attention_function_handle: 15,
            fused_append_attention_function_handle: 16,
            q_norm_device_address: 17,
            k_norm_device_address: 18,
            k_cache_device_address: 19,
            v_cache_device_address: 19,
            post_norm_device_address: 20,
            q8_values_device_address: 21,
            q8_scales_device_address: 22,
            q8_capacity_values: 17_408,
            stream_address: 23,
            rope_theta: 10_000.0,
            epsilon: 1.0e-6,
            residual_scale: 1.0,
            reserved_f32: 0.0,
            projection_q4_batch_warp_tile4_function_handle: 24,
            projection_q4_batch_warp_tile8_function_handle: 25,
            reserved: [0; 1],
        }
    }

    #[test]
    fn exact_full_block_geometry_is_required() {
        assert!(create().is_well_formed());
        let mut value = create();
        value.reserved = [
            crate::q4_q8_body_source::CudaQ4Q8BodyVariant::Pb1VectorHeadersMmvqFfnMixerAttention4x128
                .code() as u64,
        ];
        assert_eq!(value.body_variant_code(), Some(10));
        assert!(value.is_well_formed());
        value.reserved = [u64::MAX];
        assert_eq!(value.body_variant_code(), None);
        assert!(!value.is_well_formed());
        value = create();
        value.attention_threads = 256;
        assert!(value.is_well_formed());
        value.reserved_u32 = 2;
        assert_eq!(value.attention_group_heads(), Some(2));
        assert!(value.is_well_formed());
        value.reserved_u32 = 3;
        assert_eq!(value.attention_group_heads(), Some(3));
        assert!(value.is_well_formed());
        value.attention_threads = 768;
        assert!(!value.is_well_formed());
        value.reserved_u32 = 4;
        assert_eq!(value.attention_group_heads(), None);
        assert!(!value.is_well_formed());
        value = create();
        value.attention_threads = 512;
        assert!(!value.is_well_formed());
        value = create();
        value.cache_capacity_rows = value.cache_rows;
        assert!(!value.is_well_formed());
    }
}
