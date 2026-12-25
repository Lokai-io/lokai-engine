//! Stable private ABI for independently linked Flux CUDA body sessions.
//!
//! Device addresses are process-local borrowed leases. They must never enter
//! Phase A plans, persisted receipts, or cross-process messages.

use std::ffi::c_void;
use std::mem::size_of;

pub const FLUX_JOINT_BODY_COMPONENT_ABI_V1: u32 = 1;
pub const FLUX_JOINT_BODY_COMPONENT_STATUS_OK: i32 = 0;
pub const FLUX_JOINT_BODY_COMPONENT_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const FLUX_JOINT_BODY_COMPONENT_STATUS_ABI_MISMATCH: i32 = -2;
pub const FLUX_JOINT_BODY_COMPONENT_STATUS_EXECUTION_FAILED: i32 = -3;

pub const FLUX_JOINT_BODY_COMPONENT_CAP_SESSION_STREAM: u64 = 1 << 0;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_RESIDUAL_COMMIT_F32: u64 = 1 << 1;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_DEFERRED_COMPLETION: u64 = 1 << 2;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_EXACT_RECEIPT: u64 = 1 << 3;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_BF16_PROJECTION_F32: u64 = 1 << 4;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_FFN_GATED_RESIDUAL: u64 = 1 << 5;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_VERIFIED_FFN_SOURCE: u64 = 1 << 6;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_BORROWED_F32_FFN_SOURCE: u64 = 1 << 7;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_BORROWED_F32_NORM_FFN: u64 = 1 << 8;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_BORROWED_F32_POST_ATTENTION_BODY: u64 = 1 << 9;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_BORROWED_F32_JOINT_ATTENTION: u64 = 1 << 10;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_RESIDENT_JOINT_ATTENTION_LEASE: u64 = 1 << 11;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_RESIDENT_PROJECTED_ATTENTION: u64 = 1 << 12;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_STREAMED_BF16_PROJECTED_ATTENTION: u64 = 1 << 13;
pub const FLUX_JOINT_BODY_COMPONENT_CAP_MANAGED_BF16_PROJECTED_ATTENTION: u64 = 1 << 14;
pub const FLUX_JOINT_BODY_COMPONENT_CAPABILITIES: u64 = FLUX_JOINT_BODY_COMPONENT_CAP_SESSION_STREAM
    | FLUX_JOINT_BODY_COMPONENT_CAP_RESIDUAL_COMMIT_F32
    | FLUX_JOINT_BODY_COMPONENT_CAP_DEFERRED_COMPLETION
    | FLUX_JOINT_BODY_COMPONENT_CAP_EXACT_RECEIPT
    | FLUX_JOINT_BODY_COMPONENT_CAP_BF16_PROJECTION_F32
    | FLUX_JOINT_BODY_COMPONENT_CAP_FFN_GATED_RESIDUAL
    | FLUX_JOINT_BODY_COMPONENT_CAP_VERIFIED_FFN_SOURCE
    | FLUX_JOINT_BODY_COMPONENT_CAP_BORROWED_F32_FFN_SOURCE
    | FLUX_JOINT_BODY_COMPONENT_CAP_BORROWED_F32_NORM_FFN
    | FLUX_JOINT_BODY_COMPONENT_CAP_BORROWED_F32_POST_ATTENTION_BODY
    | FLUX_JOINT_BODY_COMPONENT_CAP_BORROWED_F32_JOINT_ATTENTION
    | FLUX_JOINT_BODY_COMPONENT_CAP_RESIDENT_JOINT_ATTENTION_LEASE
    | FLUX_JOINT_BODY_COMPONENT_CAP_RESIDENT_PROJECTED_ATTENTION
    | FLUX_JOINT_BODY_COMPONENT_CAP_STREAMED_BF16_PROJECTED_ATTENTION
    | FLUX_JOINT_BODY_COMPONENT_CAP_MANAGED_BF16_PROJECTED_ATTENTION;

pub const FLUX_JOINT_BODY_SESSION_STREAM_OWNED_NONBLOCKING: u32 = 0;
pub const FLUX_JOINT_BODY_SESSION_STREAM_BORROWED_DEFAULT: u32 = 1;

pub const FLUX_JOINT_FFN_SOURCE_ROLE_IN_WEIGHT: usize = 0;
pub const FLUX_JOINT_FFN_SOURCE_ROLE_IN_BIAS: usize = 1;
pub const FLUX_JOINT_FFN_SOURCE_ROLE_OUT_WEIGHT: usize = 2;
pub const FLUX_JOINT_FFN_SOURCE_ROLE_OUT_BIAS: usize = 3;
pub const FLUX_JOINT_FFN_SOURCE_ROLE_COUNT: usize = 4;

pub type FluxJointBodySessionHandleV1 = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointBodySessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub architecture_ptr: *const u8,
    pub architecture_len: u64,
    pub maximum_resident_ffn_sources: u32,
    pub stream_mode: u32,
    pub maximum_resident_ffn_source_bytes: u64,
    pub reserved: [u64; 6],
}

impl FluxJointBodySessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.architecture_len != 0
            && !self.architecture_ptr.is_null()
            && self.stream_mode <= FLUX_JOINT_BODY_SESSION_STREAM_BORROWED_DEFAULT
            && ((self.maximum_resident_ffn_sources == 0
                && self.maximum_resident_ffn_source_bytes == 0)
                || (self.maximum_resident_ffn_sources != 0
                    && self.maximum_resident_ffn_source_bytes != 0))
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointResidualCommitCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub lhs_device_address: u64,
    pub rhs_device_address: u64,
    pub output_device_address: u64,
    pub element_count: u64,
    pub scale: f32,
    pub synchronize: u32,
    pub reserved: [u64; 8],
}

impl FluxJointResidualCommitCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.lhs_device_address != 0
            && self.rhs_device_address != 0
            && self.output_device_address != 0
            && self.element_count != 0
            && self.scale.is_finite()
            && self.synchronize <= 1
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointBf16ProjectionCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub input_bf16_device_address: u64,
    pub weight_bf16_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub output_size: u64,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointBf16ProjectionCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.input_bf16_device_address != 0
            && self.weight_bf16_device_address != 0
            && self.output_f32_device_address != 0
            && self.rows != 0
            && self.input_size != 0
            && self.output_size != 0
            && self.synchronize <= 1
            && self.reserved0 == 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointFfnGatedResidualCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub affine_input_f32_device_address: u64,
    pub ffn_in_weight_bf16_device_address: u64,
    pub ffn_in_bias_bf16_device_address: u64,
    pub ffn_out_weight_bf16_device_address: u64,
    pub ffn_out_bias_bf16_device_address: u64,
    pub residual_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub affine_input_bf16_scratch_device_address: u64,
    pub hidden_f32_scratch_device_address: u64,
    pub activation_bf16_scratch_device_address: u64,
    pub ffn_out_f32_scratch_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub hidden_size: u64,
    pub gate_rows: u64,
    pub rows_per_gate: u64,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointFfnGatedResidualCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let addresses = [
            self.affine_input_f32_device_address,
            self.ffn_in_weight_bf16_device_address,
            self.ffn_in_bias_bf16_device_address,
            self.ffn_out_weight_bf16_device_address,
            self.ffn_out_bias_bf16_device_address,
            self.residual_f32_device_address,
            self.gate_f32_device_address,
            self.output_f32_device_address,
            self.affine_input_bf16_scratch_device_address,
            self.hidden_f32_scratch_device_address,
            self.activation_bf16_scratch_device_address,
            self.ffn_out_f32_scratch_device_address,
        ];
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && addresses.iter().all(|address| *address != 0)
            && self.rows != 0
            && self.input_size != 0
            && self.hidden_size != 0
            && self.gate_rows != 0
            && self.rows_per_gate != 0
            && self
                .gate_rows
                .checked_mul(self.rows_per_gate)
                .is_some_and(|covered| covered >= self.rows)
            && self.synchronize <= 1
            && self.reserved0 == 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointBorrowedF32FfnCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub affine_input_f32_device_address: u64,
    pub ffn_in_weight_f32_device_address: u64,
    pub ffn_in_bias_f32_device_address: u64,
    pub ffn_out_weight_f32_device_address: u64,
    pub ffn_out_bias_f32_device_address: u64,
    pub residual_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub hidden_f32_scratch_device_address: u64,
    pub activation_f32_scratch_device_address: u64,
    pub ffn_out_f32_scratch_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub hidden_size: u64,
    pub gate_rows: u64,
    pub rows_per_gate: u64,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointBorrowedF32FfnCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let addresses = [
            self.affine_input_f32_device_address,
            self.ffn_in_weight_f32_device_address,
            self.ffn_in_bias_f32_device_address,
            self.ffn_out_weight_f32_device_address,
            self.ffn_out_bias_f32_device_address,
            self.residual_f32_device_address,
            self.gate_f32_device_address,
            self.output_f32_device_address,
            self.hidden_f32_scratch_device_address,
            self.activation_f32_scratch_device_address,
            self.ffn_out_f32_scratch_device_address,
        ];
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && addresses.iter().all(|address| *address != 0)
            && self.rows != 0
            && self.input_size != 0
            && self.hidden_size != 0
            && self.gate_rows != 0
            && self.rows_per_gate != 0
            && self
                .gate_rows
                .checked_mul(self.rows_per_gate)
                .is_some_and(|covered| covered >= self.rows)
            && self.synchronize <= 1
            && self.reserved0 == 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointBorrowedF32NormFfnCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub residual_f32_device_address: u64,
    pub scale_f32_device_address: u64,
    pub shift_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub ffn_in_weight_f32_device_address: u64,
    pub ffn_in_bias_f32_device_address: u64,
    pub ffn_out_weight_f32_device_address: u64,
    pub ffn_out_bias_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub norm_f32_scratch_device_address: u64,
    pub affine_f32_scratch_device_address: u64,
    pub hidden_f32_scratch_device_address: u64,
    pub activation_f32_scratch_device_address: u64,
    pub ffn_out_f32_scratch_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub hidden_size: u64,
    pub mod_rows: u64,
    pub rows_per_mod: u64,
    pub gate_rows: u64,
    pub rows_per_gate: u64,
    pub eps: f32,
    pub synchronize: u32,
    pub reserved: [u64; 8],
}

impl FluxJointBorrowedF32NormFfnCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let addresses = [
            self.residual_f32_device_address,
            self.scale_f32_device_address,
            self.shift_f32_device_address,
            self.gate_f32_device_address,
            self.ffn_in_weight_f32_device_address,
            self.ffn_in_bias_f32_device_address,
            self.ffn_out_weight_f32_device_address,
            self.ffn_out_bias_f32_device_address,
            self.output_f32_device_address,
            self.norm_f32_scratch_device_address,
            self.affine_f32_scratch_device_address,
            self.hidden_f32_scratch_device_address,
            self.activation_f32_scratch_device_address,
            self.ffn_out_f32_scratch_device_address,
        ];
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && addresses.iter().all(|address| *address != 0)
            && self.rows != 0
            && self.input_size != 0
            && self.hidden_size != 0
            && self.mod_rows != 0
            && self.rows_per_mod != 0
            && self
                .mod_rows
                .checked_mul(self.rows_per_mod)
                .is_some_and(|covered| covered >= self.rows)
            && self.gate_rows != 0
            && self.rows_per_gate != 0
            && self
                .gate_rows
                .checked_mul(self.rows_per_gate)
                .is_some_and(|covered| covered >= self.rows)
            && self.eps.is_finite()
            && self.eps > 0.0
            && self.synchronize <= 1
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointBorrowedF32PostAttentionBodyCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub attention_f32_device_address: u64,
    pub residual_f32_device_address: u64,
    pub attention_gate_f32_device_address: u64,
    pub tail_weight_f32_device_address: u64,
    pub tail_bias_f32_device_address: u64,
    pub scale_f32_device_address: u64,
    pub shift_f32_device_address: u64,
    pub ffn_gate_f32_device_address: u64,
    pub ffn_in_weight_f32_device_address: u64,
    pub ffn_in_bias_f32_device_address: u64,
    pub ffn_out_weight_f32_device_address: u64,
    pub ffn_out_bias_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub tail_projected_f32_scratch_device_address: u64,
    pub residual1_f32_scratch_device_address: u64,
    pub norm_f32_scratch_device_address: u64,
    pub affine_f32_scratch_device_address: u64,
    pub hidden_f32_scratch_device_address: u64,
    pub activation_f32_scratch_device_address: u64,
    pub ffn_out_f32_scratch_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub hidden_size: u64,
    pub mod_rows: u64,
    pub rows_per_mod: u64,
    pub attention_gate_rows: u64,
    pub rows_per_attention_gate: u64,
    pub ffn_gate_rows: u64,
    pub rows_per_ffn_gate: u64,
    pub eps: f32,
    pub synchronize: u32,
    pub reserved: [u64; 8],
}

impl FluxJointBorrowedF32PostAttentionBodyCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let addresses = [
            self.attention_f32_device_address,
            self.residual_f32_device_address,
            self.attention_gate_f32_device_address,
            self.tail_weight_f32_device_address,
            self.tail_bias_f32_device_address,
            self.scale_f32_device_address,
            self.shift_f32_device_address,
            self.ffn_gate_f32_device_address,
            self.ffn_in_weight_f32_device_address,
            self.ffn_in_bias_f32_device_address,
            self.ffn_out_weight_f32_device_address,
            self.ffn_out_bias_f32_device_address,
            self.output_f32_device_address,
            self.tail_projected_f32_scratch_device_address,
            self.residual1_f32_scratch_device_address,
            self.norm_f32_scratch_device_address,
            self.affine_f32_scratch_device_address,
            self.hidden_f32_scratch_device_address,
            self.activation_f32_scratch_device_address,
            self.ffn_out_f32_scratch_device_address,
        ];
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && addresses.iter().all(|address| *address != 0)
            && self.rows != 0
            && self.input_size != 0
            && self.hidden_size != 0
            && self.mod_rows != 0
            && self.rows_per_mod != 0
            && self
                .mod_rows
                .checked_mul(self.rows_per_mod)
                .is_some_and(|covered| covered >= self.rows)
            && self.attention_gate_rows != 0
            && self.rows_per_attention_gate != 0
            && self
                .attention_gate_rows
                .checked_mul(self.rows_per_attention_gate)
                .is_some_and(|covered| covered >= self.rows)
            && self.ffn_gate_rows != 0
            && self.rows_per_ffn_gate != 0
            && self
                .ffn_gate_rows
                .checked_mul(self.rows_per_ffn_gate)
                .is_some_and(|covered| covered >= self.rows)
            && self.eps.is_finite()
            && self.eps > 0.0
            && self.synchronize <= 1
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointBorrowedF32JointAttentionCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub context_q_f32_device_address: u64,
    pub context_k_f32_device_address: u64,
    pub context_v_f32_device_address: u64,
    pub image_q_f32_device_address: u64,
    pub image_k_f32_device_address: u64,
    pub image_v_f32_device_address: u64,
    pub context_q_scale_f32_device_address: u64,
    pub context_k_scale_f32_device_address: u64,
    pub image_q_scale_f32_device_address: u64,
    pub image_k_scale_f32_device_address: u64,
    pub context_cos_f32_device_address: u64,
    pub context_sin_f32_device_address: u64,
    pub image_cos_f32_device_address: u64,
    pub image_sin_f32_device_address: u64,
    pub q_rope_f32_scratch_device_address: u64,
    pub k_rope_f32_scratch_device_address: u64,
    pub image_q_rope_f32_scratch_device_address: u64,
    pub image_k_rope_f32_scratch_device_address: u64,
    pub joined_v_f32_scratch_device_address: u64,
    pub output_f32_device_address: u64,
    pub context_rows: u64,
    pub image_rows: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub head_dim: u64,
    pub context_q_scale_rows: u64,
    pub context_k_scale_rows: u64,
    pub image_q_scale_rows: u64,
    pub image_k_scale_rows: u64,
    pub visible_len: u64,
    pub rope_offset: u64,
    pub rot_dim: u64,
    pub eps: f32,
    pub scale: f32,
    pub attention_cap: f32,
    pub use_context_q_scale: u32,
    pub use_context_k_scale: u32,
    pub use_image_q_scale: u32,
    pub use_image_k_scale: u32,
    pub tf32_dot: u32,
    pub block_threads: u32,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointBorrowedF32JointAttentionCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let required_addresses = [
            self.context_q_f32_device_address,
            self.context_k_f32_device_address,
            self.context_v_f32_device_address,
            self.image_q_f32_device_address,
            self.image_k_f32_device_address,
            self.image_v_f32_device_address,
            self.context_cos_f32_device_address,
            self.context_sin_f32_device_address,
            self.image_cos_f32_device_address,
            self.image_sin_f32_device_address,
            self.q_rope_f32_scratch_device_address,
            self.k_rope_f32_scratch_device_address,
            self.image_q_rope_f32_scratch_device_address,
            self.image_k_rope_f32_scratch_device_address,
            self.joined_v_f32_scratch_device_address,
            self.output_f32_device_address,
        ];
        let joined_rows = self.context_rows.checked_add(self.image_rows);
        let context_q_rows = self.context_rows.checked_mul(self.head_count);
        let context_k_rows = self.context_rows.checked_mul(self.head_count_kv);
        let image_q_rows = self.image_rows.checked_mul(self.head_count);
        let image_k_rows = self.image_rows.checked_mul(self.head_count_kv);
        let scale_is_valid = |enabled: u32, address: u64, scale_rows: u64, rows: Option<u64>| {
            enabled == 0
                || (address != 0 && rows.is_some_and(|rows| scale_rows == 1 || scale_rows == rows))
        };
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && required_addresses.iter().all(|address| *address != 0)
            && self.context_rows != 0
            && self.image_rows != 0
            && self.head_count != 0
            && self.head_count_kv != 0
            && self.head_dim != 0
            && self.head_count % self.head_count_kv == 0
            && joined_rows.is_some_and(|rows| {
                self.visible_len != 0 && self.visible_len <= rows && self.visible_len <= 12_288
            })
            && self.rot_dim >= 2
            && self.rot_dim % 2 == 0
            && self.rope_offset < self.head_dim
            && self
                .rope_offset
                .checked_add(self.rot_dim)
                .is_some_and(|end| end <= self.head_dim)
            && self.eps.is_finite()
            && self.eps > 0.0
            && self.scale.is_finite()
            && self.attention_cap.is_finite()
            && self.use_context_q_scale <= 1
            && self.use_context_k_scale <= 1
            && self.use_image_q_scale <= 1
            && self.use_image_k_scale <= 1
            && self.tf32_dot <= 1
            && scale_is_valid(
                self.use_context_q_scale,
                self.context_q_scale_f32_device_address,
                self.context_q_scale_rows,
                context_q_rows,
            )
            && scale_is_valid(
                self.use_context_k_scale,
                self.context_k_scale_f32_device_address,
                self.context_k_scale_rows,
                context_k_rows,
            )
            && scale_is_valid(
                self.use_image_q_scale,
                self.image_q_scale_f32_device_address,
                self.image_q_scale_rows,
                image_q_rows,
            )
            && scale_is_valid(
                self.use_image_k_scale,
                self.image_k_scale_f32_device_address,
                self.image_k_scale_rows,
                image_k_rows,
            )
            && matches!(self.block_threads, 32 | 64 | 128 | 256)
            && self.synchronize <= 1
            && self.reserved0 == 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointResidentAttentionCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub context_q_f32_device_address: u64,
    pub context_k_f32_device_address: u64,
    pub context_v_f32_device_address: u64,
    pub image_q_f32_device_address: u64,
    pub image_k_f32_device_address: u64,
    pub image_v_f32_device_address: u64,
    pub context_q_scale_f32_device_address: u64,
    pub context_k_scale_f32_device_address: u64,
    pub image_q_scale_f32_device_address: u64,
    pub image_k_scale_f32_device_address: u64,
    pub context_cos_f32_device_address: u64,
    pub context_sin_f32_device_address: u64,
    pub image_cos_f32_device_address: u64,
    pub image_sin_f32_device_address: u64,
    pub context_rows: u64,
    pub image_rows: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub head_dim: u64,
    pub context_q_scale_rows: u64,
    pub context_k_scale_rows: u64,
    pub image_q_scale_rows: u64,
    pub image_k_scale_rows: u64,
    pub visible_len: u64,
    pub rope_offset: u64,
    pub rot_dim: u64,
    pub eps: f32,
    pub scale: f32,
    pub attention_cap: f32,
    pub use_context_q_scale: u32,
    pub use_context_k_scale: u32,
    pub use_image_q_scale: u32,
    pub use_image_k_scale: u32,
    pub tf32_dot: u32,
    pub block_threads: u32,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointResidentAttentionCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let required_addresses = [
            self.context_q_f32_device_address,
            self.context_k_f32_device_address,
            self.context_v_f32_device_address,
            self.image_q_f32_device_address,
            self.image_k_f32_device_address,
            self.image_v_f32_device_address,
            self.context_cos_f32_device_address,
            self.context_sin_f32_device_address,
            self.image_cos_f32_device_address,
            self.image_sin_f32_device_address,
        ];
        let joined_rows = self.context_rows.checked_add(self.image_rows);
        let scale_is_valid = |enabled: u32, address: u64, scale_rows: u64, rows: Option<u64>| {
            enabled == 0
                || (address != 0 && rows.is_some_and(|rows| scale_rows == 1 || scale_rows == rows))
        };
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && required_addresses.iter().all(|address| *address != 0)
            && self.context_rows != 0
            && self.image_rows != 0
            && self.head_count != 0
            && self.head_count_kv != 0
            && self.head_dim != 0
            && self.head_count % self.head_count_kv == 0
            && joined_rows.is_some_and(|rows| {
                self.visible_len != 0 && self.visible_len <= rows && self.visible_len <= 12_288
            })
            && self.rot_dim >= 2
            && self.rot_dim % 2 == 0
            && self.rope_offset < self.head_dim
            && self
                .rope_offset
                .checked_add(self.rot_dim)
                .is_some_and(|end| end <= self.head_dim)
            && self.eps.is_finite()
            && self.eps > 0.0
            && self.scale.is_finite()
            && self.attention_cap.is_finite()
            && self.use_context_q_scale <= 1
            && self.use_context_k_scale <= 1
            && self.use_image_q_scale <= 1
            && self.use_image_k_scale <= 1
            && self.tf32_dot <= 1
            && scale_is_valid(
                self.use_context_q_scale,
                self.context_q_scale_f32_device_address,
                self.context_q_scale_rows,
                self.context_rows.checked_mul(self.head_count),
            )
            && scale_is_valid(
                self.use_context_k_scale,
                self.context_k_scale_f32_device_address,
                self.context_k_scale_rows,
                self.context_rows.checked_mul(self.head_count_kv),
            )
            && scale_is_valid(
                self.use_image_q_scale,
                self.image_q_scale_f32_device_address,
                self.image_q_scale_rows,
                self.image_rows.checked_mul(self.head_count),
            )
            && scale_is_valid(
                self.use_image_k_scale,
                self.image_k_scale_f32_device_address,
                self.image_k_scale_rows,
                self.image_rows.checked_mul(self.head_count_kv),
            )
            && matches!(self.block_threads, 32 | 64 | 128 | 256)
            && self.synchronize <= 1
            && self.reserved0 == 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

/// Executes context/image QKV projections and resident joint attention as one
/// same-stream lifecycle. Sources and normalized inputs are borrowed leases;
/// all six QKV outputs and the attention workspace remain module-owned.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointResidentProjectedAttentionCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub qkv_input_f32_device_addresses: [u64; 2],
    pub qkv_weight_f32_device_addresses: [u64; 6],
    pub qkv_bias_f32_device_addresses: [u64; 6],
    pub context_q_scale_f32_device_address: u64,
    pub context_k_scale_f32_device_address: u64,
    pub image_q_scale_f32_device_address: u64,
    pub image_k_scale_f32_device_address: u64,
    pub context_cos_f32_device_address: u64,
    pub context_sin_f32_device_address: u64,
    pub image_cos_f32_device_address: u64,
    pub image_sin_f32_device_address: u64,
    pub context_rows: u64,
    pub image_rows: u64,
    pub input_size: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub head_dim: u64,
    pub context_q_scale_rows: u64,
    pub context_k_scale_rows: u64,
    pub image_q_scale_rows: u64,
    pub image_k_scale_rows: u64,
    pub visible_len: u64,
    pub rope_offset: u64,
    pub rot_dim: u64,
    pub eps: f32,
    pub scale: f32,
    pub attention_cap: f32,
    pub use_context_q_scale: u32,
    pub use_context_k_scale: u32,
    pub use_image_q_scale: u32,
    pub use_image_k_scale: u32,
    pub tf32_dot: u32,
    pub block_threads: u32,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointResidentProjectedAttentionCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let joined_rows = self.context_rows.checked_add(self.image_rows);
        let scale_is_valid = |enabled: u32, address: u64, scale_rows: u64, rows: Option<u64>| {
            enabled == 0
                || (address != 0 && rows.is_some_and(|rows| scale_rows == 1 || scale_rows == rows))
        };
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self
                .qkv_input_f32_device_addresses
                .iter()
                .all(|address| *address != 0)
            && self
                .qkv_weight_f32_device_addresses
                .iter()
                .all(|address| *address != 0)
            && self
                .qkv_bias_f32_device_addresses
                .iter()
                .all(|address| *address != 0)
            && [
                self.context_cos_f32_device_address,
                self.context_sin_f32_device_address,
                self.image_cos_f32_device_address,
                self.image_sin_f32_device_address,
            ]
            .iter()
            .all(|address| *address != 0)
            && self.context_rows != 0
            && self.image_rows != 0
            && self.input_size != 0
            && self.head_count != 0
            && self.head_count_kv != 0
            && self.head_dim != 0
            && self.head_count % self.head_count_kv == 0
            && joined_rows.is_some_and(|rows| {
                self.visible_len != 0 && self.visible_len <= rows && self.visible_len <= 12_288
            })
            && self.rot_dim >= 2
            && self.rot_dim % 2 == 0
            && self.rope_offset < self.head_dim
            && self
                .rope_offset
                .checked_add(self.rot_dim)
                .is_some_and(|end| end <= self.head_dim)
            && self.eps.is_finite()
            && self.eps > 0.0
            && self.scale.is_finite()
            && self.attention_cap.is_finite()
            && self.use_context_q_scale <= 1
            && self.use_context_k_scale <= 1
            && self.use_image_q_scale <= 1
            && self.use_image_k_scale <= 1
            && self.tf32_dot <= 1
            && scale_is_valid(
                self.use_context_q_scale,
                self.context_q_scale_f32_device_address,
                self.context_q_scale_rows,
                self.context_rows.checked_mul(self.head_count),
            )
            && scale_is_valid(
                self.use_context_k_scale,
                self.context_k_scale_f32_device_address,
                self.context_k_scale_rows,
                self.context_rows.checked_mul(self.head_count_kv),
            )
            && scale_is_valid(
                self.use_image_q_scale,
                self.image_q_scale_f32_device_address,
                self.image_q_scale_rows,
                self.image_rows.checked_mul(self.head_count),
            )
            && scale_is_valid(
                self.use_image_k_scale,
                self.image_k_scale_f32_device_address,
                self.image_k_scale_rows,
                self.image_rows.checked_mul(self.head_count_kv),
            )
            && matches!(self.block_threads, 32 | 64 | 128 | 256)
            && self.synchronize <= 1
            && self.reserved0 == 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

/// Consumes one exact model-owned BF16 source stage and executes QKV
/// projection plus resident joint attention on the module stream. Source
/// addresses are borrowed only for this call; the caller owns stage retirement.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointStreamedBf16ProjectedAttentionCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_index: u64,
    pub source_plan_slots: [u64; 12],
    pub qkv_input_f32_device_addresses: [u64; 2],
    pub qkv_weight_bf16_device_addresses: [u64; 6],
    pub qkv_bias_bf16_device_addresses: [u64; 6],
    pub context_q_scale_f32_device_address: u64,
    pub context_k_scale_f32_device_address: u64,
    pub image_q_scale_f32_device_address: u64,
    pub image_k_scale_f32_device_address: u64,
    pub context_cos_f32_device_address: u64,
    pub context_sin_f32_device_address: u64,
    pub image_cos_f32_device_address: u64,
    pub image_sin_f32_device_address: u64,
    pub context_rows: u64,
    pub image_rows: u64,
    pub input_size: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub head_dim: u64,
    pub context_q_scale_rows: u64,
    pub context_k_scale_rows: u64,
    pub image_q_scale_rows: u64,
    pub image_k_scale_rows: u64,
    pub visible_len: u64,
    pub rope_offset: u64,
    pub rot_dim: u64,
    pub eps: f32,
    pub scale: f32,
    pub attention_cap: f32,
    pub use_context_q_scale: u32,
    pub use_context_k_scale: u32,
    pub use_image_q_scale: u32,
    pub use_image_k_scale: u32,
    pub tf32_dot: u32,
    pub block_threads: u32,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointStreamedBf16ProjectedAttentionCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let base = FluxJointResidentProjectedAttentionCallV1 {
            abi_version: self.abi_version,
            struct_size: size_of::<FluxJointResidentProjectedAttentionCallV1>() as u32,
            qkv_input_f32_device_addresses: self.qkv_input_f32_device_addresses,
            qkv_weight_f32_device_addresses: self.qkv_weight_bf16_device_addresses,
            qkv_bias_f32_device_addresses: self.qkv_bias_bf16_device_addresses,
            context_q_scale_f32_device_address: self.context_q_scale_f32_device_address,
            context_k_scale_f32_device_address: self.context_k_scale_f32_device_address,
            image_q_scale_f32_device_address: self.image_q_scale_f32_device_address,
            image_k_scale_f32_device_address: self.image_k_scale_f32_device_address,
            context_cos_f32_device_address: self.context_cos_f32_device_address,
            context_sin_f32_device_address: self.context_sin_f32_device_address,
            image_cos_f32_device_address: self.image_cos_f32_device_address,
            image_sin_f32_device_address: self.image_sin_f32_device_address,
            context_rows: self.context_rows,
            image_rows: self.image_rows,
            input_size: self.input_size,
            head_count: self.head_count,
            head_count_kv: self.head_count_kv,
            head_dim: self.head_dim,
            context_q_scale_rows: self.context_q_scale_rows,
            context_k_scale_rows: self.context_k_scale_rows,
            image_q_scale_rows: self.image_q_scale_rows,
            image_k_scale_rows: self.image_k_scale_rows,
            visible_len: self.visible_len,
            rope_offset: self.rope_offset,
            rot_dim: self.rot_dim,
            eps: self.eps,
            scale: self.scale,
            attention_cap: self.attention_cap,
            use_context_q_scale: self.use_context_q_scale,
            use_context_k_scale: self.use_context_k_scale,
            use_image_q_scale: self.use_image_q_scale,
            use_image_k_scale: self.use_image_k_scale,
            tf32_dot: self.tf32_dot,
            block_threads: self.block_threads,
            synchronize: self.synchronize,
            reserved0: self.reserved0,
            reserved: self.reserved,
        };
        self.struct_size >= size_of::<Self>() as u32
            && self.block_index <= u32::MAX as u64
            && self.source_plan_slots.iter().all(|slot| *slot != 0)
            && base.is_well_formed()
    }
}

/// Binds one canonical, provenance-hash-qualified Flux MLF source pack to the
/// module session. The path is borrowed only for this synchronous activation
/// call; no process-local pointer enters a serialized receipt or work packet.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointProjectedAttentionSourceBindCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub pack_root_ptr: *const u8,
    pub pack_root_len: u64,
    pub expected_manifest_sha256: [u8; 32],
    pub block_count: u64,
    pub input_size: u64,
    pub q_output_size: u64,
    pub kv_output_size: u64,
    pub maximum_live_stages: u32,
    pub source_readers: u32,
    pub byte_balanced_readers: u32,
    pub automatic_read_ahead: u32,
    pub reserved: [u64; 6],
}

impl FluxJointProjectedAttentionSourceBindCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && !self.pack_root_ptr.is_null()
            && self.pack_root_len != 0
            && self.pack_root_len <= 32_768
            && self.expected_manifest_sha256 != [0; 32]
            && self.block_count != 0
            && self.block_count <= u32::MAX as u64
            && self.input_size != 0
            && self.q_output_size != 0
            && self.kv_output_size != 0
            && self.maximum_live_stages != 0
            && self.source_readers != 0
            && self.byte_balanced_readers <= 1
            && self.automatic_read_ahead <= 1
            && self.reserved.iter().all(|value| *value == 0)
    }
}

/// Executes one block from the source pack bound by operation 14. The module
/// owns source admission, H2D movement, consumption, and deterministic stage
/// retirement; the host supplies only work inputs and exact token/block order.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointManagedBf16ProjectedAttentionCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub token_ordinal: u64,
    pub block_index: u64,
    pub qkv_input_f32_device_addresses: [u64; 2],
    pub context_q_scale_f32_device_address: u64,
    pub context_k_scale_f32_device_address: u64,
    pub image_q_scale_f32_device_address: u64,
    pub image_k_scale_f32_device_address: u64,
    pub context_cos_f32_device_address: u64,
    pub context_sin_f32_device_address: u64,
    pub image_cos_f32_device_address: u64,
    pub image_sin_f32_device_address: u64,
    pub context_rows: u64,
    pub image_rows: u64,
    pub input_size: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub head_dim: u64,
    pub context_q_scale_rows: u64,
    pub context_k_scale_rows: u64,
    pub image_q_scale_rows: u64,
    pub image_k_scale_rows: u64,
    pub visible_len: u64,
    pub rope_offset: u64,
    pub rot_dim: u64,
    pub eps: f32,
    pub scale: f32,
    pub attention_cap: f32,
    pub use_context_q_scale: u32,
    pub use_context_k_scale: u32,
    pub use_image_q_scale: u32,
    pub use_image_k_scale: u32,
    pub tf32_dot: u32,
    pub block_threads: u32,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointManagedBf16ProjectedAttentionCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let projected = FluxJointResidentProjectedAttentionCallV1 {
            abi_version: self.abi_version,
            struct_size: size_of::<FluxJointResidentProjectedAttentionCallV1>() as u32,
            qkv_input_f32_device_addresses: self.qkv_input_f32_device_addresses,
            qkv_weight_f32_device_addresses: [1; 6],
            qkv_bias_f32_device_addresses: [1; 6],
            context_q_scale_f32_device_address: self.context_q_scale_f32_device_address,
            context_k_scale_f32_device_address: self.context_k_scale_f32_device_address,
            image_q_scale_f32_device_address: self.image_q_scale_f32_device_address,
            image_k_scale_f32_device_address: self.image_k_scale_f32_device_address,
            context_cos_f32_device_address: self.context_cos_f32_device_address,
            context_sin_f32_device_address: self.context_sin_f32_device_address,
            image_cos_f32_device_address: self.image_cos_f32_device_address,
            image_sin_f32_device_address: self.image_sin_f32_device_address,
            context_rows: self.context_rows,
            image_rows: self.image_rows,
            input_size: self.input_size,
            head_count: self.head_count,
            head_count_kv: self.head_count_kv,
            head_dim: self.head_dim,
            context_q_scale_rows: self.context_q_scale_rows,
            context_k_scale_rows: self.context_k_scale_rows,
            image_q_scale_rows: self.image_q_scale_rows,
            image_k_scale_rows: self.image_k_scale_rows,
            visible_len: self.visible_len,
            rope_offset: self.rope_offset,
            rot_dim: self.rot_dim,
            eps: self.eps,
            scale: self.scale,
            attention_cap: self.attention_cap,
            use_context_q_scale: self.use_context_q_scale,
            use_context_k_scale: self.use_context_k_scale,
            use_image_q_scale: self.use_image_q_scale,
            use_image_k_scale: self.use_image_k_scale,
            tf32_dot: self.tf32_dot,
            block_threads: self.block_threads,
            synchronize: self.synchronize,
            reserved0: self.reserved0,
            reserved: self.reserved,
        };
        self.struct_size >= size_of::<Self>() as u32
            && self.block_index <= u32::MAX as u64
            && projected.is_well_formed()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointResidentAttentionResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub elapsed_us: u64,
    pub kernel_launch_count: u64,
    pub lease_id: u64,
    pub output_f32_device_address: u64,
    pub output_rows: u64,
    pub output_cols: u64,
    pub output_bytes: u64,
    pub workspace_bytes: u64,
    pub workspace_reused: u32,
    pub synchronized: u32,
    pub completion_deferred: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointResidentAttentionResultV1 {
    pub const fn empty() -> Self {
        Self::empty_for(10)
    }

    pub const fn empty_for(operation: u32) -> Self {
        Self {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: FLUX_JOINT_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
            operation,
            elapsed_us: 0,
            kernel_launch_count: 0,
            lease_id: 0,
            output_f32_device_address: 0,
            output_rows: 0,
            output_cols: 0,
            output_bytes: 0,
            workspace_bytes: 0,
            workspace_reused: 0,
            synchronized: 0,
            completion_deferred: 0,
            reserved0: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && matches!(self.operation, 10 | 12 | 13 | 15)
            && self.workspace_reused <= 1
            && self.synchronized <= 1
            && self.completion_deferred <= 1
            && self.reserved0 == 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointResidentAttentionReleaseCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub lease_id: u64,
    pub reserved: [u64; 8],
}

impl FluxJointResidentAttentionReleaseCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.lease_id != 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointFfnSourceRegisterCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub source_slot: u64,
    pub input_size: u64,
    pub hidden_size: u64,
    pub payload_host_addresses: [u64; FLUX_JOINT_FFN_SOURCE_ROLE_COUNT],
    pub payload_bytes: [u64; FLUX_JOINT_FFN_SOURCE_ROLE_COUNT],
    pub payload_sha256: [[u8; 32]; FLUX_JOINT_FFN_SOURCE_ROLE_COUNT],
    pub reserved: [u64; 8],
}

impl FluxJointFfnSourceRegisterCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.source_slot != 0
            && self.input_size != 0
            && self.hidden_size != 0
            && self
                .payload_host_addresses
                .iter()
                .all(|address| *address != 0)
            && self.payload_bytes.iter().all(|bytes| *bytes != 0)
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointFfnSourceRegisterResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub source_slot: u64,
    pub source_bytes: u64,
    pub packed_device_bytes: u64,
    pub hash_wall_us: u64,
    pub upload_wall_us: u64,
    pub register_wall_us: u64,
    pub resident_source_count: u64,
    pub cache_hit: u32,
    pub replaced: u32,
    pub reserved: [u64; 8],
}

impl FluxJointFfnSourceRegisterResultV1 {
    pub const fn empty(source_slot: u64) -> Self {
        Self {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: FLUX_JOINT_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
            operation: 4,
            source_slot,
            source_bytes: 0,
            packed_device_bytes: 0,
            hash_wall_us: 0,
            upload_wall_us: 0,
            register_wall_us: 0,
            resident_source_count: 0,
            cache_hit: 0,
            replaced: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.operation == 4
            && self.cache_hit <= 1
            && self.replaced <= 1
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointResidentFfnCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub source_slot: u64,
    pub affine_input_f32_device_address: u64,
    pub residual_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub affine_input_bf16_scratch_device_address: u64,
    pub hidden_f32_scratch_device_address: u64,
    pub activation_bf16_scratch_device_address: u64,
    pub ffn_out_f32_scratch_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub hidden_size: u64,
    pub gate_rows: u64,
    pub rows_per_gate: u64,
    pub synchronize: u32,
    pub reserved0: u32,
    pub reserved: [u64; 8],
}

impl FluxJointResidentFfnCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let addresses = [
            self.affine_input_f32_device_address,
            self.residual_f32_device_address,
            self.gate_f32_device_address,
            self.output_f32_device_address,
            self.affine_input_bf16_scratch_device_address,
            self.hidden_f32_scratch_device_address,
            self.activation_bf16_scratch_device_address,
            self.ffn_out_f32_scratch_device_address,
        ];
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.source_slot != 0
            && addresses.iter().all(|address| *address != 0)
            && self.rows != 0
            && self.input_size != 0
            && self.hidden_size != 0
            && self.gate_rows != 0
            && self.rows_per_gate != 0
            && self
                .gate_rows
                .checked_mul(self.rows_per_gate)
                .is_some_and(|covered| covered >= self.rows)
            && self.synchronize <= 1
            && self.reserved0 == 0
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FluxJointBodyComponentResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub operation: u32,
    pub elapsed_us: u64,
    pub kernel_launch_count: u64,
    pub synchronized: u32,
    pub completion_deferred: u32,
    pub reserved: [u64; 8],
}

impl FluxJointBodyComponentResultV1 {
    pub const fn empty(operation: u32) -> Self {
        Self {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: FLUX_JOINT_BODY_COMPONENT_STATUS_EXECUTION_FAILED,
            operation,
            elapsed_us: 0,
            kernel_launch_count: 0,
            synchronized: 0,
            completion_deferred: 0,
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.synchronized <= 1
            && self.completion_deferred <= 1
            && self.reserved.iter().all(|value| *value == 0)
    }
}

pub type FluxJointBodyCreateSessionV1 = unsafe extern "C" fn(
    request: *const FluxJointBodySessionOpenV1,
    session_out: *mut FluxJointBodySessionHandleV1,
) -> i32;
pub type FluxJointBodyExecuteResidualCommitV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointResidualCommitCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteBf16ProjectionV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointBf16ProjectionCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteFfnGatedResidualV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointFfnGatedResidualCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteBorrowedF32FfnV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointBorrowedF32FfnCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteBorrowedF32NormFfnV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointBorrowedF32NormFfnCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteBorrowedF32PostAttentionBodyV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointBorrowedF32PostAttentionBodyCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteBorrowedF32JointAttentionV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointBorrowedF32JointAttentionCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteResidentJointAttentionV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointResidentAttentionCallV1,
    result: *mut FluxJointResidentAttentionResultV1,
) -> i32;
pub type FluxJointBodyReleaseResidentJointAttentionV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointResidentAttentionReleaseCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteResidentProjectedAttentionV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointResidentProjectedAttentionCallV1,
    result: *mut FluxJointResidentAttentionResultV1,
) -> i32;
pub type FluxJointBodyExecuteStreamedBf16ProjectedAttentionV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointStreamedBf16ProjectedAttentionCallV1,
    result: *mut FluxJointResidentAttentionResultV1,
) -> i32;
pub type FluxJointBodyBindProjectedAttentionSourceV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointProjectedAttentionSourceBindCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyExecuteManagedBf16ProjectedAttentionV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointManagedBf16ProjectedAttentionCallV1,
    result: *mut FluxJointResidentAttentionResultV1,
) -> i32;
pub type FluxJointBodyRegisterFfnSourceV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointFfnSourceRegisterCallV1,
    result: *mut FluxJointFfnSourceRegisterResultV1,
) -> i32;
pub type FluxJointBodyExecuteResidentFfnV1 = unsafe extern "C" fn(
    session: FluxJointBodySessionHandleV1,
    call: *const FluxJointResidentFfnCallV1,
    result: *mut FluxJointBodyComponentResultV1,
) -> i32;
pub type FluxJointBodyDestroySessionV1 =
    unsafe extern "C" fn(session: FluxJointBodySessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FluxJointBodyComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<FluxJointBodyCreateSessionV1>,
    pub execute_residual_commit: Option<FluxJointBodyExecuteResidualCommitV1>,
    pub execute_bf16_projection: Option<FluxJointBodyExecuteBf16ProjectionV1>,
    pub execute_ffn_gated_residual: Option<FluxJointBodyExecuteFfnGatedResidualV1>,
    pub execute_borrowed_f32_ffn: Option<FluxJointBodyExecuteBorrowedF32FfnV1>,
    pub execute_borrowed_f32_norm_ffn: Option<FluxJointBodyExecuteBorrowedF32NormFfnV1>,
    pub execute_borrowed_f32_post_attention_body:
        Option<FluxJointBodyExecuteBorrowedF32PostAttentionBodyV1>,
    pub execute_borrowed_f32_joint_attention:
        Option<FluxJointBodyExecuteBorrowedF32JointAttentionV1>,
    pub execute_resident_joint_attention: Option<FluxJointBodyExecuteResidentJointAttentionV1>,
    pub release_resident_joint_attention: Option<FluxJointBodyReleaseResidentJointAttentionV1>,
    pub register_ffn_source: Option<FluxJointBodyRegisterFfnSourceV1>,
    pub execute_resident_ffn: Option<FluxJointBodyExecuteResidentFfnV1>,
    pub destroy_session: Option<FluxJointBodyDestroySessionV1>,
    pub execute_resident_projected_attention:
        Option<FluxJointBodyExecuteResidentProjectedAttentionV1>,
    pub execute_streamed_bf16_projected_attention:
        Option<FluxJointBodyExecuteStreamedBf16ProjectedAttentionV1>,
    pub bind_projected_attention_source: Option<FluxJointBodyBindProjectedAttentionSourceV1>,
    pub execute_managed_bf16_projected_attention:
        Option<FluxJointBodyExecuteManagedBf16ProjectedAttentionV1>,
    pub reserved: [usize; 5],
}

// The table is immutable after construction. Its raw pointer addresses static
// module identity bytes, and every function pointer is process-lifetime code.
unsafe impl Sync for FluxJointBodyComponentV1 {}

pub type FluxJointBodyComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const FluxJointBodyComponentV1;

impl FluxJointBodyComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == FLUX_JOINT_BODY_COMPONENT_ABI_V1
            && self.struct_size >= size_of::<Self>() as u32
            && self.module_id_len != 0
            && !self.module_id_ptr.is_null()
            && self.capability_flags & FLUX_JOINT_BODY_COMPONENT_CAPABILITIES
                == FLUX_JOINT_BODY_COMPONENT_CAPABILITIES
            && self.create_session.is_some()
            && self.execute_residual_commit.is_some()
            && self.execute_bf16_projection.is_some()
            && self.execute_ffn_gated_residual.is_some()
            && self.execute_borrowed_f32_ffn.is_some()
            && self.execute_borrowed_f32_norm_ffn.is_some()
            && self.execute_borrowed_f32_post_attention_body.is_some()
            && self.execute_borrowed_f32_joint_attention.is_some()
            && self.execute_resident_joint_attention.is_some()
            && self.release_resident_joint_attention.is_some()
            && self.register_ffn_source.is_some()
            && self.execute_resident_ffn.is_some()
            && self.destroy_session.is_some()
            && self.execute_resident_projected_attention.is_some()
            && self.execute_streamed_bf16_projected_attention.is_some()
            && self.bind_projected_attention_source.is_some()
            && self.execute_managed_bf16_projected_attention.is_some()
            && self.reserved.iter().all(|value| *value == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_session_open() -> FluxJointBodySessionOpenV1 {
        FluxJointBodySessionOpenV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBodySessionOpenV1>() as u32,
            architecture_ptr: 1usize as *const u8,
            architecture_len: 5,
            maximum_resident_ffn_sources: 2,
            stream_mode: FLUX_JOINT_BODY_SESSION_STREAM_OWNED_NONBLOCKING,
            maximum_resident_ffn_source_bytes: 4096,
            reserved: [0; 6],
        }
    }

    #[test]
    fn session_contract_accepts_only_named_stream_modes() {
        let mut request = valid_session_open();
        assert!(request.is_well_formed());
        request.stream_mode = FLUX_JOINT_BODY_SESSION_STREAM_BORROWED_DEFAULT;
        assert!(request.is_well_formed());
        request.stream_mode = FLUX_JOINT_BODY_SESSION_STREAM_BORROWED_DEFAULT + 1;
        assert!(!request.is_well_formed());
    }

    #[test]
    fn session_contract_requires_paired_source_limits() {
        let mut request = valid_session_open();
        assert!(request.is_well_formed());
        request.maximum_resident_ffn_source_bytes = 0;
        assert!(!request.is_well_formed());
        request.maximum_resident_ffn_sources = 0;
        assert!(request.is_well_formed());
        request.maximum_resident_ffn_source_bytes = 4096;
        assert!(!request.is_well_formed());
    }

    #[test]
    fn resident_attention_result_accepts_managed_source_operation_only() {
        let managed = FluxJointResidentAttentionResultV1::empty_for(15);
        assert!(managed.is_well_formed());

        let unknown = FluxJointResidentAttentionResultV1::empty_for(14);
        assert!(!unknown.is_well_formed());
    }

    #[test]
    fn residual_contract_rejects_addresses_and_unbounded_sync_modes() {
        let mut call = FluxJointResidualCommitCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointResidualCommitCallV1>() as u32,
            lhs_device_address: 1,
            rhs_device_address: 2,
            output_device_address: 3,
            element_count: 4,
            scale: 1.0,
            synchronize: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.lhs_device_address = 0;
        assert!(!call.is_well_formed());
        call.lhs_device_address = 1;
        call.synchronize = 2;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn projection_contract_rejects_empty_shape_and_reserved_state() {
        let mut call = FluxJointBf16ProjectionCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBf16ProjectionCallV1>() as u32,
            input_bf16_device_address: 1,
            weight_bf16_device_address: 2,
            output_f32_device_address: 3,
            rows: 4,
            input_size: 8,
            output_size: 16,
            synchronize: 0,
            reserved0: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.output_size = 0;
        assert!(!call.is_well_formed());
        call.output_size = 16;
        call.reserved0 = 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn ffn_contract_rejects_null_scratch_and_insufficient_gate_coverage() {
        let mut call = FluxJointFfnGatedResidualCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointFfnGatedResidualCallV1>() as u32,
            affine_input_f32_device_address: 1,
            ffn_in_weight_bf16_device_address: 2,
            ffn_in_bias_bf16_device_address: 3,
            ffn_out_weight_bf16_device_address: 4,
            ffn_out_bias_bf16_device_address: 5,
            residual_f32_device_address: 6,
            gate_f32_device_address: 7,
            output_f32_device_address: 8,
            affine_input_bf16_scratch_device_address: 9,
            hidden_f32_scratch_device_address: 10,
            activation_bf16_scratch_device_address: 11,
            ffn_out_f32_scratch_device_address: 12,
            rows: 8,
            input_size: 32,
            hidden_size: 64,
            gate_rows: 2,
            rows_per_gate: 4,
            synchronize: 0,
            reserved0: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.activation_bf16_scratch_device_address = 0;
        assert!(!call.is_well_formed());
        call.activation_bf16_scratch_device_address = 11;
        call.rows_per_gate = 3;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn borrowed_f32_ffn_contract_requires_complete_source_and_scratch_leases() {
        let mut call = FluxJointBorrowedF32FfnCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBorrowedF32FfnCallV1>() as u32,
            affine_input_f32_device_address: 1,
            ffn_in_weight_f32_device_address: 2,
            ffn_in_bias_f32_device_address: 3,
            ffn_out_weight_f32_device_address: 4,
            ffn_out_bias_f32_device_address: 5,
            residual_f32_device_address: 6,
            gate_f32_device_address: 7,
            output_f32_device_address: 8,
            hidden_f32_scratch_device_address: 9,
            activation_f32_scratch_device_address: 10,
            ffn_out_f32_scratch_device_address: 11,
            rows: 8,
            input_size: 32,
            hidden_size: 64,
            gate_rows: 2,
            rows_per_gate: 4,
            synchronize: 0,
            reserved0: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.ffn_out_bias_f32_device_address = 0;
        assert!(!call.is_well_formed());
        call.ffn_out_bias_f32_device_address = 5;
        call.rows_per_gate = 3;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn borrowed_f32_norm_ffn_contract_requires_complete_coverage_and_positive_eps() {
        let mut call = FluxJointBorrowedF32NormFfnCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBorrowedF32NormFfnCallV1>() as u32,
            residual_f32_device_address: 1,
            scale_f32_device_address: 2,
            shift_f32_device_address: 3,
            gate_f32_device_address: 4,
            ffn_in_weight_f32_device_address: 5,
            ffn_in_bias_f32_device_address: 6,
            ffn_out_weight_f32_device_address: 7,
            ffn_out_bias_f32_device_address: 8,
            output_f32_device_address: 9,
            norm_f32_scratch_device_address: 10,
            affine_f32_scratch_device_address: 11,
            hidden_f32_scratch_device_address: 12,
            activation_f32_scratch_device_address: 13,
            ffn_out_f32_scratch_device_address: 14,
            rows: 8,
            input_size: 32,
            hidden_size: 64,
            mod_rows: 2,
            rows_per_mod: 4,
            gate_rows: 2,
            rows_per_gate: 4,
            eps: 1.0e-6,
            synchronize: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.norm_f32_scratch_device_address = 0;
        assert!(!call.is_well_formed());
        call.norm_f32_scratch_device_address = 10;
        call.rows_per_mod = 3;
        assert!(!call.is_well_formed());
        call.rows_per_mod = 4;
        call.eps = 0.0;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn borrowed_f32_post_attention_contract_requires_both_gate_coverages() {
        let mut call = FluxJointBorrowedF32PostAttentionBodyCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointBorrowedF32PostAttentionBodyCallV1>() as u32,
            attention_f32_device_address: 1,
            residual_f32_device_address: 2,
            attention_gate_f32_device_address: 3,
            tail_weight_f32_device_address: 4,
            tail_bias_f32_device_address: 5,
            scale_f32_device_address: 6,
            shift_f32_device_address: 7,
            ffn_gate_f32_device_address: 8,
            ffn_in_weight_f32_device_address: 9,
            ffn_in_bias_f32_device_address: 10,
            ffn_out_weight_f32_device_address: 11,
            ffn_out_bias_f32_device_address: 12,
            output_f32_device_address: 13,
            tail_projected_f32_scratch_device_address: 14,
            residual1_f32_scratch_device_address: 15,
            norm_f32_scratch_device_address: 16,
            affine_f32_scratch_device_address: 17,
            hidden_f32_scratch_device_address: 18,
            activation_f32_scratch_device_address: 19,
            ffn_out_f32_scratch_device_address: 20,
            rows: 8,
            input_size: 32,
            hidden_size: 64,
            mod_rows: 2,
            rows_per_mod: 4,
            attention_gate_rows: 2,
            rows_per_attention_gate: 4,
            ffn_gate_rows: 2,
            rows_per_ffn_gate: 4,
            eps: 1.0e-6,
            synchronize: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.tail_weight_f32_device_address = 0;
        assert!(!call.is_well_formed());
        call.tail_weight_f32_device_address = 4;
        call.rows_per_attention_gate = 3;
        assert!(!call.is_well_formed());
        call.rows_per_attention_gate = 4;
        call.rows_per_ffn_gate = 3;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn resident_attention_contract_requires_exact_geometry_and_explicit_release() {
        let mut call = FluxJointResidentAttentionCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointResidentAttentionCallV1>() as u32,
            context_q_f32_device_address: 1,
            context_k_f32_device_address: 2,
            context_v_f32_device_address: 3,
            image_q_f32_device_address: 4,
            image_k_f32_device_address: 5,
            image_v_f32_device_address: 6,
            context_q_scale_f32_device_address: 7,
            context_k_scale_f32_device_address: 8,
            image_q_scale_f32_device_address: 9,
            image_k_scale_f32_device_address: 10,
            context_cos_f32_device_address: 11,
            context_sin_f32_device_address: 12,
            image_cos_f32_device_address: 13,
            image_sin_f32_device_address: 14,
            context_rows: 77,
            image_rows: 256,
            head_count: 24,
            head_count_kv: 24,
            head_dim: 128,
            context_q_scale_rows: 1,
            context_k_scale_rows: 1,
            image_q_scale_rows: 1,
            image_k_scale_rows: 1,
            visible_len: 333,
            rope_offset: 0,
            rot_dim: 128,
            eps: 1.0e-6,
            scale: 0.088_388_346,
            attention_cap: 0.0,
            use_context_q_scale: 1,
            use_context_k_scale: 1,
            use_image_q_scale: 1,
            use_image_k_scale: 1,
            tf32_dot: 0,
            block_threads: 128,
            synchronize: 0,
            reserved0: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.image_rows = 0;
        assert!(!call.is_well_formed());
        call.image_rows = 256;
        call.rot_dim = 127;
        assert!(!call.is_well_formed());

        let mut release = FluxJointResidentAttentionReleaseCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointResidentAttentionReleaseCallV1>() as u32,
            lease_id: 1,
            reserved: [0; 8],
        };
        assert!(release.is_well_formed());
        release.lease_id = 0;
        assert!(!release.is_well_formed());
    }

    #[test]
    fn resident_projected_attention_contract_requires_complete_qkv_sources() {
        let mut call = FluxJointResidentProjectedAttentionCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointResidentProjectedAttentionCallV1>() as u32,
            qkv_input_f32_device_addresses: [1, 2],
            qkv_weight_f32_device_addresses: [3, 4, 5, 6, 7, 8],
            qkv_bias_f32_device_addresses: [9, 10, 11, 12, 13, 14],
            context_q_scale_f32_device_address: 15,
            context_k_scale_f32_device_address: 16,
            image_q_scale_f32_device_address: 17,
            image_k_scale_f32_device_address: 18,
            context_cos_f32_device_address: 19,
            context_sin_f32_device_address: 20,
            image_cos_f32_device_address: 21,
            image_sin_f32_device_address: 22,
            context_rows: 77,
            image_rows: 256,
            input_size: 3072,
            head_count: 24,
            head_count_kv: 24,
            head_dim: 128,
            context_q_scale_rows: 1,
            context_k_scale_rows: 1,
            image_q_scale_rows: 1,
            image_k_scale_rows: 1,
            visible_len: 333,
            rope_offset: 0,
            rot_dim: 128,
            eps: 1.0e-6,
            scale: 0.088_388_346,
            attention_cap: 0.0,
            use_context_q_scale: 1,
            use_context_k_scale: 1,
            use_image_q_scale: 1,
            use_image_k_scale: 1,
            tf32_dot: 0,
            block_threads: 128,
            synchronize: 0,
            reserved0: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.qkv_weight_f32_device_addresses[3] = 0;
        assert!(!call.is_well_formed());
        call.qkv_weight_f32_device_addresses[3] = 6;
        call.input_size = 0;
        assert!(!call.is_well_formed());
        call.input_size = 3072;
        call.context_rows = 0;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn streamed_bf16_projected_attention_requires_complete_stage_identity() {
        let mut call = FluxJointStreamedBf16ProjectedAttentionCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointStreamedBf16ProjectedAttentionCallV1>() as u32,
            block_index: 0,
            source_plan_slots: [1; 12],
            qkv_input_f32_device_addresses: [1, 2],
            qkv_weight_bf16_device_addresses: [3, 4, 5, 6, 7, 8],
            qkv_bias_bf16_device_addresses: [9, 10, 11, 12, 13, 14],
            context_q_scale_f32_device_address: 0,
            context_k_scale_f32_device_address: 0,
            image_q_scale_f32_device_address: 0,
            image_k_scale_f32_device_address: 0,
            context_cos_f32_device_address: 19,
            context_sin_f32_device_address: 20,
            image_cos_f32_device_address: 21,
            image_sin_f32_device_address: 22,
            context_rows: 77,
            image_rows: 256,
            input_size: 3072,
            head_count: 24,
            head_count_kv: 24,
            head_dim: 128,
            context_q_scale_rows: 0,
            context_k_scale_rows: 0,
            image_q_scale_rows: 0,
            image_k_scale_rows: 0,
            visible_len: 333,
            rope_offset: 0,
            rot_dim: 128,
            eps: 1.0e-6,
            scale: 0.088_388_346,
            attention_cap: 0.0,
            use_context_q_scale: 0,
            use_context_k_scale: 0,
            use_image_q_scale: 0,
            use_image_k_scale: 0,
            tf32_dot: 0,
            block_threads: 128,
            synchronize: 0,
            reserved0: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.source_plan_slots[7] = 0;
        assert!(!call.is_well_formed());
        call.source_plan_slots[7] = 8;
        call.qkv_bias_bf16_device_addresses[4] = 0;
        assert!(!call.is_well_formed());
        call.qkv_bias_bf16_device_addresses[4] = 13;
        call.block_index = u64::from(u32::MAX) + 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn managed_projected_source_binding_requires_identity_and_bounded_pipeline() {
        let pack_root = b"/tmp/flux-pack";
        let mut call = FluxJointProjectedAttentionSourceBindCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointProjectedAttentionSourceBindCallV1>() as u32,
            pack_root_ptr: pack_root.as_ptr(),
            pack_root_len: pack_root.len() as u64,
            expected_manifest_sha256: [1; 32],
            block_count: 19,
            input_size: 3072,
            q_output_size: 3072,
            kv_output_size: 3072,
            maximum_live_stages: 2,
            source_readers: 2,
            byte_balanced_readers: 1,
            automatic_read_ahead: 1,
            reserved: [0; 6],
        };
        assert!(call.is_well_formed());
        call.expected_manifest_sha256 = [0; 32];
        assert!(!call.is_well_formed());
        call.expected_manifest_sha256 = [1; 32];
        call.maximum_live_stages = 0;
        assert!(!call.is_well_formed());
        call.maximum_live_stages = 2;
        call.pack_root_len = 32_769;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn managed_projected_attention_requires_complete_work_geometry() {
        let mut call = FluxJointManagedBf16ProjectedAttentionCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointManagedBf16ProjectedAttentionCallV1>() as u32,
            token_ordinal: 7,
            block_index: 18,
            qkv_input_f32_device_addresses: [1, 2],
            context_q_scale_f32_device_address: 0,
            context_k_scale_f32_device_address: 0,
            image_q_scale_f32_device_address: 0,
            image_k_scale_f32_device_address: 0,
            context_cos_f32_device_address: 3,
            context_sin_f32_device_address: 4,
            image_cos_f32_device_address: 5,
            image_sin_f32_device_address: 6,
            context_rows: 77,
            image_rows: 256,
            input_size: 3072,
            head_count: 24,
            head_count_kv: 24,
            head_dim: 128,
            context_q_scale_rows: 0,
            context_k_scale_rows: 0,
            image_q_scale_rows: 0,
            image_k_scale_rows: 0,
            visible_len: 333,
            rope_offset: 0,
            rot_dim: 128,
            eps: 1.0e-6,
            scale: 0.088_388_346,
            attention_cap: 0.0,
            use_context_q_scale: 0,
            use_context_k_scale: 0,
            use_image_q_scale: 0,
            use_image_k_scale: 0,
            tf32_dot: 0,
            block_threads: 128,
            synchronize: 0,
            reserved0: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.qkv_input_f32_device_addresses[1] = 0;
        assert!(!call.is_well_formed());
        call.qkv_input_f32_device_addresses[1] = 2;
        call.block_index = u64::from(u32::MAX) + 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn source_registration_rejects_null_payload_and_zero_slot() {
        let mut call = FluxJointFfnSourceRegisterCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointFfnSourceRegisterCallV1>() as u32,
            source_slot: 7,
            input_size: 32,
            hidden_size: 64,
            payload_host_addresses: [1, 2, 3, 4],
            payload_bytes: [4096, 128, 4096, 64],
            payload_sha256: [[1; 32], [2; 32], [3; 32], [4; 32]],
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.payload_host_addresses[2] = 0;
        assert!(!call.is_well_formed());
        call.payload_host_addresses[2] = 3;
        call.source_slot = 0;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn resident_ffn_rejects_unknown_slot_shape_and_gate_coverage_at_contract_edge() {
        let mut call = FluxJointResidentFfnCallV1 {
            abi_version: FLUX_JOINT_BODY_COMPONENT_ABI_V1,
            struct_size: size_of::<FluxJointResidentFfnCallV1>() as u32,
            source_slot: 7,
            affine_input_f32_device_address: 1,
            residual_f32_device_address: 2,
            gate_f32_device_address: 3,
            output_f32_device_address: 4,
            affine_input_bf16_scratch_device_address: 5,
            hidden_f32_scratch_device_address: 6,
            activation_bf16_scratch_device_address: 7,
            ffn_out_f32_scratch_device_address: 8,
            rows: 8,
            input_size: 32,
            hidden_size: 64,
            gate_rows: 2,
            rows_per_gate: 4,
            synchronize: 1,
            reserved0: 0,
            reserved: [0; 8],
        };
        assert!(call.is_well_formed());
        call.source_slot = 0;
        assert!(!call.is_well_formed());
        call.source_slot = 7;
        call.hidden_size = 0;
        assert!(!call.is_well_formed());
        call.hidden_size = 64;
        call.rows_per_gate = 3;
        assert!(!call.is_well_formed());
    }
}
