//! Stable private ABI for one complete Qwen dense BF16 PB1 linear-attention block.

use lokai_backend_cuda::bf16_linear_attention_component_contract::Bf16LinearAttentionStepCallV1;
use lokai_backend_cuda::bf16_projection_component_contract::Bf16ProjectionSessionExecuteV1;
use std::mem::size_of;

pub const QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1: u32 = 1;
pub const QWEN36_BF16_LINEAR_FULL_BLOCK_PROJECTION_COUNT: usize = 8;
pub const QWEN36_BF16_LINEAR_FULL_BLOCK_CAP_PB1_EXACT: u64 = 1 << 0;
pub const QWEN36_BF16_LINEAR_FULL_BLOCK_STATUS_OK: i32 = 0;
pub const QWEN36_BF16_LINEAR_FULL_BLOCK_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN36_BF16_LINEAR_FULL_BLOCK_STATUS_NOT_APPLICABLE: i32 = -2;
pub const QWEN36_BF16_LINEAR_FULL_BLOCK_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Qwen36Bf16LinearFullBlockSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearFullBlockSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearFullBlockSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.stream_address != 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

/// Projection order is qkv, z, alpha, beta, out, gate, up, down.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearFullBlockCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub stream_address: u64,
    pub projections:
        [Bf16ProjectionSessionExecuteV1; QWEN36_BF16_LINEAR_FULL_BLOCK_PROJECTION_COUNT],
    pub linear_attention: Bf16LinearAttentionStepCallV1,
    pub input_hidden_f32_device_address: u64,
    pub input_norm_f32_device_address: u64,
    pub linear_input_bf16_device_address: u64,
    pub mixer_output_bf16_device_address: u64,
    pub post_attention_norm_f32_device_address: u64,
    pub ffn_input_bf16_device_address: u64,
    pub activated_bf16_device_address: u64,
    pub input_norm_function_handle: u64,
    pub residual_norm_bf16_function_handle: u64,
    pub activation_function_handle: u64,
    pub residual_add_function_handle: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub input_norm_epsilon: f32,
    pub residual_norm_epsilon: f32,
    pub residual_scale: f32,
    pub reserved_f32: f32,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearFullBlockCallV1 {
    pub fn is_well_formed(&self) -> bool {
        if self.abi_version != QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.block_ordinal >= 64
            || self.reserved_u32 != 0
            || self.stream_address == 0
            || self.hidden_size != 5_120
            || self.intermediate_size != 17_408
            || !self.input_norm_epsilon.is_finite()
            || self.input_norm_epsilon <= 0.0
            || !self.residual_norm_epsilon.is_finite()
            || self.residual_norm_epsilon <= 0.0
            || self.residual_scale.to_bits() != 1.0f32.to_bits()
            || self.reserved_f32.to_bits() != 0.0f32.to_bits()
            || self.execution_contract_sha256 == [0; 32]
            || self.reserved != [0; 8]
            || !self.linear_attention.is_well_formed()
            || self.linear_attention.block_ordinal != self.block_ordinal
            || self.linear_attention.rows != 1
            || self.linear_attention.stream_address != self.stream_address
            || self.linear_attention.execution_contract_sha256 != self.execution_contract_sha256
            || [
                self.input_norm_function_handle,
                self.residual_norm_bf16_function_handle,
                self.activation_function_handle,
                self.residual_add_function_handle,
            ]
            .contains(&0)
            || [
                self.input_hidden_f32_device_address,
                self.input_norm_f32_device_address,
                self.linear_input_bf16_device_address,
                self.mixer_output_bf16_device_address,
                self.post_attention_norm_f32_device_address,
                self.ffn_input_bf16_device_address,
                self.activated_bf16_device_address,
            ]
            .contains(&0)
            || self
                .projections
                .iter()
                .any(|projection| !projection.is_well_formed() || projection.rows != 1)
        {
            return false;
        }

        let [qkv, z, alpha, beta, out, gate, up, down] = &self.projections;
        if [qkv, z, alpha, beta].iter().any(|projection| {
            projection.input_bf16_device_address != self.linear_input_bf16_device_address
                || projection.input_size != self.hidden_size
        }) || qkv.output_size != self.linear_attention.qkv_dim
            || z.output_size != self.linear_attention.num_v_heads * self.linear_attention.head_v_dim
            || alpha.output_size != self.linear_attention.num_v_heads
            || beta.output_size != self.linear_attention.num_v_heads
            || qkv.output_f32_device_address != self.linear_attention.qkv_input_device_address
            || z.output_f32_device_address != self.linear_attention.z_device_address
            || alpha.output_f32_device_address != self.linear_attention.alpha_device_address
            || beta.output_f32_device_address != self.linear_attention.beta_device_address
            || self.linear_attention.output_device_address != self.mixer_output_bf16_device_address
            || out.input_bf16_device_address != self.mixer_output_bf16_device_address
            || out.input_size
                != self.linear_attention.num_v_heads * self.linear_attention.head_v_dim
            || out.output_size != self.hidden_size
            || [gate, up].iter().any(|projection| {
                projection.input_bf16_device_address != self.ffn_input_bf16_device_address
                    || projection.input_size != self.hidden_size
                    || projection.output_size != self.intermediate_size
            })
            || down.input_bf16_device_address != self.activated_bf16_device_address
            || down.input_size != self.intermediate_size
            || down.output_size != self.hidden_size
        {
            return false;
        }

        let mut weights = self
            .projections
            .map(|projection| projection.weight_bf16_device_address);
        weights.sort_unstable();
        let mut outputs = self
            .projections
            .map(|projection| projection.output_f32_device_address);
        outputs.sort_unstable();
        !weights.windows(2).any(|pair| pair[0] == pair[1])
            && !outputs.windows(2).any(|pair| pair[0] == pair[1])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearFullBlockResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub projection_launch_count: u32,
    pub pointwise_launch_count: u32,
    pub linear_body_launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub block_ordinal: u32,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearFullBlockResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN36_BF16_LINEAR_FULL_BLOCK_STATUS_INVALID_ARGUMENT,
            projection_launch_count: 0,
            pointwise_launch_count: 0,
            linear_body_launch_count: 0,
            completion_deferred_to_caller: 0,
            block_ordinal: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.projection_launch_count <= 8
            && self.pointwise_launch_count <= 4
            && self.linear_body_launch_count <= 2
            && self.completion_deferred_to_caller <= 1
            && self.block_ordinal < 64
            && self.reserved == [0; 8]
            && (self.status != QWEN36_BF16_LINEAR_FULL_BLOCK_STATUS_OK
                || (self.projection_launch_count == 8
                    && self.pointwise_launch_count == 4
                    && self.linear_body_launch_count == 2
                    && self.completion_deferred_to_caller == 1
                    && self.execution_ordinal > 0
                    && self.execution_contract_sha256 != [0; 32]))
    }
}

pub type Qwen36Bf16LinearFullBlockCreateFnV1 = unsafe extern "C" fn(
    request: *const Qwen36Bf16LinearFullBlockSessionOpenV1,
    session_out: *mut Qwen36Bf16LinearFullBlockSessionHandleV1,
) -> i32;
pub type Qwen36Bf16LinearFullBlockExecuteFnV1 = unsafe extern "C" fn(
    session: Qwen36Bf16LinearFullBlockSessionHandleV1,
    call: *const Qwen36Bf16LinearFullBlockCallV1,
    result: *mut Qwen36Bf16LinearFullBlockResultV1,
) -> i32;
pub type Qwen36Bf16LinearFullBlockDestroyFnV1 =
    unsafe extern "C" fn(session: Qwen36Bf16LinearFullBlockSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen36Bf16LinearFullBlockComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen36Bf16LinearFullBlockCreateFnV1>,
    pub execute_block: Option<Qwen36Bf16LinearFullBlockExecuteFnV1>,
    pub destroy_session: Option<Qwen36Bf16LinearFullBlockDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Qwen36Bf16LinearFullBlockComponentV1 {}

impl Qwen36Bf16LinearFullBlockComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == QWEN36_BF16_LINEAR_FULL_BLOCK_CAP_PB1_EXACT
            && self.create_session.is_some()
            && self.execute_block.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Qwen36Bf16LinearFullBlockComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Qwen36Bf16LinearFullBlockComponentV1;

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_backend_cuda::bf16_linear_attention_component_contract::BF16_LINEAR_ATTENTION_STEP_ABI_V1;
    use lokai_backend_cuda::bf16_projection_component_contract::BF16_PROJECTION_SESSION_ABI_V1;

    fn valid_call() -> Qwen36Bf16LinearFullBlockCallV1 {
        let outputs = [101, 102, 103, 104, 105, 106, 107, 108];
        let inputs = [20, 20, 20, 20, 30, 40, 40, 50];
        let input_sizes = [5_120, 5_120, 5_120, 5_120, 6_144, 5_120, 5_120, 17_408];
        let output_sizes = [10_240, 6_144, 48, 48, 5_120, 17_408, 17_408, 5_120];
        let projections = std::array::from_fn(|index| Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: inputs[index],
            weight_bf16_device_address: 60 + index as u64,
            output_f32_device_address: outputs[index],
            rows: 1,
            input_size: input_sizes[index],
            output_size: output_sizes[index],
            reserved: [0; 8],
        });
        Qwen36Bf16LinearFullBlockCallV1 {
            abi_version: QWEN36_BF16_LINEAR_FULL_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16LinearFullBlockCallV1>() as u32,
            block_ordinal: 1,
            reserved_u32: 0,
            stream_address: 77,
            projections,
            linear_attention: Bf16LinearAttentionStepCallV1 {
                abi_version: BF16_LINEAR_ATTENTION_STEP_ABI_V1,
                struct_size: size_of::<Bf16LinearAttentionStepCallV1>() as u32,
                block_ordinal: 1,
                rows: 1,
                conv_silu_qk_norm_rows_function_handle: 1,
                recurrent_rows_function_handle: 2,
                qkv_input_device_address: outputs[0],
                qkv_output_device_address: 201,
                z_device_address: outputs[1],
                alpha_device_address: outputs[2],
                beta_device_address: outputs[3],
                conv_tail_device_address: 202,
                recurrent_state_device_address: 203,
                conv_device_address: 204,
                a_state_device_address: 205,
                dt_bias_device_address: 206,
                linear_norm_device_address: 207,
                output_device_address: 30,
                qkv_dim: 10_240,
                num_k_heads: 16,
                num_v_heads: 48,
                head_k_dim: 128,
                head_v_dim: 128,
                conv_kernel: 4,
                tail_rows: 3,
                direct_ssm_a: 0,
                fast_silu: 0,
                kv_head_modulo_mapping: 0,
                recurrent_numeric_policy: 3,
                conv_silu_numeric_policy: 2,
                reserved_u32: 0,
                epsilon: 1.0e-6,
                reserved_f32: 0.0,
                stream_address: 77,
                execution_contract_sha256: [9; 32],
                reserved: [0; 8],
            },
            input_hidden_f32_device_address: 10,
            input_norm_f32_device_address: 11,
            linear_input_bf16_device_address: 20,
            mixer_output_bf16_device_address: 30,
            post_attention_norm_f32_device_address: 12,
            ffn_input_bf16_device_address: 40,
            activated_bf16_device_address: 50,
            input_norm_function_handle: 3,
            residual_norm_bf16_function_handle: 4,
            activation_function_handle: 5,
            residual_add_function_handle: 6,
            hidden_size: 5_120,
            intermediate_size: 17_408,
            input_norm_epsilon: 1.0e-6,
            residual_norm_epsilon: 1.0e-6,
            residual_scale: 1.0,
            reserved_f32: 0.0,
            execution_contract_sha256: [9; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn complete_linear_block_relationship_is_admitted() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn wrong_recurrent_output_type_boundary_fails_closed() {
        let mut call = valid_call();
        call.linear_attention.output_device_address = 999;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn success_result_requires_complete_deferred_transaction() {
        let mut result = Qwen36Bf16LinearFullBlockResultV1 {
            status: QWEN36_BF16_LINEAR_FULL_BLOCK_STATUS_OK,
            projection_launch_count: 8,
            pointwise_launch_count: 4,
            linear_body_launch_count: 2,
            completion_deferred_to_caller: 1,
            block_ordinal: 1,
            execution_ordinal: 1,
            execution_contract_sha256: [9; 32],
            ..Qwen36Bf16LinearFullBlockResultV1::empty()
        };
        assert!(result.is_well_formed());
        result.linear_body_launch_count = 1;
        assert!(!result.is_well_formed());
    }
}
