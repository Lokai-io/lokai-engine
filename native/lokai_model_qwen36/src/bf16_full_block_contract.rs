//! Stable private ABI for one complete Qwen dense BF16 PB1 full-attention block.

use lokai_backend_cuda::bf16_projection_component_contract::Bf16ProjectionSessionExecuteV1;
use std::mem::size_of;

pub const QWEN36_BF16_FULL_BLOCK_ABI_V1: u32 = 1;
pub const QWEN36_BF16_FULL_BLOCK_PROJECTION_COUNT: usize = 7;
pub const QWEN36_BF16_FULL_BLOCK_CAP_PB1_EXACT: u64 = 1 << 0;
pub const QWEN36_BF16_FULL_BLOCK_STATUS_OK: i32 = 0;
pub const QWEN36_BF16_FULL_BLOCK_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN36_BF16_FULL_BLOCK_STATUS_NOT_APPLICABLE: i32 = -2;
pub const QWEN36_BF16_FULL_BLOCK_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Qwen36Bf16FullBlockSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16FullBlockSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FullBlockSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_FULL_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.stream_address != 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

/// Projection order is q, k, v, o, gate, up, down.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16FullBlockCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub stream_address: u64,
    pub projections: [Bf16ProjectionSessionExecuteV1; QWEN36_BF16_FULL_BLOCK_PROJECTION_COUNT],
    pub input_hidden_f32_device_address: u64,
    pub input_norm_f32_device_address: u64,
    pub attention_input_bf16_device_address: u64,
    pub q_norm_f32_device_address: u64,
    pub k_norm_f32_device_address: u64,
    pub rotary_cos_f32_device_address: u64,
    pub rotary_sin_f32_device_address: u64,
    pub k_cache_f32_device_address: u64,
    pub v_cache_f32_device_address: u64,
    pub attention_output_bf16_device_address: u64,
    pub post_attention_norm_f32_device_address: u64,
    pub ffn_input_bf16_device_address: u64,
    pub activated_bf16_device_address: u64,
    pub input_norm_function_handle: u64,
    pub append_function_handle: u64,
    pub attention_function_handle: u64,
    pub residual_norm_bf16_function_handle: u64,
    pub activation_function_handle: u64,
    pub residual_add_function_handle: u64,
    pub cache_rows_before: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rope_dim: u64,
    pub epsilon: f32,
    pub residual_scale: f32,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FullBlockCallV1 {
    pub fn is_well_formed(&self) -> bool {
        if self.abi_version != QWEN36_BF16_FULL_BLOCK_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.block_ordinal >= 64
            || self.reserved_u32 != 0
            || self.stream_address == 0
            || self.hidden_size != 5_120
            || self.intermediate_size != 17_408
            || self.heads != 24
            || self.kv_heads != 4
            || self.head_dim != 256
            || self.rope_dim != 64
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || self.residual_scale.to_bits() != 1.0f32.to_bits()
            || self.execution_contract_sha256 == [0; 32]
            || self.reserved != [0; 8]
            || [
                self.input_norm_function_handle,
                self.append_function_handle,
                self.attention_function_handle,
                self.residual_norm_bf16_function_handle,
                self.activation_function_handle,
                self.residual_add_function_handle,
            ]
            .contains(&0)
            || [
                self.input_hidden_f32_device_address,
                self.input_norm_f32_device_address,
                self.attention_input_bf16_device_address,
                self.q_norm_f32_device_address,
                self.k_norm_f32_device_address,
                self.rotary_cos_f32_device_address,
                self.rotary_sin_f32_device_address,
                self.k_cache_f32_device_address,
                self.v_cache_f32_device_address,
                self.attention_output_bf16_device_address,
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

        let [q, k, v, o, gate, up, down] = &self.projections;
        if [q, k, v].iter().any(|projection| {
            projection.input_bf16_device_address != self.attention_input_bf16_device_address
                || projection.input_size != self.hidden_size
        }) || q.output_size != self.heads * self.head_dim * 2
            || k.output_size != self.kv_heads * self.head_dim
            || v.output_size != self.kv_heads * self.head_dim
            || o.input_bf16_device_address != self.attention_output_bf16_device_address
            || o.input_size != self.heads * self.head_dim
            || o.output_size != self.hidden_size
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
pub struct Qwen36Bf16FullBlockResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub projection_launch_count: u32,
    pub pointwise_launch_count: u32,
    pub attention_launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub block_ordinal: u32,
    pub cache_rows_after: u64,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FullBlockResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN36_BF16_FULL_BLOCK_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN36_BF16_FULL_BLOCK_STATUS_INVALID_ARGUMENT,
            projection_launch_count: 0,
            pointwise_launch_count: 0,
            attention_launch_count: 0,
            completion_deferred_to_caller: 0,
            block_ordinal: 0,
            cache_rows_after: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_FULL_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.projection_launch_count <= 7
            && self.pointwise_launch_count <= 4
            && self.attention_launch_count <= 2
            && self.completion_deferred_to_caller <= 1
            && self.block_ordinal < 64
            && self.reserved == [0; 8]
            && (self.status != QWEN36_BF16_FULL_BLOCK_STATUS_OK
                || (self.projection_launch_count == 7
                    && self.pointwise_launch_count == 4
                    && self.attention_launch_count == 2
                    && self.completion_deferred_to_caller == 1
                    && self.cache_rows_after > 0
                    && self.execution_ordinal > 0
                    && self.execution_contract_sha256 != [0; 32]))
    }
}

pub type Qwen36Bf16FullBlockCreateFnV1 = unsafe extern "C" fn(
    request: *const Qwen36Bf16FullBlockSessionOpenV1,
    session_out: *mut Qwen36Bf16FullBlockSessionHandleV1,
) -> i32;
pub type Qwen36Bf16FullBlockExecuteFnV1 = unsafe extern "C" fn(
    session: Qwen36Bf16FullBlockSessionHandleV1,
    call: *const Qwen36Bf16FullBlockCallV1,
    result: *mut Qwen36Bf16FullBlockResultV1,
) -> i32;
pub type Qwen36Bf16FullBlockDestroyFnV1 =
    unsafe extern "C" fn(session: Qwen36Bf16FullBlockSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen36Bf16FullBlockComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen36Bf16FullBlockCreateFnV1>,
    pub execute_block: Option<Qwen36Bf16FullBlockExecuteFnV1>,
    pub destroy_session: Option<Qwen36Bf16FullBlockDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Qwen36Bf16FullBlockComponentV1 {}

impl Qwen36Bf16FullBlockComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_FULL_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == QWEN36_BF16_FULL_BLOCK_CAP_PB1_EXACT
            && self.create_session.is_some()
            && self.execute_block.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Qwen36Bf16FullBlockComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Qwen36Bf16FullBlockComponentV1;

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_backend_cuda::bf16_projection_component_contract::BF16_PROJECTION_SESSION_ABI_V1;

    fn projection(
        input: u64,
        weight: u64,
        output: u64,
        input_size: u64,
        output_size: u64,
    ) -> Bf16ProjectionSessionExecuteV1 {
        Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: input,
            weight_bf16_device_address: weight,
            output_f32_device_address: output,
            rows: 1,
            input_size,
            output_size,
            reserved: [0; 8],
        }
    }

    fn valid_call() -> Qwen36Bf16FullBlockCallV1 {
        let attention_input = 20;
        let attention_output = 30;
        let ffn_input = 40;
        let activated = 50;
        Qwen36Bf16FullBlockCallV1 {
            abi_version: QWEN36_BF16_FULL_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16FullBlockCallV1>() as u32,
            block_ordinal: 3,
            reserved_u32: 0,
            stream_address: 1,
            projections: [
                projection(attention_input, 101, 201, 5_120, 12_288),
                projection(attention_input, 102, 202, 5_120, 1_024),
                projection(attention_input, 103, 203, 5_120, 1_024),
                projection(attention_output, 104, 204, 6_144, 5_120),
                projection(ffn_input, 105, 205, 5_120, 17_408),
                projection(ffn_input, 106, 206, 5_120, 17_408),
                projection(activated, 107, 207, 17_408, 5_120),
            ],
            input_hidden_f32_device_address: 10,
            input_norm_f32_device_address: 11,
            attention_input_bf16_device_address: attention_input,
            q_norm_f32_device_address: 12,
            k_norm_f32_device_address: 13,
            rotary_cos_f32_device_address: 14,
            rotary_sin_f32_device_address: 15,
            k_cache_f32_device_address: 16,
            v_cache_f32_device_address: 17,
            attention_output_bf16_device_address: attention_output,
            post_attention_norm_f32_device_address: 18,
            ffn_input_bf16_device_address: ffn_input,
            activated_bf16_device_address: activated,
            input_norm_function_handle: 1,
            append_function_handle: 2,
            attention_function_handle: 3,
            residual_norm_bf16_function_handle: 4,
            activation_function_handle: 5,
            residual_add_function_handle: 6,
            cache_rows_before: 0,
            hidden_size: 5_120,
            intermediate_size: 17_408,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            rope_dim: 64,
            epsilon: 1.0e-6,
            residual_scale: 1.0,
            execution_contract_sha256: [9; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn complete_full_block_relationship_is_admitted() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn broken_projection_chain_fails_closed() {
        let mut call = valid_call();
        call.projections[4].input_bf16_device_address = 999;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn success_requires_all_thirteen_deferred_launches() {
        let mut result = Qwen36Bf16FullBlockResultV1 {
            status: QWEN36_BF16_FULL_BLOCK_STATUS_OK,
            projection_launch_count: 7,
            pointwise_launch_count: 4,
            attention_launch_count: 2,
            completion_deferred_to_caller: 1,
            block_ordinal: 3,
            cache_rows_after: 1,
            execution_ordinal: 1,
            execution_contract_sha256: [9; 32],
            ..Qwen36Bf16FullBlockResultV1::empty()
        };
        assert!(result.is_well_formed());
        result.pointwise_launch_count = 3;
        assert!(!result.is_well_formed());
    }
}
