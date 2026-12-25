//! Stable private ABI for one Qwen dense BF16 PB1 linear-attention block island.

use lokai_backend_cuda::bf16_linear_attention_component_contract::Bf16LinearAttentionStepCallV1;
use lokai_backend_cuda::bf16_projection_component_contract::Bf16ProjectionSessionExecuteV1;
use std::mem::size_of;

pub const QWEN36_BF16_LINEAR_BLOCK_ABI_V1: u32 = 1;
pub const QWEN36_BF16_LINEAR_BLOCK_PROJECTION_COUNT: usize = 4;
pub const QWEN36_BF16_LINEAR_BLOCK_CAP_PB1_EXACT: u64 = 1 << 0;
pub const QWEN36_BF16_LINEAR_BLOCK_STATUS_OK: i32 = 0;
pub const QWEN36_BF16_LINEAR_BLOCK_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN36_BF16_LINEAR_BLOCK_STATUS_NOT_APPLICABLE: i32 = -2;
pub const QWEN36_BF16_LINEAR_BLOCK_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Qwen36Bf16LinearBlockSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearBlockSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearBlockSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearBlockCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub projections: [Bf16ProjectionSessionExecuteV1; QWEN36_BF16_LINEAR_BLOCK_PROJECTION_COUNT],
    pub linear_attention: Bf16LinearAttentionStepCallV1,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearBlockCallV1 {
    pub fn is_well_formed(&self) -> bool {
        if self.abi_version != QWEN36_BF16_LINEAR_BLOCK_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.execution_contract_sha256 == [0; 32]
            || self.reserved != [0; 8]
            || !self.linear_attention.is_well_formed()
            || self.linear_attention.rows != 1
            || self.linear_attention.stream_address != self.stream_address
            || self.linear_attention.execution_contract_sha256 != self.execution_contract_sha256
            || self.projections.iter().any(|projection| {
                !projection.is_well_formed()
                    || projection.rows != 1
                    || projection.reserved != [0; 8]
            })
        {
            return false;
        }

        let input_address = self.projections[0].input_bf16_device_address;
        let input_size = self.projections[0].input_size;
        if self.projections.iter().any(|projection| {
            projection.input_bf16_device_address != input_address
                || projection.input_size != input_size
        }) {
            return false;
        }

        let value_dim = self
            .linear_attention
            .num_v_heads
            .checked_mul(self.linear_attention.head_v_dim);
        let Some(value_dim) = value_dim else {
            return false;
        };
        let expected_outputs = [
            self.linear_attention.qkv_dim,
            value_dim,
            self.linear_attention.num_v_heads,
            self.linear_attention.num_v_heads,
        ];
        let expected_addresses = [
            self.linear_attention.qkv_input_device_address,
            self.linear_attention.z_device_address,
            self.linear_attention.alpha_device_address,
            self.linear_attention.beta_device_address,
        ];
        for (index, projection) in self.projections.iter().enumerate() {
            if projection.output_size != expected_outputs[index]
                || projection.output_f32_device_address != expected_addresses[index]
            {
                return false;
            }
        }

        let mut outputs = expected_addresses;
        outputs.sort_unstable();
        if outputs.windows(2).any(|pair| pair[0] == pair[1]) {
            return false;
        }
        let mut weights = self
            .projections
            .map(|projection| projection.weight_bf16_device_address);
        weights.sort_unstable();
        !weights.windows(2).any(|pair| pair[0] == pair[1])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16LinearBlockResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub projection_launch_count: u32,
    pub body_launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16LinearBlockResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN36_BF16_LINEAR_BLOCK_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN36_BF16_LINEAR_BLOCK_STATUS_INVALID_ARGUMENT,
            projection_launch_count: 0,
            body_launch_count: 0,
            completion_deferred_to_caller: 0,
            block_ordinal: 0,
            reserved_u32: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.projection_launch_count <= 4
            && self.body_launch_count <= 3
            && self.completion_deferred_to_caller <= 1
            && self.block_ordinal < 64
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
            && (self.status != QWEN36_BF16_LINEAR_BLOCK_STATUS_OK
                || (self.projection_launch_count == 4
                    && self.body_launch_count > 0
                    && self.completion_deferred_to_caller == 1
                    && self.execution_ordinal > 0
                    && self.execution_contract_sha256 != [0; 32]))
    }
}

pub type Qwen36Bf16LinearBlockCreateFnV1 = unsafe extern "C" fn(
    request: *const Qwen36Bf16LinearBlockSessionOpenV1,
    session_out: *mut Qwen36Bf16LinearBlockSessionHandleV1,
) -> i32;
pub type Qwen36Bf16LinearBlockExecuteFnV1 = unsafe extern "C" fn(
    session: Qwen36Bf16LinearBlockSessionHandleV1,
    call: *const Qwen36Bf16LinearBlockCallV1,
    result: *mut Qwen36Bf16LinearBlockResultV1,
) -> i32;
pub type Qwen36Bf16LinearBlockDestroyFnV1 =
    unsafe extern "C" fn(session: Qwen36Bf16LinearBlockSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen36Bf16LinearBlockComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen36Bf16LinearBlockCreateFnV1>,
    pub execute_block: Option<Qwen36Bf16LinearBlockExecuteFnV1>,
    pub destroy_session: Option<Qwen36Bf16LinearBlockDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Qwen36Bf16LinearBlockComponentV1 {}

impl Qwen36Bf16LinearBlockComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_LINEAR_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == QWEN36_BF16_LINEAR_BLOCK_CAP_PB1_EXACT
            && self.create_session.is_some()
            && self.execute_block.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Qwen36Bf16LinearBlockComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Qwen36Bf16LinearBlockComponentV1;

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_backend_cuda::bf16_linear_attention_component_contract::{
        BF16_LINEAR_ATTENTION_STEP_ABI_V1, BF16_LINEAR_ATTENTION_STEP_STATUS_OK,
    };
    use lokai_backend_cuda::bf16_projection_component_contract::{
        BF16_PROJECTION_SESSION_ABI_V1, BF16_PROJECTION_SESSION_STATUS_OK,
    };

    fn valid_call() -> Qwen36Bf16LinearBlockCallV1 {
        let outputs = [101, 102, 103, 104];
        let output_sizes = [10_240, 6_144, 48, 48];
        let projections = std::array::from_fn(|index| Bf16ProjectionSessionExecuteV1 {
            abi_version: BF16_PROJECTION_SESSION_ABI_V1,
            struct_size: size_of::<Bf16ProjectionSessionExecuteV1>() as u32,
            input_bf16_device_address: 10,
            weight_bf16_device_address: 20 + index as u64,
            output_f32_device_address: outputs[index],
            rows: 1,
            input_size: 5_120,
            output_size: output_sizes[index],
            reserved: [0; 8],
        });
        Qwen36Bf16LinearBlockCallV1 {
            abi_version: QWEN36_BF16_LINEAR_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16LinearBlockCallV1>() as u32,
            stream_address: 77,
            projections,
            linear_attention: Bf16LinearAttentionStepCallV1 {
                abi_version: BF16_LINEAR_ATTENTION_STEP_ABI_V1,
                struct_size: size_of::<Bf16LinearAttentionStepCallV1>() as u32,
                block_ordinal: 3,
                rows: 1,
                conv_silu_qk_norm_rows_function_handle: 1,
                recurrent_rows_function_handle: 2,
                qkv_input_device_address: outputs[0],
                qkv_output_device_address: 105,
                z_device_address: outputs[1],
                alpha_device_address: outputs[2],
                beta_device_address: outputs[3],
                conv_tail_device_address: 106,
                recurrent_state_device_address: 107,
                conv_device_address: 108,
                a_state_device_address: 109,
                dt_bias_device_address: 110,
                linear_norm_device_address: 111,
                output_device_address: 112,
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
            execution_contract_sha256: [9; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn exact_projection_to_body_relationship_is_admitted() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn mismatched_output_or_contract_fails_closed() {
        let mut call = valid_call();
        call.projections[2].output_f32_device_address = 999;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.linear_attention.execution_contract_sha256 = [8; 32];
        assert!(!call.is_well_formed());
    }

    #[test]
    fn success_result_requires_complete_deferred_transaction() {
        let mut result = Qwen36Bf16LinearBlockResultV1 {
            status: QWEN36_BF16_LINEAR_BLOCK_STATUS_OK,
            projection_launch_count: 4,
            body_launch_count: 2,
            completion_deferred_to_caller: 1,
            block_ordinal: 3,
            execution_ordinal: 1,
            execution_contract_sha256: [9; 32],
            ..Qwen36Bf16LinearBlockResultV1::empty()
        };
        assert!(result.is_well_formed());
        result.completion_deferred_to_caller = 0;
        assert!(!result.is_well_formed());
    }

    #[test]
    fn imported_status_contracts_remain_zero_success() {
        assert_eq!(BF16_PROJECTION_SESSION_STATUS_OK, 0);
        assert_eq!(BF16_LINEAR_ATTENTION_STEP_STATUS_OK, 0);
    }
}
