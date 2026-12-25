//! Stable ABI for one standard-Qwen3 BF16 cached-decode transformer block.

use std::mem::size_of;

pub const QWEN3_BF16_BLOCK_ABI_V1: u32 = 1;
pub const QWEN3_BF16_BLOCK_CAP_PB1_CAUSAL_GQA: u64 = 1 << 0;
pub const QWEN3_BF16_BLOCK_STATUS_OK: i32 = 0;
pub const QWEN3_BF16_BLOCK_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN3_BF16_BLOCK_STATUS_NOT_APPLICABLE: i32 = -2;
pub const QWEN3_BF16_BLOCK_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Qwen3Bf16BlockSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen3Bf16ProjectionCallV1 {
    pub input_bf16_device_address: u64,
    pub weight_bf16_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: u64,
    pub input_size: u64,
    pub output_size: u64,
}

impl Qwen3Bf16ProjectionCallV1 {
    pub fn is_well_formed(&self) -> bool {
        self.input_bf16_device_address != 0
            && self.weight_bf16_device_address != 0
            && self.output_f32_device_address != 0
            && self.rows == 1
            && self.input_size > 0
            && self.output_size > 0
            && self.input_size <= i32::MAX as u64
            && self.output_size <= i32::MAX as u64
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Bf16BlockSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub cuda_architecture: u32,
    pub reserved_u32: u32,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen3Bf16BlockSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN3_BF16_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && (50..=999).contains(&self.cuda_architecture)
            && self.reserved_u32 == 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Bf16BlockCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub layer_count: u32,
    pub stream_address: u64,
    pub hidden_f32_device_address: u64,
    pub input_norm_scale_bf16_device_address: u64,
    pub post_attention_norm_scale_bf16_device_address: u64,
    pub q_norm_scale_bf16_device_address: u64,
    pub k_norm_scale_bf16_device_address: u64,
    pub normalized_input_bf16_device_address: u64,
    pub projected_q_f32_device_address: u64,
    pub projected_k_f32_device_address: u64,
    pub projected_v_f32_device_address: u64,
    pub rotary_cos_f32_device_address: u64,
    pub rotary_sin_f32_device_address: u64,
    pub k_cache_f32_device_address: u64,
    pub v_cache_f32_device_address: u64,
    pub attention_output_bf16_device_address: u64,
    pub attention_delta_f32_device_address: u64,
    pub post_attention_norm_bf16_device_address: u64,
    pub gate_f32_device_address: u64,
    pub up_f32_device_address: u64,
    pub activated_bf16_device_address: u64,
    pub down_f32_device_address: u64,
    pub cache_rows_before: u64,
    pub cache_capacity_rows: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub attention_heads: u64,
    pub key_value_heads: u64,
    pub head_dim: u64,
    pub rope_dim: u64,
    pub rope_theta: f32,
    pub epsilon: f32,
    /// Ordered Q, K, V, O, gate, up, and down projections.
    pub projections: [Qwen3Bf16ProjectionCallV1; 7],
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen3Bf16BlockCallV1 {
    pub fn is_well_formed(&self) -> bool {
        let query_width = self.attention_heads.checked_mul(self.head_dim);
        let key_value_width = self.key_value_heads.checked_mul(self.head_dim);
        if self.abi_version != QWEN3_BF16_BLOCK_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.layer_count == 0
            || self.block_ordinal >= self.layer_count
            || self.cache_rows_before >= self.cache_capacity_rows
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.attention_heads == 0
            || self.key_value_heads == 0
            || self.attention_heads % self.key_value_heads != 0
            || !(32..=256).contains(&self.head_dim)
            || !self.head_dim.is_power_of_two()
            || self.rope_dim == 0
            || self.rope_dim > self.head_dim
            || self.rope_dim % 2 != 0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || self.execution_contract_sha256 == [0; 32]
            || self.reserved != [0; 8]
            || !self
                .projections
                .iter()
                .all(Qwen3Bf16ProjectionCallV1::is_well_formed)
        {
            return false;
        }
        let addresses = [
            self.hidden_f32_device_address,
            self.input_norm_scale_bf16_device_address,
            self.post_attention_norm_scale_bf16_device_address,
            self.q_norm_scale_bf16_device_address,
            self.k_norm_scale_bf16_device_address,
            self.normalized_input_bf16_device_address,
            self.projected_q_f32_device_address,
            self.projected_k_f32_device_address,
            self.projected_v_f32_device_address,
            self.rotary_cos_f32_device_address,
            self.rotary_sin_f32_device_address,
            self.k_cache_f32_device_address,
            self.v_cache_f32_device_address,
            self.attention_output_bf16_device_address,
            self.attention_delta_f32_device_address,
            self.post_attention_norm_bf16_device_address,
            self.gate_f32_device_address,
            self.up_f32_device_address,
            self.activated_bf16_device_address,
            self.down_f32_device_address,
        ];
        if addresses.iter().any(|address| *address == 0) {
            return false;
        }
        let Some(query_width) = query_width else {
            return false;
        };
        let Some(key_value_width) = key_value_width else {
            return false;
        };
        let [q, k, v, o, gate, up, down] = self.projections;
        q.input_bf16_device_address == self.normalized_input_bf16_device_address
            && k.input_bf16_device_address == self.normalized_input_bf16_device_address
            && v.input_bf16_device_address == self.normalized_input_bf16_device_address
            && q.output_f32_device_address == self.projected_q_f32_device_address
            && k.output_f32_device_address == self.projected_k_f32_device_address
            && v.output_f32_device_address == self.projected_v_f32_device_address
            && q.input_size == self.hidden_size
            && k.input_size == self.hidden_size
            && v.input_size == self.hidden_size
            && q.output_size == query_width
            && k.output_size == key_value_width
            && v.output_size == key_value_width
            && o.input_bf16_device_address == self.attention_output_bf16_device_address
            && o.output_f32_device_address == self.attention_delta_f32_device_address
            && o.input_size == query_width
            && o.output_size == self.hidden_size
            && gate.input_bf16_device_address == self.post_attention_norm_bf16_device_address
            && up.input_bf16_device_address == self.post_attention_norm_bf16_device_address
            && gate.output_f32_device_address == self.gate_f32_device_address
            && up.output_f32_device_address == self.up_f32_device_address
            && gate.input_size == self.hidden_size
            && up.input_size == self.hidden_size
            && gate.output_size == self.intermediate_size
            && up.output_size == self.intermediate_size
            && down.input_bf16_device_address == self.activated_bf16_device_address
            && down.output_f32_device_address == self.down_f32_device_address
            && down.input_size == self.intermediate_size
            && down.output_size == self.hidden_size
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Bf16BlockResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub projection_launch_count: u32,
    pub body_launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub cache_rows_after: u64,
    pub execution_ordinal: u64,
    pub submission_elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen3Bf16BlockResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN3_BF16_BLOCK_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN3_BF16_BLOCK_STATUS_INVALID_ARGUMENT,
            projection_launch_count: 0,
            body_launch_count: 0,
            completion_deferred_to_caller: 0,
            block_ordinal: 0,
            reserved_u32: 0,
            cache_rows_after: 0,
            execution_ordinal: 0,
            submission_elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN3_BF16_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.projection_launch_count <= 7
            && self.body_launch_count <= 7
            && self.completion_deferred_to_caller <= 1
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
    }
}

pub type Qwen3Bf16BlockCreateSessionFnV1 = unsafe extern "C" fn(
    request: *const Qwen3Bf16BlockSessionOpenV1,
    session_out: *mut Qwen3Bf16BlockSessionHandleV1,
) -> i32;
pub type Qwen3Bf16BlockExecuteFnV1 = unsafe extern "C" fn(
    session: Qwen3Bf16BlockSessionHandleV1,
    call: *const Qwen3Bf16BlockCallV1,
    result: *mut Qwen3Bf16BlockResultV1,
) -> i32;
pub type Qwen3Bf16BlockDestroySessionFnV1 =
    unsafe extern "C" fn(session: Qwen3Bf16BlockSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen3Bf16BlockComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen3Bf16BlockCreateSessionFnV1>,
    pub execute_block: Option<Qwen3Bf16BlockExecuteFnV1>,
    pub destroy_session: Option<Qwen3Bf16BlockDestroySessionFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Qwen3Bf16BlockComponentV1 {}

impl Qwen3Bf16BlockComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN3_BF16_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == QWEN3_BF16_BLOCK_CAP_PB1_CAUSAL_GQA
            && self.create_session.is_some()
            && self.execute_block.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn projection(
        input: u64,
        weight: u64,
        output: u64,
        input_size: u64,
        output_size: u64,
    ) -> Qwen3Bf16ProjectionCallV1 {
        Qwen3Bf16ProjectionCallV1 {
            input_bf16_device_address: input,
            weight_bf16_device_address: weight,
            output_f32_device_address: output,
            rows: 1,
            input_size,
            output_size,
        }
    }

    fn valid_call() -> Qwen3Bf16BlockCallV1 {
        let normalized = 10;
        let q = 11;
        let k = 12;
        let v = 13;
        let attention = 18;
        let attention_delta = 19;
        let post_norm = 20;
        let gate = 21;
        let up = 22;
        let activated = 23;
        let down = 24;
        Qwen3Bf16BlockCallV1 {
            abi_version: QWEN3_BF16_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen3Bf16BlockCallV1>() as u32,
            block_ordinal: 0,
            layer_count: 36,
            stream_address: 0,
            hidden_f32_device_address: 1,
            input_norm_scale_bf16_device_address: 2,
            post_attention_norm_scale_bf16_device_address: 3,
            q_norm_scale_bf16_device_address: 4,
            k_norm_scale_bf16_device_address: 5,
            normalized_input_bf16_device_address: normalized,
            projected_q_f32_device_address: q,
            projected_k_f32_device_address: k,
            projected_v_f32_device_address: v,
            rotary_cos_f32_device_address: 14,
            rotary_sin_f32_device_address: 15,
            k_cache_f32_device_address: 16,
            v_cache_f32_device_address: 17,
            attention_output_bf16_device_address: attention,
            attention_delta_f32_device_address: attention_delta,
            post_attention_norm_bf16_device_address: post_norm,
            gate_f32_device_address: gate,
            up_f32_device_address: up,
            activated_bf16_device_address: activated,
            down_f32_device_address: down,
            cache_rows_before: 0,
            cache_capacity_rows: 128,
            hidden_size: 2560,
            intermediate_size: 9728,
            attention_heads: 32,
            key_value_heads: 8,
            head_dim: 128,
            rope_dim: 128,
            rope_theta: 5_000_000.0,
            epsilon: 1.0e-6,
            projections: [
                projection(normalized, 101, q, 2560, 4096),
                projection(normalized, 102, k, 2560, 1024),
                projection(normalized, 103, v, 2560, 1024),
                projection(attention, 104, attention_delta, 4096, 2560),
                projection(post_norm, 105, gate, 2560, 9728),
                projection(post_norm, 106, up, 2560, 9728),
                projection(activated, 107, down, 9728, 2560),
            ],
            execution_contract_sha256: [7; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn exact_production_block_chain_is_admitted() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn qwen36_query_gate_shape_and_broken_pointer_chain_fail_closed() {
        let mut call = valid_call();
        call.projections[0].output_size = 8192;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.projections[6].input_bf16_device_address = 999;
        assert!(!call.is_well_formed());
    }
}
