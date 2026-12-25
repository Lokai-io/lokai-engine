//! Stable private ABI for one dense-Qwen BF16 PB1 full-attention block island.

use lokai_backend_cuda::bf16_projection_component_contract::Bf16ProjectionSessionExecuteV1;
use std::mem::size_of;

pub const QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1: u32 = 1;
pub const QWEN36_BF16_FULL_ATTENTION_BLOCK_CAP_PB1_EXACT: u64 = 1 << 0;
pub const QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_OK: i32 = 0;
pub const QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_NOT_APPLICABLE: i32 = -2;
pub const QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Qwen36Bf16FullAttentionBlockSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16FullAttentionBlockSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FullAttentionBlockSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.stream_address != 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16FullAttentionBlockCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub stream_address: u64,
    pub q: Bf16ProjectionSessionExecuteV1,
    pub k: Bf16ProjectionSessionExecuteV1,
    pub v: Bf16ProjectionSessionExecuteV1,
    pub o: Bf16ProjectionSessionExecuteV1,
    pub append_function_handle: u64,
    pub attention_function_handle: u64,
    pub q_norm_f32_device_address: u64,
    pub k_norm_f32_device_address: u64,
    pub rotary_cos_f32_device_address: u64,
    pub rotary_sin_f32_device_address: u64,
    pub k_cache_f32_device_address: u64,
    pub v_cache_f32_device_address: u64,
    pub attention_output_bf16_device_address: u64,
    pub cache_rows_before: u64,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub epsilon: f32,
    pub reserved_f32: f32,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FullAttentionBlockCallV1 {
    pub fn is_well_formed(&self) -> bool {
        if self.abi_version != QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.block_ordinal >= 64
            || self.reserved_u32 != 0
            || self.stream_address == 0
            || self.append_function_handle == 0
            || self.attention_function_handle == 0
            || self.q_norm_f32_device_address == 0
            || self.k_norm_f32_device_address == 0
            || self.rotary_cos_f32_device_address == 0
            || self.rotary_sin_f32_device_address == 0
            || self.k_cache_f32_device_address == 0
            || self.v_cache_f32_device_address == 0
            || self.attention_output_bf16_device_address == 0
            || self.heads != 24
            || self.kv_heads != 4
            || self.head_dim != 256
            || self.rope_dim != 64
            || self.cache_rows_before >= 32_768
            || self.epsilon.to_bits() != 1.0e-6f32.to_bits()
            || self.reserved_f32.to_bits() != 0
            || self.execution_contract_sha256 == [0; 32]
            || self.reserved != [0; 8]
            || !self.q.is_well_formed()
            || !self.k.is_well_formed()
            || !self.v.is_well_formed()
            || !self.o.is_well_formed()
        {
            return false;
        }
        let query_width = u64::from(self.heads) * u64::from(self.head_dim) * 2;
        let kv_width = u64::from(self.kv_heads) * u64::from(self.head_dim);
        let value_width = u64::from(self.heads) * u64::from(self.head_dim);
        if self.q.rows != 1
            || self.k.rows != 1
            || self.v.rows != 1
            || self.o.rows != 1
            || self.k.input_bf16_device_address != self.q.input_bf16_device_address
            || self.v.input_bf16_device_address != self.q.input_bf16_device_address
            || self.k.input_size != self.q.input_size
            || self.v.input_size != self.q.input_size
            || self.q.output_size != query_width
            || self.k.output_size != kv_width
            || self.v.output_size != kv_width
            || self.o.input_bf16_device_address != self.attention_output_bf16_device_address
            || self.o.input_size != value_width
            || self.o.output_size != self.q.input_size
        {
            return false;
        }
        let mut weights = [
            self.q.weight_bf16_device_address,
            self.k.weight_bf16_device_address,
            self.v.weight_bf16_device_address,
            self.o.weight_bf16_device_address,
        ];
        weights.sort_unstable();
        if weights.windows(2).any(|pair| pair[0] == pair[1]) {
            return false;
        }
        let mut outputs = [
            self.q.output_f32_device_address,
            self.k.output_f32_device_address,
            self.v.output_f32_device_address,
            self.attention_output_bf16_device_address,
            self.o.output_f32_device_address,
        ];
        outputs.sort_unstable();
        !outputs.windows(2).any(|pair| pair[0] == pair[1])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16FullAttentionBlockResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub projection_launch_count: u32,
    pub attention_launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub cache_rows_after: u64,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FullAttentionBlockResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_INVALID_ARGUMENT,
            projection_launch_count: 0,
            attention_launch_count: 0,
            completion_deferred_to_caller: 0,
            block_ordinal: 0,
            reserved_u32: 0,
            cache_rows_after: 0,
            execution_ordinal: 0,
            elapsed_us: 0,
            execution_contract_sha256: [0; 32],
            reserved: [0; 8],
        }
    }

    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.projection_launch_count <= 4
            && self.attention_launch_count <= 2
            && self.completion_deferred_to_caller <= 1
            && self.block_ordinal < 64
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
            && (self.status != QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_OK
                || (self.projection_launch_count == 4
                    && self.attention_launch_count == 2
                    && self.completion_deferred_to_caller == 1
                    && self.cache_rows_after > 0
                    && self.execution_ordinal > 0
                    && self.execution_contract_sha256 != [0; 32]))
    }
}

pub type Qwen36Bf16FullAttentionBlockCreateFnV1 = unsafe extern "C" fn(
    request: *const Qwen36Bf16FullAttentionBlockSessionOpenV1,
    session_out: *mut Qwen36Bf16FullAttentionBlockSessionHandleV1,
) -> i32;
pub type Qwen36Bf16FullAttentionBlockExecuteFnV1 = unsafe extern "C" fn(
    session: Qwen36Bf16FullAttentionBlockSessionHandleV1,
    call: *const Qwen36Bf16FullAttentionBlockCallV1,
    result: *mut Qwen36Bf16FullAttentionBlockResultV1,
) -> i32;
pub type Qwen36Bf16FullAttentionBlockDestroyFnV1 =
    unsafe extern "C" fn(session: Qwen36Bf16FullAttentionBlockSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen36Bf16FullAttentionBlockComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen36Bf16FullAttentionBlockCreateFnV1>,
    pub execute_block: Option<Qwen36Bf16FullAttentionBlockExecuteFnV1>,
    pub destroy_session: Option<Qwen36Bf16FullAttentionBlockDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Qwen36Bf16FullAttentionBlockComponentV1 {}

impl Qwen36Bf16FullAttentionBlockComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == QWEN36_BF16_FULL_ATTENTION_BLOCK_CAP_PB1_EXACT
            && self.create_session.is_some()
            && self.execute_block.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Qwen36Bf16FullAttentionBlockComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Qwen36Bf16FullAttentionBlockComponentV1;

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

    fn valid_call() -> Qwen36Bf16FullAttentionBlockCallV1 {
        Qwen36Bf16FullAttentionBlockCallV1 {
            abi_version: QWEN36_BF16_FULL_ATTENTION_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16FullAttentionBlockCallV1>() as u32,
            block_ordinal: 3,
            reserved_u32: 0,
            stream_address: 9,
            q: projection(10, 20, 30, 5_120, 12_288),
            k: projection(10, 21, 31, 5_120, 1_024),
            v: projection(10, 22, 32, 5_120, 1_024),
            o: projection(33, 23, 34, 6_144, 5_120),
            append_function_handle: 40,
            attention_function_handle: 41,
            q_norm_f32_device_address: 42,
            k_norm_f32_device_address: 43,
            rotary_cos_f32_device_address: 44,
            rotary_sin_f32_device_address: 45,
            k_cache_f32_device_address: 46,
            v_cache_f32_device_address: 47,
            attention_output_bf16_device_address: 33,
            cache_rows_before: 0,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            rope_dim: 64,
            epsilon: 1.0e-6,
            reserved_f32: 0.0,
            execution_contract_sha256: [7; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn exact_device_address_relationship_is_admitted() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn mismatched_output_or_geometry_fails_closed() {
        let mut call = valid_call();
        call.o.input_bf16_device_address = 99;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.head_dim = 128;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn success_result_requires_complete_deferred_transaction() {
        let mut result = Qwen36Bf16FullAttentionBlockResultV1 {
            status: QWEN36_BF16_FULL_ATTENTION_BLOCK_STATUS_OK,
            projection_launch_count: 4,
            attention_launch_count: 2,
            completion_deferred_to_caller: 1,
            cache_rows_after: 1,
            execution_ordinal: 1,
            execution_contract_sha256: [7; 32],
            ..Qwen36Bf16FullAttentionBlockResultV1::empty()
        };
        assert!(result.is_well_formed());
        result.attention_launch_count = 1;
        assert!(!result.is_well_formed());
    }
}
