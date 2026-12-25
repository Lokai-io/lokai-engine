//! Stable private ABI for one dense-Qwen BF16 PB1 FFN block island.

use lokai_backend_cuda::bf16_projection_component_contract::Bf16ProjectionSessionExecuteV1;
use std::mem::size_of;

pub const QWEN36_BF16_FFN_BLOCK_ABI_V1: u32 = 1;
pub const QWEN36_BF16_FFN_BLOCK_CAP_PB1_EXACT: u64 = 1 << 0;
pub const QWEN36_BF16_FFN_BLOCK_STATUS_OK: i32 = 0;
pub const QWEN36_BF16_FFN_BLOCK_STATUS_INVALID_ARGUMENT: i32 = -1;
pub const QWEN36_BF16_FFN_BLOCK_STATUS_NOT_APPLICABLE: i32 = -2;
pub const QWEN36_BF16_FFN_BLOCK_STATUS_EXECUTION_FAILED: i32 = -3;

pub type Qwen36Bf16FfnBlockSessionHandleV1 = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16FfnBlockSessionOpenV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub stream_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FfnBlockSessionOpenV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_FFN_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.stream_address != 0
            && self.execution_contract_sha256 != [0; 32]
            && self.reserved == [0; 8]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16FfnBlockCallV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub stream_address: u64,
    pub gate: Bf16ProjectionSessionExecuteV1,
    pub up: Bf16ProjectionSessionExecuteV1,
    pub down: Bf16ProjectionSessionExecuteV1,
    pub activation_function_handle: u64,
    pub activated_bf16_device_address: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FfnBlockCallV1 {
    pub fn is_well_formed(&self) -> bool {
        if self.abi_version != QWEN36_BF16_FFN_BLOCK_ABI_V1
            || self.struct_size as usize != size_of::<Self>()
            || self.block_ordinal >= 64
            || self.reserved_u32 != 0
            || self.stream_address == 0
            || self.activation_function_handle == 0
            || self.activated_bf16_device_address == 0
            || self.execution_contract_sha256 == [0; 32]
            || self.reserved != [0; 8]
            || !self.gate.is_well_formed()
            || !self.up.is_well_formed()
            || !self.down.is_well_formed()
        {
            return false;
        }
        if self.gate.rows != 1
            || self.up.rows != self.gate.rows
            || self.down.rows != self.gate.rows
            || self.up.input_bf16_device_address != self.gate.input_bf16_device_address
            || self.up.input_size != self.gate.input_size
            || self.up.output_size != self.gate.output_size
            || self.down.input_bf16_device_address != self.activated_bf16_device_address
            || self.down.input_size != self.gate.output_size
            || self.down.output_size != self.gate.input_size
        {
            return false;
        }
        let mut weights = [
            self.gate.weight_bf16_device_address,
            self.up.weight_bf16_device_address,
            self.down.weight_bf16_device_address,
        ];
        weights.sort_unstable();
        if weights.windows(2).any(|pair| pair[0] == pair[1]) {
            return false;
        }
        let mut outputs = [
            self.gate.output_f32_device_address,
            self.up.output_f32_device_address,
            self.activated_bf16_device_address,
            self.down.output_f32_device_address,
        ];
        outputs.sort_unstable();
        !outputs.windows(2).any(|pair| pair[0] == pair[1])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qwen36Bf16FfnBlockResultV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: i32,
    pub projection_launch_count: u32,
    pub activation_launch_count: u32,
    pub completion_deferred_to_caller: u32,
    pub block_ordinal: u32,
    pub reserved_u32: u32,
    pub execution_ordinal: u64,
    pub elapsed_us: u64,
    pub execution_contract_sha256: [u8; 32],
    pub reserved: [u64; 8],
}

impl Qwen36Bf16FfnBlockResultV1 {
    pub const fn empty() -> Self {
        Self {
            abi_version: QWEN36_BF16_FFN_BLOCK_ABI_V1,
            struct_size: size_of::<Self>() as u32,
            status: QWEN36_BF16_FFN_BLOCK_STATUS_INVALID_ARGUMENT,
            projection_launch_count: 0,
            activation_launch_count: 0,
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
        self.abi_version == QWEN36_BF16_FFN_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && self.projection_launch_count <= 3
            && self.activation_launch_count <= 1
            && self.completion_deferred_to_caller <= 1
            && self.block_ordinal < 64
            && self.reserved_u32 == 0
            && self.reserved == [0; 8]
            && (self.status != QWEN36_BF16_FFN_BLOCK_STATUS_OK
                || (self.projection_launch_count == 3
                    && self.activation_launch_count == 1
                    && self.completion_deferred_to_caller == 1
                    && self.execution_ordinal > 0
                    && self.execution_contract_sha256 != [0; 32]))
    }
}

pub type Qwen36Bf16FfnBlockCreateFnV1 = unsafe extern "C" fn(
    request: *const Qwen36Bf16FfnBlockSessionOpenV1,
    session_out: *mut Qwen36Bf16FfnBlockSessionHandleV1,
) -> i32;
pub type Qwen36Bf16FfnBlockExecuteFnV1 = unsafe extern "C" fn(
    session: Qwen36Bf16FfnBlockSessionHandleV1,
    call: *const Qwen36Bf16FfnBlockCallV1,
    result: *mut Qwen36Bf16FfnBlockResultV1,
) -> i32;
pub type Qwen36Bf16FfnBlockDestroyFnV1 =
    unsafe extern "C" fn(session: Qwen36Bf16FfnBlockSessionHandleV1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen36Bf16FfnBlockComponentV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub module_id_ptr: *const u8,
    pub module_id_len: u64,
    pub capability_flags: u64,
    pub create_session: Option<Qwen36Bf16FfnBlockCreateFnV1>,
    pub execute_block: Option<Qwen36Bf16FfnBlockExecuteFnV1>,
    pub destroy_session: Option<Qwen36Bf16FfnBlockDestroyFnV1>,
    pub reserved: [u64; 8],
}

unsafe impl Sync for Qwen36Bf16FfnBlockComponentV1 {}

impl Qwen36Bf16FfnBlockComponentV1 {
    pub fn is_well_formed(&self) -> bool {
        self.abi_version == QWEN36_BF16_FFN_BLOCK_ABI_V1
            && self.struct_size as usize == size_of::<Self>()
            && !self.module_id_ptr.is_null()
            && self.module_id_len > 0
            && self.capability_flags == QWEN36_BF16_FFN_BLOCK_CAP_PB1_EXACT
            && self.create_session.is_some()
            && self.execute_block.is_some()
            && self.destroy_session.is_some()
            && self.reserved == [0; 8]
    }
}

pub type Qwen36Bf16FfnBlockComponentEntrypointV1 =
    unsafe extern "C" fn(host_abi_version: u32) -> *const Qwen36Bf16FfnBlockComponentV1;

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

    fn valid_call() -> Qwen36Bf16FfnBlockCallV1 {
        Qwen36Bf16FfnBlockCallV1 {
            abi_version: QWEN36_BF16_FFN_BLOCK_ABI_V1,
            struct_size: size_of::<Qwen36Bf16FfnBlockCallV1>() as u32,
            block_ordinal: 0,
            reserved_u32: 0,
            stream_address: 9,
            gate: projection(10, 20, 30, 5_120, 17_408),
            up: projection(10, 21, 31, 5_120, 17_408),
            down: projection(32, 22, 33, 17_408, 5_120),
            activation_function_handle: 40,
            activated_bf16_device_address: 32,
            execution_contract_sha256: [7; 32],
            reserved: [0; 8],
        }
    }

    #[test]
    fn exact_gate_up_activation_down_relationship_is_admitted() {
        assert!(valid_call().is_well_formed());
    }

    #[test]
    fn mismatched_activation_or_shape_fails_closed() {
        let mut call = valid_call();
        call.down.input_bf16_device_address = 99;
        assert!(!call.is_well_formed());
        call = valid_call();
        call.up.output_size -= 1;
        assert!(!call.is_well_formed());
    }

    #[test]
    fn success_result_requires_complete_deferred_transaction() {
        let mut result = Qwen36Bf16FfnBlockResultV1 {
            status: QWEN36_BF16_FFN_BLOCK_STATUS_OK,
            projection_launch_count: 3,
            activation_launch_count: 1,
            completion_deferred_to_caller: 1,
            execution_ordinal: 1,
            execution_contract_sha256: [7; 32],
            ..Qwen36Bf16FfnBlockResultV1::empty()
        };
        assert!(result.is_well_formed());
        result.activation_launch_count = 0;
        assert!(!result.is_well_formed());
    }
}
