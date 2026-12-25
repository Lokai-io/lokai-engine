//! Exact same-stream Flux joint-attention launch ownership.

use crate::{
    cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode, CudaNvrtcModule},
    qwen35_block_tail_runtime::{allocate, open_first, pointer_at, symbol, DeviceAllocation},
};
use libc::{c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::time::Instant;

const ATTENTION_SOURCE: &str = include_str!("flux_joint_attention_kernels.cu");
const MAX_SHARED_SCORE_VALUES: usize = (48 * 1024) / std::mem::size_of::<f32>();
const MAX_RESIDENT_WORKSPACE_SLOTS: usize = 4;
const MAX_RESIDENT_WORKSPACE_BYTES: usize = 1024 * 1024 * 1024;
const WORKSPACE_ALIGNMENT: usize = 256;

type CudaFunction = *mut c_void;
type CudaStream = *mut c_void;
type CuLaunchKernel = unsafe extern "C" fn(
    CudaFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CudaStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

#[derive(Clone, Copy)]
struct DriverApi {
    _handle: usize,
    launch_kernel: CuLaunchKernel,
}

unsafe impl Send for DriverApi {}
unsafe impl Sync for DriverApi {}

static DRIVER: OnceLock<Result<DriverApi, String>> = OnceLock::new();

fn driver_api() -> Result<DriverApi, String> {
    DRIVER
        .get_or_init(|| {
            let handle = open_first(&["libcuda.so.1", "libcuda.so"])?;
            unsafe {
                Ok(DriverApi {
                    _handle: handle,
                    launch_kernel: symbol(handle, "cuLaunchKernel")?,
                })
            }
        })
        .clone()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxJointAttentionRequest {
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
    pub context_rows: usize,
    pub image_rows: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub context_q_scale_rows: usize,
    pub context_k_scale_rows: usize,
    pub image_q_scale_rows: usize,
    pub image_k_scale_rows: usize,
    pub visible_len: usize,
    pub rope_offset: usize,
    pub rot_dim: usize,
    pub eps: f32,
    pub scale: f32,
    pub attention_cap: f32,
    pub use_context_q_scale: bool,
    pub use_context_k_scale: bool,
    pub use_image_q_scale: bool,
    pub use_image_k_scale: bool,
    pub tf32_dot: bool,
    pub block_threads: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxJointAttentionReceipt {
    pub elapsed_us: u64,
    pub qk_rope_us: u64,
    pub v_join_us: u64,
    pub attention_us: u64,
    pub launch_count: u64,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxJointResidentAttentionRequest {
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
    pub context_rows: usize,
    pub image_rows: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub context_q_scale_rows: usize,
    pub context_k_scale_rows: usize,
    pub image_q_scale_rows: usize,
    pub image_k_scale_rows: usize,
    pub visible_len: usize,
    pub rope_offset: usize,
    pub rot_dim: usize,
    pub eps: f32,
    pub scale: f32,
    pub attention_cap: f32,
    pub use_context_q_scale: bool,
    pub use_context_k_scale: bool,
    pub use_image_q_scale: bool,
    pub use_image_k_scale: bool,
    pub tf32_dot: bool,
    pub block_threads: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxJointResidentAttentionReceipt {
    pub attention: FluxJointAttentionReceipt,
    pub lease_id: u64,
    pub output_f32_device_address: u64,
    pub output_bytes: usize,
    pub workspace_bytes: usize,
    pub workspace_reused: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResidentWorkspaceLayout {
    q_rope: usize,
    k_rope: usize,
    joined_v: usize,
    output: usize,
    output_bytes: usize,
    bytes: usize,
}

struct ResidentWorkspaceSlot {
    allocation: DeviceAllocation,
    lease_id: u64,
    in_use: bool,
}

pub struct FluxJointAttentionSession {
    _module: CudaNvrtcModule,
    qk_rope_function: usize,
    v_join_function: usize,
    attention_function: usize,
    stream_address: u64,
    resident_workspace_slots: Vec<ResidentWorkspaceSlot>,
    next_resident_lease_id: u64,
}

unsafe impl Send for FluxJointAttentionSession {}

impl FluxJointAttentionSession {
    pub fn create(architecture: &str, stream_address: u64) -> Result<Self, String> {
        let module = bind_bundled_cuda_module(
            "flux_joint_attention_v1",
            "lokai_flux_joint_attention.cu",
            architecture,
            ATTENTION_SOURCE,
            CudaNvrtcMathMode::Default,
        )?;
        let qk_rope_function =
            module.required_function("lokai_flux_qk_rmsnorm_rope_pair_scope2_f32")?;
        let v_join_function = module.required_function("lokai_flux_resident_f32_row_copy2")?;
        let attention_function =
            module.required_function("lokai_flux_attn_direct_batch_workspace_f32")?;
        Ok(Self {
            _module: module,
            qk_rope_function,
            v_join_function,
            attention_function,
            stream_address,
            resident_workspace_slots: Vec::new(),
            next_resident_lease_id: 1,
        })
    }

    pub fn enqueue_resident(
        &mut self,
        request: FluxJointResidentAttentionRequest,
    ) -> Result<FluxJointResidentAttentionReceipt, String> {
        validate_request(resident_request_with_workspace(request, 1, 1, 1, 1, 1, 1))?;
        let layout = resident_workspace_layout(request)?;
        let reusable_index = self
            .resident_workspace_slots
            .iter()
            .position(|slot| !slot.in_use && slot.allocation.bytes >= layout.bytes);
        let (slot_index, workspace_reused) = if let Some(index) = reusable_index {
            (index, true)
        } else {
            if self.resident_workspace_slots.len() >= MAX_RESIDENT_WORKSPACE_SLOTS {
                return Err("flux_joint_attention_resident_workspace_slots_exhausted".into());
            }
            self.resident_workspace_slots.push(ResidentWorkspaceSlot {
                allocation: allocate(layout.bytes, "flux_joint_attention.resident_workspace")?,
                lease_id: 0,
                in_use: false,
            });
            (self.resident_workspace_slots.len() - 1, false)
        };
        let slot = &self.resident_workspace_slots[slot_index];
        let q_rope = pointer_at(&slot.allocation, layout.q_rope)? as usize as u64;
        let k_rope = pointer_at(&slot.allocation, layout.k_rope)? as usize as u64;
        let joined_v = pointer_at(&slot.allocation, layout.joined_v)? as usize as u64;
        let output = pointer_at(&slot.allocation, layout.output)? as usize as u64;
        let image_q_offset = checked_mul(
            checked_mul(
                request.context_rows,
                request.head_count,
                "resident_image_q_rows",
            )?,
            request.head_dim,
            "resident_image_q_values",
        )?
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "flux_joint_attention_resident_image_q_offset_overflow".to_string())?;
        let image_k_offset = checked_mul(
            checked_mul(
                request.context_rows,
                request.head_count_kv,
                "resident_image_k_rows",
            )?,
            request.head_dim,
            "resident_image_k_values",
        )?
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "flux_joint_attention_resident_image_k_offset_overflow".to_string())?;
        let attention = self.enqueue(resident_request_with_workspace(
            request,
            q_rope,
            k_rope,
            q_rope.checked_add(image_q_offset as u64).ok_or_else(|| {
                "flux_joint_attention_resident_image_q_address_overflow".to_string()
            })?,
            k_rope.checked_add(image_k_offset as u64).ok_or_else(|| {
                "flux_joint_attention_resident_image_k_address_overflow".to_string()
            })?,
            joined_v,
            output,
        ))?;
        let lease_id = self.next_resident_lease_id.max(1);
        self.next_resident_lease_id = lease_id.wrapping_add(1).max(1);
        let slot = &mut self.resident_workspace_slots[slot_index];
        slot.lease_id = lease_id;
        slot.in_use = true;
        Ok(FluxJointResidentAttentionReceipt {
            attention,
            lease_id,
            output_f32_device_address: output,
            output_bytes: layout.output_bytes,
            workspace_bytes: slot.allocation.bytes,
            workspace_reused,
        })
    }

    pub fn release_resident(&mut self, lease_id: u64) -> Result<(), String> {
        if lease_id == 0 {
            return Err("flux_joint_attention_resident_lease_id_empty".into());
        }
        let slot = self
            .resident_workspace_slots
            .iter_mut()
            .find(|slot| slot.in_use && slot.lease_id == lease_id)
            .ok_or_else(|| format!("flux_joint_attention_resident_lease_unknown:{lease_id}"))?;
        slot.in_use = false;
        Ok(())
    }

    pub fn enqueue(
        &mut self,
        request: FluxJointAttentionRequest,
    ) -> Result<FluxJointAttentionReceipt, String> {
        validate_request(request)?;
        let started = Instant::now();
        let qk_rope_us = self.launch_qk_rope(request)?;
        let v_join_us = self.launch_v_join(request)?;
        let attention_us = self.launch_attention(request)?;
        Ok(FluxJointAttentionReceipt {
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            qk_rope_us,
            v_join_us,
            attention_us,
            launch_count: 3,
            completion_deferred_to_caller: true,
        })
    }

    fn launch_qk_rope(&self, request: FluxJointAttentionRequest) -> Result<u64, String> {
        let q0_rows = checked_mul(request.context_rows, request.head_count, "context_q_rows")?;
        let k0_rows = checked_mul(
            request.context_rows,
            request.head_count_kv,
            "context_k_rows",
        )?;
        let q1_rows = checked_mul(request.image_rows, request.head_count, "image_q_rows")?;
        let k1_rows = checked_mul(request.image_rows, request.head_count_kv, "image_k_rows")?;
        let half = request.rot_dim / 2;

        let mut q0 = const_f32(request.context_q_f32_device_address);
        let mut q0_scale = const_f32(request.context_q_scale_f32_device_address);
        let mut q0_out = mut_f32(request.q_rope_f32_scratch_device_address);
        let mut k0 = const_f32(request.context_k_f32_device_address);
        let mut k0_scale = const_f32(request.context_k_scale_f32_device_address);
        let mut k0_out = mut_f32(request.k_rope_f32_scratch_device_address);
        let mut cos0 = const_f32(request.context_cos_f32_device_address);
        let mut sin0 = const_f32(request.context_sin_f32_device_address);
        let mut q1 = const_f32(request.image_q_f32_device_address);
        let mut q1_scale = const_f32(request.image_q_scale_f32_device_address);
        let mut q1_out = mut_f32(request.image_q_rope_f32_scratch_device_address);
        let mut k1 = const_f32(request.image_k_f32_device_address);
        let mut k1_scale = const_f32(request.image_k_scale_f32_device_address);
        let mut k1_out = mut_f32(request.image_k_rope_f32_scratch_device_address);
        let mut cos1 = const_f32(request.image_cos_f32_device_address);
        let mut sin1 = const_f32(request.image_sin_f32_device_address);
        let mut q0_rows = q0_rows as u64;
        let mut k0_rows = k0_rows as u64;
        let mut q1_rows = q1_rows as u64;
        let mut k1_rows = k1_rows as u64;
        let mut cols = request.head_dim as u64;
        let mut q0_s0 = cols;
        let mut q0_s1 = 1u64;
        let mut k0_s0 = cols;
        let mut k0_s1 = 1u64;
        let mut q1_s0 = cols;
        let mut q1_s1 = 1u64;
        let mut k1_s0 = cols;
        let mut k1_s1 = 1u64;
        let mut q0_scale_rows = request.context_q_scale_rows as u64;
        let mut q0_scale_s0 = cols;
        let mut q0_scale_s1 = 1u64;
        let mut k0_scale_rows = request.context_k_scale_rows as u64;
        let mut k0_scale_s0 = cols;
        let mut k0_scale_s1 = 1u64;
        let mut q1_scale_rows = request.image_q_scale_rows as u64;
        let mut q1_scale_s0 = cols;
        let mut q1_scale_s1 = 1u64;
        let mut k1_scale_rows = request.image_k_scale_rows as u64;
        let mut k1_scale_s0 = cols;
        let mut k1_scale_s1 = 1u64;
        let mut q0_rows_per_batch = request.head_count as u64;
        let mut k0_rows_per_batch = request.head_count_kv as u64;
        let mut q1_rows_per_batch = request.head_count as u64;
        let mut k1_rows_per_batch = request.head_count_kv as u64;
        let mut trig0_rows = request.context_rows as u64;
        let mut trig1_rows = request.image_rows as u64;
        let mut cos0_s0 = half as u64;
        let mut cos0_s1 = 1u64;
        let mut sin0_s0 = half as u64;
        let mut sin0_s1 = 1u64;
        let mut cos1_s0 = half as u64;
        let mut cos1_s1 = 1u64;
        let mut sin1_s0 = half as u64;
        let mut sin1_s1 = 1u64;
        let mut rope_offset = request.rope_offset as u64;
        let mut rot_dim = request.rot_dim as u64;
        let mut eps = request.eps;
        let mut split_mode = 0i32;
        let mut use_q0_scale = i32::from(request.use_context_q_scale);
        let mut use_k0_scale = i32::from(request.use_context_k_scale);
        let mut use_q1_scale = i32::from(request.use_image_q_scale);
        let mut use_k1_scale = i32::from(request.use_image_k_scale);
        let mut args = [
            arg(&mut q0),
            arg(&mut q0_scale),
            arg(&mut q0_out),
            arg(&mut k0),
            arg(&mut k0_scale),
            arg(&mut k0_out),
            arg(&mut cos0),
            arg(&mut sin0),
            arg(&mut q1),
            arg(&mut q1_scale),
            arg(&mut q1_out),
            arg(&mut k1),
            arg(&mut k1_scale),
            arg(&mut k1_out),
            arg(&mut cos1),
            arg(&mut sin1),
            arg(&mut q0_rows),
            arg(&mut k0_rows),
            arg(&mut q1_rows),
            arg(&mut k1_rows),
            arg(&mut cols),
            arg(&mut q0_s0),
            arg(&mut q0_s1),
            arg(&mut k0_s0),
            arg(&mut k0_s1),
            arg(&mut q1_s0),
            arg(&mut q1_s1),
            arg(&mut k1_s0),
            arg(&mut k1_s1),
            arg(&mut q0_scale_rows),
            arg(&mut q0_scale_s0),
            arg(&mut q0_scale_s1),
            arg(&mut k0_scale_rows),
            arg(&mut k0_scale_s0),
            arg(&mut k0_scale_s1),
            arg(&mut q1_scale_rows),
            arg(&mut q1_scale_s0),
            arg(&mut q1_scale_s1),
            arg(&mut k1_scale_rows),
            arg(&mut k1_scale_s0),
            arg(&mut k1_scale_s1),
            arg(&mut q0_rows_per_batch),
            arg(&mut k0_rows_per_batch),
            arg(&mut q1_rows_per_batch),
            arg(&mut k1_rows_per_batch),
            arg(&mut trig0_rows),
            arg(&mut trig1_rows),
            arg(&mut cos0_s0),
            arg(&mut cos0_s1),
            arg(&mut sin0_s0),
            arg(&mut sin0_s1),
            arg(&mut cos1_s0),
            arg(&mut cos1_s1),
            arg(&mut sin1_s0),
            arg(&mut sin1_s1),
            arg(&mut rope_offset),
            arg(&mut rot_dim),
            arg(&mut eps),
            arg(&mut split_mode),
            arg(&mut use_q0_scale),
            arg(&mut use_k0_scale),
            arg(&mut use_q1_scale),
            arg(&mut use_k1_scale),
        ];
        let total_rows = q0_rows
            .checked_add(k0_rows)
            .and_then(|value| value.checked_add(q1_rows))
            .and_then(|value| value.checked_add(k1_rows))
            .ok_or_else(|| "flux_joint_attention_qk_total_rows_overflow".to_string())?;
        launch(
            self.qk_rope_function,
            self.stream_address,
            total_rows.clamp(1, 65_535) as u32,
            256,
            0,
            &mut args,
            "flux_joint_attention_qk_rope",
        )
    }

    fn launch_v_join(&self, request: FluxJointAttentionRequest) -> Result<u64, String> {
        let joined_rows = request
            .context_rows
            .checked_add(request.image_rows)
            .ok_or_else(|| "flux_joint_attention_joined_rows_overflow".to_string())?;
        let cols_value = checked_mul(request.head_count_kv, request.head_dim, "kv_cols")?;
        let total = checked_mul(joined_rows, cols_value, "v_join_values")?;
        let mut target = mut_f32(request.joined_v_f32_scratch_device_address);
        let mut source0 = const_f32(request.context_v_f32_device_address);
        let mut source1 = const_f32(request.image_v_f32_device_address);
        let mut row_count0 = request.context_rows as u64;
        let mut row_count1 = request.image_rows as u64;
        let mut cols = cols_value as u64;
        let mut target_start_row0 = 0u64;
        let mut target_start_row1 = request.context_rows as u64;
        let mut source_start_row0 = 0u64;
        let mut source_start_row1 = 0u64;
        let mut target_cols = cols;
        let mut source_cols0 = cols;
        let mut source_cols1 = cols;
        let mut args = [
            arg(&mut target),
            arg(&mut source0),
            arg(&mut source1),
            arg(&mut row_count0),
            arg(&mut row_count1),
            arg(&mut cols),
            arg(&mut target_start_row0),
            arg(&mut target_start_row1),
            arg(&mut source_start_row0),
            arg(&mut source_start_row1),
            arg(&mut target_cols),
            arg(&mut source_cols0),
            arg(&mut source_cols1),
        ];
        let block = 256u32;
        let grid = (total as u64).div_ceil(u64::from(block)).clamp(1, 65_535) as u32;
        launch(
            self.v_join_function,
            self.stream_address,
            grid,
            block,
            0,
            &mut args,
            "flux_joint_attention_v_join",
        )
    }

    fn launch_attention(&self, request: FluxJointAttentionRequest) -> Result<u64, String> {
        let joined_rows = request
            .context_rows
            .checked_add(request.image_rows)
            .ok_or_else(|| "flux_joint_attention_joined_rows_overflow".to_string())?;
        let group_size_value = request.head_count / request.head_count_kv;
        let mut q = const_f32(request.q_rope_f32_scratch_device_address);
        let mut k = const_f32(request.k_rope_f32_scratch_device_address);
        let mut v = const_f32(request.joined_v_f32_scratch_device_address);
        let mut output = mut_f32(request.output_f32_device_address);
        let mut batch_size = joined_rows as u64;
        let mut head_count = request.head_count as u64;
        let mut head_count_kv = request.head_count_kv as u64;
        let mut head_dim = request.head_dim as u64;
        let mut value_length = request.head_dim as u64;
        let mut visible_len = request.visible_len as u64;
        let mut group_size = group_size_value as u64;
        let mut q_s0 = request.head_count.saturating_mul(request.head_dim) as u64;
        let mut q_s1 = request.head_dim as u64;
        let mut q_s2 = 1u64;
        let mut k_s0 = 0u64;
        let mut k_s1 = request.head_count_kv.saturating_mul(request.head_dim) as u64;
        let mut k_s2 = request.head_dim as u64;
        let mut k_s3 = 1u64;
        let mut v_s0 = 0u64;
        let mut v_s1 = request.head_count_kv.saturating_mul(request.head_dim) as u64;
        let mut v_s2 = request.head_dim as u64;
        let mut v_s3 = 1u64;
        let mut out_s0 = request.head_count.saturating_mul(request.head_dim) as u64;
        let mut out_s1 = request.head_dim as u64;
        let mut out_s2 = 1u64;
        let mut scale = request.scale;
        let mut attention_cap = request.attention_cap;
        let mut tf32_dot = u64::from(request.tf32_dot);
        let mut args = [
            arg(&mut q),
            arg(&mut k),
            arg(&mut v),
            arg(&mut output),
            arg(&mut batch_size),
            arg(&mut head_count),
            arg(&mut head_count_kv),
            arg(&mut head_dim),
            arg(&mut value_length),
            arg(&mut visible_len),
            arg(&mut group_size),
            arg(&mut q_s0),
            arg(&mut q_s1),
            arg(&mut q_s2),
            arg(&mut k_s0),
            arg(&mut k_s1),
            arg(&mut k_s2),
            arg(&mut k_s3),
            arg(&mut v_s0),
            arg(&mut v_s1),
            arg(&mut v_s2),
            arg(&mut v_s3),
            arg(&mut out_s0),
            arg(&mut out_s1),
            arg(&mut out_s2),
            arg(&mut scale),
            arg(&mut attention_cap),
            arg(&mut tf32_dot),
        ];
        let grid =
            checked_mul(joined_rows, request.head_count, "attention_grid")?.clamp(1, 65_535) as u32;
        let shared_bytes = request
            .visible_len
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| "flux_joint_attention_shared_bytes_overflow".to_string())?;
        launch(
            self.attention_function,
            self.stream_address,
            grid,
            request.block_threads,
            shared_bytes,
            &mut args,
            "flux_joint_attention_contiguous",
        )
    }
}

fn resident_request_with_workspace(
    request: FluxJointResidentAttentionRequest,
    q_rope: u64,
    k_rope: u64,
    image_q_rope: u64,
    image_k_rope: u64,
    joined_v: u64,
    output: u64,
) -> FluxJointAttentionRequest {
    FluxJointAttentionRequest {
        context_q_f32_device_address: request.context_q_f32_device_address,
        context_k_f32_device_address: request.context_k_f32_device_address,
        context_v_f32_device_address: request.context_v_f32_device_address,
        image_q_f32_device_address: request.image_q_f32_device_address,
        image_k_f32_device_address: request.image_k_f32_device_address,
        image_v_f32_device_address: request.image_v_f32_device_address,
        context_q_scale_f32_device_address: request.context_q_scale_f32_device_address,
        context_k_scale_f32_device_address: request.context_k_scale_f32_device_address,
        image_q_scale_f32_device_address: request.image_q_scale_f32_device_address,
        image_k_scale_f32_device_address: request.image_k_scale_f32_device_address,
        context_cos_f32_device_address: request.context_cos_f32_device_address,
        context_sin_f32_device_address: request.context_sin_f32_device_address,
        image_cos_f32_device_address: request.image_cos_f32_device_address,
        image_sin_f32_device_address: request.image_sin_f32_device_address,
        q_rope_f32_scratch_device_address: q_rope,
        k_rope_f32_scratch_device_address: k_rope,
        image_q_rope_f32_scratch_device_address: image_q_rope,
        image_k_rope_f32_scratch_device_address: image_k_rope,
        joined_v_f32_scratch_device_address: joined_v,
        output_f32_device_address: output,
        context_rows: request.context_rows,
        image_rows: request.image_rows,
        head_count: request.head_count,
        head_count_kv: request.head_count_kv,
        head_dim: request.head_dim,
        context_q_scale_rows: request.context_q_scale_rows,
        context_k_scale_rows: request.context_k_scale_rows,
        image_q_scale_rows: request.image_q_scale_rows,
        image_k_scale_rows: request.image_k_scale_rows,
        visible_len: request.visible_len,
        rope_offset: request.rope_offset,
        rot_dim: request.rot_dim,
        eps: request.eps,
        scale: request.scale,
        attention_cap: request.attention_cap,
        use_context_q_scale: request.use_context_q_scale,
        use_context_k_scale: request.use_context_k_scale,
        use_image_q_scale: request.use_image_q_scale,
        use_image_k_scale: request.use_image_k_scale,
        tf32_dot: request.tf32_dot,
        block_threads: request.block_threads,
    }
}

fn resident_workspace_layout(
    request: FluxJointResidentAttentionRequest,
) -> Result<ResidentWorkspaceLayout, String> {
    let joined_rows = request
        .context_rows
        .checked_add(request.image_rows)
        .ok_or_else(|| "flux_joint_attention_resident_joined_rows_overflow".to_string())?;
    let bytes_for = |heads: usize, label: &str| {
        checked_mul(joined_rows, heads, label)?
            .checked_mul(request.head_dim)
            .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| format!("flux_joint_attention_resident_{label}_bytes_overflow"))
    };
    let q_bytes = bytes_for(request.head_count, "q")?;
    let kv_bytes = bytes_for(request.head_count_kv, "kv")?;
    let mut cursor = 0usize;
    let q_rope = take_aligned_region(&mut cursor, q_bytes)?;
    let k_rope = take_aligned_region(&mut cursor, kv_bytes)?;
    let joined_v = take_aligned_region(&mut cursor, kv_bytes)?;
    let output = take_aligned_region(&mut cursor, q_bytes)?;
    let bytes = align_up(cursor, WORKSPACE_ALIGNMENT)?;
    if bytes == 0 || bytes > MAX_RESIDENT_WORKSPACE_BYTES {
        return Err(format!(
            "flux_joint_attention_resident_workspace_bytes_invalid:{bytes}"
        ));
    }
    Ok(ResidentWorkspaceLayout {
        q_rope,
        k_rope,
        joined_v,
        output,
        output_bytes: q_bytes,
        bytes,
    })
}

fn take_aligned_region(cursor: &mut usize, bytes: usize) -> Result<usize, String> {
    let offset = align_up(*cursor, WORKSPACE_ALIGNMENT)?;
    *cursor = offset
        .checked_add(bytes)
        .ok_or_else(|| "flux_joint_attention_resident_workspace_cursor_overflow".to_string())?;
    Ok(offset)
}

fn align_up(value: usize, alignment: usize) -> Result<usize, String> {
    let mask = alignment
        .checked_sub(1)
        .ok_or_else(|| "flux_joint_attention_resident_workspace_alignment_invalid".to_string())?;
    value
        .checked_add(mask)
        .map(|candidate| candidate & !mask)
        .ok_or_else(|| "flux_joint_attention_resident_workspace_alignment_overflow".to_string())
}

fn validate_request(request: FluxJointAttentionRequest) -> Result<(), String> {
    let required = [
        request.context_q_f32_device_address,
        request.context_k_f32_device_address,
        request.context_v_f32_device_address,
        request.image_q_f32_device_address,
        request.image_k_f32_device_address,
        request.image_v_f32_device_address,
        request.context_cos_f32_device_address,
        request.context_sin_f32_device_address,
        request.image_cos_f32_device_address,
        request.image_sin_f32_device_address,
        request.q_rope_f32_scratch_device_address,
        request.k_rope_f32_scratch_device_address,
        request.image_q_rope_f32_scratch_device_address,
        request.image_k_rope_f32_scratch_device_address,
        request.joined_v_f32_scratch_device_address,
        request.output_f32_device_address,
    ];
    if required.contains(&0) {
        return Err("flux_joint_attention_null_required_address".into());
    }
    if request.context_rows == 0
        || request.image_rows == 0
        || request.head_count == 0
        || request.head_count_kv == 0
        || request.head_dim == 0
        || request.head_count % request.head_count_kv != 0
    {
        return Err("flux_joint_attention_invalid_shape".into());
    }
    let context_q_rows = checked_mul(request.context_rows, request.head_count, "context_q_rows")?;
    let context_k_rows = checked_mul(
        request.context_rows,
        request.head_count_kv,
        "context_k_rows",
    )?;
    let image_q_rows = checked_mul(request.image_rows, request.head_count, "image_q_rows")?;
    let image_k_rows = checked_mul(request.image_rows, request.head_count_kv, "image_k_rows")?;
    for (enabled, address, scale_rows, rows, name) in [
        (
            request.use_context_q_scale,
            request.context_q_scale_f32_device_address,
            request.context_q_scale_rows,
            context_q_rows,
            "context_q",
        ),
        (
            request.use_context_k_scale,
            request.context_k_scale_f32_device_address,
            request.context_k_scale_rows,
            context_k_rows,
            "context_k",
        ),
        (
            request.use_image_q_scale,
            request.image_q_scale_f32_device_address,
            request.image_q_scale_rows,
            image_q_rows,
            "image_q",
        ),
        (
            request.use_image_k_scale,
            request.image_k_scale_f32_device_address,
            request.image_k_scale_rows,
            image_k_rows,
            "image_k",
        ),
    ] {
        if enabled && address == 0 {
            return Err(format!("flux_joint_attention_{name}_scale_address_missing"));
        }
        if enabled && scale_rows != 1 && scale_rows != rows {
            return Err(format!(
                "flux_joint_attention_{name}_scale_rows_invalid:{scale_rows}!={rows}"
            ));
        }
    }
    let joined_rows = request
        .context_rows
        .checked_add(request.image_rows)
        .ok_or_else(|| "flux_joint_attention_joined_rows_overflow".to_string())?;
    if request.visible_len == 0
        || request.visible_len > joined_rows
        || request.visible_len > MAX_SHARED_SCORE_VALUES
    {
        return Err("flux_joint_attention_visible_len_invalid".into());
    }
    if request.rot_dim < 2
        || request.rot_dim % 2 != 0
        || request.rope_offset >= request.head_dim
        || request.rope_offset.saturating_add(request.rot_dim) > request.head_dim
    {
        return Err("flux_joint_attention_rope_shape_invalid".into());
    }
    if !request.eps.is_finite()
        || request.eps <= 0.0
        || !request.scale.is_finite()
        || !request.attention_cap.is_finite()
    {
        return Err("flux_joint_attention_nonfinite_policy".into());
    }
    if !matches!(request.block_threads, 32 | 64 | 128 | 256) {
        return Err("flux_joint_attention_block_threads_invalid".into());
    }
    Ok(())
}

fn checked_mul(lhs: usize, rhs: usize, label: &str) -> Result<usize, String> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| format!("flux_joint_attention_{label}_overflow"))
}

fn const_f32(address: u64) -> *const f32 {
    address as usize as *const f32
}

fn mut_f32(address: u64) -> *mut f32 {
    address as usize as *mut f32
}

fn arg<T>(value: &mut T) -> *mut c_void {
    (value as *mut T).cast()
}

fn launch(
    function_handle: usize,
    stream_address: u64,
    grid: u32,
    block: u32,
    shared_bytes: u32,
    args: &mut [*mut c_void],
    operation: &str,
) -> Result<u64, String> {
    if function_handle == 0 || grid == 0 || block == 0 {
        return Err(format!("{operation}_invalid_launch"));
    }
    let driver = driver_api()?;
    let started = Instant::now();
    let status = unsafe {
        (driver.launch_kernel)(
            function_handle as CudaFunction,
            grid,
            1,
            1,
            block,
            1,
            1,
            shared_bytes,
            stream_address as usize as CudaStream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return Err(format!("{operation}_launch_failed:{status}"));
    }
    Ok(started.elapsed().as_micros().min(u64::MAX as u128) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> FluxJointAttentionRequest {
        FluxJointAttentionRequest {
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
            q_rope_f32_scratch_device_address: 15,
            k_rope_f32_scratch_device_address: 16,
            image_q_rope_f32_scratch_device_address: 17,
            image_k_rope_f32_scratch_device_address: 18,
            joined_v_f32_scratch_device_address: 19,
            output_f32_device_address: 20,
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
            use_context_q_scale: true,
            use_context_k_scale: true,
            use_image_q_scale: true,
            use_image_k_scale: true,
            tf32_dot: false,
            block_threads: 128,
        }
    }

    #[test]
    fn exact_flux_attention_shape_is_admitted() {
        assert!(validate_request(request()).is_ok());
    }

    #[test]
    fn invalid_geometry_and_missing_scale_fail_closed() {
        let mut invalid = request();
        invalid.head_count_kv = 7;
        assert!(validate_request(invalid).is_err());
        let mut missing = request();
        missing.context_q_scale_f32_device_address = 0;
        assert!(validate_request(missing).is_err());
    }

    #[test]
    fn resident_workspace_layout_is_aligned_bounded_and_complete() {
        let reference = request();
        let resident = FluxJointResidentAttentionRequest {
            context_q_f32_device_address: reference.context_q_f32_device_address,
            context_k_f32_device_address: reference.context_k_f32_device_address,
            context_v_f32_device_address: reference.context_v_f32_device_address,
            image_q_f32_device_address: reference.image_q_f32_device_address,
            image_k_f32_device_address: reference.image_k_f32_device_address,
            image_v_f32_device_address: reference.image_v_f32_device_address,
            context_q_scale_f32_device_address: reference.context_q_scale_f32_device_address,
            context_k_scale_f32_device_address: reference.context_k_scale_f32_device_address,
            image_q_scale_f32_device_address: reference.image_q_scale_f32_device_address,
            image_k_scale_f32_device_address: reference.image_k_scale_f32_device_address,
            context_cos_f32_device_address: reference.context_cos_f32_device_address,
            context_sin_f32_device_address: reference.context_sin_f32_device_address,
            image_cos_f32_device_address: reference.image_cos_f32_device_address,
            image_sin_f32_device_address: reference.image_sin_f32_device_address,
            context_rows: reference.context_rows,
            image_rows: reference.image_rows,
            head_count: reference.head_count,
            head_count_kv: reference.head_count_kv,
            head_dim: reference.head_dim,
            context_q_scale_rows: reference.context_q_scale_rows,
            context_k_scale_rows: reference.context_k_scale_rows,
            image_q_scale_rows: reference.image_q_scale_rows,
            image_k_scale_rows: reference.image_k_scale_rows,
            visible_len: reference.visible_len,
            rope_offset: reference.rope_offset,
            rot_dim: reference.rot_dim,
            eps: reference.eps,
            scale: reference.scale,
            attention_cap: reference.attention_cap,
            use_context_q_scale: reference.use_context_q_scale,
            use_context_k_scale: reference.use_context_k_scale,
            use_image_q_scale: reference.use_image_q_scale,
            use_image_k_scale: reference.use_image_k_scale,
            tf32_dot: reference.tf32_dot,
            block_threads: reference.block_threads,
        };
        let layout = resident_workspace_layout(resident).unwrap();
        assert_eq!(layout.q_rope % WORKSPACE_ALIGNMENT, 0);
        assert_eq!(layout.k_rope % WORKSPACE_ALIGNMENT, 0);
        assert_eq!(layout.joined_v % WORKSPACE_ALIGNMENT, 0);
        assert_eq!(layout.output % WORKSPACE_ALIGNMENT, 0);
        assert_eq!(layout.bytes % WORKSPACE_ALIGNMENT, 0);
        assert!(layout.bytes <= MAX_RESIDENT_WORKSPACE_BYTES);
        assert_eq!(layout.output_bytes, (77 + 256) * 24 * 128 * 4);
        assert!(layout.output + layout.output_bytes <= layout.bytes);
    }
}
