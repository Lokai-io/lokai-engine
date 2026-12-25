use serde_json::{json, Value};
use std::collections::HashSet;
use std::ffi::{c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub(crate) const ARENA_ALIGNMENT: usize = 256;

type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type CudaFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type CudaMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int;
type CudaMemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> c_int;
type CudaStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    malloc: CudaMalloc,
    free: CudaFree,
    memcpy: CudaMemcpy,
    memcpy_async: CudaMemcpyAsync,
    memset_async: CudaMemsetAsync,
    stream_synchronize: CudaStreamSynchronize,
    mem_get_info: CudaMemGetInfo,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

pub(crate) struct DeviceAllocation {
    pub(crate) pointer: *mut c_void,
    pub(crate) bytes: usize,
    free: CudaFree,
    trace_ordinal: u64,
}

unsafe impl Send for DeviceAllocation {}

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            let status = unsafe { (self.free)(self.pointer) };
            if self.trace_ordinal != 0 {
                eprintln!(
                    "lokai_cuda_free ordinal={} bytes={} status={status}",
                    self.trace_ordinal, self.bytes
                );
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoreLayout {
    hidden_dim: usize,
    mixer_input_dim: usize,
    intermediate_dim: usize,
    current: usize,
    mixer_input: usize,
    mixer_after: usize,
    ffn_input: usize,
    gate_up: usize,
    activated: usize,
    down_next: usize,
    bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35BlockTailArenaPointers {
    pub current: *const c_void,
    pub mixer_input: *const c_void,
    pub mixer_after: *mut c_void,
    pub ffn_input: *mut c_void,
    pub gate_up: *mut c_void,
    pub activated: *mut c_void,
    pub down_next: *mut c_void,
    pub q4_q8_activation: *mut c_void,
    pub q4_q8_activation_scales: *mut c_void,
    pub q4_q8_activation_capacity_values: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen35BlockTailArenaEnsure {
    pub core_allocated: bool,
    pub q8_allocated: bool,
    pub allocation_count: u64,
    pub allocation_bytes: u64,
    pub allocation_us: u64,
}

/// Physical activation/scratch ownership for one Qwen3.5/Bonsai CUDA session.
/// Model semantics and resident ping-pong decisions remain above this boundary;
/// allocation, upload, pointer layout, accounting, and destruction live here.
pub struct Qwen35BlockTailArena {
    core: Option<DeviceAllocation>,
    layout: Option<CoreLayout>,
    q8: Option<DeviceAllocation>,
    q8_capacity_values: usize,
    q8_scales_offset: usize,
    allocation_count: u64,
    allocation_bytes: u64,
    allocation_us: u64,
    reuse_calls: u64,
    h2d_bytes: u64,
    h2d_us: u64,
}

unsafe impl Send for Qwen35BlockTailArena {}

impl Default for Qwen35BlockTailArena {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen35BlockTailArena {
    pub const fn new() -> Self {
        Self {
            core: None,
            layout: None,
            q8: None,
            q8_capacity_values: 0,
            q8_scales_offset: 0,
            allocation_count: 0,
            allocation_bytes: 0,
            allocation_us: 0,
            reuse_calls: 0,
            h2d_bytes: 0,
            h2d_us: 0,
        }
    }

    pub fn ensure_core(
        &mut self,
        hidden_dim: usize,
        mixer_input_dim: usize,
        intermediate_dim: usize,
        label: &str,
    ) -> Result<Qwen35BlockTailArenaEnsure, String> {
        let requested = plan_core_layout(hidden_dim, mixer_input_dim, intermediate_dim)?;
        if let Some(existing) = self.layout {
            if existing != requested {
                return Err(format!(
                    "qwen35_block_tail_arena_shape_changed:{label}:hidden={}!={hidden_dim}:mixer={}!={mixer_input_dim}:intermediate={}!={intermediate_dim}",
                    existing.hidden_dim, existing.mixer_input_dim, existing.intermediate_dim
                ));
            }
            self.reuse_calls = self.reuse_calls.saturating_add(1);
            return Ok(Qwen35BlockTailArenaEnsure::default());
        }

        let started = Instant::now();
        let allocation = allocate(requested.bytes, &format!("{label}.block_tail_arena"))?;
        let allocation_us = started.elapsed().as_micros() as u64;
        self.core = Some(allocation);
        self.layout = Some(requested);
        self.allocation_count = self.allocation_count.saturating_add(1);
        self.allocation_bytes = self.allocation_bytes.saturating_add(requested.bytes as u64);
        self.allocation_us = self.allocation_us.saturating_add(allocation_us);
        Ok(Qwen35BlockTailArenaEnsure {
            core_allocated: true,
            q8_allocated: false,
            allocation_count: 1,
            allocation_bytes: requested.bytes as u64,
            allocation_us,
        })
    }

    pub fn ensure_q8(
        &mut self,
        capacity_values: usize,
        label: &str,
    ) -> Result<Qwen35BlockTailArenaEnsure, String> {
        if capacity_values == 0 || capacity_values % 32 != 0 {
            return Err(format!(
                "qwen35_block_tail_q8_arena_invalid_capacity:{label}:{capacity_values}"
            ));
        }
        if self.q8_capacity_values >= capacity_values && self.q8.is_some() {
            return Ok(Qwen35BlockTailArenaEnsure::default());
        }
        let activation_bytes = capacity_values;
        let scales_offset = align_up(activation_bytes, std::mem::align_of::<f32>())?;
        let scale_bytes = capacity_values
            .checked_div(32)
            .and_then(|groups| groups.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| format!("qwen35_block_tail_q8_scale_overflow:{label}"))?;
        let partial_sum_bytes = capacity_values
            .checked_div(4)
            .and_then(|groups| groups.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| format!("qwen35_block_tail_q8_partial_sum_overflow:{label}"))?;
        let bytes = scales_offset
            .checked_add(scale_bytes)
            .and_then(|value| value.checked_add(partial_sum_bytes))
            // Preserve the existing partial-sum sidecar and reserve a second
            // scale vector so a producer can emit the next Q8 activation
            // without overwriting the Q8 input still consumed by its grid.
            .and_then(|value| value.checked_add(scale_bytes))
            .ok_or_else(|| format!("qwen35_block_tail_q8_bytes_overflow:{label}"))?;
        let started = Instant::now();
        let allocation = allocate(bytes, &format!("{label}.q8_arena"))?;
        let allocation_us = started.elapsed().as_micros() as u64;
        // Q8 activation scratch holds no persistent model state, so a larger
        // workload may replace it without invalidating the resident core arena.
        self.q8 = Some(allocation);
        self.q8_capacity_values = capacity_values;
        self.q8_scales_offset = scales_offset;
        self.allocation_count = self.allocation_count.saturating_add(1);
        self.allocation_bytes = self.allocation_bytes.saturating_add(bytes as u64);
        self.allocation_us = self.allocation_us.saturating_add(allocation_us);
        Ok(Qwen35BlockTailArenaEnsure {
            core_allocated: false,
            q8_allocated: true,
            allocation_count: 1,
            allocation_bytes: bytes as u64,
            allocation_us,
        })
    }

    pub fn upload_current_and_mixer(
        &mut self,
        current: &[f32],
        mixer_input: &[f32],
        label: &str,
    ) -> Result<(u64, u64), String> {
        let layout = self.require_layout(label)?;
        if current.len() != layout.hidden_dim || mixer_input.len() != layout.mixer_input_dim {
            return Err(format!(
                "qwen35_block_tail_arena_input_shape_mismatch:{label}:current={}!={}:mixer={}!={}",
                current.len(),
                layout.hidden_dim,
                mixer_input.len(),
                layout.mixer_input_dim
            ));
        }
        let current_us = self.upload_f32(layout.current, current, "current", label)?;
        let mixer_us = self.upload_f32(layout.mixer_input, mixer_input, "mixer", label)?;
        Ok((current_us, mixer_us))
    }

    pub fn upload_current(&mut self, current: &[f32], label: &str) -> Result<u64, String> {
        let layout = self.require_layout(label)?;
        if current.len() != layout.hidden_dim {
            return Err(format!(
                "qwen35_block_tail_arena_current_shape_mismatch:{label}:{}!={}",
                current.len(),
                layout.hidden_dim
            ));
        }
        self.upload_f32(layout.current, current, "current", label)
    }

    pub fn upload_mixer(&mut self, mixer_input: &[f32], label: &str) -> Result<u64, String> {
        let layout = self.require_layout(label)?;
        if mixer_input.len() != layout.mixer_input_dim {
            return Err(format!(
                "qwen35_block_tail_arena_mixer_shape_mismatch:{label}:{}!={}",
                mixer_input.len(),
                layout.mixer_input_dim
            ));
        }
        self.upload_f32(layout.mixer_input, mixer_input, "mixer", label)
    }

    pub fn pointers(
        &self,
        current_in_down_next: bool,
    ) -> Result<Qwen35BlockTailArenaPointers, String> {
        let layout = self.require_layout("pointers")?;
        let core = self
            .core
            .as_ref()
            .ok_or_else(|| "qwen35_block_tail_arena_core_missing".to_string())?;
        let current_offset = if current_in_down_next {
            layout.down_next
        } else {
            layout.current
        };
        let output_offset = if current_in_down_next {
            layout.current
        } else {
            layout.down_next
        };
        let q8_pointer = self
            .q8
            .as_ref()
            .map(|value| value.pointer)
            .unwrap_or(std::ptr::null_mut());
        let q8_scales = self
            .q8
            .as_ref()
            .map(|value| unsafe { value.pointer.cast::<u8>().add(self.q8_scales_offset).cast() })
            .unwrap_or(std::ptr::null_mut());
        Ok(Qwen35BlockTailArenaPointers {
            current: pointer_at(core, current_offset)?.cast_const(),
            mixer_input: pointer_at(core, layout.mixer_input)?.cast_const(),
            mixer_after: pointer_at(core, layout.mixer_after)?,
            ffn_input: pointer_at(core, layout.ffn_input)?,
            gate_up: pointer_at(core, layout.gate_up)?,
            activated: pointer_at(core, layout.activated)?,
            down_next: pointer_at(core, output_offset)?,
            q4_q8_activation: q8_pointer,
            q4_q8_activation_scales: q8_scales,
            q4_q8_activation_capacity_values: self.q8_capacity_values,
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.core.is_some() && self.layout.is_some()
    }

    pub fn q8_capacity_values(&self) -> usize {
        self.q8_capacity_values
    }

    pub fn q8_pointers(&self) -> (*mut c_void, *mut c_void, usize) {
        let values = self
            .q8
            .as_ref()
            .map(|value| value.pointer)
            .unwrap_or(std::ptr::null_mut());
        let scales = self
            .q8
            .as_ref()
            .map(|value| unsafe { value.pointer.cast::<u8>().add(self.q8_scales_offset).cast() })
            .unwrap_or(std::ptr::null_mut());
        (values, scales, self.q8_capacity_values)
    }

    pub fn output_is_down_next(&self, output: *const c_void) -> bool {
        self.pointers(false)
            .map(|pointers| pointers.down_next.cast_const() == output)
            .unwrap_or(false)
    }

    /// Copy one hidden-state arena slot for qualification only. Production
    /// execution keeps both ping-pong slots device resident.
    pub fn materialize_hidden_for_validation(
        &self,
        device_address: u64,
        label: &str,
    ) -> Result<Vec<f32>, String> {
        if device_address == 0 {
            return Err(format!(
                "qwen35_block_tail_validation_address_missing:{label}"
            ));
        }
        let layout = self.require_layout(label)?;
        let core = self
            .core
            .as_ref()
            .ok_or_else(|| format!("qwen35_block_tail_arena_core_missing:{label}"))?;
        let current = pointer_at(core, layout.current)? as usize as u64;
        let down_next = pointer_at(core, layout.down_next)? as usize as u64;
        if device_address != current && device_address != down_next {
            return Err(format!(
                "qwen35_block_tail_validation_address_outside_hidden_slots:{label}"
            ));
        }
        let mut hidden = vec![0.0f32; layout.hidden_dim];
        copy_device_to_host(
            hidden.as_mut_ptr().cast(),
            device_address as usize as *const c_void,
            bytes_f32(layout.hidden_dim, "validation_hidden")?,
            label,
        )?;
        Ok(hidden)
    }

    /// Validation-only bounded readback for one arena stage. Production body
    /// execution keeps these values device-resident.
    #[doc(hidden)]
    pub fn materialize_f32_values_for_validation(
        &self,
        device_address: u64,
        value_count: usize,
        label: &str,
    ) -> Result<Vec<f32>, String> {
        if device_address == 0 || value_count == 0 {
            return Err(format!(
                "qwen35_block_tail_validation_values_invalid:{label}"
            ));
        }
        let core = self
            .core
            .as_ref()
            .ok_or_else(|| format!("qwen35_block_tail_arena_core_missing:{label}"))?;
        let bytes = bytes_f32(value_count, "validation_values")?;
        let base = core.pointer as usize as u64;
        let end = device_address
            .checked_add(bytes as u64)
            .ok_or_else(|| format!("qwen35_block_tail_validation_range_overflow:{label}"))?;
        let allocation_end = base
            .checked_add(core.bytes as u64)
            .ok_or_else(|| format!("qwen35_block_tail_allocation_range_overflow:{label}"))?;
        if device_address < base || end > allocation_end {
            return Err(format!(
                "qwen35_block_tail_validation_range_outside_arena:{label}"
            ));
        }
        let mut values = vec![0.0f32; value_count];
        copy_device_to_host(
            values.as_mut_ptr().cast(),
            device_address as usize as *const c_void,
            bytes,
            label,
        )?;
        Ok(values)
    }

    pub fn as_json(&self) -> Value {
        json!({
            "owner": "lokai_backend_cuda::qwen35_block_tail_runtime",
            "packed_core_arena": self.core.is_some(),
            "core_bytes": self.core.as_ref().map(|value| value.bytes).unwrap_or(0),
            "q8_arena": self.q8.is_some(),
            "q8_bytes": self.q8.as_ref().map(|value| value.bytes).unwrap_or(0),
            "q8_capacity_values": self.q8_capacity_values,
            "allocation_count": self.allocation_count,
            "allocation_bytes": self.allocation_bytes,
            "allocation_us": self.allocation_us,
            "reuse_calls": self.reuse_calls,
            "h2d_bytes": self.h2d_bytes,
            "h2d_us": self.h2d_us,
        })
    }

    fn require_layout(&self, label: &str) -> Result<CoreLayout, String> {
        self.layout
            .ok_or_else(|| format!("qwen35_block_tail_arena_uninitialized:{label}"))
    }

    fn upload_f32(
        &mut self,
        offset: usize,
        values: &[f32],
        role: &str,
        label: &str,
    ) -> Result<u64, String> {
        let bytes = values
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| format!("qwen35_block_tail_arena_upload_overflow:{label}:{role}"))?;
        let core = self
            .core
            .as_ref()
            .ok_or_else(|| format!("qwen35_block_tail_arena_core_missing:{label}:{role}"))?;
        let destination = pointer_at(core, offset)?;
        let api = runtime_api()?;
        let started = Instant::now();
        let status = unsafe { (api.memcpy)(destination, values.as_ptr().cast(), bytes, 1) };
        if status != 0 {
            return Err(format!(
                "qwen35_block_tail_arena_h2d_failed:{label}:{role}:status={status}:bytes={bytes}"
            ));
        }
        let elapsed_us = started.elapsed().as_micros() as u64;
        self.h2d_bytes = self.h2d_bytes.saturating_add(bytes as u64);
        self.h2d_us = self.h2d_us.saturating_add(elapsed_us);
        Ok(elapsed_us)
    }
}

fn plan_core_layout(
    hidden_dim: usize,
    mixer_input_dim: usize,
    intermediate_dim: usize,
) -> Result<CoreLayout, String> {
    if hidden_dim == 0 || mixer_input_dim == 0 || intermediate_dim == 0 {
        return Err(format!(
            "qwen35_block_tail_arena_zero_geometry:hidden={hidden_dim}:mixer={mixer_input_dim}:intermediate={intermediate_dim}"
        ));
    }
    let hidden_bytes = bytes_f32(hidden_dim, "hidden")?;
    let mixer_bytes = bytes_f32(mixer_input_dim, "mixer")?;
    let intermediate_bytes = bytes_f32(intermediate_dim, "intermediate")?;
    let joined_bytes = intermediate_bytes
        .checked_mul(2)
        .ok_or_else(|| "qwen35_block_tail_arena_joined_overflow".to_string())?;
    let mut cursor = 0usize;
    let current = take_region(&mut cursor, hidden_bytes)?;
    let mixer_input = take_region(&mut cursor, mixer_bytes)?;
    let mixer_after = take_region(&mut cursor, hidden_bytes)?;
    let ffn_input = take_region(&mut cursor, hidden_bytes)?;
    let gate_up = take_region(&mut cursor, joined_bytes)?;
    let activated = take_region(&mut cursor, intermediate_bytes)?;
    let down_next = take_region(&mut cursor, hidden_bytes)?;
    Ok(CoreLayout {
        hidden_dim,
        mixer_input_dim,
        intermediate_dim,
        current,
        mixer_input,
        mixer_after,
        ffn_input,
        gate_up,
        activated,
        down_next,
        bytes: cursor,
    })
}

pub(crate) fn bytes_f32(values: usize, label: &str) -> Result<usize, String> {
    values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| format!("qwen35_block_tail_arena_{label}_bytes_overflow"))
}

pub(crate) fn take_region(cursor: &mut usize, bytes: usize) -> Result<usize, String> {
    let offset = align_up(*cursor, ARENA_ALIGNMENT)?;
    *cursor = offset
        .checked_add(bytes)
        .ok_or_else(|| "qwen35_block_tail_arena_size_overflow".to_string())?;
    Ok(offset)
}

fn align_up(value: usize, alignment: usize) -> Result<usize, String> {
    let mask = alignment
        .checked_sub(1)
        .ok_or_else(|| "qwen35_block_tail_arena_alignment_invalid".to_string())?;
    value
        .checked_add(mask)
        .map(|candidate| candidate & !mask)
        .ok_or_else(|| "qwen35_block_tail_arena_alignment_overflow".to_string())
}

pub(crate) fn pointer_at(
    allocation: &DeviceAllocation,
    offset: usize,
) -> Result<*mut c_void, String> {
    if offset >= allocation.bytes {
        return Err(format!(
            "qwen35_block_tail_arena_offset_out_of_bounds:{offset}>={}",
            allocation.bytes
        ));
    }
    Ok(unsafe { allocation.pointer.cast::<u8>().add(offset).cast() })
}

pub(crate) fn device_memory_bytes() -> Option<(usize, usize)> {
    let api = runtime_api().ok()?;
    let (mut free, mut total) = (0, 0);
    let status = unsafe { (api.mem_get_info)(&mut free, &mut total) };
    (status == 0 && total != 0 && free <= total).then_some((free, total))
}

pub(crate) fn allocate(bytes: usize, label: &str) -> Result<DeviceAllocation, String> {
    static TRACE_ALLOCATIONS: OnceLock<bool> = OnceLock::new();
    static ALLOCATION_ORDINAL: AtomicU64 = AtomicU64::new(0);
    if bytes == 0 {
        return Err(format!("qwen35_block_tail_arena_zero_allocation:{label}"));
    }
    let api = runtime_api()?;
    let mut pointer = std::ptr::null_mut();
    let status = unsafe { (api.malloc)(&mut pointer, bytes) };
    if status != 0 || pointer.is_null() {
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        let memory_status = unsafe { (api.mem_get_info)(&mut free_bytes, &mut total_bytes) };
        return Err(format!(
            "qwen35_block_tail_arena_cuda_malloc_failed:{label}:status={status}:bytes={bytes}:free={free_bytes}:total={total_bytes}:memory_status={memory_status}"
        ));
    }
    let trace_allocations = TRACE_ALLOCATIONS.get_or_init(|| {
        std::env::var("LOKAI_CUDA_ALLOCATION_TRACE")
            .ok()
            .is_some_and(|value| matches!(value.trim(), "1" | "true" | "on"))
    });
    let trace_ordinal = if *trace_allocations {
        let ordinal = ALLOCATION_ORDINAL.fetch_add(1, Ordering::Relaxed) + 1;
        eprintln!("lokai_cuda_allocation ordinal={ordinal} label={label} bytes={bytes}");
        ordinal
    } else {
        0
    };
    Ok(DeviceAllocation {
        pointer,
        bytes,
        free: api.free,
        trace_ordinal,
    })
}

/// Validation-only readback for independently linked component diagnostics.
/// Production execution must keep stage values device resident.
#[doc(hidden)]
pub fn materialize_device_f32_for_validation(
    stream_address: u64,
    device_address: u64,
    value_count: usize,
    label: &str,
) -> Result<Vec<f32>, String> {
    const MAX_VALIDATION_VALUES: usize = 16 * 1024 * 1024;
    if stream_address == 0
        || device_address == 0
        || value_count == 0
        || value_count > MAX_VALIDATION_VALUES
    {
        return Err(format!(
            "qwen35_cuda_validation_values_invalid:{label}:stream={stream_address}:address={device_address}:values={value_count}"
        ));
    }
    let status =
        unsafe { (runtime_api()?.stream_synchronize)(stream_address as usize as *mut c_void) };
    if status != 0 {
        return Err(format!(
            "qwen35_cuda_validation_stream_sync_failed:{label}:{status}"
        ));
    }
    let mut values = vec![0.0f32; value_count];
    copy_device_to_host(
        values.as_mut_ptr().cast(),
        device_address as usize as *const c_void,
        bytes_f32(value_count, "validation_device_values")?,
        label,
    )?;
    Ok(values)
}

#[doc(hidden)]
pub fn materialize_device_bf16_for_validation(
    stream_address: u64,
    device_address: u64,
    value_count: usize,
    label: &str,
) -> Result<Vec<f32>, String> {
    if stream_address == 0
        || device_address == 0
        || value_count == 0
        || value_count > 16 * 1024 * 1024
    {
        return Err(format!(
            "qwen35_cuda_validation_bf16_values_invalid:{label}"
        ));
    }
    synchronize_stream(stream_address, label)?;
    let mut values = vec![0u16; value_count];
    copy_device_to_host(
        values.as_mut_ptr().cast(),
        device_address as usize as *const c_void,
        value_count * 2,
        label,
    )?;
    Ok(values
        .into_iter()
        .map(|value| f32::from_bits((value as u32) << 16))
        .collect())
}

pub(crate) fn copy_device_to_host(
    destination: *mut c_void,
    source: *const c_void,
    bytes: usize,
    label: &str,
) -> Result<(), String> {
    if destination.is_null() || source.is_null() || bytes == 0 {
        return Err(format!("qwen35_cuda_d2h_invalid:{label}:{bytes}"));
    }
    let status = unsafe { (runtime_api()?.memcpy)(destination, source, bytes, 2) };
    if status != 0 {
        return Err(format!("qwen35_cuda_d2h_failed:{label}:{status}"));
    }
    Ok(())
}

/// Caller retains both allocations until the supplied stream has completed.
/// A null stream names CUDA's default stream.
pub(crate) unsafe fn copy_device_to_pinned_host_async(
    destination: *mut c_void,
    source: *const c_void,
    bytes: usize,
    stream: *mut c_void,
) -> Result<(), String> {
    if destination.is_null() || source.is_null() || bytes == 0 {
        return Err("qwen35_cuda_async_d2h_invalid".into());
    }
    let status = unsafe { (runtime_api()?.memcpy_async)(destination, source, bytes, 2, stream) };
    if status != 0 {
        return Err(format!("qwen35_cuda_async_d2h_failed:{status}"));
    }
    Ok(())
}

pub(crate) fn copy_host_to_device(
    destination: *mut c_void,
    source: *const c_void,
    bytes: usize,
    label: &str,
) -> Result<(), String> {
    static TRACE_BYTES: OnceLock<Option<usize>> = OnceLock::new();
    let trace_bytes = TRACE_BYTES.get_or_init(|| {
        std::env::var("LOKAI_CUDA_H2D_TRACE_BYTES")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
    });
    if trace_bytes.is_some_and(|expected| expected == bytes) {
        eprintln!("lokai_cuda_h2d label={label} bytes={bytes}");
    }
    if destination.is_null() || source.is_null() || bytes == 0 {
        return Err(format!("qwen35_cuda_h2d_invalid:{label}:{bytes}"));
    }
    let status = unsafe { (runtime_api()?.memcpy)(destination, source, bytes, 1) };
    if status != 0 {
        return Err(format!("qwen35_cuda_h2d_failed:{label}:{status}"));
    }
    Ok(())
}

/// Caller retains the host source and device destination until the supplied
/// stream reaches a later completion boundary. A null stream selects CUDA's
/// ordered default stream.
pub(crate) unsafe fn copy_host_to_device_async(
    destination: *mut c_void,
    source: *const c_void,
    bytes: usize,
    stream: *mut c_void,
    label: &str,
) -> Result<(), String> {
    if destination.is_null() || source.is_null() || bytes == 0 {
        return Err(format!("qwen35_cuda_async_h2d_invalid:{label}:{bytes}"));
    }
    let status = unsafe { (runtime_api()?.memcpy_async)(destination, source, bytes, 1, stream) };
    if status != 0 {
        return Err(format!("qwen35_cuda_async_h2d_failed:{label}:{status}"));
    }
    Ok(())
}

/// Zero device storage on the caller's execution stream. A null stream uses
/// CUDA's ordered default stream.
pub(crate) unsafe fn zero_device_async(
    destination: *mut c_void,
    bytes: usize,
    stream: *mut c_void,
    label: &str,
) -> Result<(), String> {
    if destination.is_null() || bytes == 0 {
        return Err(format!("qwen35_cuda_async_zero_invalid:{label}:{bytes}"));
    }
    let status = unsafe { (runtime_api()?.memset_async)(destination, 0, bytes, stream) };
    if status != 0 {
        return Err(format!("qwen35_cuda_async_zero_failed:{label}:{status}"));
    }
    Ok(())
}

pub(crate) fn synchronize_stream(stream_address: u64, label: &str) -> Result<(), String> {
    let status =
        unsafe { (runtime_api()?.stream_synchronize)(stream_address as usize as *mut c_void) };
    if status != 0 {
        return Err(format!("qwen35_cuda_stream_sync_failed:{label}:{status}"));
    }
    Ok(())
}

pub(crate) fn copy_device_to_device(
    destination: *mut c_void,
    source: *const c_void,
    bytes: usize,
    label: &str,
) -> Result<(), String> {
    if destination.is_null() || source.is_null() || bytes == 0 {
        return Err(format!("qwen35_cuda_d2d_invalid:{label}:{bytes}"));
    }
    let status = unsafe { (runtime_api()?.memcpy)(destination, source, bytes, 3) };
    if status != 0 {
        return Err(format!("qwen35_cuda_d2d_failed:{label}:{status}"));
    }
    Ok(())
}

static RUNTIME: OnceLock<Result<RuntimeApi, String>> = OnceLock::new();

fn runtime_api() -> Result<RuntimeApi, String> {
    RUNTIME.get_or_init(load_runtime_api).clone()
}

fn load_runtime_api() -> Result<RuntimeApi, String> {
    let handle = open_first(&[
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    ])?;
    unsafe {
        Ok(RuntimeApi {
            _handle: handle,
            malloc: symbol(handle, "cudaMalloc")?,
            free: symbol(handle, "cudaFree")?,
            memcpy: symbol(handle, "cudaMemcpy")?,
            memcpy_async: symbol(handle, "cudaMemcpyAsync")?,
            memset_async: symbol(handle, "cudaMemsetAsync")?,
            stream_synchronize: symbol(handle, "cudaStreamSynchronize")?,
            mem_get_info: symbol(handle, "cudaMemGetInfo")?,
        })
    }
}

pub(crate) fn open_first(names: &[&str]) -> Result<usize, String> {
    let mut candidates = names.iter().map(PathBuf::from).collect::<Vec<_>>();
    for directory in cuda_library_search_directories() {
        for name in names {
            candidates.push(directory.join(name));
        }
    }
    let mut seen = HashSet::new();
    let mut failures = Vec::new();
    let mut existing_failures = Vec::new();
    for candidate in candidates {
        let candidate_exists = candidate.is_file();
        let name = candidate.to_string_lossy().into_owned();
        if !seen.insert(name.clone()) {
            continue;
        }
        let c_name = CString::new(name.as_str()).map_err(|error| error.to_string())?;
        let handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            return Ok(handle as usize);
        }
        let failure = format!("{name}:{}", dlerror_text());
        if candidate_exists {
            existing_failures.push(failure.clone());
        }
        failures.push(failure);
    }
    Err(format!(
        "qwen35_block_tail_arena_cuda_library_load_failed:existing=[{}]:recent=[{}]",
        existing_failures.join("|"),
        failures
            .into_iter()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .join("|")
    ))
}

pub(crate) fn cuda_library_search_directories() -> Vec<PathBuf> {
    let target = match std::env::consts::ARCH {
        "x86_64" => "x86_64-linux",
        "aarch64" => "aarch64-linux",
        other => other,
    };
    let mut directories = Vec::new();
    for variable in ["LOKAI_CUDA_LIBRARY_PATH", "LD_LIBRARY_PATH"] {
        if let Some(value) = std::env::var_os(variable) {
            directories.extend(std::env::split_paths(&value));
        }
    }
    let mut cuda_roots = vec![PathBuf::from("/usr/local/cuda")];
    for variable in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(value) = std::env::var_os(variable) {
            cuda_roots.push(PathBuf::from(value));
        }
    }
    for root in cuda_roots {
        directories.push(root.join("lib64"));
        directories.push(root.join("targets").join(target).join("lib"));
    }
    directories.extend([
        PathBuf::from("/usr/lib/x86_64-linux-gnu"),
        PathBuf::from("/usr/lib/aarch64-linux-gnu"),
        PathBuf::from("/usr/lib64"),
    ]);
    let mut roots = Vec::new();
    for variable in ["LOKAI_PYTHON_ENV_ROOT", "VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Some(value) = std::env::var_os(variable) {
            roots.push(PathBuf::from(value));
        }
    }
    // current_exe resolves venv symlinks on Linux. argv[0] retains the
    // environment path used by launchers such as `.venv/bin/python`.
    if let Some(executable) = std::env::args_os().next() {
        let executable = PathBuf::from(executable);
        if let Some(root) = executable.parent().and_then(Path::parent) {
            roots.push(root.to_path_buf());
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(root) = executable.parent().and_then(Path::parent) {
            roots.push(root.to_path_buf());
        }
    }
    if let Ok(current) = std::env::current_dir() {
        roots.extend(current.ancestors().map(|ancestor| ancestor.join(".venv")));
    }
    for root in roots {
        for leaf in ["lib", "lib64"] {
            let Ok(entries) = std::fs::read_dir(root.join(leaf)) else {
                continue;
            };
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with("python") {
                    let nvidia = entry.path().join("site-packages/nvidia");
                    for package in ["cuda_runtime", "cuda_nvrtc"] {
                        directories.push(nvidia.join(package).join("lib"));
                    }
                }
            }
        }
    }
    let mut seen = HashSet::new();
    directories
        .into_iter()
        .filter(|directory| seen.insert(directory.clone()))
        .collect()
}

pub(crate) unsafe fn symbol<T: Copy>(handle: usize, name: &str) -> Result<T, String> {
    let name = CString::new(name).map_err(|error| error.to_string())?;
    libc::dlerror();
    let pointer = libc::dlsym(handle as *mut c_void, name.as_ptr());
    if pointer.is_null() {
        return Err(format!(
            "qwen35_block_tail_arena_symbol_missing:{}:{}",
            name.to_string_lossy(),
            dlerror_text()
        ));
    }
    Ok(std::mem::transmute_copy(&pointer))
}

fn dlerror_text() -> String {
    let pointer = unsafe { libc::dlerror() };
    if pointer.is_null() {
        return "unknown".to_string();
    }
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_aligned_non_overlapping_and_complete() {
        let layout = plan_core_layout(5120, 6144, 17_408).unwrap();
        let offsets = [
            layout.current,
            layout.mixer_input,
            layout.mixer_after,
            layout.ffn_input,
            layout.gate_up,
            layout.activated,
            layout.down_next,
        ];
        assert!(offsets.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(offsets.iter().all(|offset| offset % ARENA_ALIGNMENT == 0));
        assert!(layout.bytes > layout.down_next);
    }

    #[test]
    fn layout_rejects_zero_and_overflow_geometry() {
        assert!(plan_core_layout(0, 1, 1).is_err());
        assert!(plan_core_layout(usize::MAX, 1, 1).is_err());
    }
}
