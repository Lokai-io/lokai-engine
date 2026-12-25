use crate::qwen35_block_tail_runtime::{
    allocate, bytes_f32, open_first, pointer_at, symbol, take_region, DeviceAllocation,
};
use serde_json::{json, Value};
use std::ffi::{c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::time::Instant;

type CudaHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;
type CudaFreeHost = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int;
type CudaEventCreateWithFlags = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type CudaEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type CudaEventSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaEventDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;

const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

#[derive(Clone, Copy)]
struct InputRuntimeApi {
    _handle: usize,
    host_alloc: CudaHostAlloc,
    free_host: CudaFreeHost,
    memcpy_async: CudaMemcpyAsync,
    event_create_with_flags: CudaEventCreateWithFlags,
    event_record: CudaEventRecord,
    event_synchronize: CudaEventSynchronize,
    event_destroy: CudaEventDestroy,
    stream_synchronize: CudaStreamSynchronize,
}

unsafe impl Send for InputRuntimeApi {}
unsafe impl Sync for InputRuntimeApi {}

struct HostAllocation {
    pointer: *mut c_void,
    bytes: usize,
    free: CudaFreeHost,
}

unsafe impl Send for HostAllocation {}

impl Drop for HostAllocation {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.free)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

struct EventAllocation {
    pointer: *mut c_void,
    destroy: CudaEventDestroy,
}

unsafe impl Send for EventAllocation {}

impl Drop for EventAllocation {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

struct BodyInputStage {
    host: Option<HostAllocation>,
    event: Option<EventAllocation>,
    event_recorded: bool,
    unfenced_stream: *mut c_void,
    allocation_us: u64,
    reuse_calls: u64,
    h2d_bytes: u64,
    h2d_submit_us: u64,
    reuse_wait_us: u64,
}

unsafe impl Send for BodyInputStage {}

impl Drop for BodyInputStage {
    fn drop(&mut self) {
        let mut safe_to_release = true;
        if let Ok(api) = input_runtime_api() {
            if self.event_recorded {
                let event = self
                    .event
                    .as_ref()
                    .map(|value| value.pointer)
                    .unwrap_or(std::ptr::null_mut());
                safe_to_release =
                    !event.is_null() && unsafe { (api.event_synchronize)(event) } == 0;
            } else if !self.unfenced_stream.is_null() {
                safe_to_release = unsafe { (api.stream_synchronize)(self.unfenced_stream) } == 0;
            }
        } else if self.event_recorded || !self.unfenced_stream.is_null() {
            safe_to_release = false;
        }
        self.event_recorded = false;
        self.unfenced_stream = std::ptr::null_mut();
        if !safe_to_release {
            // Submitted work may still reference both objects. Leak rather
            // than release storage whose completion cannot be proven.
            if let Some(host) = self.host.take() {
                std::mem::forget(host);
            }
            if let Some(event) = self.event.take() {
                std::mem::forget(event);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TailLayout {
    capacity_rows: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
    mixer_after: usize,
    ffn_input: usize,
    gate_up: usize,
    activated: usize,
    output_even: usize,
    output_odd: usize,
    bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BodyLayout {
    capacity_rows: usize,
    hidden_dim: usize,
    attention_input_dim: usize,
    attention_core_dim: usize,
    current: usize,
    attention_norm: usize,
    attention_input: usize,
    attention_work: usize,
    attention_core: usize,
    attention_output: usize,
    attention_input_capacity_values: usize,
    attention_work_capacity_values: usize,
    attention_core_capacity_values: usize,
    bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PromptContextLayout {
    capacity_rows: usize,
    hidden_dim: usize,
    hidden_even: usize,
    hidden_odd: usize,
    bytes: usize,
}

impl PromptContextLayout {
    fn covers(self, requested: Self) -> bool {
        self.hidden_dim == requested.hidden_dim && self.capacity_rows >= requested.capacity_rows
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen35ResidentChunkArenaEnsure {
    pub allocated: bool,
    pub allocation_count: u64,
    pub allocation_bytes: u64,
    pub allocation_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35ResidentChunkTailPointers {
    pub mixer_after: *mut c_void,
    pub ffn_input: *mut c_void,
    pub gate_up: *mut c_void,
    pub activated: *mut c_void,
    pub output: *mut c_void,
    pub capacity_rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35ResidentChunkBodyPointers {
    pub current: *mut c_void,
    pub attention_norm: *mut c_void,
    pub attention_input: *mut c_void,
    pub attention_input_capacity_values: usize,
    pub attention_work: *mut c_void,
    pub attention_work_capacity_values: usize,
    pub attention_core: *mut c_void,
    pub attention_core_capacity_values: usize,
    pub attention_output: *mut c_void,
    pub capacity_rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35ResidentPromptContextPointers {
    pub hidden_even: *mut c_void,
    pub hidden_odd: *mut c_void,
    pub capacity_rows: usize,
    pub hidden_dim: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ArenaCounters {
    allocation_count: u64,
    allocation_bytes: u64,
    allocation_us: u64,
    reuse_calls: u64,
}

/// Owns the resident multi-row Qwen3.5/Bonsai body scratch lifecycle.
/// Tail and attention packs are separate because their geometry is discovered
/// at different execution boundaries; each pack is still one physical CUDA
/// allocation with a fixed, validated pointer layout.
pub struct Qwen35ResidentChunkArena {
    tail: Option<DeviceAllocation>,
    tail_layout: Option<TailLayout>,
    tail_counters: ArenaCounters,
    body: Option<DeviceAllocation>,
    body_layout: Option<BodyLayout>,
    body_counters: ArenaCounters,
    body_input_stage: Option<BodyInputStage>,
    prompt_context: Option<DeviceAllocation>,
    prompt_context_layout: Option<PromptContextLayout>,
    prompt_context_counters: ArenaCounters,
}

unsafe impl Send for Qwen35ResidentChunkArena {}

impl Default for Qwen35ResidentChunkArena {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen35ResidentChunkArena {
    /// Exact scratch requirement, including the same alignment as ensure_body/ensure_tail.
    pub fn body_and_tail_bytes(
        capacity_rows: usize,
        hidden: usize,
        attention_input: usize,
        attention_core: usize,
        intermediate: usize,
    ) -> Result<usize, String> {
        let body = plan_body_layout(capacity_rows, hidden, attention_input, attention_core)?;
        let tail = plan_tail_layout(capacity_rows, hidden, intermediate)?;
        body.bytes.checked_add(tail.bytes)
            .ok_or_else(|| "qwen35_resident_chunk_combined_overflow".to_string())
    }

    pub const fn new() -> Self {
        Self {
            tail: None,
            tail_layout: None,
            tail_counters: ArenaCounters {
                allocation_count: 0,
                allocation_bytes: 0,
                allocation_us: 0,
                reuse_calls: 0,
            },
            body: None,
            body_layout: None,
            body_counters: ArenaCounters {
                allocation_count: 0,
                allocation_bytes: 0,
                allocation_us: 0,
                reuse_calls: 0,
            },
            body_input_stage: None,
            prompt_context: None,
            prompt_context_layout: None,
            prompt_context_counters: ArenaCounters {
                allocation_count: 0,
                allocation_bytes: 0,
                allocation_us: 0,
                reuse_calls: 0,
            },
        }
    }

    pub fn ensure_tail(
        &mut self,
        rows: usize,
        capacity_rows: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        label: &str,
    ) -> Result<Qwen35ResidentChunkArenaEnsure, String> {
        if rows == 0 || rows > capacity_rows {
            return Err(format!(
                "qwen35_resident_chunk_tail_invalid_rows:{label}:{rows}>{capacity_rows}"
            ));
        }
        let requested = plan_tail_layout(capacity_rows, hidden_dim, intermediate_dim)?;
        if let Some(existing) = self.tail_layout {
            if existing != requested {
                return Err(format!(
                    "qwen35_resident_chunk_tail_shape_changed:{label}:rows={rows}:capacity={capacity_rows}:hidden={hidden_dim}:intermediate={intermediate_dim}"
                ));
            }
            self.tail_counters.reuse_calls = self.tail_counters.reuse_calls.saturating_add(1);
            return Ok(Qwen35ResidentChunkArenaEnsure::default());
        }
        if self.tail.is_some() {
            return Err(format!("qwen35_resident_chunk_tail_partial_state:{label}"));
        }

        let started = Instant::now();
        let allocation = allocate(requested.bytes, &format!("{label}.resident_chunk_tail"))?;
        let allocation_us = started.elapsed().as_micros() as u64;
        self.tail = Some(allocation);
        self.tail_layout = Some(requested);
        self.tail_counters.allocation_count = self.tail_counters.allocation_count.saturating_add(1);
        self.tail_counters.allocation_bytes = self
            .tail_counters
            .allocation_bytes
            .saturating_add(requested.bytes as u64);
        self.tail_counters.allocation_us = self
            .tail_counters
            .allocation_us
            .saturating_add(allocation_us);
        Ok(Qwen35ResidentChunkArenaEnsure {
            allocated: true,
            allocation_count: 1,
            allocation_bytes: requested.bytes as u64,
            allocation_us,
        })
    }

    pub fn tail_pointers(
        &self,
        block: usize,
        label: &str,
    ) -> Result<Qwen35ResidentChunkTailPointers, String> {
        let layout = self
            .tail_layout
            .ok_or_else(|| format!("qwen35_resident_chunk_tail_uninitialized:{label}"))?;
        let allocation = self
            .tail
            .as_ref()
            .ok_or_else(|| format!("qwen35_resident_chunk_tail_allocation_missing:{label}"))?;
        Ok(Qwen35ResidentChunkTailPointers {
            mixer_after: pointer_at(allocation, layout.mixer_after)?,
            ffn_input: pointer_at(allocation, layout.ffn_input)?,
            gate_up: pointer_at(allocation, layout.gate_up)?,
            activated: pointer_at(allocation, layout.activated)?,
            output: pointer_at(
                allocation,
                if block % 2 == 0 {
                    layout.output_even
                } else {
                    layout.output_odd
                },
            )?,
            capacity_rows: layout.capacity_rows,
        })
    }

    pub fn ensure_body(
        &mut self,
        rows: usize,
        capacity_rows: usize,
        hidden_dim: usize,
        attention_input_dim: usize,
        attention_core_dim: usize,
        label: &str,
    ) -> Result<Qwen35ResidentChunkArenaEnsure, String> {
        if rows == 0 || rows > capacity_rows {
            return Err(format!(
                "qwen35_resident_chunk_body_invalid_rows:{label}:{rows}>{capacity_rows}"
            ));
        }
        let requested = plan_body_layout(
            capacity_rows,
            hidden_dim,
            attention_input_dim,
            attention_core_dim,
        )?;
        if let Some(existing) = self.body_layout {
            if existing != requested {
                return Err(format!(
                    "qwen35_resident_chunk_body_shape_changed:{label}:rows={rows}:capacity={capacity_rows}:hidden={hidden_dim}:attention_input={attention_input_dim}:attention_core={attention_core_dim}"
                ));
            }
            self.body_counters.reuse_calls = self.body_counters.reuse_calls.saturating_add(1);
            return Ok(Qwen35ResidentChunkArenaEnsure::default());
        }
        if self.body.is_some() {
            return Err(format!("qwen35_resident_chunk_body_partial_state:{label}"));
        }

        let started = Instant::now();
        let allocation = allocate(requested.bytes, &format!("{label}.resident_chunk_body"))?;
        let allocation_us = started.elapsed().as_micros() as u64;
        self.body = Some(allocation);
        self.body_layout = Some(requested);
        self.body_counters.allocation_count = self.body_counters.allocation_count.saturating_add(1);
        self.body_counters.allocation_bytes = self
            .body_counters
            .allocation_bytes
            .saturating_add(requested.bytes as u64);
        self.body_counters.allocation_us = self
            .body_counters
            .allocation_us
            .saturating_add(allocation_us);
        Ok(Qwen35ResidentChunkArenaEnsure {
            allocated: true,
            allocation_count: 1,
            allocation_bytes: requested.bytes as u64,
            allocation_us,
        })
    }

    pub fn body_pointers(&self, label: &str) -> Result<Qwen35ResidentChunkBodyPointers, String> {
        let layout = self
            .body_layout
            .ok_or_else(|| format!("qwen35_resident_chunk_body_uninitialized:{label}"))?;
        let allocation = self
            .body
            .as_ref()
            .ok_or_else(|| format!("qwen35_resident_chunk_body_allocation_missing:{label}"))?;
        Ok(Qwen35ResidentChunkBodyPointers {
            current: pointer_at(allocation, layout.current)?,
            attention_norm: pointer_at(allocation, layout.attention_norm)?,
            attention_input: pointer_at(allocation, layout.attention_input)?,
            attention_input_capacity_values: layout.attention_input_capacity_values,
            attention_work: pointer_at(allocation, layout.attention_work)?,
            attention_work_capacity_values: layout.attention_work_capacity_values,
            attention_core: pointer_at(allocation, layout.attention_core)?,
            attention_core_capacity_values: layout.attention_core_capacity_values,
            attention_output: pointer_at(allocation, layout.attention_output)?,
            capacity_rows: layout.capacity_rows,
        })
    }

    /// Ensure exactly two full-prompt hidden buffers. Tile-local attention and
    /// FFN scratch remains in the smaller body/tail packs.
    pub fn ensure_prompt_context(
        &mut self,
        rows: usize,
        capacity_rows: usize,
        hidden_dim: usize,
        label: &str,
    ) -> Result<Qwen35ResidentChunkArenaEnsure, String> {
        if rows == 0 || rows > capacity_rows {
            return Err(format!(
                "qwen35_resident_prompt_context_invalid_rows:{label}:{rows}>{capacity_rows}"
            ));
        }
        let requested = plan_prompt_context_layout(capacity_rows, hidden_dim)?;
        if let Some(existing) = self.prompt_context_layout {
            if existing.hidden_dim != requested.hidden_dim {
                return Err(format!(
                    "qwen35_resident_prompt_context_shape_changed:{label}:rows={rows}:capacity={capacity_rows}:hidden={hidden_dim}"
                ));
            }
            if existing.covers(requested) {
                self.prompt_context_counters.reuse_calls =
                    self.prompt_context_counters.reuse_calls.saturating_add(1);
                return Ok(Qwen35ResidentChunkArenaEnsure::default());
            }
            // Called at the next prompt boundary, never while its tiles are
            // executing. Free the old pack before growth, not alongside it.
            self.prompt_context = None;
            self.prompt_context_layout = None;
        }
        if self.prompt_context.is_some() {
            return Err(format!(
                "qwen35_resident_prompt_context_partial_state:{label}"
            ));
        }

        let started = Instant::now();
        let allocation = allocate(requested.bytes, &format!("{label}.resident_prompt_context"))?;
        let allocation_us = started.elapsed().as_micros() as u64;
        self.prompt_context = Some(allocation);
        self.prompt_context_layout = Some(requested);
        self.prompt_context_counters.allocation_count = self
            .prompt_context_counters
            .allocation_count
            .saturating_add(1);
        self.prompt_context_counters.allocation_bytes = self
            .prompt_context_counters
            .allocation_bytes
            .saturating_add(requested.bytes as u64);
        self.prompt_context_counters.allocation_us = self
            .prompt_context_counters
            .allocation_us
            .saturating_add(allocation_us);
        Ok(Qwen35ResidentChunkArenaEnsure {
            allocated: true,
            allocation_count: 1,
            allocation_bytes: requested.bytes as u64,
            allocation_us,
        })
    }

    pub fn prompt_context_pointers(
        &self,
        label: &str,
    ) -> Result<Qwen35ResidentPromptContextPointers, String> {
        let layout = self
            .prompt_context_layout
            .ok_or_else(|| format!("qwen35_resident_prompt_context_uninitialized:{label}"))?;
        let allocation = self
            .prompt_context
            .as_ref()
            .ok_or_else(|| format!("qwen35_resident_prompt_context_allocation_missing:{label}"))?;
        Ok(Qwen35ResidentPromptContextPointers {
            hidden_even: pointer_at(allocation, layout.hidden_even)?,
            hidden_odd: pointer_at(allocation, layout.hidden_odd)?,
            capacity_rows: layout.capacity_rows,
            hidden_dim: layout.hidden_dim,
        })
    }

    pub fn upload_body_input_f32(
        &mut self,
        values: &[f32],
        rows: usize,
        hidden_dim: usize,
        capacity_rows: usize,
        destination: *mut c_void,
        stream: *mut c_void,
        label: &str,
    ) -> Result<Qwen35ResidentChunkInputUpload, String> {
        let expected_values = rows
            .checked_mul(hidden_dim)
            .ok_or_else(|| format!("qwen35_resident_chunk_input_values_overflow:{label}"))?;
        if rows == 0
            || hidden_dim == 0
            || rows > capacity_rows
            || values.len() != expected_values
            || destination.is_null()
            || stream.is_null()
        {
            return Err(format!(
                "qwen35_resident_chunk_input_shape:{label}:values={}!={expected_values}:rows={rows}:hidden={hidden_dim}:capacity_rows={capacity_rows}:destination_null={}:stream_null={}",
                values.len(),
                destination.is_null(),
                stream.is_null(),
            ));
        }
        let bytes = bytes_f32(expected_values, "resident_chunk_input")?;
        let capacity_values = capacity_rows
            .checked_mul(hidden_dim)
            .ok_or_else(|| format!("qwen35_resident_chunk_input_capacity_overflow:{label}"))?;
        let capacity_bytes = bytes_f32(capacity_values, "resident_chunk_input_capacity")?;
        let api = input_runtime_api()?;

        let mut reuse_wait_us = 0u64;
        if let Some(stage) = self.body_input_stage.as_mut() {
            if !stage.unfenced_stream.is_null() {
                return Err(format!(
                    "qwen35_resident_chunk_input_stage_poisoned:{label}"
                ));
            }
            if stage.event_recorded {
                let event = stage
                    .event
                    .as_ref()
                    .map(|value| value.pointer)
                    .filter(|value| !value.is_null())
                    .ok_or_else(|| format!("qwen35_resident_chunk_input_event_missing:{label}"))?;
                let started = Instant::now();
                let status = unsafe { (api.event_synchronize)(event) };
                reuse_wait_us = started.elapsed().as_micros() as u64;
                if status != 0 {
                    return Err(format!(
                        "qwen35_resident_chunk_input_reuse_wait_failed:{label}:status={status}"
                    ));
                }
                stage.event_recorded = false;
                stage.reuse_wait_us = stage.reuse_wait_us.saturating_add(reuse_wait_us);
            }
        }

        let stage_allocated = self.body_input_stage.is_none();
        if stage_allocated {
            self.body_input_stage = Some(allocate_body_input_stage(
                api,
                capacity_bytes,
                &format!("{label}.body_input_stage"),
            )?);
        }
        let stage = self
            .body_input_stage
            .as_mut()
            .ok_or_else(|| format!("qwen35_resident_chunk_input_stage_missing:{label}"))?;
        let (host_pointer, host_capacity_bytes) = stage
            .host
            .as_ref()
            .map(|host| (host.pointer, host.bytes))
            .ok_or_else(|| format!("qwen35_resident_chunk_input_host_missing:{label}"))?;
        if host_capacity_bytes < bytes {
            return Err(format!(
                "qwen35_resident_chunk_input_stage_capacity:{label}:{}<{bytes}",
                host_capacity_bytes
            ));
        }
        if !stage_allocated {
            stage.reuse_calls = stage.reuse_calls.saturating_add(1);
        }

        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                host_pointer.cast::<u8>(),
                bytes,
            );
        }
        let submit_started = Instant::now();
        let copy_status =
            unsafe { (api.memcpy_async)(destination, host_pointer, bytes, 1, stream) };
        if copy_status != 0 {
            return Err(format!(
                "qwen35_resident_chunk_input_h2d_failed:{label}:status={copy_status}:bytes={bytes}"
            ));
        }
        stage.unfenced_stream = stream;
        let event = stage
            .event
            .as_ref()
            .map(|value| value.pointer)
            .filter(|value| !value.is_null())
            .ok_or_else(|| format!("qwen35_resident_chunk_input_event_missing:{label}"))?;
        let record_status = unsafe { (api.event_record)(event, stream) };
        if record_status != 0 {
            // The copy was already submitted. Fence its stream before allowing
            // the pinned source to be reused or destroyed.
            let fence_status = unsafe { (api.stream_synchronize)(stream) };
            if fence_status == 0 {
                stage.unfenced_stream = std::ptr::null_mut();
            }
            return Err(format!(
                "qwen35_resident_chunk_input_event_record_failed:{label}:status={record_status}:stream_fence_status={fence_status}"
            ));
        }
        let submit_us = submit_started.elapsed().as_micros() as u64;
        stage.event_recorded = true;
        stage.unfenced_stream = std::ptr::null_mut();
        stage.h2d_bytes = stage.h2d_bytes.saturating_add(bytes as u64);
        stage.h2d_submit_us = stage.h2d_submit_us.saturating_add(submit_us);
        Ok(Qwen35ResidentChunkInputUpload {
            bytes,
            capacity_bytes: host_capacity_bytes,
            stage_allocated,
            reuse_wait_us,
            submit_us,
        })
    }

    pub fn body_input_stage_capacity_bytes(&self) -> usize {
        self.body_input_stage
            .as_ref()
            .and_then(|stage| stage.host.as_ref())
            .map(|host| host.bytes)
            .unwrap_or(0)
    }

    pub fn tail_initialized(&self) -> bool {
        self.tail.is_some() && self.tail_layout.is_some()
    }

    pub fn body_initialized(&self) -> bool {
        self.body.is_some() && self.body_layout.is_some()
    }

    pub fn live_physical_regions(&self) -> Vec<(&'static str, usize)> {
        let mut regions = Vec::with_capacity(3);
        if let Some(tail) = self.tail.as_ref() {
            regions.push(("resident_chunk_tail_pack", tail.bytes));
        }
        if let Some(body) = self.body.as_ref() {
            regions.push(("resident_chunk_body_pack", body.bytes));
        }
        if let Some(prompt_context) = self.prompt_context.as_ref() {
            regions.push(("resident_prompt_context_pack", prompt_context.bytes));
        }
        regions
    }

    pub fn release_physical(&mut self) -> Value {
        let before = self.as_json();
        self.body_input_stage = None;
        self.tail = None;
        self.tail_layout = None;
        self.body = None;
        self.body_layout = None;
        self.prompt_context = None;
        self.prompt_context_layout = None;
        json!({
            "schema_version": "lokai.qwen35_resident_chunk_arena_release.v1",
            "before": before,
            "after": self.as_json(),
        })
    }

    pub fn tail_json(&self) -> Value {
        let layout = self.tail_layout;
        json!({
            "owner": "lokai_backend_cuda::qwen35_resident_chunk_runtime",
            "initialized": self.tail_initialized(),
            "packed_physical_allocation": self.tail.is_some(),
            "capacity_rows": layout.map(|value| value.capacity_rows).unwrap_or(0),
            "hidden_dim": layout.map(|value| value.hidden_dim).unwrap_or(0),
            "intermediate_dim": layout.map(|value| value.intermediate_dim).unwrap_or(0),
            "live_bytes": self.tail.as_ref().map(|value| value.bytes).unwrap_or(0),
            "allocation_count": self.tail_counters.allocation_count,
            "allocation_bytes": self.tail_counters.allocation_bytes,
            "allocation_us": self.tail_counters.allocation_us,
            "reuse_blocks": self.tail_counters.reuse_calls,
        })
    }

    pub fn body_json(&self) -> Value {
        let layout = self.body_layout;
        json!({
            "owner": "lokai_backend_cuda::qwen35_resident_chunk_runtime",
            "initialized": self.body_initialized(),
            "packed_physical_allocation": self.body.is_some(),
            "capacity_rows": layout.map(|value| value.capacity_rows).unwrap_or(0),
            "hidden_dim": layout.map(|value| value.hidden_dim).unwrap_or(0),
            "attention_input_capacity_values": layout.map(|value| value.attention_input_capacity_values).unwrap_or(0),
            "attention_work_capacity_values": layout.map(|value| value.attention_work_capacity_values).unwrap_or(0),
            "attention_core_capacity_values": layout.map(|value| value.attention_core_capacity_values).unwrap_or(0),
            "live_bytes": self.body.as_ref().map(|value| value.bytes).unwrap_or(0),
            "allocation_count": self.body_counters.allocation_count,
            "allocation_bytes": self.body_counters.allocation_bytes,
            "allocation_us": self.body_counters.allocation_us,
            "reuse_calls": self.body_counters.reuse_calls,
            "input_stage": self.body_input_stage_json(),
        })
    }

    pub fn prompt_context_json(&self) -> Value {
        let layout = self.prompt_context_layout;
        json!({
            "owner": "lokai_backend_cuda::qwen35_resident_chunk_runtime",
            "initialized": self.prompt_context.is_some() && layout.is_some(),
            "packed_physical_allocation": self.prompt_context.is_some(),
            "buffer_count": if self.prompt_context.is_some() { 2 } else { 0 },
            "capacity_rows": layout.map(|value| value.capacity_rows).unwrap_or(0),
            "hidden_dim": layout.map(|value| value.hidden_dim).unwrap_or(0),
            "live_bytes": self.prompt_context.as_ref().map(|value| value.bytes).unwrap_or(0),
            "allocation_count": self.prompt_context_counters.allocation_count,
            "allocation_bytes": self.prompt_context_counters.allocation_bytes,
            "allocation_us": self.prompt_context_counters.allocation_us,
            "reuse_calls": self.prompt_context_counters.reuse_calls,
        })
    }

    pub fn body_input_stage_json(&self) -> Value {
        let Some(stage) = self.body_input_stage.as_ref() else {
            return json!({
                "owner": "lokai_backend_cuda::qwen35_resident_chunk_runtime",
                "initialized": false,
                "capacity_bytes": 0,
                "event_recorded": false,
            });
        };
        json!({
            "owner": "lokai_backend_cuda::qwen35_resident_chunk_runtime",
            "initialized": true,
            "capacity_bytes": stage.host.as_ref().map(|host| host.bytes).unwrap_or(0),
            "event_recorded": stage.event_recorded,
            "allocation_us": stage.allocation_us,
            "reuse_calls": stage.reuse_calls,
            "h2d_bytes": stage.h2d_bytes,
            "h2d_submit_us": stage.h2d_submit_us,
            "reuse_wait_us": stage.reuse_wait_us,
            "event_fenced_host_reuse": true,
        })
    }

    pub fn as_json(&self) -> Value {
        json!({
            "owner": "lokai_backend_cuda::qwen35_resident_chunk_runtime",
            "physical_allocation_count": usize::from(self.tail.is_some())
                + usize::from(self.body.is_some())
                + usize::from(self.prompt_context.is_some()),
            "live_bytes": self.tail.as_ref().map(|value| value.bytes).unwrap_or(0)
                .saturating_add(self.body.as_ref().map(|value| value.bytes).unwrap_or(0))
                .saturating_add(self.prompt_context.as_ref().map(|value| value.bytes).unwrap_or(0)),
            "tail": self.tail_json(),
            "body": self.body_json(),
            "prompt_context": self.prompt_context_json(),
        })
    }
}

/// Enqueue an exact device-to-device copy on the owning session stream.
///
/// This intentionally does not synchronize. The caller must retain both
/// allocations until the stream's governed completion boundary.
pub fn copy_device_to_device_async(
    destination_device_address: u64,
    source_device_address: u64,
    bytes: usize,
    stream_address: u64,
    label: &str,
) -> Result<(), String> {
    if destination_device_address == 0 || source_device_address == 0 || bytes == 0 {
        return Err(format!(
            "qwen35_resident_chunk_d2d_invalid:{label}:destination={destination_device_address}:source={source_device_address}:bytes={bytes}:stream={stream_address}"
        ));
    }
    let status = unsafe {
        (input_runtime_api()?.memcpy_async)(
            destination_device_address as usize as *mut c_void,
            source_device_address as usize as *const c_void,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_DEVICE,
            stream_address as usize as *mut c_void,
        )
    };
    if status != 0 {
        return Err(format!(
            "qwen35_resident_chunk_d2d_failed:{label}:status={status}:bytes={bytes}"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen35ResidentChunkInputUpload {
    pub bytes: usize,
    pub capacity_bytes: usize,
    pub stage_allocated: bool,
    pub reuse_wait_us: u64,
    pub submit_us: u64,
}

fn allocate_body_input_stage(
    api: InputRuntimeApi,
    capacity_bytes: usize,
    label: &str,
) -> Result<BodyInputStage, String> {
    if capacity_bytes == 0 {
        return Err(format!("qwen35_resident_chunk_input_stage_zero:{label}"));
    }
    let started = Instant::now();
    let mut host_pointer = std::ptr::null_mut();
    let host_status = unsafe { (api.host_alloc)(&mut host_pointer, capacity_bytes, 0) };
    if host_status != 0 || host_pointer.is_null() {
        return Err(format!(
            "qwen35_resident_chunk_input_host_alloc_failed:{label}:status={host_status}:bytes={capacity_bytes}"
        ));
    }
    let host = HostAllocation {
        pointer: host_pointer,
        bytes: capacity_bytes,
        free: api.free_host,
    };
    let mut event_pointer = std::ptr::null_mut();
    let event_status = unsafe { (api.event_create_with_flags)(&mut event_pointer, 2) };
    if event_status != 0 || event_pointer.is_null() {
        return Err(format!(
            "qwen35_resident_chunk_input_event_alloc_failed:{label}:status={event_status}"
        ));
    }
    Ok(BodyInputStage {
        host: Some(host),
        event: Some(EventAllocation {
            pointer: event_pointer,
            destroy: api.event_destroy,
        }),
        event_recorded: false,
        unfenced_stream: std::ptr::null_mut(),
        allocation_us: started.elapsed().as_micros() as u64,
        reuse_calls: 0,
        h2d_bytes: 0,
        h2d_submit_us: 0,
        reuse_wait_us: 0,
    })
}

static INPUT_RUNTIME: OnceLock<Result<InputRuntimeApi, String>> = OnceLock::new();

fn input_runtime_api() -> Result<InputRuntimeApi, String> {
    INPUT_RUNTIME.get_or_init(load_input_runtime_api).clone()
}

fn load_input_runtime_api() -> Result<InputRuntimeApi, String> {
    let handle = open_first(&[
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    ])?;
    unsafe {
        Ok(InputRuntimeApi {
            _handle: handle,
            host_alloc: symbol(handle, "cudaHostAlloc")?,
            free_host: symbol(handle, "cudaFreeHost")?,
            memcpy_async: symbol(handle, "cudaMemcpyAsync")?,
            event_create_with_flags: symbol(handle, "cudaEventCreateWithFlags")?,
            event_record: symbol(handle, "cudaEventRecord")?,
            event_synchronize: symbol(handle, "cudaEventSynchronize")?,
            event_destroy: symbol(handle, "cudaEventDestroy")?,
            stream_synchronize: symbol(handle, "cudaStreamSynchronize")?,
        })
    }
}

fn plan_tail_layout(
    capacity_rows: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Result<TailLayout, String> {
    if capacity_rows == 0 || hidden_dim == 0 || intermediate_dim == 0 {
        return Err(format!(
            "qwen35_resident_chunk_tail_zero_geometry:rows={capacity_rows}:hidden={hidden_dim}:intermediate={intermediate_dim}"
        ));
    }
    let hidden_values = capacity_rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| "qwen35_resident_chunk_tail_hidden_values_overflow".to_string())?;
    let intermediate_values = capacity_rows
        .checked_mul(intermediate_dim)
        .ok_or_else(|| "qwen35_resident_chunk_tail_intermediate_values_overflow".to_string())?;
    let hidden_bytes = bytes_f32(hidden_values, "resident_chunk_tail_hidden")?;
    let intermediate_bytes = bytes_f32(intermediate_values, "resident_chunk_tail_intermediate")?;
    let joined_bytes = intermediate_bytes
        .checked_mul(2)
        .ok_or_else(|| "qwen35_resident_chunk_tail_joined_overflow".to_string())?;
    let mut cursor = 0usize;
    let mixer_after = take_region(&mut cursor, hidden_bytes)?;
    let ffn_input = take_region(&mut cursor, hidden_bytes)?;
    let gate_up = take_region(&mut cursor, joined_bytes)?;
    let activated = take_region(&mut cursor, intermediate_bytes)?;
    let output_even = take_region(&mut cursor, hidden_bytes)?;
    let output_odd = take_region(&mut cursor, hidden_bytes)?;
    Ok(TailLayout {
        capacity_rows,
        hidden_dim,
        intermediate_dim,
        mixer_after,
        ffn_input,
        gate_up,
        activated,
        output_even,
        output_odd,
        bytes: cursor,
    })
}

fn plan_body_layout(
    capacity_rows: usize,
    hidden_dim: usize,
    attention_input_dim: usize,
    attention_core_dim: usize,
) -> Result<BodyLayout, String> {
    if capacity_rows == 0 || hidden_dim == 0 || attention_input_dim == 0 || attention_core_dim == 0
    {
        return Err(format!(
            "qwen35_resident_chunk_body_zero_geometry:rows={capacity_rows}:hidden={hidden_dim}:attention_input={attention_input_dim}:attention_core={attention_core_dim}"
        ));
    }
    let hidden_values = capacity_rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| "qwen35_resident_chunk_body_hidden_values_overflow".to_string())?;
    let attention_input_capacity_values = capacity_rows
        .checked_mul(attention_input_dim)
        .ok_or_else(|| "qwen35_resident_chunk_body_attention_input_overflow".to_string())?;
    let attention_work_capacity_values = attention_input_capacity_values;
    let attention_core_capacity_values = capacity_rows
        .checked_mul(attention_core_dim)
        .ok_or_else(|| "qwen35_resident_chunk_body_attention_core_overflow".to_string())?;
    let hidden_bytes = bytes_f32(hidden_values, "resident_chunk_body_hidden")?;
    let attention_input_bytes = bytes_f32(
        attention_input_capacity_values,
        "resident_chunk_body_attention_input",
    )?;
    let attention_work_bytes = bytes_f32(
        attention_work_capacity_values,
        "resident_chunk_body_attention_work",
    )?;
    let attention_core_bytes = bytes_f32(
        attention_core_capacity_values,
        "resident_chunk_body_attention_core",
    )?;
    let mut cursor = 0usize;
    let current = take_region(&mut cursor, hidden_bytes)?;
    let attention_norm = take_region(&mut cursor, hidden_bytes)?;
    let attention_input = take_region(&mut cursor, attention_input_bytes)?;
    let attention_work = take_region(&mut cursor, attention_work_bytes)?;
    let attention_core = take_region(&mut cursor, attention_core_bytes)?;
    let attention_output = take_region(&mut cursor, hidden_bytes)?;
    Ok(BodyLayout {
        capacity_rows,
        hidden_dim,
        attention_input_dim,
        attention_core_dim,
        current,
        attention_norm,
        attention_input,
        attention_work,
        attention_core,
        attention_output,
        attention_input_capacity_values,
        attention_work_capacity_values,
        attention_core_capacity_values,
        bytes: cursor,
    })
}

fn plan_prompt_context_layout(
    capacity_rows: usize,
    hidden_dim: usize,
) -> Result<PromptContextLayout, String> {
    if capacity_rows == 0 || hidden_dim == 0 {
        return Err(format!(
            "qwen35_resident_prompt_context_zero_geometry:rows={capacity_rows}:hidden={hidden_dim}"
        ));
    }
    let hidden_values = capacity_rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| "qwen35_resident_prompt_context_values_overflow".to_string())?;
    let hidden_bytes = bytes_f32(hidden_values, "resident_prompt_context_hidden")?;
    let mut cursor = 0usize;
    let hidden_even = take_region(&mut cursor, hidden_bytes)?;
    let hidden_odd = take_region(&mut cursor, hidden_bytes)?;
    Ok(PromptContextLayout {
        capacity_rows,
        hidden_dim,
        hidden_even,
        hidden_odd,
        bytes: cursor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen35_block_tail_runtime::ARENA_ALIGNMENT;

    #[test]
    fn tail_layout_is_aligned_non_overlapping_and_complete() {
        let layout = plan_tail_layout(128, 1024, 4096).unwrap();
        let offsets = [
            layout.mixer_after,
            layout.ffn_input,
            layout.gate_up,
            layout.activated,
            layout.output_even,
            layout.output_odd,
        ];
        assert!(offsets.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(offsets.iter().all(|offset| offset % ARENA_ALIGNMENT == 0));
        assert!(layout.bytes > layout.output_odd);
    }

    #[test]
    fn body_layout_is_aligned_non_overlapping_and_complete() {
        let layout = plan_body_layout(128, 1024, 2048, 1536).unwrap();
        let offsets = [
            layout.current,
            layout.attention_norm,
            layout.attention_input,
            layout.attention_work,
            layout.attention_core,
            layout.attention_output,
        ];
        assert!(offsets.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(offsets.iter().all(|offset| offset % ARENA_ALIGNMENT == 0));
        assert!(layout.bytes > layout.attention_output);
    }

    #[test]
    fn prompt_context_layout_has_two_aligned_full_hidden_buffers() {
        let layout = plan_prompt_context_layout(32_767, 5_120).unwrap();
        assert_eq!(layout.hidden_even, 0);
        assert!(layout.hidden_odd > layout.hidden_even);
        assert_eq!(layout.hidden_odd % ARENA_ALIGNMENT, 0);
        assert!(layout.bytes > layout.hidden_odd);
        assert_eq!(layout.bytes, 1_342_136_320);
    }

    #[test]
    fn prompt_context_reuses_capacity_but_grows_for_a_new_larger_prompt() {
        let original = plan_prompt_context_layout(24_576, 5_120).unwrap();
        let larger = plan_prompt_context_layout(28_393, 5_120).unwrap();
        let smaller = plan_prompt_context_layout(116, 5_120).unwrap();
        assert!(original.covers(original));
        assert!(original.covers(smaller));
        assert!(!original.covers(larger));
        assert!(larger.covers(original));
        assert!(!larger.covers(plan_prompt_context_layout(116, 4_096).unwrap()));
    }

    #[test]
    fn combined_scratch_includes_padding_and_rejects_invalid_geometry() {
        let bytes = Qwen35ResidentChunkArena::body_and_tail_bytes;
        let body = plan_body_layout(9, 7, 21, 23).unwrap();
        let tail = plan_tail_layout(9, 7, 29).unwrap();
        assert_eq!(bytes(9, 7, 21, 23, 29).unwrap(), body.bytes + tail.bytes);
        assert!(bytes(0, 7, 21, 23, 29).is_err());
        assert!(bytes(usize::MAX, 7, 21, 23, 29).is_err());
    }

    #[test]
    fn layouts_reject_zero_and_overflow_geometry() {
        assert!(plan_tail_layout(0, 1, 1).is_err());
        assert!(plan_tail_layout(usize::MAX, 2, 1).is_err());
        assert!(plan_body_layout(1, 0, 1, 1).is_err());
        assert!(plan_body_layout(usize::MAX, 1, 2, 1).is_err());
        assert!(plan_prompt_context_layout(0, 1).is_err());
        assert!(plan_prompt_context_layout(usize::MAX, 2).is_err());
    }

    #[test]
    fn input_upload_rejects_invalid_shape_before_loading_cuda() {
        let mut arena = Qwen35ResidentChunkArena::new();
        let result = arena.upload_body_input_f32(
            &[0.0; 3],
            1,
            4,
            1,
            std::ptr::dangling_mut::<c_void>(),
            std::ptr::dangling_mut::<c_void>(),
            "invalid",
        );
        assert!(result.unwrap_err().contains("input_shape"));
    }
}
