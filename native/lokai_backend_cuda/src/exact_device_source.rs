//! Exact MLF source-to-device ownership for modular CUDA model sessions.
//!
//! Source selection remains above this boundary. This lifecycle accepts one
//! already validated exact-source stage, packs it into one device arena, and
//! keeps both host and device storage alive until the consuming CUDA stream
//! proves completion. No process-local pointer crosses Phase A or the runtime
//! module ABI.

use crate::exact_source_pipeline::{CudaExactSourcePipeline, CudaExactSourceStage};
use crate::qwen35_block_tail_runtime::{allocate, open_first, symbol, DeviceAllocation};
use crate::qwen36_dense_ffn_upload::CudaPinnedHostBuffer;
use libc::{c_int, c_uint, c_void};
use serde_json::{json, Value};
use std::sync::OnceLock;
use std::time::Instant;

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;
const DEVICE_SOURCE_ALIGNMENT: usize = 256;

type CudaStream = *mut c_void;
type CudaEvent = *mut c_void;
type CudaMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, CudaStream) -> c_int;
#[cfg(test)]
type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type CudaStreamSynchronize = unsafe extern "C" fn(CudaStream) -> c_int;
type CudaEventCreateWithFlags = unsafe extern "C" fn(*mut CudaEvent, c_uint) -> c_int;
type CudaEventRecord = unsafe extern "C" fn(CudaEvent, CudaStream) -> c_int;
type CudaEventQuery = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventSynchronize = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventDestroy = unsafe extern "C" fn(CudaEvent) -> c_int;

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    memcpy_async: CudaMemcpyAsync,
    #[cfg(test)]
    memcpy: CudaMemcpy,
    stream_synchronize: CudaStreamSynchronize,
    event_create_with_flags: CudaEventCreateWithFlags,
    event_record: CudaEventRecord,
    event_query: CudaEventQuery,
    event_synchronize: CudaEventSynchronize,
    event_destroy: CudaEventDestroy,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

struct OwnedEvent {
    pointer: CudaEvent,
    destroy: CudaEventDestroy,
}

unsafe impl Send for OwnedEvent {}

impl Drop for OwnedEvent {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

/// Immutable view passed to a model kernel while the parent stage remains
/// alive. Pointer values are intentionally absent from serialized receipts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaExactDeviceSourceView {
    pub identity_sha256: [u8; 32],
    pub plan_slot: u64,
    pub source_bytes: u64,
    arena_offset: usize,
    pointer: *const c_void,
}

unsafe impl Send for CudaExactDeviceSourceView {}
unsafe impl Sync for CudaExactDeviceSourceView {}

impl CudaExactDeviceSourceView {
    pub fn device_pointer(&self) -> *const c_void {
        self.pointer
    }

    pub fn arena_offset(&self) -> usize {
        self.arena_offset
    }
}

/// Retired device storage and event state that can be rebound to a later
/// exact source stage after the prior consumer completion was observed.
pub struct CudaExactDeviceSourceSlot {
    device_arena: DeviceAllocation,
    upload_event: OwnedEvent,
    completion_event: OwnedEvent,
}

unsafe impl Send for CudaExactDeviceSourceSlot {}

pub struct CudaExactPinnedSourceInput<'a> {
    pub identity_sha256: [u8; 32],
    pub plan_slot: u64,
    pub payload: &'a CudaPinnedHostBuffer,
}

struct CudaExactUploadSource {
    identity_sha256: [u8; 32],
    plan_slot: u64,
    pointer: *const c_void,
    bytes: usize,
    cuda_pinned: bool,
}

/// Move-only exact source stage. One object owns source bytes, the packed
/// device arena, and the completion event for the complete consumer scope.
pub struct CudaExactDeviceSourceStage {
    submission_id: u64,
    token_ordinal: u64,
    first_block_ordinal: u32,
    group_ordinal: u32,
    declared_source_bytes: u64,
    packed_device_bytes: u64,
    upload_stream: CudaStream,
    upload_enqueue_ns: u64,
    pinned_source_count: usize,
    views: Vec<CudaExactDeviceSourceView>,
    source_stage: Option<CudaExactSourceStage>,
    device_arena: Option<DeviceAllocation>,
    upload_event: Option<OwnedEvent>,
    completion_event: Option<OwnedEvent>,
    upload_recorded: bool,
    source_recycled: bool,
    completion_recorded: bool,
    completion_observed: bool,
    lifecycle_slot_reused: bool,
    retired: bool,
}

unsafe impl Send for CudaExactDeviceSourceStage {}

impl CudaExactDeviceSourceStage {
    pub fn upload(
        stage: CudaExactSourceStage,
        stream: *mut c_void,
        label: &str,
    ) -> Result<Self, String> {
        Self::upload_reusing(stage, stream, label, None)
    }

    pub fn upload_reusing(
        stage: CudaExactSourceStage,
        stream: *mut c_void,
        label: &str,
        reusable_slot: Option<CudaExactDeviceSourceSlot>,
    ) -> Result<Self, String> {
        if stage.payloads.is_empty() {
            return Err(format!("cuda_exact_device_source_empty:{label}"));
        }
        let payload_sum = stage.payloads.iter().try_fold(0u64, |total, payload| {
            total
                .checked_add(payload.len() as u64)
                .ok_or_else(|| format!("cuda_exact_device_source_payload_sum_overflow:{label}"))
        })?;
        if payload_sum != stage.declared_source_bytes {
            return Err(format!(
                "cuda_exact_device_source_declared_bytes_mismatch:{label}:{payload_sum}!={}",
                stage.declared_source_bytes
            ));
        }

        let sources = stage
            .payloads
            .iter()
            .map(|payload| CudaExactUploadSource {
                identity_sha256: payload.identity_sha256,
                plan_slot: payload.plan_slot,
                pointer: payload.as_ptr().cast(),
                bytes: payload.len(),
                cuda_pinned: payload.is_cuda_pinned(),
            })
            .collect();
        Self::upload_sources_reusing(
            stage.submission_id,
            stage.token_ordinal,
            stage.first_block_ordinal,
            stage.group_ordinal,
            stage.declared_source_bytes,
            sources,
            Some(stage),
            stream,
            label,
            reusable_slot,
        )
    }

    pub fn execute_cached_pinned_sequence_reusing<F>(
        token_ordinal: u64,
        first_block_ordinal: u32,
        groups: &[[CudaExactPinnedSourceInput<'_>; 2]],
        stream: *mut c_void,
        label: &str,
        reusable_slot: Option<CudaExactDeviceSourceSlot>,
        mut consume: F,
    ) -> Result<Self, String>
    where
        F: FnMut(usize, &[CudaExactDeviceSourceView]) -> Result<(), String>,
    {
        if groups.is_empty() {
            return Err(format!("cuda_exact_cached_device_sequence_empty:{label}"));
        }
        let mut maximum_packed_bytes = 0usize;
        let mut declared_source_bytes = 0u64;
        for group in groups {
            let mut packed_bytes = 0usize;
            for input in group {
                if input.payload.is_empty() {
                    return Err(format!(
                        "cuda_exact_cached_device_sequence_payload_empty:{label}:slot={}",
                        input.plan_slot
                    ));
                }
                packed_bytes = align_up(packed_bytes, DEVICE_SOURCE_ALIGNMENT)?;
                packed_bytes = packed_bytes
                    .checked_add(input.payload.len())
                    .ok_or_else(|| {
                        format!("cuda_exact_cached_device_sequence_arena_overflow:{label}")
                    })?;
                declared_source_bytes = declared_source_bytes
                    .checked_add(input.payload.len() as u64)
                    .ok_or_else(|| {
                        format!("cuda_exact_cached_device_sequence_bytes_overflow:{label}")
                    })?;
            }
            maximum_packed_bytes = maximum_packed_bytes.max(packed_bytes);
        }

        let api = runtime_api()?;
        let lifecycle_slot_reused = reusable_slot.is_some();
        let (device_arena, upload_event, completion_event) = match reusable_slot {
            Some(slot) => {
                let CudaExactDeviceSourceSlot {
                    device_arena,
                    upload_event,
                    completion_event,
                } = slot;
                let device_arena = if device_arena.bytes >= maximum_packed_bytes {
                    device_arena
                } else {
                    allocate(maximum_packed_bytes, label)?
                };
                (device_arena, upload_event, completion_event)
            }
            None => {
                let mut upload_pointer = std::ptr::null_mut();
                let create_status = unsafe {
                    (api.event_create_with_flags)(&mut upload_pointer, CUDA_EVENT_DISABLE_TIMING)
                };
                if create_status != 0 || upload_pointer.is_null() {
                    return Err(format!(
                        "cuda_exact_cached_device_sequence_upload_event_create_failed:{label}:status={create_status}"
                    ));
                }
                let upload_event = OwnedEvent {
                    pointer: upload_pointer,
                    destroy: api.event_destroy,
                };
                let mut completion_pointer = std::ptr::null_mut();
                let create_status = unsafe {
                    (api.event_create_with_flags)(
                        &mut completion_pointer,
                        CUDA_EVENT_DISABLE_TIMING,
                    )
                };
                if create_status != 0 || completion_pointer.is_null() {
                    return Err(format!(
                        "cuda_exact_cached_device_sequence_completion_event_create_failed:{label}:status={create_status}"
                    ));
                }
                let completion_event = OwnedEvent {
                    pointer: completion_pointer,
                    destroy: api.event_destroy,
                };
                (
                    allocate(maximum_packed_bytes, label)?,
                    upload_event,
                    completion_event,
                )
            }
        };

        let upload_started = Instant::now();
        let mut receipt_views = Vec::with_capacity(groups.len().saturating_mul(2));
        for (group_index, group) in groups.iter().enumerate() {
            let mut offsets = [0usize; 2];
            let mut packed_bytes = 0usize;
            for (index, input) in group.iter().enumerate() {
                packed_bytes = align_up(packed_bytes, DEVICE_SOURCE_ALIGNMENT)?;
                offsets[index] = packed_bytes;
                packed_bytes = packed_bytes
                    .checked_add(input.payload.len())
                    .ok_or_else(|| {
                        format!("cuda_exact_cached_device_sequence_arena_overflow:{label}")
                    })?;
            }
            let mut group_views = Vec::with_capacity(2);
            for (input, offset) in group.iter().zip(offsets) {
                let destination = unsafe { device_arena.pointer.cast::<u8>().add(offset).cast() };
                let status = unsafe {
                    (api.memcpy_async)(
                        destination,
                        input.payload.as_slice().as_ptr().cast(),
                        input.payload.len(),
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    )
                };
                if status != 0 {
                    let fence_status = unsafe { (api.stream_synchronize)(stream) };
                    if fence_status != 0 {
                        std::mem::forget(device_arena);
                    }
                    return Err(format!(
                        "cuda_exact_cached_device_sequence_h2d_failed:{label}:slot={}:status={status}:fence_status={fence_status}",
                        input.plan_slot
                    ));
                }
                group_views.push(CudaExactDeviceSourceView {
                    identity_sha256: input.identity_sha256,
                    plan_slot: input.plan_slot,
                    source_bytes: input.payload.len() as u64,
                    arena_offset: offset,
                    pointer: destination.cast_const(),
                });
            }
            if let Err(error) = consume(group_index, &group_views) {
                let fence_status = unsafe { (api.stream_synchronize)(stream) };
                if fence_status != 0 {
                    std::mem::forget(device_arena);
                }
                return Err(format!(
                    "cuda_exact_cached_device_sequence_consume_failed:{label}:group={group_index}:fence_status={fence_status}:{error}"
                ));
            }
            receipt_views.extend(group_views);
        }
        let upload_status = unsafe { (api.event_record)(upload_event.pointer, stream) };
        if upload_status != 0 {
            let fence_status = unsafe { (api.stream_synchronize)(stream) };
            if fence_status != 0 {
                std::mem::forget(device_arena);
            }
            return Err(format!(
                "cuda_exact_cached_device_sequence_upload_event_record_failed:{label}:status={upload_status}:fence_status={fence_status}"
            ));
        }
        Ok(Self {
            submission_id: 0,
            token_ordinal,
            first_block_ordinal,
            group_ordinal: 0,
            declared_source_bytes,
            packed_device_bytes: maximum_packed_bytes as u64,
            upload_stream: stream,
            upload_enqueue_ns: upload_started.elapsed().as_nanos() as u64,
            pinned_source_count: receipt_views.len(),
            views: receipt_views,
            source_stage: None,
            device_arena: Some(device_arena),
            upload_event: Some(upload_event),
            completion_event: Some(completion_event),
            upload_recorded: true,
            source_recycled: true,
            completion_recorded: false,
            completion_observed: false,
            lifecycle_slot_reused,
            retired: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_sources_reusing(
        submission_id: u64,
        token_ordinal: u64,
        first_block_ordinal: u32,
        group_ordinal: u32,
        declared_source_bytes: u64,
        sources: Vec<CudaExactUploadSource>,
        source_stage: Option<CudaExactSourceStage>,
        stream: *mut c_void,
        label: &str,
        reusable_slot: Option<CudaExactDeviceSourceSlot>,
    ) -> Result<Self, String> {
        let mut offsets = Vec::with_capacity(sources.len());
        let mut packed_bytes = 0usize;
        for source in &sources {
            packed_bytes = align_up(packed_bytes, DEVICE_SOURCE_ALIGNMENT)?;
            offsets.push(packed_bytes);
            packed_bytes = packed_bytes
                .checked_add(source.bytes)
                .ok_or_else(|| format!("cuda_exact_device_source_arena_overflow:{label}"))?;
        }
        let api = runtime_api()?;
        let lifecycle_slot_reused = reusable_slot.is_some();
        let (device_arena, upload_event, completion_event) = match reusable_slot {
            Some(slot) => {
                let CudaExactDeviceSourceSlot {
                    device_arena,
                    upload_event,
                    completion_event,
                } = slot;
                let device_arena = if device_arena.bytes >= packed_bytes {
                    device_arena
                } else {
                    allocate(packed_bytes, label)?
                };
                (device_arena, upload_event, completion_event)
            }
            None => {
                let mut upload_pointer = std::ptr::null_mut();
                let create_status = unsafe {
                    (api.event_create_with_flags)(&mut upload_pointer, CUDA_EVENT_DISABLE_TIMING)
                };
                if create_status != 0 || upload_pointer.is_null() {
                    return Err(format!(
                        "cuda_exact_device_source_upload_event_create_failed:{label}:status={create_status}"
                    ));
                }
                let upload_event = OwnedEvent {
                    pointer: upload_pointer,
                    destroy: api.event_destroy,
                };
                let mut completion_pointer = std::ptr::null_mut();
                let create_status = unsafe {
                    (api.event_create_with_flags)(
                        &mut completion_pointer,
                        CUDA_EVENT_DISABLE_TIMING,
                    )
                };
                if create_status != 0 || completion_pointer.is_null() {
                    return Err(format!(
                        "cuda_exact_device_source_completion_event_create_failed:{label}:status={create_status}"
                    ));
                }
                let completion_event = OwnedEvent {
                    pointer: completion_pointer,
                    destroy: api.event_destroy,
                };
                (
                    allocate(packed_bytes, label)?,
                    upload_event,
                    completion_event,
                )
            }
        };
        let upload_started = Instant::now();
        let mut views = Vec::with_capacity(sources.len());
        let mut pinned_source_count = 0usize;
        for (source, offset) in sources.iter().zip(offsets) {
            if source.cuda_pinned {
                pinned_source_count = pinned_source_count.saturating_add(1);
            }
            let destination = unsafe { device_arena.pointer.cast::<u8>().add(offset).cast() };
            let status = unsafe {
                (api.memcpy_async)(
                    destination,
                    source.pointer,
                    source.bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            };
            if status != 0 {
                let plan_slot = source.plan_slot;
                let fence_status = unsafe { (api.stream_synchronize)(stream) };
                if fence_status != 0 {
                    std::mem::forget(device_arena);
                    std::mem::forget(source_stage);
                }
                return Err(format!(
                    "cuda_exact_device_source_h2d_failed:{label}:slot={}:status={status}:fence_status={fence_status}",
                    plan_slot
                ));
            }
            views.push(CudaExactDeviceSourceView {
                identity_sha256: source.identity_sha256,
                plan_slot: source.plan_slot,
                source_bytes: source.bytes as u64,
                arena_offset: offset,
                pointer: destination.cast_const(),
            });
        }
        let upload_status = unsafe { (api.event_record)(upload_event.pointer, stream) };
        if upload_status != 0 {
            let fence_status = unsafe { (api.stream_synchronize)(stream) };
            if fence_status != 0 {
                std::mem::forget(device_arena);
                std::mem::forget(source_stage);
            }
            return Err(format!(
                "cuda_exact_device_source_upload_event_record_failed:{label}:status={upload_status}:fence_status={fence_status}"
            ));
        }
        let upload_enqueue_ns = upload_started.elapsed().as_nanos() as u64;
        let source_recycled = source_stage.is_none();
        Ok(Self {
            submission_id,
            token_ordinal,
            first_block_ordinal,
            group_ordinal,
            declared_source_bytes,
            packed_device_bytes: packed_bytes as u64,
            upload_stream: stream,
            upload_enqueue_ns,
            pinned_source_count,
            views,
            source_stage,
            device_arena: Some(device_arena),
            upload_event: Some(upload_event),
            completion_event: Some(completion_event),
            upload_recorded: true,
            source_recycled,
            completion_recorded: false,
            completion_observed: false,
            lifecycle_slot_reused,
            retired: false,
        })
    }

    pub fn views(&self) -> &[CudaExactDeviceSourceView] {
        &self.views
    }

    pub fn first_block_ordinal(&self) -> u32 {
        self.first_block_ordinal
    }

    pub fn token_ordinal(&self) -> u64 {
        self.token_ordinal
    }

    /// Record after the final kernel that consumes any source view. Upload and
    /// compute must share a stream so ordering is physical, not inferred.
    pub fn record_consumed(&mut self, stream: *mut c_void, label: &str) -> Result<(), String> {
        if self.completion_recorded || self.completion_observed {
            return Err(format!(
                "cuda_exact_device_source_completion_repeated:{label}"
            ));
        }
        if stream != self.upload_stream {
            return Err(format!("cuda_exact_device_source_stream_changed:{label}"));
        }
        let event = self
            .completion_event
            .as_ref()
            .ok_or_else(|| format!("cuda_exact_device_source_event_missing:{label}"))?;
        let api = runtime_api()?;
        let status = unsafe { (api.event_record)(event.pointer, stream) };
        if status != 0 {
            let fence_status = unsafe { (api.stream_synchronize)(stream) };
            if fence_status == 0 {
                self.completion_observed = true;
            }
            return Err(format!(
                "cuda_exact_device_source_event_record_failed:{label}:status={status}:fence_status={fence_status}"
            ));
        }
        self.completion_recorded = true;
        Ok(())
    }

    /// Recycle host source buffers as soon as H2D is complete. Device storage
    /// remains owned until the separate consumer completion event retires.
    pub fn recycle_source_if_ready(
        &mut self,
        pipeline: &mut CudaExactSourcePipeline,
        label: &str,
    ) -> Result<bool, String> {
        if self.source_stage.is_none() {
            self.source_recycled = true;
            return Ok(true);
        }
        if !self.upload_recorded {
            return Err(format!(
                "cuda_exact_device_source_upload_not_recorded:{label}"
            ));
        }
        let event = self
            .upload_event
            .as_ref()
            .ok_or_else(|| format!("cuda_exact_device_source_upload_event_missing:{label}"))?;
        let status = unsafe { (runtime_api()?.event_query)(event.pointer) };
        if event_query_not_ready(status) {
            return Ok(false);
        }
        if status != 0 {
            return Err(format!(
                "cuda_exact_device_source_upload_event_query_failed:{label}:status={status}"
            ));
        }
        let stage = self
            .source_stage
            .take()
            .ok_or_else(|| format!("cuda_exact_device_source_stage_missing:{label}"))?;
        pipeline.release(stage).map_err(|error| {
            format!("cuda_exact_device_source_pipeline_release:{label}:{error}")
        })?;
        self.source_recycled = true;
        Ok(true)
    }

    /// Activation-time counterpart to nonblocking recycling. This waits only
    /// for this stage's H2D event, never for the complete device or consumer
    /// stream, then returns pinned source storage to the bounded pipeline.
    pub fn recycle_source_after_upload(
        &mut self,
        pipeline: &mut CudaExactSourcePipeline,
        label: &str,
    ) -> Result<(), String> {
        if self.source_stage.is_none() {
            self.source_recycled = true;
            return Ok(());
        }
        if !self.upload_recorded {
            return Err(format!(
                "cuda_exact_device_source_upload_not_recorded:{label}"
            ));
        }
        let event = self
            .upload_event
            .as_ref()
            .ok_or_else(|| format!("cuda_exact_device_source_upload_event_missing:{label}"))?;
        let status = unsafe { (runtime_api()?.event_synchronize)(event.pointer) };
        if status != 0 {
            return Err(format!(
                "cuda_exact_device_source_upload_event_wait_failed:{label}:status={status}"
            ));
        }
        if !self.recycle_source_if_ready(pipeline, label)? {
            return Err(format!(
                "cuda_exact_device_source_upload_event_unresolved:{label}"
            ));
        }
        Ok(())
    }

    pub fn poll_consumed(&mut self, label: &str) -> Result<bool, String> {
        if self.completion_observed {
            return Ok(true);
        }
        if !self.completion_recorded {
            return Err(format!(
                "cuda_exact_device_source_completion_not_recorded:{label}"
            ));
        }
        let event = self
            .completion_event
            .as_ref()
            .ok_or_else(|| format!("cuda_exact_device_source_event_missing:{label}"))?;
        let status = unsafe { (runtime_api()?.event_query)(event.pointer) };
        if status == 0 {
            self.completion_observed = true;
            Ok(true)
        } else if event_query_not_ready(status) {
            Ok(false)
        } else {
            Err(format!(
                "cuda_exact_device_source_event_query_failed:{label}:status={status}"
            ))
        }
    }

    /// Return the host stage to its bounded read pipeline and release device
    /// storage. Callers should poll first; retirement never hides a wait.
    pub fn retire(
        mut self,
        pipeline: &mut CudaExactSourcePipeline,
        label: &str,
    ) -> Result<Value, String> {
        if !self.recycle_source_if_ready(pipeline, label)? {
            return Err(format!(
                "cuda_exact_device_source_source_recycle_pending:{label}"
            ));
        }
        if !self.poll_consumed(label)? {
            return Err(format!("cuda_exact_device_source_retire_pending:{label}"));
        }
        self.device_arena.take();
        self.retired = true;
        Ok(self.receipt())
    }

    /// Retire an exact stage while retaining its bounded device arena and
    /// event pair for a later stage on the same governed session.
    pub fn retire_reusable(
        mut self,
        pipeline: &mut CudaExactSourcePipeline,
        label: &str,
    ) -> Result<(Value, CudaExactDeviceSourceSlot), String> {
        if !self.recycle_source_if_ready(pipeline, label)? {
            return Err(format!(
                "cuda_exact_device_source_source_recycle_pending:{label}"
            ));
        }
        if !self.poll_consumed(label)? {
            return Err(format!("cuda_exact_device_source_retire_pending:{label}"));
        }
        self.retired = true;
        let receipt = self.receipt();
        let slot = CudaExactDeviceSourceSlot {
            device_arena: self.device_arena.take().ok_or_else(|| {
                format!("cuda_exact_device_source_reusable_arena_missing:{label}")
            })?,
            upload_event: self.upload_event.take().ok_or_else(|| {
                format!("cuda_exact_device_source_reusable_upload_event_missing:{label}")
            })?,
            completion_event: self.completion_event.take().ok_or_else(|| {
                format!("cuda_exact_device_source_reusable_completion_event_missing:{label}")
            })?,
        };
        Ok((receipt, slot))
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.cuda_exact_device_source_stage.v1",
            "owner": "lokai_backend_cuda::exact_device_source",
            "submission_id": self.submission_id,
            "token_ordinal": self.token_ordinal,
            "first_block_ordinal": self.first_block_ordinal,
            "group_ordinal": self.group_ordinal,
            "source_count": self.views.len(),
            "declared_source_bytes": self.declared_source_bytes,
            "packed_device_bytes": self.packed_device_bytes,
            "alignment_bytes": DEVICE_SOURCE_ALIGNMENT,
            "pinned_source_count": self.pinned_source_count,
            "upload_enqueue_ns": self.upload_enqueue_ns,
            "upload_recorded": self.upload_recorded,
            "source_recycled": self.source_recycled,
            "completion_recorded": self.completion_recorded,
            "completion_observed": self.completion_observed,
            "lifecycle_slot_reused": self.lifecycle_slot_reused,
            "retired": self.retired,
            "device_wide_sync": false,
            "serialized_device_pointers": false,
        })
    }

    fn leak_unresolved(&mut self) {
        if let Some(stage) = self.source_stage.take() {
            std::mem::forget(stage);
        }
        if let Some(arena) = self.device_arena.take() {
            std::mem::forget(arena);
        }
        if let Some(event) = self.upload_event.take() {
            std::mem::forget(event);
        }
        if let Some(event) = self.completion_event.take() {
            std::mem::forget(event);
        }
    }
}

impl Drop for CudaExactDeviceSourceStage {
    fn drop(&mut self) {
        if self.retired {
            return;
        }
        let Ok(api) = runtime_api() else {
            self.leak_unresolved();
            return;
        };
        let upload_status = if self.source_stage.is_none() {
            0
        } else if self.upload_recorded {
            self.upload_event
                .as_ref()
                .map(|event| unsafe { (api.event_synchronize)(event.pointer) })
                .unwrap_or(-1)
        } else {
            unsafe { (api.stream_synchronize)(self.upload_stream) }
        };
        if upload_status != 0 {
            self.leak_unresolved();
            return;
        }
        let consume_status = if self.completion_observed {
            0
        } else if self.completion_recorded {
            self.completion_event
                .as_ref()
                .map(|event| unsafe { (api.event_synchronize)(event.pointer) })
                .unwrap_or(-1)
        } else {
            unsafe { (api.stream_synchronize)(self.upload_stream) }
        };
        if consume_status != 0 {
            self.leak_unresolved();
        }
    }
}

fn align_up(value: usize, alignment: usize) -> Result<usize, String> {
    value
        .checked_add(alignment - 1)
        .map(|next| next & !(alignment - 1))
        .ok_or_else(|| "cuda_exact_device_source_alignment_overflow".to_string())
}

fn event_query_not_ready(status: c_int) -> bool {
    matches!(status, 34 | 600)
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
            memcpy_async: symbol(handle, "cudaMemcpyAsync")?,
            #[cfg(test)]
            memcpy: symbol(handle, "cudaMemcpy")?,
            stream_synchronize: symbol(handle, "cudaStreamSynchronize")?,
            event_create_with_flags: symbol(handle, "cudaEventCreateWithFlags")?,
            event_record: symbol(handle, "cudaEventRecord")?,
            event_query: symbol(handle, "cudaEventQuery")?,
            event_synchronize: symbol(handle, "cudaEventSynchronize")?,
            event_destroy: symbol(handle, "cudaEventDestroy")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact_source_pipeline::{
        CudaExactSourceIsland, CudaExactSourcePipelineLimits, CudaExactSourceSpec,
    };
    use crate::execution::{
        CudaCompletionScope, CudaDemandAuthority, CudaExecutionStage, CudaSourceDemand,
        CudaSubmission,
    };
    use std::fs;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn alignment_and_not_ready_contract_are_stable() {
        assert_eq!(align_up(0, DEVICE_SOURCE_ALIGNMENT).unwrap(), 0);
        assert_eq!(align_up(1, DEVICE_SOURCE_ALIGNMENT).unwrap(), 256);
        assert_eq!(align_up(256, DEVICE_SOURCE_ALIGNMENT).unwrap(), 256);
        assert!(event_query_not_ready(34));
        assert!(event_query_not_ready(600));
        assert!(!event_query_not_ready(0));
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn exact_source_stage_uploads_and_retires_without_device_wide_sync() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("lokai-exact-device-source-{nonce}"));
        fs::create_dir_all(&root).unwrap();
        let payloads = [vec![1u8, 2, 3, 4], vec![5u8, 6, 7, 8, 9]];
        let mut specs = Vec::new();
        let mut demands = Vec::new();
        for (index, payload) in payloads.iter().enumerate() {
            let path = root.join(format!("source-{index}.bin"));
            fs::write(&path, payload).unwrap();
            let identity = [index as u8 + 1; 32];
            specs.push(CudaExactSourceSpec {
                identity_sha256: identity,
                plan_slot: index as u64 + 1,
                path: path.canonicalize().unwrap(),
                source_offset: 0,
                source_bytes: payload.len() as u64,
            });
            demands.push(CudaSourceDemand {
                identity_sha256: identity,
                plan_slot: index as u64 + 1,
                source_bytes: payload.len() as u64,
                authority: CudaDemandAuthority::Exact,
            });
        }
        let submission = CudaSubmission {
            submission_id: 1,
            token_ordinal: 7,
            block_ordinal: 3,
            group_ordinal: 0,
            priority: 3,
            stage: CudaExecutionStage::ModelBlockBody,
            completion_scope: CudaCompletionScope::StreamedBlockIsland,
            source: None,
            source_demands: demands,
            source_demand_block_counts: vec![2],
        };
        let island = CudaExactSourceIsland::bind(&submission, specs).unwrap();
        let mut pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: 1,
                maximum_demands: 2,
                maximum_stage_bytes: 16,
                maximum_live_stages: 1,
                source_readers: 1,
                byte_balanced_readers: true,
                automatic_read_ahead: true,
            })
            .unwrap();
        pipeline.admit_token(vec![island]).unwrap();
        let stage = pipeline.take_next().unwrap().unwrap();
        let mut device =
            CudaExactDeviceSourceStage::upload(stage, std::ptr::null_mut(), "test").unwrap();
        assert_eq!(device.views().len(), payloads.len());
        for (view, expected) in device.views().iter().zip(&payloads) {
            let mut actual = vec![0u8; expected.len()];
            let status = unsafe {
                (runtime_api().unwrap().memcpy)(
                    actual.as_mut_ptr().cast(),
                    view.device_pointer(),
                    actual.len(),
                    2,
                )
            };
            assert_eq!(status, 0);
            assert_eq!(&actual, expected);
        }
        device
            .record_consumed(std::ptr::null_mut(), "test")
            .unwrap();
        for _ in 0..100 {
            let _ = device
                .recycle_source_if_ready(&mut pipeline, "test")
                .unwrap();
            if device.poll_consumed("test").unwrap() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(device
            .recycle_source_if_ready(&mut pipeline, "test")
            .unwrap());
        assert_eq!(pipeline.receipt().stages_released, 1);
        assert!(device.poll_consumed("test").unwrap());
        let receipt = device.retire(&mut pipeline, "test").unwrap();
        assert_eq!(receipt["source_count"], 2);
        assert_eq!(receipt["completion_observed"], true);
        assert_eq!(receipt["source_recycled"], true);
        assert_eq!(receipt["device_wide_sync"], false);
        assert_eq!(pipeline.receipt().live_stages, 0);
        fs::remove_dir_all(root).unwrap();
    }
}
