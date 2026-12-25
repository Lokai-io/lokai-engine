//! Bounded CUDA-event timing on a caller-owned stream.
//!
//! This is diagnostic infrastructure. Constructing a timeline allocates timed
//! events and `synchronize_last` introduces one explicit host fence. Hot paths
//! must therefore keep it behind a private, receipt-visible canary flag.

use crate::qwen35_block_tail_runtime::{open_first, symbol};
use std::ffi::c_void;
use std::sync::OnceLock;

type CudaEvent = *mut c_void;
type CudaStream = *mut c_void;
type CudaEventCreateWithFlags = unsafe extern "C" fn(*mut CudaEvent, u32) -> i32;
type CudaEventDestroy = unsafe extern "C" fn(CudaEvent) -> i32;
type CudaEventRecord = unsafe extern "C" fn(CudaEvent, CudaStream) -> i32;
type CudaEventSynchronize = unsafe extern "C" fn(CudaEvent) -> i32;
type CudaEventElapsedTime = unsafe extern "C" fn(*mut f32, CudaEvent, CudaEvent) -> i32;

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    event_create_with_flags: CudaEventCreateWithFlags,
    event_destroy: CudaEventDestroy,
    event_record: CudaEventRecord,
    event_synchronize: CudaEventSynchronize,
    event_elapsed_time: CudaEventElapsedTime,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

struct Event {
    pointer: CudaEvent,
    destroy: CudaEventDestroy,
}

impl Drop for Event {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

pub struct CudaDeviceTimeline {
    api: RuntimeApi,
    stream: CudaStream,
    events: Vec<Event>,
    recorded: usize,
    synchronized: bool,
}

impl CudaDeviceTimeline {
    pub fn new(stream_address: u64, event_capacity: usize) -> Result<Self, String> {
        if stream_address == 0 || event_capacity < 2 {
            return Err("cuda_device_timeline_invalid_shape".into());
        }
        Self::new_inner(stream_address as usize as CudaStream, event_capacity)
    }

    pub fn new_default_stream(event_capacity: usize) -> Result<Self, String> {
        if event_capacity < 2 {
            return Err("cuda_device_timeline_invalid_shape".into());
        }
        Self::new_inner(std::ptr::null_mut(), event_capacity)
    }

    fn new_inner(stream: CudaStream, event_capacity: usize) -> Result<Self, String> {
        let api = runtime_api()?;
        let mut events = Vec::with_capacity(event_capacity);
        for index in 0..event_capacity {
            let mut pointer = std::ptr::null_mut();
            let status = unsafe { (api.event_create_with_flags)(&mut pointer, 0) };
            if status != 0 || pointer.is_null() {
                return Err(format!(
                    "cuda_device_timeline_event_create:index={index}:status={status}"
                ));
            }
            events.push(Event {
                pointer,
                destroy: api.event_destroy,
            });
        }
        Ok(Self {
            api,
            stream,
            events,
            recorded: 0,
            synchronized: false,
        })
    }

    pub fn record(&mut self) -> Result<usize, String> {
        let index = self.recorded;
        let event = self
            .events
            .get(index)
            .ok_or_else(|| "cuda_device_timeline_event_capacity_exhausted".to_string())?;
        let status = unsafe { (self.api.event_record)(event.pointer, self.stream) };
        if status != 0 {
            return Err(format!(
                "cuda_device_timeline_event_record:index={index}:status={status}"
            ));
        }
        self.recorded = self.recorded.saturating_add(1);
        Ok(index)
    }

    pub fn synchronize_last(&mut self) -> Result<(), String> {
        if self.synchronized {
            return Err("cuda_device_timeline_already_synchronized".into());
        }
        let event = self
            .events
            .get(self.recorded.saturating_sub(1))
            .ok_or_else(|| "cuda_device_timeline_no_recorded_events".to_string())?;
        let status = unsafe { (self.api.event_synchronize)(event.pointer) };
        if status != 0 {
            return Err(format!(
                "cuda_device_timeline_event_synchronize:status={status}"
            ));
        }
        self.synchronized = true;
        Ok(())
    }

    /// Mark this timeline complete after a later event on the same stream was synchronized.
    ///
    /// # Safety
    ///
    /// The caller must have synchronized an event recorded after this timeline's final event
    /// on the same CUDA stream. Otherwise subsequent elapsed-time queries may race device work.
    pub unsafe fn assume_synchronized_by_later_stream_event(&mut self) -> Result<(), String> {
        if self.synchronized {
            return Err("cuda_device_timeline_already_synchronized".into());
        }
        if self.recorded == 0 {
            return Err("cuda_device_timeline_no_recorded_events".into());
        }
        self.synchronized = true;
        Ok(())
    }

    pub fn elapsed_ns(&self, start: usize, stop: usize) -> Result<u64, String> {
        if !self.synchronized || start >= stop || stop >= self.recorded {
            return Err(format!(
                "cuda_device_timeline_elapsed_bounds:start={start}:stop={stop}:recorded={}:synchronized={}",
                self.recorded, self.synchronized
            ));
        }
        let mut elapsed_ms = 0.0f32;
        let status = unsafe {
            (self.api.event_elapsed_time)(
                &mut elapsed_ms,
                self.events[start].pointer,
                self.events[stop].pointer,
            )
        };
        if status != 0 || !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return Err(format!(
                "cuda_device_timeline_event_elapsed:status={status}:elapsed_ms={elapsed_ms}"
            ));
        }
        Ok((f64::from(elapsed_ms) * 1_000_000.0)
            .round()
            .min(u64::MAX as f64) as u64)
    }

    pub fn recorded_count(&self) -> usize {
        self.recorded
    }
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
            event_create_with_flags: symbol(handle, "cudaEventCreateWithFlags")?,
            event_destroy: symbol(handle, "cudaEventDestroy")?,
            event_record: symbol(handle, "cudaEventRecord")?,
            event_synchronize: symbol(handle, "cudaEventSynchronize")?,
            event_elapsed_time: symbol(handle, "cudaEventElapsedTime")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_timeline_shapes_fail_before_loading_cuda() {
        assert!(CudaDeviceTimeline::new(0, 2).is_err());
        assert!(CudaDeviceTimeline::new(1, 1).is_err());
    }
}
