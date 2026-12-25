//! One nonblocking CUDA stream owned for an entire modular model session.

use crate::qwen35_block_tail_runtime::{
    allocate, copy_device_to_pinned_host_async, open_first, symbol, DeviceAllocation,
};
use crate::qwen36_dense_ffn_upload::CudaPinnedHostBuffer;
use libc::{c_int, c_uint, c_void};
use serde_json::{json, Value};
use std::sync::OnceLock;

type CudaStream = *mut c_void;
type CudaEvent = *mut c_void;
type CudaStreamCreateWithFlags = unsafe extern "C" fn(*mut CudaStream, c_uint) -> c_int;
type CudaStreamDestroy = unsafe extern "C" fn(CudaStream) -> c_int;
type CudaStreamQuery = unsafe extern "C" fn(CudaStream) -> c_int;
type CudaStreamSynchronize = unsafe extern "C" fn(CudaStream) -> c_int;
type CudaEventCreateWithFlags = unsafe extern "C" fn(*mut CudaEvent, c_uint) -> c_int;
type CudaEventDestroy = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventRecord = unsafe extern "C" fn(CudaEvent, CudaStream) -> c_int;
type CudaEventQuery = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventSynchronize = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaStreamWaitEvent = unsafe extern "C" fn(CudaStream, CudaEvent, c_uint) -> c_int;
type CudaDeviceSynchronize = unsafe extern "C" fn() -> c_int;
type CudaSetDevice = unsafe extern "C" fn(c_int) -> c_int;
type CudaFree = unsafe extern "C" fn(*mut c_void) -> c_int;

const CUDA_STREAM_NON_BLOCKING: c_uint = 1;
const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;

const fn event_query_not_ready(status: c_int) -> bool {
    matches!(status, 34 | 600)
}

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    stream_create_with_flags: CudaStreamCreateWithFlags,
    stream_destroy: CudaStreamDestroy,
    stream_query: CudaStreamQuery,
    stream_synchronize: CudaStreamSynchronize,
    event_create_with_flags: CudaEventCreateWithFlags,
    event_destroy: CudaEventDestroy,
    event_record: CudaEventRecord,
    event_query: CudaEventQuery,
    event_synchronize: CudaEventSynchronize,
    stream_wait_event: CudaStreamWaitEvent,
    device_synchronize: CudaDeviceSynchronize,
    set_device: CudaSetDevice,
    free: CudaFree,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

static RUNTIME: OnceLock<Result<RuntimeApi, String>> = OnceLock::new();
static SYNC_TRACE_ENABLED: OnceLock<bool> = OnceLock::new();
static ADAPTIVE_SYNC_SPIN_US: OnceLock<u64> = OnceLock::new();

fn sync_trace_enabled() -> bool {
    *SYNC_TRACE_ENABLED.get_or_init(|| {
        matches!(
            std::env::var("LOKAI_CUDA_STREAM_SYNC_TRACE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn adaptive_sync_spin_us() -> u64 {
    *ADAPTIVE_SYNC_SPIN_US.get_or_init(|| {
        std::env::var("LOKAI_CUDA_STREAM_ADAPTIVE_SYNC_SPIN_US")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}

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
            stream_create_with_flags: symbol(handle, "cudaStreamCreateWithFlags")?,
            stream_destroy: symbol(handle, "cudaStreamDestroy")?,
            stream_query: symbol(handle, "cudaStreamQuery")?,
            stream_synchronize: symbol(handle, "cudaStreamSynchronize")?,
            event_create_with_flags: symbol(handle, "cudaEventCreateWithFlags")?,
            event_destroy: symbol(handle, "cudaEventDestroy")?,
            event_record: symbol(handle, "cudaEventRecord")?,
            event_query: symbol(handle, "cudaEventQuery")?,
            event_synchronize: symbol(handle, "cudaEventSynchronize")?,
            stream_wait_event: symbol(handle, "cudaStreamWaitEvent")?,
            device_synchronize: symbol(handle, "cudaDeviceSynchronize")?,
            set_device: symbol(handle, "cudaSetDevice")?,
            free: symbol(handle, "cudaFree")?,
        })
    }
}

/// Diagnostic full-device boundary used to localize a missing stream
/// dependency. Product execution should use events instead of retaining this
/// global barrier once the producer stream has been identified.
pub fn synchronize_cuda_device(reason: &str) -> Result<(), String> {
    if reason.is_empty() {
        return Err("cuda_device_sync_reason_empty".into());
    }
    if sync_trace_enabled() {
        eprintln!("lokai_cuda_device_sync reason={reason}");
    }
    let status = unsafe { (runtime_api()?.device_synchronize)() };
    if status != 0 {
        return Err(format!("cuda_device_sync_failed:{reason}:status={status}"));
    }
    Ok(())
}

/// Establish the selected CUDA runtime context without allocating model state.
/// Independently linked modules must not rely on Python, Torch, or another
/// module having initialized CUDA first.
pub fn ensure_cuda_runtime_context(device_ordinal: i32) -> Result<(), String> {
    if device_ordinal < 0 {
        return Err(format!(
            "cuda_session_stream_device_ordinal_invalid:{device_ordinal}"
        ));
    }
    let api = runtime_api()?;
    let set_status = unsafe { (api.set_device)(device_ordinal) };
    if set_status != 0 {
        return Err(format!(
            "cuda_session_stream_set_device_failed:{device_ordinal}:status={set_status}"
        ));
    }
    let context_status = unsafe { (api.free)(std::ptr::null_mut()) };
    if context_status != 0 {
        return Err(format!(
            "cuda_session_stream_context_activation_failed:{device_ordinal}:status={context_status}"
        ));
    }
    Ok(())
}

/// Shareable physical stream owner. Model resources retain an `Arc` to this
/// object so the stream cannot disappear before their CUDA allocations.
pub struct CudaSessionStream {
    pointer: CudaStream,
    api: RuntimeApi,
    label: String,
    owned: bool,
}

/// Reusable dependency event owned beside persistent session streams.
pub struct CudaSessionEvent {
    pointer: CudaEvent,
    api: RuntimeApi,
    label: String,
}

/// Session-owned device storage for modular runtimes that need a stable
/// process-local workspace without exporting allocator ownership over an ABI.
pub struct CudaSessionWorkspace {
    allocation: DeviceAllocation,
    label: String,
}

unsafe impl Send for CudaSessionWorkspace {}

pub struct CudaWorkspaceGrowth<'a> {
    pub source: &'a CudaSessionWorkspace,
    pub valid_bytes: usize,
    pub new_bytes: usize,
    pub label: String,
}

/// Allocate the complete replacement set before copying. Old owners remain
/// borrowed until the stream retires, so failed admission cannot destroy a prefix.
pub fn grow_workspaces_preserving_prefix(
    stream: &CudaSessionStream,
    growth: &[CudaWorkspaceGrowth<'_>],
) -> Result<Vec<CudaSessionWorkspace>, String> {
    if growth.is_empty() { return Ok(Vec::new()); }
    for item in growth {
        validate_workspace_growth(item.source.bytes(), item.valid_bytes, item.new_bytes)?;
    }
    let replacements = growth.iter().map(|item| {
        CudaSessionWorkspace::allocate(item.new_bytes, item.label.clone())
    }).collect::<Result<Vec<_>, _>>()?;
    let result = growth.iter().zip(&replacements).try_for_each(|(item, replacement)| {
        if item.valid_bytes == 0 { return Ok(()); }
        crate::qwen35_resident_chunk_runtime::copy_device_to_device_async(
            replacement.address(), item.source.address(), item.valid_bytes,
            stream.address(), &item.label,
        )
    });
    // Also retire copies submitted before an error, before replacements drop.
    let retired = stream.synchronize("workspace_growth_prefix_copy");
    result?;
    retired?;
    Ok(replacements)
}

fn validate_workspace_growth(source: usize, valid: usize, replacement: usize) -> Result<(), String> {
    if valid > source || replacement <= source {
        return Err(format!("cuda_workspace_growth_bounds:{source}:{valid}:{replacement}"));
    }
    Ok(())
}

impl CudaSessionWorkspace {
    pub fn allocate(bytes: usize, label: impl Into<String>) -> Result<Self, String> {
        let label = label.into();
        if bytes == 0 || label.trim().is_empty() {
            return Err(format!(
                "cuda_session_workspace_invalid_request:{label}:{bytes}"
            ));
        }
        Ok(Self {
            allocation: allocate(bytes, &label)?,
            label,
        })
    }

    pub fn address(&self) -> u64 {
        self.allocation.pointer as usize as u64
    }

    pub fn bytes(&self) -> usize {
        self.allocation.bytes
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// Clear this allocation on its owner's stream without a host upload.
    /// The owner must keep the workspace alive until that stream completes.
    pub fn zero_on_stream(&self, stream_address: u64) -> Result<(), String> {
        unsafe { crate::qwen35_block_tail_runtime::zero_device_async(
            self.allocation.pointer, self.bytes(), stream_address as usize as CudaStream, &self.label)
        }
    }

    pub fn copy_from_host<T: Copy>(&self, values: &[T]) -> Result<(), String> {
        self.copy_from_host_at(0, values)
    }

    pub fn copy_from_host_at<T: Copy>(
        &self,
        byte_offset: usize,
        values: &[T],
    ) -> Result<(), String> {
        let bytes = std::mem::size_of_val(values);
        let end = byte_offset.checked_add(bytes).ok_or_else(|| {
            format!(
                "cuda_session_workspace_h2d_offset_overflow:{}:{byte_offset}:{bytes}",
                self.label
            )
        })?;
        if bytes == 0 || end > self.bytes() {
            return Err(format!(
                "cuda_session_workspace_h2d_bounds:{}:{byte_offset}:{bytes}:{}",
                self.label,
                self.bytes()
            ));
        }
        let destination = unsafe { self.allocation.pointer.cast::<u8>().add(byte_offset) }.cast();
        super::qwen35_block_tail_runtime::copy_host_to_device(
            destination,
            values.as_ptr().cast(),
            bytes,
            &self.label,
        )
    }

    pub fn copy_to_host<T: Copy>(&self, values: &mut [T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(values);
        if bytes == 0 || bytes > self.bytes() {
            return Err(format!(
                "cuda_session_workspace_d2h_bounds:{}:{bytes}:{}",
                self.label,
                self.bytes()
            ));
        }
        super::qwen35_block_tail_runtime::copy_device_to_host(
            values.as_mut_ptr().cast(),
            self.allocation.pointer,
            bytes,
            &self.label,
        )
    }

    pub fn copy_to_host_at<T: Copy>(&self, byte_offset: usize, values: &mut [T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(values);
        let end = byte_offset.checked_add(bytes).ok_or("cuda_workspace_d2h_range_overflow")?;
        if bytes == 0 || end > self.bytes() { return Err("cuda_workspace_d2h_range_out_of_bounds".into()); }
        let source = unsafe { self.allocation.pointer.cast::<u8>().add(byte_offset) }.cast();
        super::qwen35_block_tail_runtime::copy_device_to_host(values.as_mut_ptr().cast(), source, bytes, &self.label)
    }

    /// Queue a checked D2H copy into stable CUDA-pinned storage without
    /// synchronizing the execution stream. The caller must keep `destination`
    /// alive until that stream reaches a completion boundary.
    pub fn copy_to_pinned_host_at_async(
        &self,
        source_byte_offset: usize,
        destination: &mut CudaPinnedHostBuffer,
        destination_byte_offset: usize,
        bytes: usize,
        stream_address: u64,
    ) -> Result<(), String> {
        let source_end = source_byte_offset.checked_add(bytes).ok_or_else(|| {
            format!(
                "cuda_session_workspace_async_d2h_source_overflow:{}:{source_byte_offset}:{bytes}",
                self.label
            )
        })?;
        let destination_end = destination_byte_offset.checked_add(bytes).ok_or_else(|| {
            format!(
                "cuda_session_workspace_async_d2h_destination_overflow:{}:{destination_byte_offset}:{bytes}",
                self.label
            )
        })?;
        if bytes == 0
            || stream_address == 0
            || source_end > self.bytes()
            || destination_end > destination.len()
        {
            return Err(format!(
                "cuda_session_workspace_async_d2h_bounds:{}:{source_byte_offset}:{destination_byte_offset}:{bytes}:{}:{}:{stream_address}",
                self.label,
                self.bytes(),
                destination.len(),
            ));
        }
        let source = unsafe {
            self.allocation
                .pointer
                .cast::<u8>()
                .add(source_byte_offset)
                .cast()
        };
        let destination_pointer = unsafe {
            destination
                .as_mut_slice()
                .as_mut_ptr()
                .add(destination_byte_offset)
                .cast()
        };
        unsafe {
            copy_device_to_pinned_host_async(
                destination_pointer,
                source,
                bytes,
                stream_address as usize as *mut c_void,
            )
        }
    }
}

unsafe impl Send for CudaSessionStream {}
unsafe impl Sync for CudaSessionStream {}
unsafe impl Send for CudaSessionEvent {}
unsafe impl Sync for CudaSessionEvent {}

impl CudaSessionEvent {
    pub fn create(label: impl Into<String>) -> Result<Self, String> {
        let label = label.into();
        if label.is_empty() {
            return Err("cuda_session_event_label_empty".into());
        }
        let api = runtime_api()?;
        let mut pointer = std::ptr::null_mut();
        let status =
            unsafe { (api.event_create_with_flags)(&mut pointer, CUDA_EVENT_DISABLE_TIMING) };
        if status != 0 || pointer.is_null() {
            return Err(format!(
                "cuda_session_event_create_failed:{label}:status={status}"
            ));
        }
        Ok(Self {
            pointer,
            api,
            label,
        })
    }

    pub fn record(&self, stream: &CudaSessionStream, reason: &str) -> Result<(), String> {
        if reason.is_empty() {
            return Err("cuda_session_event_record_reason_empty".into());
        }
        let status = unsafe { (self.api.event_record)(self.pointer, stream.pointer) };
        if status != 0 {
            return Err(format!(
                "cuda_session_event_record_failed:{}:{reason}:status={status}",
                self.label
            ));
        }
        Ok(())
    }

    pub fn wait(&self, stream: &CudaSessionStream, reason: &str) -> Result<(), String> {
        if reason.is_empty() {
            return Err("cuda_session_event_wait_reason_empty".into());
        }
        let status = unsafe { (self.api.stream_wait_event)(stream.pointer, self.pointer, 0) };
        if status != 0 {
            return Err(format!(
                "cuda_session_event_wait_failed:{}:{reason}:status={status}",
                self.label
            ));
        }
        Ok(())
    }

    pub fn query_ready(&self, reason: &str) -> Result<bool, String> {
        if reason.is_empty() {
            return Err("cuda_session_event_query_reason_empty".into());
        }
        let status = unsafe { (self.api.event_query)(self.pointer) };
        if status == 0 {
            Ok(true)
        } else if event_query_not_ready(status) {
            Ok(false)
        } else {
            Err(format!(
                "cuda_session_event_query_failed:{}:{reason}:status={status}",
                self.label
            ))
        }
    }

    pub fn synchronize(&self, reason: &str) -> Result<(), String> {
        if reason.is_empty() {
            return Err("cuda_session_event_synchronize_reason_empty".into());
        }
        let status = unsafe { (self.api.event_synchronize)(self.pointer) };
        if status != 0 {
            return Err(format!(
                "cuda_session_event_synchronize_failed:{}:{reason}:status={status}",
                self.label
            ));
        }
        Ok(())
    }
}

impl CudaSessionStream {
    pub fn create(label: impl Into<String>) -> Result<Self, String> {
        Self::create_with_flags(label, CUDA_STREAM_NON_BLOCKING)
    }

    /// Creates a stream that participates in CUDA legacy-default-stream
    /// ordering. This is useful for graph islands embedded in a larger legacy
    /// stream pipeline because it avoids an event round trip at each island.
    pub fn create_legacy_ordered(label: impl Into<String>) -> Result<Self, String> {
        Self::create_with_flags(label, 0)
    }

    fn create_with_flags(label: impl Into<String>, flags: u32) -> Result<Self, String> {
        let label = label.into();
        if label.is_empty() {
            return Err("cuda_session_stream_label_empty".into());
        }
        let api = runtime_api()?;
        let mut pointer = std::ptr::null_mut();
        let status = unsafe { (api.stream_create_with_flags)(&mut pointer, flags) };
        if status != 0 || pointer.is_null() {
            return Err(format!(
                "cuda_session_stream_create_failed:{label}:status={status}"
            ));
        }
        Ok(Self {
            pointer,
            api,
            label,
            owned: true,
        })
    }

    /// Borrows CUDA's process default stream without taking destruction
    /// authority. This is used only when an embedding runtime already orders
    /// the surrounding device work on that stream.
    pub fn borrow_default(label: impl Into<String>) -> Result<Self, String> {
        Self::borrow_address(0, label)
    }

    /// Borrows a stream owned by the embedding runtime without taking destroy
    /// authority. Address zero intentionally represents CUDA's default stream.
    pub fn borrow_address(address: u64, label: impl Into<String>) -> Result<Self, String> {
        let label = label.into();
        if label.is_empty() {
            return Err("cuda_session_stream_label_empty".into());
        }
        Ok(Self {
            pointer: address as usize as *mut c_void,
            api: runtime_api()?,
            label,
            owned: false,
        })
    }

    pub fn pointer(&self) -> *mut c_void {
        self.pointer
    }

    pub fn address(&self) -> u64 {
        self.pointer as usize as u64
    }

    pub fn synchronize(&self, reason: &str) -> Result<(), String> {
        if reason.is_empty() {
            return Err("cuda_session_stream_sync_reason_empty".into());
        }
        if sync_trace_enabled() {
            eprintln!(
                "lokai_cuda_stream_sync label={} reason={reason}",
                self.label
            );
        }
        let spin_budget_us = adaptive_sync_spin_us();
        if spin_budget_us > 0 {
            let started = std::time::Instant::now();
            loop {
                let status = unsafe { (self.api.stream_query)(self.pointer) };
                if status == 0 {
                    if sync_trace_enabled() {
                        eprintln!(
                            "lokai_cuda_stream_sync_complete label={} reason={reason} mode=adaptive_spin elapsed_us={}",
                            self.label,
                            started.elapsed().as_micros()
                        );
                    }
                    return Ok(());
                }
                if !event_query_not_ready(status) {
                    return Err(format!(
                        "cuda_session_stream_query_failed:{}:{reason}:status={status}",
                        self.label
                    ));
                }
                if started.elapsed().as_micros() >= u128::from(spin_budget_us) {
                    break;
                }
                std::hint::spin_loop();
            }
        }
        let status = unsafe { (self.api.stream_synchronize)(self.pointer) };
        if status != 0 {
            return Err(format!(
                "cuda_session_stream_sync_failed:{}:{reason}:status={status}",
                self.label
            ));
        }
        Ok(())
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.cuda_session_stream.v1",
            "owner": "lokai_backend_cuda::cuda_session_stream",
            "label": self.label,
            "stream_mode": if self.owned { "owned_nonblocking" } else { "borrowed_default" },
            "nonblocking": self.owned,
            "destroy_authority": self.owned,
            "process_local_address_present": self.owned && !self.pointer.is_null(),
        })
    }
}

impl Drop for CudaSessionStream {
    fn drop(&mut self) {
        if !self.owned || self.pointer.is_null() {
            return;
        }
        unsafe {
            let _ = (self.api.stream_synchronize)(self.pointer);
            let _ = (self.api.stream_destroy)(self.pointer);
        }
        self.pointer = std::ptr::null_mut();
    }
}

impl Drop for CudaSessionEvent {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.api.event_destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_query_recognizes_legacy_and_current_not_ready_codes() {
        assert!(event_query_not_ready(34));
        assert!(event_query_not_ready(600));
        assert!(!event_query_not_ready(0));
        assert!(!event_query_not_ready(999));
    }

    #[test]
    fn workspace_growth_bounds_are_checked_before_copy() {
        assert!(validate_workspace_growth(1024, 768, 2048).is_ok());
        assert!(validate_workspace_growth(1024, 0, 2048).is_ok());
        assert!(validate_workspace_growth(1024, 1025, 2048).is_err());
        assert!(validate_workspace_growth(1024, 768, 1024).is_err());
        assert!(validate_workspace_growth(1024, 768, 512).is_err());
    }

    #[test]
    #[ignore = "requires exclusive CUDA ownership"]
    fn workspace_growth_preserves_real_device_prefixes() {
        let stream = CudaSessionStream::create("workspace_growth_test").unwrap();
        let first = (0..1_048_583u32).map(|i| i.wrapping_mul(0x9e3779b9).rotate_left(i % 31))
            .collect::<Vec<_>>();
        let second = (0..131_071u32).map(|i| !i.wrapping_mul(0x7f4a7c15)).collect::<Vec<_>>();
        let a = CudaSessionWorkspace::allocate(first.len() * 4, "growth_source_a").unwrap();
        let b = CudaSessionWorkspace::allocate(second.len() * 4, "growth_source_b").unwrap();
        a.copy_from_host(&first).unwrap();
        b.copy_from_host(&second).unwrap();
        let output = grow_workspaces_preserving_prefix(&stream, &[
            CudaWorkspaceGrowth { source: &a, valid_bytes: a.bytes(), new_bytes: a.bytes() * 2,
                label: "growth_target_a".into() },
            CudaWorkspaceGrowth { source: &b, valid_bytes: b.bytes(), new_bytes: b.bytes() * 2,
                label: "growth_target_b".into() },
        ]).unwrap();
        for (source, target, expected) in [(&a, &output[0], &first), (&b, &output[1], &second)] {
            let mut actual = vec![0u32; expected.len()];
            target.copy_to_host(&mut actual).unwrap();
            assert_eq!(&actual, expected);
            source.copy_to_host(&mut actual).unwrap();
            assert_eq!(&actual, expected);
        }
        assert!(grow_workspaces_preserving_prefix(&stream, &[
            CudaWorkspaceGrowth { source: &a, valid_bytes: a.bytes() + 1, new_bytes: a.bytes() * 2,
                label: "invalid_growth".into() },
        ]).is_err());
    }
}
