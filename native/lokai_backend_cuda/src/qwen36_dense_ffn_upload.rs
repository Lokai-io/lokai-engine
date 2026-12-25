//! Request-scoped, exact pinned-source FFN upload lifecycle for Qwen dense CUDA.
//!
//! Policy and model semantics remain above this boundary. This owner keeps the
//! source leases, nonblocking upload stream, device slot, readiness events,
//! compute dependency, retirement, and teardown in one backend lifecycle.

use crate::qwen35_block_tail_runtime::{allocate, open_first, symbol, DeviceAllocation};
use crate::{CudaBoundedUploadWindow, CudaRollingLeaseTable};
use libc::{c_int, c_uint, c_void};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

const SLOT_INDEX: usize = 0;
const COORDINATOR_OPEN: u32 = 0;
const COORDINATOR_CLOSING: u32 = 1;
const COORDINATOR_POISONED: u32 = 2;
const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;

static RETIRE_EVENT_COUNTER: AtomicU64 = AtomicU64::new(1);

type CudaStream = *mut c_void;
type CudaEvent = *mut c_void;
type CudaMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, CudaStream) -> c_int;
type CudaHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;
type CudaHostGetDevicePointer =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int;
type CudaFreeHost = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaHostRegister = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int;
type CudaHostUnregister = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaStreamCreateWithFlags = unsafe extern "C" fn(*mut CudaStream, c_uint) -> c_int;
type CudaStreamDestroy = unsafe extern "C" fn(CudaStream) -> c_int;
type CudaStreamSynchronize = unsafe extern "C" fn(CudaStream) -> c_int;
type CudaStreamWaitEvent = unsafe extern "C" fn(CudaStream, CudaEvent, c_uint) -> c_int;
type CudaEventCreate = unsafe extern "C" fn(*mut CudaEvent) -> c_int;
type CudaEventDestroy = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventRecord = unsafe extern "C" fn(CudaEvent, CudaStream) -> c_int;
type CudaEventQuery = unsafe extern "C" fn(CudaEvent) -> c_int;
type CudaEventElapsedTime = unsafe extern "C" fn(*mut f32, CudaEvent, CudaEvent) -> c_int;

#[derive(Clone, Copy)]
struct RuntimeApi {
    _handle: usize,
    memcpy_async: CudaMemcpyAsync,
    host_alloc: CudaHostAlloc,
    host_get_device_pointer: CudaHostGetDevicePointer,
    free_host: CudaFreeHost,
    host_register: CudaHostRegister,
    host_unregister: CudaHostUnregister,
    stream_create_with_flags: CudaStreamCreateWithFlags,
    stream_destroy: CudaStreamDestroy,
    stream_synchronize: CudaStreamSynchronize,
    stream_wait_event: CudaStreamWaitEvent,
    event_create: CudaEventCreate,
    event_destroy: CudaEventDestroy,
    event_record: CudaEventRecord,
    event_query: CudaEventQuery,
    event_elapsed_time: CudaEventElapsedTime,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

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
            host_alloc: symbol(handle, "cudaHostAlloc")?,
            host_get_device_pointer: symbol(handle, "cudaHostGetDevicePointer")?,
            free_host: symbol(handle, "cudaFreeHost")?,
            host_register: symbol(handle, "cudaHostRegister")?,
            host_unregister: symbol(handle, "cudaHostUnregister")?,
            stream_create_with_flags: symbol(handle, "cudaStreamCreateWithFlags")?,
            stream_destroy: symbol(handle, "cudaStreamDestroy")?,
            stream_synchronize: symbol(handle, "cudaStreamSynchronize")?,
            stream_wait_event: symbol(handle, "cudaStreamWaitEvent")?,
            event_create: symbol(handle, "cudaEventCreate")?,
            event_destroy: symbol(handle, "cudaEventDestroy")?,
            event_record: symbol(handle, "cudaEventRecord")?,
            event_query: symbol(handle, "cudaEventQuery")?,
            event_elapsed_time: symbol(handle, "cudaEventElapsedTime")?,
        })
    }
}

struct OwnedStream {
    pointer: CudaStream,
    destroy: CudaStreamDestroy,
}

unsafe impl Send for OwnedStream {}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                let _ = (self.destroy)(self.pointer);
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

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

fn create_stream(api: RuntimeApi, label: &str) -> Result<OwnedStream, String> {
    let mut pointer = std::ptr::null_mut();
    let status = unsafe { (api.stream_create_with_flags)(&mut pointer, 1) };
    if status != 0 || pointer.is_null() {
        return Err(format!(
            "qwen36_dense_ffn_upload_stream_create_failed:{label}:status={status}"
        ));
    }
    Ok(OwnedStream {
        pointer,
        destroy: api.stream_destroy,
    })
}

fn create_event(api: RuntimeApi, label: &str) -> Result<OwnedEvent, String> {
    let mut pointer = std::ptr::null_mut();
    let status = unsafe { (api.event_create)(&mut pointer) };
    if status != 0 || pointer.is_null() {
        return Err(format!(
            "qwen36_dense_ffn_upload_event_create_failed:{label}:status={status}"
        ));
    }
    Ok(OwnedEvent {
        pointer,
        destroy: api.event_destroy,
    })
}

enum HostMemoryRelease {
    Cuda(CudaFreeHost),
    Mapped { unregister: Option<CudaHostUnregister> },
    Extents { capacity: usize, starts: Vec<usize>, unregister: CudaHostUnregister },
}

// A CUDA kernel can index adjoining mapped host aliases as one array, but
// each cudaMemcpyAsync must stay inside one cudaHostRegister allocation.
fn for_each_registered_span(
    starts: &[usize], capacity: usize, offset: usize, length: usize,
    mut copy: impl FnMut(usize, usize) -> Result<(), String>,
) -> Result<(), String> {
    let end = offset.checked_add(length).filter(|&n| n <= capacity)
        .ok_or_else(|| "cuda_host_copy_range_out_of_bounds".to_string())?;
    let mut pos = offset;
    for &boundary in &starts[starts.partition_point(|&n| n <= offset)..] {
        if boundary >= end { break; }
        copy(pos, boundary - pos)?;
        pos = boundary;
    }
    if pos < end { copy(pos, end - pos)?; }
    Ok(())
}

fn host_extent_aligned(bytes: usize) -> bool {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    page > 0 && bytes > 0 && bytes % page as usize == 0
}

fn prefault_host_pages(mapped: &mut [u8], workers: usize) -> Result<(), String> {
    let bytes = mapped.len();
    let available = std::thread::available_parallelism().map_or(1, |count| count.get());
    let ranges = prefault_ranges(bytes, workers.min(available));
    let base = mapped.as_mut_ptr() as usize;
    std::thread::scope(|scope| -> Result<(), String> {
        let mut tasks = Vec::with_capacity(ranges.len());
        for (offset, length) in ranges {
            tasks.push(std::thread::Builder::new().name("lokai-prefault".into())
                .spawn_scoped(scope, move || unsafe {
                    std::ptr::write_bytes((base + offset) as *mut u8, 0, length);
                }).map_err(|error| format!("cuda_registered_host_prefault_spawn:{error}"))?);
        }
        for task in tasks {
            task.join().map_err(|_| "cuda_registered_host_prefault_panicked".to_string())?;
        }
        Ok(())
    })
}

/// Move-only CUDA-pinned storage. The host address stays stable for its lifetime.

pub struct CudaPinnedHostBuffer {
    pointer: *mut c_void,
    device_pointer: Option<*mut c_void>,
    bytes: usize,
    release: HostMemoryRelease,
}

unsafe impl Send for CudaPinnedHostBuffer {}

fn parse_prefault_workers(value: Option<&str>) -> Result<usize, String> {
    value.map_or(Ok(0), |text| text.trim().parse::<usize>()
        .map_err(|_| format!("invalid_cuda_mapped_host_prefault_workers:{text}")))
}

fn prefault_ranges(bytes: usize, workers: usize) -> Vec<(usize, usize)> {
    if bytes == 0 || workers == 0 { return Vec::new(); }
    let chunk = bytes.div_ceil(workers);
    (0..bytes).step_by(chunk).map(|offset| (offset, chunk.min(bytes - offset))).collect()
}

fn parse_mapped_hugepage_hint(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0" | "false" | "off") => Ok(false),
        Some("1" | "true" | "on") => Ok(true),
        Some(text) => Err(format!("invalid_cuda_mapped_host_hugepage_hint:{text}")),
    }
}

fn mapped_prefault_workers() -> Result<usize, String> {
    static WORKERS: OnceLock<Result<usize, String>> = OnceLock::new();
    WORKERS.get_or_init(|| parse_prefault_workers(
        std::env::var("LOKAI_ENGINE_CUDA_MAPPED_HOST_PREFAULT_WORKERS").ok().as_deref()
    )).clone()
}

fn mapped_hugepage_hint() -> Result<bool, String> {
    static HINT: OnceLock<Result<bool, String>> = OnceLock::new();
    HINT.get_or_init(|| parse_mapped_hugepage_hint(
        std::env::var("LOKAI_ENGINE_CUDA_MAPPED_HOST_HUGEPAGE_HINT").ok().as_deref()
    )).clone()
}

fn trace_pinned_allocation(bytes: usize) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if *ENABLED.get_or_init(|| matches!(
        std::env::var("LOKAI_CUDA_PINNED_ALLOCATION_TRACE").as_deref(), Ok("1" | "true" | "on")
    )) && bytes >= 1 << 20 {
        eprintln!("lokai_pinned_allocation:bytes={bytes}\n{}", std::backtrace::Backtrace::force_capture());
    }
}

impl CudaPinnedHostBuffer {
    pub fn allocate(bytes: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Err("qwen36_dense_ffn_upload_zero_pinned_allocation".to_string());
        }
        trace_pinned_allocation(bytes);
        let api = runtime_api()?;
        let mut pointer = std::ptr::null_mut();
        let status = unsafe { (api.host_alloc)(&mut pointer, bytes, 0) };
        if status != 0 || pointer.is_null() {
            return Err(format!(
                "qwen36_dense_ffn_upload_host_alloc_failed:status={status}:bytes={bytes}"
            ));
        }
        Ok(Self {
            pointer,
            device_pointer: None,
            bytes,
            release: HostMemoryRelease::Cuda(api.free_host),
        })
    }

    /// Allocate host memory that is directly addressable by CUDA kernels.
    ///
    /// Used by bounded source/KV staging and control-plane doorbells. Device
    /// writes must publish completion with a system fence before the host
    /// observes them through the volatile accessors below.
    pub fn allocate_mapped(bytes: usize) -> Result<Self, String> {
        const CUDA_HOST_ALLOC_MAPPED: c_uint = 0x02;
        if bytes == 0 {
            return Err("qwen36_dense_ffn_upload_zero_mapped_allocation".to_string());
        }
        let workers = mapped_prefault_workers()?;
        let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if workers > 0 && page_bytes > 0 && bytes >= page_bytes as usize {
            return Self::allocate_registered_mapped(bytes, workers);
        }
        let api = runtime_api()?;
        let mut pointer = std::ptr::null_mut();
        let status = unsafe { (api.host_alloc)(&mut pointer, bytes, CUDA_HOST_ALLOC_MAPPED) };
        if status != 0 || pointer.is_null() {
            return Err(format!(
                "qwen36_dense_ffn_upload_mapped_host_alloc_failed:status={status}:bytes={bytes}"
            ));
        }
        let mut device_pointer = std::ptr::null_mut();
        let map_status = unsafe { (api.host_get_device_pointer)(&mut device_pointer, pointer, 0) };
        if map_status != 0 || device_pointer.is_null() {
            unsafe {
                let _ = (api.free_host)(pointer);
            }
            return Err(format!(
                "qwen36_dense_ffn_upload_host_get_device_pointer_failed:status={map_status}"
            ));
        }
        Ok(Self {
            pointer,
            device_pointer: Some(device_pointer),
            bytes,
            release: HostMemoryRelease::Cuda(api.free_host),
        })
    }

    fn allocate_registered_mapped(bytes: usize, workers: usize) -> Result<Self, String> {
        Self::allocate_registered_mapped_with_hint(bytes, workers, mapped_hugepage_hint()?)
    }

    /// First-touch owned payload pages with their final contents before pinning.
    /// The initializer must finish all CPU writes before returning; no device
    /// address is published until initialization and registration both succeed.
    pub fn allocate_mapped_initialized(
        bytes: usize, initialize: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        let workers = mapped_prefault_workers()?;
        let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if workers > 0 && page_bytes > 0 && bytes >= page_bytes as usize {
            return Self::allocate_registered_mapped_initialized_with_hint(
                bytes, mapped_hugepage_hint()?, initialize,
            );
        }
        let mut owner = Self::allocate_mapped(bytes)?;
        initialize(owner.as_mut_slice())?;
        Ok(owner)
    }

    fn allocate_registered_mapped_with_hint(
        bytes: usize, workers: usize, hugepage_hint: bool,
    ) -> Result<Self, String> {
        if bytes == 0 || workers == 0 {
            return Err("cuda_registered_host_empty_allocation".into());
        }
        Self::allocate_registered_mapped_initialized_with_hint(bytes, hugepage_hint,
            |mapped| prefault_host_pages(mapped, workers))
    }

    fn allocate_registered_mapped_initialized_with_hint(
        bytes: usize, hugepage_hint: bool,
        initialize: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        if bytes == 0 { return Err("cuda_registered_host_empty_allocation".into()); }
        let api = runtime_api()?;
        let pointer = unsafe { libc::mmap(std::ptr::null_mut(), bytes,
            libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        if pointer == libc::MAP_FAILED {
            return Err(format!("cuda_registered_host_mmap_failed:{}", std::io::Error::last_os_error()));
        }
        let mut owner = Self { pointer, device_pointer: None, bytes,
            release: HostMemoryRelease::Mapped { unregister: None } };
        if hugepage_hint {
            // Advice precedes first touch and CUDA registration. The OS may keep
            // base pages; neither page size nor a successful speedup is assumed.
            let status = unsafe { libc::madvise(pointer, bytes, libc::MADV_HUGEPAGE) };
            if status != 0 {
                eprintln!("cuda_mapped_host_hugepage_hint_unavailable:{}", std::io::Error::last_os_error());
            }
        }
        // Anonymous pages are zero-initialized by the OS. The callback can
        // repack directly into them instead of paying a separate memset pass.
        // Its workers inherit the caller's NUMA policy and finish before pinning.
        initialize(owner.as_mut_slice())?;
        let status = unsafe { (api.host_register)(pointer, bytes, 0x02) };
        if status != 0 { return Err(format!("cuda_registered_host_register_failed:{status}:bytes={bytes}")); }
        owner.release = HostMemoryRelease::Mapped { unregister: Some(api.host_unregister) };
        let mut device_pointer = std::ptr::null_mut();
        let status = unsafe { (api.host_get_device_pointer)(&mut device_pointer, pointer, 0) };
        if status != 0 || device_pointer.is_null() {
            return Err(format!("cuda_registered_host_device_pointer_failed:{status}"));
        }
        owner.device_pointer = Some(device_pointer);
        Ok(owner)
    }

    /// Reserve a stable address range and pin only the active, page-aligned prefix.
    /// A noncontiguous device alias cannot serve a flat KV kernel.
    pub fn allocate_extensible_mapped(bytes: usize, capacity: usize) -> Result<Self, String> {
        if bytes == 0 || bytes > capacity || capacity > isize::MAX as usize {
            return Err("cuda_host_extent_size_invalid".into());
        }
        if bytes == capacity || !host_extent_aligned(bytes) {
            return Self::allocate_mapped(bytes);
        }
        let api = runtime_api()?;
        let pointer = unsafe { libc::mmap(std::ptr::null_mut(), capacity, libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        if pointer == libc::MAP_FAILED {
            return Self::allocate_mapped(bytes);
        }
        let mut owner = Self {
            pointer, device_pointer: None, bytes: 0,
            release: HostMemoryRelease::Extents {
                capacity, starts: Vec::new(), unregister: api.host_unregister,
            },
        };
        if owner.pin_extension(bytes, api)? {
            owner.bytes = bytes;
            Ok(owner)
        } else {
            drop(owner);
            Self::allocate_mapped(bytes)
        }
    }

    fn can_extend(&self, bytes: usize) -> bool {
        matches!(&self.release, HostMemoryRelease::Extents { capacity, .. }
            if bytes > self.bytes && bytes <= *capacity && host_extent_aligned(bytes))
    }

    fn pin_extension(&mut self, end: usize, api: RuntimeApi) -> Result<bool, String> {
        if !self.can_extend(end) { return Ok(false); }
        let start = self.bytes;
        if let HostMemoryRelease::Extents { starts, .. } = &mut self.release {
            if starts.last().is_some_and(|&offset| offset >= start) {
                return Err("cuda_host_extent_registration_pending".into());
            }
            starts.try_reserve(1).map_err(|_| "cuda_host_extent_metadata_failed")?;
        }
        let length = end - start;
        let pointer = unsafe { self.pointer.cast::<u8>().add(start).cast::<c_void>() };
        let region = unsafe { std::slice::from_raw_parts_mut(pointer.cast::<u8>(), length) };
        let workers = mapped_prefault_workers()?;
        if workers > 0 { prefault_host_pages(region, workers)?; }
        let status = unsafe { (api.host_register)(pointer, length, 0x02) };
        if status != 0 {
            unsafe { libc::madvise(pointer, length, libc::MADV_DONTNEED); }
            return Ok(false);
        }
        if let HostMemoryRelease::Extents { starts, .. } = &mut self.release {
            starts.push(start);
        }
        let mut address = std::ptr::null_mut();
        let status = unsafe { (api.host_get_device_pointer)(&mut address, pointer, 0) };
        if status != 0 || address.is_null() ||
            self.device_pointer.is_some_and(|base| (base as usize).checked_add(start) != Some(address as usize)) {
            self.rollback_extension(end)?;
            return Ok(false);
        }
        if start == 0 { self.device_pointer = Some(address); }
        Ok(true)
    }

    fn rollback_extension(&mut self, end: usize) -> Result<(), String> {
        let HostMemoryRelease::Extents { starts, unregister, .. } = &mut self.release
            else { return Err("cuda_host_extent_without_reservation".into()); };
        if starts.last() != Some(&self.bytes) { return Err("cuda_host_extent_not_pending".into()); }
        let pointer = unsafe { self.pointer.cast::<u8>().add(self.bytes).cast::<c_void>() };
        let status = unsafe { unregister(pointer) };
        if status != 0 {
            return Err(format!("cuda_host_extent_unregister_failed:{status}"));
        }
        starts.pop();
        unsafe { libc::madvise(pointer, end - self.bytes, libc::MADV_DONTNEED); }
        Ok(())
    }

    /// Called after retiring consumers of the old window. Publish both lengths
    /// together; a device without adjoining aliases can use copy-and-swap.
    pub fn try_extend_mapped_pair(&mut self, other: &mut Self, bytes: usize) -> Result<bool, String> {
        if self.bytes != other.bytes || !self.can_extend(bytes) || !other.can_extend(bytes) {
            return Ok(false);
        }
        self.extend_pair_with_api(other, bytes, runtime_api()?)
    }

    fn extend_pair_with_api(&mut self, other: &mut Self, bytes: usize, api: RuntimeApi) -> Result<bool, String> {
        if !self.pin_extension(bytes, api)? { return Ok(false); }
        match other.pin_extension(bytes, api) {
            Ok(true) => {
                self.bytes = bytes;
                other.bytes = bytes;
                Ok(true)
            }
            result => {
                self.rollback_extension(bytes)?;
                result
            }
        }
    }

    /// Allocate mapped write-combined memory for CPU-produced, GPU-consumed payloads.
    pub fn allocate_mapped_write_combined(bytes: usize) -> Result<Self, String> {
        const CUDA_HOST_ALLOC_MAPPED: c_uint = 0x02;
        const CUDA_HOST_ALLOC_WRITE_COMBINED: c_uint = 0x04;
        if bytes == 0 {
            return Err("qwen36_dense_ffn_upload_zero_mapped_wc_allocation".to_string());
        }
        let api = runtime_api()?;
        let mut pointer = std::ptr::null_mut();
        let status = unsafe {
            (api.host_alloc)(
                &mut pointer,
                bytes,
                CUDA_HOST_ALLOC_MAPPED | CUDA_HOST_ALLOC_WRITE_COMBINED,
            )
        };
        if status != 0 || pointer.is_null() {
            return Err(format!(
                "qwen36_dense_ffn_upload_mapped_wc_host_alloc_failed:status={status}:bytes={bytes}"
            ));
        }
        let mut device_pointer = std::ptr::null_mut();
        let map_status = unsafe { (api.host_get_device_pointer)(&mut device_pointer, pointer, 0) };
        if map_status != 0 || device_pointer.is_null() {
            unsafe {
                let _ = (api.free_host)(pointer);
            }
            return Err(format!(
                "qwen36_dense_ffn_upload_mapped_wc_get_device_pointer_failed:status={map_status}"
            ));
        }
        Ok(Self {
            pointer,
            device_pointer: Some(device_pointer),
            bytes,
            release: HostMemoryRelease::Cuda(api.free_host),
        })
    }

    pub fn mapped_device_address(&self) -> Option<u64> {
        self.device_pointer.map(|pointer| pointer as usize as u64)
    }

    /// The destination must cover the same offsets, and both allocations must
    /// remain live until the caller's stream has passed the last copy.
    pub(crate) unsafe fn enqueue_device_range(
        &self, destination: *mut c_void, offset: usize, length: usize,
        stream: *mut c_void, label: &str,
    ) -> Result<(), String> {
        if destination.is_null() { return Err(format!("cuda_host_copy_null:{label}")); }
        let starts = match &self.release {
            HostMemoryRelease::Extents { starts, .. } => starts.as_slice(),
            _ => &[],
        };
        for_each_registered_span(starts, self.bytes, offset, length, |pos, bytes| unsafe {
            crate::qwen35_block_tail_runtime::copy_host_to_device_async(
                destination.cast::<u8>().add(pos).cast(),
                self.pointer.cast::<u8>().add(pos).cast(), bytes, stream, label,
            )
        })
    }

    pub fn host_address(&self) -> u64 {
        self.pointer as usize as u64
    }

    pub fn write_u64_volatile(&mut self, index: usize, value: u64) -> Result<(), String> {
        let byte_offset = index
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| "qwen36_dense_ffn_upload_mapped_write_overflow".to_string())?;
        if byte_offset.saturating_add(std::mem::size_of::<u64>()) > self.bytes {
            return Err("qwen36_dense_ffn_upload_mapped_write_out_of_range".to_string());
        }
        unsafe {
            std::ptr::write_volatile(self.pointer.cast::<u64>().add(index), value);
        }
        Ok(())
    }

    pub fn read_u64_volatile(&self, index: usize) -> Result<u64, String> {
        let byte_offset = index
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| "qwen36_dense_ffn_upload_mapped_read_overflow".to_string())?;
        if byte_offset.saturating_add(std::mem::size_of::<u64>()) > self.bytes {
            return Err("qwen36_dense_ffn_upload_mapped_read_out_of_range".to_string());
        }
        Ok(unsafe { std::ptr::read_volatile(self.pointer.cast::<u64>().add(index)) })
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.pointer.cast(), self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.pointer.cast(), self.bytes) }
    }
}

impl CudaPinnedSourcePayload for CudaPinnedHostBuffer {
    fn cuda_pinned_bytes(&self) -> &[u8] {
        self.as_slice()
    }

    fn is_cuda_pinned(&self) -> bool {
        true
    }
}

impl Drop for CudaPinnedHostBuffer {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe {
                match &self.release {
                    HostMemoryRelease::Cuda(free) => { let _ = free(self.pointer); }
                    HostMemoryRelease::Extents { capacity, starts, unregister } => {
                        let mut retired = true;
                        for &offset in starts.iter().rev() {
                            let status = unregister(self.pointer.cast::<u8>().add(offset).cast());
                            if status != 0 {
                                retired = false;
                                eprintln!("cuda_host_extent_retire_failed:{status}:offset={offset}");
                            }
                        }
                        if retired { let _ = libc::munmap(self.pointer, *capacity); }
                    }
                    HostMemoryRelease::Mapped { unregister } => {
                        let status = unregister.map_or(0, |unregister| unregister(self.pointer));
                        if status == 0 {
                            let _ = libc::munmap(self.pointer, self.bytes);
                        } else {
                            // Keep the mapping alive if CUDA cannot retire its
                            // registration; unmapping it would invalidate DMA.
                            eprintln!("cuda_registered_host_retire_failed:{status}:bytes={}", self.bytes);
                        }
                    }
                }
            }
            self.pointer = std::ptr::null_mut();
        }
    }
}

/// A source payload whose address remains CUDA-pinned until this value drops.
pub trait CudaPinnedSourcePayload: Send {
    fn cuda_pinned_bytes(&self) -> &[u8];
    fn is_cuda_pinned(&self) -> bool;
}

pub struct CudaDenseFfnUploadPointers {
    pub block: usize,
    pub gate: *mut c_void,
    pub up: *mut c_void,
    pub down: *mut c_void,
    pub bytes: usize,
    pub ready_event_identity: u64,
    pub consume_meta: Value,
}

struct PendingUpload<S> {
    block: usize,
    token_ordinal: u64,
    lane_index: u64,
    lane_generation: u64,
    gate: S,
    up: S,
    down: S,
    enqueue_wall_us: u64,
    enqueued_at: Instant,
    consumed_at: Option<Instant>,
    ready_at_consume: bool,
    wait_enqueue_us: u64,
    producer_wait_us: u64,
}

struct UploadLane<S> {
    api: RuntimeApi,
    upload_stream: OwnedStream,
    device_slot: DeviceAllocation,
    upload_started_event: OwnedEvent,
    upload_ready_event: OwnedEvent,
    slot_bytes: usize,
    window: CudaBoundedUploadWindow,
    pending: Option<PendingUpload<S>>,
    uploads_started: u64,
    uploads_consumed: u64,
    uploads_retired: u64,
    upload_bytes: u64,
    upload_enqueue_us_total: u64,
    producer_wait_count: u64,
    producer_wait_us_total: u64,
    upload_device_us_total: u64,
    wait_enqueue_us_total: u64,
    ready_at_consume_count: u64,
    estimated_overlap_us_total: u64,
    errors: u64,
    poisoned: bool,
}

unsafe impl<S: Send> Send for UploadLane<S> {}

impl<S> Drop for UploadLane<S> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.stream_synchronize)(self.upload_stream.pointer);
        }
    }
}

/// One request's complete pinned-source to CUDA-device FFN transfer owner.
pub struct CudaDenseFfnUploadCoordinator<S> {
    lane: Mutex<UploadLane<S>>,
    slot_available: Condvar,
    state: AtomicU32,
}

impl<S> CudaDenseFfnUploadCoordinator<S>
where
    S: CudaPinnedSourcePayload,
{
    pub fn new(slot_bytes: usize, planned_workspace_bytes: u64) -> Result<Arc<Self>, String> {
        if slot_bytes == 0 || slot_bytes as u64 > planned_workspace_bytes {
            return Err(format!(
                "qwen36_dense_ffn_upload_slot_exceeds_plan:{slot_bytes}>{planned_workspace_bytes}"
            ));
        }
        let api = runtime_api()?;
        let upload_stream = create_stream(api, "qwen36_dense_ffn_upload")?;
        let device_slot = allocate(slot_bytes, "qwen36_dense_ffn_upload.slot0")?;
        let upload_started_event = create_event(api, "qwen36_dense_ffn_upload.started")?;
        let upload_ready_event = create_event(api, "qwen36_dense_ffn_upload.ready")?;
        let window = CudaBoundedUploadWindow::new(1, slot_bytes as u64)
            .map_err(|error| format!("qwen36_dense_ffn_upload_window_create:{error}"))?;
        Ok(Arc::new(Self {
            lane: Mutex::new(UploadLane {
                api,
                upload_stream,
                device_slot,
                upload_started_event,
                upload_ready_event,
                slot_bytes,
                window,
                pending: None,
                uploads_started: 0,
                uploads_consumed: 0,
                uploads_retired: 0,
                upload_bytes: 0,
                upload_enqueue_us_total: 0,
                producer_wait_count: 0,
                producer_wait_us_total: 0,
                upload_device_us_total: 0,
                wait_enqueue_us_total: 0,
                ready_at_consume_count: 0,
                estimated_overlap_us_total: 0,
                errors: 0,
                poisoned: false,
            }),
            slot_available: Condvar::new(),
            state: AtomicU32::new(COORDINATOR_OPEN),
        }))
    }

    fn state_name(state: u32) -> &'static str {
        match state {
            COORDINATOR_OPEN => "open",
            COORDINATOR_CLOSING => "closing",
            COORDINATOR_POISONED => "poisoned",
            _ => "invalid",
        }
    }

    fn require_open(&self, operation: &str) -> Result<(), String> {
        let state = self.state.load(Ordering::Acquire);
        if state == COORDINATOR_OPEN {
            Ok(())
        } else {
            Err(format!(
                "qwen36_dense_ffn_upload_coordinator_not_open:{operation}:{}",
                Self::state_name(state)
            ))
        }
    }

    fn poison(&self) {
        self.state.store(COORDINATOR_POISONED, Ordering::Release);
        self.slot_available.notify_all();
    }

    pub fn close(&self) {
        let _ = self.state.compare_exchange(
            COORDINATOR_OPEN,
            COORDINATOR_CLOSING,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        self.slot_available.notify_all();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn producer_enqueue(
        &self,
        rolling_leases: &Arc<Mutex<CudaRollingLeaseTable>>,
        block: usize,
        token_ordinal: u64,
        lane_index: usize,
        lane_generation: u64,
        gate: S,
        up: S,
        down: S,
    ) -> Result<Value, String> {
        self.require_open("producer_enqueue")?;
        let wait_started = Instant::now();
        let mut lane = self
            .lane
            .lock()
            .map_err(|_| "qwen36_dense_ffn_upload_producer_lock_failed".to_string())?;
        while lane.pending_block().is_some() {
            self.require_open("producer_wait")?;
            lane = self
                .slot_available
                .wait(lane)
                .map_err(|_| "qwen36_dense_ffn_upload_producer_wait_failed".to_string())?;
        }
        self.require_open("producer_admit")?;
        let producer_wait_us = wait_started.elapsed().as_micros() as u64;
        if let Err(error) = rolling_leases
            .lock()
            .map_err(|_| "qwen36_dense_ffn_upload_producer_lease_lock_failed".to_string())?
            .begin_device_upload(block)
        {
            let error = format!("qwen36_dense_ffn_upload_producer_begin_failed:b{block}:{error}");
            if let Ok(mut leases) = rolling_leases.lock() {
                let _ = leases.mark_failed(block, error.clone());
            }
            self.poison();
            return Err(error);
        }
        let result = lane.enqueue(
            block,
            token_ordinal,
            lane_index as u64,
            lane_generation,
            producer_wait_us,
            gate,
            up,
            down,
        );
        if let Err(error) = &result {
            if let Ok(mut leases) = rolling_leases.lock() {
                let _ = leases.mark_failed(block, error.clone());
            }
            self.poison();
        }
        result
    }

    pub fn acquire(&self, block: usize) -> Result<Option<CudaDenseFfnUploadPointers>, String> {
        self.require_open("acquire")?;
        let mut lane = self
            .lane
            .lock()
            .map_err(|_| "qwen36_dense_ffn_upload_lane_lock_failed".to_string())?;
        if lane.pending_block() != Some(block) {
            return Ok(None);
        }
        lane.acquire(block).map(Some)
    }

    pub fn pending_block(&self) -> Result<Option<usize>, String> {
        self.lane
            .lock()
            .map_err(|_| "qwen36_dense_ffn_upload_lane_lock_failed".to_string())
            .map(|lane| lane.pending_block())
    }

    pub fn retire_after_backend_release(&self, block: usize) -> Result<Value, String> {
        self.require_open("retire_after_backend_release")?;
        let result = self
            .lane
            .lock()
            .map_err(|_| "qwen36_dense_ffn_upload_lane_lock_failed".to_string())?
            .retire(block);
        if result.is_ok() {
            self.slot_available.notify_one();
        } else {
            self.poison();
        }
        result
    }

    pub fn snapshot_json(&self) -> Value {
        match self.lane.lock() {
            Ok(lane) => {
                let mut snapshot = lane.snapshot_json();
                if let Some(object) = snapshot.as_object_mut() {
                    object.insert(
                        "coordinator_state".to_string(),
                        json!(Self::state_name(self.state.load(Ordering::Acquire))),
                    );
                }
                snapshot
            }
            Err(_) => json!({
                "schema_version": "lokai.qwen3_6_dense_same_block_ffn_preupload.v1",
                "active": false,
                "error": "upload_lane_lock_failed",
            }),
        }
    }

    pub fn finish_request(&self) -> Result<Value, String> {
        let result = self
            .lane
            .lock()
            .map_err(|_| "qwen36_dense_ffn_upload_lane_lock_failed".to_string())?
            .finish_request();
        if result.is_ok() {
            self.close();
        } else {
            self.poison();
        }
        result
    }
}

impl<S> UploadLane<S>
where
    S: CudaPinnedSourcePayload,
{
    #[allow(clippy::too_many_arguments)]
    fn enqueue(
        &mut self,
        block: usize,
        token_ordinal: u64,
        lane_index: u64,
        lane_generation: u64,
        producer_wait_us: u64,
        gate: S,
        up: S,
        down: S,
    ) -> Result<Value, String> {
        let result = self.enqueue_inner(
            block,
            token_ordinal,
            lane_index,
            lane_generation,
            producer_wait_us,
            gate,
            up,
            down,
        );
        if result.is_err() {
            self.errors = self.errors.saturating_add(1);
            self.poisoned = true;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_inner(
        &mut self,
        block: usize,
        token_ordinal: u64,
        lane_index: u64,
        lane_generation: u64,
        producer_wait_us: u64,
        gate: S,
        up: S,
        down: S,
    ) -> Result<Value, String> {
        if self.poisoned || self.pending.is_some() {
            return Err(format!("qwen36_dense_ffn_upload_lane_unavailable:b{block}"));
        }
        if !gate.is_cuda_pinned() || !up.is_cuda_pinned() || !down.is_cuda_pinned() {
            return Err(format!(
                "qwen36_dense_ffn_upload_requires_pinned_source:b{block}"
            ));
        }
        let gate_bytes = gate.cuda_pinned_bytes().len();
        let up_bytes = up.cuda_pinned_bytes().len();
        let down_bytes = down.cuda_pinned_bytes().len();
        let total_bytes = gate_bytes
            .checked_add(up_bytes)
            .and_then(|value| value.checked_add(down_bytes))
            .ok_or_else(|| format!("qwen36_dense_ffn_upload_bytes_overflow:b{block}"))?;
        if total_bytes != self.slot_bytes {
            return Err(format!(
                "qwen36_dense_ffn_upload_size_mismatch:b{block}:{total_bytes}!={}",
                self.slot_bytes
            ));
        }
        self.window
            .begin_upload(SLOT_INDEX, block, total_bytes as u64)
            .map_err(|error| format!("qwen36_dense_ffn_upload_window_begin:b{block}:{error}"))?;

        let enqueue_started = Instant::now();
        let start_status = unsafe {
            (self.api.event_record)(
                self.upload_started_event.pointer,
                self.upload_stream.pointer,
            )
        };
        if start_status != 0 {
            return Err(format!(
                "qwen36_dense_ffn_upload_start_event_failed:b{block}:status={start_status}"
            ));
        }
        let offsets = [0usize, gate_bytes, gate_bytes.saturating_add(up_bytes)];
        for (role, payload, offset) in [
            ("gate", &gate, offsets[0]),
            ("up", &up, offsets[1]),
            ("down", &down, offsets[2]),
        ] {
            let source = payload.cuda_pinned_bytes();
            let destination = unsafe { self.device_slot.pointer.cast::<u8>().add(offset) };
            let status = unsafe {
                (self.api.memcpy_async)(
                    destination.cast(),
                    source.as_ptr().cast(),
                    source.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.upload_stream.pointer,
                )
            };
            if status != 0 {
                return Err(format!(
                    "qwen36_dense_ffn_upload_memcpy_failed:b{block}:{role}:status={status}"
                ));
            }
        }
        let ready_status = unsafe {
            (self.api.event_record)(self.upload_ready_event.pointer, self.upload_stream.pointer)
        };
        if ready_status != 0 {
            return Err(format!(
                "qwen36_dense_ffn_upload_ready_event_failed:b{block}:status={ready_status}"
            ));
        }
        let ready_event_identity = self.upload_ready_event.pointer as usize as u64;
        self.window
            .mark_ready(SLOT_INDEX, block, ready_event_identity)
            .map_err(|error| format!("qwen36_dense_ffn_upload_window_ready:b{block}:{error}"))?;
        let enqueue_wall_us = enqueue_started.elapsed().as_micros() as u64;
        self.pending = Some(PendingUpload {
            block,
            token_ordinal,
            lane_index,
            lane_generation,
            gate,
            up,
            down,
            enqueue_wall_us,
            enqueued_at: Instant::now(),
            consumed_at: None,
            ready_at_consume: false,
            wait_enqueue_us: 0,
            producer_wait_us,
        });
        self.uploads_started = self.uploads_started.saturating_add(1);
        self.upload_bytes = self.upload_bytes.saturating_add(total_bytes as u64);
        self.upload_enqueue_us_total = self.upload_enqueue_us_total.saturating_add(enqueue_wall_us);
        self.producer_wait_count = self.producer_wait_count.saturating_add(1);
        self.producer_wait_us_total = self.producer_wait_us_total.saturating_add(producer_wait_us);
        Ok(json!({
            "requested": true,
            "active": true,
            "block": block,
            "token_ordinal": token_ordinal,
            "lane_index": lane_index,
            "lane_generation": lane_generation,
            "slot_index": SLOT_INDEX,
            "bytes": total_bytes,
            "enqueue_wall_us": enqueue_wall_us,
            "producer_wait_us": producer_wait_us,
            "ownership": "request_scoped_rust_upload_lane",
            "implementation_owner": "lokai_backend_cuda::qwen36_dense_ffn_upload",
        }))
    }

    fn acquire(&mut self, block: usize) -> Result<CudaDenseFfnUploadPointers, String> {
        if self.poisoned {
            return Err("qwen36_dense_ffn_upload_lane_poisoned".to_string());
        }
        let pending = self
            .pending
            .as_mut()
            .ok_or_else(|| format!("qwen36_dense_ffn_upload_acquire_without_pending:b{block}"))?;
        if pending.block != block {
            return Err(format!(
                "qwen36_dense_ffn_upload_acquire_block_mismatch:{}!={block}",
                pending.block
            ));
        }
        let ready_event_identity = self
            .window
            .acquire_for_compute(SLOT_INDEX, block)
            .map_err(|error| format!("qwen36_dense_ffn_upload_window_acquire:b{block}:{error}"))?;
        if ready_event_identity != self.upload_ready_event.pointer as usize as u64 {
            return Err(format!(
                "qwen36_dense_ffn_upload_ready_event_identity_mismatch:b{block}"
            ));
        }
        let ready_at_consume =
            unsafe { (self.api.event_query)(self.upload_ready_event.pointer) } == 0;
        let wait_started = Instant::now();
        let wait_status = unsafe {
            (self.api.stream_wait_event)(std::ptr::null_mut(), self.upload_ready_event.pointer, 0)
        };
        let wait_enqueue_us = wait_started.elapsed().as_micros() as u64;
        if wait_status != 0 {
            self.poisoned = true;
            return Err(format!(
                "qwen36_dense_ffn_upload_stream_wait_failed:b{block}:status={wait_status}"
            ));
        }
        pending.consumed_at = Some(Instant::now());
        pending.ready_at_consume = ready_at_consume;
        pending.wait_enqueue_us = wait_enqueue_us;
        self.uploads_consumed = self.uploads_consumed.saturating_add(1);
        self.wait_enqueue_us_total = self.wait_enqueue_us_total.saturating_add(wait_enqueue_us);
        if ready_at_consume {
            self.ready_at_consume_count = self.ready_at_consume_count.saturating_add(1);
        }
        let gate_bytes = pending.gate.cuda_pinned_bytes().len();
        let up_bytes = pending.up.cuda_pinned_bytes().len();
        let down_bytes = pending.down.cuda_pinned_bytes().len();
        if gate_bytes
            .checked_add(up_bytes)
            .and_then(|bytes| bytes.checked_add(down_bytes))
            != Some(self.slot_bytes)
        {
            return Err(format!(
                "qwen36_dense_ffn_upload_pending_size_drift:b{block}"
            ));
        }
        let gate = self.device_slot.pointer;
        let up = unsafe { self.device_slot.pointer.cast::<u8>().add(gate_bytes).cast() };
        let down = unsafe {
            self.device_slot
                .pointer
                .cast::<u8>()
                .add(gate_bytes.saturating_add(up_bytes))
                .cast()
        };
        Ok(CudaDenseFfnUploadPointers {
            block,
            gate,
            up,
            down,
            bytes: self.slot_bytes,
            ready_event_identity,
            consume_meta: json!({
                "requested": true,
                "active": true,
                "block": block,
                "token_ordinal": pending.token_ordinal,
                "lane_index": pending.lane_index,
                "lane_generation": pending.lane_generation,
                "slot_index": SLOT_INDEX,
                "ready_at_consume": ready_at_consume,
                "lead_us": pending.enqueued_at.elapsed().as_micros() as u64,
                "wait_enqueue_us": wait_enqueue_us,
                "ready_event_identity": ready_event_identity,
                "device_wide_sync": false,
            }),
        })
    }

    fn pending_block(&self) -> Option<usize> {
        self.pending.as_ref().map(|entry| entry.block)
    }

    fn retire(&mut self, block: usize) -> Result<Value, String> {
        if self.poisoned {
            return Err("qwen36_dense_ffn_upload_lane_poisoned".to_string());
        }
        let pending = self
            .pending
            .take()
            .ok_or_else(|| format!("qwen36_dense_ffn_upload_retire_without_pending:b{block}"))?;
        if pending.block != block || pending.consumed_at.is_none() {
            self.pending = Some(pending);
            return Err(format!(
                "qwen36_dense_ffn_upload_retire_state_mismatch:b{block}"
            ));
        }
        let mut upload_device_ms = 0.0f32;
        let elapsed_status = unsafe {
            (self.api.event_elapsed_time)(
                &mut upload_device_ms,
                self.upload_started_event.pointer,
                self.upload_ready_event.pointer,
            )
        };
        if elapsed_status != 0 {
            self.pending = Some(pending);
            return Err(format!(
                "qwen36_dense_ffn_upload_elapsed_failed:b{block}:status={elapsed_status}"
            ));
        }
        let upload_device_us = (upload_device_ms.max(0.0) * 1000.0).round() as u64;
        let lead_us = pending
            .consumed_at
            .map(|consumed| consumed.duration_since(pending.enqueued_at).as_micros() as u64)
            .unwrap_or(0);
        let estimated_overlap_us = upload_device_us.min(lead_us);
        let retire_event = RETIRE_EVENT_COUNTER.fetch_add(1, Ordering::Relaxed).max(1);
        self.window
            .release_after_compute(SLOT_INDEX, block, retire_event)
            .map_err(|error| format!("qwen36_dense_ffn_upload_window_release:b{block}:{error}"))?;
        let retired = self
            .window
            .complete_event(retire_event)
            .map_err(|error| format!("qwen36_dense_ffn_upload_window_retire:b{block}:{error}"))?;
        if retired != 1 {
            return Err(format!(
                "qwen36_dense_ffn_upload_retire_count_mismatch:b{block}:{retired}"
            ));
        }
        self.uploads_retired = self.uploads_retired.saturating_add(1);
        self.upload_device_us_total = self.upload_device_us_total.saturating_add(upload_device_us);
        self.estimated_overlap_us_total = self
            .estimated_overlap_us_total
            .saturating_add(estimated_overlap_us);
        Ok(json!({
            "requested": true,
            "active": true,
            "block": block,
            "token_ordinal": pending.token_ordinal,
            "lane_index": pending.lane_index,
            "lane_generation": pending.lane_generation,
            "slot_index": SLOT_INDEX,
            "bytes": self.slot_bytes,
            "enqueue_wall_us": pending.enqueue_wall_us,
            "producer_wait_us": pending.producer_wait_us,
            "upload_device_us": upload_device_us,
            "lead_us": lead_us,
            "estimated_overlap_us": estimated_overlap_us,
            "ready_at_consume": pending.ready_at_consume,
            "wait_enqueue_us": pending.wait_enqueue_us,
            "ready_event_identity": self.upload_ready_event.pointer as usize as u64,
            "retire_event_identity": retire_event,
            "pinned_source_released_after_final_d2h": true,
            "device_wide_sync": false,
        }))
    }

    fn snapshot_json(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen3_6_dense_same_block_ffn_preupload.v1",
            "requested": true,
            "active": true,
            "ownership": "request_scoped_rust_upload_lane",
            "implementation_owner": "lokai_backend_cuda::qwen36_dense_ffn_upload",
            "slot_count": 1,
            "slot_bytes": self.slot_bytes,
            "upload_stream": "persistent_nonblocking_cuda_stream",
            "source_contract": "exact_cuda_pinned_source_payload",
            "compute_dependency": "cudaStreamWaitEvent_default_stream",
            "device_wide_sync_count": 0,
            "uploads_started": self.uploads_started,
            "uploads_consumed": self.uploads_consumed,
            "uploads_retired": self.uploads_retired,
            "upload_bytes": self.upload_bytes,
            "upload_enqueue_us_total": self.upload_enqueue_us_total,
            "producer_wait_count": self.producer_wait_count,
            "producer_wait_us_total": self.producer_wait_us_total,
            "upload_device_us_total": self.upload_device_us_total,
            "wait_enqueue_us_total": self.wait_enqueue_us_total,
            "ready_at_consume_count": self.ready_at_consume_count,
            "estimated_overlap_us_total": self.estimated_overlap_us_total,
            "pending_block": self.pending_block(),
            "errors": self.errors,
            "poisoned": self.poisoned,
            "window": self.window.snapshot(),
        })
    }

    fn finish_request(&mut self) -> Result<Value, String> {
        if self.pending.is_some()
            || self.uploads_started != self.uploads_consumed
            || self.uploads_started != self.uploads_retired
            || self.window.snapshot().active_bytes != 0
        {
            return Err(format!(
                "qwen36_dense_ffn_upload_finish_not_drained:started{}:consumed{}:retired{}:pending={:?}:active_bytes={}",
                self.uploads_started,
                self.uploads_consumed,
                self.uploads_retired,
                self.pending_block(),
                self.window.snapshot().active_bytes,
            ));
        }
        let started = Instant::now();
        let status = unsafe { (self.api.stream_synchronize)(self.upload_stream.pointer) };
        let sync_us = started.elapsed().as_micros() as u64;
        if status != 0 {
            self.poisoned = true;
            return Err(format!(
                "qwen36_dense_ffn_upload_finish_stream_sync_failed:status={status}"
            ));
        }
        Ok(json!({
            "drained": true,
            "uploads_started": self.uploads_started,
            "uploads_consumed": self.uploads_consumed,
            "uploads_retired": self.uploads_retired,
            "request_teardown_upload_stream_sync_us": sync_us,
            "device_wide_sync": false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        plan_contiguous_residency, CudaBlockDemand, CudaResidencyRequest, CudaRollingPolicy,
    };

    struct Source(Vec<u8>, bool);

    #[test]
    fn prefault_worker_selection_is_explicit_and_validated() {
        assert_eq!(parse_prefault_workers(None), Ok(0));
        for count in [0, 1, 4, 128] {
            assert_eq!(parse_prefault_workers(Some(&format!(" {count} "))), Ok(count));
        }
        for text in ["", "-1", "true", "18446744073709551616"] {
            assert!(parse_prefault_workers(Some(text)).is_err());
        }
    }

    #[test]
    fn hugepage_hint_is_opt_in_and_validated() {
        assert_eq!(parse_mapped_hugepage_hint(None), Ok(false));
        for text in ["", "0", " false ", "off"] {
            assert_eq!(parse_mapped_hugepage_hint(Some(text)), Ok(false));
        }
        for text in ["1", " true ", "on"] {
            assert_eq!(parse_mapped_hugepage_hint(Some(text)), Ok(true));
        }
        for text in ["2", "-1", "automatic"] {
            assert!(parse_mapped_hugepage_hint(Some(text)).is_err());
        }
    }

    #[test]
    fn prefault_ranges_cover_each_byte_once() {
        for bytes in [1, 17, 4096, 4097, 536_870_912] {
            for workers in [1, 4, 17, 128] {
                let ranges = prefault_ranges(bytes, workers);
                let mut cursor = 0;
                for (offset, length) in ranges {
                    assert_eq!(offset, cursor);
                    assert!(length > 0);
                    cursor += length;
                }
                assert_eq!(cursor, bytes);
            }
        }
        assert!(prefault_ranges(0, 4).is_empty());
        assert!(prefault_ranges(17, 0).is_empty());
    }

    #[test]
    fn host_copy_spans_split_only_at_registration_boundaries() {
        for (offset, size, expected) in [
            (0, 32, vec![(0, 8), (8, 8), (16, 16)]),
            (6, 11, vec![(6, 2), (8, 8), (16, 1)]),
            (8, 8, vec![(8, 8)]),
            (32, 0, vec![]),
        ] {
            let mut spans = vec![];
            for_each_registered_span(&[0, 8, 16], 32, offset, size, |p, n| {
                spans.push((p, n));
                Ok(())
            }).unwrap();
            assert_eq!(spans, expected);
        }
        for (offset, size) in [(0, 33), (33, 0), (usize::MAX, 1)] {
            assert!(for_each_registered_span(&[], 32, offset, size, |_, _| unreachable!()).is_err());
        }
        let mut spans = vec![];
        assert!(for_each_registered_span(&[0, 8, 16], 32, 1, 31, |p, n| {
            spans.push((p, n));
            if p == 8 { return Err("stop".into()); }
            Ok(())
        }).is_err());
        assert_eq!(spans, [(1, 7), (8, 8)]);
    }

    #[test]
    fn host_extent_geometry_requires_a_whole_page_and_nonzero_capacity() {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        assert!(host_extent_aligned(page));
        assert!(!host_extent_aligned(page - 1));
        assert!(!host_extent_aligned(0));
        for (bytes, capacity) in [(0, page), (page, 0), (2 * page, page), (page, usize::MAX)] {
            assert!(CudaPinnedHostBuffer::allocate_extensible_mapped(bytes, capacity).is_err());
        }
    }

    #[test]
    #[ignore = "requires contiguous CUDA mapped host aliases and NVRTC"]
    fn paired_mapped_extents_keep_prefix_and_survive_second_registration_failure() {
        use crate::qwen35_block_tail_runtime::{copy_device_to_host, synchronize_stream};
        use crate::tensor_ops_component_contract::TENSOR_OP_F32_TO_BF16;
        use crate::tensor_ops_runtime::{CudaTensorOpsRequest, CudaTensorOpsSession};
        crate::cuda_session_stream::ensure_cuda_runtime_context(0).unwrap();
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let mut k = CudaPinnedHostBuffer::allocate_extensible_mapped(page, page * 4).unwrap();
        let mut v = CudaPinnedHostBuffer::allocate_extensible_mapped(page, page * 4).unwrap();
        let original = (k.mapped_device_address(), v.mapped_device_address());
        k.as_mut_slice().fill(17);
        v.as_mut_slice().fill(46);
        assert!(!k.try_extend_mapped_pair(&mut v, page + 1).unwrap());
        assert!(!k.try_extend_mapped_pair(&mut v, page * 5).unwrap());
        static CALLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn register_once(ptr: *mut c_void, bytes: usize, flags: c_uint) -> c_int {
            if CALLS.fetch_add(1, Ordering::Relaxed) != 0 { return 1; }
            (runtime_api().unwrap().host_register)(ptr, bytes, flags)
        }
        let mut api = runtime_api().unwrap();
        api.host_register = register_once;
        assert!(!k.extend_pair_with_api(&mut v, page * 2, api).unwrap());
        assert_eq!(CALLS.load(Ordering::Relaxed), 2);
        assert_eq!((k.len(), v.len()), (page, page));
        for n in [2, 4] {
            assert!(k.try_extend_mapped_pair(&mut v, page * n).unwrap());
            assert_eq!((k.mapped_device_address(), v.mapped_device_address()), original);
            assert!(k.as_slice()[..page].iter().all(|&x| x == 17));
            assert!(v.as_slice()[..page].iter().all(|&x| x == 46));
            assert_eq!((k.len(), v.len()), (page * n, page * n));
        }
        // A single device launch must see correct data across every registered extent.
        let values = page;
        let data: Vec<f32> = (0..values).map(|i| (i % 997) as f32 * 0.03125 - 10.0).collect();
        for (bytes, value) in k.as_mut_slice().chunks_exact_mut(4).zip(&data) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        let copy = allocate(k.len(), "extended_kv_dma").unwrap();
        for (offset, length) in [(0, k.len()), (page - 41, page + 97), (page, page)] {
            unsafe {
                k.enqueue_device_range(copy.pointer, offset, length, std::ptr::null_mut(), "extended_kv_dma").unwrap();
            }
            synchronize_stream(0, "extended_kv_dma").unwrap();
            let mut observed = vec![0u8; length];
            let source = unsafe { copy.pointer.cast::<u8>().add(offset).cast() };
            copy_device_to_host(observed.as_mut_ptr().cast(), source, length, "extended_kv_dma").unwrap();
            assert_eq!(observed, k.as_slice()[offset..offset + length]);
            k.as_mut_slice().iter_mut().for_each(|v| *v = !*v);
        }
        k.as_mut_slice().iter_mut().for_each(|v| *v = !*v);
        let output = allocate(values * 2, "initialized_host_probe_output").unwrap();
        let mut session = CudaTensorOpsSession::create("compute_86", 0).unwrap();
        session.enqueue(CudaTensorOpsRequest {
            operation: TENSOR_OP_F32_TO_BF16, block_threads: 256,
            input0_device_address: k.mapped_device_address().unwrap(),
            input1_device_address: 0, input2_device_address: 0,
            output_device_address: output.pointer as u64,
            rows: 4, cols: values / 4, eps: 0.0,
        }).unwrap();
        synchronize_stream(0, "initialized_host_probe_complete").unwrap();
        let mut observed = vec![0u16; values];
        copy_device_to_host(observed.as_mut_ptr().cast(), output.pointer,
            values * 2, "initialized_host_probe_readback").unwrap();
        for (actual, expected) in observed.iter().zip(data) {
            let bits = expected.to_bits();
            assert_eq!(*actual, (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16);
        }
    }

    #[test]
    #[ignore = "requires CUDA device and NVRTC"]
    fn initialized_host_mapping_publishes_final_contents_and_propagates_failure() {
        use crate::qwen35_block_tail_runtime::{copy_device_to_host, synchronize_stream};
        use crate::tensor_ops_component_contract::TENSOR_OP_F32_TO_BF16;
        use crate::tensor_ops_runtime::{CudaTensorOpsRequest, CudaTensorOpsSession};
        let (rows, cols) = (2057, 513);
        let values = rows * cols;
        let data: Vec<f32> = (0..values).map(|i| (i % 997) as f32 * 0.03125 - 10.0).collect();
        let mut calls = 0;
        let source = CudaPinnedHostBuffer::allocate_registered_mapped_initialized_with_hint(
            values * 4, false, |mapped| {
                calls += 1;
                assert!(mapped.iter().all(|byte| *byte == 0));
                for (bytes, value) in mapped.chunks_exact_mut(4).zip(&data) {
                    bytes.copy_from_slice(&value.to_le_bytes());
                }
                Ok(())
            },
        ).unwrap();
        assert_eq!(calls, 1);
        assert!(matches!(source.release, HostMemoryRelease::Mapped { unregister: Some(_) }));
        let output = allocate(values * 2, "initialized_host_probe_output").unwrap();
        let mut session = CudaTensorOpsSession::create("compute_86", 0).unwrap();
        session.enqueue(CudaTensorOpsRequest {
            operation: TENSOR_OP_F32_TO_BF16, block_threads: 256,
            input0_device_address: source.mapped_device_address().unwrap(),
            input1_device_address: 0, input2_device_address: 0,
            output_device_address: output.pointer as u64,
            rows, cols, eps: 0.0,
        }).unwrap();
        synchronize_stream(0, "initialized_host_probe_complete").unwrap();
        let mut observed = vec![0u16; values];
        copy_device_to_host(observed.as_mut_ptr().cast(), output.pointer,
            values * 2, "initialized_host_probe_readback").unwrap();
        for (actual, expected) in observed.iter().zip(data) {
            let bits = expected.to_bits();
            assert_eq!(*actual, (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16);
        }
        let failed = CudaPinnedHostBuffer::allocate_registered_mapped_initialized_with_hint(
            8192, false, |mapped| {
                mapped.fill(123);
                Err("initializer_failure_before_registration".into())
            },
        );
        assert!(matches!(failed, Err(error) if error == "initializer_failure_before_registration"));
    }

    #[test]
    #[ignore = "requires CUDA device and NVRTC"]
    fn registered_host_mapping_is_directly_readable_by_cuda_kernels() {
        use crate::qwen35_block_tail_runtime::{copy_device_to_host, synchronize_stream};
        use crate::tensor_ops_component_contract::TENSOR_OP_F32_TO_BF16;
        use crate::tensor_ops_runtime::{CudaTensorOpsRequest, CudaTensorOpsSession};
        let (rows, cols) = (2057, 513);
        let values = rows * cols;
        for (workers, hugepage_hint) in [(1, false), (4, false), (4, true)] {
            let mut source = CudaPinnedHostBuffer::allocate_registered_mapped_with_hint(
                values * 4, workers, hugepage_hint,
            ).unwrap();
            assert!(matches!(source.release, HostMemoryRelease::Mapped { unregister: Some(_) }));
            let data: Vec<f32> = (0..values).map(|i| (i % 997) as f32 * 0.03125 - 10.0).collect();
            for (bytes, value) in source.as_mut_slice().chunks_exact_mut(4).zip(&data) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
            let output = allocate(values * 2, "registered_host_probe_output").unwrap();
            let mut session = CudaTensorOpsSession::create("compute_86", 0).unwrap();
            session.enqueue(CudaTensorOpsRequest {
                operation: TENSOR_OP_F32_TO_BF16, block_threads: 256,
                input0_device_address: source.mapped_device_address().unwrap(),
                input1_device_address: 0, input2_device_address: 0,
                output_device_address: output.pointer as u64,
                rows, cols, eps: 0.0,
            }).unwrap();
            synchronize_stream(0, "registered_host_probe_complete").unwrap();
            let mut observed = vec![0u16; values];
            copy_device_to_host(observed.as_mut_ptr().cast(), output.pointer,
                values * 2, "registered_host_probe_readback").unwrap();
            for (actual, expected) in observed.iter().zip(data) {
                let bits = expected.to_bits();
                assert_eq!(*actual, (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16);
            }
        }
    }

    impl CudaPinnedSourcePayload for Source {
        fn cuda_pinned_bytes(&self) -> &[u8] {
            &self.0
        }

        fn is_cuda_pinned(&self) -> bool {
            self.1
        }
    }

    #[test]
    fn source_contract_exposes_bytes_and_explicit_pinning() {
        let source = Source(vec![1, 2, 3], true);
        assert_eq!(source.cuda_pinned_bytes(), &[1, 2, 3]);
        assert!(source.is_cuda_pinned());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn physical_pinned_upload_lifecycle_retires_without_device_wide_sync() {
        let role_bytes = 256usize;
        let slot_bytes = role_bytes * 3;
        let demands = vec![CudaBlockDemand {
            block_index: 0,
            source_bytes: slot_bytes as u64,
            resident_bytes: slot_bytes as u64,
            plan_slots: vec![1, 2, 3],
        }];
        let residency = plan_contiguous_residency(
            &demands,
            &CudaResidencyRequest {
                free_device_bytes: (slot_bytes * 2) as u64,
                runtime_reserve_bytes: 0,
                output_reserve_bytes: 0,
                max_hot_blocks: Some(0),
            },
        )
        .unwrap();
        let mut leases = CudaRollingLeaseTable::new(
            "qwen36-upload-smoke",
            &demands,
            &residency,
            CudaRollingPolicy {
                max_source_blocks: 1,
                max_source_bytes: slot_bytes as u64,
                max_device_blocks: 1,
            },
        )
        .unwrap();
        leases.begin_token(0).unwrap();
        assert!(leases.schedule_source_block(0).unwrap());
        leases.mark_source_ready(0, slot_bytes as u64).unwrap();
        let leases = Arc::new(Mutex::new(leases));

        let source = |value: u8| {
            let mut buffer = CudaPinnedHostBuffer::allocate(role_bytes).unwrap();
            buffer.as_mut_slice().fill(value);
            buffer
        };
        let coordinator =
            CudaDenseFfnUploadCoordinator::new(slot_bytes, residency.streaming_workspace_bytes)
                .unwrap();
        coordinator
            .producer_enqueue(&leases, 0, 0, 0, 1, source(1), source(2), source(3))
            .unwrap();
        {
            let mut lease = leases.lock().unwrap();
            lease.mark_device_ready(0, 7).unwrap();
            lease.acquire_for_compute(0).unwrap();
        }
        let pointers = coordinator.acquire(0).unwrap().unwrap();
        assert!(!pointers.gate.is_null());
        assert!(!pointers.up.is_null());
        assert!(!pointers.down.is_null());
        assert_eq!(pointers.bytes, slot_bytes);
        let status = unsafe { (runtime_api().unwrap().stream_synchronize)(std::ptr::null_mut()) };
        assert_eq!(status, 0);
        {
            let mut lease = leases.lock().unwrap();
            lease.release_after_compute(0, 11).unwrap();
            assert_eq!(lease.complete_event(11).unwrap(), 1);
        }
        let retired = coordinator.retire_after_backend_release(0).unwrap();
        assert_eq!(retired["device_wide_sync"], false);
        let finished = coordinator.finish_request().unwrap();
        assert_eq!(finished["drained"], true);
    }
}
