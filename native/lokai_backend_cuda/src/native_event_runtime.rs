//! Minimal CUDA runtime event ownership for the isolated backend crate.
//!
//! The loader is intentionally limited to event lifecycle symbols. Model math,
//! scheduler policy, and raw stream addresses remain outside this module.

use crate::completion_queue::{CudaEventRuntime, RecordedCudaEvent};
use libc::{c_char, c_int, c_uint, c_void};
use std::ffi::{CStr, CString};
use std::sync::OnceLock;

type CudaEventHandle = *mut c_void;
type CudaStreamHandle = *mut c_void;
type CudaEventCreateWithFlags = unsafe extern "C" fn(*mut CudaEventHandle, c_uint) -> c_int;
type CudaEventDestroy = unsafe extern "C" fn(CudaEventHandle) -> c_int;
type CudaEventRecord = unsafe extern "C" fn(CudaEventHandle, CudaStreamHandle) -> c_int;
type CudaEventQuery = unsafe extern "C" fn(CudaEventHandle) -> c_int;
type CudaEventSynchronize = unsafe extern "C" fn(CudaEventHandle) -> c_int;

const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;
const CUDA_ERROR_NOT_READY: c_int = 600;

#[derive(Clone, Copy)]
struct NativeCudaEventApi {
    event_create_with_flags: CudaEventCreateWithFlags,
    event_destroy: CudaEventDestroy,
    event_record: CudaEventRecord,
    event_query: CudaEventQuery,
    event_synchronize: CudaEventSynchronize,
}

unsafe impl Send for NativeCudaEventApi {}
unsafe impl Sync for NativeCudaEventApi {}

static CUDA_EVENT_API: OnceLock<Result<NativeCudaEventApi, String>> = OnceLock::new();

pub struct NativeCudaEvent {
    handle: CudaEventHandle,
    destroy: CudaEventDestroy,
}

unsafe impl Send for NativeCudaEvent {}

impl Drop for NativeCudaEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.destroy)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

pub struct NativeCudaEventRuntime {
    api: NativeCudaEventApi,
    next_event_identity: u64,
}

impl NativeCudaEventRuntime {
    pub fn new() -> Result<Self, String> {
        let api = CUDA_EVENT_API.get_or_init(load_cuda_event_api);
        Ok(Self {
            api: *api.as_ref().map_err(Clone::clone)?,
            next_event_identity: 1,
        })
    }
}

/// Opaque identity for CUDA's default stream. This value is process-local and
/// must not be written to receipts.
pub const fn default_stream_identity() -> u64 {
    1
}

/// Encode a process-local CUDA stream address without exposing it through the
/// scheduler or receipt schemas. Address zero represents CUDA's default stream.
pub fn stream_identity_from_address(address: usize) -> Result<u64, String> {
    (address as u64)
        .checked_add(1)
        .ok_or_else(|| "native_cuda_stream_identity_overflow".to_string())
}

fn decode_stream_identity(identity: u64) -> Result<CudaStreamHandle, String> {
    let address = identity
        .checked_sub(1)
        .ok_or_else(|| "native_cuda_stream_identity_invalid".to_string())?;
    Ok(address as usize as CudaStreamHandle)
}

impl CudaEventRuntime for NativeCudaEventRuntime {
    type Event = NativeCudaEvent;
    type Error = String;

    fn record_after_submission(
        &mut self,
        stream_identity: u64,
        label: &str,
    ) -> Result<RecordedCudaEvent<Self::Event>, Self::Error> {
        let stream = decode_stream_identity(stream_identity)?;
        let mut handle = std::ptr::null_mut();
        let create_status =
            unsafe { (self.api.event_create_with_flags)(&mut handle, CUDA_EVENT_DISABLE_TIMING) };
        if create_status != 0 || handle.is_null() {
            return Err(format!(
                "native_cuda_event_create_failed:{label}:status={create_status}"
            ));
        }
        let event = NativeCudaEvent {
            handle,
            destroy: self.api.event_destroy,
        };
        let record_status = unsafe { (self.api.event_record)(event.handle, stream) };
        if record_status != 0 {
            return Err(format!(
                "native_cuda_event_record_failed:{label}:status={record_status}"
            ));
        }
        let identity = self.next_event_identity;
        self.next_event_identity = self
            .next_event_identity
            .checked_add(1)
            .ok_or_else(|| "native_cuda_event_identity_overflow".to_string())?;
        Ok(RecordedCudaEvent { identity, event })
    }

    fn query(&mut self, event: &Self::Event) -> Result<bool, Self::Error> {
        match unsafe { (self.api.event_query)(event.handle) } {
            0 => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            status => Err(format!("native_cuda_event_query_failed:status={status}")),
        }
    }

    fn synchronize(&mut self, event: &Self::Event) -> Result<(), Self::Error> {
        let status = unsafe { (self.api.event_synchronize)(event.handle) };
        if status != 0 {
            return Err(format!(
                "native_cuda_event_synchronize_failed:status={status}"
            ));
        }
        Ok(())
    }
}

fn load_cuda_event_api() -> Result<NativeCudaEventApi, String> {
    let mut failures = Vec::new();
    for candidate in [
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
    ] {
        let name = CString::new(candidate).map_err(|error| error.to_string())?;
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            failures.push(format!("{candidate}:{}", dlerror_text()));
            continue;
        }
        return unsafe { load_cuda_event_api_from_handle(handle) }
            .map_err(|error| format!("{candidate}:{error}"));
    }
    Err(format!(
        "native_cuda_runtime_load_failed:{}",
        failures.join("|")
    ))
}

unsafe fn load_cuda_event_api_from_handle(
    handle: *mut c_void,
) -> Result<NativeCudaEventApi, String> {
    let create = symbol(handle, "cudaEventCreateWithFlags")?;
    let destroy = symbol(handle, "cudaEventDestroy")?;
    let record = symbol(handle, "cudaEventRecord")?;
    let query = symbol(handle, "cudaEventQuery")?;
    let synchronize = symbol(handle, "cudaEventSynchronize")?;
    Ok(NativeCudaEventApi {
        event_create_with_flags: std::mem::transmute::<*mut c_void, CudaEventCreateWithFlags>(
            create,
        ),
        event_destroy: std::mem::transmute::<*mut c_void, CudaEventDestroy>(destroy),
        event_record: std::mem::transmute::<*mut c_void, CudaEventRecord>(record),
        event_query: std::mem::transmute::<*mut c_void, CudaEventQuery>(query),
        event_synchronize: std::mem::transmute::<*mut c_void, CudaEventSynchronize>(synchronize),
    })
}

unsafe fn symbol(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    let name = CString::new(name).map_err(|error| error.to_string())?;
    libc::dlerror();
    let pointer = libc::dlsym(handle, name.as_ptr());
    if pointer.is_null() {
        return Err(format!(
            "native_cuda_runtime_symbol_missing:{}:{}",
            name.to_string_lossy(),
            dlerror_text()
        ));
    }
    Ok(pointer)
}

fn dlerror_text() -> String {
    let pointer = unsafe { libc::dlerror() };
    if pointer.is_null() {
        return "unknown_dlerror".to_string();
    }
    unsafe { CStr::from_ptr(pointer as *const c_char) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device and runtime; run explicitly on CUDA hosts"]
    fn records_and_completes_a_real_default_stream_event() {
        let mut runtime = NativeCudaEventRuntime::new().unwrap();
        let recorded = runtime
            .record_after_submission(default_stream_identity(), "backend.event.smoke")
            .unwrap();
        assert_ne!(recorded.identity, 0);
        runtime.synchronize(&recorded.event).unwrap();
        assert!(runtime.query(&recorded.event).unwrap());
    }
}
