//! CUDA graph ownership for fixed-shape backend execution islands.
//!
//! Model adapters decide whether a sequence is shape-stable and captureable.
//! This module owns only the physical CUDA graph/graph-exec lifecycle.

use libc::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

type CudaStreamHandle = *mut c_void;
type CudaGraphHandle = *mut c_void;
type CudaGraphExecHandle = *mut c_void;
type CudaGraphNodeHandle = *mut c_void;
type CudaStreamBeginCapture = unsafe extern "C" fn(CudaStreamHandle, c_int) -> c_int;
type CudaStreamEndCapture = unsafe extern "C" fn(CudaStreamHandle, *mut CudaGraphHandle) -> c_int;
type CudaGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CudaGraphExecHandle, CudaGraphHandle, c_ulonglong) -> c_int;
type CudaGraphLaunch = unsafe extern "C" fn(CudaGraphExecHandle, CudaStreamHandle) -> c_int;
type CudaGraphDestroy = unsafe extern "C" fn(CudaGraphHandle) -> c_int;
type CudaGraphExecDestroy = unsafe extern "C" fn(CudaGraphExecHandle) -> c_int;
type CudaGraphGetNodes =
    unsafe extern "C" fn(CudaGraphHandle, *mut CudaGraphNodeHandle, *mut usize) -> c_int;
type CudaGraphNodeGetType = unsafe extern "C" fn(CudaGraphNodeHandle, *mut c_int) -> c_int;
type CudaGraphDebugDotPrint = unsafe extern "C" fn(CudaGraphHandle, *const c_char, c_uint) -> c_int;

const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

#[derive(Clone, Copy)]
struct NativeCudaGraphApi {
    stream_begin_capture: CudaStreamBeginCapture,
    stream_end_capture: CudaStreamEndCapture,
    graph_instantiate_with_flags: CudaGraphInstantiateWithFlags,
    graph_launch: CudaGraphLaunch,
    graph_destroy: CudaGraphDestroy,
    graph_exec_destroy: CudaGraphExecDestroy,
    graph_get_nodes: CudaGraphGetNodes,
    graph_node_get_type: CudaGraphNodeGetType,
    graph_debug_dot_print: Option<CudaGraphDebugDotPrint>,
}

unsafe impl Send for NativeCudaGraphApi {}
unsafe impl Sync for NativeCudaGraphApi {}

static CUDA_GRAPH_API: OnceLock<Result<NativeCudaGraphApi, String>> = OnceLock::new();
static CUDA_GRAPH_DOT_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeCudaGraphCaptureReceipt {
    pub node_count: usize,
    pub node_types: NativeCudaGraphNodeTypeCounts,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeCudaGraphNodeTypeCounts {
    pub kernel: usize,
    pub memcpy: usize,
    pub memset: usize,
    pub host: usize,
    pub child_graph: usize,
    pub empty: usize,
    pub wait_event: usize,
    pub event_record: usize,
    pub external_semaphore: usize,
    pub memory_allocation: usize,
    pub conditional: usize,
    pub other: usize,
}

impl NativeCudaGraphNodeTypeCounts {
    fn observe(&mut self, node_type: c_int) {
        match node_type {
            0x00 => self.kernel += 1,
            0x01 => self.memcpy += 1,
            0x02 => self.memset += 1,
            0x03 => self.host += 1,
            0x04 => self.child_graph += 1,
            0x05 => self.empty += 1,
            0x06 => self.wait_event += 1,
            0x07 => self.event_record += 1,
            0x08 | 0x09 => self.external_semaphore += 1,
            0x0a | 0x0b => self.memory_allocation += 1,
            0x0d => self.conditional += 1,
            _ => self.other += 1,
        }
    }
}

pub struct NativeCudaGraphExec {
    graph: CudaGraphHandle,
    executable: CudaGraphExecHandle,
    api: NativeCudaGraphApi,
    node_count: usize,
}

unsafe impl Send for NativeCudaGraphExec {}

impl NativeCudaGraphExec {
    pub fn launch(&self, stream_address: usize, label: &str) -> Result<(), String> {
        // Capture requires an explicit stream, but an instantiated graph may
        // replay on the legacy default stream to preserve existing ordering.
        let stream = stream_address as CudaStreamHandle;
        let status = unsafe { (self.api.graph_launch)(self.executable, stream) };
        if status != 0 {
            return Err(format!(
                "native_cuda_graph_launch_failed:{label}:status={status}"
            ));
        }
        Ok(())
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }
}

impl Drop for NativeCudaGraphExec {
    fn drop(&mut self) {
        if !self.executable.is_null() {
            unsafe {
                let _ = (self.api.graph_exec_destroy)(self.executable);
            }
            self.executable = std::ptr::null_mut();
        }
        if !self.graph.is_null() {
            unsafe {
                let _ = (self.api.graph_destroy)(self.graph);
            }
            self.graph = std::ptr::null_mut();
        }
    }
}

pub struct NativeCudaGraphCapture {
    api: NativeCudaGraphApi,
    stream: CudaStreamHandle,
    active: bool,
}

impl NativeCudaGraphCapture {
    pub fn begin(stream_address: usize, label: &str) -> Result<Self, String> {
        let stream = stream_from_address(stream_address, label)?;
        let api = *CUDA_GRAPH_API
            .get_or_init(load_cuda_graph_api)
            .as_ref()
            .map_err(Clone::clone)?;
        if matches!(
            std::env::var("LOKAI_CUDA_GRAPH_CAPTURE_DIAGNOSTICS"),
            Ok(value) if matches!(value.trim(), "1" | "true" | "on")
        ) {
            eprintln!("lokai_cuda_graph_capture_begin label={label} stream={stream_address}");
        }
        let status =
            unsafe { (api.stream_begin_capture)(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        if status != 0 {
            return Err(format!(
                "native_cuda_graph_begin_capture_failed:{label}:status={status}"
            ));
        }
        Ok(Self {
            api,
            stream,
            active: true,
        })
    }

    pub fn finish(
        mut self,
        label: &str,
    ) -> Result<(NativeCudaGraphExec, NativeCudaGraphCaptureReceipt), String> {
        let graph = self.end_capture(label)?;
        if matches!(
            std::env::var("LOKAI_CUDA_GRAPH_CAPTURE_DIAGNOSTICS"),
            Ok(value) if matches!(value.trim(), "1" | "true" | "on")
        ) {
            eprintln!("lokai_cuda_graph_capture_end label={label}");
        }
        let mut executable = std::ptr::null_mut();
        let instantiate_status =
            unsafe { (self.api.graph_instantiate_with_flags)(&mut executable, graph, 0) };
        if instantiate_status != 0 || executable.is_null() {
            unsafe {
                let _ = (self.api.graph_destroy)(graph);
            }
            return Err(format!(
                "native_cuda_graph_instantiate_failed:{label}:status={instantiate_status}"
            ));
        }
        let mut node_count = 0usize;
        let nodes_status =
            unsafe { (self.api.graph_get_nodes)(graph, std::ptr::null_mut(), &mut node_count) };
        if nodes_status != 0 {
            unsafe {
                let _ = (self.api.graph_exec_destroy)(executable);
                let _ = (self.api.graph_destroy)(graph);
            }
            return Err(format!(
                "native_cuda_graph_get_nodes_failed:{label}:status={nodes_status}"
            ));
        }
        let node_types = match graph_node_type_counts(&self.api, graph, node_count, label) {
            Ok(node_types) => node_types,
            Err(error) => {
                unsafe {
                    let _ = (self.api.graph_exec_destroy)(executable);
                    let _ = (self.api.graph_destroy)(graph);
                }
                return Err(error);
            }
        };
        if let Err(error) = write_graph_dot_if_requested(&self.api, graph, label) {
            unsafe {
                let _ = (self.api.graph_exec_destroy)(executable);
                let _ = (self.api.graph_destroy)(graph);
            }
            return Err(error);
        }
        Ok((
            NativeCudaGraphExec {
                graph,
                executable,
                api: self.api,
                node_count,
            },
            NativeCudaGraphCaptureReceipt {
                node_count,
                node_types,
            },
        ))
    }

    pub fn abort(mut self, label: &str) -> Result<(), String> {
        let graph = self.end_capture(label)?;
        if !graph.is_null() {
            let status = unsafe { (self.api.graph_destroy)(graph) };
            if status != 0 {
                return Err(format!(
                    "native_cuda_graph_abort_destroy_failed:{label}:status={status}"
                ));
            }
        }
        Ok(())
    }

    fn end_capture(&mut self, label: &str) -> Result<CudaGraphHandle, String> {
        let mut graph = std::ptr::null_mut();
        let status = unsafe { (self.api.stream_end_capture)(self.stream, &mut graph) };
        self.active = false;
        if status != 0 || graph.is_null() {
            return Err(format!(
                "native_cuda_graph_end_capture_failed:{label}:status={status}:graph_null={} ",
                graph.is_null()
            ));
        }
        Ok(graph)
    }
}

fn graph_node_type_counts(
    api: &NativeCudaGraphApi,
    graph: CudaGraphHandle,
    node_count: usize,
    label: &str,
) -> Result<NativeCudaGraphNodeTypeCounts, String> {
    let mut nodes = vec![std::ptr::null_mut(); node_count];
    let mut populated = node_count;
    let status = unsafe { (api.graph_get_nodes)(graph, nodes.as_mut_ptr(), &mut populated) };
    if status != 0 {
        return Err(format!(
            "native_cuda_graph_get_node_handles_failed:{label}:status={status}"
        ));
    }
    if populated != node_count {
        return Err(format!(
            "native_cuda_graph_node_count_changed:{label}:{node_count}!={populated}"
        ));
    }
    let mut counts = NativeCudaGraphNodeTypeCounts::default();
    for node in nodes {
        let mut node_type = -1;
        let status = unsafe { (api.graph_node_get_type)(node, &mut node_type) };
        if status != 0 {
            return Err(format!(
                "native_cuda_graph_node_get_type_failed:{label}:status={status}"
            ));
        }
        counts.observe(node_type);
    }
    Ok(counts)
}

fn write_graph_dot_if_requested(
    api: &NativeCudaGraphApi,
    graph: CudaGraphHandle,
    label: &str,
) -> Result<(), String> {
    let directory = match std::env::var("LOKAI_CUDA_GRAPH_DEBUG_DOT_DIR") {
        Ok(value) if !value.trim().is_empty() => std::path::PathBuf::from(value),
        Ok(_) | Err(std::env::VarError::NotPresent) => return Ok(()),
        Err(error) => return Err(format!("native_cuda_graph_dot_env_failed:{error}")),
    };
    let printer = api
        .graph_debug_dot_print
        .ok_or_else(|| "native_cuda_graph_debug_dot_print_unavailable".to_string())?;
    std::fs::create_dir_all(&directory).map_err(|error| {
        format!(
            "native_cuda_graph_dot_directory_failed:{}:{error}",
            directory.display()
        )
    })?;
    let sequence = CUDA_GRAPH_DOT_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let safe_label = label
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .collect::<String>();
    let path = directory.join(format!("{sequence:04}_{safe_label}.dot"));
    let path_c = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|error| format!("native_cuda_graph_dot_path_failed:{error}"))?;
    let status = unsafe { printer(graph, path_c.as_ptr(), 1) };
    if status != 0 {
        return Err(format!(
            "native_cuda_graph_debug_dot_print_failed:{label}:status={status}:path={}",
            path.display()
        ));
    }
    Ok(())
}

impl Drop for NativeCudaGraphCapture {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut graph = std::ptr::null_mut();
        unsafe {
            let _ = (self.api.stream_end_capture)(self.stream, &mut graph);
            if !graph.is_null() {
                let _ = (self.api.graph_destroy)(graph);
            }
        }
        self.active = false;
    }
}

fn stream_from_address(address: usize, label: &str) -> Result<CudaStreamHandle, String> {
    if address == 0 {
        return Err(format!(
            "native_cuda_graph_explicit_stream_required:{label}"
        ));
    }
    Ok(address as CudaStreamHandle)
}

fn load_cuda_graph_api() -> Result<NativeCudaGraphApi, String> {
    let mut failures = Vec::new();
    for candidate in ["libcudart.so", "libcudart.so.12", "libcudart.so.11.0"] {
        let name = CString::new(candidate).map_err(|error| error.to_string())?;
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            failures.push(format!("{candidate}:{}", dlerror_text()));
            continue;
        }
        return unsafe { load_cuda_graph_api_from_handle(handle) }
            .map_err(|error| format!("{candidate}:{error}"));
    }
    Err(format!(
        "native_cuda_graph_runtime_load_failed:{}",
        failures.join("|")
    ))
}

unsafe fn load_cuda_graph_api_from_handle(
    handle: *mut c_void,
) -> Result<NativeCudaGraphApi, String> {
    Ok(NativeCudaGraphApi {
        stream_begin_capture: std::mem::transmute::<*mut c_void, CudaStreamBeginCapture>(symbol(
            handle,
            "cudaStreamBeginCapture",
        )?),
        stream_end_capture: std::mem::transmute::<*mut c_void, CudaStreamEndCapture>(symbol(
            handle,
            "cudaStreamEndCapture",
        )?),
        graph_instantiate_with_flags: std::mem::transmute::<
            *mut c_void,
            CudaGraphInstantiateWithFlags,
        >(symbol(handle, "cudaGraphInstantiateWithFlags")?),
        graph_launch: std::mem::transmute::<*mut c_void, CudaGraphLaunch>(symbol(
            handle,
            "cudaGraphLaunch",
        )?),
        graph_destroy: std::mem::transmute::<*mut c_void, CudaGraphDestroy>(symbol(
            handle,
            "cudaGraphDestroy",
        )?),
        graph_exec_destroy: std::mem::transmute::<*mut c_void, CudaGraphExecDestroy>(symbol(
            handle,
            "cudaGraphExecDestroy",
        )?),
        graph_get_nodes: std::mem::transmute::<*mut c_void, CudaGraphGetNodes>(symbol(
            handle,
            "cudaGraphGetNodes",
        )?),
        graph_node_get_type: std::mem::transmute::<*mut c_void, CudaGraphNodeGetType>(symbol(
            handle,
            "cudaGraphNodeGetType",
        )?),
        graph_debug_dot_print: optional_symbol(handle, "cudaGraphDebugDotPrint")
            .map(|pointer| std::mem::transmute::<*mut c_void, CudaGraphDebugDotPrint>(pointer)),
    })
}

unsafe fn optional_symbol(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
    let name = CString::new(name).ok()?;
    libc::dlerror();
    let pointer = libc::dlsym(handle, name.as_ptr());
    if pointer.is_null() {
        libc::dlerror();
        None
    } else {
        Some(pointer)
    }
}

unsafe fn symbol(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    let name = CString::new(name).map_err(|error| error.to_string())?;
    libc::dlerror();
    let pointer = libc::dlsym(handle, name.as_ptr());
    if pointer.is_null() {
        return Err(format!(
            "native_cuda_graph_symbol_missing:{}:{}",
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
    fn capture_requires_an_explicit_stream() {
        let error = match NativeCudaGraphCapture::begin(0, "graph.test") {
            Ok(_) => panic!("default stream capture must be rejected"),
            Err(error) => error,
        };
        assert!(error.contains("explicit_stream_required"));
    }
}
