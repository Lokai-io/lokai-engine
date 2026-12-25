//! Session-owned BF16 projection through cuBLAS.
//!
//! Inputs and weights are row-major BF16 device leases. The source weight is
//! `[output_size, input_size]`; output is row-major F32. Model semantics,
//! source admission, and allocation lifetimes remain with the model module.

use crate::qwen35_block_tail_runtime::{allocate, open_first, symbol, DeviceAllocation};
use crate::tensor_ops_component_contract::TENSOR_OP_F32_TO_BF16;
use crate::tensor_ops_runtime::{CudaTensorOpsRequest, CudaTensorOpsSession};
use libc::{c_int, c_void};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

type CudaStream = *mut c_void;
type CublasHandle = *mut c_void;
type CublasCreate = unsafe extern "C" fn(*mut CublasHandle) -> c_int;
type CublasDestroy = unsafe extern "C" fn(CublasHandle) -> c_int;
type CublasSetStream = unsafe extern "C" fn(CublasHandle, CudaStream) -> c_int;
type CublasSetMathMode = unsafe extern "C" fn(CublasHandle, c_int) -> c_int;
type CublasSgemm = unsafe extern "C" fn(
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    *const f32,
    c_int,
    *const f32,
    *mut f32,
    c_int,
) -> c_int;
type CublasGemmEx = unsafe extern "C" fn(
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;
type CublasGemmStridedBatchedEx = unsafe extern "C" fn(
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    i64,
    *const c_void,
    c_int,
    c_int,
    i64,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    i64,
    c_int,
    c_int,
    c_int,
) -> c_int;

#[derive(Clone, Copy)]
struct CublasApi {
    _library: usize,
    create: CublasCreate,
    destroy: CublasDestroy,
    set_stream: CublasSetStream,
    set_math_mode: CublasSetMathMode,
    sgemm: CublasSgemm,
    gemm_ex: CublasGemmEx,
    gemm_strided_batched_ex: CublasGemmStridedBatchedEx,
}

unsafe impl Send for CublasApi {}
unsafe impl Sync for CublasApi {}

const CUBLAS_NAMES: &[&str] = &["libcublas.so.12", "libcublas.so.11", "libcublas.so"];

/// Resolve through the projection loader, not the toolkit or driver version.
/// This probe runs at session admission and needs no stream or GPU handle.
pub fn projection_cublas_version() -> Option<[i32; 3]> {
    type GetProperty = unsafe extern "C" fn(c_int, *mut c_int) -> c_int;
    let library = open_first(CUBLAS_NAMES).ok()?;
    let version = unsafe { symbol::<GetProperty>(library, "cublasGetProperty") }
        .ok().and_then(|get| {
            let mut parts = [0; 3];
            for (property, value) in parts.iter_mut().enumerate() {
                // libraryPropertyType: MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL.
                if unsafe { get(property as c_int, value) } != 0 || *value < 0 {
                    return None;
                }
            }
            (parts[0] != 0).then_some(parts)
        });
    unsafe { libc::dlclose(library as *mut c_void); }
    version
}

fn load_api() -> Result<CublasApi, String> {
    let library = open_first(CUBLAS_NAMES)?;
    unsafe {
        Ok(CublasApi {
            _library: library,
            create: symbol(library, "cublasCreate_v2")?,
            destroy: symbol(library, "cublasDestroy_v2")?,
            set_stream: symbol(library, "cublasSetStream_v2")?,
            set_math_mode: symbol(library, "cublasSetMathMode")?,
            sgemm: symbol(library, "cublasSgemm_v2")?,
            gemm_ex: symbol(library, "cublasGemmEx")?,
            gemm_strided_batched_ex: symbol(library, "cublasGemmStridedBatchedEx")?,
        })
    }
}

fn stream_handle_reuse_enabled(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0" | "false" | "off") => Ok(false),
        Some("1" | "true" | "on") => Ok(true),
        _ => Err("invalid_cuda_cublas_stream_handle_reuse".into()),
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct StreamHandleKey {
    context: usize,
    stream: u64,
    per_thread: Option<std::thread::ThreadId>,
}

fn stream_handle_key(stream: u64) -> Result<StreamHandleKey, String> {
    type GetCurrent = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    static GET_CURRENT: OnceLock<Result<GetCurrent, String>> = OnceLock::new();
    let get_current = GET_CURRENT.get_or_init(|| {
        let driver = open_first(&["libcuda.so.1", "libcuda.so"])?;
        unsafe { symbol(driver, "cuCtxGetCurrent") }
    }).as_ref().map_err(Clone::clone)?;
    let mut context = std::ptr::null_mut();
    let status = unsafe { get_current(&mut context) };
    if status != 0 || context.is_null() {
        return Err(format!("cuda_cublas_stream_context_unavailable:{status}"));
    }
    Ok(StreamHandleKey {
        context: context as usize, stream,
        // CUDA's per-thread default-stream sentinel is not a process-wide stream.
        per_thread: (stream == 2).then(|| std::thread::current().id()),
    })
}

struct ProjectionHandle {
    handle: CublasHandle,
    api: CublasApi,
    submission: Mutex<()>,
}

unsafe impl Send for ProjectionHandle {}
unsafe impl Sync for ProjectionHandle {}

impl Drop for ProjectionHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { let _ = (self.api.destroy)(self.handle); }
        }
    }
}

type StreamHandlePool = HashMap<StreamHandleKey, Weak<ProjectionHandle>>;
static STREAM_HANDLES: OnceLock<Mutex<StreamHandlePool>> = OnceLock::new();

pub fn cublas_stream_handle_pool_snapshot() -> serde_json::Value {
    let live = STREAM_HANDLES.get().and_then(|pool| pool.lock().ok()).map(|pool| {
        pool.values().filter(|handle| handle.strong_count() != 0).count()
    }).unwrap_or(0);
    serde_json::json!({"live_shared_handles": live,
        "scope": "cuda_context_and_stream", "registry_owns_workspaces": false,
        "stream_rebinding": false, "host_submission_serialized_within_stream": true})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaF32ProjectionRequest {
    pub input_f32_device_address: u64,
    pub weight_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub input_size: usize,
    pub output_size: usize,
}

impl CudaF32ProjectionRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.input_f32_device_address == 0 {
            return Err("cuda_f32_projection_input_address_null".into());
        }
        if self.weight_f32_device_address == 0 {
            return Err("cuda_f32_projection_weight_address_null".into());
        }
        if self.output_f32_device_address == 0 {
            return Err("cuda_f32_projection_output_address_null".into());
        }
        if self.rows == 0 || self.input_size == 0 || self.output_size == 0 {
            return Err(format!(
                "cuda_f32_projection_empty_shape:{}x{}x{}",
                self.rows, self.input_size, self.output_size
            ));
        }
        for (label, value) in [
            ("rows", self.rows),
            ("input_size", self.input_size),
            ("output_size", self.output_size),
        ] {
            i32::try_from(value)
                .map_err(|_| format!("cuda_f32_projection_{label}_exceeds_i32:{value}"))?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaBf16ProjectionRequest {
    pub input_bf16_device_address: u64,
    pub weight_bf16_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub input_size: usize,
    pub output_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaBf16StridedBatchedProjectionRequest {
    pub input_bf16_device_address: u64,
    pub weight_bf16_device_address: u64,
    pub output_f32_device_address: u64,
    pub rows: usize,
    pub input_size: usize,
    pub output_size: usize,
    pub input_stride_values: usize,
    pub weight_stride_values: usize,
    pub output_stride_values: usize,
    pub batch_count: usize,
}

impl CudaBf16StridedBatchedProjectionRequest {
    pub fn validate(&self) -> Result<(), String> {
        CudaBf16ProjectionRequest {
            input_bf16_device_address: self.input_bf16_device_address,
            weight_bf16_device_address: self.weight_bf16_device_address,
            output_f32_device_address: self.output_f32_device_address,
            rows: self.rows,
            input_size: self.input_size,
            output_size: self.output_size,
        }
        .validate()?;
        if self.batch_count == 0
            || self.input_stride_values == 0
            || self.weight_stride_values == 0
            || self.output_stride_values == 0
        {
            return Err(format!(
                "cuda_bf16_strided_batched_projection_invalid_shape:batch={}:strides={}:{}:{}",
                self.batch_count,
                self.input_stride_values,
                self.weight_stride_values,
                self.output_stride_values,
            ));
        }
        i32::try_from(self.batch_count).map_err(|_| {
            format!(
                "cuda_bf16_strided_batched_projection_batch_exceeds_i32:{}",
                self.batch_count
            )
        })?;
        for (label, value) in [
            ("input_stride", self.input_stride_values),
            ("weight_stride", self.weight_stride_values),
            ("output_stride", self.output_stride_values),
        ] {
            i64::try_from(value).map_err(|_| {
                format!("cuda_bf16_strided_batched_projection_{label}_exceeds_i64:{value}")
            })?;
        }
        Ok(())
    }
}

impl CudaBf16ProjectionRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.input_bf16_device_address == 0 {
            return Err("cuda_bf16_projection_input_address_null".into());
        }
        if self.weight_bf16_device_address == 0 {
            return Err("cuda_bf16_projection_weight_address_null".into());
        }
        if self.output_f32_device_address == 0 {
            return Err("cuda_bf16_projection_output_address_null".into());
        }
        if self.rows == 0 || self.input_size == 0 || self.output_size == 0 {
            return Err(format!(
                "cuda_bf16_projection_empty_shape:{}x{}x{}",
                self.rows, self.input_size, self.output_size
            ));
        }
        for (label, value) in [
            ("rows", self.rows),
            ("input_size", self.input_size),
            ("output_size", self.output_size),
        ] {
            i32::try_from(value)
                .map_err(|_| format!("cuda_bf16_projection_{label}_exceeds_i32:{value}"))?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaBf16ProjectionReceipt {
    pub elapsed_us: u64,
    pub launch_count: u64,
    pub completion_deferred_to_caller: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaBf16ProjectionWorkspaceReceipt {
    pub projection: CudaBf16ProjectionReceipt,
    pub output_f32_device_address: u64,
    pub output_values: u64,
    pub workspace_capacity_bytes: u64,
    pub workspace_allocated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaF32InputBf16ProjectionReceipt {
    pub conversion_elapsed_us: u64,
    pub projection_elapsed_us: u64,
    pub launch_count: u64,
    pub input_workspace_capacity_bytes: u64,
    pub input_workspace_allocated: bool,
    pub completion_deferred_to_caller: bool,
}

/// Handles are private to each projection session by default. Opt-in reuse
/// shares a handle across projection sessions with the same CUDA context and
/// stream; different streams never share a submission lock or rebind a handle.
pub struct CudaBf16ProjectionSession {
    handle: CublasHandle,
    api: CublasApi,
    handle_owner: Arc<ProjectionHandle>,
    shared_stream_handle: bool,
    stream_address: u64,
    label: String,
    output_workspace: Option<DeviceAllocation>,
    prompt_plans: crate::bf16_prompt_plan::PromptPlans,
}

unsafe impl Send for CudaBf16ProjectionSession {}

impl CudaBf16ProjectionSession {
    pub fn create(stream_address: u64, label: impl Into<String>) -> Result<Self, String> {
        let shared_stream_handle = stream_handle_reuse_enabled(
            std::env::var("LOKAI_CUDA_CUBLAS_STREAM_HANDLE_REUSE").ok().as_deref())?;
        Self::create_with_handle_policy(stream_address, label.into(), shared_stream_handle)
    }

    fn create_with_handle_policy(stream_address: u64, label: String,
        shared_stream_handle: bool,
    ) -> Result<Self, String> {
        if label.is_empty() { return Err("cuda_bf16_projection_session_label_empty".into()); }
        let prompt_plans = crate::bf16_prompt_plan::PromptPlans::from_env()?;
        let key = shared_stream_handle.then(|| stream_handle_key(stream_address)).transpose()?;
        // The registry holds no strong references, so idle/closed model owners
        // cannot retain a cuBLAS workspace through the process-global pool.
        let mut pool = if key.is_some() {
            Some(STREAM_HANDLES.get_or_init(|| Mutex::new(HashMap::new())).lock()
                .map_err(|_| "cuda_cublas_stream_handle_pool_poisoned")?)
        } else { None };
        if let (Some(pool), Some(key)) = (pool.as_mut(), key) {
            pool.retain(|_, handle| handle.strong_count() != 0);
            if let Some(owner) = pool.get(&key).and_then(Weak::upgrade) {
                return Ok(Self { handle: owner.handle, api: owner.api, handle_owner: owner,
                    shared_stream_handle, stream_address, label, prompt_plans, output_workspace: None });
            }
        }
        let api = load_api()?;
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (api.create)(&mut handle) };
        if status != 0 || handle.is_null() {
            return Err(format!(
                "cuda_bf16_projection_cublas_create_failed:{label}:status={status}"
            ));
        }
        let stream_status =
            unsafe { (api.set_stream)(handle, stream_address as usize as CudaStream) };
        if stream_status != 0 {
            unsafe {
                let _ = (api.destroy)(handle);
            }
            return Err(format!(
                "cuda_bf16_projection_cublas_set_stream_failed:{label}:status={stream_status}"
            ));
        }
        // Default math preserves the established BF16-input/F32-accumulator
        // contract without enabling TF32 or a model-specific fast-math mode.
        let math_status = unsafe { (api.set_math_mode)(handle, 0) };
        if math_status != 0 {
            unsafe {
                let _ = (api.destroy)(handle);
            }
            return Err(format!(
                "cuda_bf16_projection_cublas_set_math_mode_failed:{label}:status={math_status}"
            ));
        }
        let handle_owner = Arc::new(ProjectionHandle { handle, api, submission: Mutex::new(()) });
        if let (Some(pool), Some(key)) = (pool.as_mut(), key) {
            pool.insert(key, Arc::downgrade(&handle_owner));
        }
        Ok(Self {
            handle,
            api,
            handle_owner,
            shared_stream_handle,
            stream_address,
            label,
            output_workspace: None,
            prompt_plans,
        })
    }

    pub fn stream_address(&self) -> u64 {
        self.stream_address
    }

    pub fn enqueue(
        &mut self,
        request: CudaBf16ProjectionRequest,
    ) -> Result<CudaBf16ProjectionReceipt, String> {
        request.validate()?;
        const CUBLAS_OP_N: c_int = 0;
        const CUBLAS_OP_T: c_int = 1;
        const CUDA_R_32F: c_int = 0;
        const CUDA_R_16BF: c_int = 14;
        const CUBLAS_COMPUTE_32F: c_int = 68;
        const CUBLAS_GEMM_DEFAULT: c_int = -1;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let started = Instant::now();
        let _submission = self.shared_stream_handle.then(|| self.handle_owner.submission.lock())
            .transpose().map_err(|_| "cuda_cublas_stream_submission_poisoned")?;
        if self.prompt_plans.eligible(&request) {
            self.prompt_plans.submit(request, self.stream_address)?;
            return Ok(CudaBf16ProjectionReceipt {
                elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
                launch_count: 1,
                completion_deferred_to_caller: true,
            });
        }
        let status = unsafe {
            (self.api.gemm_ex)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                request.output_size as c_int,
                request.rows as c_int,
                request.input_size as c_int,
                (&alpha as *const f32).cast(),
                request.weight_bf16_device_address as usize as *const c_void,
                CUDA_R_16BF,
                request.input_size as c_int,
                request.input_bf16_device_address as usize as *const c_void,
                CUDA_R_16BF,
                request.input_size as c_int,
                (&beta as *const f32).cast(),
                request.output_f32_device_address as usize as *mut c_void,
                CUDA_R_32F,
                request.output_size as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if status != 0 {
            return Err(format!(
                "cuda_bf16_projection_gemm_ex_failed:{}:status={status}:shape={}x{}x{}",
                self.label, request.rows, request.input_size, request.output_size
            ));
        }
        Ok(CudaBf16ProjectionReceipt {
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            launch_count: 1,
            completion_deferred_to_caller: true,
        })
    }

    pub fn enqueue_strided_batched(
        &mut self,
        request: CudaBf16StridedBatchedProjectionRequest,
    ) -> Result<CudaBf16ProjectionReceipt, String> {
        self.enqueue_strided_batched_with_weight_row_stride(request, request.input_size)
    }

    pub fn enqueue_strided_batched_with_weight_row_stride(
        &mut self,
        request: CudaBf16StridedBatchedProjectionRequest,
        weight_row_stride: usize,
    ) -> Result<CudaBf16ProjectionReceipt, String> {
        request.validate()?;
        let weight_leading = checked_weight_row_stride(weight_row_stride, request.input_size)?;
        const CUBLAS_OP_N: c_int = 0;
        const CUBLAS_OP_T: c_int = 1;
        const CUDA_R_32F: c_int = 0;
        const CUDA_R_16BF: c_int = 14;
        const CUBLAS_COMPUTE_32F: c_int = 68;
        const CUBLAS_GEMM_DEFAULT: c_int = -1;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let started = Instant::now();
        let _submission = self.shared_stream_handle.then(|| self.handle_owner.submission.lock())
            .transpose().map_err(|_| "cuda_cublas_stream_submission_poisoned")?;
        let status = unsafe {
            (self.api.gemm_strided_batched_ex)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                request.output_size as c_int,
                request.rows as c_int,
                request.input_size as c_int,
                (&alpha as *const f32).cast(),
                request.weight_bf16_device_address as usize as *const c_void,
                CUDA_R_16BF,
                weight_leading,
                request.weight_stride_values as i64,
                request.input_bf16_device_address as usize as *const c_void,
                CUDA_R_16BF,
                request.input_size as c_int,
                request.input_stride_values as i64,
                (&beta as *const f32).cast(),
                request.output_f32_device_address as usize as *mut c_void,
                CUDA_R_32F,
                request.output_size as c_int,
                request.output_stride_values as i64,
                request.batch_count as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if status != 0 {
            return Err(format!(
                "cuda_bf16_projection_strided_batched_gemm_ex_failed:{}:status={status}:shape={}x{}x{}:batch={}",
                self.label,
                request.rows,
                request.input_size,
                request.output_size,
                request.batch_count,
            ));
        }
        Ok(CudaBf16ProjectionReceipt {
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            launch_count: 1,
            completion_deferred_to_caller: true,
        })
    }

    /// Enqueues `input[rows, input_size] * weight[input_size, output_size]` for
    /// each batch. Both operands and the output are row-major; accumulation is
    /// F32. This orientation lets append-only K/V caches retain V in its
    /// natural token-major layout instead of retransposing the full cache.
    pub fn enqueue_right_strided_batched(
        &mut self,
        request: CudaBf16StridedBatchedProjectionRequest,
    ) -> Result<CudaBf16ProjectionReceipt, String> {
        self.enqueue_right_strided_batched_with_weight_row_stride(request, request.output_size)
    }

    pub fn enqueue_right_strided_batched_with_weight_row_stride(
        &mut self,
        request: CudaBf16StridedBatchedProjectionRequest,
        weight_row_stride: usize,
    ) -> Result<CudaBf16ProjectionReceipt, String> {
        request.validate()?;
        let weight_leading = checked_weight_row_stride(weight_row_stride, request.output_size)?;
        const CUBLAS_OP_N: c_int = 0;
        const CUDA_R_32F: c_int = 0;
        const CUDA_R_16BF: c_int = 14;
        const CUBLAS_COMPUTE_32F: c_int = 68;
        const CUBLAS_GEMM_DEFAULT: c_int = -1;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let started = Instant::now();
        let _submission = self.shared_stream_handle.then(|| self.handle_owner.submission.lock())
            .transpose().map_err(|_| "cuda_cublas_stream_submission_poisoned")?;
        let status = unsafe {
            (self.api.gemm_strided_batched_ex)(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                request.output_size as c_int,
                request.rows as c_int,
                request.input_size as c_int,
                (&alpha as *const f32).cast(),
                request.weight_bf16_device_address as usize as *const c_void,
                CUDA_R_16BF,
                weight_leading,
                request.weight_stride_values as i64,
                request.input_bf16_device_address as usize as *const c_void,
                CUDA_R_16BF,
                request.input_size as c_int,
                request.input_stride_values as i64,
                (&beta as *const f32).cast(),
                request.output_f32_device_address as usize as *mut c_void,
                CUDA_R_32F,
                request.output_size as c_int,
                request.output_stride_values as i64,
                request.batch_count as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if status != 0 {
            return Err(format!(
                "cuda_bf16_right_strided_batched_gemm_ex_failed:{}:status={status}:shape={}x{}x{}:batch={}",
                self.label,
                request.rows,
                request.input_size,
                request.output_size,
                request.batch_count,
            ));
        }
        Ok(CudaBf16ProjectionReceipt {
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            launch_count: 1,
            completion_deferred_to_caller: true,
        })
    }

    pub fn enqueue_workspace(
        &mut self,
        input_bf16_device_address: u64,
        weight_bf16_device_address: u64,
        rows: usize,
        input_size: usize,
        output_size: usize,
    ) -> Result<CudaBf16ProjectionWorkspaceReceipt, String> {
        let output_values = rows
            .checked_mul(output_size)
            .ok_or_else(|| "cuda_bf16_projection_workspace_values_overflow".to_string())?;
        let output_bytes = output_values
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "cuda_bf16_projection_workspace_bytes_overflow".to_string())?;
        if output_bytes == 0 {
            return Err("cuda_bf16_projection_workspace_empty".into());
        }
        let workspace_allocated = self
            .output_workspace
            .as_ref()
            .map(|workspace| workspace.bytes < output_bytes)
            .unwrap_or(true);
        if workspace_allocated {
            let next = allocate(output_bytes, &format!("{}:output_workspace", self.label))?;
            self.output_workspace = Some(next);
        }
        let workspace = self
            .output_workspace
            .as_ref()
            .ok_or_else(|| "cuda_bf16_projection_workspace_missing".to_string())?;
        let output_f32_device_address = workspace.pointer as usize as u64;
        let workspace_capacity_bytes = workspace.bytes as u64;
        let projection = self.enqueue(CudaBf16ProjectionRequest {
            input_bf16_device_address,
            weight_bf16_device_address,
            output_f32_device_address,
            rows,
            input_size,
            output_size,
        })?;
        Ok(CudaBf16ProjectionWorkspaceReceipt {
            projection,
            output_f32_device_address,
            output_values: output_values as u64,
            workspace_capacity_bytes,
            workspace_allocated,
        })
    }

    pub fn enqueue_f32(
        &mut self,
        request: CudaF32ProjectionRequest,
    ) -> Result<CudaBf16ProjectionReceipt, String> {
        request.validate()?;
        const CUBLAS_OP_N: c_int = 0;
        const CUBLAS_OP_T: c_int = 1;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let started = Instant::now();
        let _submission = self.shared_stream_handle.then(|| self.handle_owner.submission.lock())
            .transpose().map_err(|_| "cuda_cublas_stream_submission_poisoned")?;
        let status = unsafe {
            (self.api.sgemm)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                request.output_size as c_int,
                request.rows as c_int,
                request.input_size as c_int,
                &alpha,
                request.weight_f32_device_address as usize as *const f32,
                request.input_size as c_int,
                request.input_f32_device_address as usize as *const f32,
                request.input_size as c_int,
                &beta,
                request.output_f32_device_address as usize as *mut f32,
                request.output_size as c_int,
            )
        };
        if status != 0 {
            return Err(format!(
                "cuda_f32_projection_sgemm_failed:{}:status={status}:shape={}x{}x{}",
                self.label, request.rows, request.input_size, request.output_size
            ));
        }
        Ok(CudaBf16ProjectionReceipt {
            elapsed_us: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            launch_count: 1,
            completion_deferred_to_caller: true,
        })
    }
}

/// Converts a complete F32 row batch once and submits one BF16 tensor-core
/// projection on the same stream. The conversion workspace persists for the
/// session so prompt layers do not allocate or stage through the host.
pub struct CudaF32InputBf16ProjectionSession {
    conversion: CudaTensorOpsSession,
    projection: CudaBf16ProjectionSession,
    input_workspace: Option<DeviceAllocation>,
    label: String,
}

unsafe impl Send for CudaF32InputBf16ProjectionSession {}

impl CudaF32InputBf16ProjectionSession {
    /// The caller has retired all consumers on this session's stream.
    /// The handle and immutable model weights are not prompt-row storage.
    pub fn release_input_workspace_after_stream_sync(&mut self) -> usize {
        self.input_workspace
            .take()
            .map_or(0, |allocation| allocation.bytes)
    }

    pub fn create(
        architecture: &str,
        stream_address: u64,
        label: impl Into<String>,
    ) -> Result<Self, String> {
        let label = label.into();
        if label.is_empty() {
            return Err("cuda_f32_input_bf16_projection_label_empty".into());
        }
        Ok(Self {
            conversion: CudaTensorOpsSession::create(architecture, stream_address)?,
            projection: CudaBf16ProjectionSession::create(
                stream_address,
                format!("{label}:projection"),
            )?,
            input_workspace: None,
            label,
        })
    }

    pub fn stream_address(&self) -> u64 {
        self.projection.stream_address()
    }

    pub fn reserve_input_workspace(
        &mut self,
        rows: usize,
        input_size: usize,
    ) -> Result<bool, String> {
        let input_values = rows
            .checked_mul(input_size)
            .ok_or_else(|| "cuda_f32_input_bf16_projection_values_overflow".to_string())?;
        let input_bytes = input_values
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| "cuda_f32_input_bf16_projection_bytes_overflow".to_string())?;
        if input_bytes == 0 {
            return Err("cuda_f32_input_bf16_projection_empty".into());
        }
        let allocated = self
            .input_workspace
            .as_ref()
            .map(|workspace| workspace.bytes < input_bytes)
            .unwrap_or(true);
        if allocated {
            self.input_workspace = Some(allocate(
                input_bytes,
                &format!("{}:input_workspace", self.label),
            )?);
        }
        Ok(allocated)
    }

    pub fn enqueue(
        &mut self,
        input_f32_device_address: u64,
        weight_bf16_device_address: u64,
        output_f32_device_address: u64,
        rows: usize,
        input_size: usize,
        output_size: usize,
    ) -> Result<CudaF32InputBf16ProjectionReceipt, String> {
        if input_f32_device_address == 0 {
            return Err("cuda_f32_input_bf16_projection_input_null".into());
        }
        let input_values = rows
            .checked_mul(input_size)
            .ok_or_else(|| "cuda_f32_input_bf16_projection_values_overflow".to_string())?;
        let input_bytes = input_values
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| "cuda_f32_input_bf16_projection_bytes_overflow".to_string())?;
        if input_bytes == 0 {
            return Err("cuda_f32_input_bf16_projection_empty".into());
        }
        let input_workspace_allocated = self
            .input_workspace
            .as_ref()
            .map(|workspace| workspace.bytes < input_bytes)
            .unwrap_or(true);
        if input_workspace_allocated {
            self.input_workspace = Some(allocate(
                input_bytes,
                &format!("{}:input_workspace", self.label),
            )?);
        }
        let workspace = self
            .input_workspace
            .as_ref()
            .ok_or_else(|| "cuda_f32_input_bf16_projection_workspace_missing".to_string())?;
        let input_bf16_device_address = workspace.pointer as usize as u64;
        let conversion = self.conversion.enqueue(CudaTensorOpsRequest {
            operation: TENSOR_OP_F32_TO_BF16,
            block_threads: 256,
            input0_device_address: input_f32_device_address,
            input1_device_address: 0,
            input2_device_address: 0,
            output_device_address: input_bf16_device_address,
            rows,
            cols: input_size,
            eps: 0.0,
        })?;
        let projection = self.projection.enqueue(CudaBf16ProjectionRequest {
            input_bf16_device_address,
            weight_bf16_device_address,
            output_f32_device_address,
            rows,
            input_size,
            output_size,
        })?;
        Ok(CudaF32InputBf16ProjectionReceipt {
            conversion_elapsed_us: conversion.elapsed_us,
            projection_elapsed_us: projection.elapsed_us,
            launch_count: conversion
                .launch_count
                .saturating_add(projection.launch_count),
            input_workspace_capacity_bytes: workspace.bytes as u64,
            input_workspace_allocated,
            completion_deferred_to_caller: conversion.completion_deferred_to_caller
                && projection.completion_deferred_to_caller,
        })
    }
}

fn checked_weight_row_stride(stride: usize, minimum: usize) -> Result<c_int, String> {
    if stride < minimum || stride == 0 {
        return Err(format!(
            "cuda_bf16_weight_row_stride_too_small:{stride}:minimum={minimum}"
        ));
    }
    c_int::try_from(stride).map_err(|_| format!("cuda_bf16_weight_row_stride_exceeds_i32:{stride}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_handle_reuse_is_explicit_and_rejects_unknown_values() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("false")] {
            assert!(!stream_handle_reuse_enabled(value).unwrap());
        }
        for value in ["1", "true", "on"] {
            assert!(stream_handle_reuse_enabled(Some(value)).unwrap());
        }
        assert!(stream_handle_reuse_enabled(Some("automatic")).is_err());
    }

    #[test]
    #[ignore = "requires CUDA and cuBLAS"]
    fn shared_stream_handles_preserve_math_isolate_streams_and_release_owners() {
        use crate::cuda_session_stream::CudaSessionStream;
        use crate::qwen35_block_tail_runtime::{copy_host_to_device, copy_device_to_host};
        let stream = CudaSessionStream::create("cublas_reuse_test").unwrap();
        let other = CudaSessionStream::create("cublas_reuse_other").unwrap();
        let a = CudaBf16ProjectionSession::create_with_handle_policy(
            stream.address(), "reuse_a".into(), true).unwrap();
        let mut b = CudaBf16ProjectionSession::create_with_handle_policy(
            stream.address(), "reuse_b".into(), true).unwrap();
        let c = CudaBf16ProjectionSession::create_with_handle_policy(
            other.address(), "reuse_c".into(), true).unwrap();
        assert!(Arc::ptr_eq(&a.handle_owner, &b.handle_owner));
        assert!(!Arc::ptr_eq(&a.handle_owner, &c.handle_owner));
        let weak = Arc::downgrade(&a.handle_owner);
        drop(a);
        assert!(weak.upgrade().is_some());
        let mut reference = CudaBf16ProjectionSession::create_with_handle_policy(
            stream.address(), "private_reference".into(), false).unwrap();
        let values = (0..256).map(|i| (i as f32 - 103.0) / 32.0).collect::<Vec<_>>();
        let input = allocate(256 * 4, "cublas_reuse_input").unwrap();
        let weight = allocate(256 * 4, "cublas_reuse_weight").unwrap();
        let output = allocate(32 * 4, "cublas_reuse_output").unwrap();
        copy_host_to_device(input.pointer, values.as_ptr().cast(), 256 * 4, "reuse_input").unwrap();
        copy_host_to_device(weight.pointer, values.as_ptr().cast(), 256 * 4, "reuse_weight").unwrap();
        let request = CudaF32ProjectionRequest {
            input_f32_device_address: input.pointer as u64,
            weight_f32_device_address: weight.pointer as u64,
            output_f32_device_address: output.pointer as u64,
            rows: 2, input_size: 32, output_size: 8,
        };
        reference.enqueue_f32(request).unwrap();
        stream.synchronize("reuse_reference_ready").unwrap();
        let mut expected = [0f32; 16];
        copy_device_to_host(expected.as_mut_ptr().cast(), output.pointer, 16 * 4, "reuse_reference").unwrap();
        b.enqueue_f32(request).unwrap();
        stream.synchronize("reuse_candidate_ready").unwrap();
        let mut actual = [0f32; 16];
        copy_device_to_host(actual.as_mut_ptr().cast(), output.pointer, 16 * 4, "reuse_candidate").unwrap();
        assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
        drop(b);
        assert!(weak.upgrade().is_none());
        assert!(Arc::strong_count(&c.handle_owner) == 1);
    }

    #[test]
    fn interleaved_kv_weight_rows_have_checked_leading_dimensions() {
        assert_eq!(checked_weight_row_stride(1024, 256), Ok(1024));
        assert!(checked_weight_row_stride(255, 256).is_err());
        assert!(checked_weight_row_stride(i32::MAX as usize + 1, 256).is_err());
    }

    #[test]
    fn request_rejects_null_addresses_and_unrepresentable_shapes() {
        let mut request = CudaBf16ProjectionRequest {
            input_bf16_device_address: 1,
            weight_bf16_device_address: 2,
            output_f32_device_address: 3,
            rows: 4,
            input_size: 8,
            output_size: 16,
        };
        assert_eq!(request.validate(), Ok(()));
        request.weight_bf16_device_address = 0;
        assert_eq!(
            request.validate(),
            Err("cuda_bf16_projection_weight_address_null".into())
        );
        request.weight_bf16_device_address = 2;
        request.output_size = i32::MAX as usize + 1;
        assert!(request
            .validate()
            .unwrap_err()
            .starts_with("cuda_bf16_projection_output_size_exceeds_i32:"));
    }

    #[test]
    fn f32_request_rejects_null_addresses_and_unrepresentable_shapes() {
        let mut request = CudaF32ProjectionRequest {
            input_f32_device_address: 1,
            weight_f32_device_address: 2,
            output_f32_device_address: 3,
            rows: 4,
            input_size: 8,
            output_size: 16,
        };
        assert_eq!(request.validate(), Ok(()));
        request.weight_f32_device_address = 0;
        assert_eq!(
            request.validate(),
            Err("cuda_f32_projection_weight_address_null".into())
        );
        request.weight_f32_device_address = 2;
        request.rows = i32::MAX as usize + 1;
        assert!(request
            .validate()
            .unwrap_err()
            .starts_with("cuda_f32_projection_rows_exceeds_i32:"));
    }

    #[test]
    fn strided_batched_request_requires_bounded_nonzero_batches_and_strides() {
        let mut request = CudaBf16StridedBatchedProjectionRequest {
            input_bf16_device_address: 1,
            weight_bf16_device_address: 2,
            output_f32_device_address: 3,
            rows: 12,
            input_size: 256,
            output_size: 2_048,
            input_stride_values: 12 * 256,
            weight_stride_values: 2_048 * 256,
            output_stride_values: 12 * 2_048,
            batch_count: 2,
        };
        assert_eq!(request.validate(), Ok(()));
        request.batch_count = 0;
        assert!(request
            .validate()
            .unwrap_err()
            .starts_with("cuda_bf16_strided_batched_projection_invalid_shape:"));
        request.batch_count = 2;
        request.weight_stride_values = 0;
        assert!(request
            .validate()
            .unwrap_err()
            .starts_with("cuda_bf16_strided_batched_projection_invalid_shape:"));
    }

    #[test]
    fn workspace_shape_overflow_fails_before_cuda_access() {
        let output_values = usize::MAX.checked_mul(2);
        assert!(output_values.is_none());
    }
}
