//! Dense projection path for large Q4 prompt matrices.
//!
//! The default path reuses one transient F32 weight stage serially on the
//! owning model stream. A bounded, explicitly armed prompt-only cache can keep
//! immutable expanded sources across prompt tiles. Packed Q4 remains the
//! source of truth and decode continues to use the direct packed kernels.

use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode, CudaNvrtcModule};
use crate::cuda_session_stream::{synchronize_cuda_device, CudaSessionEvent, CudaSessionStream};
use crate::qwen35_block_tail_runtime::{
    allocate, copy_device_to_host, open_first, symbol, DeviceAllocation,
};
use libc::{c_int, c_uint, c_void};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const SOURCE: &str = include_str!("../kernels/q4_k_dequant_rows_f32.cu");
const F32_DEQUANT_SYMBOL: &str = "lokai_q4_k_dequant_rows_f32";
const BF16_DEQUANT_SYMBOL: &str = "lokai_q4_k_dequant_rows_bf16";
const K_F32_DEQUANT_SYMBOL: &str = "lokai_k_dequant_rows_f32";
const K_BF16_DEQUANT_SYMBOL: &str = "lokai_k_dequant_rows_bf16";
const F32_TO_BF16_SYMBOL: &str = "lokai_q4_f32_rows_to_bf16";
const THREADS: u32 = 256;
const MAX_GRID_X: u64 = 32_768;
const RESIDENT_SOURCE_ALIGNMENT: usize = 256;
const CUBLAS_DEFAULT_MATH: c_int = 0;
const CUBLAS_PEDANTIC_MATH: c_int = 2;
const CUBLAS_TF32_TENSOR_OP_MATH: c_int = 3;

type CudaStream = *mut c_void;
type CudaFunction = *mut c_void;
type CublasHandle = *mut c_void;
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
type CudaStreamSynchronize = unsafe extern "C" fn(CudaStream) -> c_int;
type CublasCreate = unsafe extern "C" fn(*mut CublasHandle) -> c_int;
type CublasSetStream = unsafe extern "C" fn(CublasHandle, CudaStream) -> c_int;
type CublasSetMathMode = unsafe extern "C" fn(CublasHandle, c_int) -> c_int;
type CublasSgemm = unsafe extern "C" fn(
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    *const c_void,
    c_int,
    *const c_void,
    *mut c_void,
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

#[derive(Clone, Copy)]
struct RuntimeApi {
    _driver: usize,
    _runtime: usize,
    _cublas: usize,
    launch_kernel: CuLaunchKernel,
    stream_synchronize: CudaStreamSynchronize,
    cublas_create: CublasCreate,
    cublas_set_stream: CublasSetStream,
    cublas_set_math_mode: CublasSetMathMode,
    cublas_sgemm: CublasSgemm,
    cublas_gemm_ex: CublasGemmEx,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

static API: OnceLock<Result<RuntimeApi, String>> = OnceLock::new();
static CUBLAS_HANDLE: OnceLock<Result<Mutex<usize>, String>> = OnceLock::new();

pub struct CudaQ4LargeBatchProjectionWorkspace {
    api: RuntimeApi,
    module: CudaNvrtcModule,
    f32_dequant_function: usize,
    bf16_dequant_function: usize,
    k_f32_dequant_function: usize,
    k_bf16_dequant_function: usize,
    f32_to_bf16_function: usize,
    stage: Option<DeviceAllocation>,
    capacity_values: usize,
    stage_value_bytes: usize,
    bf16_input_stage: Option<DeviceAllocation>,
    bf16_input_capacity_values: usize,
    allocation_count: u64,
    allocation_bytes: u64,
    allocation_us: u64,
    execution_count: u64,
    prompt_plans: crate::bf16_prompt_plan::PromptPlans,
    planned_gemm_count: u64,
    resident_arena: Option<DeviceAllocation>,
    resident_capacity_bytes: usize,
    resident_write_offset: usize,
    resident_source_lease_identity: [u8; 32],
    resident_sources: HashMap<ExpandedSourceKey, ExpandedSourceStage>,
    resident_bytes: usize,
    resident_generation: u64,
    resident_reset_count: u64,
    resident_lease_change_count: u64,
    resident_hit_count: u64,
    resident_miss_count: u64,
    resident_eviction_count: u64,
    resident_unavailable_for: Option<(usize, [u8; 32])>,
    resident_allocation_fallback_count: u64,
    completion_event: CudaSessionEvent,
    completion_pending: bool,
    completion_wait_count: u64,
    completion_record_count: u64,
    completion_sync_count: u64,
    input_sync_count: u64,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct ExpandedSourceKey {
    payload_device_address: u64,
    weight_rows: usize,
    weight_cols: usize,
    value_bytes: u8,
    format_id: u8,
    semantic_role: &'static str,
    semantic_layer_index: Option<usize>,
}

#[derive(Clone, Copy)]
struct ExpandedSourceStage {
    offset_bytes: usize,
    pending_stream_address: Option<u64>,
}

unsafe impl Send for CudaQ4LargeBatchProjectionWorkspace {}

#[derive(Clone, Copy, Debug)]
pub struct CudaQ4LargeBatchProjectionRequest {
    pub payload_device_address: u64,
    pub input_device_address: u64,
    pub output_device_address: u64,
    pub batch_rows: usize,
    pub weight_rows: usize,
    pub weight_cols: usize,
    pub stream_address: u64,
    pub source_lease_identity: [u8; 32],
    pub semantic_role: &'static str,
    pub semantic_layer_index: Option<usize>,
    pub label: &'static str,
}

#[derive(Clone, Debug)]
pub struct CudaQ4LargeBatchProjectionReceipt {
    pub kernel_launch_count: u64,
    pub completion_deferred_to_caller: bool,
    pub receipt: Value,
}

impl CudaQ4LargeBatchProjectionWorkspace {
    pub fn bind(architecture: &str) -> Result<Self, String> {
        let api = runtime_api()?;
        let module = bind_bundled_cuda_module(
            "q4_large_batch_dequant_f32_v1",
            "q4_k_dequant_rows_f32.cu",
            architecture,
            SOURCE,
            CudaNvrtcMathMode::Strict,
        )?;
        let f32_dequant_function = module.required_function(F32_DEQUANT_SYMBOL)?;
        let bf16_dequant_function = module.required_function(BF16_DEQUANT_SYMBOL)?;
        let k_f32_dequant_function = module.required_function(K_F32_DEQUANT_SYMBOL)?;
        let k_bf16_dequant_function = module.required_function(K_BF16_DEQUANT_SYMBOL)?;
        let f32_to_bf16_function = module.required_function(F32_TO_BF16_SYMBOL)?;
        let completion_event = CudaSessionEvent::create("q4_large_batch_projection.completion.v1")?;
        Ok(Self {
            api,
            module,
            f32_dequant_function,
            bf16_dequant_function,
            k_f32_dequant_function,
            k_bf16_dequant_function,
            f32_to_bf16_function,
            stage: None,
            capacity_values: 0,
            stage_value_bytes: 0,
            bf16_input_stage: None,
            bf16_input_capacity_values: 0,
            allocation_count: 0,
            allocation_bytes: 0,
            allocation_us: 0,
            execution_count: 0,
            prompt_plans: crate::bf16_prompt_plan::PromptPlans::from_env()?,
            planned_gemm_count: 0,
            resident_arena: None,
            resident_capacity_bytes: 0,
            resident_write_offset: 0,
            resident_source_lease_identity: [0; 32],
            resident_sources: HashMap::new(),
            resident_bytes: 0,
            resident_generation: 0,
            resident_reset_count: 0,
            resident_lease_change_count: 0,
            resident_hit_count: 0,
            resident_miss_count: 0,
            resident_eviction_count: 0,
            resident_unavailable_for: None,
            resident_allocation_fallback_count: 0,
            completion_event,
            completion_pending: false,
            completion_wait_count: 0,
            completion_record_count: 0,
            completion_sync_count: 0,
            input_sync_count: 0,
        })
    }

    pub fn execute(
        &mut self,
        request: CudaQ4LargeBatchProjectionRequest,
    ) -> Result<CudaQ4LargeBatchProjectionReceipt, String> {
        self.execute_k(request, 4)
    }

    pub fn execute_k(
        &mut self,
        request: CudaQ4LargeBatchProjectionRequest,
        format_id: u32,
    ) -> Result<CudaQ4LargeBatchProjectionReceipt, String> {
        if !matches!(format_id, 2..=7 | 40 | 41 | 50 | 80) {
            return Err(format!(
                "k_large_batch_projection_format_invalid:{}:{format_id}",
                request.label
            ));
        }
        let block_values = match format_id {
            2 => 64,
            40 | 41 | 50 | 80 => 32,
            _ => 256,
        };
        validate_request(request, block_values)?;
        let borrowed_stream = CudaSessionStream::borrow_address(
            request.stream_address,
            "q4_large_batch_projection.borrowed_execution.v1",
        )?;
        let dependency_started = Instant::now();
        if self.completion_pending {
            // One workspace is shared by every projection stream. Keep its
            // staging reuse ordered on the GPU instead of synchronizing the CPU.
            self.completion_event
                .wait(&borrowed_stream, "q4_large_batch_stage_reuse")?;
            self.completion_wait_count = self.completion_wait_count.saturating_add(1);
            self.completion_pending = false;
        }
        let dependency_enqueue_us = dependency_started.elapsed().as_micros() as u64;
        let bf16_role_filter =
            std::env::var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16_ROLES").unwrap_or_default();
        let bf16_requested = if format_id == 2 {
            match std::env::var("LOKAI_QWEN4EXP_CUDA_Q2_LARGE_BATCH_BF16") {
                Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
                Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
                Ok(value) => {
                    return Err(format!(
                        "q2_large_batch_bf16_setting_invalid:{}:{value}",
                        request.label
                    ))
                }
                Err(std::env::VarError::NotPresent) => false,
                Err(error) => {
                    return Err(format!(
                        "q2_large_batch_bf16_setting_error:{}:{error}",
                        request.label
                    ))
                }
            }
        } else if format_id == 80 {
            match std::env::var("LOKAI_QWEN4EXP_CUDA_Q8_LARGE_BATCH_BF16") {
                Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
                Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
                Ok(value) => {
                    return Err(format!(
                        "q8_large_batch_bf16_setting_invalid:{}:{value}",
                        request.label
                    ))
                }
                Err(std::env::VarError::NotPresent) => false,
                Err(error) => {
                    return Err(format!(
                        "q8_large_batch_bf16_setting_error:{}:{error}",
                        request.label
                    ))
                }
            }
        } else {
            q4_large_batch_bf16_requested(request.label, &bf16_role_filter)
        };
        let stage_value_bytes = if bf16_requested {
            std::mem::size_of::<u16>()
        } else {
            std::mem::size_of::<f32>()
        };
        let completion_sync_setting = if format_id == 80 {
            std::env::var("LOKAI_QWEN4EXP_CUDA_Q8_LARGE_BATCH_COMPLETION_SYNC_CANARY")
        } else {
            std::env::var("LOKAI_QWEN4EXP_CUDA_K_LARGE_BATCH_COMPLETION_SYNC_CANARY")
        };
        let completion_sync_requested = match completion_sync_setting {
            Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
            Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
            Ok(value) => {
                return Err(format!(
                    "k_large_batch_completion_sync_setting_invalid:{}:{value}",
                    request.label
                ))
            }
            Err(std::env::VarError::NotPresent) => false,
            Err(error) => {
                return Err(format!(
                    "k_large_batch_completion_sync_setting_error:{}:{error}",
                    request.label
                ))
            }
        };
        let input_sync_setting = if format_id == 80 {
            std::env::var("LOKAI_QWEN4EXP_CUDA_Q8_LARGE_BATCH_INPUT_SYNC_CANARY")
        } else {
            std::env::var("LOKAI_QWEN4EXP_CUDA_K_LARGE_BATCH_INPUT_SYNC_CANARY")
        };
        let input_sync_requested = match input_sync_setting {
            Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
            Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
            Ok(value) => {
                return Err(format!(
                    "k_large_batch_input_sync_setting_invalid:{}:{value}",
                    request.label
                ))
            }
            Err(std::env::VarError::NotPresent) => false,
            Err(error) => {
                return Err(format!(
                    "k_large_batch_input_sync_setting_error:{}:{error}",
                    request.label
                ))
            }
        };
        if input_sync_requested {
            // Diagnostic only: localize a missing producer dependency before
            // replacing this global boundary with an event-scoped handoff.
            synchronize_cuda_device("q8_large_batch_input_ready_diagnostic")?;
            self.input_sync_count = self.input_sync_count.saturating_add(1);
        }
        let weight_values = request
            .weight_rows
            .checked_mul(request.weight_cols)
            .ok_or_else(|| format!("q4_large_batch_weight_values_overflow:{}", request.label))?;
        let weight_bytes = weight_values
            .checked_mul(stage_value_bytes)
            .ok_or_else(|| format!("q4_large_batch_weight_bytes_overflow:{}", request.label))?;
        let resident_limit_bytes = expanded_source_cache_limit_bytes();
        let semantic_source_bound =
            request.semantic_role != "unknown" && request.semantic_layer_index.is_some();
        let resident_key = ExpandedSourceKey {
            payload_device_address: if semantic_source_bound {
                0
            } else {
                request.payload_device_address
            },
            weight_rows: request.weight_rows,
            weight_cols: request.weight_cols,
            value_bytes: stage_value_bytes as u8,
            format_id: format_id as u8,
            semantic_role: request.semantic_role,
            semantic_layer_index: request.semantic_layer_index,
        };
        let source_lease_bound = request.source_lease_identity != [0; 32];
        let resident_eligible = resident_limit_bytes >= weight_bytes && source_lease_bound;
        let mut expanded_source_cache_hit = false;
        let mut expanded_source_cache_admitted = false;
        let resident_available = resident_eligible
            && self.ensure_resident_arena(
                resident_limit_bytes,
                request.source_lease_identity,
                request.stream_address,
                request.label,
            )?;
        let stage_pointer = if resident_available {
            if let Some(stage) = self.resident_sources.get(&resident_key).copied() {
                if let Some(ready_stream_address) = stage.pending_stream_address {
                    if ready_stream_address != request.stream_address {
                        let status = unsafe {
                            (self.api.stream_synchronize)(
                                ready_stream_address as usize as CudaStream,
                            )
                        };
                        if status != 0 {
                            return Err(format!(
                                "q4_large_batch_resident_source_ready_failed:{status}:{}",
                                request.label
                            ));
                        }
                        if let Some(source) = self.resident_sources.get_mut(&resident_key) {
                            source.pending_stream_address = None;
                        }
                    }
                }
                self.resident_hit_count = self.resident_hit_count.saturating_add(1);
                expanded_source_cache_hit = true;
                expanded_source_cache_admitted = true;
                self.resident_pointer(stage.offset_bytes, request.label)?
            } else {
                self.resident_miss_count = self.resident_miss_count.saturating_add(1);
                if begins_prompt_block(request.label) && !self.resident_sources.is_empty() {
                    self.reset_resident_generation(request.stream_address, request.label)?;
                }
                let offset = align_up_resident(self.resident_write_offset)?;
                let end = offset.checked_add(weight_bytes).ok_or_else(|| {
                    format!("q4_large_batch_resident_offset_overflow:{}", request.label)
                })?;
                if end <= self.resident_capacity_bytes {
                    let pointer = self.resident_pointer(offset, request.label)?;
                    self.resident_write_offset = end;
                    self.resident_bytes = self.resident_bytes.saturating_add(weight_bytes);
                    self.resident_sources.insert(
                        resident_key,
                        ExpandedSourceStage {
                            offset_bytes: offset,
                            pending_stream_address: Some(request.stream_address),
                        },
                    );
                    expanded_source_cache_admitted = true;
                    pointer
                } else {
                    self.ensure_stage(
                        weight_values,
                        stage_value_bytes,
                        request.stream_address,
                        request.label,
                    )?;
                    self.stage
                        .as_ref()
                        .ok_or_else(|| format!("q4_large_batch_stage_missing:{}", request.label))?
                        .pointer
                }
            }
        } else {
            self.ensure_stage(
                weight_values,
                stage_value_bytes,
                request.stream_address,
                request.label,
            )?;
            self.stage
                .as_ref()
                .ok_or_else(|| format!("q4_large_batch_stage_missing:{}", request.label))?
                .pointer
        };

        let dequant_started = Instant::now();
        let blocks =
            ((weight_values as u64).div_ceil(u64::from(THREADS))).clamp(1, MAX_GRID_X) as c_uint;
        let stream = request.stream_address as usize as CudaStream;
        if !expanded_source_cache_hit {
            let mut payload = request.payload_device_address as usize as *const u8;
            let mut output = stage_pointer;
            let mut rows = request.weight_rows as u64;
            let mut cols = request.weight_cols as u64;
            let mut kernel_format_id = format_id;
            let mut arguments = [
                (&mut payload as *mut *const u8).cast::<c_void>(),
                (&mut output as *mut *mut c_void).cast::<c_void>(),
                (&mut rows as *mut u64).cast::<c_void>(),
                (&mut cols as *mut u64).cast::<c_void>(),
                (&mut kernel_format_id as *mut u32).cast::<c_void>(),
            ];
            let status = unsafe {
                (self.api.launch_kernel)(
                    if format_id == 4 && bf16_requested {
                        self.bf16_dequant_function
                    } else if format_id == 4 {
                        self.f32_dequant_function
                    } else if bf16_requested {
                        self.k_bf16_dequant_function
                    } else {
                        self.k_f32_dequant_function
                    } as CudaFunction,
                    blocks,
                    1,
                    1,
                    THREADS,
                    1,
                    1,
                    0,
                    stream,
                    arguments.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if status != 0 {
                return Err(format!(
                    "q4_large_batch_dequant_launch_failed:{}:status={status}",
                    request.label
                ));
            }
        }
        let dequant_enqueue_us = dequant_started.elapsed().as_micros() as u64;

        let input_convert_started = Instant::now();
        let input_values = request
            .batch_rows
            .checked_mul(request.weight_cols)
            .ok_or_else(|| format!("q4_large_batch_input_values_overflow:{}", request.label))?;
        let input_pointer = if bf16_requested {
            self.ensure_bf16_input_stage(input_values, request.stream_address, request.label)?;
            let input_stage = self.bf16_input_stage.as_ref().ok_or_else(|| {
                format!("q4_large_batch_bf16_input_stage_missing:{}", request.label)
            })?;
            let mut input = request.input_device_address as usize as *const f32;
            let mut output = input_stage.pointer.cast::<u16>();
            let mut values = input_values as u64;
            let mut arguments = [
                (&mut input as *mut *const f32).cast::<c_void>(),
                (&mut output as *mut *mut u16).cast::<c_void>(),
                (&mut values as *mut u64).cast::<c_void>(),
            ];
            let blocks =
                ((input_values as u64).div_ceil(u64::from(THREADS))).clamp(1, MAX_GRID_X) as c_uint;
            let status = unsafe {
                (self.api.launch_kernel)(
                    self.f32_to_bf16_function as CudaFunction,
                    blocks,
                    1,
                    1,
                    THREADS,
                    1,
                    1,
                    0,
                    stream,
                    arguments.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if status != 0 {
                return Err(format!(
                    "q4_large_batch_input_bf16_launch_failed:{}:status={status}",
                    request.label
                ));
            }
            input_stage.pointer.cast::<c_void>()
        } else {
            request.input_device_address as usize as *mut c_void
        };
        let input_convert_enqueue_us = input_convert_started.elapsed().as_micros() as u64;

        let gemm_started = Instant::now();
        let tf32_role_filter =
            std::env::var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_TF32_ROLES").unwrap_or_default();
        let tf32_requested = q4_large_batch_tf32_requested(request.label, &tf32_role_filter);
        let pedantic_requested = q4_large_batch_pedantic_requested();
        if bf16_requested && (tf32_requested || pedantic_requested) {
            return Err(format!(
                "q4_large_batch_bf16_f32_math_mode_mutually_exclusive:{}",
                request.label
            ));
        }
        if tf32_requested && pedantic_requested {
            return Err(format!(
                "q4_large_batch_tf32_pedantic_mutually_exclusive:{}",
                request.label
            ));
        }
        // Use the same reduction policy as direct BF16 projections. The
        // expanded Q8 keys and values must not change with the tile budget.
        let bf16 = crate::bf16_projection_runtime::CudaBf16ProjectionRequest {
            input_bf16_device_address: input_pointer as usize as u64,
            weight_bf16_device_address: stage_pointer as usize as u64,
            output_f32_device_address: request.output_device_address,
            input_size: request.weight_cols,
            output_size: request.weight_rows,
            rows: request.batch_rows,
        };
        let planned = bf16_requested && self.prompt_plans.eligible(&bf16);
        if planned {
            self.prompt_plans.submit(bf16, request.stream_address)?;
            self.planned_gemm_count = self.planned_gemm_count.saturating_add(1);
        } else {
            let handle_lock = cublas_handle(self.api)?;
            let handle_guard = handle_lock
                .lock()
                .map_err(|_| format!("q4_large_batch_cublas_lock_failed:{}", request.label))?;
            let handle = *handle_guard as CublasHandle;
            let status = unsafe { (self.api.cublas_set_stream)(handle, stream) };
            if status != 0 {
                return Err(format!(
                    "q4_large_batch_cublas_set_stream_failed:{}:status={status}",
                    request.label
                ));
            }
            let math_mode = if pedantic_requested {
                CUBLAS_PEDANTIC_MATH
            } else if tf32_requested {
                CUBLAS_TF32_TENSOR_OP_MATH
            } else {
                CUBLAS_DEFAULT_MATH
            };
            let status = unsafe { (self.api.cublas_set_math_mode)(handle, math_mode) };
            if status != 0 {
                return Err(format!(
                    "q4_large_batch_cublas_math_mode_failed:{}:status={status}",
                    request.label
                ));
            }
            if bf16_requested {
                launch_bf16_gemm(
                    self.api,
                    handle,
                    input_pointer.cast_const(),
                    stage_pointer.cast_const(),
                    request.output_device_address as usize as *mut c_void,
                    request.batch_rows,
                    request.weight_cols,
                    request.weight_rows,
                    request.label,
                )?;
            } else {
                launch_f32_gemm(
                    self.api,
                    handle,
                    input_pointer.cast_const(),
                    stage_pointer.cast_const(),
                    request.output_device_address as usize as *mut c_void,
                    request.batch_rows,
                    request.weight_cols,
                    request.weight_rows,
                    request.label,
                )?;
            }
        }
        let numeric_probe =
            if format_id == 4 && !bf16_requested && q4_large_batch_numeric_probe_requested(request)
            {
                Some(run_q4_large_batch_numeric_probe(
                    self.api,
                    stream,
                    request,
                    stage_pointer,
                )?)
            } else {
                None
            };
        let gemm_enqueue_us = gemm_started.elapsed().as_micros() as u64;
        let completion_started = Instant::now();
        self.completion_event
            .record(&borrowed_stream, "q4_large_batch_projection_complete")?;
        self.completion_record_count = self.completion_record_count.saturating_add(1);
        if completion_sync_requested {
            let status = unsafe { (self.api.stream_synchronize)(stream) };
            if status != 0 {
                return Err(format!(
                    "k_large_batch_completion_sync_failed:{status}:{}",
                    request.label
                ));
            }
            self.completion_pending = false;
            self.completion_sync_count = self.completion_sync_count.saturating_add(1);
        } else {
            self.completion_pending = true;
        }
        let completion_enqueue_us = completion_started.elapsed().as_micros() as u64;
        self.execution_count = self.execution_count.saturating_add(1);
        let cublas_math_mode_label = if pedantic_requested {
            "pedantic_math"
        } else if tf32_requested {
            "tf32_tensor_op_math"
        } else {
            "default_math"
        };

        let mut receipt = json!({
            "schema_version": "lokai.cuda.q4_large_batch_projection.v1",
            "owner": "lokai_backend_cuda::q4_large_batch_projection",
            "backend": if planned {
                "packed_k_device_dequant_bf16_then_cublaslt_nonsplit_f32_accum"
            } else if bf16_requested {
                "packed_k_device_dequant_bf16_then_cublas_gemm_ex_f32_accum"
            } else {
                "packed_k_device_dequant_f32_then_cublas_sgemm"
            },
            "format_id": format_id,
            "label": request.label,
            "batch_rows": request.batch_rows,
            "weight_rows": request.weight_rows,
            "weight_cols": request.weight_cols,
            "weight_values": weight_values,
            "stage_capacity_values": self.capacity_values,
            "allocation_count": self.allocation_count,
            "allocation_bytes": self.allocation_bytes,
            "allocation_us": self.allocation_us,
            "execution_count": self.execution_count,
            "dequant_grid_x": blocks,
            "dequant_threads": THREADS,
            "dequant_enqueue_us": dequant_enqueue_us,
            "dequant_performed": !expanded_source_cache_hit,
            "gemm_enqueue_us": gemm_enqueue_us,
            "cublas_math_mode": cublas_math_mode_label,
            "tf32_requested": tf32_requested,
            "tf32_role_filter": tf32_role_filter,
            "stream_ordered_stage_reuse": true,
            "expanded_source_cache_enabled": resident_limit_bytes > 0,
            "expanded_source_cache_source_lease_bound": source_lease_bound,
            "expanded_source_cache_eligible": resident_eligible,
            "expanded_source_cache_admitted": expanded_source_cache_admitted,
            "expanded_source_cache_hit": expanded_source_cache_hit,
            "expanded_source_cache_limit_bytes": resident_limit_bytes,
            "expanded_source_cache_capacity_bytes": self.resident_capacity_bytes,
            "expanded_source_cache_resident_bytes": self.resident_bytes,
            "expanded_source_cache_write_offset": self.resident_write_offset,
            "expanded_source_cache_resident_count": self.resident_sources.len(),
            "expanded_source_cache_generation": self.resident_generation,
            "expanded_source_cache_reset_count": self.resident_reset_count,
            "expanded_source_cache_lease_change_count": self.resident_lease_change_count,
            "expanded_source_cache_hit_count": self.resident_hit_count,
            "expanded_source_cache_miss_count": self.resident_miss_count,
            "expanded_source_cache_eviction_count": self.resident_eviction_count,
            "torch_used": false,
            "python_hotpath_crossings": 0,
        });
        let receipt_fields = receipt
            .as_object_mut()
            .ok_or_else(|| format!("q4_large_batch_receipt_not_object:{}", request.label))?;
        receipt_fields.insert(
            "expanded_source_cache_allocation_fallback_count".to_string(),
            self.resident_allocation_fallback_count.into(),
        );
        receipt_fields.insert("semantic_role".to_string(), request.semantic_role.into());
        receipt_fields.insert(
            "semantic_layer_index".to_string(),
            json!(request.semantic_layer_index),
        );
        receipt_fields.insert(
            "expanded_source_cache_semantic_source_bound".to_string(),
            semantic_source_bound.into(),
        );
        receipt_fields.insert(
            "dependency_enqueue_us".to_string(),
            dependency_enqueue_us.into(),
        );
        receipt_fields.insert(
            "completion_enqueue_us".to_string(),
            completion_enqueue_us.into(),
        );
        receipt_fields.insert(
            "completion_wait_count".to_string(),
            self.completion_wait_count.into(),
        );
        receipt_fields.insert(
            "completion_record_count".to_string(),
            self.completion_record_count.into(),
        );
        receipt_fields.insert(
            "completion_sync_requested".to_string(),
            completion_sync_requested.into(),
        );
        receipt_fields.insert(
            "completion_sync_count".to_string(),
            self.completion_sync_count.into(),
        );
        receipt_fields.insert(
            "input_sync_requested".to_string(),
            input_sync_requested.into(),
        );
        receipt_fields.insert("input_sync_count".to_string(), self.input_sync_count.into());
        receipt_fields.insert(
            "completion_deferred_to_caller".to_string(),
            (!completion_sync_requested).into(),
        );
        receipt_fields.insert("stage_value_bytes".to_string(), stage_value_bytes.into());
        receipt_fields.insert(
            "bf16_input_capacity_values".to_string(),
            self.bf16_input_capacity_values.into(),
        );
        receipt_fields.insert(
            "input_convert_enqueue_us".to_string(),
            input_convert_enqueue_us.into(),
        );
        receipt_fields.insert(
            "input_bf16_conversion_performed".to_string(),
            bf16_requested.into(),
        );
        receipt_fields.insert("bf16_requested".to_string(), bf16_requested.into());
        receipt_fields.insert("bf16_role_filter".to_string(), bf16_role_filter.into());
        receipt_fields.insert("pedantic_requested".to_string(), pedantic_requested.into());
        receipt_fields.insert(
            "numeric_probe".to_string(),
            numeric_probe.unwrap_or(Value::Null),
        );

        Ok(CudaQ4LargeBatchProjectionReceipt {
            kernel_launch_count: (if expanded_source_cache_hit { 1 } else { 2 })
                + u64::from(bf16_requested),
            completion_deferred_to_caller: !completion_sync_requested,
            receipt,
        })
    }

    fn ensure_resident_arena(
        &mut self,
        limit_bytes: usize,
        source_lease_identity: [u8; 32],
        stream_address: u64,
        label: &str,
    ) -> Result<bool, String> {
        if self.resident_unavailable_for == Some((limit_bytes, source_lease_identity)) {
            return Ok(false);
        }
        if self.resident_arena.is_some() && self.resident_capacity_bytes == limit_bytes {
            if self.resident_source_lease_identity == source_lease_identity {
                return Ok(true);
            }
            let status =
                unsafe { (self.api.stream_synchronize)(stream_address as usize as CudaStream) };
            if status != 0 {
                return Err(format!(
                    "q4_large_batch_resident_lease_change_sync_failed:{label}:status={status}"
                ));
            }
            self.resident_eviction_count = self
                .resident_eviction_count
                .saturating_add(self.resident_sources.len() as u64);
            self.resident_sources.clear();
            self.resident_bytes = 0;
            self.resident_write_offset = 0;
            self.resident_source_lease_identity = source_lease_identity;
            self.resident_generation = self.resident_generation.saturating_add(1);
            self.resident_reset_count = self.resident_reset_count.saturating_add(1);
            self.resident_lease_change_count = self.resident_lease_change_count.saturating_add(1);
            return Ok(true);
        }
        if self.resident_arena.is_some() {
            let status =
                unsafe { (self.api.stream_synchronize)(stream_address as usize as CudaStream) };
            if status != 0 {
                return Err(format!(
                    "q4_large_batch_resident_resize_sync_failed:{label}:status={status}"
                ));
            }
        }
        // This optional cache must not require both old and new arenas to fit.
        // The stream fence above retires all readers before the old arena drops.
        self.resident_eviction_count = self
            .resident_eviction_count
            .saturating_add(self.resident_sources.len() as u64);
        self.resident_arena = None;
        self.resident_capacity_bytes = 0;
        self.resident_sources.clear();
        self.resident_bytes = 0;
        self.resident_write_offset = 0;
        let started = Instant::now();
        let arena = optional_cache_allocation(allocate(
            limit_bytes,
            &format!("{label}.q4_large_batch_resident_arena"),
        ))?;
        self.allocation_us = self
            .allocation_us
            .saturating_add(started.elapsed().as_micros() as u64);
        let Some(arena) = arena else {
            self.resident_unavailable_for = Some((limit_bytes, source_lease_identity));
            self.resident_allocation_fallback_count =
                self.resident_allocation_fallback_count.saturating_add(1);
            return Ok(false);
        };
        self.resident_unavailable_for = None;
        self.allocation_count = self.allocation_count.saturating_add(1);
        self.allocation_bytes = self.allocation_bytes.saturating_add(limit_bytes as u64);
        self.resident_arena = Some(arena);
        self.resident_capacity_bytes = limit_bytes;
        self.resident_write_offset = 0;
        self.resident_source_lease_identity = source_lease_identity;
        self.resident_sources.clear();
        self.resident_bytes = 0;
        self.resident_generation = self.resident_generation.saturating_add(1);
        Ok(true)
    }

    fn reset_resident_generation(
        &mut self,
        stream_address: u64,
        label: &str,
    ) -> Result<(), String> {
        let status =
            unsafe { (self.api.stream_synchronize)(stream_address as usize as CudaStream) };
        if status != 0 {
            return Err(format!(
                "q4_large_batch_resident_reset_sync_failed:{label}:status={status}"
            ));
        }
        self.resident_eviction_count = self
            .resident_eviction_count
            .saturating_add(self.resident_sources.len() as u64);
        self.resident_sources.clear();
        self.resident_bytes = 0;
        self.resident_write_offset = 0;
        self.resident_generation = self.resident_generation.saturating_add(1);
        self.resident_reset_count = self.resident_reset_count.saturating_add(1);
        Ok(())
    }

    fn resident_pointer(&self, offset_bytes: usize, label: &str) -> Result<*mut c_void, String> {
        let arena = self
            .resident_arena
            .as_ref()
            .ok_or_else(|| format!("q4_large_batch_resident_arena_missing:{label}"))?;
        if offset_bytes >= arena.bytes {
            return Err(format!(
                "q4_large_batch_resident_offset_out_of_range:{label}:{offset_bytes}>={}",
                arena.bytes
            ));
        }
        Ok(unsafe {
            arena
                .pointer
                .cast::<u8>()
                .add(offset_bytes)
                .cast::<c_void>()
        })
    }

    fn ensure_stage(
        &mut self,
        required_values: usize,
        value_bytes: usize,
        stream_address: u64,
        label: &str,
    ) -> Result<(), String> {
        if self.stage.is_some()
            && self.capacity_values >= required_values
            && self.stage_value_bytes == value_bytes
        {
            return Ok(());
        }
        if self.stage.is_some() {
            let status =
                unsafe { (self.api.stream_synchronize)(stream_address as usize as CudaStream) };
            if status != 0 {
                return Err(format!(
                    "q4_large_batch_stage_resize_sync_failed:{label}:status={status}"
                ));
            }
            self.stage = None;
            self.capacity_values = 0;
            self.stage_value_bytes = 0;
        }
        let bytes = required_values
            .checked_mul(value_bytes)
            .ok_or_else(|| format!("q4_large_batch_stage_bytes_overflow:{label}"))?;
        let started = Instant::now();
        let allocation = allocate(
            bytes,
            &format!("{label}.q4_large_batch_{value_bytes}byte_stage"),
        )?;
        self.allocation_us = self
            .allocation_us
            .saturating_add(started.elapsed().as_micros() as u64);
        self.allocation_count = self.allocation_count.saturating_add(1);
        self.allocation_bytes = self.allocation_bytes.saturating_add(bytes as u64);
        self.capacity_values = required_values;
        self.stage_value_bytes = value_bytes;
        self.stage = Some(allocation);
        Ok(())
    }

    fn ensure_bf16_input_stage(
        &mut self,
        required_values: usize,
        stream_address: u64,
        label: &str,
    ) -> Result<(), String> {
        if self.bf16_input_stage.is_some() && self.bf16_input_capacity_values >= required_values {
            return Ok(());
        }
        if self.bf16_input_stage.is_some() {
            let status =
                unsafe { (self.api.stream_synchronize)(stream_address as usize as CudaStream) };
            if status != 0 {
                return Err(format!(
                    "q4_large_batch_bf16_input_resize_sync_failed:{label}:status={status}"
                ));
            }
            self.bf16_input_stage = None;
            self.bf16_input_capacity_values = 0;
        }
        let bytes = required_values
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| format!("q4_large_batch_bf16_input_bytes_overflow:{label}"))?;
        let started = Instant::now();
        let allocation = allocate(bytes, &format!("{label}.q4_large_batch_bf16_input"))?;
        self.allocation_us = self
            .allocation_us
            .saturating_add(started.elapsed().as_micros() as u64);
        self.allocation_count = self.allocation_count.saturating_add(1);
        self.allocation_bytes = self.allocation_bytes.saturating_add(bytes as u64);
        self.bf16_input_capacity_values = required_values;
        self.bf16_input_stage = Some(allocation);
        Ok(())
    }

    /// Drops row-shaped staging after the caller has synchronized every stream
    /// that may still consume it. Expanded resident weights are intentionally
    /// retained because they are model residency, not prompt scratch.
    pub fn release_transient_after_stream_sync(&mut self) -> usize {
        let released_bytes = self
            .stage
            .as_ref()
            .map_or(0, |allocation| allocation.bytes)
            .saturating_add(
                self.bf16_input_stage
                    .as_ref()
                    .map_or(0, |allocation| allocation.bytes),
            );
        self.stage = None;
        self.capacity_values = 0;
        self.stage_value_bytes = 0;
        self.bf16_input_stage = None;
        self.bf16_input_capacity_values = 0;
        self.completion_pending = false;
        // Reconsider cache residency once prompt scratch has actually retired,
        // not on every projection in the same memory-constrained prompt.
        self.resident_unavailable_for = None;
        released_bytes
    }

    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.cuda.q4_large_batch_projection_workspace.v1",
            "owner": "lokai_backend_cuda::q4_large_batch_projection",
            "module_handle_present": self.module.handle() != 0,
            "capacity_values": self.capacity_values,
            "stage_value_bytes": self.stage_value_bytes,
            "bf16_input_capacity_values": self.bf16_input_capacity_values,
            "allocation_count": self.allocation_count,
            "allocation_bytes": self.allocation_bytes,
            "allocation_us": self.allocation_us,
            "execution_count": self.execution_count,
            "planned_gemm_count": self.planned_gemm_count,
            "bf16_prompt_plan_scope": self.prompt_plans.scope(),
            "resident_capacity_bytes": self.resident_capacity_bytes,
            "resident_write_offset": self.resident_write_offset,
            "resident_source_lease_bound": self.resident_source_lease_identity != [0; 32],
            "resident_source_count": self.resident_sources.len(),
            "resident_bytes": self.resident_bytes,
            "resident_generation": self.resident_generation,
            "resident_reset_count": self.resident_reset_count,
            "resident_lease_change_count": self.resident_lease_change_count,
            "resident_hit_count": self.resident_hit_count,
            "resident_miss_count": self.resident_miss_count,
            "resident_eviction_count": self.resident_eviction_count,
            "resident_allocation_fallback_count": self.resident_allocation_fallback_count,
            "input_sync_count": self.input_sync_count,
        })
    }
}

fn optional_cache_allocation<T>(allocation: Result<T, String>) -> Result<Option<T>, String> {
    match allocation {
        Ok(value) => Ok(Some(value)),
        // CUDA errorMemoryAllocation (2) is recoverable for this cache only.
        // Invalid contexts, asynchronous execution failures and required scratch
        // allocations still propagate instead of hiding a broken GPU session.
        Err(error)
            if error.starts_with("qwen35_block_tail_arena_cuda_malloc_failed:")
                && error.split(':').any(|field| field == "status=2") =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn expanded_source_cache_limit_bytes() -> usize {
    parse_expanded_source_cache_mb(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_PROMPT_EXPANDED_SOURCE_CACHE_MB")
            .ok()
            .as_deref(),
    )
    .saturating_mul(1024 * 1024)
}

fn parse_expanded_source_cache_mb(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0)
        .min(4 * 1024)
}

fn begins_prompt_block(label: &str) -> bool {
    matches!(
        label.rsplit('.').next().unwrap_or(label),
        "linear_qkv" | "full_q"
    )
}

fn align_up_resident(value: usize) -> Result<usize, String> {
    value
        .checked_add(RESIDENT_SOURCE_ALIGNMENT - 1)
        .map(|aligned| aligned & !(RESIDENT_SOURCE_ALIGNMENT - 1))
        .ok_or_else(|| "q4_large_batch_resident_alignment_overflow".to_string())
}

fn q4_large_batch_tf32_requested(label: &str, role_filter: &str) -> bool {
    let globally_requested = matches!(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_TF32")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    );
    globally_requested && q4_large_batch_tf32_role_allowed(label, role_filter)
}

fn q4_large_batch_pedantic_requested() -> bool {
    matches!(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_PEDANTIC")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn q4_large_batch_numeric_probe_requested(request: CudaQ4LargeBatchProjectionRequest) -> bool {
    let Ok(raw) = std::env::var("LOKAI_QWEN4EXP_CUDA_K_LARGE_BATCH_NUMERIC_PROBE") else {
        return false;
    };
    let raw = raw.trim();
    if matches!(raw, "1" | "true" | "on" | "all" | "*") {
        return true;
    }
    match raw.split_once('@') {
        Some((role, layer)) => {
            role == request.semantic_role
                && layer
                    .parse::<usize>()
                    .ok()
                    .is_some_and(|layer| request.semantic_layer_index == Some(layer))
        }
        None => raw == request.semantic_role,
    }
}

fn run_q4_large_batch_numeric_probe(
    api: RuntimeApi,
    stream: CudaStream,
    request: CudaQ4LargeBatchProjectionRequest,
    expanded_weight: *mut c_void,
) -> Result<Value, String> {
    let status = unsafe { (api.stream_synchronize)(stream) };
    if status != 0 {
        return Err(format!(
            "q4_large_batch_numeric_probe_sync_failed:{status}:{}",
            request.label
        ));
    }
    let cols = request.weight_cols;
    let packed_bytes = cols
        .checked_div(256)
        .and_then(|blocks| blocks.checked_mul(144))
        .ok_or_else(|| {
            format!(
                "q4_large_batch_numeric_probe_packed_overflow:{}",
                request.label
            )
        })?;
    let f32_bytes = cols
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            format!(
                "q4_large_batch_numeric_probe_f32_overflow:{}",
                request.label
            )
        })?;
    let mut packed = vec![0u8; packed_bytes];
    let mut weight = vec![0.0f32; cols];
    let mut input = vec![0.0f32; cols];
    let mut output = 0.0f32;
    copy_device_to_host(
        packed.as_mut_ptr().cast(),
        request.payload_device_address as usize as *const c_void,
        packed_bytes,
        "q4_large_batch_numeric_probe_packed",
    )?;
    copy_device_to_host(
        weight.as_mut_ptr().cast(),
        expanded_weight.cast_const(),
        f32_bytes,
        "q4_large_batch_numeric_probe_weight",
    )?;
    copy_device_to_host(
        input.as_mut_ptr().cast(),
        request.input_device_address as usize as *const c_void,
        f32_bytes,
        "q4_large_batch_numeric_probe_input",
    )?;
    copy_device_to_host(
        (&mut output as *mut f32).cast(),
        request.output_device_address as usize as *const c_void,
        std::mem::size_of::<f32>(),
        "q4_large_batch_numeric_probe_output",
    )?;

    let mut dequant_max_abs_error = 0.0f32;
    let mut dequant_error_sum = 0.0f64;
    let mut dot_f32 = 0.0f32;
    let mut dot_f64 = 0.0f64;
    for index in 0..cols {
        let expected_weight = q4_k_host_dequant_value(&packed, index);
        let error = (weight[index] - expected_weight).abs();
        dequant_max_abs_error = dequant_max_abs_error.max(error);
        dequant_error_sum += f64::from(error);
        dot_f32 += input[index] * weight[index];
        dot_f64 += f64::from(input[index]) * f64::from(weight[index]);
    }
    let receipt = json!({
        "schema_version": "lokai.cuda.q4_large_batch_numeric_probe.v1",
        "semantic_role": request.semantic_role,
        "semantic_layer_index": request.semantic_layer_index,
        "weight_cols": cols,
        "dequant_max_abs_error": dequant_max_abs_error,
        "dequant_mean_abs_error": dequant_error_sum / cols as f64,
        "dot_f32": dot_f32,
        "dot_f64": dot_f64,
        "cublas_output": output,
        "cublas_vs_dot_f32_abs_error": (output - dot_f32).abs(),
        "cublas_vs_dot_f64_abs_error": (f64::from(output) - dot_f64).abs(),
    });
    eprintln!("qwen4exp_k_large_batch_numeric_probe {receipt}");
    Ok(receipt)
}

fn q4_k_host_dequant_value(packed: &[u8], index: usize) -> f32 {
    let block_base = (index / 256) * 144;
    let inblock = index & 255;
    let d = f16_bits_to_f32(u16::from_le_bytes([
        packed[block_base],
        packed[block_base + 1],
    ]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([
        packed[block_base + 2],
        packed[block_base + 3],
    ]));
    let scales = &packed[block_base + 4..block_base + 16];
    let quants = &packed[block_base + 16..block_base + 144];
    let group = inblock >> 5;
    let lane = inblock & 31;
    let (scale, minimum) = if group < 4 {
        (scales[group] & 0x3f, scales[4 + group] & 0x3f)
    } else {
        let scale_index = group - 4;
        let mixed = scales[8 + scale_index];
        (
            (mixed & 0x0f) | ((scales[scale_index] >> 2) & 0x30),
            (mixed >> 4) | ((scales[4 + scale_index] >> 2) & 0x30),
        )
    };
    let quant = if group & 1 == 0 {
        quants[(group >> 1) * 32 + lane] & 0x0f
    } else {
        quants[(group >> 1) * 32 + lane] >> 4
    };
    d * f32::from(scale) * f32::from(quant) - dmin * f32::from(minimum)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mut mantissa = u32::from(bits & 0x03ff);
    let output = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            let mut unbiased = -14i32;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                unbiased -= 1;
            }
            mantissa &= 0x03ff;
            sign | (((unbiased + 127) as u32) << 23) | (mantissa << 13)
        }
    } else if exponent == 31 {
        sign | 0x7f80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent - 15 + 127) << 23) | (mantissa << 13)
    };
    f32::from_bits(output)
}

fn q4_large_batch_bf16_requested(label: &str, role_filter: &str) -> bool {
    let globally_requested = matches!(
        std::env::var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    );
    globally_requested && q4_large_batch_tf32_role_allowed(label, role_filter)
}

fn q4_large_batch_tf32_role_allowed(label: &str, role_filter: &str) -> bool {
    if role_filter.trim().is_empty() {
        return true;
    }
    let short_label = label.rsplit('.').next().unwrap_or(label);
    role_filter.split(',').any(|entry| {
        let role = entry.trim();
        role.eq_ignore_ascii_case("all")
            || role == "*"
            || role.eq_ignore_ascii_case(label)
            || role.eq_ignore_ascii_case(short_label)
    })
}

fn validate_request(
    request: CudaQ4LargeBatchProjectionRequest,
    block_values: usize,
) -> Result<(), String> {
    if request.payload_device_address == 0
        || request.input_device_address == 0
        || request.output_device_address == 0
        || request.batch_rows == 0
        || request.weight_rows == 0
        || request.weight_cols == 0
        || block_values == 0
        || request.weight_cols % block_values != 0
        || request.label.is_empty()
    {
        return Err(format!(
            "q4_large_batch_projection_request_invalid:{}:batch={}:rows={}:cols={}:block_values={block_values}",
            request.label, request.batch_rows, request.weight_rows, request.weight_cols
        ));
    }
    for (label, value) in [
        ("batch_rows", request.batch_rows),
        ("weight_rows", request.weight_rows),
        ("weight_cols", request.weight_cols),
    ] {
        if value > c_int::MAX as usize {
            return Err(format!(
                "q4_large_batch_projection_dimension_overflow:{}:{label}={value}",
                request.label
            ));
        }
    }
    Ok(())
}

fn runtime_api() -> Result<RuntimeApi, String> {
    API.get_or_init(load_runtime_api).clone()
}

fn load_runtime_api() -> Result<RuntimeApi, String> {
    let driver = open_first(&["libcuda.so.1", "libcuda.so"])?;
    let runtime = open_first(&[
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    ])?;
    let cublas = open_first(&["libcublas.so.12", "libcublas.so.11", "libcublas.so"])?;
    unsafe {
        Ok(RuntimeApi {
            _driver: driver,
            _runtime: runtime,
            _cublas: cublas,
            launch_kernel: symbol(driver, "cuLaunchKernel")?,
            stream_synchronize: symbol(runtime, "cudaStreamSynchronize")?,
            cublas_create: symbol(cublas, "cublasCreate_v2")?,
            cublas_set_stream: symbol(cublas, "cublasSetStream_v2")?,
            cublas_set_math_mode: symbol(cublas, "cublasSetMathMode")?,
            cublas_sgemm: symbol(cublas, "cublasSgemm_v2")?,
            cublas_gemm_ex: symbol(cublas, "cublasGemmEx")?,
        })
    }
}

fn cublas_handle(api: RuntimeApi) -> Result<&'static Mutex<usize>, String> {
    CUBLAS_HANDLE
        .get_or_init(|| {
            let mut handle = std::ptr::null_mut();
            let status = unsafe { (api.cublas_create)(&mut handle) };
            if status != 0 || handle.is_null() {
                return Err(format!(
                    "q4_large_batch_cublas_create_failed:status={status}"
                ));
            }
            Ok(Mutex::new(handle as usize))
        })
        .as_ref()
        .map_err(Clone::clone)
}

#[allow(clippy::too_many_arguments)]
fn launch_f32_gemm(
    api: RuntimeApi,
    handle: CublasHandle,
    input: *const c_void,
    weight: *const c_void,
    output: *mut c_void,
    batch_rows: usize,
    weight_cols: usize,
    weight_rows: usize,
    label: &str,
) -> Result<(), String> {
    const CUBLAS_OP_N: c_int = 0;
    const CUBLAS_OP_T: c_int = 1;
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let status = unsafe {
        (api.cublas_sgemm)(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            weight_rows as c_int,
            batch_rows as c_int,
            weight_cols as c_int,
            (&alpha as *const f32).cast(),
            weight,
            weight_cols as c_int,
            input,
            weight_cols as c_int,
            (&beta as *const f32).cast(),
            output,
            weight_rows as c_int,
        )
    };
    if status != 0 {
        return Err(format!(
            "q4_large_batch_cublas_gemm_failed:{label}:status={status}"
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_bf16_gemm(
    api: RuntimeApi,
    handle: CublasHandle,
    input: *const c_void,
    weight: *const c_void,
    output: *mut c_void,
    batch_rows: usize,
    weight_cols: usize,
    weight_rows: usize,
    label: &str,
) -> Result<(), String> {
    const CUBLAS_OP_N: c_int = 0;
    const CUBLAS_OP_T: c_int = 1;
    const CUDA_R_32F: c_int = 0;
    const CUDA_R_16BF: c_int = 14;
    const CUBLAS_COMPUTE_32F: c_int = 68;
    const CUBLAS_GEMM_DEFAULT: c_int = -1;
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let status = unsafe {
        (api.cublas_gemm_ex)(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            weight_rows as c_int,
            batch_rows as c_int,
            weight_cols as c_int,
            (&alpha as *const f32).cast(),
            weight,
            CUDA_R_16BF,
            weight_cols as c_int,
            input,
            CUDA_R_16BF,
            weight_cols as c_int,
            (&beta as *const f32).cast(),
            output,
            CUDA_R_32F,
            weight_rows as c_int,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT,
        )
    };
    if status != 0 {
        return Err(format!(
            "q4_large_batch_cublas_bf16_gemm_failed:{label}:status={status}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_rejects_non_q4_row_geometry() {
        let request = CudaQ4LargeBatchProjectionRequest {
            payload_device_address: 1,
            input_device_address: 2,
            output_device_address: 3,
            batch_rows: 256,
            weight_rows: 17_408,
            weight_cols: 5_121,
            stream_address: 4,
            source_lease_identity: [7; 32],
            semantic_role: "ffn_gate",
            semantic_layer_index: Some(0),
            label: "ffn_gate",
        };
        assert!(validate_request(request, 256).is_err());
    }

    #[test]
    fn expanded_source_key_separates_same_shape_layers_when_addresses_are_reused() {
        let first = ExpandedSourceKey {
            payload_device_address: 0,
            weight_rows: 10_240,
            weight_cols: 2_560,
            value_bytes: 2,
            format_id: 80,
            semantic_role: "linear_qkv",
            semantic_layer_index: Some(0),
        };
        let second = ExpandedSourceKey {
            semantic_layer_index: Some(1),
            ..first
        };
        assert_ne!(first, second);
    }

    #[test]
    fn tf32_role_filter_accepts_full_or_short_exact_roles() {
        let label = "q4_prompt_body.ffn_gate";
        assert!(q4_large_batch_tf32_role_allowed(label, ""));
        assert!(q4_large_batch_tf32_role_allowed(label, "all"));
        assert!(q4_large_batch_tf32_role_allowed(label, "*"));
        assert!(q4_large_batch_tf32_role_allowed(label, "ffn_gate"));
        assert!(q4_large_batch_tf32_role_allowed(
            label,
            "linear_qkv, q4_prompt_body.ffn_gate"
        ));
        assert!(!q4_large_batch_tf32_role_allowed(label, "ffn_up,ffn_down"));
    }

    #[test]
    fn bf16_request_is_default_off_and_uses_the_strict_role_filter() {
        let previous = std::env::var_os("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16");
        std::env::remove_var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16");
        assert!(!q4_large_batch_bf16_requested("ffn_gate", ""));
        std::env::set_var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16", "1");
        assert!(q4_large_batch_bf16_requested("ffn_gate", "all"));
        assert!(q4_large_batch_bf16_requested(
            "q4_prompt_body.ffn_gate",
            "ffn_gate"
        ));
        assert!(!q4_large_batch_bf16_requested(
            "q4_prompt_body.ffn_gate",
            "linear_qkv"
        ));
        if let Some(value) = previous {
            std::env::set_var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16", value);
        } else {
            std::env::remove_var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_BF16");
        }
    }

    #[test]
    fn pedantic_request_is_default_off_and_explicit() {
        let previous = std::env::var_os("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_PEDANTIC");
        std::env::remove_var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_PEDANTIC");
        assert!(!q4_large_batch_pedantic_requested());
        std::env::set_var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_PEDANTIC", "1");
        assert!(q4_large_batch_pedantic_requested());
        if let Some(value) = previous {
            std::env::set_var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_PEDANTIC", value);
        } else {
            std::env::remove_var("LOKAI_ENGINE_CUDA_Q4_LARGE_BATCH_PEDANTIC");
        }
    }

    #[test]
    #[ignore = "requires an idle CUDA GPU; reserves free VRAM to reproduce cache pressure"]
    fn gpu_optional_cache_oom_preserves_projection_and_retries_after_retirement() {
        use crate::cuda_session_stream::{ensure_cuda_runtime_context, CudaSessionWorkspace};

        ensure_cuda_runtime_context(0).unwrap();
        let stream = CudaSessionStream::create("cache_oom_regression").unwrap();
        let mut workspace = CudaQ4LargeBatchProjectionWorkspace::bind("compute_86").unwrap();
        let (rows, cols, outputs) = (2048, 256, 32);
        let mut packed = vec![1u8; outputs * (cols / 32) * 34];
        for block in packed.chunks_exact_mut(34) {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let input: Vec<f32> = (0..rows * cols).map(|i| (i % 7) as f32 - 3.0).collect();
        let weights = CudaSessionWorkspace::allocate(packed.len(), "test_weights").unwrap();
        let inputs = CudaSessionWorkspace::allocate(input.len() * 4, "test_input").unwrap();
        let output = CudaSessionWorkspace::allocate(rows * outputs * 4, "test_output").unwrap();
        weights.copy_from_host(&packed).unwrap();
        inputs.copy_from_host(&input).unwrap();
        let request = CudaQ4LargeBatchProjectionRequest {
            payload_device_address: weights.address(),
            input_device_address: inputs.address(),
            output_device_address: output.address(),
            batch_rows: rows,
            weight_rows: outputs,
            weight_cols: cols,
            stream_address: stream.address(),
            source_lease_identity: [7; 32],
            semantic_role: "test",
            semantic_layer_index: Some(0),
            label: "cache_oom_regression",
        };
        std::env::set_var("LOKAI_ENGINE_CUDA_Q4_PROMPT_EXPANDED_SOURCE_CACHE_MB", "0");
        workspace.execute_k(request, 80).unwrap();
        stream.synchronize("baseline_complete").unwrap();
        let mut expected = vec![0.0f32; rows * outputs];
        output.copy_to_host(&mut expected).unwrap();
        for (row, result) in expected.chunks_exact(outputs).enumerate() {
            let sum: f32 = input[row * cols..(row + 1) * cols].iter().sum();
            assert!(result.iter().all(|value| *value == sum));
        }

        type MemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
        let mem_info: MemInfo =
            unsafe { symbol(workspace.api._runtime, "cudaMemGetInfo").unwrap() };
        let (mut free, mut total) = (0usize, 0usize);
        assert_eq!(unsafe { mem_info(&mut free, &mut total) }, 0);
        let available = 768 * 1024 * 1024;
        assert!(free > available, "GPU has insufficient space for the test");
        let pressure =
            CudaSessionWorkspace::allocate(free - available, "test_model_pressure").unwrap();
        std::env::set_var(
            "LOKAI_ENGINE_CUDA_Q4_PROMPT_EXPANDED_SOURCE_CACHE_MB",
            "1600",
        );
        for _ in 0..2 {
            let receipt = workspace.execute_k(request, 80).unwrap();
            assert_eq!(receipt.receipt["expanded_source_cache_admitted"], false);
            assert_eq!(
                receipt.receipt["expanded_source_cache_allocation_fallback_count"],
                1
            );
            stream.synchronize("fallback_complete").unwrap();
            let mut actual = vec![0.0f32; expected.len()];
            output.copy_to_host(&mut actual).unwrap();
            assert_eq!(actual, expected);
        }
        drop(pressure);
        workspace.release_transient_after_stream_sync();
        let receipt = workspace.execute_k(request, 80).unwrap();
        assert_eq!(receipt.receipt["expanded_source_cache_admitted"], true);
        stream.synchronize("cache_recovery_complete").unwrap();
        let mut recovered = vec![0.0f32; expected.len()];
        output.copy_to_host(&mut recovered).unwrap();
        assert_eq!(recovered, expected);
        std::env::remove_var("LOKAI_ENGINE_CUDA_Q4_PROMPT_EXPANDED_SOURCE_CACHE_MB");
        println!("cache pressure fallback: 65536 exact outputs per projection, two scratch executions, one OOM admission, residency recovered after retirement");
    }

    #[test]
    fn optional_cache_oom_uses_scratch_but_other_cuda_errors_propagate() {
        assert_eq!(optional_cache_allocation(Ok(17)).unwrap(), Some(17));
        let oom = "qwen35_block_tail_arena_cuda_malloc_failed:cache:status=2:bytes=1677721600:free=955121664:total=25296044032:memory_status=0";
        assert_eq!(
            optional_cache_allocation::<usize>(Err(oom.into())).unwrap(),
            None
        );
        for error in [
            "qwen35_block_tail_arena_cuda_malloc_failed:cache:status=700:bytes=1",
            "qwen35_block_tail_arena_cuda_malloc_failed:cache:status=20:bytes=1",
            "q4_large_batch_dequant_launch_failed:cache:status=2",
        ] {
            assert_eq!(
                optional_cache_allocation::<usize>(Err(error.into())),
                Err(error.into())
            );
        }
    }

    #[test]
    fn expanded_source_cache_limit_is_disabled_by_default_and_bounded() {
        assert_eq!(parse_expanded_source_cache_mb(None), 0);
        assert_eq!(parse_expanded_source_cache_mb(Some("")), 0);
        assert_eq!(parse_expanded_source_cache_mb(Some("invalid")), 0);
        assert_eq!(parse_expanded_source_cache_mb(Some("1600")), 1600);
        assert_eq!(parse_expanded_source_cache_mb(Some("8192")), 4096);
    }

    #[test]
    fn prompt_block_boundary_is_explicit_and_alignment_is_bounded() {
        assert!(begins_prompt_block("q4_prompt_body.linear_qkv"));
        assert!(begins_prompt_block("q4_prompt_body.full_q"));
        assert!(!begins_prompt_block("q4_prompt_body.ffn_gate"));
        assert_eq!(align_up_resident(0).unwrap(), 0);
        assert_eq!(align_up_resident(1).unwrap(), 256);
        assert_eq!(align_up_resident(256).unwrap(), 256);
        assert_eq!(align_up_resident(257).unwrap(), 512);
    }
}
