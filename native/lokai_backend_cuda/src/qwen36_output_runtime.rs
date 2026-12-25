//! Physical Qwen3.6 BF16 output-head runtime.
//!
//! This module owns the complete resident-weight lifecycle below the model
//! adapter: exact source upload, CUDA allocation, cuBLAS execution, host top-k,
//! and pressure release. The Python extension supplies only a validated MLF
//! span and serializes the returned receipt.

use crate::output_residency::{
    decide_output_residency, CudaOutputResidencyDecision, CudaOutputResidencyRequest,
};
use crate::pointwise_runtime::{
    launch_ffn_activation_multiply_bf16, launch_mtp_prefc_norm_concat, launch_mtp_prompt_attention,
    launch_mtp_residual_rmsnorm, launch_mtp_rmsnorm_bf16, CudaFfnActMulBf16Request,
    CudaMtpPreFcNormConcatRequest, CudaMtpPromptAttentionRequest, CudaMtpResidualRmsNormRequest,
    CudaMtpRmsNormBf16Request,
};
use crate::qwen35_block_tail_runtime::{allocate, open_first, symbol, DeviceAllocation};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::{Mutex, OnceLock, RwLock, RwLockReadGuard};
use std::time::{Instant, SystemTime};

type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type CudaMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type CudaStreamSynchronize = unsafe extern "C" fn(CudaStream) -> c_int;
type CublasHandle = *mut c_void;
type CudaStream = *mut c_void;
type CublasCreate = unsafe extern "C" fn(*mut CublasHandle) -> c_int;
type CublasSetStream = unsafe extern "C" fn(CublasHandle, CudaStream) -> c_int;
type CublasSetMathMode = unsafe extern "C" fn(CublasHandle, c_int) -> c_int;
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
    _cudart: usize,
    _cublas: usize,
    memcpy: CudaMemcpy,
    mem_get_info: CudaMemGetInfo,
    stream_synchronize: CudaStreamSynchronize,
    cublas_create: CublasCreate,
    cublas_set_stream: CublasSetStream,
    cublas_set_math_mode: CublasSetMathMode,
    cublas_gemm_ex: CublasGemmEx,
}

unsafe impl Send for RuntimeApi {}
unsafe impl Sync for RuntimeApi {}

static API: OnceLock<Result<RuntimeApi, String>> = OnceLock::new();
static CUBLAS_HANDLE: OnceLock<Result<Mutex<usize>, String>> = OnceLock::new();
static LIFECYCLE: OnceLock<RwLock<()>> = OnceLock::new();
static CACHE: OnceLock<Mutex<HashMap<String, ResidentBf16Entry>>> = OnceLock::new();

struct ResidentBf16Entry {
    allocation: DeviceAllocation,
    source_bytes: usize,
    vocab_size: usize,
    hidden_size: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen36Bf16OutputRequest {
    pub source_path: String,
    pub payload_start: u64,
    pub payload_bytes: u64,
    pub tensor_identity: String,
    pub rows: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub top_k: usize,
    pub explicit_residency: bool,
    pub automatic_residency: bool,
    pub maximum_resident_bytes: u64,
    pub reserve_bytes: u64,
    pub source_chunk_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen36Bf16OutputResult {
    pub token_ids: Vec<Vec<u32>>,
    pub logit_values: Vec<Vec<f32>>,
    pub receipt: Value,
}

/// General BF16 matrix projection used by model-owned auxiliary bodies such
/// as Qwen MTP. The source matrix is `[output_size, input_size]`; activations
/// are row-major F32 on the host and are rounded to BF16 before GEMM.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen36Bf16ProjectionRequest {
    pub source_path: String,
    pub payload_start: u64,
    pub payload_bytes: u64,
    pub tensor_identity: String,
    pub rows: usize,
    pub input_size: usize,
    pub output_size: usize,
    pub explicit_residency: bool,
    pub automatic_residency: bool,
    pub maximum_resident_bytes: u64,
    pub reserve_bytes: u64,
    pub source_chunk_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen36Bf16ProjectionResult {
    pub output: Vec<f32>,
    pub receipt: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen36Bf16FfnDeviceRequest {
    pub gate: Qwen36Bf16ProjectionRequest,
    pub up: Qwen36Bf16ProjectionRequest,
    pub down: Qwen36Bf16ProjectionRequest,
    pub activation_function_handle: u64,
    pub stream_address: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen36Bf16FfnDeviceResult {
    pub output: Vec<f32>,
    pub receipt: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen36Bf16AttentionDeviceRequest {
    pub q: Qwen36Bf16ProjectionRequest,
    pub k: Qwen36Bf16ProjectionRequest,
    pub v: Qwen36Bf16ProjectionRequest,
    pub o: Qwen36Bf16ProjectionRequest,
    pub append_function_handle: u64,
    pub attention_function_handle: u64,
    pub stream_address: u64,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub epsilon_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen36Bf16AttentionDeviceResult {
    pub output: Vec<f32>,
    pub current_keys: Vec<f32>,
    pub current_values: Vec<f32>,
    pub receipt: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen36Bf16PreFcDeviceRequest {
    pub fc: Qwen36Bf16ProjectionRequest,
    pub norm_concat_function_handle: u64,
    pub stream_address: u64,
    pub epsilon_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen36Bf16PreFcDeviceResult {
    pub output: Vec<f32>,
    pub receipt: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen36Bf16PromptBodyDeviceRequest {
    pub pre_fc: Qwen36Bf16ProjectionRequest,
    pub q: Qwen36Bf16ProjectionRequest,
    pub k: Qwen36Bf16ProjectionRequest,
    pub v: Qwen36Bf16ProjectionRequest,
    pub o: Qwen36Bf16ProjectionRequest,
    pub gate: Qwen36Bf16ProjectionRequest,
    pub up: Qwen36Bf16ProjectionRequest,
    pub down: Qwen36Bf16ProjectionRequest,
    pub input_norm_function_handle: u64,
    pub prefc_norm_concat_function_handle: u64,
    pub append_function_handle: u64,
    pub attention_function_handle: u64,
    pub residual_norm_bf16_function_handle: u64,
    pub activation_function_handle: u64,
    pub residual_norm_f32_function_handle: u64,
    pub stream_address: u64,
    pub prior_rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub intermediate_size: usize,
    pub epsilon_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen36Bf16PromptBodyDeviceResult {
    pub final_norm: Vec<f32>,
    pub current_keys: Vec<f32>,
    pub current_values: Vec<f32>,
    pub receipt: Value,
}

pub struct Qwen36Bf16PromptBodyWorkspace {
    rows: usize,
    cache_rows: usize,
    hidden: usize,
    query_gate: usize,
    kv_size: usize,
    value_size: usize,
    intermediate: usize,
    rotary_pairs: usize,
    allocation_bytes: u64,
    allocation_us: u64,
    pre_hidden: DeviceAllocation,
    attention_input: DeviceAllocation,
    q: DeviceAllocation,
    k: DeviceAllocation,
    v: DeviceAllocation,
    k_cache: DeviceAllocation,
    v_cache: DeviceAllocation,
    attention_core: DeviceAllocation,
    attention_output: DeviceAllocation,
    after_attention: DeviceAllocation,
    ffn_input: DeviceAllocation,
    gate: DeviceAllocation,
    up: DeviceAllocation,
    activated: DeviceAllocation,
    down: DeviceAllocation,
    layer_hidden: DeviceAllocation,
    final_norm: DeviceAllocation,
    prefc_embedding_norm: DeviceAllocation,
    prefc_hidden_norm: DeviceAllocation,
    input_norm: DeviceAllocation,
    post_norm: DeviceAllocation,
    final_norm_scale: DeviceAllocation,
    q_norm: DeviceAllocation,
    k_norm: DeviceAllocation,
    rotary_cos: DeviceAllocation,
    rotary_sin: DeviceAllocation,
}

unsafe impl Send for Qwen36Bf16PromptBodyWorkspace {}

impl Qwen36Bf16PromptBodyWorkspace {
    pub fn new(
        rows: usize,
        cache_rows: usize,
        hidden: usize,
        query_gate: usize,
        kv_size: usize,
        value_size: usize,
        intermediate: usize,
        rotary_pairs: usize,
    ) -> Result<Self, String> {
        if rows == 0
            || rows > 256
            || cache_rows < rows
            || cache_rows > 256
            || hidden == 0
            || query_gate == 0
            || kv_size == 0
            || value_size == 0
            || intermediate == 0
            || rotary_pairs == 0
        {
            return Err(format!(
                "qwen36_prompt_workspace_shape_invalid:rows={rows}:cache_rows={cache_rows}:hidden={hidden}:query_gate={query_gate}:kv={kv_size}:value={value_size}:intermediate={intermediate}"
            ));
        }
        let bytes = |values: usize, element: usize, label: &str| {
            rows.checked_mul(values)
                .and_then(|total| total.checked_mul(element))
                .ok_or_else(|| format!("qwen36_prompt_workspace_bytes_overflow:{label}"))
        };
        let hidden_f32 = bytes(hidden, std::mem::size_of::<f32>(), "hidden_f32")?;
        let hidden_bf16 = bytes(hidden, std::mem::size_of::<u16>(), "hidden_bf16")?;
        let query_f32 = bytes(query_gate, std::mem::size_of::<f32>(), "query_f32")?;
        let kv_f32 = bytes(kv_size, std::mem::size_of::<f32>(), "kv_f32")?;
        let cache_f32 = cache_rows
            .checked_mul(kv_size)
            .and_then(|total| total.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "qwen36_prompt_workspace_cache_bytes_overflow".to_string())?;
        let attention_bf16 = bytes(value_size, std::mem::size_of::<u16>(), "attention_bf16")?;
        let intermediate_f32 = bytes(intermediate, std::mem::size_of::<f32>(), "intermediate_f32")?;
        let intermediate_bf16 = bytes(
            intermediate,
            std::mem::size_of::<u16>(),
            "intermediate_bf16",
        )?;
        let hidden_scale = hidden
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "qwen36_prompt_workspace_hidden_scale_overflow".to_string())?;
        let head_scale = 256usize
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "qwen36_prompt_workspace_head_scale_overflow".to_string())?;
        let rotary_scale = rows
            .checked_mul(rotary_pairs)
            .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "qwen36_prompt_workspace_rotary_overflow".to_string())?;
        let started = Instant::now();
        let workspace = Self {
            rows,
            cache_rows,
            hidden,
            query_gate,
            kv_size,
            value_size,
            intermediate,
            rotary_pairs,
            allocation_bytes: [
                hidden_f32,
                hidden_scale,
                hidden_scale,
                hidden_scale,
                hidden_scale,
                hidden_scale,
                head_scale,
                head_scale,
                rotary_scale,
                rotary_scale,
                hidden_bf16,
                query_f32,
                kv_f32,
                kv_f32,
                cache_f32,
                cache_f32,
                attention_bf16,
                hidden_f32,
                hidden_f32,
                hidden_bf16,
                intermediate_f32,
                intermediate_f32,
                intermediate_bf16,
                hidden_f32,
                hidden_f32,
                hidden_f32,
            ]
            .into_iter()
            .map(|value| value as u64)
            .sum(),
            allocation_us: 0,
            pre_hidden: allocate(hidden_f32, "qwen36_prompt_workspace.pre_hidden")?,
            attention_input: allocate(hidden_bf16, "qwen36_prompt_workspace.attention_input")?,
            q: allocate(query_f32, "qwen36_prompt_workspace.q")?,
            k: allocate(kv_f32, "qwen36_prompt_workspace.k")?,
            v: allocate(kv_f32, "qwen36_prompt_workspace.v")?,
            k_cache: allocate(cache_f32, "qwen36_prompt_workspace.k_cache")?,
            v_cache: allocate(cache_f32, "qwen36_prompt_workspace.v_cache")?,
            attention_core: allocate(attention_bf16, "qwen36_prompt_workspace.attention_core")?,
            attention_output: allocate(hidden_f32, "qwen36_prompt_workspace.attention_output")?,
            after_attention: allocate(hidden_f32, "qwen36_prompt_workspace.after_attention")?,
            ffn_input: allocate(hidden_bf16, "qwen36_prompt_workspace.ffn_input")?,
            gate: allocate(intermediate_f32, "qwen36_prompt_workspace.gate")?,
            up: allocate(intermediate_f32, "qwen36_prompt_workspace.up")?,
            activated: allocate(intermediate_bf16, "qwen36_prompt_workspace.activated")?,
            down: allocate(hidden_f32, "qwen36_prompt_workspace.down")?,
            layer_hidden: allocate(hidden_f32, "qwen36_prompt_workspace.layer_hidden")?,
            final_norm: allocate(hidden_f32, "qwen36_prompt_workspace.final_norm")?,
            prefc_embedding_norm: allocate(
                hidden_scale,
                "qwen36_prompt_workspace.prefc_embedding_norm",
            )?,
            prefc_hidden_norm: allocate(hidden_scale, "qwen36_prompt_workspace.prefc_hidden_norm")?,
            input_norm: allocate(hidden_scale, "qwen36_prompt_workspace.input_norm")?,
            post_norm: allocate(hidden_scale, "qwen36_prompt_workspace.post_norm")?,
            final_norm_scale: allocate(hidden_scale, "qwen36_prompt_workspace.final_norm_scale")?,
            q_norm: allocate(head_scale, "qwen36_prompt_workspace.q_norm")?,
            k_norm: allocate(head_scale, "qwen36_prompt_workspace.k_norm")?,
            rotary_cos: allocate(rotary_scale, "qwen36_prompt_workspace.rotary_cos")?,
            rotary_sin: allocate(rotary_scale, "qwen36_prompt_workspace.rotary_sin")?,
        };
        Ok(Self {
            allocation_us: started.elapsed().as_micros() as u64,
            ..workspace
        })
    }

    fn validate(&self, request: &Qwen36Bf16PromptBodyDeviceRequest) -> Result<(), String> {
        let query_gate = request
            .heads
            .saturating_mul(request.head_dim)
            .saturating_mul(2);
        let kv_size = request.kv_heads.saturating_mul(request.head_dim);
        let value_size = request.heads.saturating_mul(request.head_dim);
        if request.q.rows > self.rows
            || request.pre_fc.rows != request.q.rows
            || request.prior_rows.saturating_add(request.q.rows) > self.cache_rows
            || self.hidden != request.q.input_size
            || self.query_gate != query_gate
            || self.kv_size != kv_size
            || self.value_size != value_size
            || self.intermediate != request.intermediate_size
            || self.rotary_pairs != request.rope_dim / 2
        {
            return Err(format!(
                "qwen36_prompt_workspace_request_mismatch:workspace={}x{}x{}x{}x{}x{}:request={}x{}x{}x{}x{}x{}",
                self.rows,
                self.hidden,
                self.query_gate,
                self.kv_size,
                self.value_size,
                self.intermediate,
                request.q.rows,
                request.q.input_size,
                query_gate,
                kv_size,
                value_size,
                request.intermediate_size
            ));
        }
        Ok(())
    }
}

fn api() -> Result<RuntimeApi, String> {
    API.get_or_init(load_api).clone()
}

fn load_api() -> Result<RuntimeApi, String> {
    let cudart = open_first(&[
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
    ])?;
    let cublas = open_first(&["libcublas.so.12", "libcublas.so.11", "libcublas.so"])?;
    unsafe {
        Ok(RuntimeApi {
            _cudart: cudart,
            _cublas: cublas,
            memcpy: symbol(cudart, "cudaMemcpy")?,
            mem_get_info: symbol(cudart, "cudaMemGetInfo")?,
            stream_synchronize: symbol(cudart, "cudaStreamSynchronize")?,
            cublas_create: symbol(cublas, "cublasCreate_v2")?,
            cublas_set_stream: symbol(cublas, "cublasSetStream_v2")?,
            cublas_set_math_mode: symbol(cublas, "cublasSetMathMode")?,
            cublas_gemm_ex: symbol(cublas, "cublasGemmEx")?,
        })
    }
}

fn cublas_handle(api: RuntimeApi) -> Result<&'static Mutex<usize>, String> {
    CUBLAS_HANDLE
        .get_or_init(|| {
            let mut handle: CublasHandle = std::ptr::null_mut();
            let status = unsafe { (api.cublas_create)(&mut handle) };
            if status != 0 || handle.is_null() {
                return Err(format!(
                    "qwen36_output_cublas_create_failed:status={status}"
                ));
            }
            Ok(Mutex::new(handle as usize))
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn lifecycle() -> &'static RwLock<()> {
    LIFECYCLE.get_or_init(|| RwLock::new(()))
}

fn cache() -> &'static Mutex<HashMap<String, ResidentBf16Entry>> {
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn memory_info(api: RuntimeApi) -> Option<(u64, u64)> {
    let mut free = 0usize;
    let mut total = 0usize;
    let status = unsafe { (api.mem_get_info)(&mut free, &mut total) };
    (status == 0).then_some((free as u64, total as u64))
}

fn checked_weight_bytes(request: &Qwen36Bf16OutputRequest) -> Result<usize, String> {
    request
        .vocab_size
        .checked_mul(request.hidden_size)
        .and_then(|values| values.checked_mul(std::mem::size_of::<u16>()))
        .ok_or_else(|| "qwen36_output_bf16_weight_bytes_overflow".to_string())
}

fn validate_request(
    request: &Qwen36Bf16OutputRequest,
    final_norm: &[f32],
) -> Result<usize, String> {
    if request.rows == 0
        || request.hidden_size == 0
        || request.vocab_size == 0
        || request.top_k == 0
        || request.top_k > request.vocab_size
    {
        return Err(format!(
            "qwen36_output_bf16_invalid_shape:rows={}:hidden={}:vocab={}:top_k={}",
            request.rows, request.hidden_size, request.vocab_size, request.top_k
        ));
    }
    let expected_hidden = request
        .rows
        .checked_mul(request.hidden_size)
        .ok_or_else(|| "qwen36_output_bf16_hidden_values_overflow".to_string())?;
    if final_norm.len() != expected_hidden {
        return Err(format!(
            "qwen36_output_bf16_hidden_len_mismatch:{}!={expected_hidden}",
            final_norm.len()
        ));
    }
    let weight_bytes = checked_weight_bytes(request)?;
    if request.payload_bytes != weight_bytes as u64 {
        return Err(format!(
            "qwen36_output_bf16_payload_mismatch:{}!={weight_bytes}",
            request.payload_bytes
        ));
    }
    if request.tensor_identity.trim().is_empty() {
        return Err("qwen36_output_bf16_empty_tensor_identity".to_string());
    }
    Ok(weight_bytes)
}

fn source_stamp(path: &Path) -> Result<(u64, u128), String> {
    let metadata = path
        .metadata()
        .map_err(|error| format!("qwen36_output_source_metadata_failed:{error}"))?;
    let modified = metadata
        .modified()
        .unwrap_or(SystemTime::UNIX_EPOCH)
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    Ok((metadata.len(), modified))
}

fn cache_key(request: &Qwen36Bf16OutputRequest) -> Result<String, String> {
    let path = Path::new(&request.source_path);
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let (file_bytes, modified_ns) = source_stamp(path)?;
    Ok(format!(
        "{}:{}:{}:{}:{}:{}:{}:{}",
        canonical.display(),
        file_bytes,
        modified_ns,
        request.payload_start,
        request.payload_bytes,
        request.tensor_identity,
        request.vocab_size,
        request.hidden_size
    ))
}

fn cache_totals(cache: &HashMap<String, ResidentBf16Entry>) -> (usize, usize) {
    (
        cache.len(),
        cache.values().fold(0usize, |total, entry| {
            total.saturating_add(entry.source_bytes)
        }),
    )
}

fn admission(
    request: &Qwen36Bf16OutputRequest,
    required_bytes: usize,
    key: &str,
    api: RuntimeApi,
) -> Result<CudaOutputResidencyDecision, String> {
    let cache_present = cache()
        .lock()
        .map_err(|_| "qwen36_output_bf16_cache_probe_lock_failed".to_string())?
        .contains_key(key);
    Ok(decide_output_residency(CudaOutputResidencyRequest {
        explicit: request.explicit_residency,
        automatic: request.automatic_residency,
        cache_present,
        required_bytes: required_bytes as u64,
        maximum_bytes: request.maximum_resident_bytes,
        free_bytes: memory_info(api).map(|(free, _)| free),
        reserve_bytes: request.reserve_bytes,
    }))
}

fn upload_exact_source(
    api: RuntimeApi,
    request: &Qwen36Bf16OutputRequest,
    destination: *mut c_void,
    expected_bytes: usize,
) -> Result<(u64, u64, usize), String> {
    let file = File::open(&request.source_path)
        .map_err(|error| format!("qwen36_output_source_open_failed:{error}"))?;
    let chunk_bytes = request
        .source_chunk_bytes
        .max(1024 * 1024)
        .min(expected_bytes.max(1));
    let mut staging = vec![0u8; chunk_bytes];
    let mut offset = 0usize;
    let mut read_us = 0u64;
    let mut h2d_us = 0u64;
    let mut chunks = 0usize;
    while offset < expected_bytes {
        let len = (expected_bytes - offset).min(staging.len());
        let read_started = Instant::now();
        file.read_exact_at(
            &mut staging[..len],
            request.payload_start.saturating_add(offset as u64),
        )
        .map_err(|error| {
            format!("qwen36_output_source_read_failed:offset={offset}:len={len}:{error}")
        })?;
        read_us = read_us.saturating_add(read_started.elapsed().as_micros() as u64);
        let target = unsafe { destination.cast::<u8>().add(offset).cast::<c_void>() };
        let h2d_started = Instant::now();
        let status = unsafe { (api.memcpy)(target, staging.as_ptr().cast(), len, 1) };
        h2d_us = h2d_us.saturating_add(h2d_started.elapsed().as_micros() as u64);
        if status != 0 {
            return Err(format!(
                "qwen36_output_source_h2d_failed:status={status}:offset={offset}:len={len}"
            ));
        }
        offset += len;
        chunks += 1;
    }
    Ok((read_us, h2d_us, chunks))
}

struct ReadyWeight {
    _lifecycle: RwLockReadGuard<'static, ()>,
    pointer: *const c_void,
    cache_hit: bool,
    cache_entries: usize,
    cache_bytes: usize,
    source_read_us: u64,
    weight_h2d_us: u64,
    source_chunks: usize,
}

fn ensure_weight(
    lifecycle_guard: RwLockReadGuard<'static, ()>,
    api: RuntimeApi,
    request: &Qwen36Bf16OutputRequest,
    key: &str,
    weight_bytes: usize,
    decision: &CudaOutputResidencyDecision,
) -> Result<ReadyWeight, String> {
    if !decision.active {
        return Err(format!(
            "qwen36_output_bf16_residency_not_admitted:{}",
            decision.reason
        ));
    }
    let mut guard = cache()
        .lock()
        .map_err(|_| "qwen36_output_bf16_cache_lock_failed".to_string())?;
    let cache_hit = guard.contains_key(key);
    let mut source_read_us = 0u64;
    let mut weight_h2d_us = 0u64;
    let mut source_chunks = 0usize;
    if !cache_hit {
        let (_, current_bytes) = cache_totals(&guard);
        if current_bytes.saturating_add(weight_bytes) > request.maximum_resident_bytes as usize
            && !request.explicit_residency
        {
            return Err(format!(
                "qwen36_output_bf16_cache_cap_exceeded:{}>{}",
                current_bytes.saturating_add(weight_bytes),
                request.maximum_resident_bytes
            ));
        }
        let allocation = allocate(weight_bytes, "qwen36_output.resident_bf16_weight")?;
        let (read_us, h2d_us, chunks) =
            upload_exact_source(api, request, allocation.pointer, weight_bytes)?;
        source_read_us = read_us;
        weight_h2d_us = h2d_us;
        source_chunks = chunks;
        guard.insert(
            key.to_string(),
            ResidentBf16Entry {
                allocation,
                source_bytes: weight_bytes,
                vocab_size: request.vocab_size,
                hidden_size: request.hidden_size,
            },
        );
    }
    let entry = guard
        .get(key)
        .ok_or_else(|| "qwen36_output_bf16_cache_entry_missing".to_string())?;
    if entry.vocab_size != request.vocab_size || entry.hidden_size != request.hidden_size {
        return Err("qwen36_output_bf16_cache_shape_mismatch".to_string());
    }
    let pointer = entry.allocation.pointer as *const c_void;
    let (cache_entries, cache_bytes) = cache_totals(&guard);
    drop(guard);
    Ok(ReadyWeight {
        _lifecycle: lifecycle_guard,
        pointer,
        cache_hit,
        cache_entries,
        cache_bytes,
        source_read_us,
        weight_h2d_us,
        source_chunks,
    })
}

fn f32_to_bf16_rne(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|value| {
            let bits = value.to_bits();
            let abs_bits = bits & 0x7fff_ffff;
            if abs_bits > 0x7f80_0000 {
                ((bits >> 16) | 0x0040) as u16
            } else {
                ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
            }
        })
        .collect()
}

fn gemm(
    api: RuntimeApi,
    handle: CublasHandle,
    input: *const c_void,
    weight: *const c_void,
    output: *mut c_void,
    rows: usize,
    hidden: usize,
    vocab: usize,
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
            vocab as c_int,
            rows as c_int,
            hidden as c_int,
            (&alpha as *const f32).cast(),
            weight,
            CUDA_R_16BF,
            hidden as c_int,
            input,
            CUDA_R_16BF,
            hidden as c_int,
            (&beta as *const f32).cast(),
            output,
            CUDA_R_32F,
            vocab as c_int,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT,
        )
    };
    if status != 0 {
        return Err(format!("qwen36_output_bf16_gemm_ex_failed:status={status}"));
    }
    Ok(())
}

fn select_topk(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    k: usize,
) -> Result<(Vec<Vec<u32>>, Vec<Vec<f32>>), String> {
    let mut all_ids = Vec::with_capacity(rows);
    let mut all_values = Vec::with_capacity(rows);
    for row in 0..rows {
        let start = row * vocab;
        let values = logits
            .get(start..start + vocab)
            .ok_or_else(|| "qwen36_output_bf16_logits_row_oob".to_string())?;
        let mut best: Vec<(u32, f32)> = Vec::with_capacity(k);
        for (token, value) in values.iter().copied().enumerate() {
            if !value.is_finite() {
                return Err(format!(
                    "qwen36_output_bf16_nonfinite_logit:row={row}:token={token}"
                ));
            }
            let token = u32::try_from(token)
                .map_err(|_| "qwen36_output_bf16_token_id_overflow".to_string())?;
            let position = best
                .iter()
                .position(|(existing_token, existing_value)| {
                    value > *existing_value || (value == *existing_value && token < *existing_token)
                })
                .unwrap_or(best.len());
            if position < k {
                best.insert(position, (token, value));
                best.truncate(k);
            } else if best.len() < k {
                best.push((token, value));
            }
        }
        all_ids.push(best.iter().map(|(token, _)| *token).collect());
        all_values.push(best.iter().map(|(_, value)| *value).collect());
    }
    Ok((all_ids, all_values))
}

pub fn execute_resident_bf16_output(
    request: &Qwen36Bf16OutputRequest,
    final_norm: &[f32],
) -> Result<Qwen36Bf16OutputResult, String> {
    let started = Instant::now();
    let weight_bytes = validate_request(request, final_norm)?;
    let api = api()?;
    let key = cache_key(request)?;
    let lifecycle_guard = lifecycle()
        .read()
        .map_err(|_| "qwen36_output_bf16_lifecycle_read_lock_failed".to_string())?;
    let decision = admission(request, weight_bytes, &key, api)?;
    let ready = ensure_weight(lifecycle_guard, api, request, &key, weight_bytes, &decision)?;

    let convert_started = Instant::now();
    let input_bf16 = f32_to_bf16_rne(final_norm);
    let input_convert_us = convert_started.elapsed().as_micros() as u64;
    let input_bytes = input_bf16.len() * std::mem::size_of::<u16>();
    let input_dev = allocate(input_bytes, "qwen36_output.input_bf16")?;
    let input_h2d_started = Instant::now();
    let status = unsafe {
        (api.memcpy)(
            input_dev.pointer,
            input_bf16.as_ptr().cast(),
            input_bytes,
            1,
        )
    };
    if status != 0 {
        return Err(format!("qwen36_output_input_h2d_failed:status={status}"));
    }
    let input_h2d_us = input_h2d_started.elapsed().as_micros() as u64;

    let logits_values = request
        .rows
        .checked_mul(request.vocab_size)
        .ok_or_else(|| "qwen36_output_logits_values_overflow".to_string())?;
    let logits_bytes = logits_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "qwen36_output_logits_bytes_overflow".to_string())?;
    let logits_dev = allocate(logits_bytes, "qwen36_output.logits_f32")?;
    let handle_lock = cublas_handle(api)?;
    let handle_guard = handle_lock
        .lock()
        .map_err(|_| "qwen36_output_cublas_handle_lock_failed".to_string())?;
    let handle = *handle_guard as CublasHandle;
    if handle.is_null() {
        return Err("qwen36_output_cublas_handle_null".to_string());
    }
    let stream_status = unsafe { (api.cublas_set_stream)(handle, std::ptr::null_mut()) };
    if stream_status != 0 {
        return Err(format!(
            "qwen36_output_cublas_set_stream_failed:status={stream_status}"
        ));
    }
    let math_status = unsafe { (api.cublas_set_math_mode)(handle, 0) };
    if math_status != 0 {
        return Err(format!(
            "qwen36_output_cublas_set_math_mode_failed:status={math_status}"
        ));
    }
    let gemm_started = Instant::now();
    gemm(
        api,
        handle,
        input_dev.pointer,
        ready.pointer,
        logits_dev.pointer,
        request.rows,
        request.hidden_size,
        request.vocab_size,
    )?;
    let gemm_enqueue_us = gemm_started.elapsed().as_micros() as u64;
    drop(handle_guard);

    let d2h_started = Instant::now();
    let mut logits = vec![0.0f32; logits_values];
    let status = unsafe {
        (api.memcpy)(
            logits.as_mut_ptr().cast(),
            logits_dev.pointer,
            logits_bytes,
            2,
        )
    };
    if status != 0 {
        return Err(format!("qwen36_output_logits_d2h_failed:status={status}"));
    }
    let logits_d2h_us = d2h_started.elapsed().as_micros() as u64;
    let topk_started = Instant::now();
    let (token_ids, logit_values) =
        select_topk(&logits, request.rows, request.vocab_size, request.top_k)?;
    let topk_host_us = topk_started.elapsed().as_micros() as u64;
    let memory_after = memory_info(api);
    let receipt = json!({
        "schema_version": "lokai.qwen3_6.cuda_output_resident_bf16.v1",
        "ok": true,
        "backend": "lokai_backend_cuda_resident_bf16_cublas_gemm_ex_f32_accum_host_topk",
        "torch_used": false,
        "source": {
            "path": request.source_path,
            "payload_start": request.payload_start,
            "payload_bytes": request.payload_bytes,
            "tensor_identity": request.tensor_identity.as_str(),
            "chunks": ready.source_chunks,
            "chunk_bytes": request.source_chunk_bytes,
        },
        "shape": {
            "rows": request.rows,
            "hidden": request.hidden_size,
            "vocab": request.vocab_size,
            "top_k": request.top_k,
        },
        "residency": {
            "precision": "BF16",
            "decision": decision,
            "cache_hit": ready.cache_hit,
            "cache_entries": ready.cache_entries,
            "cache_bytes": ready.cache_bytes,
            "resident_weight_bytes": weight_bytes,
            "f32_resident_bytes_avoided": weight_bytes,
        },
        "numeric_policy": {
            "source": "BF16_MLF",
            "activation": "BF16_RNE",
            "accumulator": "F32",
            "matmul": "cublasGemmEx",
            "topk": "deterministic_host_value_desc_token_asc",
        },
        "transfer": {
            "source_read_bytes": if ready.cache_hit { 0 } else { weight_bytes },
            "weight_h2d_bytes": if ready.cache_hit { 0 } else { weight_bytes },
            "input_h2d_bytes": input_bytes,
            "logits_d2h_bytes": logits_bytes,
        },
        "timing_us": {
            "source_read": ready.source_read_us,
            "weight_h2d": ready.weight_h2d_us,
            "input_f32_to_bf16": input_convert_us,
            "input_h2d": input_h2d_us,
            "gemm_enqueue": gemm_enqueue_us,
            "logits_d2h_and_device_drain": logits_d2h_us,
            "topk_host": topk_host_us,
            "total": started.elapsed().as_micros() as u64,
        },
        "memory_after": memory_after.map(|(free, total)| json!({"free_bytes": free, "total_bytes": total})),
    });
    Ok(Qwen36Bf16OutputResult {
        token_ids,
        logit_values,
        receipt,
    })
}

/// Execute a general resident BF16 projection and return every F32 output.
///
/// This deliberately shares the output-head cache and cuBLAS lifecycle. It is
/// a bounded model primitive, not an MTP controller: proposal sequencing,
/// temporary KV ownership, acceptance, and commit remain model-owned.
pub fn execute_resident_bf16_projection(
    request: &Qwen36Bf16ProjectionRequest,
    input: &[f32],
) -> Result<Qwen36Bf16ProjectionResult, String> {
    let started = Instant::now();
    let compatibility = Qwen36Bf16OutputRequest {
        source_path: request.source_path.clone(),
        payload_start: request.payload_start,
        payload_bytes: request.payload_bytes,
        tensor_identity: request.tensor_identity.clone(),
        rows: request.rows,
        hidden_size: request.input_size,
        vocab_size: request.output_size,
        top_k: 1,
        explicit_residency: request.explicit_residency,
        automatic_residency: request.automatic_residency,
        maximum_resident_bytes: request.maximum_resident_bytes,
        reserve_bytes: request.reserve_bytes,
        source_chunk_bytes: request.source_chunk_bytes,
    };
    let weight_bytes = validate_request(&compatibility, input)?;
    let api = api()?;
    let key = cache_key(&compatibility)?;
    let lifecycle_guard = lifecycle()
        .read()
        .map_err(|_| "qwen36_projection_bf16_lifecycle_read_lock_failed".to_string())?;
    let decision = admission(&compatibility, weight_bytes, &key, api)?;
    let ready = ensure_weight(
        lifecycle_guard,
        api,
        &compatibility,
        &key,
        weight_bytes,
        &decision,
    )?;

    let convert_started = Instant::now();
    let input_bf16 = f32_to_bf16_rne(input);
    let input_convert_us = convert_started.elapsed().as_micros() as u64;
    let input_bytes = input_bf16.len() * std::mem::size_of::<u16>();
    let output_values = request
        .rows
        .checked_mul(request.output_size)
        .ok_or_else(|| "qwen36_projection_output_values_overflow".to_string())?;
    let output_bytes = output_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "qwen36_projection_output_bytes_overflow".to_string())?;
    let input_dev = allocate(input_bytes, "qwen36_projection.input_bf16")?;
    let output_dev = allocate(output_bytes, "qwen36_projection.output_f32")?;
    let input_h2d_started = Instant::now();
    let status = unsafe {
        (api.memcpy)(
            input_dev.pointer,
            input_bf16.as_ptr().cast(),
            input_bytes,
            1,
        )
    };
    if status != 0 {
        return Err(format!(
            "qwen36_projection_input_h2d_failed:status={status}"
        ));
    }
    let input_h2d_us = input_h2d_started.elapsed().as_micros() as u64;
    let handle_lock = cublas_handle(api)?;
    let handle_guard = handle_lock
        .lock()
        .map_err(|_| "qwen36_projection_cublas_handle_lock_failed".to_string())?;
    let handle = *handle_guard as CublasHandle;
    if handle.is_null() {
        return Err("qwen36_projection_cublas_handle_null".to_string());
    }
    let stream_status = unsafe { (api.cublas_set_stream)(handle, std::ptr::null_mut()) };
    if stream_status != 0 {
        return Err(format!(
            "qwen36_projection_cublas_set_stream_failed:status={stream_status}"
        ));
    }
    let math_status = unsafe { (api.cublas_set_math_mode)(handle, 0) };
    if math_status != 0 {
        return Err(format!(
            "qwen36_projection_cublas_set_math_mode_failed:status={math_status}"
        ));
    }
    let gemm_started = Instant::now();
    gemm(
        api,
        handle,
        input_dev.pointer,
        ready.pointer,
        output_dev.pointer,
        request.rows,
        request.input_size,
        request.output_size,
    )?;
    let gemm_enqueue_us = gemm_started.elapsed().as_micros() as u64;
    drop(handle_guard);

    let d2h_started = Instant::now();
    let mut output = vec![0.0f32; output_values];
    let status = unsafe {
        (api.memcpy)(
            output.as_mut_ptr().cast(),
            output_dev.pointer,
            output_bytes,
            2,
        )
    };
    if status != 0 {
        return Err(format!(
            "qwen36_projection_output_d2h_failed:status={status}"
        ));
    }
    let output_d2h_us = d2h_started.elapsed().as_micros() as u64;
    if let Some((index, _)) = output
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!("qwen36_projection_nonfinite_output:index={index}"));
    }
    let memory_after = memory_info(api);
    let receipt = json!({
        "schema_version": "lokai.qwen3_6.cuda_bf16_projection.v1",
        "ok": true,
        "owner": "lokai_backend_cuda::qwen36_output_runtime",
        "backend": "resident_bf16_cublas_gemm_ex_f32_accum",
        "torch_used": false,
        "source": {
            "path": request.source_path,
            "payload_start": request.payload_start,
            "payload_bytes": request.payload_bytes,
            "tensor_identity": request.tensor_identity,
            "chunks": ready.source_chunks,
            "chunk_bytes": request.source_chunk_bytes,
        },
        "shape": {
            "rows": request.rows,
            "input_size": request.input_size,
            "output_size": request.output_size,
        },
        "residency": {
            "precision": "BF16",
            "decision": decision,
            "cache_hit": ready.cache_hit,
            "cache_entries": ready.cache_entries,
            "cache_bytes": ready.cache_bytes,
            "resident_weight_bytes": weight_bytes,
        },
        "numeric_policy": {
            "source": "BF16_MLF",
            "activation": "BF16_RNE",
            "accumulator": "F32",
            "matmul": "cublasGemmEx",
        },
        "transfer": {
            "source_read_bytes": if ready.cache_hit { 0 } else { weight_bytes },
            "weight_h2d_bytes": if ready.cache_hit { 0 } else { weight_bytes },
            "input_h2d_bytes": input_bytes,
            "output_d2h_bytes": output_bytes,
        },
        "timing_us": {
            "source_read": ready.source_read_us,
            "weight_h2d": ready.weight_h2d_us,
            "input_f32_to_bf16": input_convert_us,
            "input_h2d": input_h2d_us,
            "gemm_enqueue": gemm_enqueue_us,
            "output_d2h_and_device_drain": output_d2h_us,
            "total": started.elapsed().as_micros() as u64,
        },
        "memory_after": memory_after.map(|(free, total)| json!({"free_bytes": free, "total_bytes": total})),
    });
    Ok(Qwen36Bf16ProjectionResult { output, receipt })
}

fn projection_compatibility(request: &Qwen36Bf16ProjectionRequest) -> Qwen36Bf16OutputRequest {
    Qwen36Bf16OutputRequest {
        source_path: request.source_path.clone(),
        payload_start: request.payload_start,
        payload_bytes: request.payload_bytes,
        tensor_identity: request.tensor_identity.clone(),
        rows: request.rows,
        hidden_size: request.input_size,
        vocab_size: request.output_size,
        top_k: 1,
        explicit_residency: request.explicit_residency,
        automatic_residency: request.automatic_residency,
        maximum_resident_bytes: request.maximum_resident_bytes,
        reserve_bytes: request.reserve_bytes,
        source_chunk_bytes: request.source_chunk_bytes,
    }
}

fn prepare_projection_weight(
    api: RuntimeApi,
    request: &Qwen36Bf16ProjectionRequest,
) -> Result<(ReadyWeight, CudaOutputResidencyDecision), String> {
    if request.rows == 0 || request.input_size == 0 || request.output_size == 0 {
        return Err(format!(
            "qwen36_projection_device_invalid_shape:rows={}:input={}:output={}",
            request.rows, request.input_size, request.output_size
        ));
    }
    let compatibility = projection_compatibility(request);
    let weight_bytes = checked_weight_bytes(&compatibility)?;
    if request.payload_bytes != weight_bytes as u64 {
        return Err(format!(
            "qwen36_projection_device_payload_mismatch:{}!={weight_bytes}",
            request.payload_bytes
        ));
    }
    if request.tensor_identity.trim().is_empty() {
        return Err("qwen36_projection_device_empty_tensor_identity".to_string());
    }
    let key = cache_key(&compatibility)?;
    let lifecycle_guard = lifecycle()
        .read()
        .map_err(|_| "qwen36_projection_device_lifecycle_read_lock_failed".to_string())?;
    let decision = admission(&compatibility, weight_bytes, &key, api)?;
    let ready = ensure_weight(
        lifecycle_guard,
        api,
        &compatibility,
        &key,
        weight_bytes,
        &decision,
    )?;
    Ok((ready, decision))
}

/// Execute exact MTP pre-FC normalization, architecture-order concatenation,
/// and the resident BF16 FC projection on one caller-owned CUDA stream.
pub fn execute_resident_bf16_prefc_device(
    request: &Qwen36Bf16PreFcDeviceRequest,
    input_embedding: &[f32],
    target_hidden: &[f32],
    embedding_norm_weight: &[f32],
    hidden_norm_weight: &[f32],
) -> Result<Qwen36Bf16PreFcDeviceResult, String> {
    let started = Instant::now();
    let epsilon = f32::from_bits(request.epsilon_bits);
    let rows = request.fc.rows;
    let hidden = request.fc.output_size;
    if request.stream_address == 0
        || request.norm_concat_function_handle == 0
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || request.fc.input_size != hidden.saturating_mul(2)
        || input_embedding.len() != rows.saturating_mul(hidden)
        || target_hidden.len() != input_embedding.len()
        || embedding_norm_weight.len() != hidden
        || hidden_norm_weight.len() != hidden
    {
        return Err(format!(
            "qwen36_prefc_device_contract_invalid:rows={rows}:hidden={hidden}:fc_input={}:embedding={}:target_hidden={}:embedding_norm={}:hidden_norm={}",
            request.fc.input_size,
            input_embedding.len(),
            target_hidden.len(),
            embedding_norm_weight.len(),
            hidden_norm_weight.len()
        ));
    }

    let api = api()?;
    let (fc_weight, fc_decision) = prepare_projection_weight(api, &request.fc)?;
    let row_values = rows
        .checked_mul(hidden)
        .ok_or_else(|| "qwen36_prefc_device_row_values_overflow".to_string())?;
    let input_bytes = row_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "qwen36_prefc_device_input_bytes_overflow".to_string())?;
    let norm_bytes = hidden
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "qwen36_prefc_device_norm_bytes_overflow".to_string())?;
    let concat_values = row_values
        .checked_mul(2)
        .ok_or_else(|| "qwen36_prefc_device_concat_values_overflow".to_string())?;
    let concat_bytes = concat_values
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| "qwen36_prefc_device_concat_bytes_overflow".to_string())?;
    let output_bytes = row_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "qwen36_prefc_device_output_bytes_overflow".to_string())?;

    let embedding_dev = allocate(input_bytes, "qwen36_prefc_device.embedding_f32")?;
    let hidden_dev = allocate(input_bytes, "qwen36_prefc_device.hidden_f32")?;
    let embedding_norm_dev = allocate(norm_bytes, "qwen36_prefc_device.embedding_norm_f32")?;
    let hidden_norm_dev = allocate(norm_bytes, "qwen36_prefc_device.hidden_norm_f32")?;
    let concat_dev = allocate(concat_bytes, "qwen36_prefc_device.concat_bf16")?;
    let output_dev = allocate(output_bytes, "qwen36_prefc_device.output_f32")?;

    let upload_started = Instant::now();
    for (destination, source, bytes, label) in [
        (
            embedding_dev.pointer,
            input_embedding.as_ptr().cast(),
            input_bytes,
            "embedding",
        ),
        (
            hidden_dev.pointer,
            target_hidden.as_ptr().cast(),
            input_bytes,
            "target_hidden",
        ),
        (
            embedding_norm_dev.pointer,
            embedding_norm_weight.as_ptr().cast(),
            norm_bytes,
            "embedding_norm",
        ),
        (
            hidden_norm_dev.pointer,
            hidden_norm_weight.as_ptr().cast(),
            norm_bytes,
            "hidden_norm",
        ),
    ] {
        let status = unsafe { (api.memcpy)(destination, source, bytes, 1) };
        if status != 0 {
            return Err(format!(
                "qwen36_prefc_device_h2d_failed:{label}:status={status}"
            ));
        }
    }
    let upload_us = upload_started.elapsed().as_micros() as u64;

    let handle_lock = cublas_handle(api)?;
    let handle_guard = handle_lock
        .lock()
        .map_err(|_| "qwen36_prefc_device_cublas_lock_failed".to_string())?;
    let handle = *handle_guard as CublasHandle;
    let stream = request.stream_address as usize as CudaStream;
    if handle.is_null() {
        return Err("qwen36_prefc_device_cublas_handle_null".to_string());
    }
    let stream_status = unsafe { (api.cublas_set_stream)(handle, stream) };
    if stream_status != 0 {
        return Err(format!(
            "qwen36_prefc_device_cublas_stream_failed:status={stream_status}"
        ));
    }
    let math_status = unsafe { (api.cublas_set_math_mode)(handle, 0) };
    if math_status != 0 {
        return Err(format!(
            "qwen36_prefc_device_cublas_math_failed:status={math_status}"
        ));
    }

    let norm_started = Instant::now();
    let norm_receipt = launch_mtp_prefc_norm_concat(CudaMtpPreFcNormConcatRequest {
        function_handle: request.norm_concat_function_handle as usize,
        embedding_device_address: embedding_dev.pointer as usize as u64,
        hidden_device_address: hidden_dev.pointer as usize as u64,
        embedding_scale_device_address: embedding_norm_dev.pointer as usize as u64,
        hidden_scale_device_address: hidden_norm_dev.pointer as usize as u64,
        output_bf16_device_address: concat_dev.pointer as usize as u64,
        rows,
        cols: hidden,
        epsilon,
        stream_address: request.stream_address,
        label: "qwen36_mtp_prefc_norm_concat_device",
    })
    .map_err(|error| format!("qwen36_prefc_device_norm_concat:{error}"))?;
    let norm_enqueue_us = norm_started.elapsed().as_micros() as u64;
    let projection_started = Instant::now();
    gemm(
        api,
        handle,
        concat_dev.pointer,
        fc_weight.pointer,
        output_dev.pointer,
        rows,
        request.fc.input_size,
        hidden,
    )?;
    let projection_enqueue_us = projection_started.elapsed().as_micros() as u64;
    drop(handle_guard);

    let drain_started = Instant::now();
    let drain_status = unsafe { (api.stream_synchronize)(stream) };
    if drain_status != 0 {
        return Err(format!(
            "qwen36_prefc_device_stream_sync_failed:status={drain_status}"
        ));
    }
    let device_drain_us = drain_started.elapsed().as_micros() as u64;
    let readback_started = Instant::now();
    let mut output = vec![0.0f32; row_values];
    let status = unsafe {
        (api.memcpy)(
            output.as_mut_ptr().cast(),
            output_dev.pointer,
            output_bytes,
            2,
        )
    };
    if status != 0 {
        return Err(format!(
            "qwen36_prefc_device_output_d2h_failed:status={status}"
        ));
    }
    let readback_us = readback_started.elapsed().as_micros() as u64;
    if output.iter().any(|value| !value.is_finite()) {
        return Err("qwen36_prefc_device_nonfinite_output".to_string());
    }

    Ok(Qwen36Bf16PreFcDeviceResult {
        output,
        receipt: json!({
            "schema_version": "lokai.qwen3_6.cuda_bf16_mtp_prefc_device_island.v1",
            "ok": true,
            "owner": "lokai_backend_cuda::qwen36_output_runtime",
            "shape": {
                "rows": rows,
                "hidden": hidden,
                "concat": request.fc.input_size,
            },
            "residency": {
                "fc_cache_hit": fc_weight.cache_hit,
                "fc_decision": fc_decision,
            },
            "numeric_policy": {
                "norm_accumulator": "F64_HOST_ORDER",
                "norm_scale": "ONE_PLUS_BF16_SOURCE_AS_F32",
                "concat": "EMBEDDING_THEN_HIDDEN",
                "projection_input": "BF16_RNE_DEVICE",
                "projection_accumulator": "F32",
            },
            "transfer": {
                "input_h2d_bytes": input_bytes * 2,
                "norm_h2d_bytes": norm_bytes * 2,
                "output_d2h_bytes": output_bytes,
                "normalized_concat_host_bytes": 0,
            },
            "norm_concat": norm_receipt,
            "timing_us": {
                "host_upload": upload_us,
                "norm_concat_enqueue": norm_enqueue_us,
                "projection_enqueue": projection_enqueue_us,
                "device_drain": device_drain_us,
                "readback": readback_us,
                "total": started.elapsed().as_micros() as u64,
            },
            "single_stream_lifecycle": true,
            "python_used": false,
            "torch_used": false,
        }),
    })
}

/// Execute the complete BF16 MLP projection island on one caller-owned CUDA
/// stream. Only the normalized F32 input and final F32 down projection cross
/// the host boundary; gate, up, exact SiLU multiplication, BF16 rounding, and
/// down projection remain device authoritative.
pub fn execute_resident_bf16_ffn_device(
    request: &Qwen36Bf16FfnDeviceRequest,
    input: &[f32],
) -> Result<Qwen36Bf16FfnDeviceResult, String> {
    let started = Instant::now();
    if request.stream_address == 0 || request.activation_function_handle == 0 {
        return Err("qwen36_ffn_device_missing_stream_or_activation".to_string());
    }
    let rows = request.gate.rows;
    let hidden = request.gate.input_size;
    let intermediate = request.gate.output_size;
    if request.up.rows != rows
        || request.down.rows != rows
        || request.up.input_size != hidden
        || request.up.output_size != intermediate
        || request.down.input_size != intermediate
        || request.down.output_size != hidden
    {
        return Err(format!(
            "qwen36_ffn_device_shape_mismatch:gate={}x{}x{}:up={}x{}x{}:down={}x{}x{}",
            request.gate.rows,
            request.gate.input_size,
            request.gate.output_size,
            request.up.rows,
            request.up.input_size,
            request.up.output_size,
            request.down.rows,
            request.down.input_size,
            request.down.output_size
        ));
    }
    let input_values = rows
        .checked_mul(hidden)
        .ok_or_else(|| "qwen36_ffn_device_input_values_overflow".to_string())?;
    if input.len() != input_values {
        return Err(format!(
            "qwen36_ffn_device_input_len:{}!={input_values}",
            input.len()
        ));
    }

    let api = api()?;
    let (gate_weight, gate_decision) = prepare_projection_weight(api, &request.gate)?;
    let (up_weight, up_decision) = prepare_projection_weight(api, &request.up)?;
    let (down_weight, down_decision) = prepare_projection_weight(api, &request.down)?;

    let convert_started = Instant::now();
    let input_bf16 = f32_to_bf16_rne(input);
    let input_convert_us = convert_started.elapsed().as_micros() as u64;
    let input_bytes = input_bf16
        .len()
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| "qwen36_ffn_device_input_bytes_overflow".to_string())?;
    let intermediate_values = rows
        .checked_mul(intermediate)
        .ok_or_else(|| "qwen36_ffn_device_intermediate_values_overflow".to_string())?;
    let intermediate_f32_bytes = intermediate_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "qwen36_ffn_device_intermediate_f32_bytes_overflow".to_string())?;
    let intermediate_bf16_bytes = intermediate_values
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| "qwen36_ffn_device_intermediate_bf16_bytes_overflow".to_string())?;
    let output_values = rows
        .checked_mul(hidden)
        .ok_or_else(|| "qwen36_ffn_device_output_values_overflow".to_string())?;
    let output_bytes = output_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "qwen36_ffn_device_output_bytes_overflow".to_string())?;

    let input_dev = allocate(input_bytes, "qwen36_ffn_device.input_bf16")?;
    let gate_dev = allocate(intermediate_f32_bytes, "qwen36_ffn_device.gate_f32")?;
    let up_dev = allocate(intermediate_f32_bytes, "qwen36_ffn_device.up_f32")?;
    let activated_dev = allocate(intermediate_bf16_bytes, "qwen36_ffn_device.activated_bf16")?;
    let output_dev = allocate(output_bytes, "qwen36_ffn_device.output_f32")?;

    let input_h2d_started = Instant::now();
    let status = unsafe {
        (api.memcpy)(
            input_dev.pointer,
            input_bf16.as_ptr().cast(),
            input_bytes,
            1,
        )
    };
    if status != 0 {
        return Err(format!(
            "qwen36_ffn_device_input_h2d_failed:status={status}"
        ));
    }
    let input_h2d_us = input_h2d_started.elapsed().as_micros() as u64;

    let handle_lock = cublas_handle(api)?;
    let handle_guard = handle_lock
        .lock()
        .map_err(|_| "qwen36_ffn_device_cublas_handle_lock_failed".to_string())?;
    let handle = *handle_guard as CublasHandle;
    if handle.is_null() {
        return Err("qwen36_ffn_device_cublas_handle_null".to_string());
    }
    let stream = request.stream_address as usize as CudaStream;
    let stream_status = unsafe { (api.cublas_set_stream)(handle, stream) };
    if stream_status != 0 {
        return Err(format!(
            "qwen36_ffn_device_cublas_set_stream_failed:status={stream_status}"
        ));
    }
    let math_status = unsafe { (api.cublas_set_math_mode)(handle, 0) };
    if math_status != 0 {
        return Err(format!(
            "qwen36_ffn_device_cublas_set_math_mode_failed:status={math_status}"
        ));
    }

    let gate_started = Instant::now();
    gemm(
        api,
        handle,
        input_dev.pointer,
        gate_weight.pointer,
        gate_dev.pointer,
        rows,
        hidden,
        intermediate,
    )?;
    let gate_enqueue_us = gate_started.elapsed().as_micros() as u64;
    let up_started = Instant::now();
    gemm(
        api,
        handle,
        input_dev.pointer,
        up_weight.pointer,
        up_dev.pointer,
        rows,
        hidden,
        intermediate,
    )?;
    let up_enqueue_us = up_started.elapsed().as_micros() as u64;
    let activation_started = Instant::now();
    let activation_receipt = launch_ffn_activation_multiply_bf16(CudaFfnActMulBf16Request {
        function_handle: request.activation_function_handle as usize,
        gate_device_address: gate_dev.pointer as usize as u64,
        up_device_address: up_dev.pointer as usize as u64,
        output_bf16_device_address: activated_dev.pointer as usize as u64,
        rows,
        cols: intermediate,
        stream_address: request.stream_address,
        label: "qwen36_mtp_ffn_device_silu_bf16",
    })
    .map_err(|error| format!("qwen36_ffn_device_activation:{error}"))?;
    let activation_enqueue_us = activation_started.elapsed().as_micros() as u64;
    let down_started = Instant::now();
    gemm(
        api,
        handle,
        activated_dev.pointer,
        down_weight.pointer,
        output_dev.pointer,
        rows,
        intermediate,
        hidden,
    )?;
    let down_enqueue_us = down_started.elapsed().as_micros() as u64;
    drop(handle_guard);

    let drain_started = Instant::now();
    let drain_status = unsafe { (api.stream_synchronize)(stream) };
    if drain_status != 0 {
        return Err(format!(
            "qwen36_ffn_device_stream_sync_failed:status={drain_status}"
        ));
    }
    let device_drain_us = drain_started.elapsed().as_micros() as u64;
    let d2h_started = Instant::now();
    let mut output = vec![0.0f32; output_values];
    let status = unsafe {
        (api.memcpy)(
            output.as_mut_ptr().cast(),
            output_dev.pointer,
            output_bytes,
            2,
        )
    };
    if status != 0 {
        return Err(format!(
            "qwen36_ffn_device_output_d2h_failed:status={status}"
        ));
    }
    let output_d2h_us = d2h_started.elapsed().as_micros() as u64;
    if let Some((index, _)) = output
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!("qwen36_ffn_device_nonfinite_output:index={index}"));
    }
    let cache_hits = [
        gate_weight.cache_hit,
        up_weight.cache_hit,
        down_weight.cache_hit,
    ]
    .into_iter()
    .filter(|value| *value)
    .count();
    let receipt = json!({
        "schema_version": "lokai.qwen3_6.cuda_bf16_ffn_device_island.v1",
        "ok": true,
        "owner": "lokai_backend_cuda::qwen36_output_runtime",
        "backend": "resident_bf16_cublas_gate_up_host_parity_silu_bf16_down",
        "shape": {
            "rows": rows,
            "hidden": hidden,
            "intermediate": intermediate,
        },
        "residency": {
            "cache_hits": cache_hits,
            "projection_count": 3,
            "gate_decision": gate_decision,
            "up_decision": up_decision,
            "down_decision": down_decision,
        },
        "numeric_policy": {
            "source": "BF16_MLF",
            "input": "F32_HOST_TO_BF16_RNE_ONCE",
            "projection_accumulator": "F32",
            "activation": "HOST_PARITY_SILU_MUL",
            "down_input": "BF16_RNE_DEVICE",
            "output": "F32",
        },
        "transfer": {
            "input_h2d_bytes": input_bytes,
            "output_d2h_bytes": output_bytes,
            "intermediate_h2d_bytes": 0,
            "intermediate_d2h_bytes": 0,
        },
        "activation": activation_receipt,
        "timing_us": {
            "input_f32_to_bf16": input_convert_us,
            "input_h2d": input_h2d_us,
            "gate_gemm_enqueue": gate_enqueue_us,
            "up_gemm_enqueue": up_enqueue_us,
            "activation_enqueue": activation_enqueue_us,
            "down_gemm_enqueue": down_enqueue_us,
            "device_drain": device_drain_us,
            "output_d2h": output_d2h_us,
            "total": started.elapsed().as_micros() as u64,
        },
        "single_stream_lifecycle": true,
        "python_used": false,
        "torch_used": false,
    });
    Ok(Qwen36Bf16FfnDeviceResult { output, receipt })
}

fn upload_f32_values(
    api: RuntimeApi,
    values: &[f32],
    label: &'static str,
) -> Result<DeviceAllocation, String> {
    let bytes = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| format!("qwen36_upload_f32_bytes_overflow:{label}"))?;
    let allocation = allocate(bytes, label)?;
    let status = unsafe { (api.memcpy)(allocation.pointer, values.as_ptr().cast(), bytes, 1) };
    if status != 0 {
        return Err(format!("qwen36_upload_f32_failed:{label}:status={status}"));
    }
    Ok(allocation)
}

/// Execute prompt q/k/v projection, exact causal attention, and output
/// projection as one device-owned stream island. This first bounded form owns
/// only a fresh MTP prompt cache; recurrence and accepted-prefix policy remain
/// model-owned above it.
#[allow(clippy::too_many_arguments)]
pub fn execute_resident_bf16_attention_device(
    request: &Qwen36Bf16AttentionDeviceRequest,
    input: &[f32],
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    rotary_cos: &[f32],
    rotary_sin: &[f32],
) -> Result<Qwen36Bf16AttentionDeviceResult, String> {
    let started = Instant::now();
    let epsilon = f32::from_bits(request.epsilon_bits);
    if request.stream_address == 0
        || request.append_function_handle == 0
        || request.attention_function_handle == 0
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || request.heads != 24
        || request.kv_heads != 4
        || request.head_dim != 256
        || request.rope_dim != 64
    {
        return Err("qwen36_attention_device_contract_invalid".to_string());
    }
    let rows = request.q.rows;
    let hidden = request.q.input_size;
    let query_gate = request
        .heads
        .checked_mul(request.head_dim)
        .and_then(|values| values.checked_mul(2))
        .ok_or_else(|| "qwen36_attention_device_query_gate_overflow".to_string())?;
    let value_size = request
        .heads
        .checked_mul(request.head_dim)
        .ok_or_else(|| "qwen36_attention_device_value_size_overflow".to_string())?;
    let kv_size = request
        .kv_heads
        .checked_mul(request.head_dim)
        .ok_or_else(|| "qwen36_attention_device_kv_size_overflow".to_string())?;
    if rows == 0
        || rows > 256
        || request.k.rows != rows
        || request.v.rows != rows
        || request.o.rows != rows
        || request.k.input_size != hidden
        || request.v.input_size != hidden
        || request.q.output_size != query_gate
        || request.k.output_size != kv_size
        || request.v.output_size != kv_size
        || request.o.input_size != value_size
        || request.o.output_size != hidden
        || input.len() != rows.saturating_mul(hidden)
        || q_norm_weight.len() != request.head_dim
        || k_norm_weight.len() != request.head_dim
        || rotary_cos.len() != rows.saturating_mul(request.rope_dim / 2)
        || rotary_sin.len() != rotary_cos.len()
    {
        return Err(format!(
            "qwen36_attention_device_shape_invalid:rows={rows}:hidden={hidden}:input={}:q={}:k={}:v={}:o_in={}:o_out={}:qn={}:kn={}:cos={}:sin={}",
            input.len(),
            request.q.output_size,
            request.k.output_size,
            request.v.output_size,
            request.o.input_size,
            request.o.output_size,
            q_norm_weight.len(),
            k_norm_weight.len(),
            rotary_cos.len(),
            rotary_sin.len()
        ));
    }

    let api = api()?;
    let (q_weight, q_decision) = prepare_projection_weight(api, &request.q)?;
    let (k_weight, k_decision) = prepare_projection_weight(api, &request.k)?;
    let (v_weight, v_decision) = prepare_projection_weight(api, &request.v)?;
    let (o_weight, o_decision) = prepare_projection_weight(api, &request.o)?;

    let convert_started = Instant::now();
    let input_bf16 = f32_to_bf16_rne(input);
    let input_convert_us = convert_started.elapsed().as_micros() as u64;
    let input_bytes = input_bf16
        .len()
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| "qwen36_attention_device_input_bytes_overflow".to_string())?;
    let q_values = rows.saturating_mul(query_gate);
    let kv_values = rows.saturating_mul(kv_size);
    let attention_values = rows.saturating_mul(value_size);
    let output_values = rows.saturating_mul(hidden);
    let q_bytes = q_values.saturating_mul(std::mem::size_of::<f32>());
    let kv_bytes = kv_values.saturating_mul(std::mem::size_of::<f32>());
    let attention_bytes = attention_values.saturating_mul(std::mem::size_of::<u16>());
    let output_bytes = output_values.saturating_mul(std::mem::size_of::<f32>());
    if [q_bytes, kv_bytes, attention_bytes, output_bytes].contains(&0) {
        return Err("qwen36_attention_device_bytes_overflow".to_string());
    }
    let input_dev = allocate(input_bytes, "qwen36_attention_device.input_bf16")?;
    let q_dev = allocate(q_bytes, "qwen36_attention_device.q_f32")?;
    let k_dev = allocate(kv_bytes, "qwen36_attention_device.k_f32")?;
    let v_dev = allocate(kv_bytes, "qwen36_attention_device.v_f32")?;
    let k_cache_dev = allocate(kv_bytes, "qwen36_attention_device.k_cache_f32")?;
    let v_cache_dev = allocate(kv_bytes, "qwen36_attention_device.v_cache_f32")?;
    let attention_dev = allocate(attention_bytes, "qwen36_attention_device.core_bf16")?;
    let output_dev = allocate(output_bytes, "qwen36_attention_device.output_f32")?;

    let upload_started = Instant::now();
    let status = unsafe {
        (api.memcpy)(
            input_dev.pointer,
            input_bf16.as_ptr().cast(),
            input_bytes,
            1,
        )
    };
    if status != 0 {
        return Err(format!(
            "qwen36_attention_device_input_h2d_failed:status={status}"
        ));
    }
    let q_norm_dev =
        upload_f32_values(api, q_norm_weight, "qwen36_attention_device.q_norm_weight")?;
    let k_norm_dev =
        upload_f32_values(api, k_norm_weight, "qwen36_attention_device.k_norm_weight")?;
    let rotary_cos_dev = upload_f32_values(api, rotary_cos, "qwen36_attention_device.rotary_cos")?;
    let rotary_sin_dev = upload_f32_values(api, rotary_sin, "qwen36_attention_device.rotary_sin")?;
    let host_upload_us = upload_started.elapsed().as_micros() as u64;

    let handle_lock = cublas_handle(api)?;
    let handle_guard = handle_lock
        .lock()
        .map_err(|_| "qwen36_attention_device_cublas_lock_failed".to_string())?;
    let handle = *handle_guard as CublasHandle;
    let stream = request.stream_address as usize as CudaStream;
    let stream_status = unsafe { (api.cublas_set_stream)(handle, stream) };
    if handle.is_null() || stream_status != 0 {
        return Err(format!(
            "qwen36_attention_device_cublas_stream_failed:null={}:status={stream_status}",
            handle.is_null()
        ));
    }
    let math_status = unsafe { (api.cublas_set_math_mode)(handle, 0) };
    if math_status != 0 {
        return Err(format!(
            "qwen36_attention_device_cublas_math_failed:status={math_status}"
        ));
    }

    let qkv_started = Instant::now();
    gemm(
        api,
        handle,
        input_dev.pointer,
        q_weight.pointer,
        q_dev.pointer,
        rows,
        hidden,
        query_gate,
    )?;
    gemm(
        api,
        handle,
        input_dev.pointer,
        k_weight.pointer,
        k_dev.pointer,
        rows,
        hidden,
        kv_size,
    )?;
    gemm(
        api,
        handle,
        input_dev.pointer,
        v_weight.pointer,
        v_dev.pointer,
        rows,
        hidden,
        kv_size,
    )?;
    let qkv_enqueue_us = qkv_started.elapsed().as_micros() as u64;
    let attention_started = Instant::now();
    let attention_receipt = launch_mtp_prompt_attention(CudaMtpPromptAttentionRequest {
        append_function_handle: request.append_function_handle as usize,
        attention_function_handle: request.attention_function_handle as usize,
        q_device_address: q_dev.pointer as usize as u64,
        k_device_address: k_dev.pointer as usize as u64,
        v_device_address: v_dev.pointer as usize as u64,
        q_norm_weight_device_address: q_norm_dev.pointer as usize as u64,
        k_norm_weight_device_address: k_norm_dev.pointer as usize as u64,
        rotary_cos_device_address: rotary_cos_dev.pointer as usize as u64,
        rotary_sin_device_address: rotary_sin_dev.pointer as usize as u64,
        k_cache_device_address: k_cache_dev.pointer as usize as u64,
        v_cache_device_address: v_cache_dev.pointer as usize as u64,
        output_bf16_device_address: attention_dev.pointer as usize as u64,
        rows,
        prior_rows: 0,
        heads: request.heads,
        kv_heads: request.kv_heads,
        head_dim: request.head_dim,
        rope_dim: request.rope_dim,
        epsilon,
        stream_address: request.stream_address,
        label: "qwen36_mtp_prompt_attention_device",
    })
    .map_err(|error| format!("qwen36_attention_device_launch:{error}"))?;
    let attention_enqueue_us = attention_started.elapsed().as_micros() as u64;
    let o_started = Instant::now();
    gemm(
        api,
        handle,
        attention_dev.pointer,
        o_weight.pointer,
        output_dev.pointer,
        rows,
        value_size,
        hidden,
    )?;
    let o_enqueue_us = o_started.elapsed().as_micros() as u64;
    drop(handle_guard);

    let drain_started = Instant::now();
    let drain_status = unsafe { (api.stream_synchronize)(stream) };
    if drain_status != 0 {
        return Err(format!(
            "qwen36_attention_device_stream_sync_failed:status={drain_status}"
        ));
    }
    let device_drain_us = drain_started.elapsed().as_micros() as u64;
    let readback_started = Instant::now();
    let mut output = vec![0.0f32; output_values];
    let mut current_keys = vec![0.0f32; kv_values];
    let mut current_values = vec![0.0f32; kv_values];
    for (destination, source, bytes, label) in [
        (
            output.as_mut_ptr(),
            output_dev.pointer,
            output_bytes,
            "output",
        ),
        (
            current_keys.as_mut_ptr(),
            k_cache_dev.pointer,
            kv_bytes,
            "key_cache",
        ),
        (
            current_values.as_mut_ptr(),
            v_cache_dev.pointer,
            kv_bytes,
            "value_cache",
        ),
    ] {
        let status = unsafe { (api.memcpy)(destination.cast(), source, bytes, 2) };
        if status != 0 {
            return Err(format!(
                "qwen36_attention_device_d2h_failed:{label}:status={status}"
            ));
        }
    }
    let readback_us = readback_started.elapsed().as_micros() as u64;
    if output
        .iter()
        .chain(&current_keys)
        .chain(&current_values)
        .any(|value| !value.is_finite())
    {
        return Err("qwen36_attention_device_nonfinite_output".to_string());
    }
    let cache_hits = [
        q_weight.cache_hit,
        k_weight.cache_hit,
        v_weight.cache_hit,
        o_weight.cache_hit,
    ]
    .into_iter()
    .filter(|value| *value)
    .count();
    let receipt = json!({
        "schema_version": "lokai.qwen3_6.cuda_bf16_attention_device_island.v1",
        "ok": true,
        "owner": "lokai_backend_cuda::qwen36_output_runtime",
        "shape": {
            "rows": rows,
            "hidden": hidden,
            "heads": request.heads,
            "kv_heads": request.kv_heads,
            "head_dim": request.head_dim,
            "rope_dim": request.rope_dim,
        },
        "residency": {
            "cache_hits": cache_hits,
            "projection_count": 4,
            "q_decision": q_decision,
            "k_decision": k_decision,
            "v_decision": v_decision,
            "o_decision": o_decision,
        },
        "numeric_policy": {
            "projection_input": "BF16_RNE",
            "projection_accumulator": "F32",
            "norm_accumulator": "F64_HOST_ORDER",
            "rotary": "HOST_COEFFICIENTS_F32_ORDERED",
            "attention": "F32_SOURCE_ORDER_HOST_PARITY_EXPF",
            "o_input": "BF16_RNE_DEVICE",
        },
        "transfer": {
            "input_h2d_bytes": input_bytes,
            "norm_and_rotary_h2d_bytes": (q_norm_weight.len() + k_norm_weight.len() + rotary_cos.len() + rotary_sin.len()) * std::mem::size_of::<f32>(),
            "output_and_kv_d2h_bytes": output_bytes + kv_bytes * 2,
            "qkv_intermediate_host_bytes": 0,
            "attention_intermediate_host_bytes": 0,
        },
        "attention": attention_receipt,
        "timing_us": {
            "input_f32_to_bf16": input_convert_us,
            "host_upload": host_upload_us,
            "qkv_gemm_enqueue": qkv_enqueue_us,
            "attention_enqueue": attention_enqueue_us,
            "o_gemm_enqueue": o_enqueue_us,
            "device_drain": device_drain_us,
            "readback": readback_us,
            "total": started.elapsed().as_micros() as u64,
        },
        "fresh_prompt_cache_only": true,
        "single_stream_lifecycle": true,
        "python_used": false,
        "torch_used": false,
    });
    Ok(Qwen36Bf16AttentionDeviceResult {
        output,
        current_keys,
        current_values,
        receipt,
    })
}

/// Execute the complete one-layer MTP prompt body on one CUDA stream. The
/// host supplies source hidden rows and exact norm/rotary coefficients; only
/// final normalized rows and temporary KV leave the device lifecycle.
#[allow(clippy::too_many_arguments)]
pub fn execute_resident_bf16_prompt_body_device(
    request: &Qwen36Bf16PromptBodyDeviceRequest,
    workspace: &mut Qwen36Bf16PromptBodyWorkspace,
    input_embedding: &[f32],
    target_hidden: &[f32],
    prior_keys: &[f32],
    prior_values: &[f32],
    prefc_embedding_norm_weight: &[f32],
    prefc_hidden_norm_weight: &[f32],
    input_norm_weight: &[f32],
    post_norm_weight: &[f32],
    final_norm_weight: &[f32],
    q_norm_weight: &[f32],
    k_norm_weight: &[f32],
    rotary_cos: &[f32],
    rotary_sin: &[f32],
) -> Result<Qwen36Bf16PromptBodyDeviceResult, String> {
    let started = Instant::now();
    let epsilon = f32::from_bits(request.epsilon_bits);
    let rows = request.q.rows;
    let hidden = request.q.input_size;
    let query_gate = request
        .heads
        .saturating_mul(request.head_dim)
        .saturating_mul(2);
    let value_size = request.heads.saturating_mul(request.head_dim);
    let kv_size = request.kv_heads.saturating_mul(request.head_dim);
    let handles = [
        request.input_norm_function_handle,
        request.prefc_norm_concat_function_handle,
        request.append_function_handle,
        request.attention_function_handle,
        request.residual_norm_bf16_function_handle,
        request.activation_function_handle,
        request.residual_norm_f32_function_handle,
        request.stream_address,
    ];
    if rows == 0
        || rows > 256
        || hidden == 0
        || request.heads != 24
        || request.kv_heads != 4
        || request.head_dim != 256
        || request.rope_dim != 64
        || request.intermediate_size == 0
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || handles.contains(&0)
        || request.k.rows != rows
        || request.pre_fc.rows != rows
        || request.v.rows != rows
        || request.o.rows != rows
        || request.gate.rows != rows
        || request.up.rows != rows
        || request.down.rows != rows
        || request.k.input_size != hidden
        || request.pre_fc.input_size != hidden.saturating_mul(2)
        || request.pre_fc.output_size != hidden
        || request.v.input_size != hidden
        || request.q.output_size != query_gate
        || request.k.output_size != kv_size
        || request.v.output_size != kv_size
        || request.o.input_size != value_size
        || request.o.output_size != hidden
        || request.gate.input_size != hidden
        || request.up.input_size != hidden
        || request.gate.output_size != request.intermediate_size
        || request.up.output_size != request.intermediate_size
        || request.down.input_size != request.intermediate_size
        || request.down.output_size != hidden
        || input_embedding.len() != rows.saturating_mul(hidden)
        || target_hidden.len() != input_embedding.len()
        || prior_keys.len() != request.prior_rows.saturating_mul(kv_size)
        || prior_values.len() != prior_keys.len()
        || prefc_embedding_norm_weight.len() != hidden
        || prefc_hidden_norm_weight.len() != hidden
        || input_norm_weight.len() != hidden
        || post_norm_weight.len() != hidden
        || final_norm_weight.len() != hidden
        || q_norm_weight.len() != request.head_dim
        || k_norm_weight.len() != request.head_dim
        || rotary_cos.len() != rows.saturating_mul(request.rope_dim / 2)
        || rotary_sin.len() != rotary_cos.len()
    {
        return Err(format!(
            "qwen36_prompt_body_device_contract_invalid:rows={rows}:prior={}:hidden={hidden}:embedding={}:target_hidden={}:prior_keys={}:prior_values={}:pre_fc={}x{}:q={}:k={}:v={}:o={}x{}:gate={}x{}:down={}x{}",
            request.prior_rows,
            input_embedding.len(),
            target_hidden.len(),
            prior_keys.len(),
            prior_values.len(),
            request.pre_fc.input_size,
            request.pre_fc.output_size,
            request.q.output_size,
            request.k.output_size,
            request.v.output_size,
            request.o.input_size,
            request.o.output_size,
            request.gate.input_size,
            request.gate.output_size,
            request.down.input_size,
            request.down.output_size
        ));
    }

    let api = api()?;
    let (pre_fc_weight, pre_fc_decision) = prepare_projection_weight(api, &request.pre_fc)?;
    let (q_weight, q_decision) = prepare_projection_weight(api, &request.q)?;
    let (k_weight, k_decision) = prepare_projection_weight(api, &request.k)?;
    let (v_weight, v_decision) = prepare_projection_weight(api, &request.v)?;
    let (o_weight, o_decision) = prepare_projection_weight(api, &request.o)?;
    let (gate_weight, gate_decision) = prepare_projection_weight(api, &request.gate)?;
    let (up_weight, up_decision) = prepare_projection_weight(api, &request.up)?;
    let (down_weight, down_decision) = prepare_projection_weight(api, &request.down)?;

    let hidden_values = rows.saturating_mul(hidden);
    let q_values = rows.saturating_mul(query_gate);
    let kv_values = rows.saturating_mul(kv_size);
    let prior_kv_values = request.prior_rows.saturating_mul(kv_size);
    let attention_values = rows.saturating_mul(value_size);
    let intermediate_values = rows.saturating_mul(request.intermediate_size);
    let hidden_f32_bytes = hidden_values.saturating_mul(std::mem::size_of::<f32>());
    let hidden_bf16_bytes = hidden_values.saturating_mul(std::mem::size_of::<u16>());
    let q_f32_bytes = q_values.saturating_mul(std::mem::size_of::<f32>());
    let kv_f32_bytes = kv_values.saturating_mul(std::mem::size_of::<f32>());
    let prior_kv_f32_bytes = prior_kv_values.saturating_mul(std::mem::size_of::<f32>());
    let attention_bf16_bytes = attention_values.saturating_mul(std::mem::size_of::<u16>());
    let intermediate_f32_bytes = intermediate_values.saturating_mul(std::mem::size_of::<f32>());
    let intermediate_bf16_bytes = intermediate_values.saturating_mul(std::mem::size_of::<u16>());
    if [
        hidden_f32_bytes,
        hidden_bf16_bytes,
        q_f32_bytes,
        kv_f32_bytes,
        attention_bf16_bytes,
        intermediate_f32_bytes,
        intermediate_bf16_bytes,
    ]
    .contains(&0)
    {
        return Err("qwen36_prompt_body_device_bytes_overflow".to_string());
    }

    workspace.validate(request)?;
    let pre_hidden_dev = &workspace.pre_hidden;
    let attention_input_dev = &workspace.attention_input;
    let q_dev = &workspace.q;
    let k_dev = &workspace.k;
    let v_dev = &workspace.v;
    let k_cache_dev = &workspace.k_cache;
    let v_cache_dev = &workspace.v_cache;
    let attention_core_dev = &workspace.attention_core;
    let attention_output_dev = &workspace.attention_output;
    let after_attention_dev = &workspace.after_attention;
    let ffn_input_dev = &workspace.ffn_input;
    let gate_dev = &workspace.gate;
    let up_dev = &workspace.up;
    let activated_dev = &workspace.activated;
    let down_dev = &workspace.down;
    let layer_hidden_dev = &workspace.layer_hidden;
    let final_norm_dev = &workspace.final_norm;
    let embedding_input_dev = layer_hidden_dev;
    let target_hidden_dev = final_norm_dev;
    let prefc_concat_dev = attention_output_dev;
    let prefc_embedding_norm_dev = &workspace.prefc_embedding_norm;
    let prefc_hidden_norm_dev = &workspace.prefc_hidden_norm;
    let input_norm_dev = &workspace.input_norm;
    let post_norm_dev = &workspace.post_norm;
    let final_norm_weight_dev = &workspace.final_norm_scale;
    let q_norm_dev = &workspace.q_norm;
    let k_norm_dev = &workspace.k_norm;
    let rotary_cos_dev = &workspace.rotary_cos;
    let rotary_sin_dev = &workspace.rotary_sin;

    let upload_started = Instant::now();
    if prior_kv_f32_bytes > 0 {
        for (destination, source, label) in [
            (
                k_cache_dev.pointer,
                prior_keys.as_ptr().cast(),
                "prior_keys",
            ),
            (
                v_cache_dev.pointer,
                prior_values.as_ptr().cast(),
                "prior_values",
            ),
        ] {
            let status = unsafe { (api.memcpy)(destination, source, prior_kv_f32_bytes, 1) };
            if status != 0 {
                return Err(format!(
                    "qwen36_prompt_body_h2d_failed:{label}:status={status}"
                ));
            }
        }
    }
    for (destination, source, bytes, label) in [
        (
            embedding_input_dev.pointer,
            input_embedding.as_ptr().cast(),
            hidden_f32_bytes,
            "input_embedding",
        ),
        (
            target_hidden_dev.pointer,
            target_hidden.as_ptr().cast(),
            hidden_f32_bytes,
            "target_hidden",
        ),
        (
            prefc_embedding_norm_dev.pointer,
            prefc_embedding_norm_weight.as_ptr().cast(),
            prefc_embedding_norm_weight.len() * std::mem::size_of::<f32>(),
            "prefc_embedding_norm",
        ),
        (
            prefc_hidden_norm_dev.pointer,
            prefc_hidden_norm_weight.as_ptr().cast(),
            prefc_hidden_norm_weight.len() * std::mem::size_of::<f32>(),
            "prefc_hidden_norm",
        ),
        (
            input_norm_dev.pointer,
            input_norm_weight.as_ptr().cast(),
            input_norm_weight.len() * std::mem::size_of::<f32>(),
            "input_norm",
        ),
        (
            post_norm_dev.pointer,
            post_norm_weight.as_ptr().cast(),
            post_norm_weight.len() * std::mem::size_of::<f32>(),
            "post_norm",
        ),
        (
            final_norm_weight_dev.pointer,
            final_norm_weight.as_ptr().cast(),
            final_norm_weight.len() * std::mem::size_of::<f32>(),
            "final_norm",
        ),
        (
            q_norm_dev.pointer,
            q_norm_weight.as_ptr().cast(),
            q_norm_weight.len() * std::mem::size_of::<f32>(),
            "q_norm",
        ),
        (
            k_norm_dev.pointer,
            k_norm_weight.as_ptr().cast(),
            k_norm_weight.len() * std::mem::size_of::<f32>(),
            "k_norm",
        ),
        (
            rotary_cos_dev.pointer,
            rotary_cos.as_ptr().cast(),
            rotary_cos.len() * std::mem::size_of::<f32>(),
            "rotary_cos",
        ),
        (
            rotary_sin_dev.pointer,
            rotary_sin.as_ptr().cast(),
            rotary_sin.len() * std::mem::size_of::<f32>(),
            "rotary_sin",
        ),
    ] {
        let status = unsafe { (api.memcpy)(destination, source, bytes, 1) };
        if status != 0 {
            return Err(format!(
                "qwen36_prompt_body_h2d_failed:{label}:status={status}"
            ));
        }
    }
    let upload_us = upload_started.elapsed().as_micros() as u64;

    let handle_lock = cublas_handle(api)?;
    let handle_guard = handle_lock
        .lock()
        .map_err(|_| "qwen36_prompt_body_cublas_lock_failed".to_string())?;
    let handle = *handle_guard as CublasHandle;
    let stream = request.stream_address as usize as CudaStream;
    if handle.is_null() {
        return Err("qwen36_prompt_body_cublas_handle_null".to_string());
    }
    let stream_status = unsafe { (api.cublas_set_stream)(handle, stream) };
    if stream_status != 0 {
        return Err(format!(
            "qwen36_prompt_body_cublas_stream_failed:status={stream_status}"
        ));
    }
    let math_status = unsafe { (api.cublas_set_math_mode)(handle, 0) };
    if math_status != 0 {
        return Err(format!(
            "qwen36_prompt_body_cublas_math_failed:status={math_status}"
        ));
    }

    let enqueue_started = Instant::now();
    let prefc_norm_receipt = launch_mtp_prefc_norm_concat(CudaMtpPreFcNormConcatRequest {
        function_handle: request.prefc_norm_concat_function_handle as usize,
        embedding_device_address: embedding_input_dev.pointer as usize as u64,
        hidden_device_address: target_hidden_dev.pointer as usize as u64,
        embedding_scale_device_address: prefc_embedding_norm_dev.pointer as usize as u64,
        hidden_scale_device_address: prefc_hidden_norm_dev.pointer as usize as u64,
        output_bf16_device_address: prefc_concat_dev.pointer as usize as u64,
        rows,
        cols: hidden,
        epsilon,
        stream_address: request.stream_address,
        label: "qwen36_mtp_prompt_chain_prefc_norm_concat",
    })
    .map_err(|error| format!("qwen36_prompt_body_prefc_norm:{error}"))?;
    gemm(
        api,
        handle,
        prefc_concat_dev.pointer,
        pre_fc_weight.pointer,
        pre_hidden_dev.pointer,
        rows,
        hidden.saturating_mul(2),
        hidden,
    )?;
    let input_norm_receipt = launch_mtp_rmsnorm_bf16(CudaMtpRmsNormBf16Request {
        function_handle: request.input_norm_function_handle as usize,
        input_device_address: pre_hidden_dev.pointer as usize as u64,
        scale_device_address: input_norm_dev.pointer as usize as u64,
        output_bf16_device_address: attention_input_dev.pointer as usize as u64,
        rows,
        cols: hidden,
        epsilon,
        stream_address: request.stream_address,
        label: "qwen36_mtp_prompt_input_norm",
    })
    .map_err(|error| format!("qwen36_prompt_body_input_norm:{error}"))?;
    gemm(
        api,
        handle,
        attention_input_dev.pointer,
        q_weight.pointer,
        q_dev.pointer,
        rows,
        hidden,
        query_gate,
    )?;
    gemm(
        api,
        handle,
        attention_input_dev.pointer,
        k_weight.pointer,
        k_dev.pointer,
        rows,
        hidden,
        kv_size,
    )?;
    gemm(
        api,
        handle,
        attention_input_dev.pointer,
        v_weight.pointer,
        v_dev.pointer,
        rows,
        hidden,
        kv_size,
    )?;
    let attention_receipt = launch_mtp_prompt_attention(CudaMtpPromptAttentionRequest {
        append_function_handle: request.append_function_handle as usize,
        attention_function_handle: request.attention_function_handle as usize,
        q_device_address: q_dev.pointer as usize as u64,
        k_device_address: k_dev.pointer as usize as u64,
        v_device_address: v_dev.pointer as usize as u64,
        q_norm_weight_device_address: q_norm_dev.pointer as usize as u64,
        k_norm_weight_device_address: k_norm_dev.pointer as usize as u64,
        rotary_cos_device_address: rotary_cos_dev.pointer as usize as u64,
        rotary_sin_device_address: rotary_sin_dev.pointer as usize as u64,
        k_cache_device_address: k_cache_dev.pointer as usize as u64,
        v_cache_device_address: v_cache_dev.pointer as usize as u64,
        output_bf16_device_address: attention_core_dev.pointer as usize as u64,
        rows,
        prior_rows: request.prior_rows,
        heads: request.heads,
        kv_heads: request.kv_heads,
        head_dim: request.head_dim,
        rope_dim: request.rope_dim,
        epsilon,
        stream_address: request.stream_address,
        label: "qwen36_mtp_prompt_body_attention",
    })
    .map_err(|error| format!("qwen36_prompt_body_attention:{error}"))?;
    gemm(
        api,
        handle,
        attention_core_dev.pointer,
        o_weight.pointer,
        attention_output_dev.pointer,
        rows,
        value_size,
        hidden,
    )?;
    let post_norm_receipt = launch_mtp_residual_rmsnorm(CudaMtpResidualRmsNormRequest {
        function_handle: request.residual_norm_bf16_function_handle as usize,
        left_device_address: pre_hidden_dev.pointer as usize as u64,
        right_device_address: attention_output_dev.pointer as usize as u64,
        scale_device_address: post_norm_dev.pointer as usize as u64,
        residual_device_address: after_attention_dev.pointer as usize as u64,
        output_device_address: ffn_input_dev.pointer as usize as u64,
        output_bf16: true,
        rows,
        cols: hidden,
        epsilon,
        stream_address: request.stream_address,
        label: "qwen36_mtp_prompt_post_attention_norm",
    })
    .map_err(|error| format!("qwen36_prompt_body_post_norm:{error}"))?;
    gemm(
        api,
        handle,
        ffn_input_dev.pointer,
        gate_weight.pointer,
        gate_dev.pointer,
        rows,
        hidden,
        request.intermediate_size,
    )?;
    gemm(
        api,
        handle,
        ffn_input_dev.pointer,
        up_weight.pointer,
        up_dev.pointer,
        rows,
        hidden,
        request.intermediate_size,
    )?;
    let activation_receipt = launch_ffn_activation_multiply_bf16(CudaFfnActMulBf16Request {
        function_handle: request.activation_function_handle as usize,
        gate_device_address: gate_dev.pointer as usize as u64,
        up_device_address: up_dev.pointer as usize as u64,
        output_bf16_device_address: activated_dev.pointer as usize as u64,
        rows,
        cols: request.intermediate_size,
        stream_address: request.stream_address,
        label: "qwen36_mtp_prompt_body_activation",
    })
    .map_err(|error| format!("qwen36_prompt_body_activation:{error}"))?;
    gemm(
        api,
        handle,
        activated_dev.pointer,
        down_weight.pointer,
        down_dev.pointer,
        rows,
        request.intermediate_size,
        hidden,
    )?;
    let final_norm_receipt = launch_mtp_residual_rmsnorm(CudaMtpResidualRmsNormRequest {
        function_handle: request.residual_norm_f32_function_handle as usize,
        left_device_address: after_attention_dev.pointer as usize as u64,
        right_device_address: down_dev.pointer as usize as u64,
        scale_device_address: final_norm_weight_dev.pointer as usize as u64,
        residual_device_address: layer_hidden_dev.pointer as usize as u64,
        output_device_address: final_norm_dev.pointer as usize as u64,
        output_bf16: false,
        rows,
        cols: hidden,
        epsilon,
        stream_address: request.stream_address,
        label: "qwen36_mtp_prompt_final_norm",
    })
    .map_err(|error| format!("qwen36_prompt_body_final_norm:{error}"))?;
    let enqueue_us = enqueue_started.elapsed().as_micros() as u64;
    drop(handle_guard);

    let drain_started = Instant::now();
    let drain_status = unsafe { (api.stream_synchronize)(stream) };
    if drain_status != 0 {
        return Err(format!(
            "qwen36_prompt_body_stream_sync_failed:status={drain_status}"
        ));
    }
    let device_drain_us = drain_started.elapsed().as_micros() as u64;
    let readback_started = Instant::now();
    let mut final_norm = vec![0.0f32; hidden_values];
    let mut current_keys = vec![0.0f32; kv_values];
    let mut current_values = vec![0.0f32; kv_values];
    let current_keys_device =
        (k_cache_dev.pointer as usize).saturating_add(prior_kv_f32_bytes) as *mut c_void;
    let current_values_device =
        (v_cache_dev.pointer as usize).saturating_add(prior_kv_f32_bytes) as *mut c_void;
    for (destination, source, bytes, label) in [
        (
            final_norm.as_mut_ptr(),
            final_norm_dev.pointer,
            hidden_f32_bytes,
            "final_norm",
        ),
        (
            current_keys.as_mut_ptr(),
            current_keys_device,
            kv_f32_bytes,
            "key_cache",
        ),
        (
            current_values.as_mut_ptr(),
            current_values_device,
            kv_f32_bytes,
            "value_cache",
        ),
    ] {
        let status = unsafe { (api.memcpy)(destination.cast(), source, bytes, 2) };
        if status != 0 {
            return Err(format!(
                "qwen36_prompt_body_d2h_failed:{label}:status={status}"
            ));
        }
    }
    let readback_us = readback_started.elapsed().as_micros() as u64;
    if final_norm
        .iter()
        .chain(&current_keys)
        .chain(&current_values)
        .any(|value| !value.is_finite())
    {
        return Err("qwen36_prompt_body_nonfinite_output".to_string());
    }
    let cache_hits = [
        pre_fc_weight.cache_hit,
        q_weight.cache_hit,
        k_weight.cache_hit,
        v_weight.cache_hit,
        o_weight.cache_hit,
        gate_weight.cache_hit,
        up_weight.cache_hit,
        down_weight.cache_hit,
    ]
    .into_iter()
    .filter(|value| *value)
    .count();

    Ok(Qwen36Bf16PromptBodyDeviceResult {
        final_norm,
        current_keys,
        current_values,
        receipt: json!({
            "schema_version": "lokai.qwen3_6.cuda_bf16_mtp_prompt_body_device_island.v1",
            "ok": true,
            "owner": "lokai_backend_cuda::qwen36_output_runtime",
            "shape": {
                "rows": rows,
                "prior_rows": request.prior_rows,
                "causal_rows": request.prior_rows.saturating_add(rows),
                "hidden": hidden,
                "intermediate": request.intermediate_size,
                "heads": request.heads,
                "kv_heads": request.kv_heads,
                "head_dim": request.head_dim,
            },
            "residency": {
                "cache_hits": cache_hits,
                "projection_count": 8,
                "pre_fc_decision": pre_fc_decision,
                "q_decision": q_decision,
                "k_decision": k_decision,
                "v_decision": v_decision,
                "o_decision": o_decision,
                "gate_decision": gate_decision,
                "up_decision": up_decision,
                "down_decision": down_decision,
            },
            "numeric_policy": {
                "norm_accumulator": "F64_HOST_ORDER",
                "residual_add": "F32_RN",
                "projection_input": "BF16_RNE_DEVICE",
                "projection_accumulator": "F32",
                "attention": "F32_SOURCE_ORDER_HOST_PARITY_EXPF",
                "activation": "HOST_PARITY_SILU_MUL_BF16_RNE",
                "final_output": "F32",
            },
            "pointwise": {
                "prefc_norm_concat": prefc_norm_receipt,
                "input_norm": input_norm_receipt,
                "attention": attention_receipt,
                "post_attention_norm": post_norm_receipt,
                "activation": activation_receipt,
                "final_norm": final_norm_receipt,
            },
            "transfer": {
                "prompt_inputs_h2d_bytes": hidden_f32_bytes * 2,
                "prior_kv_h2d_bytes": prior_kv_f32_bytes * 2,
                "coefficient_h2d_bytes": (prefc_embedding_norm_weight.len() + prefc_hidden_norm_weight.len() + input_norm_weight.len() + post_norm_weight.len() + final_norm_weight.len() + q_norm_weight.len() + k_norm_weight.len() + rotary_cos.len() + rotary_sin.len()) * std::mem::size_of::<f32>(),
                "final_norm_and_kv_d2h_bytes": hidden_f32_bytes + kv_f32_bytes * 2,
                "intermediate_host_bytes": 0,
            },
            "timing_us": {
                "host_upload": upload_us,
                "all_device_enqueue": enqueue_us,
                "device_drain": device_drain_us,
                "readback": readback_us,
                "total": started.elapsed().as_micros() as u64,
            },
            "causal_prefix_supported": true,
            "single_stream_lifecycle": true,
            "persistent_workspace": {
                "reused": true,
                "capacity_rows": workspace.rows,
                "cache_capacity_rows": workspace.cache_rows,
                "allocation_count": 26,
                "allocation_bytes": workspace.allocation_bytes,
                "activation_allocation_us": workspace.allocation_us,
                "request_allocation_count": 0,
            },
            "python_used": false,
            "torch_used": false,
        }),
    })
}

/// Admit exact BF16 projection sources into the process cache without
/// launching a synthetic GEMM. Model activation uses this to move immutable
/// source validation and upload ahead of the first latency-sensitive request.
pub fn prewarm_resident_bf16_projections(
    requests: &[Qwen36Bf16ProjectionRequest],
) -> Result<Value, String> {
    if requests.is_empty() || requests.len() > 64 {
        return Err(format!(
            "qwen36_bf16_prewarm_request_count:{}:expected=1..=64",
            requests.len()
        ));
    }
    let started = Instant::now();
    let api = api()?;
    let memory_before = memory_info(api);
    let mut entries = Vec::with_capacity(requests.len());
    let mut cache_hits = 0usize;
    let mut source_read_bytes = 0u64;
    let mut weight_h2d_bytes = 0u64;
    let mut source_read_us = 0u64;
    let mut weight_h2d_us = 0u64;
    for request in requests {
        let entry_started = Instant::now();
        let (ready, decision) = prepare_projection_weight(api, request)?;
        if ready.cache_hit {
            cache_hits = cache_hits.saturating_add(1);
        } else {
            source_read_bytes = source_read_bytes.saturating_add(request.payload_bytes);
            weight_h2d_bytes = weight_h2d_bytes.saturating_add(request.payload_bytes);
        }
        source_read_us = source_read_us.saturating_add(ready.source_read_us);
        weight_h2d_us = weight_h2d_us.saturating_add(ready.weight_h2d_us);
        entries.push(json!({
            "tensor_identity": request.tensor_identity,
            "input_size": request.input_size,
            "output_size": request.output_size,
            "payload_bytes": request.payload_bytes,
            "cache_hit": ready.cache_hit,
            "cache_entries_after": ready.cache_entries,
            "cache_bytes_after": ready.cache_bytes,
            "source_chunks": ready.source_chunks,
            "source_read_us": ready.source_read_us,
            "weight_h2d_us": ready.weight_h2d_us,
            "entry_total_us": entry_started.elapsed().as_micros() as u64,
            "decision": decision,
        }));
    }
    let snapshot = resident_bf16_snapshot();
    Ok(json!({
        "schema_version": "lokai.qwen3_6.cuda_bf16_projection_prewarm.v1",
        "ok": true,
        "owner": "lokai_backend_cuda::qwen36_output_runtime",
        "requested_projections": requests.len(),
        "cache_hits": cache_hits,
        "cache_misses": requests.len().saturating_sub(cache_hits),
        "source_read_bytes": source_read_bytes,
        "weight_h2d_bytes": weight_h2d_bytes,
        "source_read_us": source_read_us,
        "weight_h2d_us": weight_h2d_us,
        "total_us": started.elapsed().as_micros() as u64,
        "memory_before": memory_before.map(|(free, total)| json!({"free_bytes": free, "total_bytes": total})),
        "resident_snapshot_after": snapshot,
        "entries": entries,
        "synthetic_gemm_launches": 0,
        "python_used": false,
        "torch_used": false,
    }))
}

pub fn resident_bf16_snapshot() -> Value {
    let api = api().ok();
    match cache().lock() {
        Ok(guard) => {
            let (entries, bytes) = cache_totals(&guard);
            json!({
                "schema_version": "lokai.qwen3_6.cuda_output_resident_bf16_snapshot.v1",
                "ok": true,
                "entries": entries,
                "bytes": bytes,
                "memory": api.and_then(memory_info).map(|(free, total)| json!({"free_bytes": free, "total_bytes": total})),
            })
        }
        Err(_) => json!({
            "schema_version": "lokai.qwen3_6.cuda_output_resident_bf16_snapshot.v1",
            "ok": false,
            "error": "cache_lock_failed",
        }),
    }
}

pub fn release_resident_bf16(label: &str) -> Value {
    let started = Instant::now();
    let api = api().ok();
    let memory_before = api.and_then(memory_info);
    let lifecycle_guard = match lifecycle().write() {
        Ok(guard) => guard,
        Err(_) => {
            return json!({
                "schema_version": "lokai.qwen3_6.cuda_output_resident_bf16_release.v1",
                "ok": false,
                "label": label,
                "released_bytes": 0,
                "error": "lifecycle_write_lock_failed",
            })
        }
    };
    let (released_entries, released_bytes) = match cache().lock() {
        Ok(mut guard) => {
            let totals = cache_totals(&guard);
            guard.clear();
            totals
        }
        Err(_) => {
            drop(lifecycle_guard);
            return json!({
                "schema_version": "lokai.qwen3_6.cuda_output_resident_bf16_release.v1",
                "ok": false,
                "label": label,
                "released_bytes": 0,
                "error": "cache_lock_failed",
            });
        }
    };
    drop(lifecycle_guard);
    let memory_after = api.and_then(memory_info);
    json!({
        "schema_version": "lokai.qwen3_6.cuda_output_resident_bf16_release.v1",
        "ok": true,
        "label": label,
        "released_entries": released_entries,
        "released_bytes": released_bytes,
        "memory_before": memory_before.map(|(free, total)| json!({"free_bytes": free, "total_bytes": total})),
        "memory_after": memory_after.map(|(free, total)| json!({"free_bytes": free, "total_bytes": total})),
        "elapsed_us": started.elapsed().as_micros() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding_matches_rne_contract() {
        let values = [0.0f32, 1.0, -2.5, f32::INFINITY, f32::NAN];
        let converted = f32_to_bf16_rne(&values);
        assert_eq!(converted[0], 0x0000);
        assert_eq!(converted[1], 0x3f80);
        assert_eq!(converted[2], 0xc020);
        assert_eq!(converted[3], 0x7f80);
        assert_eq!(converted[4] & 0x7fc0, 0x7fc0);
    }

    #[test]
    fn deterministic_topk_breaks_ties_by_token_id() {
        let (ids, values) = select_topk(&[1.0, 4.0, 4.0, 3.0], 1, 4, 3).unwrap();
        assert_eq!(ids, vec![vec![1, 2, 3]]);
        assert_eq!(values, vec![vec![4.0, 4.0, 3.0]]);
    }

    #[test]
    fn request_validation_rejects_payload_or_hidden_mismatch() {
        let request = Qwen36Bf16OutputRequest {
            source_path: "/tmp/missing".to_string(),
            payload_start: 0,
            payload_bytes: 31,
            tensor_identity: "lm_head.weight".to_string(),
            rows: 1,
            hidden_size: 4,
            vocab_size: 4,
            top_k: 2,
            explicit_residency: false,
            automatic_residency: true,
            maximum_resident_bytes: 64,
            reserve_bytes: 0,
            source_chunk_bytes: 1024 * 1024,
        };
        assert!(validate_request(&request, &[0.0; 4]).is_err());
        let mut corrected = request;
        corrected.payload_bytes = 32;
        assert!(validate_request(&corrected, &[0.0; 3]).is_err());
        assert_eq!(validate_request(&corrected, &[0.0; 4]).unwrap(), 32);
    }
}
