//! Geometry-driven PB1 causal GQA and standard dense pointwise CUDA stages.

use crate::cuda_nvrtc_module::{
    bind_bundled_cuda_module, source_identity, CudaNvrtcMathMode, CudaNvrtcModule,
};
use crate::cuda_session_stream::CudaSessionWorkspace;
use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_uint, c_void};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use std::time::Instant;

#[cfg(not(feature = "vision-rows"))]
const SOURCE: &str = include_str!("standard_causal_attention_runtime.cu");
#[cfg(feature = "vision-rows")]
const SOURCE: &str = concat!(include_str!("image_rotary.cuh"), "\n", include_str!("standard_causal_attention_runtime.cu"));
const CACHE_LABEL: &str = "standard_causal_attention_runtime_v10";

type CudaFunction = *mut c_void;
type CudaStream = *mut c_void;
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

#[derive(Clone, Copy)]
struct DriverApi {
    _library: usize,
    launch_kernel: CuLaunchKernel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardCausalAttentionGeometry {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
}

impl StandardCausalAttentionGeometry {
    pub fn validate(self) -> Result<(), String> {
        if self.heads == 0
            || self.kv_heads == 0
            || self.heads % self.kv_heads != 0
            || self.head_dim < 32
            || self.head_dim > 256
            || !self.head_dim.is_power_of_two()
            || self.rope_dim == 0
            || self.rope_dim > self.head_dim
            || self.rope_dim % 2 != 0
        {
            return Err(format!(
                "standard_causal_attention_invalid_geometry:{}:{}:{}:{}",
                self.heads, self.kv_heads, self.head_dim, self.rope_dim
            ));
        }
        Ok(())
    }

    pub fn query_width(self) -> Result<usize, String> {
        self.heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "standard_causal_attention_query_width_overflow".into())
    }

    pub fn key_value_width(self) -> Result<usize, String> {
        self.kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "standard_causal_attention_kv_width_overflow".into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandardRmsNormBf16Request {
    pub input_f32_device_address: u64,
    pub scale_bf16_device_address: u64,
    pub output_bf16_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub epsilon: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandardResidualRmsNormBf16Request {
    pub residual_f32_device_address: u64,
    pub delta_f32_device_address: u64,
    pub scale_bf16_device_address: u64,
    pub output_bf16_device_address: u64,
    pub rows: usize,
    pub cols: usize,
    pub epsilon: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardSiluMulBf16Request {
    pub gate_f32_device_address: u64,
    pub up_f32_device_address: u64,
    pub output_bf16_device_address: u64,
    pub values: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardResidualAddRequest {
    pub residual_f32_device_address: u64,
    pub delta_f32_device_address: u64,
    pub values: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardBf16EmbeddingRequest {
    pub embedding_bf16_device_address: u64,
    pub hidden_f32_device_address: u64,
    pub token_id: usize,
    pub vocabulary_size: usize,
    pub hidden_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardBf16EmbeddingRowsRequest {
    pub embedding_bf16_device_address: u64,
    pub token_ids_u32_device_address: u64,
    pub hidden_f32_device_address: u64,
    pub rows: usize,
    pub vocabulary_size: usize,
    pub hidden_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardTopKRequest {
    pub input_values_f32_device_address: u64,
    pub input_indices_i64_device_address: Option<u64>,
    pub output_values_f32_device_address: u64,
    pub output_indices_i64_device_address: u64,
    pub nonfinite_count_u64_device_address: u64,
    pub input_columns: usize,
    pub segment_columns: usize,
    pub top_k: usize,
    pub check_nonfinite: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandardCausalGqaRequest {
    pub projected_q_f32_device_address: u64,
    pub projected_k_f32_device_address: u64,
    pub projected_v_f32_device_address: u64,
    pub q_norm_bf16_device_address: u64,
    pub k_norm_bf16_device_address: u64,
    pub rotary_cos_f32_device_address: u64,
    pub rotary_sin_f32_device_address: u64,
    pub k_cache_f32_device_address: u64,
    pub v_cache_f32_device_address: u64,
    pub output_bf16_device_address: u64,
    pub cache_rows_before: usize,
    pub cache_capacity_rows: usize,
    pub geometry: StandardCausalAttentionGeometry,
    pub rope_theta: f32,
    pub epsilon: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandardCausalGqaRowsRequest {
    pub projected_q_f32_device_address: u64,
    pub projected_k_f32_device_address: u64,
    pub projected_v_f32_device_address: u64,
    pub q_norm_bf16_device_address: u64,
    pub k_norm_bf16_device_address: u64,
    pub k_cache_f32_device_address: u64,
    pub v_cache_f32_device_address: u64,
    pub output_bf16_device_address: u64,
    pub cache_rows_before: usize,
    pub cache_capacity_rows: usize,
    pub rows: usize,
    pub geometry: StandardCausalAttentionGeometry,
    pub rope_theta: f32,
    pub epsilon: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandardCausalGqaGatedRowsRequest {
    pub projected_q_f32_device_address: u64,
    pub projected_gate_f32_device_address: u64,
    pub projected_k_f32_device_address: u64,
    pub projected_v_f32_device_address: u64,
    pub q_norm_f32_device_address: u64,
    pub k_norm_f32_device_address: u64,
    pub k_cache_f32_device_address: u64,
    pub v_cache_f32_device_address: u64,
    pub output_f32_device_address: u64,
    pub cache_rows_before: usize,
    pub cache_rows_before_device_address: Option<u64>,
    pub cache_capacity_rows: usize,
    pub rows: usize,
    pub geometry: StandardCausalAttentionGeometry,
    pub rope_theta: f32,
    pub epsilon: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardPackedQueryGateSplitRequest {
    pub packed_query_gate_f32_device_address: u64,
    pub query_f32_device_address: u64,
    pub gate_f32_device_address: u64,
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandardCudaLaunchReceipt {
    pub schema_version: String,
    pub control_owner: String,
    pub operation: String,
    pub launch_count: u32,
    pub submission_elapsed_us: u64,
    pub completion_deferred_to_caller: bool,
    pub cache_rows_after: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StandardCausalAttentionKernelIdentity {
    pub architecture: String,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
}

#[derive(Clone, Copy)]
struct Handles {
    bf16_gemv: CudaFunction,
    split_packed_query_gate_f32: CudaFunction,
    rmsnorm_bf16: CudaFunction,
    rope: CudaFunction,
    append_kv: CudaFunction,
    attention: CudaFunction,
    append_kv_rows: CudaFunction,
    append_kv_rows_norm_f32: CudaFunction,
    attention_rows: CudaFunction,
    attention_rows_source_tiled: CudaFunction,
    attention_rows_parallel_softmax_bf16: CudaFunction,
    attention_rows_split_softmax_bf16: CudaFunction,
    attention_rows_split_merge_bf16: CudaFunction,
    attention_rows_source_tiled_gated_f32: CudaFunction,
    attention_rows_source_tiled_gated_warp_value_reduce_f32: CudaFunction,
    prepare_split_query_f32: CudaFunction,
    attention_rows_source_split_gated_f32: CudaFunction,
    attention_rows_source_split_grouped_query_gated_f32: CudaFunction,
    attention_rows_source_split_merge_gated_f32: CudaFunction,
    attention_rows_source_tiled_gated_parallel_softmax_f32: CudaFunction,
    residual_rmsnorm_bf16: CudaFunction,
    silu_mul_bf16: CudaFunction,
    residual_add: CudaFunction,
    bf16_embedding: CudaFunction,
    bf16_embedding_rows: CudaFunction,
    zero_u64: CudaFunction,
    set_u64: CudaFunction,
    topk: CudaFunction,
}

pub struct StandardCausalAttentionSession {
    identity: StandardCausalAttentionKernelIdentity,
    stream_address: u64,
    label: String,
    driver: DriverApi,
    handles: Handles,
    gated_split_source_enabled: bool,
    gated_split_source_prepared_query_enabled: bool,
    gated_split_source_grouped_query_heads: usize,
    split_source_chunk_rows: usize,
    split_source_min_rows: usize,
    gated_warp_value_reduce_enabled: bool,
    gated_parallel_softmax_enabled: bool,
    gated_prompt_parallel_softmax_enabled: bool,
    split_source_workspace: Mutex<Option<CudaSessionWorkspace>>,
    _module: CudaNvrtcModule,
}

unsafe impl Send for StandardCausalAttentionSession {}

pub fn kernel_identity(
    architecture: &str,
) -> Result<StandardCausalAttentionKernelIdentity, String> {
    let identity = source_identity(CACHE_LABEL, architecture, SOURCE)?;
    Ok(StandardCausalAttentionKernelIdentity {
        architecture: architecture.into(),
        source_sha256: identity.source_sha256,
        source_bytes: identity.source_bytes,
    })
}

impl StandardCausalAttentionSession {
    #[cfg(all(feature = "vision-rows", target_os = "linux"))]
    pub fn set_image_layout(&self, shape: [usize; 3]) -> Result<(), String> {
        self._module.set_image_layout(self.stream_address, shape)
    }

    pub fn create(
        architecture: &str,
        stream_address: u64,
        label: impl Into<String>,
    ) -> Result<Self, String> {
        let label = label.into();
        if label.is_empty() {
            return Err("standard_causal_attention_label_empty".into());
        }
        let identity = kernel_identity(architecture)?;
        let module = bind_bundled_cuda_module(
            CACHE_LABEL,
            "lokai_standard_causal_attention_runtime.cu",
            architecture,
            SOURCE,
            CudaNvrtcMathMode::Strict,
        )?;
        let handles = Handles {
            bf16_gemv: module.required_function("lokai_standard_bf16_gemv_f32")? as CudaFunction,
            split_packed_query_gate_f32: module
                .required_function("lokai_standard_split_packed_query_gate_f32")?
                as CudaFunction,
            rmsnorm_bf16: module.required_function("lokai_standard_rmsnorm_bf16")? as CudaFunction,
            rope: module.required_function("lokai_standard_rope_coefficients_f32")? as CudaFunction,
            append_kv: module.required_function("lokai_standard_append_kv_f32")? as CudaFunction,
            attention: module.required_function("lokai_standard_causal_gqa_bf16")? as CudaFunction,
            append_kv_rows: module.required_function("lokai_standard_append_kv_rows_f32")?
                as CudaFunction,
            append_kv_rows_norm_f32: module
                .required_function("lokai_standard_append_kv_rows_norm_f32")?
                as CudaFunction,
            attention_rows: module.required_function("lokai_standard_causal_gqa_rows_bf16")?
                as CudaFunction,
            attention_rows_source_tiled: module
                .required_function("lokai_standard_causal_gqa_rows_source_tiled_bf16")?
                as CudaFunction,
            attention_rows_parallel_softmax_bf16: module
                .required_function("lokai_standard_causal_gqa_rows_parallel_softmax_bf16")?
                as CudaFunction,
            attention_rows_split_softmax_bf16: module
                .required_function("lokai_standard_causal_gqa_rows_split_softmax_bf16")?
                as CudaFunction,
            attention_rows_split_merge_bf16: module
                .required_function("lokai_standard_causal_gqa_rows_source_split_merge_bf16")?
                as CudaFunction,
            attention_rows_source_tiled_gated_f32: module
                .required_function("lokai_standard_causal_gqa_rows_source_tiled_gated_f32")?
                as CudaFunction,
            attention_rows_source_tiled_gated_warp_value_reduce_f32: module.required_function(
                "lokai_standard_causal_gqa_rows_source_tiled_gated_warp_value_reduce_f32",
            )? as CudaFunction,
            prepare_split_query_f32: module
                .required_function("lokai_standard_prepare_split_query_f32")?
                as CudaFunction,
            attention_rows_source_split_gated_f32: module
                .required_function("lokai_standard_causal_gqa_rows_source_split_gated_f32")?
                as CudaFunction,
            attention_rows_source_split_grouped_query_gated_f32: module.required_function(
                "lokai_standard_causal_gqa_rows_source_split_grouped_query_gated_f32",
            )? as CudaFunction,
            attention_rows_source_split_merge_gated_f32: module
                .required_function("lokai_standard_causal_gqa_rows_source_split_merge_gated_f32")?
                as CudaFunction,
            attention_rows_source_tiled_gated_parallel_softmax_f32: module.required_function(
                "lokai_standard_causal_gqa_rows_source_tiled_gated_parallel_softmax_f32",
            )? as CudaFunction,
            residual_rmsnorm_bf16: module
                .required_function("lokai_standard_residual_rmsnorm_bf16")?
                as CudaFunction,
            silu_mul_bf16: module.required_function("lokai_standard_silu_mul_bf16")?
                as CudaFunction,
            residual_add: module.required_function("lokai_standard_residual_add_f32")?
                as CudaFunction,
            bf16_embedding: module.required_function("lokai_standard_bf16_embedding_f32")?
                as CudaFunction,
            bf16_embedding_rows: module
                .required_function("lokai_standard_bf16_embedding_rows_f32")?
                as CudaFunction,
            zero_u64: module.required_function("lokai_standard_zero_u64")? as CudaFunction,
            set_u64: module.required_function("lokai_standard_set_u64")? as CudaFunction,
            topk: module.required_function("lokai_standard_topk_inplace_f32")? as CudaFunction,
        };
        let library = open_first(&["libcuda.so.1", "libcuda.so"])?;
        let driver = unsafe {
            DriverApi {
                _library: library,
                launch_kernel: symbol(library, "cuLaunchKernel")?,
            }
        };
        let gated_split_source_enabled =
            match std::env::var("LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_SPLIT_SOURCE_CANARY") {
                Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
                Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
                Ok(value) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_full_attention_split_source:{value}"
                    ))
                }
                Err(std::env::VarError::NotPresent) => false,
                Err(error) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_full_attention_split_source_env:{error}"
                    ))
                }
            };
        let gated_split_source_prepared_query_enabled = match std::env::var(
            "LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_SPLIT_SOURCE_PREPARED_QUERY_CANARY",
        ) {
            Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
            Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
            Ok(value) => {
                return Err(format!(
                    "invalid_qwen4exp_cuda_full_attention_split_source_prepared_query:{value}"
                ))
            }
            Err(std::env::VarError::NotPresent) => false,
            Err(error) => {
                return Err(format!(
                    "invalid_qwen4exp_cuda_full_attention_split_source_prepared_query_env:{error}"
                ))
            }
        };
        let gated_split_source_grouped_query_heads = match std::env::var(
            "LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_SPLIT_SOURCE_GROUPED_QUERY_HEADS_CANARY",
        ) {
            Ok(value) => {
                let grouped_heads = value.trim().parse::<usize>().map_err(|error| {
                    format!(
                        "invalid_qwen4exp_cuda_full_attention_split_source_grouped_query_heads:{error}"
                    )
                })?;
                if !matches!(grouped_heads, 0 | 2 | 4) {
                    return Err(format!(
                        "unsupported_qwen4exp_cuda_full_attention_split_source_grouped_query_heads:{grouped_heads}"
                    ));
                }
                grouped_heads
            }
            Err(std::env::VarError::NotPresent) => 0,
            Err(error) => {
                return Err(format!(
                "invalid_qwen4exp_cuda_full_attention_split_source_grouped_query_heads_env:{error}"
            ))
            }
        };
        let split_source_chunk_rows =
            match std::env::var("LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_SPLIT_SOURCE_ROWS") {
                Ok(value) => {
                    let rows = value.trim().parse::<usize>().map_err(|error| {
                        format!("invalid_qwen4exp_cuda_full_attention_split_source_rows:{error}")
                    })?;
                    if !(64..=4096).contains(&rows) || rows % 64 != 0 {
                        return Err(format!(
                            "unsupported_qwen4exp_cuda_full_attention_split_source_rows:{rows}"
                        ));
                    }
                    rows
                }
                Err(std::env::VarError::NotPresent) => 128,
                Err(error) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_full_attention_split_source_rows_env:{error}"
                    ))
                }
            };
        let split_source_min_rows =
            match std::env::var("LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_SPLIT_SOURCE_MIN_ROWS") {
                Ok(value) => {
                    let rows = value.trim().parse::<usize>().map_err(|error| {
                        format!(
                            "invalid_qwen4exp_cuda_full_attention_split_source_min_rows:{error}"
                        )
                    })?;
                    if rows < split_source_chunk_rows || rows > 65_536 {
                        return Err(format!(
                            "unsupported_qwen4exp_cuda_full_attention_split_source_min_rows:{rows}"
                        ));
                    }
                    rows
                }
                Err(std::env::VarError::NotPresent) => 256,
                Err(error) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_full_attention_split_source_min_rows_env:{error}"
                    ))
                }
            };
        let gated_warp_value_reduce_enabled =
            match std::env::var("LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_WARP_VALUE_REDUCE_CANARY") {
                Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
                Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
                Ok(value) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_full_attention_warp_value_reduce:{value}"
                    ))
                }
                Err(std::env::VarError::NotPresent) => false,
                Err(error) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_full_attention_warp_value_reduce_env:{error}"
                    ))
                }
            };
        let gated_parallel_softmax_enabled =
            match std::env::var("LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_PARALLEL_SOFTMAX_CANARY") {
                Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
                Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
                Ok(value) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_full_attention_parallel_softmax:{value}"
                    ))
                }
                Err(std::env::VarError::NotPresent) => false,
                Err(error) => {
                    return Err(format!(
                        "invalid_qwen4exp_cuda_full_attention_parallel_softmax_env:{error}"
                    ))
                }
            };
        if u8::from(gated_split_source_enabled)
            + u8::from(gated_warp_value_reduce_enabled)
            + u8::from(gated_parallel_softmax_enabled)
            > 1
        {
            return Err(
                "qwen4exp_cuda_full_attention_decode_canaries_are_mutually_exclusive".into(),
            );
        }
        let gated_prompt_parallel_softmax_enabled = match std::env::var(
            "LOKAI_QWEN4EXP_CUDA_FULL_ATTENTION_PROMPT_PARALLEL_SOFTMAX_CANARY",
        ) {
            Ok(value) if matches!(value.trim(), "1" | "true" | "on") => true,
            Ok(value) if matches!(value.trim(), "0" | "false" | "off" | "") => false,
            Ok(value) => {
                return Err(format!(
                    "invalid_qwen4exp_cuda_full_attention_prompt_parallel_softmax:{value}"
                ))
            }
            Err(std::env::VarError::NotPresent) => false,
            Err(error) => {
                return Err(format!(
                    "invalid_qwen4exp_cuda_full_attention_prompt_parallel_softmax_env:{error}"
                ))
            }
        };
        Ok(Self {
            identity,
            stream_address,
            label,
            driver,
            handles,
            gated_split_source_enabled,
            gated_split_source_prepared_query_enabled,
            gated_split_source_grouped_query_heads,
            split_source_chunk_rows,
            split_source_min_rows,
            gated_warp_value_reduce_enabled,
            gated_parallel_softmax_enabled,
            gated_prompt_parallel_softmax_enabled,
            split_source_workspace: Mutex::new(None),
            _module: module,
        })
    }

    pub fn identity(&self) -> &StandardCausalAttentionKernelIdentity {
        &self.identity
    }

    pub fn stream_address(&self) -> u64 {
        self.stream_address
    }

    /// Explicit single-row projection candidate; BF16 operands, F32 reduction.
    /// Its reduction order differs from cuBLAS and needs model-level review.
    pub fn enqueue_bf16_gemv(
        &self,
        request: crate::bf16_projection_runtime::CudaBf16ProjectionRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        request.validate()?;
        if request.rows != 1 {
            return Err("standard_bf16_gemv_requires_single_row".into());
        }
        let mut input = request.input_bf16_device_address as usize as *const u16;
        let mut weight = request.weight_bf16_device_address as usize as *const u16;
        let mut output = request.output_f32_device_address as usize as *mut f32;
        let mut input_size = request.input_size as u64;
        let mut output_size = request.output_size as u64;
        let mut args = [(&mut input as *mut *const u16).cast(),
            (&mut weight as *mut *const u16).cast(), (&mut output as *mut *mut f32).cast(),
            (&mut input_size as *mut u64).cast(), (&mut output_size as *mut u64).cast()];
        let started = Instant::now();
        self.launch_raw(self.handles.bf16_gemv, request.output_size.div_ceil(4) as u32,
            128, 0, &mut args, "bf16_gemv")?;
        Ok(StandardCudaLaunchReceipt {
            schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
            operation: "bf16_single_row_projection_f32".into(),
            launch_count: 1, submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true, cache_rows_after: 0,
        })
    }

    pub fn enqueue_split_packed_query_gate_f32(
        &self,
        request: StandardPackedQueryGateSplitRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[
            request.packed_query_gate_f32_device_address,
            request.query_f32_device_address,
            request.gate_f32_device_address,
        ])?;
        let values = request
            .rows
            .checked_mul(request.heads)
            .and_then(|value| value.checked_mul(request.head_dim))
            .ok_or_else(|| "standard_packed_query_gate_values_overflow".to_string())?;
        if values == 0 || request.head_dim == 0 {
            return Err("standard_packed_query_gate_invalid_shape".into());
        }
        let started = Instant::now();
        let mut packed = request.packed_query_gate_f32_device_address as usize as *const f32;
        let mut query = request.query_f32_device_address as usize as *mut f32;
        let mut gate = request.gate_f32_device_address as usize as *mut f32;
        let mut values_u64 = values as u64;
        let mut head_dim = request.head_dim as u64;
        let mut args = [
            (&mut packed as *mut *const f32).cast(),
            (&mut query as *mut *mut f32).cast(),
            (&mut gate as *mut *mut f32).cast(),
            (&mut values_u64 as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
        ];
        let blocks = values.div_ceil(256).min(65_535) as u32;
        self.launch_raw(
            self.handles.split_packed_query_gate_f32,
            blocks,
            256,
            0,
            &mut args,
            "split_packed_query_gate_f32",
        )?;
        Ok(StandardCudaLaunchReceipt {
            schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
            operation: "split_packed_query_gate_f32".into(),
            launch_count: 1,
            submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true,
            cache_rows_after: 0,
        })
    }

    pub fn enqueue_rmsnorm_bf16(
        &self,
        request: StandardRmsNormBf16Request,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[
            request.input_f32_device_address,
            request.scale_bf16_device_address,
            request.output_bf16_device_address,
        ])?;
        validate_rows_cols(request.rows, request.cols, request.epsilon)?;
        let mut input = request.input_f32_device_address as usize as *const f32;
        let mut scale = request.scale_bf16_device_address as usize as *const u16;
        let mut output = request.output_bf16_device_address as usize as *mut u16;
        let mut rows = request.rows as u64;
        let mut cols = request.cols as u64;
        let mut epsilon = request.epsilon;
        let mut args = [
            (&mut input as *mut *const f32).cast(),
            (&mut scale as *mut *const u16).cast(),
            (&mut output as *mut *mut u16).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut cols as *mut u64).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch(
            self.handles.rmsnorm_bf16,
            request.rows.min(65_535) as u32,
            256,
            0,
            &mut args,
            "rmsnorm_bf16",
            1,
            0,
        )
    }

    pub fn enqueue_residual_rmsnorm_bf16(
        &self,
        request: StandardResidualRmsNormBf16Request,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[
            request.residual_f32_device_address,
            request.delta_f32_device_address,
            request.scale_bf16_device_address,
            request.output_bf16_device_address,
        ])?;
        validate_rows_cols(request.rows, request.cols, request.epsilon)?;
        let mut residual = request.residual_f32_device_address as usize as *mut f32;
        let mut delta = request.delta_f32_device_address as usize as *const f32;
        let mut scale = request.scale_bf16_device_address as usize as *const u16;
        let mut output = request.output_bf16_device_address as usize as *mut u16;
        let mut rows = request.rows as u64;
        let mut cols = request.cols as u64;
        let mut epsilon = request.epsilon;
        let mut args = [
            (&mut residual as *mut *mut f32).cast(),
            (&mut delta as *mut *const f32).cast(),
            (&mut scale as *mut *const u16).cast(),
            (&mut output as *mut *mut u16).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut cols as *mut u64).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch(
            self.handles.residual_rmsnorm_bf16,
            request.rows.min(65_535) as u32,
            256,
            0,
            &mut args,
            "residual_rmsnorm_bf16",
            1,
            0,
        )
    }

    pub fn enqueue_silu_mul_bf16(
        &self,
        request: StandardSiluMulBf16Request,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[
            request.gate_f32_device_address,
            request.up_f32_device_address,
            request.output_bf16_device_address,
        ])?;
        if request.values == 0 {
            return Err("standard_silu_mul_empty".into());
        }
        let mut gate = request.gate_f32_device_address as usize as *const f32;
        let mut up = request.up_f32_device_address as usize as *const f32;
        let mut output = request.output_bf16_device_address as usize as *mut u16;
        let mut values = request.values as u64;
        let mut args = [
            (&mut gate as *mut *const f32).cast(),
            (&mut up as *mut *const f32).cast(),
            (&mut output as *mut *mut u16).cast(),
            (&mut values as *mut u64).cast(),
        ];
        let grid = ((request.values + 255) / 256).min(65_535) as u32;
        self.launch(
            self.handles.silu_mul_bf16,
            grid,
            256,
            0,
            &mut args,
            "silu_mul_bf16",
            1,
            0,
        )
    }

    pub fn enqueue_residual_add(
        &self,
        request: StandardResidualAddRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[
            request.residual_f32_device_address,
            request.delta_f32_device_address,
        ])?;
        if request.values == 0 {
            return Err("standard_residual_add_empty".into());
        }
        let mut residual = request.residual_f32_device_address as usize as *mut f32;
        let mut delta = request.delta_f32_device_address as usize as *const f32;
        let mut values = request.values as u64;
        let mut args = [
            (&mut residual as *mut *mut f32).cast(),
            (&mut delta as *mut *const f32).cast(),
            (&mut values as *mut u64).cast(),
        ];
        let grid = ((request.values + 255) / 256).min(65_535) as u32;
        self.launch(
            self.handles.residual_add,
            grid,
            256,
            0,
            &mut args,
            "residual_add_f32",
            1,
            0,
        )
    }

    pub fn enqueue_bf16_embedding(
        &self,
        request: StandardBf16EmbeddingRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[
            request.embedding_bf16_device_address,
            request.hidden_f32_device_address,
        ])?;
        if request.hidden_size == 0
            || request.vocabulary_size == 0
            || request.token_id >= request.vocabulary_size
        {
            return Err("standard_bf16_embedding_invalid_shape".into());
        }
        let mut embedding = request.embedding_bf16_device_address as usize as *const u16;
        let mut token_id = request.token_id as u64;
        let mut hidden = request.hidden_f32_device_address as usize as *mut f32;
        let mut vocabulary_size = request.vocabulary_size as u64;
        let mut hidden_size = request.hidden_size as u64;
        let mut args = [
            (&mut embedding as *mut *const u16).cast(),
            (&mut token_id as *mut u64).cast(),
            (&mut hidden as *mut *mut f32).cast(),
            (&mut vocabulary_size as *mut u64).cast(),
            (&mut hidden_size as *mut u64).cast(),
        ];
        let grid = request.hidden_size.div_ceil(256).min(65_535) as u32;
        self.launch(
            self.handles.bf16_embedding,
            grid,
            256,
            0,
            &mut args,
            "bf16_embedding",
            1,
            0,
        )
    }

    pub fn enqueue_bf16_embedding_rows(
        &self,
        request: StandardBf16EmbeddingRowsRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[
            request.embedding_bf16_device_address,
            request.token_ids_u32_device_address,
            request.hidden_f32_device_address,
        ])?;
        if request.rows == 0
            || request.rows > 65_535
            || request.hidden_size == 0
            || request.vocabulary_size == 0
        {
            return Err("standard_bf16_embedding_rows_invalid_shape".into());
        }
        let mut embedding = request.embedding_bf16_device_address as usize as *const u16;
        let mut token_ids = request.token_ids_u32_device_address as usize as *const u32;
        let mut hidden = request.hidden_f32_device_address as usize as *mut f32;
        let mut rows = request.rows as u64;
        let mut vocabulary_size = request.vocabulary_size as u64;
        let mut hidden_size = request.hidden_size as u64;
        let mut args = [
            (&mut embedding as *mut *const u16).cast(),
            (&mut token_ids as *mut *const u32).cast(),
            (&mut hidden as *mut *mut f32).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut vocabulary_size as *mut u64).cast(),
            (&mut hidden_size as *mut u64).cast(),
        ];
        self.launch(
            self.handles.bf16_embedding_rows,
            request.rows as u32,
            256,
            0,
            &mut args,
            "bf16_embedding_rows",
            1,
            0,
        )
    }

    pub fn enqueue_zero_u64(
        &self,
        output_u64_device_address: u64,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[output_u64_device_address])?;
        let mut output = output_u64_device_address as usize as *mut u64;
        let mut args = [(&mut output as *mut *mut u64).cast()];
        self.launch(self.handles.zero_u64, 1, 1, 0, &mut args, "zero_u64", 1, 0)
    }

    pub fn enqueue_set_u64(
        &self,
        output_u64_device_address: u64,
        value: u64,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[output_u64_device_address])?;
        let mut output = output_u64_device_address as usize as *mut u64;
        let mut value = value;
        let mut args = [
            (&mut output as *mut *mut u64).cast(),
            (&mut value as *mut u64).cast(),
        ];
        self.launch(self.handles.set_u64, 1, 1, 0, &mut args, "set_u64", 1, 0)
    }

    pub fn enqueue_topk(
        &self,
        request: StandardTopKRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        validate_addresses(&[
            request.input_values_f32_device_address,
            request.output_values_f32_device_address,
            request.output_indices_i64_device_address,
            request.nonfinite_count_u64_device_address,
        ])?;
        if request.input_indices_i64_device_address == Some(0)
            || request.input_columns == 0
            || request.segment_columns == 0
            || request.top_k == 0
            || request.top_k > 256
        {
            return Err("standard_topk_invalid_shape".into());
        }
        let segments = request.input_columns.div_ceil(request.segment_columns);
        let grid = u32::try_from(segments)
            .map_err(|_| "standard_topk_segment_count_overflow".to_string())?;
        let mut input_values = request.input_values_f32_device_address as usize as *mut f32;
        let mut input_indices = request
            .input_indices_i64_device_address
            .map(|address| address as usize as *const i64)
            .unwrap_or(std::ptr::null());
        let mut output_values = request.output_values_f32_device_address as usize as *mut f32;
        let mut output_indices = request.output_indices_i64_device_address as usize as *mut i64;
        let mut nonfinite = request.nonfinite_count_u64_device_address as usize as *mut u64;
        let mut input_columns = request.input_columns as u64;
        let mut segment_columns = request.segment_columns as u64;
        let mut top_k = request.top_k as u64;
        let mut check_nonfinite = i32::from(request.check_nonfinite);
        let mut args = [
            (&mut input_values as *mut *mut f32).cast(),
            (&mut input_indices as *mut *const i64).cast(),
            (&mut output_values as *mut *mut f32).cast(),
            (&mut output_indices as *mut *mut i64).cast(),
            (&mut nonfinite as *mut *mut u64).cast(),
            (&mut input_columns as *mut u64).cast(),
            (&mut segment_columns as *mut u64).cast(),
            (&mut top_k as *mut u64).cast(),
            (&mut check_nonfinite as *mut i32).cast(),
        ];
        self.launch(self.handles.topk, grid, 256, 0, &mut args, "topk", 1, 0)
    }

    pub fn enqueue_causal_gqa(
        &self,
        request: StandardCausalGqaRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        request.geometry.validate()?;
        validate_addresses(&[
            request.projected_q_f32_device_address,
            request.projected_k_f32_device_address,
            request.projected_v_f32_device_address,
            request.q_norm_bf16_device_address,
            request.k_norm_bf16_device_address,
            request.rotary_cos_f32_device_address,
            request.rotary_sin_f32_device_address,
            request.k_cache_f32_device_address,
            request.v_cache_f32_device_address,
            request.output_bf16_device_address,
        ])?;
        if request.cache_rows_before >= request.cache_capacity_rows {
            return Err(format!(
                "standard_causal_attention_cache_full:{}:{}",
                request.cache_rows_before, request.cache_capacity_rows
            ));
        }
        if !request.rope_theta.is_finite()
            || request.rope_theta <= 0.0
            || !request.epsilon.is_finite()
            || request.epsilon <= 0.0
        {
            return Err("standard_causal_attention_invalid_numeric_policy".into());
        }
        let started = Instant::now();
        let position = request.cache_rows_before;
        self.launch_rope(&request, position)?;
        self.launch_append(&request, position)?;
        self.launch_attention(&request, position + 1)?;
        Ok(StandardCudaLaunchReceipt {
            schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
            operation: "causal_gqa_pb1".into(),
            launch_count: 3,
            submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true,
            cache_rows_after: (position + 1) as u64,
        })
    }

    pub fn enqueue_causal_gqa_rows(
        &self,
        request: StandardCausalGqaRowsRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        self.enqueue_causal_gqa_rows_impl(request, false, false, false, false)
    }

    pub fn enqueue_causal_gqa_rows_source_tiled(
        &self,
        request: StandardCausalGqaRowsRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        self.enqueue_causal_gqa_rows_impl(request, true, false, false, false)
    }

    /// Tile-parallel softmax uses the same packed causal state but changes the
    /// floating reduction order. Callers must qualify complete model work.
    pub fn enqueue_causal_gqa_rows_parallel_softmax(
        &self,
        request: StandardCausalGqaRowsRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        self.enqueue_causal_gqa_rows_impl(request, true, true, false, false)
    }

    /// Prepare the same KV state for a separately qualified attention provider.
    pub fn enqueue_causal_gqa_rows_append_only(
        &self,
        request: StandardCausalGqaRowsRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        self.enqueue_causal_gqa_rows_impl(request, false, false, true, false)
    }

    pub fn enqueue_causal_gqa_rows_source_split(
        &self,
        request: StandardCausalGqaRowsRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        if request.rows != 1 {
            return Err("standard_source_split_requires_single_decode_row".into());
        }
        self.enqueue_causal_gqa_rows_impl(request, true, true, false, true)
    }

    fn enqueue_causal_gqa_rows_impl(
        &self,
        request: StandardCausalGqaRowsRequest,
        source_tiled: bool,
        parallel_softmax: bool,
        append_only: bool,
        source_split: bool,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        request.geometry.validate()?;
        validate_addresses(&[
            request.projected_q_f32_device_address,
            request.projected_k_f32_device_address,
            request.projected_v_f32_device_address,
            request.q_norm_bf16_device_address,
            request.k_norm_bf16_device_address,
            request.k_cache_f32_device_address,
            request.v_cache_f32_device_address,
            request.output_bf16_device_address,
        ])?;
        let cache_rows_after = request
            .cache_rows_before
            .checked_add(request.rows)
            .ok_or_else(|| "standard_causal_attention_rows_overflow".to_string())?;
        let attention_work = request
            .rows
            .checked_mul(request.geometry.heads)
            .ok_or_else(|| "standard_causal_attention_rows_grid_overflow".to_string())?;
        let append_work = request
            .rows
            .checked_mul(request.geometry.kv_heads)
            .ok_or_else(|| "standard_causal_append_rows_grid_overflow".to_string())?;
        if request.rows == 0
            || cache_rows_after > request.cache_capacity_rows
            || attention_work > 65_535
            || append_work > 65_535
            || !request.rope_theta.is_finite()
            || request.rope_theta <= 0.0
            || !request.epsilon.is_finite()
            || request.epsilon <= 0.0
        {
            return Err("standard_causal_attention_rows_invalid_shape".into());
        }
        let started = Instant::now();
        let geometry = request.geometry;
        let mut q = request.projected_q_f32_device_address as usize as *const f32;
        let mut k = request.projected_k_f32_device_address as usize as *const f32;
        let mut v = request.projected_v_f32_device_address as usize as *const f32;
        let mut q_norm = request.q_norm_bf16_device_address as usize as *const u16;
        let mut k_norm = request.k_norm_bf16_device_address as usize as *const u16;
        let mut k_cache = request.k_cache_f32_device_address as usize as *mut f32;
        let mut v_cache = request.v_cache_f32_device_address as usize as *mut f32;
        let mut output = request.output_bf16_device_address as usize as *mut u16;
        let mut cache_rows_before = request.cache_rows_before as u64;
        let mut rows = request.rows as u64;
        let mut heads = geometry.heads as u64;
        let mut kv_heads = geometry.kv_heads as u64;
        let mut head_dim = geometry.head_dim as u64;
        let mut rope_dim = geometry.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut append_args = [
            (&mut k as *mut *const f32).cast(),
            (&mut v as *mut *const f32).cast(),
            (&mut k_norm as *mut *const u16).cast(),
            (&mut k_cache as *mut *mut f32).cast(),
            (&mut v_cache as *mut *mut f32).cast(),
            (&mut cache_rows_before as *mut u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut kv_heads as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch_raw(
            self.handles.append_kv_rows,
            append_work as u32,
            geometry.head_dim as u32,
            geometry.head_dim * std::mem::size_of::<f32>(),
            &mut append_args,
            "append_kv_rows",
        )?;
        if append_only {
            return Ok(StandardCudaLaunchReceipt {
                schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
                control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
                operation: "causal_gqa_append_only".into(),
                launch_count: 1,
                submission_elapsed_us: elapsed_us(started),
                completion_deferred_to_caller: true,
                cache_rows_after: cache_rows_after as u64,
            });
        }
        let mut attention_args = [
            (&mut q as *mut *const f32).cast(),
            (&mut q_norm as *mut *const u16).cast(),
            (&mut k_cache as *mut *mut f32).cast(),
            (&mut v_cache as *mut *mut f32).cast(),
            (&mut output as *mut *mut u16).cast(),
            (&mut cache_rows_before as *mut u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut heads as *mut u64).cast(),
            (&mut kv_heads as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        let shared_values = geometry
            .head_dim
            .checked_mul(2)
            .and_then(|value| value.checked_add(if source_tiled { 64 * 3 + 1 } else { 3 }))
            .ok_or_else(|| "standard_causal_attention_rows_shared_overflow".to_string())?;
        if source_split {
            let chunk_rows = self.split_source_chunk_rows;
            let chunks = cache_rows_after.div_ceil(chunk_rows);
            let capacity_chunks = request.cache_capacity_rows.div_ceil(chunk_rows);
            let scalars = geometry
                .heads
                .checked_mul(capacity_chunks)
                .ok_or("standard_split_scalar_overflow")?;
            let values = scalars
                .checked_mul(geometry.head_dim)
                .ok_or("standard_split_value_overflow")?;
            let bytes = values
                .checked_add(
                    scalars
                        .checked_mul(2)
                        .ok_or("standard_split_scalar_overflow")?,
                )
                .and_then(|n| n.checked_mul(4))
                .ok_or("standard_split_workspace_overflow")?;
            let grid = geometry
                .heads
                .checked_mul(chunks)
                .ok_or("standard_split_grid_overflow")?;
            if grid > 65_535 {
                return Err("standard_split_grid_out_of_range".into());
            }
            let address = {
                let mut workspace = self
                    .split_source_workspace
                    .lock()
                    .map_err(|_| "standard_split_workspace_poisoned")?;
                if workspace
                    .as_ref()
                    .is_none_or(|buffer| buffer.bytes() < bytes)
                {
                    *workspace = Some(CudaSessionWorkspace::allocate(
                        bytes,
                        "standard_split_bf16",
                    )?);
                }
                workspace
                    .as_ref()
                    .ok_or("standard_split_workspace_missing")?
                    .address()
            };
            let mut partial_values = address as usize as *mut f32;
            let mut partial_max = address
                .checked_add((values * 4) as u64)
                .ok_or("standard_split_address_overflow")?
                as usize as *mut f32;
            let mut partial_sum = address
                .checked_add(((values + scalars) * 4) as u64)
                .ok_or("standard_split_address_overflow")?
                as usize as *mut f32;
            let mut chunks = chunks as u64;
            let mut chunk_rows = chunk_rows as u64;
            let extra_args = [
                (&mut partial_values as *mut *mut f32).cast(),
                (&mut partial_max as *mut *mut f32).cast(),
                (&mut partial_sum as *mut *mut f32).cast(),
                (&mut chunks as *mut u64).cast(),
                (&mut chunk_rows as *mut u64).cast(),
            ];
            let mut split_args: [*mut c_void; 18] = std::array::from_fn(|index| {
                if index < attention_args.len() { attention_args[index] }
                else { extra_args[index - attention_args.len()] }
            });
            self.launch_raw(
                self.handles.attention_rows_split_softmax_bf16,
                grid as u32,
                geometry.head_dim as u32,
                shared_values * 4,
                &mut split_args,
                "standard_split_softmax",
            )?;
            let mut unused_gate = std::ptr::null::<f32>();
            let mut merge_args = [
                (&mut unused_gate as *mut *const f32).cast(),
                (&mut partial_values as *mut *mut f32).cast(),
                (&mut partial_max as *mut *mut f32).cast(),
                (&mut partial_sum as *mut *mut f32).cast(),
                (&mut output as *mut *mut u16).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut chunks as *mut u64).cast(),
            ];
            self.launch_raw(
                self.handles.attention_rows_split_merge_bf16,
                geometry.heads as u32,
                geometry.head_dim as u32,
                3 * 4,
                &mut merge_args,
                "standard_split_merge",
            )?;
            return Ok(StandardCudaLaunchReceipt {
                schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
                control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
                operation: "causal_gqa_decode_split_source_bf16".into(),
                launch_count: 3,
                submission_elapsed_us: elapsed_us(started),
                completion_deferred_to_caller: true,
                cache_rows_after: cache_rows_after as u64,
            });
        }
        self.launch_raw(
            if parallel_softmax {
                self.handles.attention_rows_parallel_softmax_bf16
            } else if source_tiled {
                self.handles.attention_rows_source_tiled
            } else {
                self.handles.attention_rows
            },
            attention_work as u32,
            geometry.head_dim as u32,
            shared_values * std::mem::size_of::<f32>(),
            &mut attention_args,
            "attention_rows",
        )?;
        Ok(StandardCudaLaunchReceipt {
            schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
            operation: if parallel_softmax {
                "causal_gqa_prompt_rows_parallel_softmax"
            } else if source_tiled {
                "causal_gqa_prompt_rows_source_tiled"
            } else {
                "causal_gqa_prompt_rows"
            }
            .into(),
            launch_count: 2,
            submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true,
            cache_rows_after: cache_rows_after as u64,
        })
    }

    pub fn enqueue_gated_append_kv_rows(
        &self,
        request: &StandardCausalGqaGatedRowsRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        request.geometry.validate()?;
        validate_addresses(&[
            request.projected_k_f32_device_address,
            request.projected_v_f32_device_address,
            request.k_norm_f32_device_address,
            request.k_cache_f32_device_address,
            request.v_cache_f32_device_address,
        ])?;
        if request
            .cache_rows_before_device_address
            .is_some_and(|address| address == 0)
        {
            return Err("standard_causal_attention_null_device_position".into());
        }
        let cache_rows_after = request
            .cache_rows_before
            .checked_add(request.rows)
            .ok_or_else(|| "standard_causal_append_gated_rows_overflow".to_string())?;
        let append_work = request
            .rows
            .checked_mul(request.geometry.kv_heads)
            .ok_or_else(|| "standard_causal_append_gated_rows_grid_overflow".to_string())?;
        if request.rows == 0
            || cache_rows_after > request.cache_capacity_rows
            || append_work > 65_535
            || !request.rope_theta.is_finite()
            || request.rope_theta <= 0.0
            || !request.epsilon.is_finite()
            || request.epsilon <= 0.0
        {
            return Err("standard_causal_append_gated_rows_invalid_shape".into());
        }

        let started = Instant::now();
        let geometry = request.geometry;
        let mut k = request.projected_k_f32_device_address as usize as *const f32;
        let mut v = request.projected_v_f32_device_address as usize as *const f32;
        let mut k_norm = request.k_norm_f32_device_address as usize as *const f32;
        let mut k_cache = request.k_cache_f32_device_address as usize as *mut f32;
        let mut v_cache = request.v_cache_f32_device_address as usize as *mut f32;
        let mut cache_rows_before = request.cache_rows_before as u64;
        let mut cache_rows_before_device =
            request.cache_rows_before_device_address.unwrap_or(0) as usize as *const u64;
        let mut rows = request.rows as u64;
        let mut kv_heads = geometry.kv_heads as u64;
        let mut head_dim = geometry.head_dim as u64;
        let mut rope_dim = geometry.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut append_args = [
            (&mut k as *mut *const f32).cast(),
            (&mut v as *mut *const f32).cast(),
            (&mut k_norm as *mut *const f32).cast(),
            (&mut k_cache as *mut *mut f32).cast(),
            (&mut v_cache as *mut *mut f32).cast(),
            (&mut cache_rows_before as *mut u64).cast(),
            (&mut cache_rows_before_device as *mut *const u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut kv_heads as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch_raw(
            self.handles.append_kv_rows_norm_f32,
            append_work as u32,
            geometry.head_dim as u32,
            geometry.head_dim * std::mem::size_of::<f32>(),
            &mut append_args,
            "append_kv_rows_norm_f32",
        )?;
        Ok(StandardCudaLaunchReceipt {
            schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
            operation: "append_kv_rows_norm_f32".into(),
            launch_count: 1,
            submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true,
            cache_rows_after: cache_rows_after as u64,
        })
    }

    pub fn enqueue_causal_gqa_gated_rows_source_tiled(
        &self,
        request: StandardCausalGqaGatedRowsRequest,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        request.geometry.validate()?;
        validate_addresses(&[
            request.projected_q_f32_device_address,
            request.projected_gate_f32_device_address,
            request.projected_k_f32_device_address,
            request.projected_v_f32_device_address,
            request.q_norm_f32_device_address,
            request.k_norm_f32_device_address,
            request.k_cache_f32_device_address,
            request.v_cache_f32_device_address,
            request.output_f32_device_address,
        ])?;
        if request
            .cache_rows_before_device_address
            .is_some_and(|address| address == 0)
        {
            return Err("standard_causal_attention_null_device_position".into());
        }
        let cache_rows_after = request
            .cache_rows_before
            .checked_add(request.rows)
            .ok_or_else(|| "standard_causal_attention_gated_rows_overflow".to_string())?;
        let attention_work = request
            .rows
            .checked_mul(request.geometry.heads)
            .ok_or_else(|| "standard_causal_attention_gated_rows_grid_overflow".to_string())?;
        let append_work = request
            .rows
            .checked_mul(request.geometry.kv_heads)
            .ok_or_else(|| "standard_causal_append_gated_rows_grid_overflow".to_string())?;
        if request.rows == 0
            || cache_rows_after > request.cache_capacity_rows
            || attention_work > 65_535
            || append_work > 65_535
            || !request.rope_theta.is_finite()
            || request.rope_theta <= 0.0
            || !request.epsilon.is_finite()
            || request.epsilon <= 0.0
        {
            return Err("standard_causal_attention_gated_rows_invalid_shape".into());
        }

        let started = Instant::now();
        let geometry = request.geometry;
        let mut q = request.projected_q_f32_device_address as usize as *const f32;
        let mut gate = request.projected_gate_f32_device_address as usize as *const f32;
        let mut k = request.projected_k_f32_device_address as usize as *const f32;
        let mut v = request.projected_v_f32_device_address as usize as *const f32;
        let mut q_norm = request.q_norm_f32_device_address as usize as *const f32;
        let mut k_norm = request.k_norm_f32_device_address as usize as *const f32;
        let mut k_cache = request.k_cache_f32_device_address as usize as *mut f32;
        let mut v_cache = request.v_cache_f32_device_address as usize as *mut f32;
        let mut output = request.output_f32_device_address as usize as *mut f32;
        let mut cache_rows_before = request.cache_rows_before as u64;
        let mut cache_rows_before_device =
            request.cache_rows_before_device_address.unwrap_or(0) as usize as *const u64;
        let mut rows = request.rows as u64;
        let mut heads = geometry.heads as u64;
        let mut kv_heads = geometry.kv_heads as u64;
        let mut head_dim = geometry.head_dim as u64;
        let mut rope_dim = geometry.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut epsilon = request.epsilon;
        let mut append_args = [
            (&mut k as *mut *const f32).cast(),
            (&mut v as *mut *const f32).cast(),
            (&mut k_norm as *mut *const f32).cast(),
            (&mut k_cache as *mut *mut f32).cast(),
            (&mut v_cache as *mut *mut f32).cast(),
            (&mut cache_rows_before as *mut u64).cast(),
            (&mut cache_rows_before_device as *mut *const u64).cast(),
            (&mut rows as *mut u64).cast(),
            (&mut kv_heads as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch_raw(
            self.handles.append_kv_rows_norm_f32,
            append_work as u32,
            geometry.head_dim as u32,
            geometry.head_dim * std::mem::size_of::<f32>(),
            &mut append_args,
            "append_kv_rows_norm_f32",
        )?;

        let gated_split_source = request.rows == 1
            && self.gated_split_source_enabled
            && cache_rows_after >= self.split_source_min_rows;
        let gated_warp_value_reduce = request.rows == 1 && self.gated_warp_value_reduce_enabled;
        let gated_parallel_softmax = if request.rows == 1 {
            self.gated_parallel_softmax_enabled
        } else {
            self.gated_prompt_parallel_softmax_enabled
        };
        let (attention_operation, attention_launch_count) = if gated_split_source {
            let active_chunks = cache_rows_after.div_ceil(self.split_source_chunk_rows);
            let capacity_chunks = request
                .cache_capacity_rows
                .div_ceil(self.split_source_chunk_rows);
            let partial_values = geometry
                .heads
                .checked_mul(capacity_chunks)
                .and_then(|value| value.checked_mul(geometry.head_dim))
                .ok_or_else(|| "standard_causal_attention_split_values_overflow".to_string())?;
            let partial_scalars = geometry
                .heads
                .checked_mul(capacity_chunks)
                .ok_or_else(|| "standard_causal_attention_split_scalars_overflow".to_string())?;
            let prepared_query_values = geometry
                .heads
                .checked_mul(geometry.head_dim)
                .ok_or_else(|| "standard_causal_attention_prepared_query_overflow".to_string())?;
            let prepared_query_bytes = prepared_query_values
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| "standard_causal_attention_prepared_query_overflow".to_string())?;
            let partial_values_bytes = partial_values
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| "standard_causal_attention_split_values_overflow".to_string())?;
            let partial_scalars_bytes = partial_scalars
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| "standard_causal_attention_split_scalars_overflow".to_string())?;
            let workspace_bytes = prepared_query_bytes
                .checked_add(partial_values_bytes)
                .and_then(|value| value.checked_add(partial_scalars_bytes.saturating_mul(2)))
                .ok_or_else(|| "standard_causal_attention_split_workspace_overflow".to_string())?;
            let workspace_address = {
                let mut workspace = self.split_source_workspace.lock().map_err(|_| {
                    "standard_causal_attention_split_workspace_poisoned".to_string()
                })?;
                if workspace
                    .as_ref()
                    .is_none_or(|allocation| allocation.bytes() < workspace_bytes)
                {
                    *workspace = Some(CudaSessionWorkspace::allocate(
                        workspace_bytes,
                        "standard_causal_attention.split_source.v1",
                    )?);
                }
                workspace
                    .as_ref()
                    .ok_or_else(|| "standard_causal_attention_split_workspace_missing".to_string())?
                    .address()
            };
            let mut prepared_query_address = workspace_address as usize as *mut f32;
            let mut partial_values_address =
                workspace_address.saturating_add(prepared_query_bytes as u64) as usize as *mut f32;
            let mut partial_max_address = workspace_address
                .saturating_add(prepared_query_bytes as u64)
                .saturating_add(partial_values_bytes as u64)
                as usize as *mut f32;
            let mut partial_sum_address = workspace_address
                .saturating_add(prepared_query_bytes as u64)
                .saturating_add(partial_values_bytes as u64)
                .saturating_add(partial_scalars_bytes as u64)
                as usize as *mut f32;
            let mut active_chunks_u64 = active_chunks as u64;
            let mut source_chunk_rows = self.split_source_chunk_rows as u64;
            let query_heads_per_kv = geometry.heads / geometry.kv_heads;
            let grouped_query_heads = self.gated_split_source_grouped_query_heads;
            let grouped_query = grouped_query_heads > 0
                && geometry.head_dim == 128
                && query_heads_per_kv >= grouped_query_heads
                && query_heads_per_kv % grouped_query_heads == 0;
            let prepared_query = self.gated_split_source_prepared_query_enabled && !grouped_query;
            if prepared_query {
                let mut prepare_args = [
                    (&mut q as *mut *const f32).cast(),
                    (&mut q_norm as *mut *const f32).cast(),
                    (&mut prepared_query_address as *mut *mut f32).cast(),
                    (&mut cache_rows_before as *mut u64).cast(),
                    (&mut cache_rows_before_device as *mut *const u64).cast(),
                    (&mut heads as *mut u64).cast(),
                    (&mut head_dim as *mut u64).cast(),
                    (&mut rope_dim as *mut u64).cast(),
                    (&mut rope_theta as *mut f32).cast(),
                    (&mut epsilon as *mut f32).cast(),
                ];
                self.launch_raw(
                    self.handles.prepare_split_query_f32,
                    geometry.heads as u32,
                    geometry.head_dim as u32,
                    geometry.head_dim * std::mem::size_of::<f32>(),
                    &mut prepare_args,
                    "prepare_split_query_f32",
                )?;
            }
            let mut split_query = if prepared_query {
                prepared_query_address as *const f32
            } else {
                q
            };
            let mut prepared_query_u32 = u32::from(prepared_query);
            let mut split_args = [
                (&mut split_query as *mut *const f32).cast(),
                (&mut q_norm as *mut *const f32).cast(),
                (&mut k_cache as *mut *mut f32).cast(),
                (&mut v_cache as *mut *mut f32).cast(),
                (&mut partial_values_address as *mut *mut f32).cast(),
                (&mut partial_max_address as *mut *mut f32).cast(),
                (&mut partial_sum_address as *mut *mut f32).cast(),
                (&mut cache_rows_before as *mut u64).cast(),
                (&mut cache_rows_before_device as *mut *const u64).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta as *mut f32).cast(),
                (&mut epsilon as *mut f32).cast(),
                (&mut active_chunks_u64 as *mut u64).cast(),
                (&mut source_chunk_rows as *mut u64).cast(),
                (&mut prepared_query_u32 as *mut u32).cast(),
            ];
            if grouped_query {
                let grouped_heads = geometry.heads / grouped_query_heads;
                let split_work = grouped_heads
                    .checked_mul(active_chunks)
                    .ok_or_else(|| "standard_causal_attention_split_grid_overflow".to_string())?;
                let shared_f32 = geometry
                    .head_dim
                    .checked_mul(grouped_query_heads * 2)
                    .and_then(|value| value.checked_add(64 * 3 * grouped_query_heads))
                    .and_then(|value| value.checked_add(64 * geometry.head_dim))
                    .ok_or_else(|| {
                        "standard_causal_attention_grouped_query_shared_overflow".to_string()
                    })?;
                self.launch_raw(
                    self.handles
                        .attention_rows_source_split_grouped_query_gated_f32,
                    split_work as u32,
                    (geometry.head_dim * grouped_query_heads) as u32,
                    shared_f32 * std::mem::size_of::<f32>(),
                    &mut split_args,
                    "attention_rows_source_split_grouped_query_gated_f32",
                )?;
            } else {
                let split_work = geometry
                    .heads
                    .checked_mul(active_chunks)
                    .ok_or_else(|| "standard_causal_attention_split_grid_overflow".to_string())?;
                self.launch_raw(
                    self.handles.attention_rows_source_split_gated_f32,
                    split_work as u32,
                    geometry.head_dim as u32,
                    (geometry.head_dim * 2 + 64 * 3 + 1) * std::mem::size_of::<f32>(),
                    &mut split_args,
                    "attention_rows_source_split_gated_f32",
                )?;
            }
            let mut merge_args = [
                (&mut gate as *mut *const f32).cast(),
                (&mut partial_values_address as *mut *mut f32).cast(),
                (&mut partial_max_address as *mut *mut f32).cast(),
                (&mut partial_sum_address as *mut *mut f32).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut active_chunks_u64 as *mut u64).cast(),
            ];
            self.launch_raw(
                self.handles.attention_rows_source_split_merge_gated_f32,
                geometry.heads as u32,
                geometry.head_dim as u32,
                3 * std::mem::size_of::<f32>(),
                &mut merge_args,
                "attention_rows_source_split_merge_gated_f32",
            )?;
            (
                if grouped_query {
                    match grouped_query_heads {
                        2 => "causal_gqa_decode_split_source_grouped_query2_gated_f32",
                        4 => "causal_gqa_decode_split_source_grouped_query4_gated_f32",
                        _ => unreachable!(),
                    }
                } else {
                    if prepared_query {
                        "causal_gqa_decode_split_source_prepared_query_gated_f32"
                    } else {
                        "causal_gqa_decode_split_source_gated_f32"
                    }
                },
                if prepared_query { 3 } else { 2 },
            )
        } else {
            let mut attention_args = [
                (&mut q as *mut *const f32).cast(),
                (&mut gate as *mut *const f32).cast(),
                (&mut q_norm as *mut *const f32).cast(),
                (&mut k_cache as *mut *mut f32).cast(),
                (&mut v_cache as *mut *mut f32).cast(),
                (&mut output as *mut *mut f32).cast(),
                (&mut cache_rows_before as *mut u64).cast(),
                (&mut cache_rows_before_device as *mut *const u64).cast(),
                (&mut rows as *mut u64).cast(),
                (&mut heads as *mut u64).cast(),
                (&mut kv_heads as *mut u64).cast(),
                (&mut head_dim as *mut u64).cast(),
                (&mut rope_dim as *mut u64).cast(),
                (&mut rope_theta as *mut f32).cast(),
                (&mut epsilon as *mut f32).cast(),
            ];
            let warp_value_partials = if gated_warp_value_reduce {
                geometry
                    .head_dim
                    .checked_mul(geometry.head_dim / 32)
                    .and_then(|value| value.checked_add(1))
                    .ok_or_else(|| {
                        "standard_causal_attention_warp_value_shared_overflow".to_string()
                    })?
            } else {
                0
            };
            let shared_values = geometry
                .head_dim
                .checked_mul(2)
                .and_then(|value| value.checked_add(64 * 3 + 1))
                .and_then(|value| value.checked_add(warp_value_partials))
                .ok_or_else(|| {
                    "standard_causal_attention_gated_rows_shared_overflow".to_string()
                })?;
            let (function, operation) = if gated_warp_value_reduce {
                (
                    self.handles
                        .attention_rows_source_tiled_gated_warp_value_reduce_f32,
                    "attention_rows_source_tiled_gated_warp_value_reduce_f32",
                )
            } else if gated_parallel_softmax {
                (
                    self.handles
                        .attention_rows_source_tiled_gated_parallel_softmax_f32,
                    "attention_rows_source_tiled_gated_parallel_softmax_f32",
                )
            } else {
                (
                    self.handles.attention_rows_source_tiled_gated_f32,
                    "attention_rows_source_tiled_gated_f32",
                )
            };
            self.launch_raw(
                function,
                attention_work as u32,
                geometry.head_dim as u32,
                shared_values * std::mem::size_of::<f32>(),
                &mut attention_args,
                operation,
            )?;
            (operation, 1)
        };
        Ok(StandardCudaLaunchReceipt {
            schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
            operation: attention_operation.into(),
            launch_count: 1 + attention_launch_count,
            submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true,
            cache_rows_after: cache_rows_after as u64,
        })
    }

    fn launch_rope(
        &self,
        request: &StandardCausalGqaRequest,
        position: usize,
    ) -> Result<(), String> {
        let mut cosine = request.rotary_cos_f32_device_address as usize as *mut f32;
        let mut sine = request.rotary_sin_f32_device_address as usize as *mut f32;
        let mut position = position as u64;
        let mut rope_dim = request.geometry.rope_dim as u64;
        let mut rope_theta = request.rope_theta;
        let mut args = [
            (&mut cosine as *mut *mut f32).cast(),
            (&mut sine as *mut *mut f32).cast(),
            (&mut position as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut rope_theta as *mut f32).cast(),
        ];
        self.launch_raw(self.handles.rope, 1, 128, 0, &mut args, "rope")
    }

    fn launch_append(&self, request: &StandardCausalGqaRequest, row: usize) -> Result<(), String> {
        let geometry = request.geometry;
        let mut k = request.projected_k_f32_device_address as usize as *const f32;
        let mut v = request.projected_v_f32_device_address as usize as *const f32;
        let mut k_norm = request.k_norm_bf16_device_address as usize as *const u16;
        let mut cosine = request.rotary_cos_f32_device_address as usize as *const f32;
        let mut sine = request.rotary_sin_f32_device_address as usize as *const f32;
        let mut k_cache = request.k_cache_f32_device_address as usize as *mut f32;
        let mut v_cache = request.v_cache_f32_device_address as usize as *mut f32;
        let mut row = row as u64;
        let mut kv_heads = geometry.kv_heads as u64;
        let mut head_dim = geometry.head_dim as u64;
        let mut rope_dim = geometry.rope_dim as u64;
        let mut epsilon = request.epsilon;
        let mut args = [
            (&mut k as *mut *const f32).cast(),
            (&mut v as *mut *const f32).cast(),
            (&mut k_norm as *mut *const u16).cast(),
            (&mut cosine as *mut *const f32).cast(),
            (&mut sine as *mut *const f32).cast(),
            (&mut k_cache as *mut *mut f32).cast(),
            (&mut v_cache as *mut *mut f32).cast(),
            (&mut row as *mut u64).cast(),
            (&mut kv_heads as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        self.launch_raw(
            self.handles.append_kv,
            geometry.kv_heads as u32,
            geometry.head_dim as u32,
            geometry.head_dim * std::mem::size_of::<f32>(),
            &mut args,
            "append_kv",
        )
    }

    fn launch_attention(
        &self,
        request: &StandardCausalGqaRequest,
        cache_rows: usize,
    ) -> Result<(), String> {
        let geometry = request.geometry;
        let mut q = request.projected_q_f32_device_address as usize as *const f32;
        let mut q_norm = request.q_norm_bf16_device_address as usize as *const u16;
        let mut cosine = request.rotary_cos_f32_device_address as usize as *const f32;
        let mut sine = request.rotary_sin_f32_device_address as usize as *const f32;
        let mut k_cache = request.k_cache_f32_device_address as usize as *const f32;
        let mut v_cache = request.v_cache_f32_device_address as usize as *const f32;
        let mut output = request.output_bf16_device_address as usize as *mut u16;
        let mut cache_rows = cache_rows as u64;
        let mut heads = geometry.heads as u64;
        let mut kv_heads = geometry.kv_heads as u64;
        let mut head_dim = geometry.head_dim as u64;
        let mut rope_dim = geometry.rope_dim as u64;
        let mut epsilon = request.epsilon;
        let mut args = [
            (&mut q as *mut *const f32).cast(),
            (&mut q_norm as *mut *const u16).cast(),
            (&mut cosine as *mut *const f32).cast(),
            (&mut sine as *mut *const f32).cast(),
            (&mut k_cache as *mut *const f32).cast(),
            (&mut v_cache as *mut *const f32).cast(),
            (&mut output as *mut *mut u16).cast(),
            (&mut cache_rows as *mut u64).cast(),
            (&mut heads as *mut u64).cast(),
            (&mut kv_heads as *mut u64).cast(),
            (&mut head_dim as *mut u64).cast(),
            (&mut rope_dim as *mut u64).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        let shared_values = geometry
            .head_dim
            .checked_mul(2)
            .and_then(|value| value.checked_add(3))
            .ok_or_else(|| "standard_causal_attention_shared_values_overflow".to_string())?;
        self.launch_raw(
            self.handles.attention,
            geometry.heads as u32,
            geometry.head_dim as u32,
            shared_values * std::mem::size_of::<f32>(),
            &mut args,
            "attention",
        )
    }

    fn launch<const N: usize>(
        &self,
        function: CudaFunction,
        grid_x: u32,
        block_x: u32,
        shared_bytes: usize,
        args: &mut [*mut c_void; N],
        operation: &str,
        launch_count: u32,
        cache_rows_after: u64,
    ) -> Result<StandardCudaLaunchReceipt, String> {
        let started = Instant::now();
        self.launch_raw(function, grid_x, block_x, shared_bytes, args, operation)?;
        Ok(StandardCudaLaunchReceipt {
            schema_version: "lokai.standard_cuda_launch_receipt.v1".into(),
            control_owner: "lokai_backend_cuda::standard_causal_attention_runtime".into(),
            operation: operation.into(),
            launch_count,
            submission_elapsed_us: elapsed_us(started),
            completion_deferred_to_caller: true,
            cache_rows_after,
        })
    }

    fn launch_raw<const N: usize>(
        &self,
        function: CudaFunction,
        grid_x: u32,
        block_x: u32,
        shared_bytes: usize,
        args: &mut [*mut c_void; N],
        operation: &str,
    ) -> Result<(), String> {
        let shared_bytes = u32::try_from(shared_bytes)
            .map_err(|_| format!("standard_cuda_shared_bytes_overflow:{operation}"))?;
        let status = unsafe {
            (self.driver.launch_kernel)(
                function,
                grid_x,
                1,
                1,
                block_x,
                1,
                1,
                shared_bytes,
                self.stream_address as usize as CudaStream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(format!(
                "standard_cuda_launch_failed:{}:{}:{}",
                self.label, operation, status
            ));
        }
        Ok(())
    }
}

fn validate_addresses(addresses: &[u64]) -> Result<(), String> {
    if addresses.iter().any(|address| *address == 0) {
        return Err("standard_cuda_null_device_address".into());
    }
    Ok(())
}

fn validate_rows_cols(rows: usize, cols: usize, epsilon: f32) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err("standard_cuda_empty_shape".into());
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("standard_cuda_invalid_epsilon".into());
    }
    Ok(())
}

fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_qwen3_geometry_is_admitted() {
        let geometry = StandardCausalAttentionGeometry {
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_dim: 128,
        };
        assert_eq!(geometry.validate(), Ok(()));
        assert_eq!(geometry.query_width(), Ok(4096));
        assert_eq!(geometry.key_value_width(), Ok(1024));
    }

    #[test]
    fn malformed_grouping_and_thread_shapes_fail_closed() {
        for geometry in [
            StandardCausalAttentionGeometry {
                heads: 30,
                kv_heads: 8,
                head_dim: 128,
                rope_dim: 128,
            },
            StandardCausalAttentionGeometry {
                heads: 32,
                kv_heads: 8,
                head_dim: 96,
                rope_dim: 96,
            },
            StandardCausalAttentionGeometry {
                heads: 32,
                kv_heads: 8,
                head_dim: 128,
                rope_dim: 129,
            },
        ] {
            assert!(geometry.validate().is_err());
        }
    }

    #[test]
    #[ignore = "requires a CUDA device, driver, and NVRTC"]
    fn binds_complete_standard_kernel_set_without_compatibility_engine() {
        crate::cuda_session_stream::ensure_cuda_runtime_context(0)
            .expect("CUDA context should initialize");
        let session = StandardCausalAttentionSession::create(
            "compute_86",
            0,
            "standard_qwen3_physical_bind_test",
        )
        .expect("standard kernel module should bind");
        assert_eq!(session.identity().architecture, "compute_86");
        assert!(session.identity().source_bytes > 0);
        assert_ne!(session.identity().source_sha256, [0; 32]);
        assert_eq!(session.stream_address(), 0);
    }
}
