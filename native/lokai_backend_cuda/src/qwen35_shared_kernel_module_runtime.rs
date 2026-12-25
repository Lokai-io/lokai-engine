//! Exact helper-kernel ownership shared by independently linked Qwen sessions.

#[cfg(target_os = "linux")]
use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, CudaNvrtcMathMode};
use crate::cuda_nvrtc_module::{source_identity, CudaNvrtcModule};
use crate::kv_cache_dtype::KvCacheDtype;
use crate::kv_cache_storage_source::specialize_kv_storage;

const POINTWISE_SOURCE: &str = include_str!("qwen35_pointwise_exact_runtime.cu");
const FFN_COMPATIBILITY_SOURCE: &str = include_str!("qwen35_ffn_compatibility_runtime.cu");
const LINEAR_SOURCE: &str = include_str!("q1_q8_ffn_runtime.cu");
const FULL_ATTENTION_SOURCE: &str = concat!(
    include_str!("qwen35_full_attention_exact_runtime.cu"),
    "\n",
    include_str!("../experiments/qwen3_5_full_attention_append_source_order_fused.cu")
);
const FULL_ATTENTION_ROWS4_SOURCE: &str = include_str!("qwen35_full_attention_rows4_runtime.cu");
const FULL_ATTENTION_SEGMENTED_SOURCE: &str = concat!(
    include_str!("../experiments/qwen3_5_full_attention_segmented_online_warp8.cu"),
    "\n",
    "#define LOKAI_SEGMENTED_GQA_GROUPED_ONLY 1\n",
    include_str!("../experiments/qwen3_5_full_attention_segmented_online_gqa.cu"),
    "\n#undef LOKAI_SEGMENTED_GQA_GROUPED_ONLY\n",
    include_str!("../kernels/qwen3_5_full_attention_segmented_online_warp16.cu"),
    "\n",
    include_str!("../kernels/qwen3_5_full_attention_segmented_online_warp24.cu"),
    "\n",
    include_str!("../experiments/qwen3_5_full_attention_split_head.cu")
);

const POINTWISE_CACHE_LABEL: &str = "qwen35_pointwise_exact_runtime_v1";
const OUTPUT_NORM_CACHE_LABEL: &str = "qwen35_output_norm_compatibility_runtime_v1";
const FFN_COMPATIBILITY_CACHE_LABEL: &str = "qwen35_ffn_compatibility_runtime_v1";
const LINEAR_CACHE_LABEL: &str = "q1_linear_attention_runtime_v1";
const FULL_ATTENTION_CACHE_LABEL: &str = "qwen3_5_full_attention";
const FULL_ATTENTION_ROWS4_CACHE_LABEL: &str = "qwen3_5_full_attention_rows4_v1";
const FULL_ATTENTION_SEGMENTED_CACHE_LABEL: &str =
    "qwen3_5_full_attention_source_order_override_v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35SharedKernelIdentity {
    pub architecture: String,
    pub kv_storage_dtype: KvCacheDtype,
    pub pointwise_source_sha256: [u8; 32],
    pub pointwise_source_bytes: u64,
    pub output_norm_source_sha256: [u8; 32],
    pub output_norm_source_bytes: u64,
    pub ffn_compatibility_source_sha256: [u8; 32],
    pub ffn_compatibility_source_bytes: u64,
    pub linear_source_sha256: [u8; 32],
    pub linear_source_bytes: u64,
    pub full_attention_source_sha256: [u8; 32],
    pub full_attention_source_bytes: u64,
    pub full_attention_rows4_source_sha256: [u8; 32],
    pub full_attention_rows4_source_bytes: u64,
    pub full_attention_segmented_source_sha256: [u8; 32],
    pub full_attention_segmented_source_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35SharedKernelHandles {
    pub rms_norm: u64,
    pub rms_norm_q8: u64,
    pub rms_norm_host_parity: u64,
    pub residual_rmsnorm_pair: u64,
    pub residual_rmsnorm_q8_pair: u64,
    pub resident_add_scaled: u64,
    pub ffn_silu_multiply: u64,
    pub ffn_silu_multiply_host_parity: u64,
    pub ffn_silu_multiply_host_parity_bf16: u64,
    pub mtp_prefc_norm_concat_host_parity_bf16: u64,
    pub mtp_rmsnorm_host_parity_bf16: u64,
    pub mtp_residual_rmsnorm_host_parity_bf16: u64,
    pub mtp_residual_rmsnorm_host_parity_f32: u64,
    pub mtp_append_kv_rows_host_rotary: u64,
    pub mtp_attention_rows_host_parity_bf16: u64,
    pub linear_conv_silu_qk_norm: u64,
    pub linear_conv_silu_qk_norm_rows: u64,
    pub linear_recurrent: u64,
    pub linear_recurrent_rows: u64,
    pub linear_recurrent_rows_bf16: u64,
    pub linear_recurrent_cached_compat: u64,
    pub linear_recurrent_cached_update_output: u64,
    pub linear_recurrent_cached_parallel_state: u64,
    pub linear_recurrent_cached_split64: u64,
    pub linear_recurrent_cached_finalize: u64,
    pub full_attention_append_kv: u64,
    pub full_attention_append_kv_host_parity: u64,
    pub full_attention_append_kv_rows4_host_parity: u64,
    pub full_attention_append_kv_rows4_device: u64,
    pub full_attention_source_order: u64,
    pub full_attention_append_source_order_fused: u64,
    pub full_attention_source_order_rows4_host_parity: u64,
    pub full_attention_segmented_warp8: u64,
    pub full_attention_segmented_gqa2: u64,
    pub full_attention_segmented_gqa2_query2: u64,
    pub full_attention_segmented_gqa3: u64,
    pub full_attention_segmented_warp24: u64,
}

impl Qwen35SharedKernelHandles {
    pub fn is_complete(&self) -> bool {
        [
            self.rms_norm,
            self.rms_norm_host_parity,
            self.residual_rmsnorm_pair,
            self.resident_add_scaled,
            self.ffn_silu_multiply,
            self.ffn_silu_multiply_host_parity,
            self.ffn_silu_multiply_host_parity_bf16,
            self.mtp_prefc_norm_concat_host_parity_bf16,
            self.mtp_rmsnorm_host_parity_bf16,
            self.mtp_residual_rmsnorm_host_parity_bf16,
            self.mtp_residual_rmsnorm_host_parity_f32,
            self.mtp_append_kv_rows_host_rotary,
            self.mtp_attention_rows_host_parity_bf16,
            self.linear_conv_silu_qk_norm,
            self.linear_conv_silu_qk_norm_rows,
            self.linear_recurrent,
            self.linear_recurrent_rows,
            self.linear_recurrent_rows_bf16,
            self.linear_recurrent_cached_compat,
            self.full_attention_append_kv,
            self.full_attention_append_kv_host_parity,
            self.full_attention_append_kv_rows4_host_parity,
            self.full_attention_append_kv_rows4_device,
            self.full_attention_source_order,
            self.full_attention_append_source_order_fused,
            self.full_attention_source_order_rows4_host_parity,
            self.full_attention_segmented_warp8,
            self.full_attention_segmented_gqa2,
            self.full_attention_segmented_gqa2_query2,
            self.full_attention_segmented_gqa3,
            self.full_attention_segmented_warp24,
        ]
        .iter()
        .all(|handle| *handle != 0)
    }
}

pub struct Qwen35SharedKernelModuleBinding {
    identity: Qwen35SharedKernelIdentity,
    handles: Qwen35SharedKernelHandles,
    _pointwise_module: CudaNvrtcModule,
    _output_norm_module: CudaNvrtcModule,
    _ffn_compatibility_module: CudaNvrtcModule,
    _linear_module: CudaNvrtcModule,
    _full_attention_module: CudaNvrtcModule,
    _full_attention_rows4_module: CudaNvrtcModule,
    _full_attention_segmented_module: CudaNvrtcModule,
}

unsafe impl Send for Qwen35SharedKernelModuleBinding {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35PromptAttentionKernelIdentity {
    pub architecture: String,
    pub append_source_sha256: [u8; 32],
    pub append_source_bytes: u64,
    pub segmented_source_sha256: [u8; 32],
    pub segmented_source_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35PromptAttentionKernelHandles {
    pub append_kv_rows_device: u64,
    pub segmented_warp8: u64,
    pub segmented_gqa2: u64,
    pub segmented_gqa2_query2: u64,
    pub segmented_gqa3: u64,
    pub segmented_warp24: u64,
}

impl Qwen35PromptAttentionKernelHandles {
    pub fn is_complete(&self) -> bool {
        [
            self.append_kv_rows_device,
            self.segmented_warp8,
            self.segmented_gqa2,
            self.segmented_gqa2_query2,
            self.segmented_gqa3,
            self.segmented_warp24,
        ]
        .iter()
        .all(|handle| *handle != 0)
    }
}

/// Minimal architecture-owned binding for prompt KV append and segmented
/// causal attention. Quantized model backends can share this F32 boundary
/// without loading the unrelated dense-Qwen pointwise and linear modules.
pub struct Qwen35PromptAttentionKernelModuleBinding {
    identity: Qwen35PromptAttentionKernelIdentity,
    handles: Qwen35PromptAttentionKernelHandles,
    _append_module: CudaNvrtcModule,
    _segmented_module: CudaNvrtcModule,
}

unsafe impl Send for Qwen35PromptAttentionKernelModuleBinding {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35LinearKernelIdentity {
    pub architecture: String,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen35LinearKernelHandles {
    pub conv_silu_qk_norm_rows: u64,
    pub recurrent_rows: u64,
    pub recurrent_rows_bf16: u64,
    pub conv_silu_qk_norm_sequence_rows: u64,
    pub recurrent_sequence_rows: u64,
}

impl Qwen35LinearKernelHandles {
    pub fn is_complete(&self) -> bool {
        self.conv_silu_qk_norm_rows != 0
            && self.recurrent_rows != 0
            && self.recurrent_rows_bf16 != 0
            && self.conv_silu_qk_norm_sequence_rows != 0
            && self.recurrent_sequence_rows != 0
    }
}

pub struct Qwen35LinearKernelModuleBinding {
    identity: Qwen35LinearKernelIdentity,
    handles: Qwen35LinearKernelHandles,
    _linear_module: CudaNvrtcModule,
}

unsafe impl Send for Qwen35LinearKernelModuleBinding {}

impl Qwen35LinearKernelModuleBinding {
    pub fn identity(&self) -> &Qwen35LinearKernelIdentity {
        &self.identity
    }

    pub fn handles(&self) -> Qwen35LinearKernelHandles {
        self.handles
    }
}

impl Qwen35SharedKernelModuleBinding {
    pub fn identity(&self) -> &Qwen35SharedKernelIdentity {
        &self.identity
    }

    pub fn handles(&self) -> Qwen35SharedKernelHandles {
        self.handles
    }
}

impl Qwen35PromptAttentionKernelModuleBinding {
    pub fn identity(&self) -> &Qwen35PromptAttentionKernelIdentity {
        &self.identity
    }

    pub fn handles(&self) -> Qwen35PromptAttentionKernelHandles {
        self.handles
    }
}

pub fn linear_kernel_identity(architecture: &str) -> Result<Qwen35LinearKernelIdentity, String> {
    let identity = source_identity(LINEAR_CACHE_LABEL, architecture, LINEAR_SOURCE)?;
    Ok(Qwen35LinearKernelIdentity {
        architecture: architecture.to_owned(),
        source_sha256: identity.source_sha256,
        source_bytes: identity.source_bytes,
    })
}

#[cfg(target_os = "linux")]
pub fn bind_qwen35_linear_kernel_module(
    architecture: &str,
) -> Result<Qwen35LinearKernelModuleBinding, String> {
    let identity = linear_kernel_identity(architecture)?;
    let linear = bind_bundled_cuda_module(
        LINEAR_CACHE_LABEL,
        "lokai_q1_q8_ffn_runtime.cu",
        architecture,
        LINEAR_SOURCE,
        CudaNvrtcMathMode::Strict,
    )?;
    let handles = Qwen35LinearKernelHandles {
        conv_silu_qk_norm_rows: linear
            .required_function("qwen35_linear_conv_silu_qk_norm_host_order_rows_f32")?
            as u64,
        recurrent_rows: linear.required_function("q1_linear_recurrent_rows_f32")? as u64,
        recurrent_rows_bf16: linear.required_function("q1_linear_recurrent_rows_bf16")? as u64,
        conv_silu_qk_norm_sequence_rows: linear
            .required_function("qwen35_linear_conv_silu_qk_norm_sequence_rows_f32")?
            as u64,
        recurrent_sequence_rows: linear
            .required_function("q1_linear_recurrent_sequence_rows_f32")?
            as u64,
    };
    if !handles.is_complete() {
        return Err("qwen35_linear_kernel_handle_set_incomplete".into());
    }
    Ok(Qwen35LinearKernelModuleBinding {
        identity,
        handles,
        _linear_module: linear,
    })
}

#[cfg(not(target_os = "linux"))]
pub fn bind_qwen35_linear_kernel_module(
    _architecture: &str,
) -> Result<Qwen35LinearKernelModuleBinding, String> {
    Err("qwen35_linear_kernel_module_requires_linux_cuda".into())
}

pub fn shared_kernel_identity(architecture: &str) -> Result<Qwen35SharedKernelIdentity, String> {
    shared_kernel_identity_with_dtype(architecture, KvCacheDtype::F32)
}

pub fn shared_kernel_identity_with_dtype(
    architecture: &str,
    dtype: KvCacheDtype,
) -> Result<Qwen35SharedKernelIdentity, String> {
    let pointwise = source_identity(POINTWISE_CACHE_LABEL, architecture, POINTWISE_SOURCE)?;
    let output_norm = source_identity(OUTPUT_NORM_CACHE_LABEL, architecture, POINTWISE_SOURCE)?;
    let ffn_compatibility = source_identity(
        FFN_COMPATIBILITY_CACHE_LABEL,
        architecture,
        FFN_COMPATIBILITY_SOURCE,
    )?;
    let linear = source_identity(LINEAR_CACHE_LABEL, architecture, LINEAR_SOURCE)?;
    let full = source_identity(
        FULL_ATTENTION_CACHE_LABEL,
        architecture,
        &specialize_kv_storage(FULL_ATTENTION_SOURCE, dtype),
    )?;
    let full_rows4 = source_identity(
        FULL_ATTENTION_ROWS4_CACHE_LABEL,
        architecture,
        &specialize_kv_storage(FULL_ATTENTION_ROWS4_SOURCE, dtype),
    )?;
    let segmented = source_identity(
        FULL_ATTENTION_SEGMENTED_CACHE_LABEL,
        architecture,
        &specialize_kv_storage(FULL_ATTENTION_SEGMENTED_SOURCE, dtype),
    )?;
    Ok(Qwen35SharedKernelIdentity {
        architecture: architecture.to_owned(),
        kv_storage_dtype: dtype,
        pointwise_source_sha256: pointwise.source_sha256,
        pointwise_source_bytes: pointwise.source_bytes,
        output_norm_source_sha256: output_norm.source_sha256,
        output_norm_source_bytes: output_norm.source_bytes,
        ffn_compatibility_source_sha256: ffn_compatibility.source_sha256,
        ffn_compatibility_source_bytes: ffn_compatibility.source_bytes,
        linear_source_sha256: linear.source_sha256,
        linear_source_bytes: linear.source_bytes,
        full_attention_source_sha256: full.source_sha256,
        full_attention_source_bytes: full.source_bytes,
        full_attention_rows4_source_sha256: full_rows4.source_sha256,
        full_attention_rows4_source_bytes: full_rows4.source_bytes,
        full_attention_segmented_source_sha256: segmented.source_sha256,
        full_attention_segmented_source_bytes: segmented.source_bytes,
    })
}

pub fn prompt_attention_kernel_identity(
    architecture: &str,
) -> Result<Qwen35PromptAttentionKernelIdentity, String> {
    let append = source_identity(
        FULL_ATTENTION_ROWS4_CACHE_LABEL,
        architecture,
        FULL_ATTENTION_ROWS4_SOURCE,
    )?;
    let segmented = source_identity(
        FULL_ATTENTION_SEGMENTED_CACHE_LABEL,
        architecture,
        FULL_ATTENTION_SEGMENTED_SOURCE,
    )?;
    Ok(Qwen35PromptAttentionKernelIdentity {
        architecture: architecture.to_owned(),
        append_source_sha256: append.source_sha256,
        append_source_bytes: append.source_bytes,
        segmented_source_sha256: segmented.source_sha256,
        segmented_source_bytes: segmented.source_bytes,
    })
}

#[cfg(target_os = "linux")]
pub fn bind_qwen35_prompt_attention_kernel_modules(
    architecture: &str,
) -> Result<Qwen35PromptAttentionKernelModuleBinding, String> {
    let identity = prompt_attention_kernel_identity(architecture)?;
    let append = bind_bundled_cuda_module(
        FULL_ATTENTION_ROWS4_CACHE_LABEL,
        "lokai_qwen35_full_attention_rows4.cu",
        architecture,
        FULL_ATTENTION_ROWS4_SOURCE,
        CudaNvrtcMathMode::Strict,
    )?;
    let segmented = bind_bundled_cuda_module(
        FULL_ATTENTION_SEGMENTED_CACHE_LABEL,
        "lokai_qwen35_full_attention_source_order_override.cu",
        architecture,
        FULL_ATTENTION_SEGMENTED_SOURCE,
        CudaNvrtcMathMode::Strict,
    )?;
    let handles = Qwen35PromptAttentionKernelHandles {
        append_kv_rows_device: append
            .required_function("lokai_qwen35_full_append_kv_rows4_device_f32")?
            as u64,
        segmented_warp8: segmented
            .required_function("lokai_qwen35_full_attention_rows_source_order_f32")?
            as u64,
        segmented_gqa2: segmented
            .required_function("lokai_qwen35_full_attention_rows_segmented_gqa2_f32")?
            as u64,
        segmented_gqa2_query2: segmented
            .required_function("lokai_qwen35_full_attention_rows_segmented_gqa2_query2_f32")?
            as u64,
        segmented_gqa3: segmented
            .required_function("lokai_qwen35_full_attention_rows_segmented_gqa3_f32")?
            as u64,
        segmented_warp24: segmented.required_function(
            "lokai_qwen35_full_attention_rows_segmented_warp24_max_shortcut_f32",
        )? as u64,
    };
    if !handles.is_complete() {
        return Err("qwen35_prompt_attention_kernel_handle_set_incomplete".into());
    }
    Ok(Qwen35PromptAttentionKernelModuleBinding {
        identity,
        handles,
        _append_module: append,
        _segmented_module: segmented,
    })
}

#[cfg(not(target_os = "linux"))]
pub fn bind_qwen35_prompt_attention_kernel_modules(
    _architecture: &str,
) -> Result<Qwen35PromptAttentionKernelModuleBinding, String> {
    Err("qwen35_prompt_attention_kernel_modules_require_linux_cuda".into())
}

#[cfg(target_os = "linux")]
pub fn bind_qwen35_shared_kernel_modules(
    architecture: &str,
) -> Result<Qwen35SharedKernelModuleBinding, String> {
    bind_qwen35_shared_kernel_modules_with_dtype(architecture, KvCacheDtype::F32)
}

#[cfg(target_os = "linux")]
pub fn bind_qwen35_shared_kernel_modules_with_dtype(
    architecture: &str,
    dtype: KvCacheDtype,
) -> Result<Qwen35SharedKernelModuleBinding, String> {
    let identity = shared_kernel_identity_with_dtype(architecture, dtype)?;
    let pointwise = bind_bundled_cuda_module(
        POINTWISE_CACHE_LABEL,
        "lokai_qwen35_pointwise_exact_runtime.cu",
        architecture,
        POINTWISE_SOURCE,
        CudaNvrtcMathMode::Strict,
    )?;
    let output_norm = bind_bundled_cuda_module(
        OUTPUT_NORM_CACHE_LABEL,
        "lokai_qwen35_output_norm_compatibility_runtime.cu",
        architecture,
        POINTWISE_SOURCE,
        CudaNvrtcMathMode::Default,
    )?;
    let ffn_compatibility = bind_bundled_cuda_module(
        FFN_COMPATIBILITY_CACHE_LABEL,
        "lokai_qwen35_ffn_compatibility_runtime.cu",
        architecture,
        FFN_COMPATIBILITY_SOURCE,
        CudaNvrtcMathMode::Fast,
    )?;
    let linear = bind_bundled_cuda_module(
        LINEAR_CACHE_LABEL,
        "lokai_q1_q8_ffn_runtime.cu",
        architecture,
        LINEAR_SOURCE,
        CudaNvrtcMathMode::Strict,
    )?;
    let full = bind_bundled_cuda_module(
        FULL_ATTENTION_CACHE_LABEL,
        "lokai_qwen35_full_attention.cu",
        architecture,
        &specialize_kv_storage(FULL_ATTENTION_SOURCE, dtype),
        CudaNvrtcMathMode::Strict,
    )?;
    let full_rows4 = bind_bundled_cuda_module(
        FULL_ATTENTION_ROWS4_CACHE_LABEL,
        "lokai_qwen35_full_attention_rows4.cu",
        architecture,
        &specialize_kv_storage(FULL_ATTENTION_ROWS4_SOURCE, dtype),
        CudaNvrtcMathMode::Strict,
    )?;
    let segmented = bind_bundled_cuda_module(
        FULL_ATTENTION_SEGMENTED_CACHE_LABEL,
        "lokai_qwen35_full_attention_source_order_override.cu",
        architecture,
        &specialize_kv_storage(FULL_ATTENTION_SEGMENTED_SOURCE, dtype),
        CudaNvrtcMathMode::Strict,
    )?;
    let handles = Qwen35SharedKernelHandles {
        rms_norm: output_norm.required_function("lokai_qk_rmsnorm_f32")? as u64,
        rms_norm_q8: output_norm
            .optional_function("lokai_qk_rmsnorm_q8_f32")?
            .unwrap_or_default() as u64,
        rms_norm_host_parity: pointwise.required_function("lokai_qk_rmsnorm_host_order_f64_f32")?
            as u64,
        residual_rmsnorm_pair: pointwise
            .required_function("lokai_residual_rmsnorm_pair_inplace_residual_f32")?
            as u64,
        residual_rmsnorm_q8_pair: pointwise
            .optional_function("lokai_residual_rmsnorm_pair_q8_inplace_residual_f32")?
            .unwrap_or_default() as u64,
        resident_add_scaled: pointwise.required_function("lokai_resident_f32_add_scaled")? as u64,
        ffn_silu_multiply: ffn_compatibility.required_function("lokai_ffn_silu_mul_f32")? as u64,
        ffn_silu_multiply_host_parity: pointwise
            .required_function("lokai_ffn_silu_mul_host_parity_f32")?
            as u64,
        ffn_silu_multiply_host_parity_bf16: pointwise
            .required_function("lokai_ffn_silu_mul_host_parity_bf16")?
            as u64,
        mtp_prefc_norm_concat_host_parity_bf16: pointwise
            .required_function("lokai_mtp_prefc_norm_concat_host_parity_bf16")?
            as u64,
        mtp_rmsnorm_host_parity_bf16: pointwise
            .required_function("lokai_mtp_rmsnorm_host_parity_bf16")?
            as u64,
        mtp_residual_rmsnorm_host_parity_bf16: pointwise
            .required_function("lokai_mtp_residual_rmsnorm_host_parity_bf16")?
            as u64,
        mtp_residual_rmsnorm_host_parity_f32: pointwise
            .required_function("lokai_mtp_residual_rmsnorm_host_parity_f32")?
            as u64,
        mtp_append_kv_rows_host_rotary: pointwise
            .required_function("lokai_mtp_append_kv_rows_host_rotary_f32")?
            as u64,
        mtp_attention_rows_host_parity_bf16: pointwise
            .required_function("lokai_mtp_attention_rows_host_parity_bf16")?
            as u64,
        linear_conv_silu_qk_norm: linear
            .required_function("qwen35_linear_conv_silu_qk_norm_host_order_f32")?
            as u64,
        linear_conv_silu_qk_norm_rows: linear
            .required_function("qwen35_linear_conv_silu_qk_norm_host_order_rows_f32")?
            as u64,
        linear_recurrent: linear.required_function("q1_linear_recurrent_f32")? as u64,
        linear_recurrent_rows: linear.required_function("q1_linear_recurrent_rows_f32")? as u64,
        linear_recurrent_rows_bf16: linear.required_function("q1_linear_recurrent_rows_bf16")?
            as u64,
        linear_recurrent_cached_compat: linear
            .required_function("q1_linear_recurrent_cached_compat_f32")?
            as u64,
        linear_recurrent_cached_update_output: linear
            .optional_function("q1_linear_recurrent_cached_update_output_f32")?
            .unwrap_or_default() as u64,
        linear_recurrent_cached_parallel_state: linear
            .optional_function(
                "q1_linear_recurrent_cached_shared_qk_update_output_parallel_state_f32",
            )?
            .unwrap_or_default() as u64,
        linear_recurrent_cached_split64: linear
            .optional_function("q1_linear_recurrent_cached_split64_f32")?
            .unwrap_or_default() as u64,
        linear_recurrent_cached_finalize: linear
            .optional_function("q1_linear_recurrent_cached_finalize_f32")?
            .unwrap_or_default() as u64,
        full_attention_append_kv: full.required_function("lokai_qwen35_full_append_kv_f32")? as u64,
        full_attention_append_kv_host_parity: full
            .required_function("lokai_qwen35_full_append_kv_host_parity_f32")?
            as u64,
        full_attention_append_kv_rows4_host_parity: full_rows4
            .required_function("lokai_qwen35_full_append_kv_rows4_host_parity_f32")?
            as u64,
        full_attention_append_kv_rows4_device: full_rows4
            .required_function("lokai_qwen35_full_append_kv_rows4_device_f32")?
            as u64,
        full_attention_source_order: full
            .required_function("lokai_qwen35_full_attention_rows_source_order_f32")?
            as u64,
        full_attention_append_source_order_fused: full
            .required_function("lokai_qwen35_full_append_attention_rows_source_order_f32")?
            as u64,
        full_attention_source_order_rows4_host_parity: full_rows4
            .required_function("lokai_qwen35_full_attention_rows4_source_order_f32")?
            as u64,
        full_attention_segmented_warp8: segmented
            .required_function("lokai_qwen35_full_attention_rows_source_order_f32")?
            as u64,
        full_attention_segmented_gqa2: segmented
            .required_function("lokai_qwen35_full_attention_rows_segmented_gqa2_f32")?
            as u64,
        full_attention_segmented_gqa2_query2: segmented
            .required_function("lokai_qwen35_full_attention_rows_segmented_gqa2_query2_f32")?
            as u64,
        full_attention_segmented_gqa3: segmented
            .required_function("lokai_qwen35_full_attention_rows_segmented_gqa3_f32")?
            as u64,
        full_attention_segmented_warp24: segmented.required_function(
            "lokai_qwen35_full_attention_rows_segmented_warp24_max_shortcut_f32",
        )? as u64,
    };
    if !handles.is_complete() {
        return Err("qwen35_shared_kernel_handle_set_incomplete".into());
    }
    Ok(Qwen35SharedKernelModuleBinding {
        identity,
        handles,
        _pointwise_module: pointwise,
        _output_norm_module: output_norm,
        _ffn_compatibility_module: ffn_compatibility,
        _linear_module: linear,
        _full_attention_module: full,
        _full_attention_rows4_module: full_rows4,
        _full_attention_segmented_module: segmented,
    })
}

#[cfg(not(target_os = "linux"))]
pub fn bind_qwen35_shared_kernel_modules(
    _architecture: &str,
) -> Result<Qwen35SharedKernelModuleBinding, String> {
    Err("qwen35_shared_kernel_modules_require_linux_cuda".into())
}

#[cfg(not(target_os = "linux"))]
pub fn bind_qwen35_shared_kernel_modules_with_dtype(
    _architecture: &str,
    _dtype: KvCacheDtype,
) -> Result<Qwen35SharedKernelModuleBinding, String> {
    Err("qwen35_shared_kernel_modules_require_linux_cuda".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_bf16_identity_and_pointers_are_distinct_from_f32() {
        let f32 = shared_kernel_identity("compute_86").unwrap();
        let bf16 = shared_kernel_identity_with_dtype("compute_86", KvCacheDtype::Bf16).unwrap();
        assert_eq!(bf16.kv_storage_dtype, KvCacheDtype::Bf16);
        assert_ne!(
            f32.full_attention_source_sha256,
            bf16.full_attention_source_sha256
        );
        assert_ne!(
            f32.full_attention_rows4_source_sha256,
            bf16.full_attention_rows4_source_sha256
        );
        assert_ne!(
            f32.full_attention_segmented_source_sha256,
            bf16.full_attention_segmented_source_sha256
        );
        assert_eq!(f32.linear_source_sha256, bf16.linear_source_sha256);
        for source in [
            FULL_ATTENTION_SOURCE,
            FULL_ATTENTION_ROWS4_SOURCE,
            FULL_ATTENTION_SEGMENTED_SOURCE,
        ] {
            let typed = specialize_kv_storage(source, KvCacheDtype::Bf16);
            assert!(!typed.contains("float* k_cache"));
            assert!(!typed.contains("float* v_cache"));
            assert!(typed.contains("LokaiKvStorage* k_cache"));
        }
        assert!(FULL_ATTENTION_SOURCE.contains("k_cache[cache_base + dim] = normalized_key[dim]"));
        assert!(
            FULL_ATTENTION_ROWS4_SOURCE.contains("k_cache[cache_base + dim] = normalized_key[dim]")
        );
    }

    #[test]
    fn identity_covers_all_three_exact_source_roles() {
        let identity = shared_kernel_identity("compute_86").unwrap();
        assert_eq!(identity.architecture, "compute_86");
        assert!(identity.pointwise_source_bytes > 0);
        assert_eq!(
            identity.output_norm_source_sha256,
            identity.pointwise_source_sha256
        );
        assert_eq!(
            identity.output_norm_source_bytes,
            identity.pointwise_source_bytes
        );
        assert!(identity.linear_source_bytes > identity.pointwise_source_bytes);
        assert!(identity.full_attention_source_bytes > identity.pointwise_source_bytes);
        assert!(identity.full_attention_rows4_source_bytes > 0);
        assert_ne!(
            identity.pointwise_source_sha256,
            identity.linear_source_sha256
        );
        assert_ne!(
            identity.linear_source_sha256,
            identity.full_attention_source_sha256
        );
        assert_ne!(
            identity.full_attention_source_sha256,
            identity.full_attention_rows4_source_sha256
        );
        assert!(!FULL_ATTENTION_SOURCE.contains("rows4_host_parity"));
        assert!(FULL_ATTENTION_ROWS4_SOURCE.contains("rows4_host_parity"));
        assert!(FULL_ATTENTION_ROWS4_SOURCE.contains("rows > 256ULL"));
        assert!(!FULL_ATTENTION_ROWS4_SOURCE.contains("rows > 4ULL"));
        assert!(FULL_ATTENTION_SEGMENTED_SOURCE
            .contains("lokai_qwen35_full_attention_rows_source_order_f32"));
        assert!(FULL_ATTENTION_SEGMENTED_SOURCE
            .contains("lokai_qwen35_full_attention_rows_segmented_warp24_max_shortcut_f32"));
        assert!(FULL_ATTENTION_SEGMENTED_SOURCE
            .contains("lokai_qwen35_full_attention_rows_segmented_gqa2_query2_f32"));
        assert!(POINTWISE_SOURCE.contains("lokai_residual_rmsnorm_pair_q8_inplace_residual_f32"));
        assert!(POINTWISE_SOURCE.contains("lokai_qk_rmsnorm_q8_f32"));
    }

    #[test]
    fn linear_only_identity_and_handle_contract_are_bounded() {
        let identity = linear_kernel_identity("compute_86").unwrap();
        assert_eq!(identity.architecture, "compute_86");
        assert!(identity.source_bytes > 0);
        let mut handles = Qwen35LinearKernelHandles {
            conv_silu_qk_norm_rows: 1,
            recurrent_rows: 2,
            recurrent_rows_bf16: 3,
            conv_silu_qk_norm_sequence_rows: 4,
            recurrent_sequence_rows: 5,
        };
        assert!(handles.is_complete());
        handles.recurrent_rows = 0;
        assert!(!handles.is_complete());
    }

    #[test]
    fn prompt_attention_identity_and_handle_contract_are_bounded() {
        let identity = prompt_attention_kernel_identity("compute_86").unwrap();
        assert_eq!(identity.architecture, "compute_86");
        assert!(identity.append_source_bytes > 0);
        assert!(identity.segmented_source_bytes > identity.append_source_bytes);
        assert_ne!(
            identity.append_source_sha256,
            identity.segmented_source_sha256
        );

        let mut handles = Qwen35PromptAttentionKernelHandles {
            append_kv_rows_device: 1,
            segmented_warp8: 2,
            segmented_gqa2: 3,
            segmented_gqa2_query2: 4,
            segmented_gqa3: 5,
            segmented_warp24: 6,
        };
        assert!(handles.is_complete());
        handles.segmented_gqa2 = 0;
        assert!(!handles.is_complete());
    }

    #[test]
    fn handle_set_requires_every_qualified_role_but_not_experimental_candidates() {
        let mut handles = Qwen35SharedKernelHandles {
            rms_norm: 1,
            rms_norm_q8: 2,
            rms_norm_host_parity: 3,
            residual_rmsnorm_pair: 4,
            residual_rmsnorm_q8_pair: 5,
            resident_add_scaled: 6,
            ffn_silu_multiply: 7,
            ffn_silu_multiply_host_parity: 8,
            ffn_silu_multiply_host_parity_bf16: 9,
            mtp_prefc_norm_concat_host_parity_bf16: 10,
            mtp_rmsnorm_host_parity_bf16: 11,
            mtp_residual_rmsnorm_host_parity_bf16: 12,
            mtp_residual_rmsnorm_host_parity_f32: 13,
            mtp_append_kv_rows_host_rotary: 14,
            mtp_attention_rows_host_parity_bf16: 15,
            linear_conv_silu_qk_norm: 16,
            linear_conv_silu_qk_norm_rows: 17,
            linear_recurrent: 18,
            linear_recurrent_rows: 19,
            linear_recurrent_rows_bf16: 20,
            linear_recurrent_cached_compat: 20,
            linear_recurrent_cached_update_output: 21,
            linear_recurrent_cached_parallel_state: 22,
            linear_recurrent_cached_split64: 23,
            linear_recurrent_cached_finalize: 24,
            full_attention_append_kv: 25,
            full_attention_append_kv_host_parity: 26,
            full_attention_append_kv_rows4_host_parity: 27,
            full_attention_append_kv_rows4_device: 28,
            full_attention_source_order: 29,
            full_attention_append_source_order_fused: 30,
            full_attention_source_order_rows4_host_parity: 31,
            full_attention_segmented_warp8: 32,
            full_attention_segmented_gqa2: 33,
            full_attention_segmented_gqa2_query2: 34,
            full_attention_segmented_gqa3: 35,
            full_attention_segmented_warp24: 36,
        };
        assert!(handles.is_complete());
        handles.residual_rmsnorm_q8_pair = 0;
        assert!(handles.is_complete());
        handles.linear_recurrent = 0;
        assert!(!handles.is_complete());
        handles.linear_recurrent = 18;
        handles.full_attention_segmented_warp8 = 0;
        assert!(!handles.is_complete());
        handles.full_attention_segmented_warp8 = 32;
        handles.full_attention_segmented_gqa2 = 0;
        assert!(!handles.is_complete());
        handles.full_attention_segmented_gqa2 = 32;
        handles.full_attention_segmented_gqa2_query2 = 0;
        assert!(!handles.is_complete());
        handles.full_attention_segmented_gqa2_query2 = 34;
        handles.full_attention_segmented_gqa3 = 0;
        assert!(!handles.is_complete());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a CUDA device and NVRTC"]
    fn binds_exact_shared_helpers_without_the_compatibility_engine() {
        let _stream = crate::cuda_session_stream::CudaSessionStream::create(
            "qwen35_shared_kernel_module_runtime_test",
        )
        .unwrap();
        let architecture =
            std::env::var("LOKAI_TEST_CUDA_ARCH").unwrap_or_else(|_| "compute_86".to_owned());
        let binding = bind_qwen35_shared_kernel_modules(&architecture).unwrap();
        assert!(binding.handles().is_complete());
        assert_eq!(binding.identity().architecture, architecture);
    }
}
