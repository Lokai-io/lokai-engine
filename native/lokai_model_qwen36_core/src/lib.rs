//! Backend-free model truth for Qwen3.5-compatible runtime modules.
//!
//! This crate owns model architecture, exact tensor-role binding, sealed pack
//! activation, MTP sidecar identity, and adaptive completion. Physical CUDA,
//! Vulkan, and CPU execution owners depend on this truth; it never depends on
//! those owners or on the compatibility-engine monolith.

mod cache;
mod linear_row_core;
mod mtp_sidecar;
mod roles;
mod runtime_activation;
mod tensor_touch;
mod warden;

/// Default rows for fixed-layout Q1 prefill and validation. An admitted
/// projection schedule may group several of these tiles in one body pass.
pub const QWEN35_Q1_PREFILL_MAX_ROWS: usize = 1_024;
pub const QWEN35_Q1_CONTEXT_MAX_ROWS: usize = 2_048;

pub use cache::{
    Qwen3NextFullAttentionCache, Qwen3NextLayerCache, Qwen3NextLinearStaticInputs,
    Qwen3NextLinearStepCache,
};
pub use linear_row_core::{
    execute_qwen36_linear_row_core, qwen36_linear_row_core_geometry,
    select_qwen36_linear_row_core_threads, Qwen36LinearRowCoreGeometry, Qwen36LinearRowCoreInputs,
    Qwen36LinearRowCoreState,
};

pub use mtp_sidecar::{
    default_mtp_source_specs, Qwen35MtpRoleSpec, Qwen35MtpSidecar, Qwen35MtpSidecarConfig,
    QWEN35_MTP_ROLES, QWEN35_MTP_ROLE_COUNT, QWEN35_MTP_SIDECAR_SCHEMA_V1,
};
pub use roles::{
    DenseBlockRolePlan, DenseFullAttentionRolePlan, DenseLinearAttentionRolePlan,
    DenseMixerRolePlan, DenseTensorBinding, DenseTensorMapEntry, DenseTensorNamespace,
    DenseTensorRolePlan, Qwen35ModelGeometry, RolePlanError,
};
pub use runtime_activation::{
    Qwen35ExactSourcePipelineConfig, Qwen35MtpRuntimeBinding, Qwen35Q1RuntimeBinding,
    Qwen35Q4AttentionInputMode, Qwen35Q4CachedDecodeMode, Qwen35Q4InputRmsNormMode,
    Qwen35Q4OutputHeadMode, Qwen35Q4PromptPrefillMode, Qwen35Q4RuntimeBinding,
    Qwen35RuntimeActivation, Qwen35RuntimeActivationError, QWEN35_PHASE_A_MODULE_BINDING_SCHEMA_V1,
    QWEN35_RUNTIME_PACK_LOCATOR_SCHEMA_V1, QWEN35_RUNTIME_PAYLOAD_SCHEMA_V1,
};
pub use tensor_touch::{
    build_tensor_touch_plan, build_tensor_touch_trace, TensorTouchClass, TensorTouchPlanEntry,
};
pub use warden::{
    qwen35_detect_approximate_periodic_tail, qwen35_detect_recurrent_span,
    Qwen35AdaptiveCompletionContract, Qwen35AdaptiveCompletionState,
    Qwen35ApproximatePeriodEvidence, Qwen35RecurrentSpanEvidence,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseFamily {
    Qwen35Hybrid,
    Qwen36,
    Qwen38ValidatedCompatible,
}

impl DenseFamily {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Qwen35Hybrid => "qwen3_5_hybrid",
            Self::Qwen36 => "qwen3_6",
            Self::Qwen38ValidatedCompatible => "qwen3_8_validated_compatible",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    LinearAttention,
    FullAttention,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseArchitecture {
    pub family: DenseFamily,
    pub hidden_size: u32,
    pub vocabulary_size: u32,
    pub layer_kinds: Vec<MixerKind>,
}

impl DenseArchitecture {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.hidden_size == 0 {
            return Err("hidden_size");
        }
        if self.vocabulary_size == 0 {
            return Err("vocabulary_size");
        }
        if self.layer_kinds.is_empty() {
            return Err("layer_kinds");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseBlockSourceSlots {
    pub input_norm: u64,
    pub mixer: Vec<u64>,
    pub post_attention_norm: u64,
    pub gate: u64,
    pub up: u64,
    pub down: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTokenSourceSlots {
    pub embedding: u64,
    pub blocks: Vec<DenseBlockSourceSlots>,
    pub final_norm: u64,
    pub output_head: u64,
}
