use serde_json::{json, Value};
use std::fmt;

pub const QWEN36_DENSE_BF16_LOW_RESIDENCY_PATH_ID: &str =
    "qwen3_6_dense.bf16.cuda.low_residency_direct_ffn.v1";
pub const QWEN36_DENSE_BF16_LOW_RESIDENCY_MIN_DEVICE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const QWEN36_DENSE_BF16_LOW_RESIDENCY_MAX_PINNED_STAGE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseLowResidencyCapabilities {
    pub cuda_backend: bool,
    pub exact_bf16_sources: bool,
    pub exact_source_pipeline: bool,
    pub device_block_chain: bool,
    pub device_block_chain_strict: bool,
    pub mixer_submission_island: bool,
    pub persistent_mixer_core: bool,
    pub persistent_mixer_core_strict: bool,
    pub broad_direct_bf16_projection_disabled: bool,
    pub ffn_submission_island: bool,
    pub direct_bf16_ffn: bool,
    pub event_source_retirement: bool,
    pub chunked_output_head: bool,
    pub chunked_output_head_strict: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseLowResidencyRequest {
    pub active_rows: usize,
    pub block_count: usize,
    /// Zero is the native full-vocabulary contract.
    pub max_vocab: usize,
    pub available_device_bytes: u64,
    pub pinned_source_stage_bytes: u64,
    pub capabilities: DenseLowResidencyCapabilities,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseLowResidencyContract {
    pub path_id: &'static str,
    pub active_rows: usize,
    pub block_count: usize,
    pub available_device_bytes: u64,
    pub minimum_device_bytes: u64,
    pub pinned_source_stage_bytes: u64,
    pub device_output_authoritative: bool,
    pub exact_source_identity_required: bool,
    pub role_scoped_projection_admission_required: bool,
    pub event_retirement_required: bool,
    pub full_vocab_required: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseLowResidencyCapability {
    CudaBackend,
    ExactBf16Sources,
    ExactSourcePipeline,
    DeviceBlockChain,
    DeviceBlockChainStrict,
    MixerSubmissionIsland,
    PersistentMixerCore,
    PersistentMixerCoreStrict,
    BroadDirectBf16ProjectionDisabled,
    FfnSubmissionIsland,
    DirectBf16Ffn,
    EventSourceRetirement,
    ChunkedOutputHead,
    ChunkedOutputHeadStrict,
}

impl DenseLowResidencyCapability {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudaBackend => "cuda_backend",
            Self::ExactBf16Sources => "exact_bf16_sources",
            Self::ExactSourcePipeline => "exact_source_pipeline",
            Self::DeviceBlockChain => "device_block_chain",
            Self::DeviceBlockChainStrict => "device_block_chain_strict",
            Self::MixerSubmissionIsland => "mixer_submission_island",
            Self::PersistentMixerCore => "persistent_mixer_core",
            Self::PersistentMixerCoreStrict => "persistent_mixer_core_strict",
            Self::BroadDirectBf16ProjectionDisabled => "broad_direct_bf16_projection_disabled",
            Self::FfnSubmissionIsland => "ffn_submission_island",
            Self::DirectBf16Ffn => "direct_bf16_ffn",
            Self::EventSourceRetirement => "event_source_retirement",
            Self::ChunkedOutputHead => "chunked_output_head",
            Self::ChunkedOutputHeadStrict => "chunked_output_head_strict",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseLowResidencyError {
    UnsupportedActiveRows(usize),
    UnsupportedBlockCount(usize),
    FullVocabularyRequired(usize),
    MissingCapability(DenseLowResidencyCapability),
    DeviceMemoryUnavailable,
    InsufficientDeviceMemory { available: u64, required: u64 },
    EmptyPinnedSourceStage,
    PinnedSourceStageTooLarge { actual: u64, maximum: u64 },
}

impl fmt::Display for DenseLowResidencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DenseLowResidencyError {}

pub fn plan_dense_low_residency_composition(
    request: DenseLowResidencyRequest,
) -> Result<DenseLowResidencyContract, DenseLowResidencyError> {
    if request.active_rows != 1 {
        return Err(DenseLowResidencyError::UnsupportedActiveRows(
            request.active_rows,
        ));
    }
    if request.block_count != 64 {
        return Err(DenseLowResidencyError::UnsupportedBlockCount(
            request.block_count,
        ));
    }
    if request.max_vocab != 0 {
        return Err(DenseLowResidencyError::FullVocabularyRequired(
            request.max_vocab,
        ));
    }
    for (present, capability) in [
        (
            request.capabilities.cuda_backend,
            DenseLowResidencyCapability::CudaBackend,
        ),
        (
            request.capabilities.exact_bf16_sources,
            DenseLowResidencyCapability::ExactBf16Sources,
        ),
        (
            request.capabilities.exact_source_pipeline,
            DenseLowResidencyCapability::ExactSourcePipeline,
        ),
        (
            request.capabilities.device_block_chain,
            DenseLowResidencyCapability::DeviceBlockChain,
        ),
        (
            request.capabilities.device_block_chain_strict,
            DenseLowResidencyCapability::DeviceBlockChainStrict,
        ),
        (
            request.capabilities.mixer_submission_island,
            DenseLowResidencyCapability::MixerSubmissionIsland,
        ),
        (
            request.capabilities.persistent_mixer_core,
            DenseLowResidencyCapability::PersistentMixerCore,
        ),
        (
            request.capabilities.persistent_mixer_core_strict,
            DenseLowResidencyCapability::PersistentMixerCoreStrict,
        ),
        (
            request.capabilities.broad_direct_bf16_projection_disabled,
            DenseLowResidencyCapability::BroadDirectBf16ProjectionDisabled,
        ),
        (
            request.capabilities.ffn_submission_island,
            DenseLowResidencyCapability::FfnSubmissionIsland,
        ),
        (
            request.capabilities.direct_bf16_ffn,
            DenseLowResidencyCapability::DirectBf16Ffn,
        ),
        (
            request.capabilities.event_source_retirement,
            DenseLowResidencyCapability::EventSourceRetirement,
        ),
        (
            request.capabilities.chunked_output_head,
            DenseLowResidencyCapability::ChunkedOutputHead,
        ),
        (
            request.capabilities.chunked_output_head_strict,
            DenseLowResidencyCapability::ChunkedOutputHeadStrict,
        ),
    ] {
        if !present {
            return Err(DenseLowResidencyError::MissingCapability(capability));
        }
    }
    if request.available_device_bytes == 0 {
        return Err(DenseLowResidencyError::DeviceMemoryUnavailable);
    }
    if request.available_device_bytes < QWEN36_DENSE_BF16_LOW_RESIDENCY_MIN_DEVICE_BYTES {
        return Err(DenseLowResidencyError::InsufficientDeviceMemory {
            available: request.available_device_bytes,
            required: QWEN36_DENSE_BF16_LOW_RESIDENCY_MIN_DEVICE_BYTES,
        });
    }
    if request.pinned_source_stage_bytes == 0 {
        return Err(DenseLowResidencyError::EmptyPinnedSourceStage);
    }
    if request.pinned_source_stage_bytes > QWEN36_DENSE_BF16_LOW_RESIDENCY_MAX_PINNED_STAGE_BYTES {
        return Err(DenseLowResidencyError::PinnedSourceStageTooLarge {
            actual: request.pinned_source_stage_bytes,
            maximum: QWEN36_DENSE_BF16_LOW_RESIDENCY_MAX_PINNED_STAGE_BYTES,
        });
    }

    Ok(DenseLowResidencyContract {
        path_id: QWEN36_DENSE_BF16_LOW_RESIDENCY_PATH_ID,
        active_rows: request.active_rows,
        block_count: request.block_count,
        available_device_bytes: request.available_device_bytes,
        minimum_device_bytes: QWEN36_DENSE_BF16_LOW_RESIDENCY_MIN_DEVICE_BYTES,
        pinned_source_stage_bytes: request.pinned_source_stage_bytes,
        device_output_authoritative: true,
        exact_source_identity_required: true,
        role_scoped_projection_admission_required: true,
        event_retirement_required: true,
        full_vocab_required: true,
    })
}

impl DenseLowResidencyContract {
    pub fn receipt(&self) -> Value {
        json!({
            "schema_version": "lokai.qwen3_6.dense_low_residency_composition_admission.v1",
            "admitted": true,
            "path_id": self.path_id,
            "active_rows": self.active_rows,
            "block_count": self.block_count,
            "available_device_bytes": self.available_device_bytes,
            "minimum_device_bytes": self.minimum_device_bytes,
            "pinned_source_stage_bytes": self.pinned_source_stage_bytes,
            "device_output_authoritative": self.device_output_authoritative,
            "exact_source_identity_required": self.exact_source_identity_required,
            "role_scoped_projection_admission_required": self.role_scoped_projection_admission_required,
            "event_retirement_required": self.event_retirement_required,
            "full_vocab_required": self.full_vocab_required,
            "residency_contract": "bounded_streamed_sources_and_device_activation_state_not_full_model_residency",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capabilities() -> DenseLowResidencyCapabilities {
        DenseLowResidencyCapabilities {
            cuda_backend: true,
            exact_bf16_sources: true,
            exact_source_pipeline: true,
            device_block_chain: true,
            device_block_chain_strict: true,
            mixer_submission_island: true,
            persistent_mixer_core: true,
            persistent_mixer_core_strict: true,
            broad_direct_bf16_projection_disabled: true,
            ffn_submission_island: true,
            direct_bf16_ffn: true,
            event_source_retirement: true,
            chunked_output_head: true,
            chunked_output_head_strict: true,
        }
    }

    fn request() -> DenseLowResidencyRequest {
        DenseLowResidencyRequest {
            active_rows: 1,
            block_count: 64,
            max_vocab: 0,
            available_device_bytes: 20 * 1024 * 1024 * 1024,
            pinned_source_stage_bytes: 1_532_887_040,
            capabilities: capabilities(),
        }
    }

    #[test]
    fn admits_the_qualified_low_residency_composition() {
        let contract = plan_dense_low_residency_composition(request()).unwrap();
        assert_eq!(contract.path_id, QWEN36_DENSE_BF16_LOW_RESIDENCY_PATH_ID);
        assert!(contract.device_output_authoritative);
        assert!(contract.event_retirement_required);
        assert_eq!(contract.receipt()["admitted"], true);
    }

    #[test]
    fn missing_retirement_fails_closed() {
        let mut candidate = request();
        candidate.capabilities.event_source_retirement = false;
        assert_eq!(
            plan_dense_low_residency_composition(candidate),
            Err(DenseLowResidencyError::MissingCapability(
                DenseLowResidencyCapability::EventSourceRetirement
            ))
        );
    }

    #[test]
    fn broad_direct_projection_fails_before_execution() {
        let mut candidate = request();
        candidate.capabilities.broad_direct_bf16_projection_disabled = false;
        assert_eq!(
            plan_dense_low_residency_composition(candidate),
            Err(DenseLowResidencyError::MissingCapability(
                DenseLowResidencyCapability::BroadDirectBf16ProjectionDisabled
            ))
        );
    }

    #[test]
    fn unsupported_shape_and_memory_fail_closed() {
        let mut candidate = request();
        candidate.active_rows = 2;
        assert_eq!(
            plan_dense_low_residency_composition(candidate),
            Err(DenseLowResidencyError::UnsupportedActiveRows(2))
        );

        candidate = request();
        candidate.available_device_bytes = 1024;
        assert_eq!(
            plan_dense_low_residency_composition(candidate),
            Err(DenseLowResidencyError::InsufficientDeviceMemory {
                available: 1024,
                required: QWEN36_DENSE_BF16_LOW_RESIDENCY_MIN_DEVICE_BYTES,
            })
        );
    }
}
