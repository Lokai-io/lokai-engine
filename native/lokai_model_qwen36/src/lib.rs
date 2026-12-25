#![recursion_limit = "256"]

//! Protected Qwen3.6-compatible dense hybrid model lifecycle.

// The reusable vision executor originated as a binary. Give library-internal
// modules the same explicit crate path without duplicating that implementation.
#[cfg(target_os = "linux")]
extern crate self as lokai_model_qwen36;

#[cfg(target_os = "linux")]
mod bf16_complete_block_source;
mod bf16_ffn_block_contract;
mod bf16_ffn_block_loader;
#[cfg(target_os = "linux")]
mod bf16_ffn_block_source;
mod bf16_full_attention_block_contract;
mod bf16_full_attention_block_loader;
#[cfg(target_os = "linux")]
mod bf16_full_attention_block_source;
mod bf16_full_block_contract;
mod bf16_full_block_loader;
mod bf16_linear_block_contract;
mod bf16_linear_block_loader;
#[cfg(target_os = "linux")]
mod bf16_linear_block_source;
mod bf16_linear_full_block_contract;
mod bf16_linear_full_block_loader;
mod bf16_linear_row_core_contract;
mod bf16_linear_row_core_loader;
mod bf16_session_plan;
mod bf16_terminal_contract;
mod bf16_terminal_loader;
mod device_chain;
mod exact_source_lifecycle;
mod executor;
mod executor_vulkan;
mod linear_attention;
mod low_residency;
mod module;
#[cfg(target_os = "linux")]
mod mtp_body;
#[cfg(target_os = "linux")]
mod mtp_prefc;
mod mtp_warden;
mod multimodal_prompt;
mod ngram_drafter;
#[cfg(target_os = "linux")]
mod q1_body_capture;
#[cfg(target_os = "linux")]
mod q1_body_runtime;
#[cfg(target_os = "linux")]
mod q1_row_set_body;
#[cfg(target_os = "linux")]
mod q1_row_set_runtime;
#[cfg(target_os = "linux")]
mod q4_backend_runtime;
#[cfg(target_os = "linux")]
mod q4_body_runtime;
#[cfg(target_os = "linux")]
mod q4_native_runtime;
mod q4_prefill_plan;
mod q4_row_set;
#[cfg(target_os = "linux")]
mod q4_row_set_body;
#[cfg(target_os = "linux")]
mod q4_row_set_runtime;
#[cfg(target_os = "linux")]
mod q4_session_runtime;
mod residency;
#[cfg(target_os = "linux")]
mod runtime_session;
mod session;
#[cfg(target_os = "linux")]
#[path = "bin/probe_qwen36_vision_patch_embedding.rs"]
pub mod vision_product_runtime;
#[cfg(target_os = "linux")]
mod vision_source;
mod vulkan_output;
mod vulkan_session;

pub use lokai_model_qwen36_core::*;

#[cfg(target_os = "linux")]
pub use bf16_complete_block_source::*;
pub use bf16_ffn_block_contract::*;
pub use bf16_ffn_block_loader::*;
#[cfg(target_os = "linux")]
pub use bf16_ffn_block_source::*;
pub use bf16_full_attention_block_contract::*;
pub use bf16_full_attention_block_loader::*;
#[cfg(target_os = "linux")]
pub use bf16_full_attention_block_source::*;
pub use bf16_full_block_contract::*;
pub use bf16_full_block_loader::*;
pub use bf16_linear_block_contract::*;
pub use bf16_linear_block_loader::*;
#[cfg(target_os = "linux")]
pub use bf16_linear_block_source::*;
pub use bf16_linear_full_block_contract::*;
pub use bf16_linear_full_block_loader::*;
pub use bf16_linear_row_core_contract::*;
pub use bf16_linear_row_core_loader::*;
pub use bf16_session_plan::*;
pub use bf16_terminal_contract::*;
pub use bf16_terminal_loader::*;
pub use device_chain::{
    plan_dense_device_block, validate_dense_device_chain_promotion, DenseDeviceBlockContract,
    DenseDeviceChainCapabilities, DenseDeviceChainCapability, DenseDeviceChainError,
    DenseDeviceChainPromotionError, DenseDeviceChainPromotionEvidence,
};
pub use exact_source_lifecycle::DenseExactSourceRequestLifecycle;
pub use executor::{DenseCudaExecutor, DenseCudaExecutorError};
pub use executor_vulkan::{DenseVulkanIslandAdapter, DenseVulkanIslandAdapterError};
#[cfg(target_arch = "x86_64")]
pub use linear_attention::{linear_recurrent_step_avx512_into, LinearRecurrentStepError};
pub use lokai_model_qwen36_core::{
    execute_qwen36_linear_row_core, qwen36_linear_row_core_geometry,
    select_qwen36_linear_row_core_threads, Qwen36LinearRowCoreGeometry, Qwen36LinearRowCoreInputs,
    Qwen36LinearRowCoreState,
};
#[cfg(target_arch = "x86_64")]
pub use lokai_quant_q1::project_host_q1_0_avx2;
pub use lokai_quant_q1::{
    host_q1_backend_id, project_host_q1_0, project_host_q1_0_group_into, project_host_q1_0_into,
    project_host_q1_0_swiglu_ffn_into, HostQ1ProjectionError,
};
#[cfg(target_arch = "x86_64")]
pub use lokai_quant_q1::{
    project_host_q1_0_avx512, project_host_q1_0_group_avx512,
    project_host_q1_0_swiglu_ffn_avx512_into,
};
pub use low_residency::{
    plan_dense_low_residency_composition, DenseLowResidencyCapabilities,
    DenseLowResidencyCapability, DenseLowResidencyContract, DenseLowResidencyError,
    DenseLowResidencyRequest, QWEN36_DENSE_BF16_LOW_RESIDENCY_MAX_PINNED_STAGE_BYTES,
    QWEN36_DENSE_BF16_LOW_RESIDENCY_MIN_DEVICE_BYTES, QWEN36_DENSE_BF16_LOW_RESIDENCY_PATH_ID,
};
#[cfg(target_os = "linux")]
pub use vision_source::*;

pub use module::{
    qwen36_dense_module_descriptor, DenseModuleDescriptor, DenseModuleReadiness,
    ModuleDescriptorError,
};
#[cfg(target_os = "linux")]
pub use mtp_body::{
    execute_qwen35_mtp_body_for_validation, execute_qwen35_mtp_body_step_for_validation,
    execute_qwen35_mtp_prompt_body_device_ffn_for_validation,
    execute_qwen35_mtp_prompt_body_for_validation,
    execute_qwen35_mtp_prompt_body_fused_device_for_validation, prewarm_qwen35_mtp_device_weights,
    Qwen35MtpBodyExecution, Qwen35MtpDeviceFfnContext, Qwen35MtpPromptBodyExecution,
    Qwen35MtpTemporaryKv,
};
#[cfg(target_os = "linux")]
pub use mtp_prefc::{
    execute_qwen35_mtp_prefc, execute_qwen35_mtp_prefc_batch,
    execute_qwen35_mtp_prefc_batch_device_for_validation, execute_qwen35_mtp_prefc_for_validation,
    Qwen35MtpPreFcConfig, Qwen35MtpPreFcExecution,
};
pub use mtp_warden::{
    Qwen35MtpDraftAdmission, Qwen35MtpDraftCapContract, Qwen35MtpDraftCapDecision,
    Qwen35MtpDraftCapWarden, Qwen35MtpDraftObservation, Qwen35MtpExecutionPolicy,
    Qwen35MtpTaskClass, QWEN35_MTP_DRAFT_CAP_WARDEN_SCHEMA_V1,
    QWEN35_MTP_EXECUTION_POLICY_SCHEMA_V1,
};
pub use multimodal_prompt::*;
pub use ngram_drafter::{
    propose_prompt_lookup_tokens, NgramPromptLookupConfig, NgramPromptLookupProposal,
};

#[cfg(target_os = "linux")]
pub use q1_body_capture::{
    bind_linear_attention_host_sources, Qwen35BlockDeviceSourcePlan, Qwen35MixerDeviceSources,
    Qwen35PackedBlockSources, Qwen35Q1BlockDeviceSourcePlan, Qwen35Q1MixerDeviceSources,
    Qwen35Q1PackedBlockSources,
};
#[cfg(target_os = "linux")]
pub use q1_body_runtime::{
    Qwen35Q1PrefixStateCheckpoint, Qwen35Q1TokenBodyBuilder, Qwen35Q1TokenBodyRuntime,
};
#[cfg(target_os = "linux")]
pub use q1_row_set_body::{
    open_qwen35_q1_row_set_body_for_validation, open_qwen35_q1_row_set_owner,
    Qwen35Q1RowSetBodyBuilder, Qwen35Q1RowSetBodyRuntime, Qwen35Q1RowSetExecutionReceipt,
    Qwen35Q1RowSetOwner,
};
#[cfg(target_os = "linux")]
pub use q1_row_set_runtime::{
    Qwen35Q1BoundedRowExecution, Qwen35Q1BoundedRowWork, Qwen35Q1BoundedWorker,
    Qwen35Q1BoundedWorkerExecution, Qwen35Q1NativeRowSetSession, Qwen35Q1PromptPrefillMode,
    Qwen35Q1RowExecution, Qwen35Q1RowSetSessionExecution,
};
#[cfg(target_os = "linux")]
pub use q4_backend_runtime::{
    qwen35_q4_cuda_backend_fingerprint, Qwen35Q4ComponentBinding, Qwen35Q4CudaBackendBinding,
    QWEN35_Q4_CUDA_BACKEND_PATH_ID,
};
#[cfg(target_os = "linux")]
pub use q4_body_runtime::{
    Qwen35Q4BodyTransactionReceipt, Qwen35Q4PortablePrefixStateCheckpoint,
    Qwen35Q4PrefixStateCheckpoint, Qwen35Q4TokenBodyBuilder, Qwen35Q4TokenBodyRuntime,
};
#[cfg(target_os = "linux")]
pub use q4_native_runtime::{
    open_qwen35_q4_native_owner, open_qwen35_q4_native_owner_32k_candidate,
    open_qwen35_q4_native_owner_64k_candidate,
    open_qwen35_q4_native_row_set_owner, open_qwen35_q4_native_session,
    open_qwen35_q4_row_set_body_for_validation, qwen35_q4_native_owner_config_from_activation,
    Qwen35Q4NativeOwner, Qwen35Q4NativeOwnerConfig, Qwen35Q4NativeSessionConfig,
};
pub use q4_prefill_plan::{
    bind_qwen35_q4_prompt_wide_prefill, Qwen35Q4PrefillContextTier,
    Qwen35Q4PromptWidePrefillBinding, QWEN35_Q4_PROMPT_WIDE_PREFILL_ADMISSION_STATUS,
    QWEN35_Q4_PROMPT_WIDE_PREFILL_PROVIDER_ID, QWEN35_Q4_PROMPT_WIDE_PREFILL_REQUIRED_ENTRYPOINT,
};
pub use q4_row_set::{
    plan_qwen35_q4_context_capacity, plan_qwen35_q4_context_capacity_with_dtype,
    plan_qwen35_q4_row_set_capacity, qwen35_q4_full_attention_kv_bytes_per_lineage,
    qwen35_q4_full_attention_kv_bytes_with_dtype, qwen35_q4_mutable_linear_bytes_per_lineage,
    Qwen35Q4ContextCapacityPlan, Qwen35Q4ContextCapacityRequest, Qwen35Q4RowSetCapacityPlan,
    Qwen35Q4RowSetCapacityRequest, QWEN35_Q4_DEVICE_KV_MAX_SUPPORTED_CONTEXT_ROWS,
    QWEN35_Q4_MODEL_SUPPORTED_CONTEXT_ROWS, QWEN35_Q4_PB1_MAX_QUALIFIED_CONTEXT_ROWS,
    QWEN35_Q4_ROW_SET_MAX_QUALIFIED_CONTEXT_ROWS, QWEN35_Q4_ROW_SET_MAX_QUALIFIED_PHYSICAL_WIDTH,
};
#[cfg(target_os = "linux")]
pub use q4_row_set_body::{
    Qwen35Q4RowSetBodyBuilder, Qwen35Q4RowSetBodyRuntime, Qwen35Q4RowSetExecutionReceipt,
};
#[cfg(target_os = "linux")]
pub use q4_row_set_runtime::{
    Qwen35Q4BoundedWorker, Qwen35Q4NativeRowSetOwner, Qwen35Q4NativeRowSetSession,
    Qwen35Q4RowSetRowExecution, Qwen35Q4RowSetSessionExecution,
};
#[cfg(target_os = "linux")]
pub use q4_session_runtime::{
    Qwen35Q4CachedChunkValidation, Qwen35Q4CachedSequenceValidation,
    Qwen35Q4CachedTransactionValidation, Qwen35Q4MtpChunkTransactionValidation,
    Qwen35Q4MtpPairTransactionValidation, Qwen35Q4MtpPreFcInputs, Qwen35Q4MtpPromptInputs,
    Qwen35Q4NativeSession, Qwen35Q4PromptProgress, Qwen35Q4SessionExecution, Qwen35Q4TokenTrace,
};

use lokai_backend_cuda::exact_source_pipeline::{CudaExactSourceIsland, CudaExactSourceSpec};
use lokai_backend_cuda::execution::{
    CudaCompletionScope, CudaDemandAuthority, CudaExecutionStage, CudaSourceDemand, CudaSubmission,
};
use lokai_runtime_core::{
    DemandAuthority, MlfSourceCatalog, NativeTokenPlanner, NodeId, PersistentRequestScheduler,
    ResourceClass, SchedulerError, SourceDemand, WorkKind, WorkNode,
};
pub use residency::{
    block_residency_demand, dense_cuda_block_demands, dense_cuda_residency_plan,
    plan_dense_device_residency, DenseBlockResidencyDemand, DenseDeviceResidencyPlan,
    DenseResidencyError, DenseResidencyPolicy,
};
#[cfg(target_os = "linux")]
pub use runtime_session::Qwen35CudaRuntimeSession;
pub use session::{
    clone_physical_session, insert_physical_session, reset_physical_session, HybridSessionContract,
    HybridSessionEntry, HybridSessionStore, HybridSessionStoreError, Qwen36PhysicalSessionState,
    Qwen3NextPrefillWaveState,
};
use std::fmt;
pub use vulkan_output::{
    plan_qwen_vulkan_output, QwenVulkanOutputError, QwenVulkanOutputPlan, QwenVulkanOutputRequest,
    QwenVulkanOutputSegment, VulkanOutputActivationMode,
};
pub use vulkan_session::{
    plan_qwen_vulkan_session, QwenVulkanSessionDemand, QwenVulkanSessionError,
    QwenVulkanSessionPlan, VulkanOutputHeadMode, VulkanRecurrentStateMode,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseBlockSources {
    pub input_norm: SourceDemand,
    /// All linear/full-attention mixer weights for this block.
    pub mixer: Vec<SourceDemand>,
    pub post_attention_norm: SourceDemand,
    pub gate: SourceDemand,
    pub up: SourceDemand,
    pub down: SourceDemand,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTokenSources {
    pub embedding: SourceDemand,
    pub blocks: Vec<DenseBlockSources>,
    pub final_norm: SourceDemand,
    pub output_head: SourceDemand,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTokenPlan {
    pub token_ordinal: u64,
    pub node_count: usize,
    pub block_output_nodes: Vec<NodeId>,
    pub output_head_node: NodeId,
    pub warden_input_node: NodeId,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseExecutionGranularity {
    /// Exposes internal model stages for attribution and extraction work.
    #[default]
    Staged,
    /// Preserves source lookahead but gives one physical owner the complete
    /// mixer/FFN/residual lifecycle for each transformer block.
    BlockBody,
    /// Gives one physical backend owner the block's exact MLF demand set and
    /// complete compute lifecycle. Sources may still stream at low residency,
    /// but read/prepare/transfer are no longer separate host-visible nodes.
    StreamedBlockIsland,
    /// Commits two consecutive logical blocks beneath one backend completion.
    /// Exact per-block source partitions remain visible to the scheduler.
    StreamedTwoBlockIsland,
    /// Commits four consecutive logical blocks beneath one backend completion.
    /// This is the minimum island width that can use four physical source
    /// readers without broad over-read or hidden residency.
    StreamedFourBlockIsland,
}

impl DenseExecutionGranularity {
    const fn streamed_island_width(self) -> Option<usize> {
        match self {
            Self::StreamedBlockIsland => Some(1),
            Self::StreamedTwoBlockIsland => Some(2),
            Self::StreamedFourBlockIsland => Some(4),
            Self::Staged | Self::BlockBody => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    InvalidArchitecture(&'static str),
    NonExactVulkanSessionPlan,
    BlockCountMismatch {
        architecture: usize,
        sources: usize,
    },
    EmptyMixerSources {
        block: usize,
    },
    NonExactSource {
        plan_slot: u64,
    },
    UnknownSourceSlot {
        plan_slot: u64,
    },
    SourceByteMismatch {
        plan_slot: u64,
        role_plan_bytes: u64,
        catalog_bytes: u64,
    },
    SourceDemandCountOverflow,
    NodeIdOverflow,
    PriorityOverflow,
    BackendSourcePipeline(String),
    Scheduler(SchedulerError),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PlanError {}

impl From<SchedulerError> for PlanError {
    fn from(value: SchedulerError) -> Self {
        Self::Scheduler(value)
    }
}

/// Resolve one block's sealed tensor-role plan into the exact ordered source
/// demand set consumed by a physical streamed-block island.
///
/// The catalog is the authority for cryptographic MLF identity and byte
/// coordinates. The role plan is the authority for model semantics and stable
/// source slots. Both must agree before ownership can cross into the backend.
pub fn dense_cuda_streamed_block_demands(
    catalog: &MlfSourceCatalog,
    block: &DenseBlockRolePlan,
) -> Result<Vec<CudaSourceDemand>, PlanError> {
    block
        .bindings()
        .into_iter()
        .map(|binding| {
            let demand =
                catalog
                    .demand(binding.plan_slot)
                    .map_err(|_| PlanError::UnknownSourceSlot {
                        plan_slot: binding.plan_slot,
                    })?;
            require_exact(&demand)?;
            if demand.source_bytes != binding.source_bytes {
                return Err(PlanError::SourceByteMismatch {
                    plan_slot: binding.plan_slot,
                    role_plan_bytes: binding.source_bytes,
                    catalog_bytes: demand.source_bytes,
                });
            }
            Ok(CudaSourceDemand {
                identity_sha256: demand.identity_sha256,
                plan_slot: demand.plan_slot,
                source_bytes: demand.source_bytes,
                authority: CudaDemandAuthority::Exact,
            })
        })
        .collect()
}

/// Bind one physical CUDA island directly to the model role plan and admitted
/// MLF catalog. The resulting source coordinates are complete and ordered;
/// the backend can read them without consulting JSON or the engine monolith.
pub fn dense_cuda_exact_source_island(
    catalog: &MlfSourceCatalog,
    blocks: &[DenseBlockRolePlan],
    submission: &CudaSubmission,
) -> Result<CudaExactSourceIsland, PlanError> {
    if blocks.is_empty() || blocks[0].block_index != submission.block_ordinal as usize {
        return Err(PlanError::BackendSourcePipeline(format!(
            "qwen36_source_island_first_block_mismatch:submission={}:roles={}",
            submission.block_ordinal,
            blocks
                .first()
                .map(|block| block.block_index.to_string())
                .unwrap_or_else(|| "none".to_string())
        )));
    }
    if submission.source_demand_block_counts.len() != blocks.len() {
        return Err(PlanError::BackendSourcePipeline(format!(
            "qwen36_source_island_block_count_mismatch:submission={}:roles={}",
            submission.source_demand_block_counts.len(),
            blocks.len()
        )));
    }
    let mut sources = Vec::new();
    for (block, declared_count) in blocks
        .iter()
        .zip(submission.source_demand_block_counts.iter().copied())
    {
        let bindings = block.bindings();
        if bindings.len() != usize::from(declared_count) {
            return Err(PlanError::BackendSourcePipeline(format!(
                "qwen36_source_island_partition_mismatch:b{}:submission={declared_count}:roles={}",
                block.block_index,
                bindings.len()
            )));
        }
        for binding in bindings {
            let coordinate =
                catalog
                    .resolve(binding.plan_slot)
                    .map_err(|_| PlanError::UnknownSourceSlot {
                        plan_slot: binding.plan_slot,
                    })?;
            if coordinate
                .source_end
                .saturating_sub(coordinate.source_offset)
                != binding.source_bytes
            {
                return Err(PlanError::SourceByteMismatch {
                    plan_slot: binding.plan_slot,
                    role_plan_bytes: binding.source_bytes,
                    catalog_bytes: coordinate
                        .source_end
                        .saturating_sub(coordinate.source_offset),
                });
            }
            sources.push(CudaExactSourceSpec {
                identity_sha256: coordinate.identity_sha256,
                plan_slot: coordinate.plan_slot,
                path: coordinate.path.clone(),
                source_offset: coordinate.source_offset,
                source_bytes: coordinate
                    .source_end
                    .saturating_sub(coordinate.source_offset),
            });
        }
    }
    CudaExactSourceIsland::bind(submission, sources)
        .map_err(|error| PlanError::BackendSourcePipeline(error.to_string()))
}

/// Compile one exact source island per model block for activation-time body
/// construction. All identities come from the sealed catalog and role plan;
/// no scheduler or JSON lookup is needed after this point.
pub fn dense_cuda_exact_block_islands(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    token_ordinal: u64,
) -> Result<Vec<CudaExactSourceIsland>, PlanError> {
    let token_prefix = token_ordinal
        .checked_mul(1_000)
        .ok_or(PlanError::NodeIdOverflow)?;
    role_plan
        .blocks
        .iter()
        .map(|block| {
            let source_demands = dense_cuda_streamed_block_demands(catalog, block)?;
            let demand_count = u16::try_from(source_demands.len())
                .map_err(|_| PlanError::SourceDemandCountOverflow)?;
            let submission_id = token_prefix
                .checked_add(block.block_index as u64 + 1)
                .ok_or(PlanError::NodeIdOverflow)?;
            let priority =
                u16::try_from(block.block_index).map_err(|_| PlanError::PriorityOverflow)?;
            let submission = CudaSubmission {
                submission_id,
                token_ordinal,
                block_ordinal: block.block_index as u32,
                group_ordinal: 0,
                priority,
                stage: CudaExecutionStage::ModelBlockBody,
                completion_scope: CudaCompletionScope::StreamedBlockIsland,
                source: None,
                source_demands,
                source_demand_block_counts: vec![demand_count],
            };
            dense_cuda_exact_source_island(catalog, std::slice::from_ref(block), &submission)
        })
        .collect()
}

/// Compile the exact session-lifetime token I/O sources. These are not model
/// blocks and therefore use the persistent-source completion scope rather
/// than masquerading as an additional decoder block.
pub fn dense_cuda_exact_terminal_island(
    catalog: &MlfSourceCatalog,
    role_plan: &DenseTensorRolePlan,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, PlanError> {
    let bindings = [
        &role_plan.embedding,
        &role_plan.final_norm,
        &role_plan.output_head,
    ];
    let mut source_demands = Vec::with_capacity(bindings.len());
    let mut sources = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let coordinate =
            catalog
                .resolve(binding.plan_slot)
                .map_err(|_| PlanError::UnknownSourceSlot {
                    plan_slot: binding.plan_slot,
                })?;
        let source_bytes = coordinate
            .source_end
            .saturating_sub(coordinate.source_offset);
        if source_bytes != binding.source_bytes {
            return Err(PlanError::SourceByteMismatch {
                plan_slot: binding.plan_slot,
                role_plan_bytes: binding.source_bytes,
                catalog_bytes: source_bytes,
            });
        }
        source_demands.push(CudaSourceDemand {
            identity_sha256: coordinate.identity_sha256,
            plan_slot: coordinate.plan_slot,
            source_bytes,
            authority: CudaDemandAuthority::Exact,
        });
        sources.push(CudaExactSourceSpec {
            identity_sha256: coordinate.identity_sha256,
            plan_slot: coordinate.plan_slot,
            path: coordinate.path.clone(),
            source_offset: coordinate.source_offset,
            source_bytes,
        });
    }
    let submission = CudaSubmission {
        submission_id: token_ordinal
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(999))
            .ok_or(PlanError::NodeIdOverflow)?,
        token_ordinal,
        block_ordinal: role_plan.blocks.len() as u32,
        group_ordinal: 0,
        priority: u16::MAX,
        stage: CudaExecutionStage::OutputHead,
        completion_scope: CudaCompletionScope::PersistentSourceIsland,
        source: None,
        source_demands,
        source_demand_block_counts: vec![3],
    };
    CudaExactSourceIsland::bind(&submission, sources)
        .map_err(|error| PlanError::BackendSourcePipeline(error.to_string()))
}

pub struct DenseTokenPlanner {
    architecture: DenseArchitecture,
    execution_granularity: DenseExecutionGranularity,
    next_node_id: u64,
}

/// Compile the same admitted tensor-role layout at every token boundary while
/// backend-owned state carries KV/linear-attention evolution across tokens.
/// This adapter is the model side of the shared native execution spine.
pub struct DenseStaticTokenLoopPlanner {
    planner: DenseTokenPlanner,
    sources: DenseTokenSources,
}

impl DenseStaticTokenLoopPlanner {
    pub fn new(
        architecture: DenseArchitecture,
        sources: DenseTokenSources,
    ) -> Result<Self, PlanError> {
        Self::new_with_granularity(architecture, sources, DenseExecutionGranularity::Staged)
    }

    pub fn new_block_body(
        architecture: DenseArchitecture,
        sources: DenseTokenSources,
    ) -> Result<Self, PlanError> {
        Self::new_with_granularity(architecture, sources, DenseExecutionGranularity::BlockBody)
    }

    pub fn new_streamed_block_island(
        architecture: DenseArchitecture,
        sources: DenseTokenSources,
    ) -> Result<Self, PlanError> {
        Self::new_with_granularity(
            architecture,
            sources,
            DenseExecutionGranularity::StreamedBlockIsland,
        )
    }

    pub fn new_streamed_two_block_island(
        architecture: DenseArchitecture,
        sources: DenseTokenSources,
    ) -> Result<Self, PlanError> {
        Self::new_with_granularity(
            architecture,
            sources,
            DenseExecutionGranularity::StreamedTwoBlockIsland,
        )
    }

    pub fn new_streamed_four_block_island(
        architecture: DenseArchitecture,
        sources: DenseTokenSources,
    ) -> Result<Self, PlanError> {
        Self::new_with_granularity(
            architecture,
            sources,
            DenseExecutionGranularity::StreamedFourBlockIsland,
        )
    }

    /// Select the widest exact streamed island that can consume the
    /// Phase-A/hardware-admitted Vulkan reader plan. This changes physical
    /// lifecycle only; non-exact Phase-C routes use a separate contract.
    pub fn new_streamed_vulkan_session(
        architecture: DenseArchitecture,
        sources: DenseTokenSources,
        plan: &QwenVulkanSessionPlan,
    ) -> Result<Self, PlanError> {
        if !plan.exact_math {
            return Err(PlanError::NonExactVulkanSessionPlan);
        }
        let granularity = if plan.source_reader_count >= 4 {
            DenseExecutionGranularity::StreamedFourBlockIsland
        } else if plan.source_reader_count >= 2 {
            DenseExecutionGranularity::StreamedTwoBlockIsland
        } else {
            DenseExecutionGranularity::StreamedBlockIsland
        };
        Self::new_with_granularity(architecture, sources, granularity)
    }

    pub fn new_with_granularity(
        architecture: DenseArchitecture,
        sources: DenseTokenSources,
        execution_granularity: DenseExecutionGranularity,
    ) -> Result<Self, PlanError> {
        Ok(Self {
            planner: DenseTokenPlanner::new_with_granularity(architecture, execution_granularity)?,
            sources,
        })
    }

    pub fn architecture(&self) -> &DenseArchitecture {
        self.planner.architecture()
    }
}

impl NativeTokenPlanner for DenseStaticTokenLoopPlanner {
    type Error = PlanError;

    fn plan_token(
        &mut self,
        scheduler: &mut PersistentRequestScheduler,
        token_ordinal: u64,
    ) -> Result<(), Self::Error> {
        self.planner
            .compile_token(scheduler, token_ordinal, self.sources.clone())?;
        Ok(())
    }
}

impl DenseTokenPlanner {
    pub fn new(architecture: DenseArchitecture) -> Result<Self, PlanError> {
        Self::new_with_granularity(architecture, DenseExecutionGranularity::Staged)
    }

    pub fn new_with_granularity(
        architecture: DenseArchitecture,
        execution_granularity: DenseExecutionGranularity,
    ) -> Result<Self, PlanError> {
        architecture
            .validate()
            .map_err(PlanError::InvalidArchitecture)?;
        Ok(Self {
            architecture,
            execution_granularity,
            next_node_id: 1,
        })
    }

    pub fn architecture(&self) -> &DenseArchitecture {
        &self.architecture
    }

    pub const fn execution_granularity(&self) -> DenseExecutionGranularity {
        self.execution_granularity
    }

    /// Compile a complete token before dispatch. Source and transfer nodes are
    /// independent across blocks, while every body node follows the exact
    /// hidden-state chain. Bounded scheduler capacities determine lookahead.
    pub fn compile_token(
        &mut self,
        scheduler: &mut PersistentRequestScheduler,
        token_ordinal: u64,
        sources: DenseTokenSources,
    ) -> Result<DenseTokenPlan, PlanError> {
        if sources.blocks.len() != self.architecture.layer_kinds.len() {
            return Err(PlanError::BlockCountMismatch {
                architecture: self.architecture.layer_kinds.len(),
                sources: sources.blocks.len(),
            });
        }
        require_exact(&sources.embedding)?;
        require_exact(&sources.final_norm)?;
        require_exact(&sources.output_head)?;
        for (block, block_sources) in sources.blocks.iter().enumerate() {
            if block_sources.mixer.is_empty() {
                return Err(PlanError::EmptyMixerSources { block });
            }
            require_exact(&block_sources.input_norm)?;
            for source in &block_sources.mixer {
                require_exact(source)?;
            }
            require_exact(&block_sources.post_attention_norm)?;
            require_exact(&block_sources.gate)?;
            require_exact(&block_sources.up)?;
            require_exact(&block_sources.down)?;
        }

        let mut nodes = Vec::new();
        let embedding_source_ready =
            self.source_pipeline(&mut nodes, token_ordinal, 0, 0, 0, sources.embedding)?;
        let embedding_node = self.node(
            token_ordinal,
            0,
            1,
            WorkKind::TokenEmbedding,
            ResourceClass::Compute,
            3,
            vec![embedding_source_ready],
            None,
        )?;
        let mut previous_hidden = embedding_node.id;
        nodes.push(embedding_node);
        let mut block_output_nodes = Vec::with_capacity(sources.blocks.len());

        let layer_kinds = self.architecture.layer_kinds.clone();
        let all_block_sources = sources.blocks;
        if let Some(island_width) = self.execution_granularity.streamed_island_width() {
            let mut block_sources = all_block_sources.into_iter().enumerate();
            while let Some((block_index, first_sources)) = block_sources.next() {
                let block = u32::try_from(block_index).map_err(|_| PlanError::PriorityOverflow)?;
                let priority_base = u16::try_from(block_index)
                    .map_err(|_| PlanError::PriorityOverflow)?
                    .checked_mul(32)
                    .ok_or(PlanError::PriorityOverflow)?;
                let first_demands = ordered_block_demands(first_sources);
                let mut source_demand_block_counts = vec![u16::try_from(first_demands.len())
                    .map_err(|_| PlanError::SourceDemandCountOverflow)?];
                let mut source_demands = first_demands;
                for expected_offset in 1..island_width {
                    let Some((next_index, next_sources)) = block_sources.next() else {
                        break;
                    };
                    debug_assert_eq!(next_index, block_index + expected_offset);
                    let demands = ordered_block_demands(next_sources);
                    source_demand_block_counts.push(
                        u16::try_from(demands.len())
                            .map_err(|_| PlanError::SourceDemandCountOverflow)?,
                    );
                    source_demands.extend(demands);
                }

                let mut block_body = self.node(
                    token_ordinal,
                    block,
                    20_000,
                    WorkKind::ModelBlockBody,
                    ResourceClass::Compute,
                    add_priority(priority_base, 13)?,
                    vec![previous_hidden],
                    None,
                )?;
                block_body.source_demands = source_demands;
                block_body.source_demand_block_counts = source_demand_block_counts;
                previous_hidden = block_body.id;
                block_output_nodes.push(block_body.id);
                nodes.push(block_body);
            }
        } else {
            for (block_index, (kind, block_sources)) in
                layer_kinds.into_iter().zip(all_block_sources).enumerate()
            {
                let block = u32::try_from(block_index).map_err(|_| PlanError::PriorityOverflow)?;
                let priority_base = u16::try_from(block_index)
                    .map_err(|_| PlanError::PriorityOverflow)?
                    .checked_mul(32)
                    .ok_or(PlanError::PriorityOverflow)?;

                let input_norm_ready = self.source_pipeline(
                    &mut nodes,
                    token_ordinal,
                    block,
                    9_998,
                    priority_base,
                    block_sources.input_norm,
                )?;
                let mut mixer_source_ready = Vec::with_capacity(block_sources.mixer.len());
                for (source_index, source) in block_sources.mixer.into_iter().enumerate() {
                    let group =
                        u32::try_from(source_index).map_err(|_| PlanError::PriorityOverflow)?;
                    mixer_source_ready.push(self.source_pipeline(
                        &mut nodes,
                        token_ordinal,
                        block,
                        group,
                        priority_base,
                        source,
                    )?);
                }

                let post_norm_ready = self.source_pipeline(
                    &mut nodes,
                    token_ordinal,
                    block,
                    9_999,
                    add_priority(priority_base, 4)?,
                    block_sources.post_attention_norm,
                )?;
                let gate_ready = self.source_pipeline(
                    &mut nodes,
                    token_ordinal,
                    block,
                    10_000,
                    add_priority(priority_base, 5)?,
                    block_sources.gate,
                )?;
                let up_ready = self.source_pipeline(
                    &mut nodes,
                    token_ordinal,
                    block,
                    10_001,
                    add_priority(priority_base, 5)?,
                    block_sources.up,
                )?;
                let down_ready = self.source_pipeline(
                    &mut nodes,
                    token_ordinal,
                    block,
                    10_002,
                    add_priority(priority_base, 8)?,
                    block_sources.down,
                )?;

                match self.execution_granularity {
                    DenseExecutionGranularity::StreamedBlockIsland
                    | DenseExecutionGranularity::StreamedTwoBlockIsland
                    | DenseExecutionGranularity::StreamedFourBlockIsland => unreachable!(
                        "streamed block islands are emitted before staged source pipelines"
                    ),
                    DenseExecutionGranularity::BlockBody => {
                        let mut dependencies = Vec::with_capacity(mixer_source_ready.len() + 6);
                        dependencies.push(previous_hidden);
                        dependencies.push(input_norm_ready);
                        dependencies.extend(mixer_source_ready);
                        dependencies.push(post_norm_ready);
                        dependencies.push(gate_ready);
                        dependencies.push(up_ready);
                        dependencies.push(down_ready);
                        let block_body = self.node(
                            token_ordinal,
                            block,
                            20_000,
                            WorkKind::ModelBlockBody,
                            ResourceClass::Compute,
                            add_priority(priority_base, 13)?,
                            dependencies,
                            None,
                        )?;
                        previous_hidden = block_body.id;
                        block_output_nodes.push(block_body.id);
                        nodes.push(block_body);
                    }
                    DenseExecutionGranularity::Staged => {
                        let input_norm_node = self.node(
                            token_ordinal,
                            block,
                            19_998,
                            WorkKind::Normalization,
                            ResourceClass::Compute,
                            add_priority(priority_base, 3)?,
                            vec![previous_hidden, input_norm_ready],
                            None,
                        )?;
                        nodes.push(input_norm_node.clone());

                        let mut mixer_dependencies =
                            Vec::with_capacity(mixer_source_ready.len() + 1);
                        mixer_dependencies.push(input_norm_node.id);
                        mixer_dependencies.extend(mixer_source_ready);
                        let mixer_node = self.node(
                            token_ordinal,
                            block,
                            20_000,
                            match kind {
                                MixerKind::LinearAttention => WorkKind::LinearMixer,
                                MixerKind::FullAttention => WorkKind::FullAttention,
                            },
                            ResourceClass::Compute,
                            add_priority(priority_base, 6)?,
                            mixer_dependencies,
                            None,
                        )?;
                        nodes.push(mixer_node.clone());

                        let attention_residual_node = self.node(
                            token_ordinal,
                            block,
                            20_001,
                            WorkKind::ResidualAdd,
                            ResourceClass::Compute,
                            add_priority(priority_base, 7)?,
                            vec![previous_hidden, mixer_node.id],
                            None,
                        )?;
                        nodes.push(attention_residual_node.clone());

                        let post_norm_node = self.node(
                            token_ordinal,
                            block,
                            20_002,
                            WorkKind::Normalization,
                            ResourceClass::Compute,
                            add_priority(priority_base, 8)?,
                            vec![attention_residual_node.id, post_norm_ready],
                            None,
                        )?;
                        nodes.push(post_norm_node.clone());

                        let gate_up_node = self.node(
                            token_ordinal,
                            block,
                            20_003,
                            WorkKind::DenseFfnGateUp,
                            ResourceClass::Compute,
                            add_priority(priority_base, 10)?,
                            vec![post_norm_node.id, gate_ready, up_ready],
                            None,
                        )?;
                        nodes.push(gate_up_node.clone());

                        let activation_node = self.node(
                            token_ordinal,
                            block,
                            20_004,
                            WorkKind::GatedActivation,
                            ResourceClass::Compute,
                            add_priority(priority_base, 11)?,
                            vec![gate_up_node.id],
                            None,
                        )?;
                        nodes.push(activation_node.clone());

                        let down_node = self.node(
                            token_ordinal,
                            block,
                            20_005,
                            WorkKind::DenseFfnDown,
                            ResourceClass::Compute,
                            add_priority(priority_base, 12)?,
                            vec![activation_node.id, down_ready],
                            None,
                        )?;
                        nodes.push(down_node.clone());

                        let residual_node = self.node(
                            token_ordinal,
                            block,
                            20_006,
                            WorkKind::ResidualAdd,
                            ResourceClass::Compute,
                            add_priority(priority_base, 13)?,
                            vec![attention_residual_node.id, down_node.id],
                            None,
                        )?;
                        previous_hidden = residual_node.id;
                        block_output_nodes.push(residual_node.id);
                        nodes.push(residual_node);
                    }
                }
            }
        }

        let terminal_block = u32::try_from(self.architecture.layer_kinds.len())
            .map_err(|_| PlanError::PriorityOverflow)?;
        let terminal_priority = u16::try_from(self.architecture.layer_kinds.len())
            .map_err(|_| PlanError::PriorityOverflow)?
            .checked_mul(32)
            .ok_or(PlanError::PriorityOverflow)?;
        let norm_ready = self.source_pipeline(
            &mut nodes,
            token_ordinal,
            terminal_block,
            30_000,
            terminal_priority,
            sources.final_norm,
        )?;
        let head_ready = self.source_pipeline(
            &mut nodes,
            token_ordinal,
            terminal_block,
            30_001,
            terminal_priority,
            sources.output_head,
        )?;
        let final_norm_node = self.node(
            token_ordinal,
            terminal_block,
            30_002,
            WorkKind::Normalization,
            ResourceClass::Compute,
            add_priority(terminal_priority, 4)?,
            vec![previous_hidden, norm_ready],
            None,
        )?;
        nodes.push(final_norm_node.clone());
        let output_head_node = self.node(
            token_ordinal,
            terminal_block,
            30_003,
            WorkKind::OutputHead,
            ResourceClass::Compute,
            add_priority(terminal_priority, 5)?,
            vec![final_norm_node.id, head_ready],
            None,
        )?;
        nodes.push(output_head_node.clone());
        let topk_node = self.node(
            token_ordinal,
            terminal_block,
            30_004,
            WorkKind::DeviceTopK,
            ResourceClass::Compute,
            add_priority(terminal_priority, 6)?,
            vec![output_head_node.id],
            None,
        )?;
        nodes.push(topk_node.clone());
        let warden_input_node = self.node(
            token_ordinal,
            terminal_block,
            30_005,
            WorkKind::DeviceToHost,
            ResourceClass::Transfer,
            add_priority(terminal_priority, 7)?,
            vec![topk_node.id],
            None,
        )?;
        nodes.push(warden_input_node.clone());

        let node_count = nodes.len();
        scheduler.add_nodes(nodes)?;
        Ok(DenseTokenPlan {
            token_ordinal,
            node_count,
            block_output_nodes,
            output_head_node: output_head_node.id,
            warden_input_node: warden_input_node.id,
        })
    }

    /// Resolve the sealed model plan through the validated MLF catalog once,
    /// then compile only compact source identities into the scheduler graph.
    pub fn compile_token_from_catalog(
        &mut self,
        scheduler: &mut PersistentRequestScheduler,
        token_ordinal: u64,
        catalog: &MlfSourceCatalog,
        slots: DenseTokenSourceSlots,
    ) -> Result<DenseTokenPlan, PlanError> {
        let source = |plan_slot| {
            catalog
                .demand(plan_slot)
                .map_err(|_| PlanError::UnknownSourceSlot { plan_slot })
        };
        let blocks = slots
            .blocks
            .into_iter()
            .map(|block| {
                Ok(DenseBlockSources {
                    input_norm: source(block.input_norm)?,
                    mixer: block
                        .mixer
                        .into_iter()
                        .map(source)
                        .collect::<Result<Vec<_>, _>>()?,
                    post_attention_norm: source(block.post_attention_norm)?,
                    gate: source(block.gate)?,
                    up: source(block.up)?,
                    down: source(block.down)?,
                })
            })
            .collect::<Result<Vec<_>, PlanError>>()?;
        self.compile_token(
            scheduler,
            token_ordinal,
            DenseTokenSources {
                embedding: source(slots.embedding)?,
                blocks,
                final_norm: source(slots.final_norm)?,
                output_head: source(slots.output_head)?,
            },
        )
    }

    fn source_pipeline(
        &mut self,
        nodes: &mut Vec<WorkNode>,
        token_ordinal: u64,
        block_ordinal: u32,
        group_ordinal: u32,
        priority: u16,
        source: SourceDemand,
    ) -> Result<NodeId, PlanError> {
        let source_node = self.node(
            token_ordinal,
            block_ordinal,
            group_ordinal,
            WorkKind::SourceRead,
            ResourceClass::Source,
            priority,
            vec![],
            Some(source),
        )?;
        nodes.push(source_node.clone());
        let prepare_node = self.node(
            token_ordinal,
            block_ordinal,
            group_ordinal,
            WorkKind::PayloadPrepare,
            ResourceClass::Source,
            add_priority(priority, 1)?,
            vec![source_node.id],
            None,
        )?;
        nodes.push(prepare_node.clone());
        let transfer_node = self.node(
            token_ordinal,
            block_ordinal,
            group_ordinal,
            WorkKind::HostToDevice,
            ResourceClass::Transfer,
            add_priority(priority, 2)?,
            vec![prepare_node.id],
            None,
        )?;
        nodes.push(transfer_node.clone());
        Ok(transfer_node.id)
    }

    #[allow(clippy::too_many_arguments)]
    fn node(
        &mut self,
        token_ordinal: u64,
        block_ordinal: u32,
        group_ordinal: u32,
        kind: WorkKind,
        resource: ResourceClass,
        priority: u16,
        dependencies: Vec<NodeId>,
        source: Option<SourceDemand>,
    ) -> Result<WorkNode, PlanError> {
        let id = NodeId(self.next_node_id);
        self.next_node_id = self
            .next_node_id
            .checked_add(1)
            .ok_or(PlanError::NodeIdOverflow)?;
        Ok(WorkNode {
            id,
            token_ordinal,
            block_ordinal,
            group_ordinal,
            kind,
            resource,
            priority,
            dependencies,
            source,
            source_demands: Vec::new(),
            source_demand_block_counts: Vec::new(),
        })
    }
}

fn require_exact(source: &SourceDemand) -> Result<(), PlanError> {
    if source.authority != DemandAuthority::Exact {
        return Err(PlanError::NonExactSource {
            plan_slot: source.plan_slot,
        });
    }
    Ok(())
}

fn ordered_block_demands(block: DenseBlockSources) -> Vec<SourceDemand> {
    let mut demands = Vec::with_capacity(block.mixer.len() + 5);
    demands.push(block.input_norm);
    demands.extend(block.mixer);
    demands.push(block.post_attention_norm);
    demands.push(block.gate);
    demands.push(block.up);
    demands.push(block.down);
    demands
}

fn add_priority(base: u16, delta: u16) -> Result<u16, PlanError> {
    base.checked_add(delta).ok_or(PlanError::PriorityOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lokai_runtime_abi::LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK;
    use lokai_runtime_core::{
        admit_execution, admit_session, run_native_token_loop, Completion, DispatchLimits,
        DispatchedWork, ExecutionAdmission, LifecycleAttribution, MlfSourceSpec, NativeExecutor,
        NativeWarden, SessionAdmission, TokenLoopTermination, WardenDirective, WardenInput,
    };
    use sha2::{Digest, Sha256};
    use std::collections::VecDeque;
    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn source(slot: u64) -> SourceDemand {
        let mut identity = [0u8; 32];
        identity[..8].copy_from_slice(&slot.to_le_bytes());
        SourceDemand {
            identity_sha256: identity,
            plan_slot: slot,
            source_bytes: 1024,
            authority: DemandAuthority::Exact,
        }
    }

    fn scheduler() -> PersistentRequestScheduler {
        let phase_a = b"phase-a".to_vec();
        let work = b"work".to_vec();
        let session = admit_session(SessionAdmission {
            request_id: "r".into(),
            model_id: "qwen3.8-27b".into(),
            backend_id: "cuda".into(),
            runtime_payload_handle: b"mlf".to_vec(),
            sealed_phase_a_contract_sha256: Sha256::digest(&phase_a).into(),
            sealed_phase_a_contract: phase_a,
            phase_a_epoch: 1,
            module_policy_flags: 0,
            module_capability_flags: LOKAI_MODULE_FULL_GLASS_BOX_CAPABILITY_MASK,
        })
        .unwrap();
        let execution = admit_execution(ExecutionAdmission {
            requested_steps: 1,
            maximum_steps: 4,
            topk_trace_width: 256,
            execution_flags: 0,
            work_unit_contract_sha256: Sha256::digest(&work).into(),
            work_unit_contract: work,
        })
        .unwrap();
        PersistentRequestScheduler::new(session, execution)
    }

    fn two_block_sources() -> DenseTokenSources {
        DenseTokenSources {
            embedding: source(1),
            blocks: vec![
                DenseBlockSources {
                    input_norm: source(9),
                    mixer: vec![source(10), source(11)],
                    post_attention_norm: source(12),
                    gate: source(13),
                    up: source(14),
                    down: source(15),
                },
                DenseBlockSources {
                    input_norm: source(19),
                    mixer: vec![source(20), source(21)],
                    post_attention_norm: source(22),
                    gate: source(23),
                    up: source(24),
                    down: source(25),
                },
            ],
            final_norm: source(30),
            output_head: source(31),
        }
    }

    fn two_block_slots() -> DenseTokenSourceSlots {
        DenseTokenSourceSlots {
            embedding: 1,
            blocks: vec![
                DenseBlockSourceSlots {
                    input_norm: 9,
                    mixer: vec![10, 11],
                    post_attention_norm: 12,
                    gate: 13,
                    up: 14,
                    down: 15,
                },
                DenseBlockSourceSlots {
                    input_norm: 19,
                    mixer: vec![20, 21],
                    post_attention_norm: 22,
                    gate: 23,
                    up: 24,
                    down: 25,
                },
            ],
            final_norm: 30,
            output_head: 31,
        }
    }

    fn qwen36_64_block_shape() -> (DenseArchitecture, DenseTokenSources) {
        let mut slot = 1u64;
        let mut next_source = || {
            let value = source(slot);
            slot = slot.saturating_add(1);
            value
        };
        let embedding = next_source();
        let mut layer_kinds = Vec::with_capacity(64);
        let mut blocks = Vec::with_capacity(64);
        for block in 0..64 {
            let full_attention = block % 4 == 3;
            layer_kinds.push(if full_attention {
                MixerKind::FullAttention
            } else {
                MixerKind::LinearAttention
            });
            let mixer_count = if full_attention { 3 } else { 4 };
            blocks.push(DenseBlockSources {
                input_norm: next_source(),
                mixer: (0..mixer_count).map(|_| next_source()).collect(),
                post_attention_norm: next_source(),
                gate: next_source(),
                up: next_source(),
                down: next_source(),
            });
        }
        let final_norm = next_source();
        let output_head = next_source();
        (
            DenseArchitecture {
                family: DenseFamily::Qwen36,
                hidden_size: 5120,
                vocabulary_size: 248_320,
                layer_kinds,
            },
            DenseTokenSources {
                embedding,
                blocks,
                final_norm,
                output_head,
            },
        )
    }

    struct ConformanceExecutor {
        pending: VecDeque<Completion>,
        seen_kinds: Vec<WorkKind>,
        seen_source_demand_counts: Vec<usize>,
        seen_source_demand_block_counts: Vec<Vec<u16>>,
    }

    impl NativeExecutor for ConformanceExecutor {
        type Error = &'static str;

        fn submit(&mut self, work: &[DispatchedWork]) -> Result<(), Self::Error> {
            for item in work {
                self.seen_kinds.push(item.node.kind);
                if !item.node.source_demands.is_empty() {
                    self.seen_source_demand_counts
                        .push(item.node.source_demands.len());
                    self.seen_source_demand_block_counts
                        .push(item.node.source_demand_block_counts.clone());
                }
                self.pending.push_back(Completion {
                    node_id: item.node.id,
                    ok: true,
                    source_bytes: item
                        .node
                        .source
                        .as_ref()
                        .map(|source| source.source_bytes)
                        .unwrap_or(0)
                        .saturating_add(
                            item.node
                                .source_demands
                                .iter()
                                .map(|source| source.source_bytes)
                                .sum::<u64>(),
                        ),
                    device_bytes: 0,
                    source_cache_hit: (!item.node.source_demands.is_empty())
                        .then_some(false)
                        .or_else(|| item.node.source.as_ref().map(|_| false)),
                    attribution: LifecycleAttribution {
                        body_compute_ns: u64::from(matches!(
                            item.node.resource,
                            ResourceClass::Compute
                        )),
                        ..Default::default()
                    },
                });
            }
            Ok(())
        }

        fn wait_next(&mut self) -> Result<Completion, Self::Error> {
            self.pending.pop_front().ok_or("empty")
        }

        fn cancel_all(&mut self) -> Result<(), Self::Error> {
            self.pending.clear();
            Ok(())
        }

        fn warden_input(&mut self, token_ordinal: u64) -> Result<WardenInput, Self::Error> {
            Ok(WardenInput {
                token_ordinal,
                accepted_token_id: 11,
                topk_token_ids: vec![11, 7],
                topk_logit_bits: vec![1.0f32.to_bits(), 0.5f32.to_bits()],
                tensor_wobble_bits: 0.0f32.to_bits(),
                stop_token: token_ordinal == 1,
            })
        }
    }

    struct ConformanceWarden;

    impl NativeWarden for ConformanceWarden {
        type Error = &'static str;

        fn evaluate(
            &mut self,
            input: &WardenInput,
        ) -> Result<(WardenDirective, LifecycleAttribution), Self::Error> {
            let directive = if input.stop_token {
                WardenDirective::Stop
            } else {
                WardenDirective::Continue
            };
            Ok((directive, LifecycleAttribution::default()))
        }
    }

    fn write_test_mlf(path: &Path) {
        let name = "shared.test.tensor";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"MLF1");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&[2, 0]);
        bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn qwen36_and_validated_qwen38_share_the_same_dense_lifecycle() {
        for family in [
            DenseFamily::Qwen35Hybrid,
            DenseFamily::Qwen36,
            DenseFamily::Qwen38ValidatedCompatible,
        ] {
            let mut scheduler = scheduler();
            scheduler.begin_token(0).unwrap();
            let mut planner = DenseTokenPlanner::new(DenseArchitecture {
                family,
                hidden_size: 5120,
                vocabulary_size: 248_320,
                layer_kinds: vec![MixerKind::LinearAttention, MixerKind::FullAttention],
            })
            .unwrap();
            let plan = planner
                .compile_token(&mut scheduler, 0, two_block_sources())
                .unwrap();
            assert_eq!(plan.block_output_nodes.len(), 2);
            assert!(plan.node_count > 20);
            assert_ne!(plan.output_head_node, plan.warden_input_node);

            let first = scheduler
                .dispatch_ready(DispatchLimits {
                    source: 32,
                    transfer: 4,
                    compute: 2,
                    control: 1,
                })
                .unwrap();
            assert!(first
                .iter()
                .all(|work| work.node.kind == WorkKind::SourceRead));
            assert!(first.iter().any(|work| work.node.block_ordinal == 1));
        }
    }

    #[test]
    fn qwen_dense_module_runs_the_shared_native_multi_token_spine() {
        let architecture = DenseArchitecture {
            family: DenseFamily::Qwen36,
            hidden_size: 5120,
            vocabulary_size: 248_320,
            layer_kinds: vec![MixerKind::LinearAttention, MixerKind::FullAttention],
        };
        let mut planner =
            DenseStaticTokenLoopPlanner::new(architecture, two_block_sources()).unwrap();
        let mut scheduler = scheduler();
        let mut executor = ConformanceExecutor {
            pending: VecDeque::new(),
            seen_kinds: Vec::new(),
            seen_source_demand_counts: Vec::new(),
            seen_source_demand_block_counts: Vec::new(),
        };

        let outcome = run_native_token_loop(
            &mut planner,
            &mut scheduler,
            &mut executor,
            &mut ConformanceWarden,
            DispatchLimits {
                source: 32,
                transfer: 8,
                compute: 4,
                control: 1,
            },
        )
        .unwrap();

        assert_eq!(outcome.termination, TokenLoopTermination::WardenStop);
        assert_eq!(outcome.generated_tokens, 2);
        assert_eq!(outcome.receipt.receipt.python_hotpath_crossings, 0);
        assert_eq!(outcome.receipt.receipt.failed_nodes, 0);
        assert!(outcome.receipt.receipt.completed_nodes > 40);
        assert!(outcome.receipt.receipt.source_bytes > 0);
        assert!(outcome.receipt.receipt.full_lokai_invariants_hold());
    }

    #[test]
    fn block_body_granularity_preserves_sources_without_internal_compute_fences() {
        let architecture = DenseArchitecture {
            family: DenseFamily::Qwen36,
            hidden_size: 5120,
            vocabulary_size: 248_320,
            layer_kinds: vec![MixerKind::LinearAttention, MixerKind::FullAttention],
        };
        let mut planner =
            DenseStaticTokenLoopPlanner::new_block_body(architecture, two_block_sources()).unwrap();
        assert_eq!(
            planner.planner.execution_granularity(),
            DenseExecutionGranularity::BlockBody
        );
        let mut scheduler = scheduler();
        let mut executor = ConformanceExecutor {
            pending: VecDeque::new(),
            seen_kinds: Vec::new(),
            seen_source_demand_counts: Vec::new(),
            seen_source_demand_block_counts: Vec::new(),
        };

        let outcome = run_native_token_loop(
            &mut planner,
            &mut scheduler,
            &mut executor,
            &mut ConformanceWarden,
            DispatchLimits {
                source: 64,
                transfer: 16,
                compute: 4,
                control: 1,
            },
        )
        .unwrap();

        assert_eq!(outcome.termination, TokenLoopTermination::WardenStop);
        assert_eq!(outcome.generated_tokens, 2);
        assert_eq!(
            executor
                .seen_kinds
                .iter()
                .filter(|kind| **kind == WorkKind::ModelBlockBody)
                .count(),
            4
        );
        assert!(!executor.seen_kinds.iter().any(|kind| matches!(
            kind,
            WorkKind::LinearMixer
                | WorkKind::FullAttention
                | WorkKind::DenseFfnGateUp
                | WorkKind::GatedActivation
                | WorkKind::DenseFfnDown
                | WorkKind::ResidualAdd
        )));
        assert_eq!(outcome.receipt.receipt.source_bytes, 34 * 1024);
        assert_eq!(outcome.receipt.receipt.completed_nodes, 116);
        assert_eq!(outcome.receipt.receipt.python_hotpath_crossings, 0);
        assert!(outcome.receipt.receipt.full_lokai_invariants_hold());
    }

    #[test]
    fn streamed_block_island_keeps_exact_demands_below_one_physical_completion() {
        let architecture = DenseArchitecture {
            family: DenseFamily::Qwen36,
            hidden_size: 5120,
            vocabulary_size: 248_320,
            layer_kinds: vec![MixerKind::LinearAttention, MixerKind::FullAttention],
        };
        let mut planner = DenseStaticTokenLoopPlanner::new_streamed_block_island(
            architecture,
            two_block_sources(),
        )
        .unwrap();
        assert_eq!(
            planner.planner.execution_granularity(),
            DenseExecutionGranularity::StreamedBlockIsland
        );
        let mut scheduler = scheduler();
        let mut executor = ConformanceExecutor {
            pending: VecDeque::new(),
            seen_kinds: Vec::new(),
            seen_source_demand_counts: Vec::new(),
            seen_source_demand_block_counts: Vec::new(),
        };

        let outcome = run_native_token_loop(
            &mut planner,
            &mut scheduler,
            &mut executor,
            &mut ConformanceWarden,
            DispatchLimits {
                source: 16,
                transfer: 8,
                compute: 2,
                control: 1,
            },
        )
        .unwrap();

        assert_eq!(outcome.termination, TokenLoopTermination::WardenStop);
        assert_eq!(outcome.generated_tokens, 2);
        assert_eq!(
            executor
                .seen_kinds
                .iter()
                .filter(|kind| **kind == WorkKind::ModelBlockBody)
                .count(),
            4
        );
        assert_eq!(executor.seen_source_demand_counts, vec![7, 7, 7, 7]);
        assert_eq!(
            executor.seen_source_demand_block_counts,
            vec![vec![7], vec![7], vec![7], vec![7]]
        );
        assert_eq!(
            executor
                .seen_kinds
                .iter()
                .filter(|kind| **kind == WorkKind::SourceRead)
                .count(),
            6,
            "only embedding, final norm, and output-head sources remain host-visible"
        );
        assert_eq!(outcome.receipt.receipt.source_bytes, 34 * 1024);
        assert_eq!(outcome.receipt.receipt.completed_nodes, 32);
        assert_eq!(outcome.receipt.receipt.streamed_block_island_completions, 4);
        assert_eq!(outcome.receipt.receipt.streamed_blocks_committed, 4);
        assert_eq!(
            outcome.receipt.receipt.maximum_blocks_per_streamed_island,
            1
        );
        assert_eq!(outcome.receipt.receipt.streamed_block_source_demands, 28);
        assert_eq!(
            outcome
                .receipt
                .receipt
                .host_source_stage_completions_avoided,
            84
        );
        assert_eq!(outcome.receipt.receipt.python_hotpath_crossings, 0);
        assert!(outcome.receipt.receipt.full_lokai_invariants_hold());
    }

    #[test]
    fn streamed_block_island_collapses_qwen36_64_block_host_lifecycle() {
        let (architecture, sources) = qwen36_64_block_shape();
        let mut planner =
            DenseStaticTokenLoopPlanner::new_streamed_block_island(architecture, sources).unwrap();
        let mut scheduler = scheduler();
        let mut executor = ConformanceExecutor {
            pending: VecDeque::new(),
            seen_kinds: Vec::new(),
            seen_source_demand_counts: Vec::new(),
            seen_source_demand_block_counts: Vec::new(),
        };

        let outcome = run_native_token_loop(
            &mut planner,
            &mut scheduler,
            &mut executor,
            &mut ConformanceWarden,
            DispatchLimits {
                source: 16,
                transfer: 8,
                compute: 4,
                control: 1,
            },
        )
        .unwrap();

        assert_eq!(outcome.generated_tokens, 2);
        assert_eq!(outcome.receipt.receipt.completed_nodes, 156);
        assert_eq!(
            outcome.receipt.receipt.streamed_block_island_completions,
            128
        );
        assert_eq!(outcome.receipt.receipt.streamed_block_source_demands, 1120);
        assert_eq!(
            outcome
                .receipt
                .receipt
                .host_source_stage_completions_avoided,
            3360
        );
        assert_eq!(outcome.receipt.receipt.source_bytes, 1126 * 1024);
        assert_eq!(
            executor
                .seen_kinds
                .iter()
                .filter(|kind| **kind == WorkKind::SourceRead)
                .count(),
            6
        );
        assert!(outcome.receipt.receipt.full_lokai_invariants_hold());
    }

    #[test]
    fn two_block_island_preserves_exact_block_partitions_under_one_completion() {
        let architecture = DenseArchitecture {
            family: DenseFamily::Qwen36,
            hidden_size: 5120,
            vocabulary_size: 248_320,
            layer_kinds: vec![MixerKind::LinearAttention, MixerKind::FullAttention],
        };
        let mut planner = DenseStaticTokenLoopPlanner::new_streamed_two_block_island(
            architecture,
            two_block_sources(),
        )
        .unwrap();
        let mut scheduler = scheduler();
        let mut executor = ConformanceExecutor {
            pending: VecDeque::new(),
            seen_kinds: Vec::new(),
            seen_source_demand_counts: Vec::new(),
            seen_source_demand_block_counts: Vec::new(),
        };

        let outcome = run_native_token_loop(
            &mut planner,
            &mut scheduler,
            &mut executor,
            &mut ConformanceWarden,
            DispatchLimits {
                source: 16,
                transfer: 8,
                compute: 2,
                control: 1,
            },
        )
        .unwrap();

        assert_eq!(outcome.generated_tokens, 2);
        assert_eq!(executor.seen_source_demand_counts, vec![14, 14]);
        assert_eq!(
            executor.seen_source_demand_block_counts,
            vec![vec![7, 7], vec![7, 7]]
        );
        assert_eq!(outcome.receipt.receipt.completed_nodes, 30);
        assert_eq!(outcome.receipt.receipt.streamed_block_island_completions, 2);
        assert_eq!(outcome.receipt.receipt.streamed_blocks_committed, 4);
        assert_eq!(
            outcome.receipt.receipt.maximum_blocks_per_streamed_island,
            2
        );
        assert_eq!(outcome.receipt.receipt.streamed_block_source_demands, 28);
        assert_eq!(
            outcome
                .receipt
                .receipt
                .host_source_stage_completions_avoided,
            84
        );
        assert!(outcome.receipt.receipt.full_lokai_invariants_hold());
    }

    #[test]
    fn two_block_island_halves_qwen36_64_block_physical_completions() {
        let (architecture, sources) = qwen36_64_block_shape();
        let mut planner =
            DenseStaticTokenLoopPlanner::new_streamed_two_block_island(architecture, sources)
                .unwrap();
        let mut scheduler = scheduler();
        let mut executor = ConformanceExecutor {
            pending: VecDeque::new(),
            seen_kinds: Vec::new(),
            seen_source_demand_counts: Vec::new(),
            seen_source_demand_block_counts: Vec::new(),
        };

        let outcome = run_native_token_loop(
            &mut planner,
            &mut scheduler,
            &mut executor,
            &mut ConformanceWarden,
            DispatchLimits {
                source: 16,
                transfer: 8,
                compute: 4,
                control: 1,
            },
        )
        .unwrap();

        assert_eq!(outcome.generated_tokens, 2);
        assert_eq!(outcome.receipt.receipt.completed_nodes, 92);
        assert_eq!(
            outcome.receipt.receipt.streamed_block_island_completions,
            64
        );
        assert_eq!(outcome.receipt.receipt.streamed_blocks_committed, 128);
        assert_eq!(
            outcome.receipt.receipt.maximum_blocks_per_streamed_island,
            2
        );
        assert_eq!(outcome.receipt.receipt.streamed_block_source_demands, 1120);
        assert_eq!(
            outcome
                .receipt
                .receipt
                .host_source_stage_completions_avoided,
            3360
        );
        assert_eq!(executor.seen_source_demand_block_counts.len(), 64);
        assert!(executor
            .seen_source_demand_block_counts
            .iter()
            .all(|counts| counts.len() == 2));
        assert!(outcome.receipt.receipt.full_lokai_invariants_hold());
    }

    #[test]
    fn four_block_island_quarters_qwen36_64_block_physical_completions() {
        let (architecture, sources) = qwen36_64_block_shape();
        let mut planner =
            DenseStaticTokenLoopPlanner::new_streamed_four_block_island(architecture, sources)
                .unwrap();
        let mut scheduler = scheduler();
        let mut executor = ConformanceExecutor {
            pending: VecDeque::new(),
            seen_kinds: Vec::new(),
            seen_source_demand_counts: Vec::new(),
            seen_source_demand_block_counts: Vec::new(),
        };

        let outcome = run_native_token_loop(
            &mut planner,
            &mut scheduler,
            &mut executor,
            &mut ConformanceWarden,
            DispatchLimits {
                source: 16,
                transfer: 8,
                compute: 4,
                control: 1,
            },
        )
        .unwrap();

        assert_eq!(outcome.generated_tokens, 2);
        assert_eq!(outcome.receipt.receipt.completed_nodes, 60);
        assert_eq!(
            outcome.receipt.receipt.streamed_block_island_completions,
            32
        );
        assert_eq!(outcome.receipt.receipt.streamed_blocks_committed, 128);
        assert_eq!(
            outcome.receipt.receipt.maximum_blocks_per_streamed_island,
            4
        );
        assert_eq!(outcome.receipt.receipt.streamed_block_source_demands, 1120);
        assert_eq!(
            outcome
                .receipt
                .receipt
                .host_source_stage_completions_avoided,
            3360
        );
        assert_eq!(executor.seen_source_demand_block_counts.len(), 32);
        assert!(executor
            .seen_source_demand_block_counts
            .iter()
            .all(|counts| counts.len() == 4));
        assert!(outcome.receipt.receipt.full_lokai_invariants_hold());
    }

    #[test]
    fn admitted_four_reader_vulkan_session_selects_four_block_islands() {
        let (architecture, sources) = qwen36_64_block_shape();
        let plan = QwenVulkanSessionPlan {
            recurrent_state_mode: VulkanRecurrentStateMode::Persistent,
            output_head_mode: VulkanOutputHeadMode::StreamedSegment,
            source_reader_count: 4,
            required_host_bytes: 32 * 1024 * 1024,
            required_device_bytes: 672_664_000,
            maximum_single_allocation_bytes: 56_623_104,
            admitted_host_budget_bytes: 1_577_480_192,
            admitted_device_budget_bytes: 805_306_368,
            exact_math: true,
        };
        let planner =
            DenseStaticTokenLoopPlanner::new_streamed_vulkan_session(architecture, sources, &plan)
                .unwrap();
        assert_eq!(
            planner.planner.execution_granularity(),
            DenseExecutionGranularity::StreamedFourBlockIsland
        );
    }

    #[test]
    fn rejects_unvalidated_predictive_source_from_dense_exact_path() {
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        let mut planner = DenseTokenPlanner::new(DenseArchitecture {
            family: DenseFamily::Qwen36,
            hidden_size: 4096,
            vocabulary_size: 128_000,
            layer_kinds: vec![MixerKind::LinearAttention, MixerKind::FullAttention],
        })
        .unwrap();
        let mut sources = two_block_sources();
        sources.blocks[0].down.authority = DemandAuthority::PredictiveHint;
        assert!(matches!(
            planner.compile_token(&mut scheduler, 0, sources),
            Err(PlanError::NonExactSource { plan_slot: 15 })
        ));
    }

    #[test]
    fn compiles_sealed_catalog_slots_without_tensor_map_lookup() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_qwen36_catalog_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        write_test_mlf(&root.join("shared.mlf"));
        let slots = [
            1, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 24, 25, 30, 31,
        ];
        let specs = slots.map(|plan_slot| MlfSourceSpec {
            plan_slot,
            relative_path: "shared.mlf".into(),
            expected_tensor_name: "shared.test.tensor".into(),
            source_artifact_sha256: [3; 32],
            payload_slice: None,
        });
        let catalog = MlfSourceCatalog::open(&root, [5; 32], specs).unwrap();
        let mut scheduler = scheduler();
        scheduler.begin_token(0).unwrap();
        let mut planner = DenseTokenPlanner::new(DenseArchitecture {
            family: DenseFamily::Qwen36,
            hidden_size: 4096,
            vocabulary_size: 128_000,
            layer_kinds: vec![MixerKind::LinearAttention, MixerKind::FullAttention],
        })
        .unwrap();
        let plan = planner
            .compile_token_from_catalog(&mut scheduler, 0, &catalog, two_block_slots())
            .unwrap();
        assert!(plan.node_count > 20);
        assert_eq!(catalog.len(), slots.len());
        fs::remove_dir_all(root).unwrap();
    }

    fn test_binding(plan_slot: u64, role: &'static str) -> DenseTensorBinding {
        DenseTensorBinding {
            plan_slot,
            role,
            name: "shared.test.tensor".into(),
            mlf_relative_path: "shared.mlf".into(),
            shape: vec![2],
            qtype: "BF16".into(),
            source_bytes: 4,
        }
    }

    fn test_full_attention_block() -> DenseBlockRolePlan {
        DenseBlockRolePlan {
            block_index: 0,
            input_norm: test_binding(1, "input_norm"),
            mixer: DenseMixerRolePlan::Full(Box::new(DenseFullAttentionRolePlan {
                q_proj: test_binding(2, "q_proj"),
                k_proj: test_binding(3, "k_proj"),
                v_proj: test_binding(4, "v_proj"),
                o_proj: test_binding(5, "o_proj"),
                q_norm: test_binding(6, "q_norm"),
                k_norm: test_binding(7, "k_norm"),
            })),
            post_attention_norm: test_binding(8, "post_attention_norm"),
            gate: test_binding(9, "gate"),
            up: test_binding(10, "up"),
            down: test_binding(11, "down"),
        }
    }

    #[test]
    fn streamed_block_demands_join_role_slots_to_catalog_identities() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_qwen36_block_island_catalog_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        write_test_mlf(&root.join("shared.mlf"));
        let specs = (1..=11).map(|plan_slot| MlfSourceSpec {
            plan_slot,
            relative_path: "shared.mlf".into(),
            expected_tensor_name: "shared.test.tensor".into(),
            source_artifact_sha256: [3; 32],
            payload_slice: None,
        });
        let catalog = MlfSourceCatalog::open(&root, [5; 32], specs).unwrap();
        let block = test_full_attention_block();

        let demands = dense_cuda_streamed_block_demands(&catalog, &block).unwrap();

        assert_eq!(demands.len(), 11);
        assert_eq!(
            demands
                .iter()
                .map(|demand| demand.plan_slot)
                .collect::<Vec<_>>(),
            (1..=11).collect::<Vec<_>>()
        );
        assert!(demands
            .iter()
            .all(|demand| demand.authority == CudaDemandAuthority::Exact));
        assert_eq!(
            demands
                .iter()
                .map(|demand| demand.identity_sha256)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            demands.len()
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn streamed_block_source_island_carries_catalog_coordinates_below_model_adapter() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_qwen36_physical_source_island_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        write_test_mlf(&root.join("shared.mlf"));
        let specs = (1..=11).map(|plan_slot| MlfSourceSpec {
            plan_slot,
            relative_path: "shared.mlf".into(),
            expected_tensor_name: "shared.test.tensor".into(),
            source_artifact_sha256: [3; 32],
            payload_slice: None,
        });
        let catalog = MlfSourceCatalog::open(&root, [5; 32], specs).unwrap();
        let block = test_full_attention_block();
        let demands = dense_cuda_streamed_block_demands(&catalog, &block).unwrap();
        let submission = CudaSubmission {
            submission_id: 17,
            token_ordinal: 3,
            block_ordinal: 0,
            group_ordinal: 0,
            priority: 0,
            stage: lokai_backend_cuda::execution::CudaExecutionStage::ModelBlockBody,
            completion_scope:
                lokai_backend_cuda::execution::CudaCompletionScope::StreamedBlockIsland,
            source: None,
            source_demands: demands,
            source_demand_block_counts: vec![11],
        };

        let island = dense_cuda_exact_source_island(&catalog, &[block], &submission).unwrap();

        assert_eq!(island.submission_id, 17);
        assert_eq!(island.sources.len(), 11);
        assert_eq!(island.declared_source_bytes, 44);
        assert!(island
            .sources
            .iter()
            .all(|source| source.path.is_absolute()));
        assert!(island.sources.iter().all(|source| source.source_bytes == 4));
        assert_eq!(
            island
                .sources
                .iter()
                .map(|source| source.plan_slot)
                .collect::<Vec<_>>(),
            (1..=11).collect::<Vec<_>>()
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn streamed_block_demands_fail_closed_on_role_catalog_byte_drift() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_qwen36_block_island_byte_drift_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        write_test_mlf(&root.join("shared.mlf"));
        let catalog = MlfSourceCatalog::open(
            &root,
            [5; 32],
            [MlfSourceSpec {
                plan_slot: 1,
                relative_path: "shared.mlf".into(),
                expected_tensor_name: "shared.test.tensor".into(),
                source_artifact_sha256: [3; 32],
                payload_slice: None,
            }],
        )
        .unwrap();
        let mut block = test_full_attention_block();
        block.input_norm.source_bytes = 8;

        assert!(matches!(
            dense_cuda_streamed_block_demands(&catalog, &block),
            Err(PlanError::SourceByteMismatch {
                plan_slot: 1,
                role_plan_bytes: 8,
                catalog_bytes: 4,
            })
        ));
        fs::remove_dir_all(root).unwrap();
    }
}
