use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub mod bf16_linear_attention_component_contract;
pub mod bf16_linear_attention_prefill_batch_component_contract;
pub mod bf16_projection_component_contract;
pub mod bf16_projection_component_loader;
#[cfg(target_os = "linux")]
mod bf16_prompt_plan;
#[cfg(target_os = "linux")]
pub mod bf16_projection_runtime;
pub mod completion_queue;
#[cfg(target_os = "linux")]
pub mod cuda_batch_memcpy;
#[cfg(target_os = "linux")]
pub mod cuda_device_timeline;
pub mod cuda_nvrtc_module;
pub mod cuda_packed_linear_runtime;
#[cfg(target_os = "linux")]
pub mod cuda_resident_source_arena;
#[cfg(target_os = "linux")]
pub mod cuda_session_stream;
#[cfg(target_os = "linux")]
pub mod exact_device_source;
pub mod exact_source_pipeline;
pub mod execution;
pub mod execution_lease_port;
pub mod f32_source_cache_contract;
#[cfg(target_os = "linux")]
pub mod flux_joint_attention_runtime;
pub mod flux_joint_body_component_loader;
pub mod flux_joint_body_contract;
#[cfg(target_os = "linux")]
pub mod flux_joint_ffn_pointwise_runtime;
#[cfg(any(target_os = "linux", target_os = "android"))]
pub mod graph_runtime;
mod hyper_bf16_geometry;
#[cfg(target_os = "linux")]
mod kv_cache_codec;
pub mod kv_cache_dtype;
pub mod kv_cache_storage_source;
#[cfg(any(target_os = "linux", target_os = "android"))]
pub mod native_event_runtime;
pub mod noncausal_attention_component_contract;
pub mod noncausal_attention_component_loader;
#[cfg(target_os = "linux")]
pub mod noncausal_attention_runtime;
pub mod nvrtc_ptx_cache;
pub mod output_residency;
pub mod phase_c_virtual_ffn_contract;
pub mod phase_c_virtual_ffn_runtime;
#[cfg(target_os = "linux")]
pub mod pointwise_runtime;
pub mod projection_source_pack;
mod prompt_phase_scratch;
#[cfg(target_os = "linux")]
pub mod q1_full_attention_kv_set;
pub mod q1_full_block_contract;
pub mod q1_linear_attention_component_loader;
pub mod q1_linear_attention_contract;
pub mod q1_linear_block_contract;
#[cfg(target_os = "linux")]
pub mod q1_linear_state_set;
pub mod q1_projection_component_loader;
pub mod q1_projection_contract;
pub mod q1_prompt_embedding_contract;
pub mod q1_prompt_prefill_contract;
pub mod q1_q8_ffn_component_loader;
pub mod q1_q8_ffn_contract;
#[cfg(target_os = "linux")]
pub mod q1_q8_ffn_runtime;
pub mod q1_q8_ffn_source_pack;
pub mod q1_row_set_body_contract;
pub mod q1_token_body_contract;
pub mod q1_token_body_session;
pub mod q1_token_chain_contract;
pub mod q1_token_chain_profile_contract;
pub mod q1_token_execution_contract;
#[cfg(target_os = "linux")]
pub mod q1_token_io_session;
pub mod q4_block_tail_component_loader;
pub mod q4_block_tail_contract;
pub mod q4_block_tail_session_component_loader;
pub mod q4_block_tail_session_contract;
#[cfg(target_os = "linux")]
pub mod q4_cooperative_ffn_runtime;
pub mod q4_ffn_body_component_loader;
pub mod q4_ffn_body_contract;
#[cfg(target_os = "linux")]
pub mod q4_ffn_body_runtime;
pub mod q4_full_block_session_component_loader;
pub mod q4_full_block_session_contract;
#[cfg(target_os = "linux")]
pub mod q4_gate_up_output_quant_runtime;
#[cfg(target_os = "linux")]
pub mod q4_gate_up_runtime;
#[cfg(target_os = "linux")]
pub mod q4_k_mmq_reference_provider;
mod q4_k_prepared_metadata;
#[cfg(target_os = "linux")]
pub mod q4_large_batch_projection;
pub mod q4_linear_block_session_component_loader;
pub mod q4_linear_block_session_contract;
pub mod q4_projection_module_runtime;
pub mod q4_prompt_batch_contract;
pub mod q4_prompt_body_component_loader;
pub mod q4_prompt_body_contract;
pub mod q4_q8_body_source;
pub mod q4_row_set_body_component_loader;
pub mod q4_row_set_body_contract;
pub mod q4_token_body_component_loader;
pub mod q4_token_body_contract;
pub mod q4_token_body_session;
#[cfg(target_os = "linux")]
pub mod q4_token_io_runtime;
#[cfg(target_os = "linux")]
pub mod q4_token_io_session;
#[cfg(target_os = "linux")]
pub mod qwen35_attention_lease_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_block_tail_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_decode_bf16_gemm_attention_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_execution_resources;
#[cfg(target_os = "linux")]
pub mod qwen35_full_attention_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_linear_attention_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_norm_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_projection_scratch;
#[cfg(target_os = "linux")]
pub mod qwen35_resident_chunk_runtime;
pub mod qwen35_shared_kernel_module_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_tiled_bf16_gemm_attention_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_tiled_recurrent_runtime;
#[cfg(target_os = "linux")]
pub mod qwen35_chunk_delta_runtime;
#[cfg(target_os = "linux")]
pub mod device_f32_validation;
#[cfg(target_os = "linux")]
pub mod qwen36_dense_ffn_upload;
#[cfg(target_os = "linux")]
pub mod qwen36_ffn_prepare_pipeline;
#[cfg(target_os = "linux")]
pub mod qwen36_output_runtime;
#[cfg(target_os = "linux")]
pub mod qwen4exp_linear_attention_runtime;
pub mod qwen4exp_moe_row_batch;
mod qwen4exp_native_cpu_miss_policy;
#[cfg(target_os = "linux")]
pub mod qwen4exp_sparse_indexed_attention_runtime;
#[cfg(target_os = "linux")]
pub mod qwen4exp_sparse_indexed_bf16_gemm_runtime;
#[cfg(target_os = "linux")]
pub mod raw_quant_projection_runtime;
#[cfg(target_os = "linux")]
pub mod standard_causal_attention_runtime;
pub mod tensor_ops_component_contract;
pub mod tensor_ops_component_loader;
#[cfg(target_os = "linux")]
pub mod tensor_ops_runtime;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaBlockDemand {
    pub block_index: usize,
    pub resident_bytes: u64,
    pub source_bytes: u64,
    pub plan_slots: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaResidencyRequest {
    pub free_device_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub output_reserve_bytes: u64,
    pub max_hot_blocks: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaResidencyPlan {
    pub free_device_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub output_reserve_bytes: u64,
    pub streaming_workspace_bytes: u64,
    pub available_static_bytes: u64,
    pub selected_blocks: Vec<usize>,
    pub selected_plan_slots: Vec<u64>,
    pub selected_resident_bytes: u64,
    pub first_streamed_block: Option<usize>,
    pub unallocated_static_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaRollingPolicy {
    pub max_source_blocks: usize,
    pub max_source_bytes: u64,
    pub max_device_blocks: usize,
}

impl Default for CudaRollingPolicy {
    fn default() -> Self {
        Self {
            max_source_blocks: 4,
            max_source_bytes: 4 * 1024 * 1024 * 1024,
            max_device_blocks: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaLeaseTier {
    StaticHot,
    Rolling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaLeaseState {
    StaticReady,
    Cold,
    SourceQueued,
    SourceReady,
    DeviceQueued,
    DeviceReady,
    InUse,
    RetirePending,
    Retired,
    SourceConsumed,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaBlockLease {
    pub block_index: usize,
    pub tier: CudaLeaseTier,
    pub state: CudaLeaseState,
    pub resident_bytes: u64,
    pub source_bytes: u64,
    pub plan_slots: Vec<u64>,
    pub ready_event: Option<u64>,
    pub retire_event: Option<u64>,
    pub failure: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaLeaseCounters {
    pub tokens_started: u64,
    pub source_queued: u64,
    pub source_ready: u64,
    pub source_consumed: u64,
    pub device_queued: u64,
    pub device_ready: u64,
    pub device_reuse_ready: u64,
    pub static_acquires: u64,
    pub rolling_acquires: u64,
    pub retire_pending: u64,
    pub retired: u64,
    pub failures: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaLeaseSnapshot {
    pub schema_version: String,
    pub model_scope: String,
    pub token_ordinal: Option<u64>,
    pub streaming_workspace_bytes: u64,
    pub policy: CudaRollingPolicy,
    pub leases: Vec<CudaBlockLease>,
    pub counters: CudaLeaseCounters,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaBackendError {
    EmptyModelScope,
    EmptyDemandPlan,
    NonContiguousBlock {
        expected: usize,
        actual: usize,
    },
    ZeroResidentDemand(usize),
    DuplicatePlanSlot(u64),
    NumericOverflow(&'static str),
    UnknownBlock(usize),
    StaticLeaseMutation(usize),
    InvalidTransition {
        block: usize,
        from: CudaLeaseState,
        operation: &'static str,
    },
    SourceSizeMismatch {
        block: usize,
        expected: u64,
        actual: u64,
    },
    RollingWorkspaceExceeded {
        block: usize,
        requested: u64,
        capacity: u64,
    },
    ResidencySelectionMismatch,
    RollingWorkspaceUnderprovisioned {
        required: u64,
        capacity: u64,
    },
    DeviceWindowFull,
    TokenOrdinalNotIncreasing {
        prior: u64,
        next: u64,
    },
    FailureMessageEmpty,
}

impl fmt::Display for CudaBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaBackendError {}

pub fn plan_contiguous_residency(
    demands: &[CudaBlockDemand],
    request: &CudaResidencyRequest,
) -> Result<CudaResidencyPlan, CudaBackendError> {
    validate_demands(demands)?;
    let total_resident_bytes = demands.iter().try_fold(0u64, |total, demand| {
        total
            .checked_add(demand.resident_bytes)
            .ok_or(CudaBackendError::NumericOverflow("total_resident_bytes"))
    })?;
    let capacity_before_streaming_workspace = request
        .free_device_bytes
        .saturating_sub(request.runtime_reserve_bytes)
        .saturating_sub(request.output_reserve_bytes);
    let block_limit = request
        .max_hot_blocks
        .unwrap_or(demands.len())
        .min(demands.len());
    let streaming_required =
        block_limit < demands.len() || total_resident_bytes > capacity_before_streaming_workspace;
    let streaming_workspace_bytes = if streaming_required {
        demands
            .iter()
            .map(|demand| demand.resident_bytes)
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    let available_static_bytes =
        capacity_before_streaming_workspace.saturating_sub(streaming_workspace_bytes);

    let mut selected_blocks = Vec::new();
    let mut selected_plan_slots = Vec::new();
    let mut selected_resident_bytes = 0u64;
    for demand in demands.iter().take(block_limit) {
        let next_total = selected_resident_bytes
            .checked_add(demand.resident_bytes)
            .ok_or(CudaBackendError::NumericOverflow("selected_resident_bytes"))?;
        if next_total > available_static_bytes {
            break;
        }
        selected_blocks.push(demand.block_index);
        selected_plan_slots.extend(demand.plan_slots.iter().copied());
        selected_resident_bytes = next_total;
    }

    Ok(CudaResidencyPlan {
        free_device_bytes: request.free_device_bytes,
        runtime_reserve_bytes: request.runtime_reserve_bytes,
        output_reserve_bytes: request.output_reserve_bytes,
        streaming_workspace_bytes,
        available_static_bytes,
        first_streamed_block: demands
            .get(selected_blocks.len())
            .map(|demand| demand.block_index),
        unallocated_static_bytes: available_static_bytes.saturating_sub(selected_resident_bytes),
        selected_blocks,
        selected_plan_slots,
        selected_resident_bytes,
    })
}

fn validate_demands(demands: &[CudaBlockDemand]) -> Result<(), CudaBackendError> {
    if demands.is_empty() {
        return Err(CudaBackendError::EmptyDemandPlan);
    }
    let first = demands[0].block_index;
    let mut slots = BTreeSet::new();
    for (offset, demand) in demands.iter().enumerate() {
        let expected = first
            .checked_add(offset)
            .ok_or(CudaBackendError::NumericOverflow("block_index"))?;
        if demand.block_index != expected {
            return Err(CudaBackendError::NonContiguousBlock {
                expected,
                actual: demand.block_index,
            });
        }
        if demand.resident_bytes == 0 {
            return Err(CudaBackendError::ZeroResidentDemand(demand.block_index));
        }
        for slot in &demand.plan_slots {
            if !slots.insert(*slot) {
                return Err(CudaBackendError::DuplicatePlanSlot(*slot));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct CudaRollingLeaseTable {
    model_scope: String,
    token_ordinal: Option<u64>,
    streaming_workspace_bytes: u64,
    policy: CudaRollingPolicy,
    leases: BTreeMap<usize, CudaBlockLease>,
    counters: CudaLeaseCounters,
}

impl CudaRollingLeaseTable {
    pub fn new(
        model_scope: impl Into<String>,
        demands: &[CudaBlockDemand],
        residency: &CudaResidencyPlan,
        policy: CudaRollingPolicy,
    ) -> Result<Self, CudaBackendError> {
        validate_demands(demands)?;
        let model_scope = model_scope.into();
        if model_scope.trim().is_empty() {
            return Err(CudaBackendError::EmptyModelScope);
        }
        let expected_static_blocks = demands
            .iter()
            .take(residency.selected_blocks.len())
            .map(|demand| demand.block_index)
            .collect::<Vec<_>>();
        if residency.selected_blocks != expected_static_blocks
            || residency.first_streamed_block
                != demands
                    .get(residency.selected_blocks.len())
                    .map(|demand| demand.block_index)
        {
            return Err(CudaBackendError::ResidencySelectionMismatch);
        }
        let required_workspace = demands
            .iter()
            .skip(residency.selected_blocks.len())
            .map(|demand| demand.resident_bytes)
            .max()
            .unwrap_or(0);
        if required_workspace > residency.streaming_workspace_bytes {
            return Err(CudaBackendError::RollingWorkspaceUnderprovisioned {
                required: required_workspace,
                capacity: residency.streaming_workspace_bytes,
            });
        }
        let static_blocks = residency
            .selected_blocks
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let leases = demands
            .iter()
            .map(|demand| {
                let tier = if static_blocks.contains(&demand.block_index) {
                    CudaLeaseTier::StaticHot
                } else {
                    CudaLeaseTier::Rolling
                };
                let state = if tier == CudaLeaseTier::StaticHot {
                    CudaLeaseState::StaticReady
                } else {
                    CudaLeaseState::Cold
                };
                (
                    demand.block_index,
                    CudaBlockLease {
                        block_index: demand.block_index,
                        tier,
                        state,
                        resident_bytes: demand.resident_bytes,
                        source_bytes: demand.source_bytes,
                        plan_slots: demand.plan_slots.clone(),
                        ready_event: None,
                        retire_event: None,
                        failure: None,
                    },
                )
            })
            .collect();
        Ok(Self {
            model_scope,
            token_ordinal: None,
            streaming_workspace_bytes: residency.streaming_workspace_bytes,
            policy,
            leases,
            counters: CudaLeaseCounters::default(),
        })
    }

    pub fn begin_token(&mut self, token_ordinal: u64) -> Result<(), CudaBackendError> {
        self.validate_next_token(token_ordinal)?;
        self.token_ordinal = Some(token_ordinal);
        for lease in self.leases.values_mut() {
            if lease.tier == CudaLeaseTier::Rolling {
                lease.state = CudaLeaseState::Cold;
                lease.ready_event = None;
                lease.retire_event = None;
                lease.failure = None;
            }
        }
        self.counters.tokens_started = self.counters.tokens_started.saturating_add(1);
        Ok(())
    }

    /// Advance a persistent request without discarding exact source payloads.
    /// Device work must be fully retired before the token boundary. A retired
    /// device slot returns to SourceReady because its request-owned source is
    /// still valid and can hydrate the slot again for the next token.
    pub fn advance_token_preserving_source(
        &mut self,
        token_ordinal: u64,
    ) -> Result<(), CudaBackendError> {
        self.validate_next_token(token_ordinal)?;
        for lease in self.leases.values_mut() {
            if lease.tier != CudaLeaseTier::Rolling {
                continue;
            }
            match lease.state {
                CudaLeaseState::Cold
                | CudaLeaseState::SourceQueued
                | CudaLeaseState::SourceReady => {}
                CudaLeaseState::Retired => {
                    lease.state = CudaLeaseState::SourceReady;
                    lease.ready_event = None;
                    lease.retire_event = None;
                }
                CudaLeaseState::SourceConsumed => {
                    lease.state = CudaLeaseState::Cold;
                    lease.ready_event = None;
                    lease.retire_event = None;
                    lease.failure = None;
                }
                CudaLeaseState::DeviceQueued
                | CudaLeaseState::DeviceReady
                | CudaLeaseState::InUse
                | CudaLeaseState::RetirePending
                | CudaLeaseState::Failed
                | CudaLeaseState::StaticReady => {
                    return Err(CudaBackendError::InvalidTransition {
                        block: lease.block_index,
                        from: lease.state,
                        operation: "advance_token_preserving_source",
                    });
                }
            }
        }
        self.token_ordinal = Some(token_ordinal);
        self.counters.tokens_started = self.counters.tokens_started.saturating_add(1);
        Ok(())
    }

    /// Advance a request while retaining an explicitly admitted rolling device set.
    /// Every retained block must have completed its prior-token compute lifecycle.
    pub fn advance_token_preserving_device(
        &mut self,
        token_ordinal: u64,
        resident_blocks: &[usize],
    ) -> Result<(), CudaBackendError> {
        self.validate_next_token(token_ordinal)?;
        let resident_blocks = resident_blocks.iter().copied().collect::<BTreeSet<_>>();
        if resident_blocks.len() > self.policy.max_device_blocks {
            return Err(CudaBackendError::DeviceWindowFull);
        }
        for block in &resident_blocks {
            let lease = self
                .leases
                .get(block)
                .ok_or(CudaBackendError::UnknownBlock(*block))?;
            if lease.tier != CudaLeaseTier::Rolling {
                return Err(CudaBackendError::StaticLeaseMutation(*block));
            }
        }
        for lease in self.leases.values_mut() {
            if lease.tier != CudaLeaseTier::Rolling {
                continue;
            }
            match lease.state {
                CudaLeaseState::Cold
                | CudaLeaseState::SourceQueued
                | CudaLeaseState::SourceReady => {
                    if resident_blocks.contains(&lease.block_index) {
                        return Err(CudaBackendError::InvalidTransition {
                            block: lease.block_index,
                            from: lease.state,
                            operation: "advance_token_preserving_device",
                        });
                    }
                }
                CudaLeaseState::Retired => {
                    lease.retire_event = None;
                    if resident_blocks.contains(&lease.block_index) {
                        lease.state = CudaLeaseState::DeviceReady;
                        self.counters.device_reuse_ready =
                            self.counters.device_reuse_ready.saturating_add(1);
                    } else {
                        lease.state = CudaLeaseState::SourceReady;
                        lease.ready_event = None;
                    }
                }
                CudaLeaseState::SourceConsumed => {
                    if resident_blocks.contains(&lease.block_index) {
                        return Err(CudaBackendError::InvalidTransition {
                            block: lease.block_index,
                            from: lease.state,
                            operation: "advance_token_preserving_device",
                        });
                    }
                    lease.state = CudaLeaseState::Cold;
                    lease.ready_event = None;
                    lease.retire_event = None;
                    lease.failure = None;
                }
                CudaLeaseState::DeviceQueued
                | CudaLeaseState::DeviceReady
                | CudaLeaseState::InUse
                | CudaLeaseState::RetirePending
                | CudaLeaseState::Failed
                | CudaLeaseState::StaticReady => {
                    return Err(CudaBackendError::InvalidTransition {
                        block: lease.block_index,
                        from: lease.state,
                        operation: "advance_token_preserving_device",
                    });
                }
            }
        }
        self.token_ordinal = Some(token_ordinal);
        self.counters.tokens_started = self.counters.tokens_started.saturating_add(1);
        Ok(())
    }

    pub fn schedule_source_window(&mut self) -> Result<Vec<usize>, CudaBackendError> {
        self.schedule_source_window_limited(self.policy.max_source_blocks)
    }

    /// Admit at most `limit` cold rolling blocks while still enforcing the
    /// table's total source-byte and source-block policy.
    pub fn schedule_source_window_limited(
        &mut self,
        limit: usize,
    ) -> Result<Vec<usize>, CudaBackendError> {
        let mut scheduled = Vec::new();
        let cold_blocks = self
            .leases
            .values()
            .filter(|lease| {
                lease.tier == CudaLeaseTier::Rolling && lease.state == CudaLeaseState::Cold
            })
            .map(|lease| lease.block_index)
            .collect::<Vec<_>>();
        for block in cold_blocks.into_iter().take(limit) {
            if !self.schedule_source_block(block)? {
                break;
            }
            scheduled.push(block);
        }
        Ok(scheduled)
    }

    /// Admit one exact rolling block into the bounded source window.
    /// A source credit remains occupied through device retirement and is
    /// released only by `complete_source`.
    pub fn schedule_source_block(&mut self, block: usize) -> Result<bool, CudaBackendError> {
        let lease = self
            .leases
            .get(&block)
            .ok_or(CudaBackendError::UnknownBlock(block))?;
        if lease.tier == CudaLeaseTier::StaticHot {
            return Err(CudaBackendError::StaticLeaseMutation(block));
        }
        if lease.state != CudaLeaseState::Cold {
            return Ok(false);
        }

        let mut active_blocks = 0usize;
        let mut active_bytes = 0u64;
        for active in self.leases.values() {
            if active.tier == CudaLeaseTier::Rolling
                && matches!(
                    active.state,
                    CudaLeaseState::SourceQueued
                        | CudaLeaseState::SourceReady
                        | CudaLeaseState::DeviceQueued
                        | CudaLeaseState::DeviceReady
                        | CudaLeaseState::InUse
                        | CudaLeaseState::RetirePending
                        | CudaLeaseState::Retired
                )
            {
                active_blocks = active_blocks.saturating_add(1);
                active_bytes = active_bytes
                    .checked_add(active.source_bytes)
                    .ok_or(CudaBackendError::NumericOverflow("active_source_bytes"))?;
            }
        }
        if active_blocks >= self.policy.max_source_blocks {
            return Ok(false);
        }
        let next_bytes = active_bytes
            .checked_add(lease.source_bytes)
            .ok_or(CudaBackendError::NumericOverflow("source_window_bytes"))?;
        if next_bytes > self.policy.max_source_bytes {
            return Ok(false);
        }

        let lease = self.rolling_lease_mut(block, "schedule_source_block")?;
        lease.state = CudaLeaseState::SourceQueued;
        self.counters.source_queued = self.counters.source_queued.saturating_add(1);
        Ok(true)
    }

    pub fn mark_source_ready(
        &mut self,
        block: usize,
        observed_bytes: u64,
    ) -> Result<(), CudaBackendError> {
        let lease = self.rolling_lease_mut(block, "mark_source_ready")?;
        if lease.state != CudaLeaseState::SourceQueued {
            return Err(CudaBackendError::InvalidTransition {
                block,
                from: lease.state,
                operation: "mark_source_ready",
            });
        }
        if observed_bytes != lease.source_bytes {
            return Err(CudaBackendError::SourceSizeMismatch {
                block,
                expected: lease.source_bytes,
                actual: observed_bytes,
            });
        }
        lease.state = CudaLeaseState::SourceReady;
        self.counters.source_ready = self.counters.source_ready.saturating_add(1);
        Ok(())
    }

    pub fn begin_device_upload(&mut self, block: usize) -> Result<(), CudaBackendError> {
        let active_device_blocks = self
            .leases
            .values()
            .filter(|lease| {
                lease.tier == CudaLeaseTier::Rolling
                    && matches!(
                        lease.state,
                        CudaLeaseState::DeviceQueued
                            | CudaLeaseState::DeviceReady
                            | CudaLeaseState::InUse
                            | CudaLeaseState::RetirePending
                    )
            })
            .count();
        if active_device_blocks >= self.policy.max_device_blocks {
            return Err(CudaBackendError::DeviceWindowFull);
        }
        let capacity = self.streaming_workspace_bytes;
        let lease = self.rolling_lease_mut(block, "begin_device_upload")?;
        if lease.state != CudaLeaseState::SourceReady {
            return Err(CudaBackendError::InvalidTransition {
                block,
                from: lease.state,
                operation: "begin_device_upload",
            });
        }
        if lease.resident_bytes > capacity {
            return Err(CudaBackendError::RollingWorkspaceExceeded {
                block,
                requested: lease.resident_bytes,
                capacity,
            });
        }
        lease.state = CudaLeaseState::DeviceQueued;
        self.counters.device_queued = self.counters.device_queued.saturating_add(1);
        Ok(())
    }

    pub fn mark_device_ready(
        &mut self,
        block: usize,
        ready_event: u64,
    ) -> Result<(), CudaBackendError> {
        let lease = self.rolling_lease_mut(block, "mark_device_ready")?;
        if lease.state != CudaLeaseState::DeviceQueued {
            return Err(CudaBackendError::InvalidTransition {
                block,
                from: lease.state,
                operation: "mark_device_ready",
            });
        }
        lease.state = CudaLeaseState::DeviceReady;
        lease.ready_event = Some(ready_event);
        self.counters.device_ready = self.counters.device_ready.saturating_add(1);
        Ok(())
    }

    pub fn acquire_for_compute(&mut self, block: usize) -> Result<CudaLeaseTier, CudaBackendError> {
        let lease = self
            .leases
            .get_mut(&block)
            .ok_or(CudaBackendError::UnknownBlock(block))?;
        match lease.tier {
            CudaLeaseTier::StaticHot if lease.state == CudaLeaseState::StaticReady => {
                self.counters.static_acquires = self.counters.static_acquires.saturating_add(1);
                Ok(CudaLeaseTier::StaticHot)
            }
            CudaLeaseTier::StaticHot => Err(CudaBackendError::StaticLeaseMutation(block)),
            CudaLeaseTier::Rolling if lease.state == CudaLeaseState::DeviceReady => {
                lease.state = CudaLeaseState::InUse;
                self.counters.rolling_acquires = self.counters.rolling_acquires.saturating_add(1);
                Ok(CudaLeaseTier::Rolling)
            }
            CudaLeaseTier::Rolling => Err(CudaBackendError::InvalidTransition {
                block,
                from: lease.state,
                operation: "acquire_for_compute",
            }),
        }
    }

    pub fn release_after_compute(
        &mut self,
        block: usize,
        retire_event: u64,
    ) -> Result<(), CudaBackendError> {
        let lease = self
            .leases
            .get_mut(&block)
            .ok_or(CudaBackendError::UnknownBlock(block))?;
        if lease.tier == CudaLeaseTier::StaticHot {
            if lease.state != CudaLeaseState::StaticReady {
                return Err(CudaBackendError::StaticLeaseMutation(block));
            }
            return Ok(());
        }
        if lease.state != CudaLeaseState::InUse {
            return Err(CudaBackendError::InvalidTransition {
                block,
                from: lease.state,
                operation: "release_after_compute",
            });
        }
        lease.state = CudaLeaseState::RetirePending;
        lease.retire_event = Some(retire_event);
        self.counters.retire_pending = self.counters.retire_pending.saturating_add(1);
        Ok(())
    }

    pub fn complete_event(&mut self, event: u64) -> Result<usize, CudaBackendError> {
        let mut retired = 0usize;
        for lease in self.leases.values_mut() {
            if lease.tier == CudaLeaseTier::Rolling
                && lease.state == CudaLeaseState::RetirePending
                && lease.retire_event == Some(event)
            {
                lease.state = CudaLeaseState::Retired;
                retired = retired.saturating_add(1);
            }
        }
        self.counters.retired = self.counters.retired.saturating_add(retired as u64);
        Ok(retired)
    }

    /// Release the source credit for a fully retired streaming block.
    /// Request-resident device blocks must remain Retired and are advanced via
    /// `advance_token_preserving_device` instead of completing their source.
    pub fn complete_source(&mut self, block: usize) -> Result<(), CudaBackendError> {
        let lease = self.rolling_lease_mut(block, "complete_source")?;
        if lease.state != CudaLeaseState::Retired {
            return Err(CudaBackendError::InvalidTransition {
                block,
                from: lease.state,
                operation: "complete_source",
            });
        }
        lease.state = CudaLeaseState::SourceConsumed;
        lease.ready_event = None;
        lease.retire_event = None;
        lease.failure = None;
        self.counters.source_consumed = self.counters.source_consumed.saturating_add(1);
        Ok(())
    }

    pub fn mark_failed(
        &mut self,
        block: usize,
        message: impl Into<String>,
    ) -> Result<(), CudaBackendError> {
        let message = message.into();
        if message.trim().is_empty() {
            return Err(CudaBackendError::FailureMessageEmpty);
        }
        let lease = self.rolling_lease_mut(block, "mark_failed")?;
        lease.state = CudaLeaseState::Failed;
        lease.failure = Some(message);
        self.counters.failures = self.counters.failures.saturating_add(1);
        Ok(())
    }

    pub fn first_streamed_block(&self) -> Option<usize> {
        self.leases
            .values()
            .find(|lease| lease.tier == CudaLeaseTier::Rolling)
            .map(|lease| lease.block_index)
    }

    pub fn terminal_block(&self) -> usize {
        self.leases.keys().next_back().copied().unwrap_or(0)
    }

    pub fn policy(&self) -> CudaRollingPolicy {
        self.policy
    }

    pub fn snapshot(&self) -> CudaLeaseSnapshot {
        CudaLeaseSnapshot {
            schema_version: "lokai.cuda_rolling_lease_table.v1".to_string(),
            model_scope: self.model_scope.clone(),
            token_ordinal: self.token_ordinal,
            streaming_workspace_bytes: self.streaming_workspace_bytes,
            policy: self.policy,
            leases: self.leases.values().cloned().collect(),
            counters: self.counters.clone(),
        }
    }

    fn rolling_lease_mut(
        &mut self,
        block: usize,
        _operation: &'static str,
    ) -> Result<&mut CudaBlockLease, CudaBackendError> {
        let lease = self
            .leases
            .get_mut(&block)
            .ok_or(CudaBackendError::UnknownBlock(block))?;
        if lease.tier == CudaLeaseTier::StaticHot {
            return Err(CudaBackendError::StaticLeaseMutation(block));
        }
        Ok(lease)
    }

    fn validate_next_token(&self, token_ordinal: u64) -> Result<(), CudaBackendError> {
        if let Some(prior) = self.token_ordinal {
            if token_ordinal <= prior {
                return Err(CudaBackendError::TokenOrdinalNotIncreasing {
                    prior,
                    next: token_ordinal,
                });
            }
        }
        Ok(())
    }
}

/// Physical lifecycle for one slot in a bounded asynchronous upload window.
/// Bytes remain charged through `RetirePending` because the consumer may still
/// be reading the slot on its compute stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaUploadSlotState {
    Empty,
    Uploading,
    Ready,
    InUse,
    RetirePending,
    Retired,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaUploadSlot {
    pub slot_index: usize,
    pub state: CudaUploadSlotState,
    pub block_index: Option<usize>,
    pub bytes: u64,
    pub ready_event: Option<u64>,
    pub retire_event: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaUploadWindowCounters {
    pub uploads_started: u64,
    pub uploads_ready: u64,
    pub compute_acquires: u64,
    pub retirements_started: u64,
    pub retirements_completed: u64,
    pub slot_reuses: u64,
    pub capacity_rejections: u64,
    pub peak_active_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaUploadWindowSnapshot {
    pub schema_version: String,
    pub capacity_bytes: u64,
    pub active_bytes: u64,
    pub slots: Vec<CudaUploadSlot>,
    pub counters: CudaUploadWindowCounters,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaUploadWindowError {
    ZeroSlotCount,
    ZeroCapacity,
    UnknownSlot(usize),
    ZeroUploadBytes,
    ZeroEventIdentity,
    DuplicateEventIdentity(u64),
    BlockIdentityMismatch {
        slot: usize,
        expected: Option<usize>,
        actual: usize,
    },
    InvalidTransition {
        slot: usize,
        from: CudaUploadSlotState,
        operation: &'static str,
    },
    AggregateCapacityExceeded {
        active: u64,
        requested: u64,
        capacity: u64,
    },
    NumericOverflow(&'static str),
    ActiveByteAccountingUnderflow {
        active: u64,
        retiring: u64,
    },
}

impl fmt::Display for CudaUploadWindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaUploadWindowError {}

/// Exact aggregate-byte authority for a small set of reusable asynchronous
/// device upload slots. This type tracks CUDA event identities but deliberately
/// does not own CUDA handles; the engine backend remains responsible for
/// recording, waiting on, and querying the corresponding physical events.
pub struct CudaBoundedUploadWindow {
    capacity_bytes: u64,
    active_bytes: u64,
    slots: Vec<CudaUploadSlot>,
    counters: CudaUploadWindowCounters,
}

impl CudaBoundedUploadWindow {
    pub fn new(slot_count: usize, capacity_bytes: u64) -> Result<Self, CudaUploadWindowError> {
        if slot_count == 0 {
            return Err(CudaUploadWindowError::ZeroSlotCount);
        }
        if capacity_bytes == 0 {
            return Err(CudaUploadWindowError::ZeroCapacity);
        }
        Ok(Self {
            capacity_bytes,
            active_bytes: 0,
            slots: (0..slot_count)
                .map(|slot_index| CudaUploadSlot {
                    slot_index,
                    state: CudaUploadSlotState::Empty,
                    block_index: None,
                    bytes: 0,
                    ready_event: None,
                    retire_event: None,
                })
                .collect(),
            counters: CudaUploadWindowCounters::default(),
        })
    }

    pub fn begin_upload(
        &mut self,
        slot_index: usize,
        block_index: usize,
        bytes: u64,
    ) -> Result<(), CudaUploadWindowError> {
        if bytes == 0 {
            return Err(CudaUploadWindowError::ZeroUploadBytes);
        }
        let state = self.slot(slot_index)?.state;
        if !matches!(
            state,
            CudaUploadSlotState::Empty | CudaUploadSlotState::Retired
        ) {
            return Err(CudaUploadWindowError::InvalidTransition {
                slot: slot_index,
                from: state,
                operation: "begin_upload",
            });
        }
        let next_active = self
            .active_bytes
            .checked_add(bytes)
            .ok_or(CudaUploadWindowError::NumericOverflow("active_bytes"))?;
        if next_active > self.capacity_bytes {
            self.counters.capacity_rejections = self.counters.capacity_rejections.saturating_add(1);
            return Err(CudaUploadWindowError::AggregateCapacityExceeded {
                active: self.active_bytes,
                requested: bytes,
                capacity: self.capacity_bytes,
            });
        }

        let reused = state == CudaUploadSlotState::Retired;
        let slot = self.slot_mut(slot_index)?;
        slot.state = CudaUploadSlotState::Uploading;
        slot.block_index = Some(block_index);
        slot.bytes = bytes;
        slot.ready_event = None;
        slot.retire_event = None;
        self.active_bytes = next_active;
        self.counters.uploads_started = self.counters.uploads_started.saturating_add(1);
        if reused {
            self.counters.slot_reuses = self.counters.slot_reuses.saturating_add(1);
        }
        self.counters.peak_active_bytes = self.counters.peak_active_bytes.max(self.active_bytes);
        Ok(())
    }

    pub fn mark_ready(
        &mut self,
        slot_index: usize,
        block_index: usize,
        ready_event: u64,
    ) -> Result<(), CudaUploadWindowError> {
        self.validate_event_identity(ready_event)?;
        self.validate_slot_block_state(
            slot_index,
            block_index,
            CudaUploadSlotState::Uploading,
            "mark_ready",
        )?;
        let slot = self.slot_mut(slot_index)?;
        slot.state = CudaUploadSlotState::Ready;
        slot.ready_event = Some(ready_event);
        self.counters.uploads_ready = self.counters.uploads_ready.saturating_add(1);
        Ok(())
    }

    /// Acquire a ready slot and return the exact upload-ready event on which
    /// the consumer stream must wait before reading the slot.
    pub fn acquire_for_compute(
        &mut self,
        slot_index: usize,
        block_index: usize,
    ) -> Result<u64, CudaUploadWindowError> {
        self.validate_slot_block_state(
            slot_index,
            block_index,
            CudaUploadSlotState::Ready,
            "acquire_for_compute",
        )?;
        let slot = self.slot_mut(slot_index)?;
        let ready_event = slot
            .ready_event
            .ok_or(CudaUploadWindowError::ZeroEventIdentity)?;
        slot.state = CudaUploadSlotState::InUse;
        self.counters.compute_acquires = self.counters.compute_acquires.saturating_add(1);
        Ok(ready_event)
    }

    pub fn release_after_compute(
        &mut self,
        slot_index: usize,
        block_index: usize,
        retire_event: u64,
    ) -> Result<(), CudaUploadWindowError> {
        self.validate_event_identity(retire_event)?;
        self.validate_slot_block_state(
            slot_index,
            block_index,
            CudaUploadSlotState::InUse,
            "release_after_compute",
        )?;
        let slot = self.slot_mut(slot_index)?;
        slot.state = CudaUploadSlotState::RetirePending;
        slot.retire_event = Some(retire_event);
        self.counters.retirements_started = self.counters.retirements_started.saturating_add(1);
        Ok(())
    }

    /// Complete only the slot carrying the exact retire-event identity. An
    /// unknown event is harmless and returns zero, matching the rolling lease
    /// table's completion behavior.
    pub fn complete_event(&mut self, retire_event: u64) -> Result<usize, CudaUploadWindowError> {
        if retire_event == 0 {
            return Err(CudaUploadWindowError::ZeroEventIdentity);
        }
        let Some(slot_index) = self.slots.iter().position(|slot| {
            slot.state == CudaUploadSlotState::RetirePending
                && slot.retire_event == Some(retire_event)
        }) else {
            return Ok(0);
        };
        let bytes = self.slots[slot_index].bytes;
        let next_active = self.active_bytes.checked_sub(bytes).ok_or(
            CudaUploadWindowError::ActiveByteAccountingUnderflow {
                active: self.active_bytes,
                retiring: bytes,
            },
        )?;
        self.slots[slot_index].state = CudaUploadSlotState::Retired;
        self.active_bytes = next_active;
        self.counters.retirements_completed = self.counters.retirements_completed.saturating_add(1);
        Ok(1)
    }

    pub fn snapshot(&self) -> CudaUploadWindowSnapshot {
        CudaUploadWindowSnapshot {
            schema_version: "lokai.cuda_bounded_upload_window.v1".to_string(),
            capacity_bytes: self.capacity_bytes,
            active_bytes: self.active_bytes,
            slots: self.slots.clone(),
            counters: self.counters.clone(),
        }
    }

    fn slot(&self, slot_index: usize) -> Result<&CudaUploadSlot, CudaUploadWindowError> {
        self.slots
            .get(slot_index)
            .ok_or(CudaUploadWindowError::UnknownSlot(slot_index))
    }

    fn slot_mut(
        &mut self,
        slot_index: usize,
    ) -> Result<&mut CudaUploadSlot, CudaUploadWindowError> {
        self.slots
            .get_mut(slot_index)
            .ok_or(CudaUploadWindowError::UnknownSlot(slot_index))
    }

    fn validate_slot_block_state(
        &self,
        slot_index: usize,
        block_index: usize,
        expected_state: CudaUploadSlotState,
        operation: &'static str,
    ) -> Result<(), CudaUploadWindowError> {
        let slot = self.slot(slot_index)?;
        if slot.block_index != Some(block_index) {
            return Err(CudaUploadWindowError::BlockIdentityMismatch {
                slot: slot_index,
                expected: slot.block_index,
                actual: block_index,
            });
        }
        if slot.state != expected_state {
            return Err(CudaUploadWindowError::InvalidTransition {
                slot: slot_index,
                from: slot.state,
                operation,
            });
        }
        Ok(())
    }

    fn validate_event_identity(&self, event: u64) -> Result<(), CudaUploadWindowError> {
        if event == 0 {
            return Err(CudaUploadWindowError::ZeroEventIdentity);
        }
        if self.slots.iter().any(|slot| {
            !matches!(
                slot.state,
                CudaUploadSlotState::Empty | CudaUploadSlotState::Retired
            ) && (slot.ready_event == Some(event) || slot.retire_event == Some(event))
        }) {
            return Err(CudaUploadWindowError::DuplicateEventIdentity(event));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaQ4Q6Quantization {
    Q4K,
    Q6K,
}

impl CudaQ4Q6Quantization {
    pub fn from_mlf_qtype(qtype: &str) -> Option<Self> {
        match qtype {
            "Q4_K" => Some(Self::Q4K),
            "Q6_K" => Some(Self::Q6K),
            _ => None,
        }
    }

    pub const fn mlf_qtype(self) -> &'static str {
        match self {
            Self::Q4K => "Q4_K",
            Self::Q6K => "Q6_K",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaQ4Q6ProjectionKernel {
    Q4Direct,
    Q4DirectTileRows,
    Q4DirectBatchTile4,
    Q4DirectBatchTile8,
    Q4DirectBatchWarpTile4,
    Q4DirectBatchWarpTile8,
    Q4DirectGateUpSiluWarpRow,
    Q4DirectGateUpSiluQ8WarpRow,
    Q4DirectGateUpSiluQ8Rows2Shared,
    Q4DirectGateUpSiluBatchWarpTile4PackedFactors,
    Q4DirectGateUpSiluQ8BatchWarpTile4,
    Q4DirectGateUpSiluQ8BatchWarpTile8,
    Q4DirectGateUpSiluQ8VectorHeaderTile4,
    Q4DirectQ8BatchWarpTile4,
    Q4DirectQ8BatchWarpTile8,
    Q4DirectQ8VectorHeaderTile4,
    Q4DirectQ8VectorHeaderTile4Residual,
    Q4DirectGroupedWarpRowFixed4,
    Q4DirectQ8GroupedFlatWarpRowFixed4,
    Q4DirectQ8GroupedVectorHeaderTile4,
    Q4DirectQ8GroupedMmvq4x128,
    Q4DirectMultiWarpRow,
    Q4DirectQ8Mmvq4x128Row,
    Q4DirectQ8WarpRow,
    Q4DirectQ8WarpRowResidual,
    Q4DirectWarpRow,
    Q6Direct,
    Q6DirectTileRows,
}

impl CudaQ4Q6ProjectionKernel {
    pub const REQUIRED: [Self; 6] = [
        Self::Q4Direct,
        Self::Q4DirectTileRows,
        Self::Q4DirectBatchTile4,
        Self::Q4DirectBatchTile8,
        Self::Q6Direct,
        Self::Q6DirectTileRows,
    ];

    pub const ALL: [Self; 28] = [
        Self::Q4Direct,
        Self::Q4DirectTileRows,
        Self::Q4DirectBatchTile4,
        Self::Q4DirectBatchTile8,
        Self::Q4DirectBatchWarpTile4,
        Self::Q4DirectBatchWarpTile8,
        Self::Q4DirectGateUpSiluWarpRow,
        Self::Q4DirectGateUpSiluQ8WarpRow,
        Self::Q4DirectGateUpSiluQ8Rows2Shared,
        Self::Q4DirectGateUpSiluBatchWarpTile4PackedFactors,
        Self::Q4DirectGateUpSiluQ8BatchWarpTile4,
        Self::Q4DirectGateUpSiluQ8BatchWarpTile8,
        Self::Q4DirectGateUpSiluQ8VectorHeaderTile4,
        Self::Q4DirectQ8BatchWarpTile4,
        Self::Q4DirectQ8BatchWarpTile8,
        Self::Q4DirectQ8VectorHeaderTile4,
        Self::Q4DirectQ8VectorHeaderTile4Residual,
        Self::Q4DirectGroupedWarpRowFixed4,
        Self::Q4DirectQ8GroupedFlatWarpRowFixed4,
        Self::Q4DirectQ8GroupedVectorHeaderTile4,
        Self::Q4DirectQ8GroupedMmvq4x128,
        Self::Q4DirectMultiWarpRow,
        Self::Q4DirectQ8Mmvq4x128Row,
        Self::Q4DirectQ8WarpRow,
        Self::Q4DirectQ8WarpRowResidual,
        Self::Q4DirectWarpRow,
        Self::Q6Direct,
        Self::Q6DirectTileRows,
    ];

    const fn required_slot(self) -> Option<usize> {
        match self {
            Self::Q4Direct => Some(0),
            Self::Q4DirectTileRows => Some(1),
            Self::Q4DirectBatchTile4 => Some(2),
            Self::Q4DirectBatchTile8 => Some(3),
            Self::Q4DirectBatchWarpTile4 => None,
            Self::Q4DirectBatchWarpTile8 => None,
            Self::Q4DirectGateUpSiluWarpRow => None,
            Self::Q4DirectGateUpSiluQ8WarpRow => None,
            Self::Q4DirectGateUpSiluQ8Rows2Shared => None,
            Self::Q4DirectGateUpSiluBatchWarpTile4PackedFactors => None,
            Self::Q4DirectGateUpSiluQ8BatchWarpTile4 => None,
            Self::Q4DirectGateUpSiluQ8BatchWarpTile8 => None,
            Self::Q4DirectGateUpSiluQ8VectorHeaderTile4 => None,
            Self::Q4DirectQ8BatchWarpTile4 => None,
            Self::Q4DirectQ8BatchWarpTile8 => None,
            Self::Q4DirectQ8VectorHeaderTile4 => None,
            Self::Q4DirectQ8VectorHeaderTile4Residual => None,
            Self::Q4DirectGroupedWarpRowFixed4 => None,
            Self::Q4DirectQ8GroupedFlatWarpRowFixed4 => None,
            Self::Q4DirectQ8GroupedVectorHeaderTile4 => None,
            Self::Q4DirectQ8GroupedMmvq4x128 => None,
            Self::Q4DirectMultiWarpRow => None,
            Self::Q4DirectQ8Mmvq4x128Row => None,
            Self::Q4DirectQ8WarpRow => None,
            Self::Q4DirectQ8WarpRowResidual => None,
            Self::Q4DirectWarpRow => None,
            Self::Q6Direct => Some(4),
            Self::Q6DirectTileRows => Some(5),
        }
    }

    pub const fn receipt_family(self) -> &'static str {
        match self {
            Self::Q4Direct => "q4_direct",
            Self::Q4DirectTileRows => "q4_direct_tile_rows",
            Self::Q4DirectBatchTile4 => "q4_direct_batch_tile",
            Self::Q4DirectBatchTile8 => "q4_direct_batch_tile8",
            Self::Q4DirectBatchWarpTile4 => "q4_direct_batch_warp_tile4",
            Self::Q4DirectBatchWarpTile8 => "q4_direct_batch_warp_tile8",
            Self::Q4DirectGateUpSiluWarpRow => "q4_direct_gate_up_silu_warp_row",
            Self::Q4DirectGateUpSiluQ8WarpRow => "q4_direct_gate_up_silu_q8_activation_warp_row",
            Self::Q4DirectGateUpSiluQ8Rows2Shared => "q4_direct_gate_up_silu_q8_rows2_shared",
            Self::Q4DirectGateUpSiluBatchWarpTile4PackedFactors => {
                "q4_direct_gate_up_silu_batch_warp_tile4_packed_factors"
            }
            Self::Q4DirectGateUpSiluQ8BatchWarpTile4 => {
                "q4_direct_gate_up_silu_q8_batch_warp_tile4"
            }
            Self::Q4DirectGateUpSiluQ8BatchWarpTile8 => {
                "q4_direct_gate_up_silu_q8_batch_warp_tile8"
            }
            Self::Q4DirectGateUpSiluQ8VectorHeaderTile4 => {
                "q4_direct_gate_up_silu_q8_vector_header_tile4"
            }
            Self::Q4DirectQ8BatchWarpTile4 => "q4_direct_q8_batch_warp_tile4",
            Self::Q4DirectQ8BatchWarpTile8 => "q4_direct_q8_batch_warp_tile8",
            Self::Q4DirectQ8VectorHeaderTile4 => "q4_direct_q8_vector_header_tile4",
            Self::Q4DirectQ8VectorHeaderTile4Residual => {
                "q4_direct_q8_vector_header_tile4_residual"
            }
            Self::Q4DirectGroupedWarpRowFixed4 => "q4_direct_grouped_flat_warp_row_fixed4",
            Self::Q4DirectQ8GroupedFlatWarpRowFixed4 => "q4_direct_q8_grouped_flat_warp_row_fixed4",
            Self::Q4DirectQ8GroupedVectorHeaderTile4 => "q4_direct_q8_grouped_vector_header_tile4",
            Self::Q4DirectQ8GroupedMmvq4x128 => "q4_direct_q8_grouped_mmvq4x128",
            Self::Q4DirectMultiWarpRow => "q4_direct_multi_warp_row",
            Self::Q4DirectQ8Mmvq4x128Row => "q4_direct_q8_mmvq4x128_row",
            Self::Q4DirectQ8WarpRow => "q4_direct_q8_activation_warp_row",
            Self::Q4DirectQ8WarpRowResidual => "q4_direct_q8_activation_warp_row_residual",
            Self::Q4DirectWarpRow => "q4_direct_warp_row",
            Self::Q6Direct => "q6_direct",
            Self::Q6DirectTileRows => "q6_direct_tile_rows",
        }
    }

    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Q4Direct => "lokai_mlf_q4_k_flat_linear_direct_f32",
            Self::Q4DirectTileRows => "lokai_mlf_q4_k_flat_linear_direct_tile_rows_f32",
            Self::Q4DirectBatchTile4 => "lokai_mlf_q4_k_flat_linear_direct_batch_tile_f32",
            Self::Q4DirectBatchTile8 => "lokai_mlf_q4_k_flat_linear_direct_batch_tile8_f32",
            Self::Q4DirectBatchWarpTile4 => {
                "lokai_mlf_q4_k_flat_linear_direct_batch_warp_tile4_f32"
            }
            Self::Q4DirectBatchWarpTile8 => {
                "lokai_mlf_q4_k_flat_linear_direct_batch_warp_tile8_f32"
            }
            Self::Q4DirectGateUpSiluWarpRow => "lokai_mlf_q4_k_gate_up_silu_direct_warp_row_f32",
            Self::Q4DirectGateUpSiluQ8WarpRow => {
                "lokai_mlf_q4_k_gate_up_silu_q8_1_dp4a_warp_row_f32"
            }
            Self::Q4DirectGateUpSiluQ8Rows2Shared => {
                "lokai_mlf_q4_k_gate_up_silu_q8_1_rows2_shared_f32"
            }
            Self::Q4DirectGateUpSiluBatchWarpTile4PackedFactors => {
                "lokai_probe_q4_k_gate_up_silu_batch_warp_tile4_packed_factors_f32"
            }
            Self::Q4DirectGateUpSiluQ8BatchWarpTile4 => {
                "lokai_probe_q4_k_gate_up_silu_q8_tile4_f32"
            }
            Self::Q4DirectGateUpSiluQ8BatchWarpTile8 => {
                "lokai_probe_q4_k_gate_up_silu_q8_tile8_f32"
            }
            Self::Q4DirectGateUpSiluQ8VectorHeaderTile4 => {
                "lokai_probe_q4_k_gate_up_silu_q8_vector_header_tile4_f32"
            }
            Self::Q4DirectQ8BatchWarpTile4 => "lokai_probe_q4_k_q8_tile4_f32",
            Self::Q4DirectQ8BatchWarpTile8 => "lokai_probe_q4_k_q8_tile8_f32",
            Self::Q4DirectQ8VectorHeaderTile4 => "lokai_probe_q4_k_q8_vector_header_tile4_f32",
            Self::Q4DirectQ8VectorHeaderTile4Residual => {
                "lokai_probe_q4_k_q8_vector_header_tile4_residual_f32"
            }
            Self::Q4DirectGroupedWarpRowFixed4 => {
                "lokai_mlf_q4_k_flat_linear_direct_grouped_flat_warp_row_fixed4_f32"
            }
            Self::Q4DirectQ8GroupedFlatWarpRowFixed4 => {
                "lokai_mlf_q4_k_q8_1_grouped_flat4_warp_row_f32"
            }
            Self::Q4DirectQ8GroupedVectorHeaderTile4 => {
                "lokai_probe_q4_k_q8_grouped_vector_header_tile4_f32"
            }
            Self::Q4DirectQ8GroupedMmvq4x128 => "lokai_probe_q4_k_q8_grouped_mmvq4x128_f32",
            Self::Q4DirectMultiWarpRow => "lokai_mlf_q4_k_flat_linear_direct_multi_warp_row_f32",
            Self::Q4DirectQ8Mmvq4x128Row => "lokai_probe_q4_k_q8_mmvq4x128_row_f32",
            Self::Q4DirectQ8WarpRow => "lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_f32",
            Self::Q4DirectQ8WarpRowResidual => {
                "lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32"
            }
            Self::Q4DirectWarpRow => "lokai_mlf_q4_k_flat_linear_direct_warp_row_f32",
            Self::Q6Direct => "lokai_mlf_q6_k_flat_row_linear_direct_f32",
            Self::Q6DirectTileRows => "lokai_mlf_q6_k_flat_row_linear_direct_tile_rows_f32",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQ4Q6ProjectionFunctionTable {
    module_handle: usize,
    module_source: CudaQ4Q6ProjectionModuleSource,
    source_sha256: [u8; 32],
    source_bytes: u64,
    function_handles: [usize; 6],
    q4_gate_up_silu_warp_row_function_handle: Option<usize>,
    q4_gate_up_silu_q8_warp_row_function_handle: Option<usize>,
    q4_gate_up_silu_q8_rows2_shared_function_handle: Option<usize>,
    q4_tiled_gate_up_function_handle: Option<usize>,
    q4_q8_tile4_function_handles: Option<[usize; 2]>,
    q4_q8_tile8_function_handles: Option<[usize; 2]>,
    q4_q8_vector_tile4_function_handles: Option<[usize; 2]>,
    q4_q8_vector_tile4_residual_function_handle: Option<usize>,
    q4_grouped_warp_row_fixed4_function_handle: Option<usize>,
    q4_q8_grouped_flat_warp_row_fixed4_function_handle: Option<usize>,
    q4_q8_grouped_vector_header_tile4_function_handle: Option<usize>,
    q4_q8_grouped_mmvq4x128_function_handle: Option<usize>,
    q4_multi_warp_row_function_handle: Option<usize>,
    q4_q8_mmvq4x128_row_function_handle: Option<usize>,
    q4_q8_warp_row_function_handle: Option<usize>,
    q4_q8_warp_row_residual_function_handle: Option<usize>,
    q8_activation_quantize_function_handle: Option<usize>,
    q4_warp_row_function_handle: Option<usize>,
    q4_batch_warp_tile4_function_handle: Option<usize>,
    q4_batch_warp_tile8_function_handle: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudaQ4Q6ProjectionModuleSource {
    LegacySharedModule,
    BackendBundledNvrtc,
    BackendExternalNvrtc,
    BackendSourcePackNvrtc,
}

impl CudaQ4Q6ProjectionModuleSource {
    pub const fn receipt_value(self) -> &'static str {
        match self {
            Self::LegacySharedModule => "legacy_shared_module",
            Self::BackendBundledNvrtc => "backend_bundled_nvrtc",
            Self::BackendExternalNvrtc => "backend_external_nvrtc",
            Self::BackendSourcePackNvrtc => "backend_source_pack_nvrtc",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaQ4Q6ProjectionFunctionTableError {
    EmptyModuleHandle,
    EmptyFunctionHandle(CudaQ4Q6ProjectionKernel),
    MissingExternalSourceAttestation,
}

impl fmt::Display for CudaQ4Q6ProjectionFunctionTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaQ4Q6ProjectionFunctionTableError {}

impl CudaQ4Q6ProjectionFunctionTable {
    pub fn new(
        module_handle: usize,
        module_source: CudaQ4Q6ProjectionModuleSource,
        function_handles: [usize; 6],
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        Self::new_inner(module_handle, module_source, [0; 32], 0, function_handles)
    }

    pub fn new_attested_external(
        module_handle: usize,
        source_sha256: [u8; 32],
        source_bytes: u64,
        function_handles: [usize; 6],
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        Self::new_inner(
            module_handle,
            CudaQ4Q6ProjectionModuleSource::BackendExternalNvrtc,
            source_sha256,
            source_bytes,
            function_handles,
        )
    }

    pub fn new_attested_bundled(
        module_handle: usize,
        source_sha256: [u8; 32],
        source_bytes: u64,
        function_handles: [usize; 6],
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        Self::new_inner(
            module_handle,
            CudaQ4Q6ProjectionModuleSource::BackendBundledNvrtc,
            source_sha256,
            source_bytes,
            function_handles,
        )
    }

    pub fn new_attested_source_pack(
        module_handle: usize,
        source_sha256: [u8; 32],
        source_bytes: u64,
        function_handles: [usize; 6],
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        Self::new_inner(
            module_handle,
            CudaQ4Q6ProjectionModuleSource::BackendSourcePackNvrtc,
            source_sha256,
            source_bytes,
            function_handles,
        )
    }

    fn new_inner(
        module_handle: usize,
        module_source: CudaQ4Q6ProjectionModuleSource,
        source_sha256: [u8; 32],
        source_bytes: u64,
        function_handles: [usize; 6],
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if module_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyModuleHandle);
        }
        if module_source != CudaQ4Q6ProjectionModuleSource::LegacySharedModule
            && (source_bytes == 0 || source_sha256 == [0; 32])
        {
            return Err(CudaQ4Q6ProjectionFunctionTableError::MissingExternalSourceAttestation);
        }
        for kernel in CudaQ4Q6ProjectionKernel::REQUIRED {
            let slot = kernel
                .required_slot()
                .expect("required Q4/Q6 projection kernel must have a function-table slot");
            if function_handles[slot] == 0 {
                return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                    kernel,
                ));
            }
        }
        Ok(Self {
            module_handle,
            module_source,
            source_sha256,
            source_bytes,
            function_handles,
            q4_gate_up_silu_warp_row_function_handle: None,
            q4_gate_up_silu_q8_warp_row_function_handle: None,
            q4_gate_up_silu_q8_rows2_shared_function_handle: None,
            q4_tiled_gate_up_function_handle: None,
            q4_q8_tile4_function_handles: None,
            q4_q8_tile8_function_handles: None,
            q4_q8_vector_tile4_function_handles: None,
            q4_q8_vector_tile4_residual_function_handle: None,
            q4_grouped_warp_row_fixed4_function_handle: None,
            q4_q8_grouped_flat_warp_row_fixed4_function_handle: None,
            q4_q8_grouped_vector_header_tile4_function_handle: None,
            q4_q8_grouped_mmvq4x128_function_handle: None,
            q4_multi_warp_row_function_handle: None,
            q4_q8_mmvq4x128_row_function_handle: None,
            q4_q8_warp_row_function_handle: None,
            q4_q8_warp_row_residual_function_handle: None,
            q8_activation_quantize_function_handle: None,
            q4_warp_row_function_handle: None,
            q4_batch_warp_tile4_function_handle: None,
            q4_batch_warp_tile8_function_handle: None,
        })
    }

    pub fn with_q4_q8_tile4_function_handles(
        mut self,
        direct: usize,
        fused: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        for (handle, kernel) in [
            (direct, CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4),
            (
                fused,
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4,
            ),
        ] {
            if handle == 0 {
                return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                    kernel,
                ));
            }
        }
        self.q4_q8_tile4_function_handles = Some([direct, fused]);
        Ok(self)
    }

    pub fn with_q4_q8_tile8_function_handles(
        mut self,
        direct: usize,
        fused: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        for (handle, kernel) in [
            (direct, CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8),
            (
                fused,
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8,
            ),
        ] {
            if handle == 0 {
                return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                    kernel,
                ));
            }
        }
        self.q4_q8_tile8_function_handles = Some([direct, fused]);
        Ok(self)
    }

    pub fn with_q4_q8_vector_tile4_function_handles(
        mut self,
        direct: usize,
        fused: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        for (handle, kernel) in [
            (
                direct,
                CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4,
            ),
            (
                fused,
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4,
            ),
        ] {
            if handle == 0 {
                return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                    kernel,
                ));
            }
        }
        self.q4_q8_vector_tile4_function_handles = Some([direct, fused]);
        Ok(self)
    }

    pub fn with_q4_q8_vector_tile4_residual_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual,
            ));
        }
        self.q4_q8_vector_tile4_residual_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_tiled_gate_up_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluBatchWarpTile4PackedFactors,
            ));
        }
        self.q4_tiled_gate_up_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_gate_up_silu_warp_row_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluWarpRow,
            ));
        }
        self.q4_gate_up_silu_warp_row_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_gate_up_silu_q8_warp_row_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow,
            ));
        }
        self.q4_gate_up_silu_q8_warp_row_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_gate_up_silu_q8_rows2_shared_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8Rows2Shared,
            ));
        }
        self.q4_gate_up_silu_q8_rows2_shared_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_grouped_warp_row_fixed4_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectGroupedWarpRowFixed4,
            ));
        }
        self.q4_grouped_warp_row_fixed4_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_q8_grouped_flat_warp_row_fixed4_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4,
            ));
        }
        self.q4_q8_grouped_flat_warp_row_fixed4_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_q8_grouped_vector_header_tile4_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4,
            ));
        }
        self.q4_q8_grouped_vector_header_tile4_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_q8_grouped_mmvq4x128_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedMmvq4x128,
            ));
        }
        self.q4_q8_grouped_mmvq4x128_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_warp_row_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectWarpRow,
            ));
        }
        self.q4_warp_row_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_multi_warp_row_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectMultiWarpRow,
            ));
        }
        self.q4_multi_warp_row_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_q8_mmvq4x128_row_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8Mmvq4x128Row,
            ));
        }
        self.q4_q8_mmvq4x128_row_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_q8_warp_row_function_handles(
        mut self,
        projection_function_handle: usize,
        quantize_function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if projection_function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow,
            ));
        }
        if quantize_function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow,
            ));
        }
        self.q4_q8_warp_row_function_handle = Some(projection_function_handle);
        self.q8_activation_quantize_function_handle = Some(quantize_function_handle);
        Ok(self)
    }

    pub fn with_q4_q8_warp_row_residual_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual,
            ));
        }
        self.q4_q8_warp_row_residual_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_batch_warp_tile8_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile8,
            ));
        }
        self.q4_batch_warp_tile8_function_handle = Some(function_handle);
        Ok(self)
    }

    pub fn with_q4_batch_warp_tile4_function_handle(
        mut self,
        function_handle: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionFunctionTableError> {
        if function_handle == 0 {
            return Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile4,
            ));
        }
        self.q4_batch_warp_tile4_function_handle = Some(function_handle);
        Ok(self)
    }

    pub const fn module_handle(self) -> usize {
        self.module_handle
    }

    pub const fn module_source(self) -> CudaQ4Q6ProjectionModuleSource {
        self.module_source
    }

    pub const fn source_sha256(self) -> [u8; 32] {
        self.source_sha256
    }

    pub const fn source_bytes(self) -> u64 {
        self.source_bytes
    }

    pub const fn function_handle(self, kernel: CudaQ4Q6ProjectionKernel) -> Option<usize> {
        match kernel.required_slot() {
            Some(slot) => Some(self.function_handles[slot]),
            None => match kernel {
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluWarpRow => {
                    self.q4_gate_up_silu_warp_row_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow => {
                    self.q4_gate_up_silu_q8_warp_row_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8Rows2Shared => {
                    self.q4_gate_up_silu_q8_rows2_shared_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluBatchWarpTile4PackedFactors => {
                    self.q4_tiled_gate_up_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile4 => {
                    match self.q4_q8_tile4_function_handles {
                        Some(h) => Some(h[1]),
                        None => None,
                    }
                }
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8BatchWarpTile8 => {
                    match self.q4_q8_tile8_function_handles {
                        Some(h) => Some(h[1]),
                        None => None,
                    }
                }
                CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8VectorHeaderTile4 => {
                    match self.q4_q8_vector_tile4_function_handles {
                        Some(h) => Some(h[1]),
                        None => None,
                    }
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4 => {
                    match self.q4_q8_tile4_function_handles {
                        Some(h) => Some(h[0]),
                        None => None,
                    }
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8 => {
                    match self.q4_q8_tile8_function_handles {
                        Some(h) => Some(h[0]),
                        None => None,
                    }
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4 => {
                    match self.q4_q8_vector_tile4_function_handles {
                        Some(h) => Some(h[0]),
                        None => None,
                    }
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8VectorHeaderTile4Residual => {
                    self.q4_q8_vector_tile4_residual_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectGroupedWarpRowFixed4 => {
                    self.q4_grouped_warp_row_fixed4_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4 => {
                    self.q4_q8_grouped_flat_warp_row_fixed4_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4 => {
                    self.q4_q8_grouped_vector_header_tile4_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedMmvq4x128 => {
                    self.q4_q8_grouped_mmvq4x128_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectMultiWarpRow => {
                    self.q4_multi_warp_row_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8Mmvq4x128Row => {
                    self.q4_q8_mmvq4x128_row_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow => self.q4_q8_warp_row_function_handle,
                CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual => {
                    self.q4_q8_warp_row_residual_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectWarpRow => self.q4_warp_row_function_handle,
                CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile4 => {
                    self.q4_batch_warp_tile4_function_handle
                }
                CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile8 => {
                    self.q4_batch_warp_tile8_function_handle
                }
                _ => None,
            },
        }
    }

    pub const fn q8_activation_quantize_function_handle(self) -> Option<usize> {
        self.q8_activation_quantize_function_handle
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4GateUpSiluRequest {
    pub batch_size: usize,
    pub rows: usize,
    pub cols: usize,
    pub threads: u32,
    pub q8_activation_dp4a: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4GateUpSiluPlan {
    pub schema_version: &'static str,
    pub kernel: CudaQ4Q6ProjectionKernel,
    pub batch_size: usize,
    pub rows: usize,
    pub cols: usize,
    pub threads: u32,
    pub rows_per_block: u32,
    pub grid_x: u32,
    pub grid_y: u32,
    pub launches_avoided: usize,
    pub activation_fused: bool,
    pub activation_quantization: &'static str,
    pub q4_multi_warp_row_used: bool,
    pub q4_multi_warps_per_row: u32,
}

impl CudaQ4GateUpSiluPlan {
    pub fn with_q4_q8_activation_multi_warp_rows(
        mut self,
        warps_per_row: u32,
    ) -> Result<Self, CudaQ4GateUpSiluPlanError> {
        let physical_warps = self.threads / 32;
        if self.batch_size != 1
            || self.kernel != CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow
            || !matches!(warps_per_row, 2 | 4 | 8)
            || physical_warps < warps_per_row
            || physical_warps % warps_per_row != 0
        {
            return Err(CudaQ4GateUpSiluPlanError::UnsupportedMultiWarpRows {
                threads: self.threads,
                warps_per_row,
            });
        }
        let rows_per_block = physical_warps / warps_per_row;
        self.rows_per_block = rows_per_block;
        self.grid_x = self.rows.div_ceil(rows_per_block as usize) as u32;
        self.grid_y = 1;
        self.q4_multi_warp_row_used = true;
        self.q4_multi_warps_per_row = warps_per_row;
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaQ4GateUpSiluPlanError {
    EmptyBatch,
    EmptyRows,
    EmptyColumns,
    UnsupportedColumns(usize),
    UnsupportedThreads(u32),
    UnsupportedMultiWarpRows { threads: u32, warps_per_row: u32 },
    GridOverflow,
}

impl fmt::Display for CudaQ4GateUpSiluPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaQ4GateUpSiluPlanError {}

pub fn plan_q4_gate_up_silu(
    request: CudaQ4GateUpSiluRequest,
) -> Result<CudaQ4GateUpSiluPlan, CudaQ4GateUpSiluPlanError> {
    if request.batch_size == 0 {
        return Err(CudaQ4GateUpSiluPlanError::EmptyBatch);
    }
    if request.rows == 0 {
        return Err(CudaQ4GateUpSiluPlanError::EmptyRows);
    }
    if request.cols == 0 {
        return Err(CudaQ4GateUpSiluPlanError::EmptyColumns);
    }
    if request.cols % 256 != 0 {
        return Err(CudaQ4GateUpSiluPlanError::UnsupportedColumns(request.cols));
    }
    if request.threads < 32 || request.threads > 1024 || request.threads % 32 != 0 {
        return Err(CudaQ4GateUpSiluPlanError::UnsupportedThreads(
            request.threads,
        ));
    }
    if request.batch_size > u32::MAX as usize || request.rows > u32::MAX as usize {
        return Err(CudaQ4GateUpSiluPlanError::GridOverflow);
    }
    let rows_per_block = request.threads / 32;
    let grid_x_u64 = (request.rows as u64 + rows_per_block as u64 - 1) / rows_per_block as u64;
    if grid_x_u64 > u32::MAX as u64 {
        return Err(CudaQ4GateUpSiluPlanError::GridOverflow);
    }
    Ok(CudaQ4GateUpSiluPlan {
        schema_version: "lokai.cuda_q4_gate_up_silu_plan.v2",
        kernel: if request.q8_activation_dp4a {
            CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluQ8WarpRow
        } else {
            CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluWarpRow
        },
        batch_size: request.batch_size,
        rows: request.rows,
        cols: request.cols,
        threads: request.threads,
        rows_per_block,
        grid_x: grid_x_u64 as u32,
        grid_y: request.batch_size as u32,
        launches_avoided: 2,
        activation_fused: true,
        activation_quantization: if request.q8_activation_dp4a {
            "q8_1_per_32_values_dp4a"
        } else {
            "none_f32"
        },
        q4_multi_warp_row_used: false,
        q4_multi_warps_per_row: 0,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4GateUpSiluLaunchReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub function_table_owner: &'static str,
    pub module_source: &'static str,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
    pub plan: CudaQ4GateUpSiluPlan,
    pub kernel_us: u64,
}

impl CudaQ4GateUpSiluLaunchReceipt {
    pub const fn from_launch(
        function_table: CudaQ4Q6ProjectionFunctionTable,
        plan: CudaQ4GateUpSiluPlan,
        kernel_us: u64,
    ) -> Self {
        Self {
            schema_version: "lokai.cuda_q4_gate_up_silu_launch.v1",
            control_owner: "lokai_backend_cuda",
            function_table_owner: "lokai_backend_cuda",
            module_source: function_table.module_source().receipt_value(),
            source_sha256: function_table.source_sha256(),
            source_bytes: function_table.source_bytes(),
            plan,
            kernel_us,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4GroupedProjectionRequest {
    pub projection_count: usize,
    pub batch_size: usize,
    pub max_rows: usize,
    pub cols: usize,
    pub threads: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4GroupedProjectionPlan {
    pub schema_version: &'static str,
    pub kernel: CudaQ4Q6ProjectionKernel,
    pub projection_count: usize,
    pub batch_size: usize,
    pub max_rows: usize,
    pub cols: usize,
    pub threads: u32,
    pub rows_per_block: u32,
    pub grid_x: u32,
    pub grid_y: u32,
    pub grid_z: u32,
    pub launches_avoided: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaQ4GroupedProjectionPlanError {
    UnsupportedProjectionCount(usize),
    EmptyBatch,
    UnsupportedBatch(usize),
    EmptyRows,
    EmptyColumns,
    UnsupportedColumns(usize),
    UnsupportedThreads(u32),
    GridOverflow,
}

impl fmt::Display for CudaQ4GroupedProjectionPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaQ4GroupedProjectionPlanError {}

pub fn plan_q4_grouped_projection(
    request: CudaQ4GroupedProjectionRequest,
) -> Result<CudaQ4GroupedProjectionPlan, CudaQ4GroupedProjectionPlanError> {
    if !(2..=4).contains(&request.projection_count) {
        return Err(
            CudaQ4GroupedProjectionPlanError::UnsupportedProjectionCount(request.projection_count),
        );
    }
    if request.batch_size == 0 {
        return Err(CudaQ4GroupedProjectionPlanError::EmptyBatch);
    }
    if request.batch_size != 1 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedBatch(
            request.batch_size,
        ));
    }
    if request.max_rows == 0 {
        return Err(CudaQ4GroupedProjectionPlanError::EmptyRows);
    }
    if request.cols == 0 {
        return Err(CudaQ4GroupedProjectionPlanError::EmptyColumns);
    }
    if request.cols % 256 != 0 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedColumns(
            request.cols,
        ));
    }
    if request.threads < 32 || request.threads > 1024 || request.threads % 32 != 0 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedThreads(
            request.threads,
        ));
    }
    if request.batch_size > u32::MAX as usize
        || request.max_rows > u32::MAX as usize
        || request.projection_count > u32::MAX as usize
    {
        return Err(CudaQ4GroupedProjectionPlanError::GridOverflow);
    }
    let rows_per_block = request.threads / 32;
    let grid_x_u64 = (request.max_rows as u64 + rows_per_block as u64 - 1) / rows_per_block as u64;
    if grid_x_u64 > u32::MAX as u64 {
        return Err(CudaQ4GroupedProjectionPlanError::GridOverflow);
    }
    Ok(CudaQ4GroupedProjectionPlan {
        schema_version: "lokai.cuda_q4_grouped_flat_projection_plan.v2",
        kernel: CudaQ4Q6ProjectionKernel::Q4DirectGroupedWarpRowFixed4,
        projection_count: request.projection_count,
        batch_size: request.batch_size,
        max_rows: request.max_rows,
        cols: request.cols,
        threads: request.threads,
        rows_per_block,
        grid_x: grid_x_u64 as u32,
        grid_y: 1,
        grid_z: 1,
        launches_avoided: request.projection_count.saturating_sub(1),
    })
}

pub fn plan_q4_q8_grouped_flat_projection(
    request: CudaQ4GroupedProjectionRequest,
) -> Result<CudaQ4GroupedProjectionPlan, CudaQ4GroupedProjectionPlanError> {
    if !(2..=4).contains(&request.projection_count) {
        return Err(
            CudaQ4GroupedProjectionPlanError::UnsupportedProjectionCount(request.projection_count),
        );
    }
    if request.batch_size != 1 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedBatch(
            request.batch_size,
        ));
    }
    if request.max_rows == 0 {
        return Err(CudaQ4GroupedProjectionPlanError::EmptyRows);
    }
    if request.cols == 0 {
        return Err(CudaQ4GroupedProjectionPlanError::EmptyColumns);
    }
    if request.cols % 256 != 0 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedColumns(
            request.cols,
        ));
    }
    if request.threads < 32 || request.threads > 1024 || request.threads % 32 != 0 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedThreads(
            request.threads,
        ));
    }
    let rows_per_block = request.threads / 32;
    let grid_x_u64 = (request.max_rows as u64 + rows_per_block as u64 - 1) / rows_per_block as u64;
    if grid_x_u64 > u32::MAX as u64 {
        return Err(CudaQ4GroupedProjectionPlanError::GridOverflow);
    }
    Ok(CudaQ4GroupedProjectionPlan {
        schema_version: "lokai.cuda_q4_q8_grouped_flat_projection_plan.v1",
        kernel: CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4,
        projection_count: request.projection_count,
        batch_size: request.batch_size,
        max_rows: request.max_rows,
        cols: request.cols,
        threads: request.threads,
        rows_per_block,
        grid_x: grid_x_u64 as u32,
        grid_y: 1,
        grid_z: 1,
        launches_avoided: request.projection_count.saturating_sub(1),
    })
}

pub fn plan_q4_q8_grouped_vector_tile4_projection(
    request: CudaQ4GroupedProjectionRequest,
) -> Result<CudaQ4GroupedProjectionPlan, CudaQ4GroupedProjectionPlanError> {
    if !(2..=4).contains(&request.projection_count) {
        return Err(
            CudaQ4GroupedProjectionPlanError::UnsupportedProjectionCount(request.projection_count),
        );
    }
    if request.batch_size != 4 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedBatch(
            request.batch_size,
        ));
    }
    if request.max_rows == 0 {
        return Err(CudaQ4GroupedProjectionPlanError::EmptyRows);
    }
    if request.cols == 0 {
        return Err(CudaQ4GroupedProjectionPlanError::EmptyColumns);
    }
    if request.cols % 256 != 0 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedColumns(
            request.cols,
        ));
    }
    if request.threads < 32 || request.threads > 1024 || request.threads % 32 != 0 {
        return Err(CudaQ4GroupedProjectionPlanError::UnsupportedThreads(
            request.threads,
        ));
    }
    let rows_per_block = request.threads / 32;
    let grid_x_u64 = (request.max_rows as u64 + rows_per_block as u64 - 1) / rows_per_block as u64;
    if grid_x_u64 > u32::MAX as u64 {
        return Err(CudaQ4GroupedProjectionPlanError::GridOverflow);
    }
    Ok(CudaQ4GroupedProjectionPlan {
        schema_version: "lokai.cuda_q4_q8_grouped_vector_tile4_projection_plan.v1",
        kernel: CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4,
        projection_count: request.projection_count,
        batch_size: request.batch_size,
        max_rows: request.max_rows,
        cols: request.cols,
        threads: request.threads,
        rows_per_block,
        grid_x: grid_x_u64 as u32,
        grid_y: 1,
        grid_z: 1,
        launches_avoided: request.projection_count.saturating_sub(1),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4GroupedProjectionLaunchReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub function_table_owner: &'static str,
    pub module_source: &'static str,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
    pub plan: CudaQ4GroupedProjectionPlan,
    pub kernel_us: u64,
}

impl CudaQ4GroupedProjectionLaunchReceipt {
    pub const fn from_launch(
        function_table: CudaQ4Q6ProjectionFunctionTable,
        plan: CudaQ4GroupedProjectionPlan,
        kernel_us: u64,
    ) -> Self {
        Self {
            schema_version: "lokai.cuda_q4_grouped_projection_launch.v1",
            control_owner: "lokai_backend_cuda",
            function_table_owner: "lokai_backend_cuda",
            module_source: function_table.module_source().receipt_value(),
            source_sha256: function_table.source_sha256(),
            source_bytes: function_table.source_bytes(),
            plan,
            kernel_us,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4Q6ProjectionRequest {
    pub quantization: CudaQ4Q6Quantization,
    pub batch_size: usize,
    pub rows: usize,
    pub cols: usize,
    pub threads: u32,
    pub row_tile: u32,
    pub q4_batch_tile_enabled: bool,
    pub q4_batch_tile_strict: bool,
    pub q4_batch_tile_rows: usize,
    pub q4_batch_warp_tile4_enabled: bool,
    pub q4_batch_warp_tile4_strict: bool,
    pub q4_batch_warp_tile8_enabled: bool,
    pub q4_batch_warp_tile8_strict: bool,
    pub q4_multi_warp_row_enabled: bool,
    pub q4_multi_warp_row_strict: bool,
    pub q4_multi_warps_per_row: u32,
    pub q4_warp_row_enabled: bool,
    pub q4_warp_row_strict: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4Q6ProjectionPlan {
    pub schema_version: &'static str,
    pub quantization: CudaQ4Q6Quantization,
    pub kernel: CudaQ4Q6ProjectionKernel,
    pub batch_size: usize,
    pub rows: usize,
    pub cols: usize,
    pub threads: u32,
    pub row_tile: u32,
    pub row_tile_used: bool,
    pub q4_batch_tile_requested: bool,
    pub q4_batch_tile_eligible: bool,
    pub q4_batch_tile_used: bool,
    pub q4_batch_tile_rows: usize,
    pub q4_batch_warp_tile4_requested: bool,
    pub q4_batch_warp_tile4_eligible: bool,
    pub q4_batch_warp_tile4_used: bool,
    pub q4_batch_warp_tile8_requested: bool,
    pub q4_batch_warp_tile8_eligible: bool,
    pub q4_batch_warp_tile8_used: bool,
    pub q4_multi_warp_row_requested: bool,
    pub q4_multi_warp_row_eligible: bool,
    pub q4_multi_warp_row_used: bool,
    pub q4_multi_warps_per_row: u32,
    pub q4_warp_row_requested: bool,
    pub q4_warp_row_eligible: bool,
    pub q4_warp_row_used: bool,
    pub q4_warp_rows_per_block: u32,
    pub grid_x: u32,
    pub grid_y: u32,
    pub shared_bytes: u32,
}

impl CudaQ4Q6ProjectionPlan {
    pub fn with_q4_q8_activation_batch_rows(
        self,
        threads: u32,
        tile4: bool,
    ) -> Result<Self, CudaQ4Q6ProjectionPlanError> {
        self.with_q4_q8_activation_batch_tile(threads, if tile4 { 4 } else { 1 })
    }

    pub fn with_q4_q8_activation_batch_tile(
        mut self,
        threads: u32,
        tile_rows: usize,
    ) -> Result<Self, CudaQ4Q6ProjectionPlanError> {
        if self.quantization != CudaQ4Q6Quantization::Q4K
            || self.batch_size <= 1
            || self.cols % 256 != 0
            || threads < 32
            || threads > 1024
            || threads % 32 != 0
            || !matches!(tile_rows, 1 | 4 | 8)
        {
            return Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4WarpRow {
                cols: self.cols,
                threads,
            });
        }
        self.kernel = match tile_rows {
            4 => CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile4,
            8 => CudaQ4Q6ProjectionKernel::Q4DirectQ8BatchWarpTile8,
            _ => CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow,
        };
        self.threads = threads;
        self.q4_multi_warp_row_used = false;
        self.q4_multi_warps_per_row = 0;
        self.q4_warp_row_used = tile_rows == 1;
        self.q4_warp_rows_per_block = threads / 32;
        self.row_tile_used = false;
        self.q4_batch_tile_requested = tile_rows > 1;
        self.q4_batch_tile_eligible = tile_rows > 1;
        self.q4_batch_tile_used = tile_rows > 1;
        self.q4_batch_tile_rows = if tile_rows > 1 { tile_rows } else { 0 };
        self.q4_batch_warp_tile4_requested = tile_rows == 4;
        self.q4_batch_warp_tile4_eligible = tile_rows == 4;
        self.q4_batch_warp_tile4_used = tile_rows == 4;
        self.q4_batch_warp_tile8_requested = tile_rows == 8;
        self.q4_batch_warp_tile8_eligible = tile_rows == 8;
        self.q4_batch_warp_tile8_used = tile_rows == 8;
        self.grid_x = self.rows.div_ceil((threads / 32) as usize) as u32;
        self.grid_y = if tile_rows > 1 {
            self.batch_size.div_ceil(tile_rows) as u32
        } else {
            self.batch_size as u32
        };
        self.shared_bytes = 0;
        Ok(self)
    }

    pub fn with_q4_q8_activation_warp_rows(
        mut self,
        threads: u32,
    ) -> Result<Self, CudaQ4Q6ProjectionPlanError> {
        if self.quantization != CudaQ4Q6Quantization::Q4K
            || self.batch_size != 1
            || self.cols % 256 != 0
            || threads < 32
            || threads > 1024
            || threads % 32 != 0
        {
            return Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4WarpRow {
                cols: self.cols,
                threads,
            });
        }
        // Q8 switches from several warps per row to one row per physical warp.
        self.kernel = CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow;
        self.threads = threads;
        self.q4_multi_warp_row_used = false;
        self.q4_multi_warps_per_row = 0;
        self.q4_warp_row_used = true;
        self.q4_warp_rows_per_block = threads / 32;
        self.row_tile_used = false;
        self.grid_x = ((self.rows as u64 + self.q4_warp_rows_per_block as u64 - 1)
            / self.q4_warp_rows_per_block as u64) as u32;
        self.grid_y = 1;
        self.shared_bytes = 0;
        Ok(self)
    }

    pub fn with_q4_q8_activation_multi_warp_rows(
        mut self,
        threads: u32,
        warps_per_row: u32,
    ) -> Result<Self, CudaQ4Q6ProjectionPlanError> {
        let physical_warps = threads / 32;
        if self.quantization != CudaQ4Q6Quantization::Q4K
            || self.batch_size != 1
            || self.cols % 256 != 0
            || threads < 32
            || threads > 1024
            || threads % 32 != 0
            || !matches!(warps_per_row, 2 | 4 | 8)
            || physical_warps < warps_per_row
            || physical_warps % warps_per_row != 0
        {
            return Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4MultiWarpRow {
                cols: self.cols,
                warps_per_row,
            });
        }
        let rows_per_block = physical_warps / warps_per_row;
        // The Q8 multi-warp candidate retains the existing residual symbol ABI;
        // the attested source identity selects its cooperative implementation.
        self.kernel = CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow;
        self.threads = threads;
        self.q4_multi_warp_row_used = true;
        self.q4_multi_warps_per_row = warps_per_row;
        self.q4_warp_row_used = false;
        self.q4_warp_rows_per_block = rows_per_block;
        self.row_tile_used = false;
        self.grid_x = self.rows.div_ceil(rows_per_block as usize) as u32;
        self.grid_y = 1;
        self.shared_bytes = 0;
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaQ4Q6ProjectionLaunchReceipt {
    pub schema_version: &'static str,
    pub control_owner: &'static str,
    pub function_table_owner: &'static str,
    pub module_source: &'static str,
    pub source_sha256: [u8; 32],
    pub source_bytes: u64,
    pub plan: CudaQ4Q6ProjectionPlan,
    pub kernel_us: u64,
}

impl CudaQ4Q6ProjectionLaunchReceipt {
    pub const fn from_launch(
        function_table: CudaQ4Q6ProjectionFunctionTable,
        plan: CudaQ4Q6ProjectionPlan,
        kernel_us: u64,
    ) -> Self {
        Self {
            schema_version: "lokai.cuda_q4_q6_projection_launch.v2",
            control_owner: "lokai_backend_cuda",
            function_table_owner: "lokai_backend_cuda",
            module_source: function_table.module_source().receipt_value(),
            source_sha256: function_table.source_sha256(),
            source_bytes: function_table.source_bytes(),
            plan,
            kernel_us,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaQ4Q6ProjectionPlanError {
    EmptyBatch,
    EmptyRows,
    EmptyColumns,
    EmptyThreadBlock,
    EmptyRowTile,
    GridOverflow {
        batch_size: usize,
        rows: usize,
    },
    UnsupportedQ4BatchTile {
        requested: usize,
        minimum: usize,
        maximum: usize,
    },
    UnsupportedQ4BatchWarpTile8 {
        cols: usize,
        threads: u32,
    },
    UnsupportedQ4BatchWarpTile4 {
        batch_size: usize,
        cols: usize,
        threads: u32,
    },
    UnsupportedQ4MultiWarpRow {
        cols: usize,
        warps_per_row: u32,
    },
    UnsupportedQ4WarpRow {
        cols: usize,
        threads: u32,
    },
    SharedMemoryOverflow,
}

impl fmt::Display for CudaQ4Q6ProjectionPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaQ4Q6ProjectionPlanError {}

pub fn plan_q4_q6_projection(
    request: CudaQ4Q6ProjectionRequest,
) -> Result<CudaQ4Q6ProjectionPlan, CudaQ4Q6ProjectionPlanError> {
    if request.batch_size == 0 {
        return Err(CudaQ4Q6ProjectionPlanError::EmptyBatch);
    }
    if request.rows == 0 {
        return Err(CudaQ4Q6ProjectionPlanError::EmptyRows);
    }
    if request.cols == 0 {
        return Err(CudaQ4Q6ProjectionPlanError::EmptyColumns);
    }
    if request.threads == 0 {
        return Err(CudaQ4Q6ProjectionPlanError::EmptyThreadBlock);
    }
    if request.row_tile == 0 {
        return Err(CudaQ4Q6ProjectionPlanError::EmptyRowTile);
    }
    if request.rows > u32::MAX as usize || request.batch_size > u32::MAX as usize {
        return Err(CudaQ4Q6ProjectionPlanError::GridOverflow {
            batch_size: request.batch_size,
            rows: request.rows,
        });
    }

    let q4_batch_tile_requested = request.quantization == CudaQ4Q6Quantization::Q4K
        && request.batch_size > 1
        && request.q4_batch_tile_enabled;
    let q4_batch_tile_eligible = (2..=8).contains(&request.q4_batch_tile_rows);
    if q4_batch_tile_requested && !q4_batch_tile_eligible && request.q4_batch_tile_strict {
        return Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4BatchTile {
            requested: request.q4_batch_tile_rows,
            minimum: 2,
            maximum: 8,
        });
    }
    let q4_batch_tile_used = q4_batch_tile_requested && q4_batch_tile_eligible;
    let q4_batch_warp_tile4_requested = request.quantization == CudaQ4Q6Quantization::Q4K
        && q4_batch_tile_used
        && (2..=4).contains(&request.batch_size)
        && request.q4_batch_warp_tile4_enabled;
    let q4_batch_warp_tile4_eligible =
        request.cols % 256 == 0 && request.threads >= 32 && request.threads % 32 == 0;
    if q4_batch_warp_tile4_requested
        && !q4_batch_warp_tile4_eligible
        && request.q4_batch_warp_tile4_strict
    {
        return Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4BatchWarpTile4 {
            batch_size: request.batch_size,
            cols: request.cols,
            threads: request.threads,
        });
    }
    let q4_batch_warp_tile4_used = q4_batch_warp_tile4_requested && q4_batch_warp_tile4_eligible;
    let q4_batch_warp_tile8_requested = q4_batch_tile_used
        && request.q4_batch_tile_rows > 4
        && request.q4_batch_warp_tile8_enabled
        && !q4_batch_warp_tile4_used;
    let q4_batch_warp_tile8_eligible =
        request.cols % 256 == 0 && request.threads >= 32 && request.threads % 32 == 0;
    if q4_batch_warp_tile8_requested
        && !q4_batch_warp_tile8_eligible
        && request.q4_batch_warp_tile8_strict
    {
        return Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4BatchWarpTile8 {
            cols: request.cols,
            threads: request.threads,
        });
    }
    let q4_batch_warp_tile8_used = q4_batch_warp_tile8_requested && q4_batch_warp_tile8_eligible;
    let q4_multi_warp_row_requested = request.quantization == CudaQ4Q6Quantization::Q4K
        && request.batch_size == 1
        && request.q4_multi_warp_row_enabled;
    let q4_multi_warp_row_eligible =
        request.cols % 256 == 0 && matches!(request.q4_multi_warps_per_row, 2 | 4 | 8);
    if q4_multi_warp_row_requested
        && !q4_multi_warp_row_eligible
        && request.q4_multi_warp_row_strict
    {
        return Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4MultiWarpRow {
            cols: request.cols,
            warps_per_row: request.q4_multi_warps_per_row,
        });
    }
    let q4_multi_warp_row_used = q4_multi_warp_row_requested && q4_multi_warp_row_eligible;
    let q4_multi_warps_per_row = if q4_multi_warp_row_used {
        request.q4_multi_warps_per_row
    } else {
        0
    };
    let q4_warp_row_requested = request.quantization == CudaQ4Q6Quantization::Q4K
        && request.batch_size == 1
        && request.q4_warp_row_enabled
        && !q4_multi_warp_row_used;
    let q4_warp_row_eligible =
        request.cols % 256 == 0 && request.threads >= 32 && request.threads % 32 == 0;
    if q4_warp_row_requested && !q4_warp_row_eligible && request.q4_warp_row_strict {
        return Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4WarpRow {
            cols: request.cols,
            threads: request.threads,
        });
    }
    let q4_warp_row_used = q4_warp_row_requested && q4_warp_row_eligible;
    let q4_warp_rows_per_block =
        if q4_warp_row_used || q4_batch_warp_tile4_used || q4_batch_warp_tile8_used {
            request.threads / 32
        } else {
            1
        };
    let row_tile_used =
        !q4_batch_tile_used && !q4_multi_warp_row_used && !q4_warp_row_used && request.row_tile > 1;
    let kernel = match (
        request.quantization,
        q4_batch_tile_used,
        q4_batch_warp_tile4_used,
        q4_batch_warp_tile8_used,
        q4_multi_warp_row_used,
        q4_warp_row_used,
        row_tile_used,
    ) {
        (CudaQ4Q6Quantization::Q4K, _, true, _, _, _, _) => {
            CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile4
        }
        (CudaQ4Q6Quantization::Q4K, _, false, true, _, _, _) => {
            CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile8
        }
        (CudaQ4Q6Quantization::Q4K, true, false, false, _, _, _)
            if request.q4_batch_tile_rows > 4 =>
        {
            CudaQ4Q6ProjectionKernel::Q4DirectBatchTile8
        }
        (CudaQ4Q6Quantization::Q4K, true, false, false, _, _, _) => {
            CudaQ4Q6ProjectionKernel::Q4DirectBatchTile4
        }
        (CudaQ4Q6Quantization::Q4K, false, false, false, true, _, _) => {
            CudaQ4Q6ProjectionKernel::Q4DirectMultiWarpRow
        }
        (CudaQ4Q6Quantization::Q4K, false, false, false, false, true, _) => {
            CudaQ4Q6ProjectionKernel::Q4DirectWarpRow
        }
        (CudaQ4Q6Quantization::Q4K, false, false, false, false, false, true) => {
            CudaQ4Q6ProjectionKernel::Q4DirectTileRows
        }
        (CudaQ4Q6Quantization::Q4K, false, false, false, false, false, false) => {
            CudaQ4Q6ProjectionKernel::Q4Direct
        }
        (CudaQ4Q6Quantization::Q6K, _, _, _, _, _, true) => {
            CudaQ4Q6ProjectionKernel::Q6DirectTileRows
        }
        (CudaQ4Q6Quantization::Q6K, _, _, _, _, _, false) => CudaQ4Q6ProjectionKernel::Q6Direct,
    };

    let grid_x_divisor = if q4_multi_warp_row_used {
        1
    } else if q4_warp_row_used || q4_batch_warp_tile4_used || q4_batch_warp_tile8_used {
        q4_warp_rows_per_block as u64
    } else if row_tile_used {
        request.row_tile as u64
    } else {
        1
    };
    let effective_q4_batch_tile_rows = if q4_batch_warp_tile4_used {
        4
    } else {
        request.q4_batch_tile_rows
    };
    let grid_y_divisor = if q4_batch_tile_used {
        effective_q4_batch_tile_rows as u64
    } else {
        1
    };
    let grid_x = ((request.rows as u64 + grid_x_divisor - 1) / grid_x_divisor) as u32;
    let grid_y = ((request.batch_size as u64 + grid_y_divisor - 1) / grid_y_divisor) as u32;
    let shared_lanes = if q4_batch_tile_used {
        request.q4_batch_tile_rows as u32
    } else if row_tile_used {
        request.row_tile
    } else {
        1
    };
    let shared_bytes = if q4_multi_warp_row_used {
        q4_multi_warps_per_row * std::mem::size_of::<f32>() as u32
    } else if q4_warp_row_used || q4_batch_warp_tile4_used || q4_batch_warp_tile8_used {
        0
    } else {
        request
            .threads
            .checked_mul(shared_lanes)
            .and_then(|values| values.checked_mul(std::mem::size_of::<f32>() as u32))
            .ok_or(CudaQ4Q6ProjectionPlanError::SharedMemoryOverflow)?
    };

    Ok(CudaQ4Q6ProjectionPlan {
        schema_version: "lokai.cuda_q4_q6_projection_plan.v1",
        quantization: request.quantization,
        kernel,
        batch_size: request.batch_size,
        rows: request.rows,
        cols: request.cols,
        threads: if q4_multi_warp_row_used {
            q4_multi_warps_per_row * 32
        } else {
            request.threads
        },
        row_tile: request.row_tile,
        row_tile_used,
        q4_batch_tile_requested,
        q4_batch_tile_eligible,
        q4_batch_tile_used,
        q4_batch_tile_rows: effective_q4_batch_tile_rows,
        q4_batch_warp_tile4_requested,
        q4_batch_warp_tile4_eligible,
        q4_batch_warp_tile4_used,
        q4_batch_warp_tile8_requested,
        q4_batch_warp_tile8_eligible,
        q4_batch_warp_tile8_used,
        q4_multi_warp_row_requested,
        q4_multi_warp_row_eligible,
        q4_multi_warp_row_used,
        q4_multi_warps_per_row,
        q4_warp_row_requested,
        q4_warp_row_eligible,
        q4_warp_row_used,
        q4_warp_rows_per_block,
        grid_x,
        grid_y,
        shared_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demands(count: usize) -> Vec<CudaBlockDemand> {
        (0..count)
            .map(|block| CudaBlockDemand {
                block_index: block,
                resident_bytes: 100,
                source_bytes: 50,
                plan_slots: vec![(block * 2) as u64, (block * 2 + 1) as u64],
            })
            .collect()
    }

    #[test]
    fn planner_reserves_one_whole_streaming_block() {
        let plan = plan_contiguous_residency(
            &demands(5),
            &CudaResidencyRequest {
                free_device_bytes: 450,
                runtime_reserve_bytes: 50,
                output_reserve_bytes: 0,
                max_hot_blocks: None,
            },
        )
        .unwrap();
        assert_eq!(plan.streaming_workspace_bytes, 100);
        assert_eq!(plan.selected_blocks, vec![0, 1, 2]);
        assert_eq!(plan.first_streamed_block, Some(3));
    }

    #[test]
    fn planner_uses_whole_capacity_when_all_blocks_fit() {
        let plan = plan_contiguous_residency(
            &demands(4),
            &CudaResidencyRequest {
                free_device_bytes: 500,
                runtime_reserve_bytes: 50,
                output_reserve_bytes: 0,
                max_hot_blocks: None,
            },
        )
        .unwrap();
        assert_eq!(plan.streaming_workspace_bytes, 0);
        assert_eq!(plan.selected_blocks, vec![0, 1, 2, 3]);
        assert_eq!(plan.first_streamed_block, None);
    }

    #[test]
    fn duplicate_plan_slots_fail_closed() {
        let mut values = demands(2);
        values[1].plan_slots[0] = values[0].plan_slots[0];
        assert_eq!(
            plan_contiguous_residency(
                &values,
                &CudaResidencyRequest {
                    free_device_bytes: 500,
                    runtime_reserve_bytes: 0,
                    output_reserve_bytes: 0,
                    max_hot_blocks: None,
                }
            ),
            Err(CudaBackendError::DuplicatePlanSlot(0))
        );
    }

    fn table() -> CudaRollingLeaseTable {
        table_with_blocks(5)
    }

    fn table_with_blocks(count: usize) -> CudaRollingLeaseTable {
        let values = demands(count);
        let residency = plan_contiguous_residency(
            &values,
            &CudaResidencyRequest {
                free_device_bytes: 450,
                runtime_reserve_bytes: 50,
                output_reserve_bytes: 0,
                max_hot_blocks: None,
            },
        )
        .unwrap();
        CudaRollingLeaseTable::new(
            "model-a",
            &values,
            &residency,
            CudaRollingPolicy {
                max_source_blocks: 2,
                max_source_bytes: 100,
                max_device_blocks: 1,
            },
        )
        .unwrap()
    }

    fn retire_rolling_block(
        table: &mut CudaRollingLeaseTable,
        block: usize,
        ready_event: u64,
        retire_event: u64,
    ) {
        table.mark_source_ready(block, 50).unwrap();
        table.begin_device_upload(block).unwrap();
        table.mark_device_ready(block, ready_event).unwrap();
        assert_eq!(
            table.acquire_for_compute(block).unwrap(),
            CudaLeaseTier::Rolling
        );
        table.release_after_compute(block, retire_event).unwrap();
        assert_eq!(table.complete_event(retire_event).unwrap(), 1);
    }

    #[test]
    fn source_window_is_bounded_by_entries_and_bytes() {
        let mut table = table();
        table.begin_token(0).unwrap();
        assert_eq!(table.schedule_source_window().unwrap(), vec![3, 4]);
        assert!(table.schedule_source_window().unwrap().is_empty());
    }

    #[test]
    fn exact_source_admission_recycles_two_credits_within_one_token() {
        let mut table = table_with_blocks(7);
        table.begin_token(0).unwrap();
        assert!(table.schedule_source_block(3).unwrap());
        assert!(table.schedule_source_block(4).unwrap());
        assert!(!table.schedule_source_block(5).unwrap());

        table.mark_source_ready(4, 50).unwrap();
        retire_rolling_block(&mut table, 3, 7, 11);
        assert!(!table.schedule_source_block(5).unwrap());

        table.complete_source(3).unwrap();
        assert!(table.schedule_source_block(5).unwrap());
        assert!(!table.schedule_source_block(6).unwrap());

        let snapshot = table.snapshot();
        assert_eq!(snapshot.counters.source_queued, 3);
        assert_eq!(snapshot.counters.source_ready, 2);
        assert_eq!(snapshot.counters.source_consumed, 1);
        assert_eq!(
            snapshot
                .leases
                .iter()
                .find(|lease| lease.block_index == 3)
                .unwrap()
                .state,
            CudaLeaseState::SourceConsumed
        );
        assert_eq!(
            snapshot
                .leases
                .iter()
                .find(|lease| lease.block_index == 4)
                .unwrap()
                .state,
            CudaLeaseState::SourceReady
        );
        assert_eq!(
            snapshot
                .leases
                .iter()
                .find(|lease| lease.block_index == 5)
                .unwrap()
                .state,
            CudaLeaseState::SourceQueued
        );
    }

    #[test]
    fn limited_source_window_leaves_capacity_for_a_second_owner() {
        let mut table = table_with_blocks(8);
        table.policy.max_source_blocks = 4;
        table.policy.max_source_bytes = 200;
        table.begin_token(0).unwrap();

        assert_eq!(table.schedule_source_window_limited(2).unwrap(), vec![3, 4]);
        assert!(table.schedule_source_block(5).unwrap());
        assert!(table.schedule_source_block(6).unwrap());
        assert!(!table.schedule_source_block(7).unwrap());
    }

    #[test]
    fn next_token_reuses_resident_device_and_resets_consumed_source() {
        let mut table = table_with_blocks(6);
        table.begin_token(0).unwrap();
        assert_eq!(table.schedule_source_window().unwrap(), vec![3, 4]);

        retire_rolling_block(&mut table, 3, 7, 11);
        retire_rolling_block(&mut table, 4, 13, 17);
        table.complete_source(4).unwrap();

        table.advance_token_preserving_device(1, &[3]).unwrap();
        let snapshot = table.snapshot();
        assert_eq!(snapshot.token_ordinal, Some(1));
        assert_eq!(snapshot.counters.tokens_started, 2);
        assert_eq!(snapshot.counters.device_reuse_ready, 1);
        assert_eq!(
            snapshot
                .leases
                .iter()
                .find(|lease| lease.block_index == 3)
                .unwrap()
                .state,
            CudaLeaseState::DeviceReady
        );
        assert_eq!(
            snapshot
                .leases
                .iter()
                .find(|lease| lease.block_index == 4)
                .unwrap()
                .state,
            CudaLeaseState::Cold
        );
        assert!(table.schedule_source_block(4).unwrap());
        assert!(!table.schedule_source_block(5).unwrap());
    }

    #[test]
    fn rolling_lease_retires_only_after_completion_event() {
        let mut table = table();
        table.begin_token(0).unwrap();
        table.schedule_source_window().unwrap();
        table.mark_source_ready(3, 50).unwrap();
        table.begin_device_upload(3).unwrap();
        table.mark_device_ready(3, 7).unwrap();
        assert_eq!(
            table.acquire_for_compute(3).unwrap(),
            CudaLeaseTier::Rolling
        );
        table.release_after_compute(3, 11).unwrap();
        assert_eq!(table.complete_event(10).unwrap(), 0);
        assert_eq!(table.complete_event(11).unwrap(), 1);
        let lease = table
            .snapshot()
            .leases
            .into_iter()
            .find(|lease| lease.block_index == 3)
            .unwrap();
        assert_eq!(lease.state, CudaLeaseState::Retired);
    }

    #[test]
    fn static_hot_lease_cannot_enter_rolling_transitions() {
        let mut table = table();
        table.begin_token(0).unwrap();
        assert_eq!(
            table.acquire_for_compute(0).unwrap(),
            CudaLeaseTier::StaticHot
        );
        assert_eq!(
            table.mark_source_ready(0, 50),
            Err(CudaBackendError::StaticLeaseMutation(0))
        );
    }

    #[test]
    fn device_window_prevents_overlapping_full_block_leases() {
        let mut table = table();
        table.begin_token(0).unwrap();
        table.schedule_source_window().unwrap();
        table.mark_source_ready(3, 50).unwrap();
        table.mark_source_ready(4, 50).unwrap();
        table.begin_device_upload(3).unwrap();
        assert_eq!(
            table.begin_device_upload(4),
            Err(CudaBackendError::DeviceWindowFull)
        );
    }

    #[test]
    fn token_advance_preserves_verified_sources_and_recycles_retired_slots() {
        let mut table = table();
        table.begin_token(0).unwrap();
        table.schedule_source_window().unwrap();
        table.mark_source_ready(3, 50).unwrap();
        table.mark_source_ready(4, 50).unwrap();
        table.begin_device_upload(3).unwrap();
        table.mark_device_ready(3, 7).unwrap();
        table.acquire_for_compute(3).unwrap();
        table.release_after_compute(3, 11).unwrap();
        assert_eq!(table.complete_event(11).unwrap(), 1);

        table.advance_token_preserving_source(1).unwrap();
        let snapshot = table.snapshot();
        assert_eq!(snapshot.token_ordinal, Some(1));
        assert_eq!(snapshot.counters.tokens_started, 2);
        assert!(snapshot
            .leases
            .iter()
            .filter(|lease| lease.tier == CudaLeaseTier::Rolling)
            .all(|lease| matches!(
                lease.state,
                CudaLeaseState::SourceReady | CudaLeaseState::Cold
            )));
        table.begin_device_upload(3).unwrap();
    }

    #[test]
    fn token_advance_rejects_unretired_device_work() {
        let mut table = table();
        table.begin_token(0).unwrap();
        table.schedule_source_window().unwrap();
        table.mark_source_ready(3, 50).unwrap();
        table.begin_device_upload(3).unwrap();
        assert!(matches!(
            table.advance_token_preserving_source(1),
            Err(CudaBackendError::InvalidTransition {
                block: 3,
                from: CudaLeaseState::DeviceQueued,
                operation: "advance_token_preserving_source",
            })
        ));
        assert_eq!(table.snapshot().token_ordinal, Some(0));
    }

    #[test]
    fn token_advance_reuses_an_explicit_request_resident_device_block() {
        let mut table = table();
        table.begin_token(0).unwrap();
        table.schedule_source_window().unwrap();
        table.mark_source_ready(3, 50).unwrap();
        table.begin_device_upload(3).unwrap();
        table.mark_device_ready(3, 7).unwrap();
        table.acquire_for_compute(3).unwrap();
        table.release_after_compute(3, 11).unwrap();
        assert_eq!(table.complete_event(11).unwrap(), 1);

        table.advance_token_preserving_device(1, &[3]).unwrap();
        let snapshot = table.snapshot();
        let block = snapshot
            .leases
            .iter()
            .find(|lease| lease.block_index == 3)
            .unwrap();
        assert_eq!(block.state, CudaLeaseState::DeviceReady);
        assert_eq!(snapshot.counters.device_queued, 1);
        assert_eq!(snapshot.counters.device_reuse_ready, 1);
        assert_eq!(snapshot.counters.tokens_started, 2);

        assert_eq!(
            table.acquire_for_compute(3).unwrap(),
            CudaLeaseTier::Rolling
        );
        table.release_after_compute(3, 13).unwrap();
        assert_eq!(table.complete_event(13).unwrap(), 1);
    }

    #[test]
    fn lease_table_rejects_a_non_prefix_static_selection() {
        let values = demands(5);
        let mut residency = plan_contiguous_residency(
            &values,
            &CudaResidencyRequest {
                free_device_bytes: 450,
                runtime_reserve_bytes: 50,
                output_reserve_bytes: 0,
                max_hot_blocks: None,
            },
        )
        .unwrap();
        residency.selected_blocks = vec![0, 2, 3];
        assert!(matches!(
            CudaRollingLeaseTable::new(
                "model-a",
                &values,
                &residency,
                CudaRollingPolicy::default(),
            ),
            Err(CudaBackendError::ResidencySelectionMismatch)
        ));
    }

    #[test]
    fn lease_table_rejects_an_underprovisioned_rolling_workspace() {
        let values = demands(5);
        let mut residency = plan_contiguous_residency(
            &values,
            &CudaResidencyRequest {
                free_device_bytes: 450,
                runtime_reserve_bytes: 50,
                output_reserve_bytes: 0,
                max_hot_blocks: None,
            },
        )
        .unwrap();
        residency.streaming_workspace_bytes = 99;
        assert!(matches!(
            CudaRollingLeaseTable::new(
                "model-a",
                &values,
                &residency,
                CudaRollingPolicy::default(),
            ),
            Err(CudaBackendError::RollingWorkspaceUnderprovisioned {
                required: 100,
                capacity: 99,
            })
        ));
    }

    #[test]
    fn upload_window_admits_two_slots_with_exact_aggregate_bytes() {
        let mut window = CudaBoundedUploadWindow::new(2, 100).unwrap();
        window.begin_upload(0, 12, 40).unwrap();
        window.begin_upload(1, 13, 60).unwrap();

        let snapshot = window.snapshot();
        assert_eq!(snapshot.capacity_bytes, 100);
        assert_eq!(snapshot.active_bytes, 100);
        assert_eq!(snapshot.counters.peak_active_bytes, 100);
        assert_eq!(snapshot.slots[0].state, CudaUploadSlotState::Uploading);
        assert_eq!(snapshot.slots[1].state, CudaUploadSlotState::Uploading);
    }

    #[test]
    fn upload_window_rejects_aggregate_capacity_without_mutating_slot() {
        let mut window = CudaBoundedUploadWindow::new(2, 100).unwrap();
        window.begin_upload(0, 12, 60).unwrap();
        assert_eq!(
            window.begin_upload(1, 13, 41),
            Err(CudaUploadWindowError::AggregateCapacityExceeded {
                active: 60,
                requested: 41,
                capacity: 100,
            })
        );

        let snapshot = window.snapshot();
        assert_eq!(snapshot.active_bytes, 60);
        assert_eq!(snapshot.slots[1].state, CudaUploadSlotState::Empty);
        assert_eq!(snapshot.slots[1].block_index, None);
        assert_eq!(snapshot.counters.capacity_rejections, 1);
    }

    #[test]
    fn upload_window_rejects_invalid_lifecycle_transitions() {
        let mut window = CudaBoundedUploadWindow::new(1, 100).unwrap();
        window.begin_upload(0, 12, 40).unwrap();
        assert_eq!(
            window.begin_upload(0, 13, 40),
            Err(CudaUploadWindowError::InvalidTransition {
                slot: 0,
                from: CudaUploadSlotState::Uploading,
                operation: "begin_upload",
            })
        );
        assert_eq!(
            window.acquire_for_compute(0, 12),
            Err(CudaUploadWindowError::InvalidTransition {
                slot: 0,
                from: CudaUploadSlotState::Uploading,
                operation: "acquire_for_compute",
            })
        );
        assert_eq!(
            window.mark_ready(0, 99, 7),
            Err(CudaUploadWindowError::BlockIdentityMismatch {
                slot: 0,
                expected: Some(12),
                actual: 99,
            })
        );
    }

    #[test]
    fn upload_window_preserves_exact_event_identity() {
        let mut window = CudaBoundedUploadWindow::new(2, 100).unwrap();
        window.begin_upload(0, 12, 40).unwrap();
        window.begin_upload(1, 13, 40).unwrap();
        window.mark_ready(0, 12, 7).unwrap();
        assert_eq!(
            window.mark_ready(1, 13, 7),
            Err(CudaUploadWindowError::DuplicateEventIdentity(7))
        );
        window.mark_ready(1, 13, 8).unwrap();
        assert_eq!(window.acquire_for_compute(0, 12).unwrap(), 7);
        window.release_after_compute(0, 12, 11).unwrap();
        assert_eq!(window.complete_event(10).unwrap(), 0);
        assert_eq!(window.snapshot().active_bytes, 80);
        assert_eq!(window.complete_event(11).unwrap(), 1);
        assert_eq!(window.snapshot().active_bytes, 40);
    }

    #[test]
    fn upload_window_reuses_only_a_fully_retired_slot() {
        let mut window = CudaBoundedUploadWindow::new(1, 100).unwrap();
        window.begin_upload(0, 12, 70).unwrap();
        window.mark_ready(0, 12, 7).unwrap();
        assert_eq!(window.acquire_for_compute(0, 12).unwrap(), 7);
        window.release_after_compute(0, 12, 11).unwrap();
        assert!(matches!(
            window.begin_upload(0, 13, 30),
            Err(CudaUploadWindowError::InvalidTransition {
                from: CudaUploadSlotState::RetirePending,
                ..
            })
        ));

        assert_eq!(window.complete_event(11).unwrap(), 1);
        window.begin_upload(0, 13, 30).unwrap();
        let snapshot = window.snapshot();
        assert_eq!(snapshot.active_bytes, 30);
        assert_eq!(snapshot.slots[0].state, CudaUploadSlotState::Uploading);
        assert_eq!(snapshot.slots[0].block_index, Some(13));
        assert_eq!(snapshot.slots[0].ready_event, None);
        assert_eq!(snapshot.slots[0].retire_event, None);
        assert_eq!(snapshot.counters.slot_reuses, 1);
    }

    fn projection_request(quantization: CudaQ4Q6Quantization) -> CudaQ4Q6ProjectionRequest {
        CudaQ4Q6ProjectionRequest {
            quantization,
            batch_size: 17,
            rows: 4096,
            cols: 2048,
            threads: 256,
            row_tile: 1,
            q4_batch_tile_enabled: false,
            q4_batch_tile_strict: false,
            q4_batch_tile_rows: 4,
            q4_batch_warp_tile4_enabled: false,
            q4_batch_warp_tile4_strict: false,
            q4_batch_warp_tile8_enabled: false,
            q4_batch_warp_tile8_strict: false,
            q4_multi_warp_row_enabled: false,
            q4_multi_warp_row_strict: false,
            q4_multi_warps_per_row: 4,
            q4_warp_row_enabled: false,
            q4_warp_row_strict: false,
        }
    }

    #[test]
    fn q4_projection_plan_selects_configured_multi_warps_per_pb1_row() {
        for warps_per_row in [2, 4, 8] {
            let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
            request.batch_size = 1;
            request.cols = 5120;
            request.q4_multi_warp_row_enabled = true;
            request.q4_multi_warp_row_strict = true;
            request.q4_multi_warps_per_row = warps_per_row;
            request.q4_warp_row_enabled = true;
            request.q4_warp_row_strict = true;
            let plan = plan_q4_q6_projection(request).unwrap();

            assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q4DirectMultiWarpRow);
            assert_eq!(plan.kernel.receipt_family(), "q4_direct_multi_warp_row");
            assert_eq!(plan.grid_x, 4096);
            assert_eq!(plan.grid_y, 1);
            assert_eq!(plan.threads, warps_per_row * 32);
            assert_eq!(plan.shared_bytes, warps_per_row * 4);
            assert!(plan.q4_multi_warp_row_requested);
            assert!(plan.q4_multi_warp_row_eligible);
            assert!(plan.q4_multi_warp_row_used);
            assert_eq!(plan.q4_multi_warps_per_row, warps_per_row);
            assert!(!plan.q4_warp_row_requested);
            assert!(!plan.q4_warp_row_used);
            assert!(!plan.row_tile_used);
        }
    }

    #[test]
    fn q4_q8_override_resets_multiwarp_threads_and_covers_all_rows() {
        for warps_per_row in [2, 4, 8] {
            for threads in [32, 128, 256, 512, 1024] {
                let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
                request.batch_size = 1;
                request.rows = 4099;
                request.q4_multi_warp_row_enabled = true;
                request.q4_multi_warp_row_strict = true;
                request.q4_multi_warps_per_row = warps_per_row;
                let plan = plan_q4_q6_projection(request)
                    .unwrap()
                    .with_q4_q8_activation_warp_rows(threads)
                    .unwrap();
                assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow);
                assert_eq!(plan.threads, threads);
                assert_eq!(plan.q4_warp_rows_per_block, plan.threads / 32);
                assert!(plan.grid_x as usize * plan.q4_warp_rows_per_block as usize >= plan.rows);
                assert!(
                    (plan.grid_x as usize - 1) * (plan.q4_warp_rows_per_block as usize) < plan.rows
                );
                assert!(!plan.q4_multi_warp_row_used);
                assert_eq!(plan.q4_multi_warps_per_row, 0);
                assert_eq!(plan.grid_y, 1);
                assert_eq!(plan.shared_bytes, 0);
            }
        }
    }

    #[test]
    fn q4_q8_override_rejects_invalid_geometry_before_mutation() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.batch_size = 1;
        let plan = plan_q4_q6_projection(request).unwrap();
        for threads in [0, 31, 33, 1056] {
            assert!(plan.with_q4_q8_activation_warp_rows(threads).is_err());
        }
        request.batch_size = 2;
        assert!(plan_q4_q6_projection(request)
            .unwrap()
            .with_q4_q8_activation_warp_rows(256)
            .is_err());
        request.batch_size = 1;
        request.quantization = CudaQ4Q6Quantization::Q6K;
        assert!(plan_q4_q6_projection(request)
            .unwrap()
            .with_q4_q8_activation_warp_rows(256)
            .is_err());
    }

    #[test]
    fn q4_q8_multiwarp_override_covers_every_row_with_explicit_geometry() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.batch_size = 1;
        request.rows = 5_121;
        let base = plan_q4_q6_projection(request).unwrap();
        for (threads, warps_per_row, rows_per_block) in
            [(128, 2, 2), (256, 2, 4), (128, 4, 1), (256, 4, 2)]
        {
            let plan = base
                .with_q4_q8_activation_multi_warp_rows(threads, warps_per_row)
                .unwrap();
            assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow);
            assert_eq!(plan.q4_warp_rows_per_block, rows_per_block);
            assert_eq!(plan.grid_x, 5_121u32.div_ceil(rows_per_block));
            assert!(plan.q4_multi_warp_row_used);
            assert_eq!(plan.q4_multi_warps_per_row, warps_per_row);
            assert!(!plan.q4_warp_row_used);
            assert_eq!(plan.shared_bytes, 0);
        }
        for (threads, warps_per_row) in [(32, 4), (96, 2), (128, 3), (256, 16)] {
            assert!(base
                .with_q4_q8_activation_multi_warp_rows(threads, warps_per_row)
                .is_err());
        }
    }

    #[test]
    fn q4_q8_grouped_flat_plan_joins_attention_roles_into_one_grid() {
        let plan = plan_q4_q8_grouped_flat_projection(CudaQ4GroupedProjectionRequest {
            projection_count: 4,
            batch_size: 1,
            max_rows: 16_432,
            cols: 5_120,
            threads: 256,
        })
        .unwrap();

        assert_eq!(
            plan.kernel,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedFlatWarpRowFixed4
        );
        assert_eq!(
            plan.schema_version,
            "lokai.cuda_q4_q8_grouped_flat_projection_plan.v1"
        );
        assert_eq!(plan.rows_per_block, 8);
        assert_eq!(plan.grid_x, 2_054);
        assert_eq!(plan.grid_y, 1);
        assert_eq!(plan.grid_z, 1);
        assert_eq!(plan.launches_avoided, 3);
    }

    #[test]
    fn q4_q8_grouped_flat_plan_rejects_non_pb1_and_invalid_projection_count() {
        let request = CudaQ4GroupedProjectionRequest {
            projection_count: 4,
            batch_size: 2,
            max_rows: 16_432,
            cols: 5_120,
            threads: 256,
        };
        assert_eq!(
            plan_q4_q8_grouped_flat_projection(request),
            Err(CudaQ4GroupedProjectionPlanError::UnsupportedBatch(2))
        );
        assert!(matches!(
            plan_q4_q8_grouped_flat_projection(CudaQ4GroupedProjectionRequest {
                projection_count: 1,
                batch_size: 1,
                ..request
            }),
            Err(CudaQ4GroupedProjectionPlanError::UnsupportedProjectionCount(1))
        ));
    }

    #[test]
    fn q4_q8_grouped_vector_tile4_plan_is_strictly_four_row_prompt_geometry() {
        let request = CudaQ4GroupedProjectionRequest {
            projection_count: 4,
            batch_size: 4,
            max_rows: 16_432,
            cols: 5_120,
            threads: 128,
        };
        let plan = plan_q4_q8_grouped_vector_tile4_projection(request).unwrap();
        assert_eq!(
            plan.kernel,
            CudaQ4Q6ProjectionKernel::Q4DirectQ8GroupedVectorHeaderTile4
        );
        assert_eq!(
            plan.schema_version,
            "lokai.cuda_q4_q8_grouped_vector_tile4_projection_plan.v1"
        );
        assert_eq!(plan.rows_per_block, 4);
        assert_eq!(plan.grid_x, 4_108);
        assert_eq!(plan.grid_y, 1);
        assert_eq!(plan.launches_avoided, 3);
        assert!(matches!(
            plan_q4_q8_grouped_vector_tile4_projection(CudaQ4GroupedProjectionRequest {
                batch_size: 3,
                ..request
            }),
            Err(CudaQ4GroupedProjectionPlanError::UnsupportedBatch(3))
        ));
    }

    #[test]
    fn q4_gate_up_silu_plan_preserves_pb1_warp_rows_and_fuses_two_launches() {
        let plan = plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
            batch_size: 1,
            rows: 17_408,
            cols: 5_120,
            threads: 256,
            q8_activation_dp4a: false,
        })
        .unwrap();

        assert_eq!(
            plan.kernel,
            CudaQ4Q6ProjectionKernel::Q4DirectGateUpSiluWarpRow
        );
        assert_eq!(
            plan.kernel.receipt_family(),
            "q4_direct_gate_up_silu_warp_row"
        );
        assert_eq!(plan.grid_x, 2_176);
        assert_eq!(plan.grid_y, 1);
        assert_eq!(plan.rows_per_block, 8);
        assert_eq!(plan.launches_avoided, 2);
        assert!(plan.activation_fused);
        assert!(!plan.q4_multi_warp_row_used);
        assert_eq!(plan.q4_multi_warps_per_row, 0);
    }

    #[test]
    fn q4_gate_up_silu_multiwarp_override_covers_every_row() {
        let base = plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
            batch_size: 1,
            rows: 17_409,
            cols: 5_120,
            threads: 256,
            q8_activation_dp4a: true,
        })
        .unwrap();
        let plan = base.with_q4_q8_activation_multi_warp_rows(4).unwrap();
        assert_eq!(plan.rows_per_block, 2);
        assert_eq!(plan.grid_x, 17_409u32.div_ceil(2));
        assert_eq!(plan.grid_y, 1);
        assert!(plan.q4_multi_warp_row_used);
        assert_eq!(plan.q4_multi_warps_per_row, 4);

        assert!(base.with_q4_q8_activation_multi_warp_rows(3).is_err());
        let f32_plan = plan_q4_gate_up_silu(CudaQ4GateUpSiluRequest {
            q8_activation_dp4a: false,
            ..CudaQ4GateUpSiluRequest {
                batch_size: 1,
                rows: 17_408,
                cols: 5_120,
                threads: 256,
                q8_activation_dp4a: true,
            }
        })
        .unwrap();
        assert!(f32_plan.with_q4_q8_activation_multi_warp_rows(4).is_err());
    }

    #[test]
    fn q4_gate_up_silu_plan_rejects_invalid_shape() {
        let mut request = CudaQ4GateUpSiluRequest {
            batch_size: 1,
            rows: 17_408,
            cols: 5_119,
            threads: 256,
            q8_activation_dp4a: false,
        };
        assert_eq!(
            plan_q4_gate_up_silu(request),
            Err(CudaQ4GateUpSiluPlanError::UnsupportedColumns(5_119))
        );
        request.cols = 5_120;
        request.threads = 48;
        assert_eq!(
            plan_q4_gate_up_silu(request),
            Err(CudaQ4GateUpSiluPlanError::UnsupportedThreads(48))
        );
    }

    #[test]
    fn q4_grouped_projection_plan_preserves_warp_row_shape_and_avoids_launches() {
        let plan = plan_q4_grouped_projection(CudaQ4GroupedProjectionRequest {
            projection_count: 4,
            batch_size: 1,
            max_rows: 16_480,
            cols: 5120,
            threads: 256,
        })
        .unwrap();

        assert_eq!(
            plan.kernel,
            CudaQ4Q6ProjectionKernel::Q4DirectGroupedWarpRowFixed4
        );
        assert_eq!(
            plan.kernel.receipt_family(),
            "q4_direct_grouped_flat_warp_row_fixed4"
        );
        assert_eq!(plan.grid_x, 2_060);
        assert_eq!(plan.grid_y, 1);
        assert_eq!(plan.grid_z, 1);
        assert_eq!(plan.rows_per_block, 8);
        assert_eq!(plan.launches_avoided, 3);
    }

    #[test]
    fn q4_grouped_projection_plan_rejects_non_group_and_non_q4_shapes() {
        let mut request = CudaQ4GroupedProjectionRequest {
            projection_count: 1,
            batch_size: 1,
            max_rows: 4096,
            cols: 5120,
            threads: 256,
        };
        assert_eq!(
            plan_q4_grouped_projection(request),
            Err(CudaQ4GroupedProjectionPlanError::UnsupportedProjectionCount(1))
        );
        request.projection_count = 3;
        request.batch_size = 2;
        assert_eq!(
            plan_q4_grouped_projection(request),
            Err(CudaQ4GroupedProjectionPlanError::UnsupportedBatch(2))
        );
        request.batch_size = 1;
        request.cols = 5119;
        assert_eq!(
            plan_q4_grouped_projection(request),
            Err(CudaQ4GroupedProjectionPlanError::UnsupportedColumns(5119))
        );
    }

    #[test]
    fn q4_projection_plan_rejects_unsupported_multi_warp_count_in_strict_mode() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.batch_size = 1;
        request.cols = 5120;
        request.q4_multi_warp_row_enabled = true;
        request.q4_multi_warp_row_strict = true;
        request.q4_multi_warps_per_row = 3;

        assert_eq!(
            plan_q4_q6_projection(request),
            Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4MultiWarpRow {
                cols: 5120,
                warps_per_row: 3,
            })
        );
    }

    #[test]
    fn q4_projection_plan_selects_pb1_warp_row_without_shared_reduction() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.batch_size = 1;
        request.cols = 5120;
        request.q4_warp_row_enabled = true;
        request.q4_warp_row_strict = true;
        let plan = plan_q4_q6_projection(request).unwrap();

        assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q4DirectWarpRow);
        assert_eq!(plan.kernel.receipt_family(), "q4_direct_warp_row");
        assert_eq!(plan.grid_x, 512);
        assert_eq!(plan.grid_y, 1);
        assert_eq!(plan.shared_bytes, 0);
        assert!(plan.q4_warp_row_requested);
        assert!(plan.q4_warp_row_eligible);
        assert!(plan.q4_warp_row_used);
        assert_eq!(plan.q4_warp_rows_per_block, 8);
        assert!(!plan.row_tile_used);
    }

    #[test]
    fn q4_projection_plan_keeps_warp_row_out_of_prefill_batches() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.q4_warp_row_enabled = true;
        request.q4_warp_row_strict = true;
        let plan = plan_q4_q6_projection(request).unwrap();

        assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q4Direct);
        assert!(!plan.q4_warp_row_requested);
        assert!(!plan.q4_warp_row_used);
    }

    #[test]
    fn q4_projection_plan_strictly_rejects_invalid_pb1_warp_shape() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.batch_size = 1;
        request.cols = 5119;
        request.q4_warp_row_enabled = true;
        request.q4_warp_row_strict = true;

        assert_eq!(
            plan_q4_q6_projection(request),
            Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4WarpRow {
                cols: 5119,
                threads: 256,
            })
        );
    }

    #[test]
    fn q4_projection_plan_selects_exact_tile4_launch_shape() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.q4_batch_tile_enabled = true;
        let plan = plan_q4_q6_projection(request).unwrap();

        assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q4DirectBatchTile4);
        assert_eq!(plan.kernel.receipt_family(), "q4_direct_batch_tile");
        assert_eq!(plan.grid_x, 4096);
        assert_eq!(plan.grid_y, 5);
        assert_eq!(plan.shared_bytes, 4096);
        assert!(plan.q4_batch_tile_requested);
        assert!(plan.q4_batch_tile_eligible);
        assert!(plan.q4_batch_tile_used);
        assert!(!plan.row_tile_used);
    }

    #[test]
    fn q4_projection_plan_selects_separate_tile8_kernel() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.q4_batch_tile_enabled = true;
        request.q4_batch_tile_strict = true;
        request.q4_batch_tile_rows = 8;
        let plan = plan_q4_q6_projection(request).unwrap();

        assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q4DirectBatchTile8);
        assert_eq!(
            plan.kernel.symbol(),
            "lokai_mlf_q4_k_flat_linear_direct_batch_tile8_f32"
        );
        assert_eq!(plan.grid_y, 3);
        assert_eq!(plan.shared_bytes, 8192);
    }

    #[test]
    fn q4_projection_plan_selects_batch_warp_tile8_without_shared_reduction() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.q4_batch_tile_enabled = true;
        request.q4_batch_tile_strict = true;
        request.q4_batch_tile_rows = 8;
        request.q4_batch_warp_tile8_enabled = true;
        request.q4_batch_warp_tile8_strict = true;
        let plan = plan_q4_q6_projection(request).unwrap();

        assert_eq!(
            plan.kernel,
            CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile8
        );
        assert_eq!(plan.kernel.receipt_family(), "q4_direct_batch_warp_tile8");
        assert_eq!(plan.grid_x, 512);
        assert_eq!(plan.grid_y, 3);
        assert_eq!(plan.shared_bytes, 0);
        assert!(plan.q4_batch_warp_tile8_requested);
        assert!(plan.q4_batch_warp_tile8_eligible);
        assert!(plan.q4_batch_warp_tile8_used);
        assert_eq!(plan.q4_warp_rows_per_block, 8);
    }

    #[test]
    fn q4_projection_plan_selects_batch_warp_tile4_for_small_physical_wave() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.batch_size = 4;
        request.q4_batch_tile_enabled = true;
        request.q4_batch_tile_strict = true;
        request.q4_batch_tile_rows = 8;
        request.q4_batch_warp_tile4_enabled = true;
        request.q4_batch_warp_tile4_strict = true;
        request.q4_batch_warp_tile8_enabled = true;
        request.q4_batch_warp_tile8_strict = true;
        let plan = plan_q4_q6_projection(request).unwrap();

        assert_eq!(
            plan.kernel,
            CudaQ4Q6ProjectionKernel::Q4DirectBatchWarpTile4
        );
        assert_eq!(plan.kernel.receipt_family(), "q4_direct_batch_warp_tile4");
        assert_eq!(plan.q4_batch_tile_rows, 4);
        assert_eq!(plan.grid_x, 512);
        assert_eq!(plan.grid_y, 1);
        assert_eq!(plan.shared_bytes, 0);
        assert!(plan.q4_batch_warp_tile4_requested);
        assert!(plan.q4_batch_warp_tile4_eligible);
        assert!(plan.q4_batch_warp_tile4_used);
        assert!(!plan.q4_batch_warp_tile8_requested);
        assert!(!plan.q4_batch_warp_tile8_used);
    }

    #[test]
    fn q4_projection_plan_strictly_rejects_invalid_batch_warp_tile8_shape() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.q4_batch_tile_enabled = true;
        request.q4_batch_tile_strict = true;
        request.q4_batch_tile_rows = 8;
        request.q4_batch_warp_tile8_enabled = true;
        request.q4_batch_warp_tile8_strict = true;
        request.cols = 2047;

        assert_eq!(
            plan_q4_q6_projection(request),
            Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4BatchWarpTile8 {
                cols: 2047,
                threads: 256,
            })
        );
    }

    #[test]
    fn q6_projection_plan_uses_row_tile_without_q4_policy() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q6K);
        request.row_tile = 4;
        request.q4_batch_tile_enabled = true;
        request.q4_batch_tile_rows = 8;
        let plan = plan_q4_q6_projection(request).unwrap();

        assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q6DirectTileRows);
        assert_eq!(plan.grid_x, 1024);
        assert_eq!(plan.grid_y, 17);
        assert_eq!(plan.shared_bytes, 4096);
        assert!(!plan.q4_batch_tile_requested);
        assert!(!plan.q4_batch_tile_used);
        assert!(plan.row_tile_used);
    }

    #[test]
    fn q4_projection_plan_strictly_rejects_unsupported_batch_tile() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.q4_batch_tile_enabled = true;
        request.q4_batch_tile_strict = true;
        request.q4_batch_tile_rows = 9;

        assert_eq!(
            plan_q4_q6_projection(request),
            Err(CudaQ4Q6ProjectionPlanError::UnsupportedQ4BatchTile {
                requested: 9,
                minimum: 2,
                maximum: 8,
            })
        );
    }

    #[test]
    fn q4_projection_plan_non_strict_invalid_tile_falls_back_to_direct() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.q4_batch_tile_enabled = true;
        request.q4_batch_tile_rows = 9;
        let plan = plan_q4_q6_projection(request).unwrap();

        assert_eq!(plan.kernel, CudaQ4Q6ProjectionKernel::Q4Direct);
        assert!(plan.q4_batch_tile_requested);
        assert!(!plan.q4_batch_tile_eligible);
        assert!(!plan.q4_batch_tile_used);
    }

    #[test]
    fn q4_q6_projection_plan_rejects_empty_and_overflow_shapes() {
        let mut empty = projection_request(CudaQ4Q6Quantization::Q4K);
        empty.batch_size = 0;
        assert_eq!(
            plan_q4_q6_projection(empty),
            Err(CudaQ4Q6ProjectionPlanError::EmptyBatch)
        );

        let mut overflow = projection_request(CudaQ4Q6Quantization::Q6K);
        overflow.rows = u32::MAX as usize + 1;
        assert!(matches!(
            plan_q4_q6_projection(overflow),
            Err(CudaQ4Q6ProjectionPlanError::GridOverflow { .. })
        ));
    }

    #[test]
    fn q4_projection_launch_receipt_binds_backend_plan_and_kernel_identity() {
        let mut request = projection_request(CudaQ4Q6Quantization::Q4K);
        request.q4_batch_tile_enabled = true;
        request.q4_batch_tile_rows = 8;
        let plan = plan_q4_q6_projection(request).unwrap();
        let table = CudaQ4Q6ProjectionFunctionTable::new_attested_external(
            7,
            [9; 32],
            4096,
            [11, 12, 13, 14, 15, 16],
        )
        .unwrap();
        let receipt = CudaQ4Q6ProjectionLaunchReceipt::from_launch(table, plan, 73);
        let value = serde_json::to_value(receipt).unwrap();

        assert_eq!(value["control_owner"], "lokai_backend_cuda");
        assert_eq!(value["function_table_owner"], "lokai_backend_cuda");
        assert_eq!(value["module_source"], "backend_external_nvrtc");
        assert_eq!(value["source_bytes"], 4096);
        assert_eq!(
            value["plan"]["schema_version"],
            "lokai.cuda_q4_q6_projection_plan.v1"
        );
        assert_eq!(value["plan"]["kernel"], "Q4DirectBatchTile8");
        assert_eq!(value["kernel_us"], 73);
    }

    #[test]
    fn q4_q6_function_table_receipt_binds_bundled_source() {
        let table = CudaQ4Q6ProjectionFunctionTable::new_attested_bundled(
            7,
            [0x5a; 32],
            19_250,
            [11, 12, 13, 14, 15, 16],
        )
        .unwrap();
        assert_eq!(
            table.module_source(),
            CudaQ4Q6ProjectionModuleSource::BackendBundledNvrtc
        );
        assert_eq!(
            table.module_source().receipt_value(),
            "backend_bundled_nvrtc"
        );
        assert_eq!(table.source_sha256(), [0x5a; 32]);
        assert_eq!(table.source_bytes(), 19_250);
    }

    #[test]
    fn q4_q6_function_table_receipt_binds_source_pack() {
        let table = CudaQ4Q6ProjectionFunctionTable::new_attested_source_pack(
            7,
            [0x6b; 32],
            89_056,
            [11, 12, 13, 14, 15, 16],
        )
        .unwrap();
        assert_eq!(
            table.module_source(),
            CudaQ4Q6ProjectionModuleSource::BackendSourcePackNvrtc
        );
        assert_eq!(
            table.module_source().receipt_value(),
            "backend_source_pack_nvrtc"
        );
        assert_eq!(table.source_sha256(), [0x6b; 32]);
        assert_eq!(table.source_bytes(), 89_056);
    }

    #[test]
    fn q4_q6_function_table_selects_backend_owned_handle_by_kernel() {
        let table = CudaQ4Q6ProjectionFunctionTable::new_attested_external(
            7,
            [9; 32],
            4096,
            [11, 12, 13, 14, 15, 16],
        )
        .unwrap();

        assert_eq!(table.module_handle(), 7);
        assert_eq!(
            table.module_source(),
            CudaQ4Q6ProjectionModuleSource::BackendExternalNvrtc
        );
        assert_eq!(table.source_sha256(), [9; 32]);
        assert_eq!(table.source_bytes(), 4096);
        for (index, kernel) in CudaQ4Q6ProjectionKernel::REQUIRED.into_iter().enumerate() {
            assert_eq!(table.function_handle(kernel), Some(11 + index));
        }
        assert_eq!(
            table.function_handle(CudaQ4Q6ProjectionKernel::Q4DirectWarpRow),
            None
        );

        let table = table.with_q4_warp_row_function_handle(21).unwrap();
        assert_eq!(
            table.function_handle(CudaQ4Q6ProjectionKernel::Q4DirectWarpRow),
            Some(21)
        );
        let table = table.with_q4_q8_warp_row_function_handles(22, 23).unwrap();
        assert_eq!(
            table.function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRow),
            Some(22)
        );
        assert_eq!(table.q8_activation_quantize_function_handle(), Some(23));
        let table = table
            .with_q4_q8_warp_row_residual_function_handle(24)
            .unwrap();
        assert_eq!(
            table.function_handle(CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual),
            Some(24)
        );
        assert_eq!(
            CudaQ4Q6ProjectionKernel::Q4DirectQ8WarpRowResidual.symbol(),
            "lokai_mlf_q4_k_q8_1_flat_linear_direct_warp_row_residual_f32"
        );
    }

    #[test]
    fn q4_q6_function_table_rejects_missing_module_or_function() {
        assert_eq!(
            CudaQ4Q6ProjectionFunctionTable::new(
                0,
                CudaQ4Q6ProjectionModuleSource::LegacySharedModule,
                [11, 12, 13, 14, 15, 16]
            ),
            Err(CudaQ4Q6ProjectionFunctionTableError::EmptyModuleHandle)
        );
        assert_eq!(
            CudaQ4Q6ProjectionFunctionTable::new(
                7,
                CudaQ4Q6ProjectionModuleSource::LegacySharedModule,
                [11, 12, 13, 0, 15, 16]
            ),
            Err(CudaQ4Q6ProjectionFunctionTableError::EmptyFunctionHandle(
                CudaQ4Q6ProjectionKernel::Q4DirectBatchTile8
            ))
        );
        assert_eq!(
            CudaQ4Q6ProjectionFunctionTable::new(
                7,
                CudaQ4Q6ProjectionModuleSource::BackendExternalNvrtc,
                [11, 12, 13, 14, 15, 16]
            ),
            Err(CudaQ4Q6ProjectionFunctionTableError::MissingExternalSourceAttestation)
        );
    }
}
