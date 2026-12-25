//! Row-preserving Qwen4Exp prefill with batched and resident CUDA execution.
//!
//! Selected controls enable batched projections, MoE dispatch and recurrent
//! attention across prompt rows. PB1 row delegation remains an oracle/fallback;
//! it is not the only execution path. Admission belongs to the selected binding
//! and qualified runtime profile, not this provider's name.

use crate::cuda_packed_linear_bridge::Qwen4ExpCudaPackedHostBridge;
use lokai_backend_cuda::qwen4exp_moe_row_batch::plan_qwen4exp_moe_row_batch;
use lokai_model_qwen4_exp_core::executor::LayerSequenceState;
use lokai_model_qwen4_exp_core::{
    run_attention_output_projection_packed_with_provider,
    run_gated_linear_attention_input_projections_packed_with_provider,
    run_gated_residual_boundary_with_provider, run_hyper_connection_scatter_f32,
    CrossLayerExpertPrefetchPrediction, CrossLayerExpertPrefetchReceipt,
    DeferredSparseRoutingTrace, FullAttentionBodyOutputs, FullAttentionBodyWeights,
    FullAttentionProjectionOutputs, FullAttentionState, GatedFullAttentionProjectionOutputs,
    GatedLinearAttentionBodyOutputs, GatedLinearAttentionLayerEntryOutputs,
    GatedLinearAttentionProjectionOutputs, GatedResidualBoundaryOutputs, GatedResidualWeights,
    HyperConnectionMixerWeights, LinearAttentionBodyWeights, LinearAttentionProjectionOutputs,
    LinearAttentionState, PackedFullAttentionProjectionWeights,
    PackedLinearAttentionProjectionWeights, PackedLinearLayerLeaseCompletion,
    PackedLinearLayerSpanCompletion, PackedLinearProvider, PackedSharedExpertWeights,
    PackedSparseExpertWeights, PackedTerminalTopKOutputs, PackedTopKOutputs, PleConvolutionState,
    PleGeometry, PleWeights, SparseMoeOutputs, SparseRouterOutputs,
};
use lokai_quant_dispatch::{PackedFormat, PackedMatrix};
use std::collections::{hash_map::Entry, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const AGGREGATE_LEASE_ID_START: u64 = 1 << 63;

#[derive(Debug)]
pub struct Qwen4ExpRowExactPrefillProvider {
    inner: Arc<Qwen4ExpCudaPackedHostBridge>,
    aggregate_lease_enabled: bool,
    batched_linear_body_enabled: bool,
    batched_projection_enabled: bool,
    wide_packed_projection_enabled: bool,
    wide_bf16_projection_enabled: bool,
    wide_bf16_gated_residual_enabled: bool,
    device_resident_linear_rows_enabled: bool,
    prompt_batch_lease_rows_enabled: bool,
    batched_router_enabled: bool,
    batched_moe_enabled: bool,
    batched_moe_max_rows: usize,
    next_aggregate_lease_id: AtomicU64,
    aggregate_leases: Mutex<HashMap<u64, Vec<u64>>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4ExpRowExactPrefillConfig {
    pub aggregate_lease_enabled: bool,
    pub batched_linear_body_enabled: bool,
    pub batched_projection_enabled: bool,
    pub wide_packed_projection_enabled: bool,
    pub wide_bf16_projection_enabled: bool,
    pub wide_bf16_gated_residual_enabled: bool,
    pub device_resident_linear_rows_enabled: bool,
    pub device_resident_linear_pb1_rows_enabled: bool,
    pub device_resident_linear_parallel_state_rows_enabled: bool,
    pub device_resident_linear_tiled_rows_enabled: bool,
    pub prompt_k_rows_projection_enabled: bool,
    pub prompt_batch_lease_rows_enabled: bool,
    pub batched_router_enabled: bool,
    pub batched_moe_enabled: bool,
    pub batched_moe_max_rows: usize,
}

impl Qwen4ExpRowExactPrefillConfig {
    pub fn from_environment() -> Self {
        Self {
            aggregate_lease_enabled: env_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_AGGREGATE_LEASE"),
            batched_linear_body_enabled: env_enabled(
                "LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_LINEAR_BODY",
            ),
            batched_projection_enabled: env_enabled(
                "LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_PROJECTIONS",
            ),
            wide_packed_projection_enabled: env_enabled(
                "LOKAI_QWEN4EXP_PROMPT_CHUNK_WIDE_PACKED_PROJECTIONS",
            ),
            wide_bf16_projection_enabled: env_enabled(
                "LOKAI_QWEN4EXP_PROMPT_CHUNK_WIDE_BF16_PROJECTIONS",
            ),
            wide_bf16_gated_residual_enabled: env_enabled(
                "LOKAI_QWEN4EXP_PROMPT_CHUNK_WIDE_BF16_GATED_RESIDUAL",
            ),
            device_resident_linear_rows_enabled: env_enabled(
                "LOKAI_QWEN4EXP_CUDA_LINEAR_PROJECTION_BODY_ROWS",
            ),
            device_resident_linear_pb1_rows_enabled: env_enabled(
                "LOKAI_QWEN4EXP_CUDA_LINEAR_PROJECTION_BODY_PB1_ROWS",
            ),
            device_resident_linear_parallel_state_rows_enabled: env_enabled(
                "LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_PARALLEL_STATE_ROWS",
            ),
            device_resident_linear_tiled_rows_enabled: env_enabled(
                "LOKAI_QWEN4EXP_CUDA_LINEAR_ATTENTION_TILED_RECURRENT_ROWS",
            ),
            prompt_k_rows_projection_enabled: env_enabled(
                "LOKAI_QWEN4EXP_CUDA_PROMPT_K_PROJECTION_ROWS",
            ),
            prompt_batch_lease_rows_enabled: env_enabled(
                "LOKAI_QWEN4EXP_CUDA_PROMPT_BATCH_LEASE_ROWS",
            ),
            batched_router_enabled: env_enabled("LOKAI_QWEN4EXP_CUDA_ROUTER_ROW_BATCH"),
            batched_moe_enabled: env_enabled("LOKAI_QWEN4EXP_PROMPT_CHUNK_BATCHED_MOE"),
            batched_moe_max_rows: env_positive_usize(
                "LOKAI_QWEN4EXP_PROMPT_MOE_ADAPTIVE_BATCH_MAX_ROWS",
            )
            .unwrap_or(usize::MAX),
        }
    }
}

#[derive(Debug)]
struct RowLeaseGuard {
    inner: Arc<Qwen4ExpCudaPackedHostBridge>,
    row_leases: Vec<u64>,
    armed: bool,
}

impl RowLeaseGuard {
    fn new(inner: Arc<Qwen4ExpCudaPackedHostBridge>, row_leases: Vec<u64>) -> Self {
        Self {
            inner,
            row_leases,
            armed: true,
        }
    }

    fn as_slice(&self) -> &[u64] {
        &self.row_leases
    }

    fn push(&mut self, lease_id: u64) {
        self.row_leases.push(lease_id);
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for RowLeaseGuard {
    fn drop(&mut self) {
        if self.armed {
            for lease_id in self.row_leases.drain(..) {
                self.inner.cancel_sparse_moe_layer_lease(lease_id);
            }
        }
    }
}

impl Qwen4ExpRowExactPrefillProvider {
    pub fn new(
        inner: Arc<Qwen4ExpCudaPackedHostBridge>,
        config: Qwen4ExpRowExactPrefillConfig,
    ) -> Self {
        Self {
            inner,
            aggregate_lease_enabled: config.aggregate_lease_enabled,
            batched_linear_body_enabled: config.batched_linear_body_enabled,
            batched_projection_enabled: config.batched_projection_enabled,
            wide_packed_projection_enabled: config.wide_packed_projection_enabled,
            wide_bf16_projection_enabled: config.wide_bf16_projection_enabled,
            wide_bf16_gated_residual_enabled: config.wide_bf16_gated_residual_enabled,
            device_resident_linear_rows_enabled: config.device_resident_linear_rows_enabled,
            prompt_batch_lease_rows_enabled: config.prompt_batch_lease_rows_enabled,
            batched_router_enabled: config.batched_router_enabled,
            batched_moe_enabled: config.batched_moe_enabled,
            batched_moe_max_rows: if config.batched_moe_max_rows == 0 {
                usize::MAX
            } else {
                config.batched_moe_max_rows.max(2)
            },
            next_aggregate_lease_id: AtomicU64::new(AGGREGATE_LEASE_ID_START),
            aggregate_leases: Mutex::new(HashMap::new()),
        }
    }

    pub fn from_environment(inner: Arc<Qwen4ExpCudaPackedHostBridge>) -> Self {
        Self::new(inner, Qwen4ExpRowExactPrefillConfig::from_environment())
    }

    fn insert_aggregate_lease(&self, row_leases: Vec<u64>) -> Result<u64, String> {
        if row_leases.is_empty() {
            return Err("row_exact_aggregate_lease_empty".into());
        }
        let lease_id = self.next_aggregate_lease_id.fetch_add(1, Ordering::Relaxed);
        if lease_id < AGGREGATE_LEASE_ID_START || lease_id == u64::MAX {
            return Err("row_exact_aggregate_lease_id_exhausted".into());
        }
        let mut aggregate_leases = self
            .aggregate_leases
            .lock()
            .map_err(|_| "row_exact_aggregate_leases_poisoned".to_string())?;
        match aggregate_leases.entry(lease_id) {
            Entry::Vacant(entry) => {
                entry.insert(row_leases);
                Ok(lease_id)
            }
            Entry::Occupied(_) => Err("row_exact_aggregate_lease_id_collision".into()),
        }
    }

    fn take_aggregate_lease(&self, lease_id: u64) -> Result<Option<Vec<u64>>, String> {
        Ok(self
            .aggregate_leases
            .lock()
            .map_err(|_| "row_exact_aggregate_leases_poisoned".to_string())?
            .remove(&lease_id))
    }

    fn cancel_rows(&self, row_leases: impl IntoIterator<Item = u64>) {
        for lease_id in row_leases {
            self.inner.cancel_sparse_moe_layer_lease(lease_id);
        }
    }

    fn cancel_moe_completions(&self, completions: &[PackedLinearLayerLeaseCompletion]) {
        for completion in completions {
            if let PackedLinearLayerLeaseCompletion::Device(state_id) = completion {
                self.inner.cancel_sparse_moe_layer_lease(*state_id);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_sparse_moe_adaptive_range(
        &self,
        row_leases: &[u64],
        layer_index: usize,
        expert_catalog_layer_index: usize,
        expert_catalog_layer_count: usize,
        retain_device_state: bool,
        hidden_states: &[f32],
        routing_scores: &[f32],
        expert_indices: &[usize],
        num_experts: usize,
        top_k: usize,
        expert_sources: &[PackedSparseExpertWeights<'_>],
        shared: PackedSharedExpertWeights<'_>,
        intermediate_size: usize,
        geometry: PleGeometry,
        prompt_destination: Option<(u64, usize)>,
    ) -> Result<Vec<PackedLinearLayerLeaseCompletion>, String> {
        let token_count = row_leases.len();
        if token_count == 0
            || routing_scores.len() != token_count.saturating_mul(top_k)
            || expert_indices.len() != routing_scores.len()
            || (!hidden_states.is_empty()
                && hidden_states.len() != token_count.saturating_mul(geometry.hidden_size))
        {
            return Err("row_exact_adaptive_moe_geometry_mismatch".into());
        }

        if token_count == 1 {
            let completion = self
                .inner
                .complete_sparse_moe_layer_lease(
                    row_leases[0],
                    layer_index,
                    expert_catalog_layer_index,
                    expert_catalog_layer_count,
                    retain_device_state,
                    hidden_states,
                    1,
                    routing_scores,
                    expert_indices,
                    expert_sources,
                    shared,
                    intermediate_size,
                    geometry,
                    None,
                )?
                .ok_or_else(|| "row_exact_device_moe_unavailable".to_string())?;
            return Ok(vec![completion]);
        }

        if self.batched_moe_enabled && token_count <= self.batched_moe_max_rows {
            let row_batch_plan = plan_qwen4exp_moe_row_batch(
                token_count,
                num_experts,
                top_k,
                routing_scores,
                expert_indices,
            )
            .map_err(|error| format!("row_exact_moe_row_batch_plan:{error}"))?;
            if let Some((completions, _receipt)) = self.inner.complete_sparse_moe_row_batch_leases(
                row_leases,
                layer_index,
                retain_device_state,
                &row_batch_plan,
                expert_sources,
                shared,
                intermediate_size,
                geometry,
                prompt_destination,
            )? {
                if completions.len() != token_count {
                    self.cancel_moe_completions(&completions);
                    return Err("row_exact_batched_moe_completion_count_mismatch".into());
                }
                return Ok(completions);
            }
        }

        // Keep the wider prompt geometry for attention and projections, but reduce only
        // the expert working set until it fits current device/cache headroom.
        let split_rows = if token_count > self.batched_moe_max_rows {
            self.batched_moe_max_rows.min(token_count - 1)
        } else {
            (token_count / 2).max(1)
        };
        let split_routes = split_rows.saturating_mul(top_k);
        let split_hidden = if hidden_states.is_empty() {
            0
        } else {
            split_rows.saturating_mul(geometry.hidden_size)
        };
        let tail_destination = prompt_destination.map(|(state, offset)| {
            offset.checked_add(split_rows).map(|offset| (state, offset))
                .ok_or("row_exact_prompt_destination_offset_overflow")
        }).transpose()?;
        let mut completions = self.complete_sparse_moe_adaptive_range(
            &row_leases[..split_rows],
            layer_index,
            expert_catalog_layer_index,
            expert_catalog_layer_count,
            retain_device_state,
            &hidden_states[..split_hidden],
            &routing_scores[..split_routes],
            &expert_indices[..split_routes],
            num_experts,
            top_k,
            expert_sources,
            shared,
            intermediate_size,
            geometry,
            prompt_destination,
        )?;
        match self.complete_sparse_moe_adaptive_range(
            &row_leases[split_rows..],
            layer_index,
            expert_catalog_layer_index,
            expert_catalog_layer_count,
            retain_device_state,
            &hidden_states[split_hidden..],
            &routing_scores[split_routes..],
            &expert_indices[split_routes..],
            num_experts,
            top_k,
            expert_sources,
            shared,
            intermediate_size,
            geometry,
            tail_destination,
        ) {
            Ok(mut tail) => {
                completions.append(&mut tail);
                Ok(completions)
            }
            Err(error) => {
                self.cancel_moe_completions(&completions);
                Err(error)
            }
        }
    }

    fn collapse_aggregate_state_for_batched_input(
        &self,
        aggregate_state_id: u64,
        token_count: usize,
    ) -> Result<u64, String> {
        let Some(row_states) = self.take_aggregate_lease(aggregate_state_id)? else {
            // Device-wide transforms such as PLE already return one contiguous
            // inner state rather than rebuilding the row-level aggregate map.
            return Ok(aggregate_state_id);
        };
        if row_states.len() != token_count {
            self.cancel_rows(row_states);
            return Err("row_exact_device_state_row_count_mismatch".into());
        }
        self.inner
            .collapse_contiguous_device_layer_states(&row_states)
    }
}

impl PackedLinearProvider for Qwen4ExpRowExactPrefillProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen4exp.prefill.row_exact_aggregate_lease.v1"
    }

    fn prompt_workspace_release_before_terminal_enabled(&self) -> bool {
        self.inner
            .prompt_workspace_release_before_terminal_enabled()
    }

    fn release_prompt_workspaces_before_terminal(&self) -> Result<usize, String> {
        self.inner.release_prompt_workspaces_before_terminal()
    }

    fn sparse_expert_host_catalog_enabled(&self) -> bool {
        self.inner.sparse_expert_host_catalog_enabled()
    }

    fn sparse_expert_host_catalog_layer_registered(&self, layer_index: usize) -> bool {
        self.inner
            .sparse_expert_host_catalog_layer_registered(layer_index)
    }

    fn sparse_expert_host_catalog_layer_resolved(&self, layer_index: usize) -> bool {
        self.inner
            .sparse_expert_host_catalog_layer_resolved(layer_index)
    }

    fn sparse_moe_layer_device_lease_supported(&self, layer_index: usize) -> bool {
        self.inner
            .sparse_moe_layer_device_lease_supported(layer_index)
    }

    fn register_sparse_expert_host_catalog_layer(
        &self,
        layer_index: usize,
        layer_count: usize,
        expert_count: usize,
        expert_sources: &[PackedSparseExpertWeights<'_>],
        intermediate_size: usize,
        geometry: PleGeometry,
    ) -> Result<bool, String> {
        self.inner.register_sparse_expert_host_catalog_layer(
            layer_index,
            layer_count,
            expert_count,
            expert_sources,
            intermediate_size,
            geometry,
        )
    }

    fn supports_cross_layer_device_state(&self) -> bool {
        self.aggregate_lease_enabled && self.inner.supports_cross_layer_device_state()
    }

    fn supports_cross_layer_device_state_for_rows(&self, token_count: usize) -> bool {
        if token_count == 1 {
            self.inner
                .supports_cross_layer_device_state_for_rows(token_count)
        } else {
            self.supports_cross_layer_device_state()
        }
    }

    fn replay_completed_layer_span(
        &self,
        device_layer_state: u64,
        model_layer_index: usize,
        runtime_layer_index: usize,
        token_count: usize,
        states: &mut [LayerSequenceState],
    ) -> Result<Option<PackedLinearLayerSpanCompletion>, String> {
        self.inner.replay_completed_layer_span(
            device_layer_state,
            model_layer_index,
            runtime_layer_index,
            token_count,
            states,
        )
    }

    fn terminal_device_state_for_rows(&self, token_count: usize) -> bool {
        if token_count == 1 {
            self.inner.terminal_device_state_for_rows(token_count)
        } else {
            self.aggregate_lease_enabled && self.inner.terminal_device_state_for_rows(1)
        }
    }

    fn supports_ple_device_state_for_rows(&self, token_count: usize) -> bool {
        self.aggregate_lease_enabled && self.inner.supports_ple_device_state_for_rows(token_count)
    }

    fn ple_layer_device_state(
        &self,
        device_layer_state: u64,
        embeddings: &[f32],
        token_count: usize,
        weights: PleWeights<'_>,
        geometry: PleGeometry,
        state: &mut PleConvolutionState,
    ) -> Result<Option<u64>, String> {
        if !self.supports_ple_device_state_for_rows(token_count) {
            return Ok(None);
        }
        let input_state = if token_count > 1 {
            self.collapse_aggregate_state_for_batched_input(device_layer_state, token_count)?
        } else {
            device_layer_state
        };
        self.inner
            .ple_layer_device_state(
                input_state,
                embeddings,
                token_count,
                weights,
                geometry,
                state,
            )?
            .map(Some)
            .ok_or_else(|| "row_exact_ple_device_state_unavailable".to_string())
    }

    fn predict_cross_layer_expert_prefetch(
        &self,
        current_layer_index: usize,
        token_count: usize,
        experts_per_token: usize,
        expert_indices: &[usize],
    ) -> Result<Option<CrossLayerExpertPrefetchPrediction>, String> {
        self.inner.predict_cross_layer_expert_prefetch(
            current_layer_index,
            token_count,
            experts_per_token,
            expert_indices,
        )
    }

    fn prefetch_cross_layer_expert_sources(
        &self,
        prediction: &CrossLayerExpertPrefetchPrediction,
        expert_sources: &[PackedSparseExpertWeights<'_>],
        intermediate_size: usize,
        geometry: PleGeometry,
    ) -> Result<Option<CrossLayerExpertPrefetchReceipt>, String> {
        self.inner.prefetch_cross_layer_expert_sources(
            prediction,
            expert_sources,
            intermediate_size,
            geometry,
        )
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        batch: usize,
    ) -> Result<Vec<f32>, String> {
        if batch <= 1 {
            return self.inner.project(matrix, input, batch);
        }
        let expected = batch
            .checked_mul(matrix.input_dim)
            .ok_or_else(|| "row_exact_projection_input_overflow".to_string())?;
        if input.len() != expected {
            return Err(format!(
                "row_exact_projection_input_length:{}:{expected}",
                input.len()
            ));
        }
        if self.wide_packed_projection_enabled
            || ((self.wide_bf16_projection_enabled || self.wide_bf16_gated_residual_enabled)
                && matrix.format == PackedFormat::Bf16)
        {
            return self.inner.project(matrix, input, batch);
        }
        let mut output = Vec::with_capacity(
            batch
                .checked_mul(matrix.output_dim)
                .ok_or_else(|| "row_exact_projection_output_overflow".to_string())?,
        );
        for row in input.chunks_exact(matrix.input_dim) {
            output.extend(self.inner.project(matrix, row, 1)?);
        }
        Ok(output)
    }

    fn project_topk(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        batch: usize,
        top_k: usize,
    ) -> Result<Option<PackedTopKOutputs>, String> {
        self.inner.project_topk(matrix, input, batch, top_k)
    }

    fn gated_residual_boundary(
        &self,
        hyper_input: &[f32],
        token_count: usize,
        low_rank: usize,
        weights: GatedResidualWeights<'_>,
        geometry: PleGeometry,
    ) -> Result<Option<GatedResidualBoundaryOutputs>, String> {
        if token_count <= 1 {
            return self.inner.gated_residual_boundary(
                hyper_input,
                token_count,
                low_rank,
                weights,
                geometry,
            );
        }
        if self.wide_bf16_gated_residual_enabled {
            return self.inner.gated_residual_boundary(
                hyper_input,
                token_count,
                low_rank,
                weights,
                geometry,
            );
        }
        let width = geometry
            .hidden_size
            .checked_mul(geometry.hc_count)
            .ok_or_else(|| "row_exact_gated_residual_width_overflow".to_string())?;
        let mut mixed_input = Vec::with_capacity(hyper_input.len());
        let mut injection_weights = Vec::with_capacity(token_count * geometry.hc_count);
        for row in hyper_input.chunks_exact(width) {
            let Some(output) = self
                .inner
                .gated_residual_boundary(row, 1, low_rank, weights, geometry)?
            else {
                return Ok(None);
            };
            mixed_input.extend(output.mixed_input);
            injection_weights.extend(output.injection_weights);
        }
        Ok(Some(GatedResidualBoundaryOutputs {
            mixed_input,
            injection_weights,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_linear_attention_projections(
        &self,
        hyper_input: &[f32],
        token_count: usize,
        low_rank: usize,
        hyper_weights: GatedResidualWeights<'_>,
        qkv_dim: usize,
        value_dim: usize,
        state_heads: usize,
        projection_weights: PackedLinearAttentionProjectionWeights<'_>,
        geometry: PleGeometry,
    ) -> Result<Option<GatedLinearAttentionProjectionOutputs>, String> {
        if token_count <= 1 {
            return self.inner.gated_linear_attention_projections(
                hyper_input,
                token_count,
                low_rank,
                hyper_weights,
                qkv_dim,
                value_dim,
                state_heads,
                projection_weights,
                geometry,
            );
        }
        let width = geometry
            .hidden_size
            .checked_mul(geometry.hc_count)
            .ok_or_else(|| "row_exact_linear_projection_width_overflow".to_string())?;
        let mut injection_weights = Vec::with_capacity(token_count * geometry.hc_count);
        let mut projections = LinearAttentionProjectionOutputs {
            qkv: Vec::with_capacity(token_count * qkv_dim),
            z: Vec::with_capacity(token_count * value_dim),
            beta: Vec::with_capacity(token_count * state_heads),
            alpha: Vec::with_capacity(token_count * state_heads),
        };
        if self.wide_bf16_gated_residual_enabled && self.wide_packed_projection_enabled {
            if let Some(output) = self.inner.gated_linear_attention_projections(
                hyper_input,
                token_count,
                low_rank,
                hyper_weights,
                qkv_dim,
                value_dim,
                state_heads,
                projection_weights,
                geometry,
            )? {
                return Ok(Some(output));
            }
        }
        if self.wide_bf16_gated_residual_enabled {
            let entry = run_gated_residual_boundary_with_provider(
                self,
                hyper_input,
                token_count,
                low_rank,
                hyper_weights,
                geometry,
            )
            .map_err(|error| error.to_string())?;
            injection_weights = entry.injection_weights;
            projections.qkv =
                self.project(projection_weights.qkv, &entry.mixed_input, token_count)?;
            projections.z = self.project(projection_weights.z, &entry.mixed_input, token_count)?;
            projections.beta =
                self.project(projection_weights.beta, &entry.mixed_input, token_count)?;
            projections.alpha =
                self.project(projection_weights.alpha, &entry.mixed_input, token_count)?;
            return Ok(Some(GatedLinearAttentionProjectionOutputs {
                injection_weights,
                projections,
            }));
        }
        if self.batched_projection_enabled {
            let mut mixed_input = Vec::with_capacity(token_count * geometry.hidden_size);
            for row in hyper_input.chunks_exact(width) {
                let Some(output) = self.inner.gated_residual_boundary(
                    row,
                    1,
                    low_rank,
                    hyper_weights,
                    geometry,
                )?
                else {
                    return Ok(None);
                };
                injection_weights.extend(output.injection_weights);
                mixed_input.extend(output.mixed_input);
            }
            (projections.qkv, projections.z) = self.inner.project_pair(
                projection_weights.qkv,
                projection_weights.z,
                &mixed_input,
                token_count,
            )?;
            (projections.beta, projections.alpha) = self.inner.project_pair(
                projection_weights.beta,
                projection_weights.alpha,
                &mixed_input,
                token_count,
            )?;
            return Ok(Some(GatedLinearAttentionProjectionOutputs {
                injection_weights,
                projections,
            }));
        }
        for row in hyper_input.chunks_exact(width) {
            let Some(output) = self.inner.gated_linear_attention_projections(
                row,
                1,
                low_rank,
                hyper_weights,
                qkv_dim,
                value_dim,
                state_heads,
                projection_weights,
                geometry,
            )?
            else {
                return Ok(None);
            };
            injection_weights.extend(output.injection_weights);
            projections.qkv.extend(output.projections.qkv);
            projections.z.extend(output.projections.z);
            projections.beta.extend(output.projections.beta);
            projections.alpha.extend(output.projections.alpha);
        }
        Ok(Some(GatedLinearAttentionProjectionOutputs {
            injection_weights,
            projections,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_linear_attention_body(
        &self,
        layer_index: usize,
        allow_device_layer_lease: bool,
        input_device_state: Option<u64>,
        hyper_input: &[f32],
        token_count: usize,
        low_rank: usize,
        hyper_weights: GatedResidualWeights<'_>,
        qkv_dim: usize,
        value_dim: usize,
        state_heads: usize,
        projection_weights: PackedLinearAttentionProjectionWeights<'_>,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        body_weights: LinearAttentionBodyWeights<'_>,
        output_weight: PackedMatrix<'_>,
        ffn_hyper_weights: GatedResidualWeights<'_>,
        eps: f32,
        geometry: PleGeometry,
        state: &mut LinearAttentionState,
    ) -> Result<Option<GatedLinearAttentionBodyOutputs>, String> {
        if token_count <= 1 {
            return self.inner.gated_linear_attention_body(
                layer_index,
                allow_device_layer_lease,
                input_device_state,
                hyper_input,
                token_count,
                low_rank,
                hyper_weights,
                qkv_dim,
                value_dim,
                state_heads,
                projection_weights,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                body_weights,
                output_weight,
                ffn_hyper_weights,
                eps,
                geometry,
                state,
            );
        }
        if self.device_resident_linear_rows_enabled {
            let input_device_state = match input_device_state {
                Some(state_id) => {
                    Some(self.collapse_aggregate_state_for_batched_input(state_id, token_count)?)
                }
                None => None,
            };
            let use_prompt_batch_lease = self.prompt_batch_lease_rows_enabled
                && self.aggregate_lease_enabled
                && allow_device_layer_lease;
            let Some(mut output) = self.inner.gated_linear_attention_body(
                layer_index,
                use_prompt_batch_lease,
                input_device_state,
                hyper_input,
                token_count,
                low_rank,
                hyper_weights,
                qkv_dim,
                value_dim,
                state_heads,
                projection_weights,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                body_weights,
                output_weight,
                ffn_hyper_weights,
                eps,
                geometry,
                state,
            )?
            else {
                return Ok(None);
            };
            if !use_prompt_batch_lease {
                return Ok(Some(output));
            }
            let entry = output
                .attention_ffn_entry
                .as_mut()
                .ok_or_else(|| "row_exact_prompt_batch_lease_missing_ffn_entry".to_string())?;
            let batch_lease_id = entry
                .device_layer_lease
                .take()
                .ok_or_else(|| "row_exact_prompt_batch_lease_missing_device_lease".to_string())?;
            let row_leases = match self.inner.take_device_layer_lease_batch_ids(batch_lease_id) {
                Ok(Some(row_leases)) => row_leases,
                Ok(None) => {
                    self.inner.cancel_sparse_moe_layer_lease(batch_lease_id);
                    return Err("row_exact_prompt_batch_lease_not_registered".into());
                }
                Err(error) => {
                    self.inner.cancel_sparse_moe_layer_lease(batch_lease_id);
                    return Err(error);
                }
            };
            let mut row_guard = RowLeaseGuard::new(self.inner.clone(), row_leases);
            if row_guard.as_slice().len() != token_count {
                return Err("row_exact_prompt_batch_lease_row_count_mismatch".into());
            }
            let aggregate_lease = self.insert_aggregate_lease(row_guard.as_slice().to_vec())?;
            row_guard.disarm();
            entry.device_layer_lease = Some(aggregate_lease);
            return Ok(Some(output));
        }
        if self.batched_linear_body_enabled {
            if input_device_state.is_some() {
                return Err("row_exact_batched_linear_body_device_input_unsupported".into());
            }
            let entry = run_gated_linear_attention_input_projections_packed_with_provider(
                self,
                hyper_input,
                token_count,
                low_rank,
                hyper_weights,
                qkv_dim,
                value_dim,
                state_heads,
                projection_weights,
                geometry,
            )
            .map_err(|error| error.to_string())?;
            let gated_norm = self.inner.linear_attention_gated_norm(
                layer_index,
                &entry.projections,
                token_count,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                body_weights,
                eps,
                state,
            )?;
            let attention_output = run_attention_output_projection_packed_with_provider(
                self,
                &gated_norm,
                token_count,
                value_dim,
                output_weight,
                geometry,
            )
            .map_err(|error| error.to_string())?;
            let post_attention_hidden = run_hyper_connection_scatter_f32(
                hyper_input,
                &entry.injection_weights,
                &attention_output,
                token_count,
                geometry,
            )
            .map_err(|error| error.to_string())?;
            let ffn_entry = run_gated_residual_boundary_with_provider(
                self,
                &post_attention_hidden,
                token_count,
                low_rank,
                ffn_hyper_weights,
                geometry,
            )
            .map_err(|error| error.to_string())?;
            return Ok(Some(GatedLinearAttentionBodyOutputs {
                injection_weights: entry.injection_weights,
                gated_norm: Vec::new(),
                attention_output: None,
                attention_ffn_entry: Some(GatedLinearAttentionLayerEntryOutputs {
                    post_attention_hidden,
                    ffn_entry,
                    device_layer_lease: None,
                }),
                completed_layer_device_state: None,
            }));
        }
        let width = geometry
            .hidden_size
            .checked_mul(geometry.hc_count)
            .ok_or_else(|| "row_exact_linear_body_width_overflow".to_string())?;
        let input_row_states = if let Some(lease_id) = input_device_state {
            let row_states = self
                .take_aggregate_lease(lease_id)?
                .ok_or_else(|| format!("row_exact_device_state_missing:{lease_id}"))?;
            if row_states.len() != token_count {
                self.cancel_rows(row_states);
                return Err("row_exact_device_state_row_count_mismatch".into());
            }
            Some(row_states)
        } else {
            None
        };
        let mut input_row_guard =
            RowLeaseGuard::new(self.inner.clone(), input_row_states.unwrap_or_default());
        if !input_row_guard.as_slice().is_empty() && !hyper_input.is_empty() {
            return Err("row_exact_device_state_competing_host_input".into());
        }
        if input_row_guard.as_slice().is_empty() && hyper_input.len() != token_count * width {
            return Err("row_exact_linear_body_input_length_mismatch".into());
        }
        let use_aggregate_lease = self.aggregate_lease_enabled && allow_device_layer_lease;
        let mut injection_weights = Vec::with_capacity(token_count * geometry.hc_count);
        let mut post_attention_hidden = Vec::with_capacity(hyper_input.len());
        let mut ffn_mixed_input = Vec::with_capacity(token_count * geometry.hidden_size);
        let mut ffn_injection_weights = Vec::with_capacity(token_count * geometry.hc_count);
        let mut output_row_guard =
            RowLeaseGuard::new(self.inner.clone(), Vec::with_capacity(token_count));
        for row_index in 0..token_count {
            let row = if input_row_guard.as_slice().is_empty() {
                &hyper_input[row_index * width..(row_index + 1) * width]
            } else {
                &[][..]
            };
            let row_input_state = input_row_guard.as_slice().get(row_index).copied();
            let Some(output) = self.inner.gated_linear_attention_body(
                layer_index,
                use_aggregate_lease,
                row_input_state,
                row,
                1,
                low_rank,
                hyper_weights,
                qkv_dim,
                value_dim,
                state_heads,
                projection_weights,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel,
                body_weights,
                output_weight,
                ffn_hyper_weights,
                eps,
                geometry,
                state,
            )?
            else {
                return Ok(None);
            };
            if !output.gated_norm.is_empty() || output.attention_output.is_some() {
                return Err("row_exact_linear_body_unfused_output".into());
            }
            let entry = output
                .attention_ffn_entry
                .ok_or_else(|| "row_exact_linear_body_missing_ffn_entry".to_string())?;
            injection_weights.extend(output.injection_weights);
            if use_aggregate_lease {
                let row_lease = entry
                    .device_layer_lease
                    .ok_or_else(|| "row_exact_linear_body_expected_device_lease".to_string())?;
                if !entry.post_attention_hidden.is_empty()
                    || !entry.ffn_entry.injection_weights.is_empty()
                {
                    self.cancel_rows(
                        output_row_guard
                            .as_slice()
                            .iter()
                            .copied()
                            .chain(std::iter::once(row_lease)),
                    );
                    output_row_guard.disarm();
                    return Err("row_exact_device_lease_competing_host_state".into());
                }
                output_row_guard.push(row_lease);
                ffn_mixed_input.extend(entry.ffn_entry.mixed_input);
            } else {
                if entry.device_layer_lease.is_some() {
                    return Err("row_exact_linear_body_unexpected_device_lease".into());
                }
                post_attention_hidden.extend(entry.post_attention_hidden);
                ffn_mixed_input.extend(entry.ffn_entry.mixed_input);
                ffn_injection_weights.extend(entry.ffn_entry.injection_weights);
            }
        }
        let aggregate_lease = if use_aggregate_lease {
            let lease_id = self.insert_aggregate_lease(output_row_guard.as_slice().to_vec())?;
            output_row_guard.disarm();
            Some(lease_id)
        } else {
            None
        };
        input_row_guard.disarm();
        Ok(Some(GatedLinearAttentionBodyOutputs {
            injection_weights,
            gated_norm: Vec::new(),
            attention_output: None,
            attention_ffn_entry: Some(GatedLinearAttentionLayerEntryOutputs {
                post_attention_hidden,
                ffn_entry: GatedResidualBoundaryOutputs {
                    mixed_input: ffn_mixed_input,
                    injection_weights: ffn_injection_weights,
                },
                device_layer_lease: aggregate_lease,
            }),
            completed_layer_device_state: None,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn route_sparse_moe_layer_lease(
        &self,
        device_layer_lease: u64,
        runtime_layer_index: usize,
        model_layer_index: usize,
        model_layer_count: usize,
        expert_catalog_layer_index: usize,
        expert_catalog_layer_count: usize,
        token_count: usize,
        num_experts: usize,
        top_k: usize,
        normalize_top_k: bool,
        router_bf16: &[u8],
        geometry: PleGeometry,
    ) -> Result<Option<SparseRouterOutputs>, String> {
        if token_count <= 1 || !self.aggregate_lease_enabled {
            return self.inner.route_sparse_moe_layer_lease(
                device_layer_lease,
                runtime_layer_index,
                model_layer_index,
                model_layer_count,
                expert_catalog_layer_index,
                expert_catalog_layer_count,
                token_count,
                num_experts,
                top_k,
                normalize_top_k,
                router_bf16,
                geometry,
            );
        }
        let row_leases = self
            .aggregate_leases
            .lock()
            .map_err(|_| "row_exact_aggregate_leases_poisoned".to_string())?
            .get(&device_layer_lease)
            .cloned()
            .ok_or_else(|| format!("row_exact_router_aggregate_missing:{device_layer_lease}"))?;
        if row_leases.len() != token_count {
            return Err("row_exact_router_row_count_mismatch".into());
        }
        if self.batched_router_enabled {
            if let Some(routing) = self.inner.route_sparse_moe_row_batch_leases(
                &row_leases,
                runtime_layer_index,
                model_layer_index,
                model_layer_count,
                token_count,
                num_experts,
                top_k,
                normalize_top_k,
                router_bf16,
                geometry,
            )? {
                return Ok(Some(routing));
            }
        }
        let mut logits = Vec::with_capacity(token_count * num_experts);
        let mut scores = Vec::with_capacity(token_count * top_k);
        let mut expert_indices = Vec::with_capacity(token_count * top_k);
        for row_lease in row_leases {
            let row = self
                .inner
                .route_sparse_moe_layer_lease(
                    row_lease,
                    runtime_layer_index,
                    model_layer_index,
                    model_layer_count,
                    expert_catalog_layer_index,
                    expert_catalog_layer_count,
                    1,
                    num_experts,
                    top_k,
                    normalize_top_k,
                    router_bf16,
                    geometry,
                )?
                .ok_or_else(|| "row_exact_device_router_unavailable".to_string())?;
            if row.device_resident {
                return Err("row_exact_device_resident_router_requires_batched_route".into());
            }
            logits.extend(row.logits);
            scores.extend(row.scores);
            expert_indices.extend(row.expert_indices);
        }
        Ok(Some(SparseRouterOutputs {
            logits,
            scores,
            expert_indices,
            device_resident: false,
        }))
    }

    fn materialize_deferred_sparse_routing_trace(
        &self,
        token_count: usize,
        layer_count: usize,
        top_k: usize,
    ) -> Result<Option<DeferredSparseRoutingTrace>, String> {
        self.inner
            .materialize_deferred_sparse_routing_trace(token_count, layer_count, top_k)
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_sparse_moe_layer_lease(
        &self,
        device_layer_lease: u64,
        layer_index: usize,
        expert_catalog_layer_index: usize,
        expert_catalog_layer_count: usize,
        retain_device_state: bool,
        hidden_states: &[f32],
        token_count: usize,
        routing_scores: &[f32],
        expert_indices: &[usize],
        expert_sources: &[PackedSparseExpertWeights<'_>],
        shared: PackedSharedExpertWeights<'_>,
        intermediate_size: usize,
        geometry: PleGeometry,
        prompt_destination: Option<(u64, usize)>,
    ) -> Result<Option<PackedLinearLayerLeaseCompletion>, String> {
        if token_count <= 1 || !self.aggregate_lease_enabled {
            return self.inner.complete_sparse_moe_layer_lease(
                device_layer_lease,
                layer_index,
                expert_catalog_layer_index,
                expert_catalog_layer_count,
                retain_device_state,
                hidden_states,
                token_count,
                routing_scores,
                expert_indices,
                expert_sources,
                shared,
                intermediate_size,
                geometry,
                None,
            );
        }
        let row_leases = self
            .take_aggregate_lease(device_layer_lease)?
            .ok_or_else(|| format!("row_exact_moe_aggregate_missing:{device_layer_lease}"))?;
        if routing_scores.is_empty() && expert_indices.is_empty() {
            if row_leases.len() != token_count
                || (!hidden_states.is_empty()
                    && hidden_states.len() != token_count * geometry.hidden_size)
            {
                self.cancel_rows(row_leases);
                return Err("row_exact_device_grouped_moe_geometry_mismatch".into());
            }
            let mut row_lease_guard = RowLeaseGuard::new(self.inner.clone(), row_leases);
            if self.batched_moe_enabled {
                if let Some((completions, _receipt)) = self
                    .inner
                    .complete_sparse_moe_device_grouped_row_batch_leases(
                        row_lease_guard.as_slice(),
                        layer_index,
                        token_count,
                        true,
                        shared,
                        intermediate_size,
                        geometry,
                        prompt_destination,
                    )?
                {
                    if completions.len() != token_count {
                        return Err("row_exact_device_grouped_completion_count_mismatch".into());
                    }
                    row_lease_guard.disarm();
                    let mut row_states = Vec::with_capacity(token_count);
                    for completion in completions {
                        match completion {
                            PackedLinearLayerLeaseCompletion::Device(state_id) => {
                                row_states.push(state_id)
                            }
                            PackedLinearLayerLeaseCompletion::Host(_) => {
                                self.cancel_rows(row_states);
                                return Err(
                                    "row_exact_device_grouped_expected_device_completion".into()
                                );
                            }
                        }
                    }
                    if retain_device_state {
                        let state_id = self.insert_aggregate_lease(row_states)?;
                        return Ok(Some(PackedLinearLayerLeaseCompletion::Device(state_id)));
                    }
                    let collapsed_state = self
                        .inner
                        .collapse_contiguous_device_layer_states(&row_states)?;
                    let output = self
                        .inner
                        .materialize_layer_device_state(collapsed_state)?
                        .ok_or_else(|| {
                            "row_exact_device_grouped_materialize_unavailable".to_string()
                        })?;
                    return Ok(Some(PackedLinearLayerLeaseCompletion::Host(output)));
                }
            }
            return Err("row_exact_device_grouped_completion_unavailable".into());
        }
        if row_leases.len() != token_count
            || routing_scores.len() != expert_indices.len()
            || routing_scores.len() % token_count != 0
            || (!hidden_states.is_empty()
                && hidden_states.len() != token_count * geometry.hidden_size)
        {
            self.cancel_rows(row_leases);
            return Err("row_exact_moe_aggregate_geometry_mismatch".into());
        }
        let top_k = routing_scores.len() / token_count;
        let num_experts = expert_sources
            .iter()
            .map(|source| source.expert_index)
            .chain(expert_indices.iter().copied())
            .max()
            .and_then(|expert| expert.checked_add(1))
            .ok_or_else(|| "row_exact_moe_expert_domain_empty".to_string())?;
        let mut row_lease_guard = RowLeaseGuard::new(self.inner.clone(), row_leases);
        let completions = self.complete_sparse_moe_adaptive_range(
            row_lease_guard.as_slice(),
            layer_index,
            expert_catalog_layer_index,
            expert_catalog_layer_count,
            retain_device_state,
            hidden_states,
            routing_scores,
            expert_indices,
            num_experts,
            top_k,
            expert_sources,
            shared,
            intermediate_size,
            geometry,
            prompt_destination,
        )?;
        if completions.len() != token_count {
            self.cancel_moe_completions(&completions);
            return Err("row_exact_adaptive_moe_completion_count_mismatch".into());
        }
        if retain_device_state {
            if !completions
                .iter()
                .all(|completion| matches!(completion, PackedLinearLayerLeaseCompletion::Device(_)))
            {
                self.cancel_moe_completions(&completions);
                return Err("row_exact_adaptive_moe_expected_device_completion".into());
            }
            let row_states = completions
                .into_iter()
                .map(|completion| match completion {
                    PackedLinearLayerLeaseCompletion::Device(state_id) => state_id,
                    PackedLinearLayerLeaseCompletion::Host(_) => unreachable!(),
                })
                .collect::<Vec<_>>();
            row_lease_guard.disarm();
            let state_id = self.insert_aggregate_lease(row_states)?;
            Ok(Some(PackedLinearLayerLeaseCompletion::Device(state_id)))
        } else {
            if !completions
                .iter()
                .all(|completion| matches!(completion, PackedLinearLayerLeaseCompletion::Host(_)))
            {
                self.cancel_moe_completions(&completions);
                return Err("row_exact_adaptive_moe_expected_host_completion".into());
            }
            let mut host_output =
                Vec::with_capacity(token_count * geometry.hidden_size * geometry.hc_count);
            for completion in completions {
                if let PackedLinearLayerLeaseCompletion::Host(output) = completion {
                    host_output.extend(output);
                }
            }
            row_lease_guard.disarm();
            Ok(Some(PackedLinearLayerLeaseCompletion::Host(host_output)))
        }
    }

    fn materialize_layer_device_state(
        &self,
        device_layer_state: u64,
    ) -> Result<Option<Vec<f32>>, String> {
        if !self.aggregate_lease_enabled {
            return self
                .inner
                .materialize_layer_device_state(device_layer_state);
        }
        let Some(row_states) = self.take_aggregate_lease(device_layer_state)? else {
            return self
                .inner
                .materialize_layer_device_state(device_layer_state);
        };
        let collapsed_state = self
            .inner
            .collapse_contiguous_device_layer_states(&row_states)?;
        self.inner.materialize_layer_device_state(collapsed_state)
    }

    fn device_state_tail_retirement_enabled(&self) -> bool {
        self.inner.device_state_tail_retirement_enabled()
    }

    fn inspect_layer_device_first_row(&self, id: u64) -> Result<Option<Vec<f32>>, String> {
        let first_row_id = self.aggregate_leases.lock()
            .map_err(|_| "row_exact_aggregate_leases_poisoned")?
            .get(&id).and_then(|rows| rows.first()).copied().unwrap_or(id);
        self.inner.inspect_layer_device_first_row(first_row_id)
    }

    fn layer_major_prompt_device_state_enabled(&self) -> bool {
        self.aggregate_lease_enabled && self.inner.layer_major_prompt_device_state_enabled()
    }

    fn allocate_prompt_layer_state(&self, rows: usize, geometry: PleGeometry) -> Result<Option<u64>, String> {
        self.inner.allocate_prompt_layer_state(rows, geometry)
    }

    fn prompt_row_diagnostic(&self, state: u64) -> Result<Option<Vec<u64>>, String> {
        self.inner.prompt_row_diagnostic(state)
    }

    fn stage_prompt_token_rows_bf16(&self, id: u64, offset: usize, rows: usize, data: &[u8]) -> Result<bool, String> {
        self.inner.stage_prompt_token_rows_bf16(id, offset, rows, data)
    }

    fn slice_prompt_layer_state(&self, state: u64, offset: usize, rows: usize) -> Result<Option<u64>, String> {
        self.inner.slice_prompt_layer_state(state, offset, rows)
    }

    fn store_prompt_layer_state(&self, destination: u64, offset: usize, source: u64) -> Result<bool, String> {
        let source = if self.aggregate_lease_enabled {
            if let Some(rows) = self.take_aggregate_lease(source)? {
                self.inner.collapse_contiguous_device_layer_states(&rows)?
            } else { source }
        } else { source };
        let result = self.inner.store_prompt_layer_state(destination, offset, source);
        if !matches!(result, Ok(true)) { self.inner.cancel_sparse_moe_layer_lease(source); }
        result
    }

    fn begin_prompt_layer_tiles(&self, layer: usize, layers: usize, experts: usize) -> Result<(), String> {
        self.inner.begin_prompt_layer_tiles(layer, layers, experts)
    }

    fn finish_prompt_layer_tiles(&self) -> Result<(), String> { self.inner.finish_prompt_layer_tiles() }

    fn cancel_prompt_layer_tiles(&self) { self.inner.cancel_prompt_layer_tiles(); }

    fn materialize_layer_device_state_tail(&self, state: u64, keep_rows: usize)
        -> Result<Option<Vec<f32>>, String> {
        if !self.inner.device_state_tail_retirement_enabled() { return Ok(None); }
        let state = if self.aggregate_lease_enabled {
            if let Some(rows) = self.take_aggregate_lease(state)? {
                self.inner.collapse_contiguous_device_layer_states(&rows)?
            } else { state }
        } else { state };
        self.inner.materialize_layer_device_state_tail(state, keep_rows)
    }

    fn terminal_mixer_topk_layer_device_state(
        &self,
        device_layer_state: u64,
        token_count: usize,
        output_rows_to_keep: usize,
        capture_pre_terminal_hyper: bool,
        retain_pre_terminal_hyper_device_state: bool,
        low_rank: usize,
        weights: &HyperConnectionMixerWeights<'_>,
        output_head: PackedMatrix<'_>,
        top_k: usize,
        geometry: PleGeometry,
    ) -> Result<Option<PackedTerminalTopKOutputs>, String> {
        if token_count == 0 || output_rows_to_keep == 0 || output_rows_to_keep > token_count {
            return Err("row_exact_terminal_device_state_empty".into());
        }
        if retain_pre_terminal_hyper_device_state {
            if token_count != 1 || output_rows_to_keep != 1 || capture_pre_terminal_hyper {
                return Err("row_exact_retained_terminal_device_state_requires_pb1".into());
            }
            return self.inner.terminal_mixer_topk_layer_device_state(
                device_layer_state,
                token_count,
                output_rows_to_keep,
                false,
                true,
                low_rank,
                weights,
                output_head,
                top_k,
                geometry,
            );
        }
        let batch_terminal_enabled = token_count == 2
            && output_rows_to_keep == 2
            && matches!(
                std::env::var("LOKAI_QWEN4EXP_CUDA_TERMINAL_DEVICE_ISLAND_PB2_CANARY")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "1" | "true" | "yes" | "on"
            );
        if batch_terminal_enabled {
            let collapsed_state =
                self.collapse_aggregate_state_for_batched_input(device_layer_state, token_count)?;
            let output = self.inner.terminal_mixer_topk_layer_device_state(
                collapsed_state,
                token_count,
                output_rows_to_keep,
                capture_pre_terminal_hyper,
                false,
                low_rank,
                weights,
                output_head,
                top_k,
                geometry,
            )?;
            if output.is_none() {
                self.inner.cancel_sparse_moe_layer_lease(collapsed_state);
            }
            return Ok(output);
        }
        let terminal_states = if token_count == 1 {
            vec![device_layer_state]
        } else {
            let mut row_states =
                self.take_aggregate_lease(device_layer_state)?
                    .ok_or_else(|| {
                        format!("row_exact_terminal_device_state_missing:{device_layer_state}")
                    })?;
            if row_states.len() != token_count {
                self.cancel_rows(row_states);
                return Err("row_exact_terminal_device_state_row_count_mismatch".into());
            }
            let terminal_states = row_states.split_off(token_count - output_rows_to_keep);
            self.cancel_rows(row_states);
            terminal_states
        };
        let mut terminal_guard = RowLeaseGuard::new(self.inner.clone(), terminal_states);
        let mut hidden_states = Vec::new();
        let mut pre_terminal_hyper_states = Vec::new();
        let mut token_ids = Vec::with_capacity(output_rows_to_keep * top_k);
        let mut logit_values = Vec::with_capacity(output_rows_to_keep * top_k);
        for terminal_state in terminal_guard.as_slice() {
            let output = self
                .inner
                .terminal_mixer_topk_layer_device_state(
                    *terminal_state,
                    1,
                    1,
                    capture_pre_terminal_hyper,
                    false,
                    low_rank,
                    weights,
                    output_head,
                    top_k,
                    geometry,
                )?
                .ok_or_else(|| "row_exact_terminal_device_topk_unavailable".to_string())?;
            if output.topk.rows != 1 || output.topk.top_k != top_k {
                return Err("row_exact_terminal_device_topk_contract_mismatch".into());
            }
            hidden_states.extend(output.hidden_states);
            pre_terminal_hyper_states.extend(output.pre_terminal_hyper_states);
            token_ids.extend(output.topk.token_ids);
            logit_values.extend(output.topk.logit_values);
        }
        terminal_guard.disarm();
        Ok(Some(PackedTerminalTopKOutputs {
            hidden_states,
            pre_terminal_hyper_states,
            pre_terminal_hyper_device_state: None,
            topk: PackedTopKOutputs {
                token_ids,
                logit_values,
                rows: output_rows_to_keep,
                top_k,
            },
        }))
    }

    fn cancel_sparse_moe_layer_lease(&self, device_layer_lease: u64) {
        let rows = self
            .aggregate_leases
            .lock()
            .ok()
            .and_then(|mut leases| leases.remove(&device_layer_lease));
        if let Some(rows) = rows {
            self.cancel_rows(rows);
        } else {
            self.inner.cancel_sparse_moe_layer_lease(device_layer_lease);
        }
    }

    fn full_attention_device_lease_enabled(&self) -> bool {
        self.inner.full_attention_device_lease_enabled()
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_full_attention_body(
        &self,
        layer_index: usize,
        allow_device_layer_lease: bool,
        input_device_state: Option<u64>,
        hyper_input: &[f32],
        token_count: usize,
        low_rank: usize,
        hyper_weights: GatedResidualWeights<'_>,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        index_attention_heads: usize,
        index_key_value_heads: usize,
        index_head_dim: usize,
        projection_weights: PackedFullAttentionProjectionWeights<'_>,
        compression_ratio: usize,
        block_top_k: usize,
        rotary_dim: usize,
        rope_theta: f32,
        body_weights: FullAttentionBodyWeights<'_>,
        output_weight: PackedMatrix<'_>,
        ffn_hyper_weights: GatedResidualWeights<'_>,
        eps: f32,
        geometry: PleGeometry,
        state: &mut FullAttentionState,
    ) -> Result<Option<GatedLinearAttentionBodyOutputs>, String> {
        let use_prompt_batch_lease = token_count > 1
            && self.prompt_batch_lease_rows_enabled
            && self.aggregate_lease_enabled
            && allow_device_layer_lease;
        let input_device_state = if token_count > 1 {
            match input_device_state {
                Some(state_id) => {
                    Some(self.collapse_aggregate_state_for_batched_input(state_id, token_count)?)
                }
                None => None,
            }
        } else {
            input_device_state
        };
        let Some(mut output) = self.inner.gated_full_attention_body(
            layer_index,
            use_prompt_batch_lease || (token_count == 1 && allow_device_layer_lease),
            input_device_state,
            hyper_input,
            token_count,
            low_rank,
            hyper_weights,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            index_attention_heads,
            index_key_value_heads,
            index_head_dim,
            projection_weights,
            compression_ratio,
            block_top_k,
            rotary_dim,
            rope_theta,
            body_weights,
            output_weight,
            ffn_hyper_weights,
            eps,
            geometry,
            state,
        )?
        else {
            return Ok(None);
        };
        if !use_prompt_batch_lease {
            return Ok(Some(output));
        }
        let entry = output
            .attention_ffn_entry
            .as_mut()
            .ok_or_else(|| "row_exact_full_attention_batch_lease_missing_ffn_entry".to_string())?;
        let batch_lease_id = entry.device_layer_lease.take().ok_or_else(|| {
            "row_exact_full_attention_batch_lease_missing_device_lease".to_string()
        })?;
        let row_leases = match self.inner.take_device_layer_lease_batch_ids(batch_lease_id) {
            Ok(Some(row_leases)) => row_leases,
            Ok(None) => {
                self.inner.cancel_sparse_moe_layer_lease(batch_lease_id);
                return Err("row_exact_full_attention_batch_lease_not_registered".into());
            }
            Err(error) => {
                self.inner.cancel_sparse_moe_layer_lease(batch_lease_id);
                return Err(error);
            }
        };
        let mut row_guard = RowLeaseGuard::new(self.inner.clone(), row_leases);
        if row_guard.as_slice().len() != token_count {
            return Err("row_exact_full_attention_batch_lease_row_count_mismatch".into());
        }
        let aggregate_lease = self.insert_aggregate_lease(row_guard.as_slice().to_vec())?;
        row_guard.disarm();
        entry.device_layer_lease = Some(aggregate_lease);
        Ok(Some(output))
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_full_attention_projections(
        &self,
        hyper_input: &[f32],
        token_count: usize,
        low_rank: usize,
        hyper_weights: GatedResidualWeights<'_>,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        index_attention_heads: usize,
        index_key_value_heads: usize,
        index_head_dim: usize,
        projection_weights: PackedFullAttentionProjectionWeights<'_>,
        geometry: PleGeometry,
    ) -> Result<Option<GatedFullAttentionProjectionOutputs>, String> {
        if token_count <= 1 {
            return self.inner.gated_full_attention_projections(
                hyper_input,
                token_count,
                low_rank,
                hyper_weights,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                index_attention_heads,
                index_key_value_heads,
                index_head_dim,
                projection_weights,
                geometry,
            );
        }
        if self.batched_projection_enabled {
            return self.inner.gated_full_attention_projections(
                hyper_input,
                token_count,
                low_rank,
                hyper_weights,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                index_attention_heads,
                index_key_value_heads,
                index_head_dim,
                projection_weights,
                geometry,
            );
        }
        let width = geometry
            .hidden_size
            .checked_mul(geometry.hc_count)
            .ok_or_else(|| "row_exact_full_projection_width_overflow".to_string())?;
        let mut injection_weights = Vec::with_capacity(token_count * geometry.hc_count);
        let mut projections = FullAttentionProjectionOutputs {
            query: Vec::new(),
            gate: Vec::new(),
            key: Vec::new(),
            value: Vec::new(),
            index_query: Vec::new(),
            index_key: Vec::new(),
        };
        for row in hyper_input.chunks_exact(width) {
            let Some(output) = self.inner.gated_full_attention_projections(
                row,
                1,
                low_rank,
                hyper_weights,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                index_attention_heads,
                index_key_value_heads,
                index_head_dim,
                projection_weights,
                geometry,
            )?
            else {
                return Ok(None);
            };
            injection_weights.extend(output.injection_weights);
            projections.query.extend(output.projections.query);
            projections.gate.extend(output.projections.gate);
            projections.key.extend(output.projections.key);
            projections.value.extend(output.projections.value);
            projections
                .index_query
                .extend(output.projections.index_query);
            projections.index_key.extend(output.projections.index_key);
        }
        Ok(Some(GatedFullAttentionProjectionOutputs {
            injection_weights,
            projections,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attention_body(
        &self,
        layer_index: usize,
        projections: &FullAttentionProjectionOutputs,
        token_count: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        index_attention_heads: usize,
        index_head_dim: usize,
        compression_ratio: usize,
        block_top_k: usize,
        rotary_dim: usize,
        rope_theta: f32,
        weights: FullAttentionBodyWeights<'_>,
        eps: f32,
        state: &mut FullAttentionState,
    ) -> Result<Option<FullAttentionBodyOutputs>, String> {
        self.inner.full_attention_body(
            layer_index,
            projections,
            token_count,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            index_attention_heads,
            index_head_dim,
            compression_ratio,
            block_top_k,
            rotary_dim,
            rope_theta,
            weights,
            eps,
            state,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_sparse_moe(
        &self,
        hidden_states: &[f32],
        token_count: usize,
        routing_scores: &[f32],
        expert_indices: &[usize],
        expert_sources: &[PackedSparseExpertWeights<'_>],
        shared: PackedSharedExpertWeights<'_>,
        intermediate_size: usize,
        geometry: PleGeometry,
    ) -> Result<Option<SparseMoeOutputs>, String> {
        if token_count <= 1 {
            return self.inner.complete_sparse_moe(
                hidden_states,
                token_count,
                routing_scores,
                expert_indices,
                expert_sources,
                shared,
                intermediate_size,
                geometry,
            );
        }
        if routing_scores.len() != expert_indices.len() || routing_scores.len() % token_count != 0 {
            return Err("row_exact_complete_moe_routing_geometry".into());
        }
        if self.batched_moe_enabled {
            if let Some(output) = self.inner.complete_sparse_moe_row_batch_host(
                hidden_states,
                token_count,
                routing_scores,
                expert_indices,
                expert_sources,
                shared,
                intermediate_size,
                geometry,
            )? {
                return Ok(Some(output));
            }
        }
        let top_k = routing_scores.len() / token_count;
        let mut routed = Vec::with_capacity(hidden_states.len());
        let mut shared_output = Vec::with_capacity(hidden_states.len());
        let mut output = Vec::with_capacity(hidden_states.len());
        for token in 0..token_count {
            let hidden =
                &hidden_states[token * geometry.hidden_size..(token + 1) * geometry.hidden_size];
            let route = token * top_k..(token + 1) * top_k;
            let Some(row) = self.inner.complete_sparse_moe(
                hidden,
                1,
                &routing_scores[route.clone()],
                &expert_indices[route],
                expert_sources,
                shared,
                intermediate_size,
                geometry,
            )?
            else {
                return Ok(None);
            };
            routed.extend(row.routed);
            shared_output.extend(row.shared);
            output.extend(row.output);
        }
        Ok(Some(SparseMoeOutputs {
            routed,
            shared: shared_output,
            output,
        }))
    }
}

fn env_enabled(name: &str) -> bool {
    std::env::var(name)
        .map(|value| value == "1")
        .unwrap_or(false)
}

fn env_positive_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
}
