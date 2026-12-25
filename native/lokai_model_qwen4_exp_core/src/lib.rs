//! Bounded architecture-owned component math for Qwen4Exp models.

pub mod executor;
pub mod image_prompt;

use lokai_quant_dispatch::{project_packed_batch, DispatchError, PackedFormat, PackedMatrix};
use lokai_quant_iq4_xs::Iq4XsError;
use lokai_quant_q2::Q2DecodeError;
use lokai_quant_q3_q5_k::KQuantError;
use lokai_quant_q4_k::Q4KError;
use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleGeometry {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub conv_kernel_size: usize,
    pub conv_dilation: usize,
    pub rms_norm_eps: f32,
}

impl PleGeometry {
    pub const QWEN38_FLASH_NEXT: Self = Self {
        hidden_size: 2560,
        hc_count: 4,
        conv_kernel_size: 4,
        conv_dilation: 3,
        rms_norm_eps: 1.0e-6,
    };

    pub fn hc_hidden_size(self) -> Option<usize> {
        self.hidden_size.checked_mul(self.hc_count)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PleWeights<'a> {
    pub key: PackedMatrix<'a>,
    pub value_bf16: &'a [u8],
    pub norm_key_f32: &'a [f32],
    pub norm_query_f32: &'a [f32],
    pub norm_conv_f32: &'a [f32],
    pub conv_f16: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct PleOutputs {
    pub key: Vec<f32>,
    pub key_normed: Vec<f32>,
    pub value: Vec<f32>,
    pub query_normed: Vec<f32>,
    pub gate: Vec<f32>,
    pub gated_value: Vec<f32>,
    pub gated_value_normed: Vec<f32>,
    pub conv: Vec<f32>,
    pub output: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PleConvolutionState {
    pub channels: usize,
    pub history_tokens: usize,
    pub history: Vec<f32>,
    pub tokens_seen: usize,
    pub provider_device_history_cookie: Option<u64>,
}

impl PleConvolutionState {
    pub fn new(geometry: PleGeometry) -> Result<Self, PleError> {
        let channels = geometry
            .hc_hidden_size()
            .ok_or(PleError::ArithmeticOverflow("PLE state width"))?;
        if geometry.conv_kernel_size == 0 || geometry.conv_dilation == 0 {
            return Err(PleError::InvalidGeometry("PLE state convolution geometry"));
        }
        let history_tokens = (geometry.conv_kernel_size - 1)
            .checked_mul(geometry.conv_dilation)
            .ok_or(PleError::ArithmeticOverflow("PLE state history"))?;
        Ok(Self {
            channels,
            history_tokens,
            history: vec![0.0; checked_product(history_tokens, channels, "PLE state length")?],
            tokens_seen: 0,
            provider_device_history_cookie: None,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GatedResidualWeights<'a> {
    pub norm_f32: &'a [f32],
    pub down_bf16: &'a [u8],
    pub up_bf16: &'a [u8],
    pub inject_bf16: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct GatedResidualOutputs {
    pub hyper_input_normed: Vec<f32>,
    pub input_mix_weight: Vec<f32>,
    pub mixed_input: Vec<f32>,
    pub injection_weights: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct GatedResidualBoundaryOutputs {
    pub mixed_input: Vec<f32>,
    pub injection_weights: Vec<f32>,
}

#[derive(Debug)]
pub struct HyperConnectionMixerWeights<'a> {
    pub norm_f32: &'a [f32],
    pub down_bf16: &'a [u8],
    pub up_bf16: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct HyperConnectionMixerOutputs {
    pub hyper_input_normed: Vec<f32>,
    pub input_mix_weight: Vec<f32>,
    pub mixed_input: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct MtpPreFcWeights<'a> {
    pub embedding_norm_f32: &'a [f32],
    pub hidden_norm_f32: &'a [f32],
    pub embedding_projection: PackedMatrix<'a>,
    pub hidden_projection: PackedMatrix<'a>,
}

#[derive(Debug, Clone)]
pub struct MtpPreFcOutputs {
    pub hyper_states: Vec<f32>,
}

#[derive(Debug)]
pub struct LinearAttentionProjectionWeights<'a> {
    pub qkv_iq4_xs: &'a [u8],
    pub z_iq4_xs: &'a [u8],
    pub beta_bf16: &'a [u8],
    pub alpha_bf16: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
pub struct PackedLinearAttentionProjectionWeights<'a> {
    pub qkv: PackedMatrix<'a>,
    pub z: PackedMatrix<'a>,
    pub beta: PackedMatrix<'a>,
    pub alpha: PackedMatrix<'a>,
}

#[derive(Debug, Clone)]
pub struct LinearAttentionProjectionOutputs {
    pub qkv: Vec<f32>,
    pub z: Vec<f32>,
    pub beta: Vec<f32>,
    pub alpha: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct GatedLinearAttentionProjectionOutputs {
    pub injection_weights: Vec<f32>,
    pub projections: LinearAttentionProjectionOutputs,
}

#[derive(Debug, Clone)]
pub struct GatedLinearAttentionBodyOutputs {
    pub injection_weights: Vec<f32>,
    pub gated_norm: Vec<f32>,
    pub attention_output: Option<Vec<f32>>,
    pub attention_ffn_entry: Option<GatedLinearAttentionLayerEntryOutputs>,
    /// A complete attention/router/MoE/residual layer graph already produced
    /// this device state, so the executor must skip the ordinary router and
    /// MoE path for this layer.
    pub completed_layer_device_state: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct GatedLinearAttentionLayerEntryOutputs {
    pub post_attention_hidden: Vec<f32>,
    pub ffn_entry: GatedResidualBoundaryOutputs,
    pub device_layer_lease: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PackedLinearLayerLeaseCompletion {
    Host(Vec<f32>),
    Device(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedLinearLayerSpanCompletion {
    pub device_layer_state: u64,
    pub layer_count: usize,
}

#[derive(Debug)]
pub struct FullAttentionProjectionWeights<'a> {
    pub query_q2_0: &'a [u8],
    pub key_q3_k: &'a [u8],
    pub value_q5_k: &'a [u8],
    pub index_query_bf16: &'a [u8],
    pub index_key_bf16: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
pub struct PackedFullAttentionProjectionWeights<'a> {
    pub query_gate: PackedMatrix<'a>,
    pub key: PackedMatrix<'a>,
    pub value: PackedMatrix<'a>,
    pub index_query: PackedMatrix<'a>,
    pub index_key: PackedMatrix<'a>,
}

#[derive(Debug, Clone)]
pub struct FullAttentionProjectionOutputs {
    pub query: Vec<f32>,
    pub gate: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub index_query: Vec<f32>,
    pub index_key: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct GatedFullAttentionProjectionOutputs {
    pub injection_weights: Vec<f32>,
    pub projections: FullAttentionProjectionOutputs,
}

#[derive(Debug, Clone, Copy)]
pub struct FullAttentionBodyWeights<'a> {
    pub query_norm_f32: &'a [f32],
    pub key_norm_f32: &'a [f32],
    pub index_query_norm_f32: &'a [f32],
    pub index_key_norm_f32: &'a [f32],
}

#[derive(Debug, Clone)]
pub struct FullAttentionBodyOutputs {
    pub query_rotated: Vec<f32>,
    pub key_rotated: Vec<f32>,
    pub index_query_rotated: Vec<f32>,
    pub selected_token_mask: Vec<u8>,
    pub gated_attention: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FullAttentionState {
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub index_head_dim: usize,
    pub rotary_dim: usize,
    pub key_rotated: Vec<f32>,
    pub value: Vec<f32>,
    pub index_key: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub tokens_seen: usize,
    pub provider_owned: bool,
}

impl FullAttentionState {
    pub fn new(
        num_key_value_heads: usize,
        head_dim: usize,
        index_head_dim: usize,
        rotary_dim: usize,
    ) -> Result<Self, PleError> {
        if num_key_value_heads == 0
            || head_dim == 0
            || index_head_dim == 0
            || rotary_dim == 0
            || rotary_dim > head_dim
            || rotary_dim > index_head_dim
            || rotary_dim % 2 != 0
        {
            return Err(PleError::InvalidGeometry("full attention state"));
        }
        Ok(Self {
            num_key_value_heads,
            head_dim,
            index_head_dim,
            rotary_dim,
            key_rotated: Vec::new(),
            value: Vec::new(),
            index_key: Vec::new(),
            cos: Vec::new(),
            sin: Vec::new(),
            tokens_seen: 0,
            provider_owned: false,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LinearAttentionBodyWeights<'a> {
    pub value_head_layout: LinearValueHeadLayout,
    pub conv_f32: &'a [f32],
    pub ssm_a_f32: &'a [f32],
    pub dt_bias_f32: &'a [f32],
    pub norm_f32: &'a [f32],
}

/// GGUF conversion tiles value heads; native HF checkpoints group them by key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearValueHeadLayout {
    HfGrouped,
    GgufTiled,
}

#[derive(Debug, Clone)]
pub struct LinearAttentionBodyOutputs {
    pub convolved_qkv: Vec<f32>,
    pub beta: Vec<f32>,
    pub log_decay: Vec<f32>,
    pub recurrent: Vec<f32>,
    pub gated_norm: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinearAttentionState {
    pub value_head_layout: Option<LinearValueHeadLayout>,
    pub qkv_dim: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub conv_history: Vec<f32>,
    pub recurrent_state: Vec<f32>,
    pub tokens_seen: usize,
}

impl LinearAttentionState {
    pub fn new(
        qkv_dim: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
    ) -> Result<Self, PleError> {
        if qkv_dim == 0
            || num_v_heads == 0
            || head_k_dim == 0
            || head_v_dim == 0
            || conv_kernel == 0
        {
            return Err(PleError::InvalidGeometry("linear attention state"));
        }
        let history_tokens = conv_kernel - 1;
        let state_width = checked_product(head_k_dim, head_v_dim, "linear state head width")?;
        Ok(Self {
            qkv_dim,
            value_head_layout: None,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            conv_history: vec![
                0.0;
                checked_product(history_tokens, qkv_dim, "linear convolution state")?
            ],
            recurrent_state: vec![
                0.0;
                checked_product(
                    num_v_heads,
                    state_width,
                    "linear recurrent state"
                )?
            ],
            tokens_seen: 0,
        })
    }
}

#[derive(Debug, Clone)]
pub struct SparseRouterOutputs {
    /// Full router logits when materialized; compact device routes leave this empty.
    pub logits: Vec<f32>,
    pub scores: Vec<f32>,
    pub expert_indices: Vec<usize>,
    /// Route weights and expert identities remain in a provider-owned device lease.
    pub device_resident: bool,
}

/// Compact routing evidence materialized once after device-resident layer work.
/// Each layer stores token-major, top-k-major expert identities and weights.
#[derive(Debug, Clone, PartialEq)]
pub struct DeferredSparseRoutingTraceLayer {
    pub layer_index: usize,
    pub expert_indices: Vec<usize>,
    pub scores: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeferredSparseRoutingTrace {
    pub token_count: usize,
    pub top_k: usize,
    pub layers: Vec<DeferredSparseRoutingTraceLayer>,
}

#[derive(Debug)]
pub struct SparseExpertWeights<'a> {
    pub expert_index: usize,
    pub gate_q2_0: &'a [u8],
    pub up_q2_0: &'a [u8],
    pub down_q2_0: &'a [u8],
}

#[derive(Debug)]
pub struct SharedExpertWeights<'a> {
    pub gate_q2_0: &'a [u8],
    pub up_q2_0: &'a [u8],
    pub down_q2_0: &'a [u8],
    pub output_gate_bf16: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
pub struct PackedSparseExpertWeights<'a> {
    pub expert_index: usize,
    pub gate: PackedMatrix<'a>,
    pub up: PackedMatrix<'a>,
    pub down: PackedMatrix<'a>,
}

#[derive(Debug, Clone, Copy)]
pub struct PackedSharedExpertWeights<'a> {
    pub gate: PackedMatrix<'a>,
    pub up: PackedMatrix<'a>,
    pub down: PackedMatrix<'a>,
    pub output_gate: PackedMatrix<'a>,
}

#[derive(Debug, Clone)]
pub struct SparseMoeOutputs {
    pub routed: Vec<f32>,
    pub shared: Vec<f32>,
    pub output: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct SparseSharedExpertComponents {
    pub down: Vec<f32>,
    pub gate_logits: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackedTopKOutputs {
    pub token_ids: Vec<u32>,
    pub logit_values: Vec<f32>,
    pub rows: usize,
    pub top_k: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackedTerminalTopKOutputs {
    /// Optional terminal hidden values. Top-k-only providers may leave this empty
    /// when the caller only needs the compact token selection.
    pub hidden_states: Vec<f32>,
    /// Optional raw hyper-connection state captured before the terminal mixer.
    /// MTP validation uses this to avoid materializing the full target body.
    pub pre_terminal_hyper_states: Vec<f32>,
    /// Optional provider-owned raw hyper state retained on the device. The
    /// opaque lease is consumed by `materialize_layer_device_state` or a
    /// downstream device-resident sidecar path.
    pub pre_terminal_hyper_device_state: Option<u64>,
    pub topk: PackedTopKOutputs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossLayerExpertPrefetchPrediction {
    pub target_layer_index: usize,
    pub predicted_experts: Vec<usize>,
    pub contributing_rows: usize,
    pub predicted_expert_slots: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrossLayerExpertPrefetchReceipt {
    pub requested_sources: usize,
    pub cache_hits: usize,
    pub cache_loads: usize,
    pub bypassed_sources: usize,
    pub packed_weight_bytes_uploaded: usize,
    pub async_copy_issued: bool,
    pub pending_ready_sources: usize,
    pub envelope_us: u64,
}

pub trait PackedLinearProvider: fmt::Debug {
    fn provider_id(&self) -> &'static str;

    /// Whether prompt-only allocations should be reclaimed after the final
    /// model-body row and before terminal/output-head execution.
    fn prompt_workspace_release_before_terminal_enabled(&self) -> bool {
        false
    }

    /// Reclaim prompt-only allocations while preserving model weights and
    /// sequence state. Providers that enable this boundary must synchronize
    /// any work that still references the released allocations.
    fn release_prompt_workspaces_before_terminal(&self) -> Result<usize, String> {
        Ok(0)
    }

    /// Whether this provider can resolve sparse expert payloads from a stable
    /// host-side catalog after device routing. The source mmap must outlive the
    /// provider, which is already required by the executor's packed weights.
    fn sparse_expert_host_catalog_enabled(&self) -> bool {
        false
    }

    fn sparse_expert_host_catalog_layer_registered(&self, _layer_index: usize) -> bool {
        false
    }

    /// Whether catalog registration has either succeeded or been deliberately
    /// declined for this layer. A declined catalog must use the checked sparse
    /// expert fallback rather than aborting model execution.
    fn sparse_expert_host_catalog_layer_resolved(&self, layer_index: usize) -> bool {
        self.sparse_expert_host_catalog_layer_registered(layer_index)
    }

    /// Whether this layer's resolved expert representation can complete the
    /// provider-owned attention/router/MoE lease without host materialization.
    fn sparse_moe_layer_device_lease_supported(&self, _layer_index: usize) -> bool {
        true
    }

    fn register_sparse_expert_host_catalog_layer(
        &self,
        _layer_index: usize,
        _layer_count: usize,
        _expert_count: usize,
        _expert_sources: &[PackedSparseExpertWeights<'_>],
        _intermediate_size: usize,
        _geometry: PleGeometry,
    ) -> Result<bool, String> {
        Ok(false)
    }

    fn supports_cross_layer_device_state(&self) -> bool {
        false
    }

    fn supports_cross_layer_device_state_for_rows(&self, token_count: usize) -> bool {
        token_count > 0 && self.supports_cross_layer_device_state()
    }

    /// Replay a provider-owned multi-layer program and advance every covered
    /// architecture state without re-entering the provider once per layer.
    fn replay_completed_layer_span(
        &self,
        _device_layer_state: u64,
        _model_layer_index: usize,
        _runtime_layer_index: usize,
        _token_count: usize,
        _states: &mut [executor::LayerSequenceState],
    ) -> Result<Option<PackedLinearLayerSpanCompletion>, String> {
        Ok(None)
    }

    fn terminal_device_state_for_rows(&self, _token_count: usize) -> bool {
        false
    }

    fn supports_ple_device_state_for_rows(&self, _token_count: usize) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_layer_device_state(
        &self,
        _device_layer_state: u64,
        _embeddings: &[f32],
        _token_count: usize,
        _weights: PleWeights<'_>,
        _geometry: PleGeometry,
        _state: &mut PleConvolutionState,
    ) -> Result<Option<u64>, String> {
        Ok(None)
    }

    fn predict_cross_layer_expert_prefetch(
        &self,
        _current_layer_index: usize,
        _token_count: usize,
        _experts_per_token: usize,
        _expert_indices: &[usize],
    ) -> Result<Option<CrossLayerExpertPrefetchPrediction>, String> {
        Ok(None)
    }

    fn prefetch_cross_layer_expert_sources(
        &self,
        _prediction: &CrossLayerExpertPrefetchPrediction,
        _expert_sources: &[PackedSparseExpertWeights<'_>],
        _intermediate_size: usize,
        _geometry: PleGeometry,
    ) -> Result<Option<CrossLayerExpertPrefetchReceipt>, String> {
        Ok(None)
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        batch: usize,
    ) -> Result<Vec<f32>, String>;

    fn project_topk(
        &self,
        _matrix: PackedMatrix<'_>,
        _input: &[f32],
        _batch: usize,
        _top_k: usize,
    ) -> Result<Option<PackedTopKOutputs>, String> {
        Ok(None)
    }

    fn project_pair(
        &self,
        first: PackedMatrix<'_>,
        second: PackedMatrix<'_>,
        input: &[f32],
        batch: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        Ok((
            self.project(first, input, batch)?,
            self.project(second, input, batch)?,
        ))
    }

    fn gated_ffn(
        &self,
        gate: PackedMatrix<'_>,
        up: PackedMatrix<'_>,
        down: PackedMatrix<'_>,
        input: &[f32],
        batch: usize,
    ) -> Result<Vec<f32>, String> {
        let (gate_output, up_output) = self.project_pair(gate, up, input, batch)?;
        self.project(down, &silu_product(&gate_output, &up_output), batch)
    }

    fn gated_residual_boundary(
        &self,
        _hyper_input: &[f32],
        _token_count: usize,
        _low_rank: usize,
        _weights: GatedResidualWeights<'_>,
        _geometry: PleGeometry,
    ) -> Result<Option<GatedResidualBoundaryOutputs>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_linear_attention_projections(
        &self,
        _hyper_input: &[f32],
        _token_count: usize,
        _low_rank: usize,
        _hyper_weights: GatedResidualWeights<'_>,
        _qkv_dim: usize,
        _value_dim: usize,
        _state_heads: usize,
        _projection_weights: PackedLinearAttentionProjectionWeights<'_>,
        _geometry: PleGeometry,
    ) -> Result<Option<GatedLinearAttentionProjectionOutputs>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_linear_attention_body(
        &self,
        _layer_index: usize,
        _allow_device_layer_lease: bool,
        _input_device_state: Option<u64>,
        _hyper_input: &[f32],
        _token_count: usize,
        _low_rank: usize,
        _hyper_weights: GatedResidualWeights<'_>,
        _qkv_dim: usize,
        _value_dim: usize,
        _state_heads: usize,
        _projection_weights: PackedLinearAttentionProjectionWeights<'_>,
        _num_k_heads: usize,
        _num_v_heads: usize,
        _head_k_dim: usize,
        _head_v_dim: usize,
        _conv_kernel: usize,
        _body_weights: LinearAttentionBodyWeights<'_>,
        _output_weight: PackedMatrix<'_>,
        _ffn_hyper_weights: GatedResidualWeights<'_>,
        _eps: f32,
        _geometry: PleGeometry,
        _state: &mut LinearAttentionState,
    ) -> Result<Option<GatedLinearAttentionBodyOutputs>, String> {
        Ok(None)
    }

    fn full_attention_device_lease_enabled(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_full_attention_body(
        &self,
        _layer_index: usize,
        _allow_device_layer_lease: bool,
        _input_device_state: Option<u64>,
        _hyper_input: &[f32],
        _token_count: usize,
        _low_rank: usize,
        _hyper_weights: GatedResidualWeights<'_>,
        _num_attention_heads: usize,
        _num_key_value_heads: usize,
        _head_dim: usize,
        _index_attention_heads: usize,
        _index_key_value_heads: usize,
        _index_head_dim: usize,
        _projection_weights: PackedFullAttentionProjectionWeights<'_>,
        _compression_ratio: usize,
        _block_top_k: usize,
        _rotary_dim: usize,
        _rope_theta: f32,
        _body_weights: FullAttentionBodyWeights<'_>,
        _output_weight: PackedMatrix<'_>,
        _ffn_hyper_weights: GatedResidualWeights<'_>,
        _eps: f32,
        _geometry: PleGeometry,
        _state: &mut FullAttentionState,
    ) -> Result<Option<GatedLinearAttentionBodyOutputs>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn route_sparse_moe_layer_lease(
        &self,
        _device_layer_lease: u64,
        _runtime_layer_index: usize,
        _model_layer_index: usize,
        _model_layer_count: usize,
        _expert_catalog_layer_index: usize,
        _expert_catalog_layer_count: usize,
        _token_count: usize,
        _num_experts: usize,
        _top_k: usize,
        _normalize_top_k: bool,
        _router_bf16: &[u8],
        _geometry: PleGeometry,
    ) -> Result<Option<SparseRouterOutputs>, String> {
        Ok(None)
    }

    /// Materialize routing evidence accumulated by device-resident router
    /// calls. Implementations should perform one governed completion boundary
    /// for the chunk rather than synchronizing once per model layer.
    fn materialize_deferred_sparse_routing_trace(
        &self,
        _token_count: usize,
        _layer_count: usize,
        _top_k: usize,
    ) -> Result<Option<DeferredSparseRoutingTrace>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_sparse_moe_layer_lease(
        &self,
        _device_layer_lease: u64,
        _layer_index: usize,
        _expert_catalog_layer_index: usize,
        _expert_catalog_layer_count: usize,
        _retain_device_state: bool,
        _hidden_states: &[f32],
        _token_count: usize,
        _routing_scores: &[f32],
        _expert_indices: &[usize],
        _expert_sources: &[PackedSparseExpertWeights<'_>],
        _shared: PackedSharedExpertWeights<'_>,
        _intermediate_size: usize,
        _geometry: PleGeometry,
        _prompt_destination: Option<(u64, usize)>,
    ) -> Result<Option<PackedLinearLayerLeaseCompletion>, String> {
        Ok(None)
    }

    fn materialize_layer_device_state(
        &self,
        _device_layer_state: u64,
    ) -> Result<Option<Vec<f32>>, String> {
        Ok(None)
    }

    /// Diagnostic read of the first row; the provider retains the lease.
    fn inspect_layer_device_first_row(&self, _device_layer_state: u64)
        -> Result<Option<Vec<f32>>, String> { Ok(None) }

    fn device_state_tail_retirement_enabled(&self) -> bool { false }

    fn layer_major_prompt_device_state_enabled(&self) -> bool { false }

    /// Prompt scratch, not KV: row views retain ownership of the backing slab.
    fn allocate_prompt_layer_state(&self, _rows: usize, _geometry: PleGeometry)
        -> Result<Option<u64>, String> { Ok(None) }

    fn prompt_row_diagnostic(&self, _state: u64) -> Result<Option<Vec<u64>>, String> { Ok(None) }

    /// Initialize only the requested rows; a decline leaves the host path in charge.
    fn stage_prompt_token_rows_bf16(&self, _id: u64, _offset: usize, _rows: usize, _data: &[u8])
        -> Result<bool, String> { Ok(false) }

    fn slice_prompt_layer_state(&self, _state: u64, _offset: usize, _rows: usize)
        -> Result<Option<u64>, String> { Ok(None) }

    /// On success consumes source, preserving the destination slab's identity.
    fn store_prompt_layer_state(&self, _destination: u64, _offset: usize, _source: u64)
        -> Result<bool, String> { Ok(false) }

    fn begin_prompt_layer_tiles(&self, _layer: usize, _layers: usize, _experts: usize)
        -> Result<(), String> { Ok(()) }

    fn finish_prompt_layer_tiles(&self) -> Result<(), String> { Ok(()) }

    fn cancel_prompt_layer_tiles(&self) {}

    /// Validate the entire state, retire it, and return only the requested tail.
    /// Zero rows discards unused body output without dropping finite checks.
    fn materialize_layer_device_state_tail(
        &self, _device_layer_state: u64, _keep_rows: usize,
    ) -> Result<Option<Vec<f32>>, String> { Ok(None) }

    #[allow(clippy::too_many_arguments)]
    fn terminal_mixer_topk_layer_device_state(
        &self,
        _device_layer_state: u64,
        _token_count: usize,
        _output_rows_to_keep: usize,
        _capture_pre_terminal_hyper: bool,
        _retain_pre_terminal_hyper_device_state: bool,
        _low_rank: usize,
        _weights: &HyperConnectionMixerWeights<'_>,
        _output_head: PackedMatrix<'_>,
        _top_k: usize,
        _geometry: PleGeometry,
    ) -> Result<Option<PackedTerminalTopKOutputs>, String> {
        Ok(None)
    }

    fn cancel_sparse_moe_layer_lease(&self, _device_layer_lease: u64) {}

    #[allow(clippy::too_many_arguments)]
    fn gated_full_attention_projections(
        &self,
        _hyper_input: &[f32],
        _token_count: usize,
        _low_rank: usize,
        _hyper_weights: GatedResidualWeights<'_>,
        _num_attention_heads: usize,
        _num_key_value_heads: usize,
        _head_dim: usize,
        _index_attention_heads: usize,
        _index_key_value_heads: usize,
        _index_head_dim: usize,
        _projection_weights: PackedFullAttentionProjectionWeights<'_>,
        _geometry: PleGeometry,
    ) -> Result<Option<GatedFullAttentionProjectionOutputs>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attention_body(
        &self,
        _layer_index: usize,
        _projections: &FullAttentionProjectionOutputs,
        _token_count: usize,
        _num_attention_heads: usize,
        _num_key_value_heads: usize,
        _head_dim: usize,
        _index_attention_heads: usize,
        _index_head_dim: usize,
        _compression_ratio: usize,
        _block_top_k: usize,
        _rotary_dim: usize,
        _rope_theta: f32,
        _weights: FullAttentionBodyWeights<'_>,
        _eps: f32,
        _state: &mut FullAttentionState,
    ) -> Result<Option<FullAttentionBodyOutputs>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_expert_route_outputs(
        &self,
        _hidden_states: &[f32],
        _token_count: usize,
        _expert_indices: &[usize],
        _expert_sources: &[PackedSparseExpertWeights<'_>],
        _intermediate_size: usize,
        _geometry: PleGeometry,
    ) -> Result<Option<Vec<f32>>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_expert_routed_output(
        &self,
        _hidden_states: &[f32],
        _token_count: usize,
        _routing_scores: &[f32],
        _expert_indices: &[usize],
        _expert_sources: &[PackedSparseExpertWeights<'_>],
        _intermediate_size: usize,
        _geometry: PleGeometry,
    ) -> Result<Option<Vec<f32>>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_shared_expert_components(
        &self,
        _hidden_states: &[f32],
        _token_count: usize,
        _shared: PackedSharedExpertWeights<'_>,
        _intermediate_size: usize,
        _geometry: PleGeometry,
    ) -> Result<Option<SparseSharedExpertComponents>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_sparse_moe(
        &self,
        _hidden_states: &[f32],
        _token_count: usize,
        _routing_scores: &[f32],
        _expert_indices: &[usize],
        _expert_sources: &[PackedSparseExpertWeights<'_>],
        _shared: PackedSharedExpertWeights<'_>,
        _intermediate_size: usize,
        _geometry: PleGeometry,
    ) -> Result<Option<SparseMoeOutputs>, String> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_attention_gated_norm(
        &self,
        _layer_index: usize,
        projections: &LinearAttentionProjectionOutputs,
        token_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        weights: LinearAttentionBodyWeights<'_>,
        eps: f32,
        state: &mut LinearAttentionState,
    ) -> Result<Vec<f32>, String> {
        run_linear_attention_body_stateful_f32(
            projections,
            token_count,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            weights,
            eps,
            state,
        )
        .map(|output| output.gated_norm)
        .map_err(|error| error.to_string())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReferenceCpuPackedLinearProvider;

impl PackedLinearProvider for ReferenceCpuPackedLinearProvider {
    fn provider_id(&self) -> &'static str {
        "lokai.reference.packed_linear.cpu.v1"
    }

    fn project(
        &self,
        matrix: PackedMatrix<'_>,
        input: &[f32],
        batch: usize,
    ) -> Result<Vec<f32>, String> {
        project_packed_batch(matrix, input, batch).map_err(|error| error.to_string())
    }
}

const REFERENCE_CPU_PACKED_LINEAR: ReferenceCpuPackedLinearProvider =
    ReferenceCpuPackedLinearProvider;

#[derive(Debug)]
pub enum PleError {
    EmptyShape(&'static str),
    InvalidGeometry(&'static str),
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    ArithmeticOverflow(&'static str),
    NonFiniteOutput(&'static str),
    Q2(Q2DecodeError),
    KQuant(KQuantError),
    Iq4Xs(Iq4XsError),
    Q4K(Q4KError),
    Dispatch(DispatchError),
    PackedLinearProvider(String),
}

impl fmt::Display for PleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape(field) => write!(formatter, "PLE {field} must be nonzero"),
            Self::InvalidGeometry(detail) => write!(formatter, "invalid PLE geometry: {detail}"),
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(
                formatter,
                "PLE {field} has length {actual}; expected {expected}"
            ),
            Self::ArithmeticOverflow(stage) => write!(formatter, "integer overflow during {stage}"),
            Self::NonFiniteOutput(stage) => {
                write!(formatter, "PLE {stage} produced non-finite output")
            }
            Self::Q2(error) => write!(formatter, "PLE Q2 projection failed: {error}"),
            Self::KQuant(error) => write!(formatter, "K-quant projection failed: {error}"),
            Self::Iq4Xs(error) => write!(formatter, "IQ4_XS projection failed: {error}"),
            Self::Q4K(error) => write!(formatter, "Q4_K projection failed: {error}"),
            Self::Dispatch(error) => write!(formatter, "packed projection failed: {error}"),
            Self::PackedLinearProvider(error) => {
                write!(formatter, "packed linear provider failed: {error}")
            }
        }
    }
}

impl Error for PleError {}

impl From<Q2DecodeError> for PleError {
    fn from(value: Q2DecodeError) -> Self {
        Self::Q2(value)
    }
}

impl From<KQuantError> for PleError {
    fn from(value: KQuantError) -> Self {
        Self::KQuant(value)
    }
}

impl From<Iq4XsError> for PleError {
    fn from(value: Iq4XsError) -> Self {
        Self::Iq4Xs(value)
    }
}

impl From<Q4KError> for PleError {
    fn from(value: Q4KError) -> Self {
        Self::Q4K(value)
    }
}

impl From<DispatchError> for PleError {
    fn from(value: DispatchError) -> Self {
        Self::Dispatch(value)
    }
}

pub fn run_ple_f32_prefill(
    embeddings: &[f32],
    hidden_states: &[f32],
    token_count: usize,
    weights: PleWeights<'_>,
    geometry: PleGeometry,
) -> Result<PleOutputs, PleError> {
    let mut state = PleConvolutionState::new(geometry)?;
    run_ple_f32_stateful(
        embeddings,
        hidden_states,
        token_count,
        weights,
        geometry,
        &mut state,
    )
}

pub fn run_ple_f32_stateful(
    embeddings: &[f32],
    hidden_states: &[f32],
    token_count: usize,
    weights: PleWeights<'_>,
    geometry: PleGeometry,
    state: &mut PleConvolutionState,
) -> Result<PleOutputs, PleError> {
    run_ple_f32_stateful_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        embeddings,
        hidden_states,
        token_count,
        weights,
        geometry,
        state,
    )
}

pub fn run_ple_f32_stateful_with_provider(
    provider: &dyn PackedLinearProvider,
    embeddings: &[f32],
    hidden_states: &[f32],
    token_count: usize,
    weights: PleWeights<'_>,
    geometry: PleGeometry,
    state: &mut PleConvolutionState,
) -> Result<PleOutputs, PleError> {
    if token_count == 0 {
        return Err(PleError::EmptyShape("token count"));
    }
    if geometry.hidden_size == 0 || geometry.hc_count == 0 {
        return Err(PleError::InvalidGeometry(
            "hidden size and hc count must be nonzero",
        ));
    }
    if geometry.conv_kernel_size == 0 || geometry.conv_dilation == 0 {
        return Err(PleError::InvalidGeometry(
            "convolution kernel and dilation must be nonzero",
        ));
    }
    if !geometry.rms_norm_eps.is_finite() || geometry.rms_norm_eps <= 0.0 {
        return Err(PleError::InvalidGeometry(
            "RMS epsilon must be positive and finite",
        ));
    }
    if embeddings.is_empty() || embeddings.len() % token_count != 0 {
        return Err(PleError::LengthMismatch {
            field: "embeddings",
            actual: embeddings.len(),
            expected: token_count,
        });
    }
    let embedding_dim = embeddings.len() / token_count;
    let hc_hidden_size = geometry
        .hc_hidden_size()
        .ok_or(PleError::ArithmeticOverflow("PLE hyper-connection width"))?;
    let history_tokens = (geometry.conv_kernel_size - 1)
        .checked_mul(geometry.conv_dilation)
        .ok_or(PleError::ArithmeticOverflow("PLE convolution history"))?;
    if state.channels != hc_hidden_size || state.history_tokens != history_tokens {
        return Err(PleError::InvalidGeometry("PLE convolution state geometry"));
    }
    expect_len(
        "PLE convolution state",
        state.history.len(),
        checked_product(
            history_tokens,
            hc_hidden_size,
            "PLE convolution state length",
        )?,
    )?;
    let next_tokens_seen = state
        .tokens_seen
        .checked_add(token_count)
        .ok_or(PleError::ArithmeticOverflow("PLE token position"))?;
    expect_len(
        "hidden states",
        hidden_states.len(),
        checked_product(token_count, hc_hidden_size, "PLE hidden-state length")?,
    )?;
    expect_len("norm key", weights.norm_key_f32.len(), hc_hidden_size)?;
    expect_len("norm query", weights.norm_query_f32.len(), hc_hidden_size)?;
    expect_len("norm conv", weights.norm_conv_f32.len(), hc_hidden_size)?;
    expect_len(
        "value BF16 bytes",
        weights.value_bf16.len(),
        checked_product(
            checked_product(geometry.hidden_size, embedding_dim, "PLE value elements")?,
            2,
            "PLE value bytes",
        )?,
    )?;
    expect_len(
        "convolution F16 bytes",
        weights.conv_f16.len(),
        checked_product(
            checked_product(
                hc_hidden_size,
                geometry.conv_kernel_size,
                "PLE convolution elements",
            )?,
            2,
            "PLE convolution bytes",
        )?,
    )?;

    let key = project_packed_checked_with(
        provider,
        "PLE key projection",
        weights.key,
        embeddings,
        token_count,
        embedding_dim,
        hc_hidden_size,
    )?;
    let value = project_packed_checked_with(
        provider,
        "PLE value projection",
        PackedMatrix {
            format: PackedFormat::Bf16,
            payload: weights.value_bf16,
            input_dim: embedding_dim,
            output_dim: geometry.hidden_size,
        },
        embeddings,
        token_count,
        embedding_dim,
        geometry.hidden_size,
    )?;
    let key_normed = grouped_rms_norm(
        &key,
        weights.norm_key_f32,
        token_count,
        geometry.hidden_size,
        geometry.hc_count,
        geometry.rms_norm_eps,
    )?;
    let query_normed = grouped_rms_norm(
        hidden_states,
        weights.norm_query_f32,
        token_count,
        geometry.hidden_size,
        geometry.hc_count,
        geometry.rms_norm_eps,
    )?;

    let mut gate =
        vec![0.0f32; checked_product(token_count, geometry.hc_count, "PLE gate length")?];
    let mut gated_value =
        vec![0.0f32; checked_product(token_count, hc_hidden_size, "PLE gated length")?];
    let hidden_scale = (geometry.hidden_size as f32).sqrt();
    for token in 0..token_count {
        for stream in 0..geometry.hc_count {
            let stream_base = token * hc_hidden_size + stream * geometry.hidden_size;
            let mut dot = 0.0f32;
            for index in 0..geometry.hidden_size {
                dot += key_normed[stream_base + index] * query_normed[stream_base + index];
            }
            let raw_gate = dot / hidden_scale;
            let signed_root = raw_gate.abs().max(1.0e-6).sqrt() * raw_gate.signum();
            let probability = 1.0f32 / (1.0f32 + (-signed_root).exp());
            gate[token * geometry.hc_count + stream] = probability;
            let value_base = token * geometry.hidden_size;
            for index in 0..geometry.hidden_size {
                gated_value[stream_base + index] = value[value_base + index] * probability;
            }
        }
    }

    let gated_value_normed = grouped_rms_norm(
        &gated_value,
        weights.norm_conv_f32,
        token_count,
        geometry.hidden_size,
        geometry.hc_count,
        geometry.rms_norm_eps,
    )?;
    let (conv, next_history) = dilated_depthwise_conv_silu_stateful(
        &gated_value_normed,
        weights.conv_f16,
        token_count,
        hc_hidden_size,
        geometry.conv_kernel_size,
        geometry.conv_dilation,
        &state.history,
    )?;
    let output: Vec<f32> = gated_value
        .iter()
        .zip(&conv)
        .map(|(left, right)| left + right)
        .collect();

    for (stage, values) in [
        ("key projection", key.as_slice()),
        ("value projection", value.as_slice()),
        ("key norm", key_normed.as_slice()),
        ("query norm", query_normed.as_slice()),
        ("gate", gate.as_slice()),
        ("gated value", gated_value.as_slice()),
        ("convolution norm", gated_value_normed.as_slice()),
        ("convolution", conv.as_slice()),
        ("output", output.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }

    state.history = next_history;
    state.tokens_seen = next_tokens_seen;

    Ok(PleOutputs {
        key,
        key_normed,
        value,
        query_normed,
        gate,
        gated_value,
        gated_value_normed,
        conv,
        output,
    })
}

fn project_packed_checked_with(
    provider: &dyn PackedLinearProvider,
    stage: &'static str,
    matrix: PackedMatrix<'_>,
    input: &[f32],
    batch: usize,
    expected_input_dim: usize,
    expected_output_dim: usize,
) -> Result<Vec<f32>, PleError> {
    if matrix.input_dim != expected_input_dim || matrix.output_dim != expected_output_dim {
        return Err(PleError::InvalidGeometry(stage));
    }
    provider
        .project(matrix, input, batch)
        .map_err(PleError::PackedLinearProvider)
}

#[allow(clippy::too_many_arguments)]
fn project_packed_pair_checked_with(
    provider: &dyn PackedLinearProvider,
    first_stage: &'static str,
    first: PackedMatrix<'_>,
    first_output_dim: usize,
    second_stage: &'static str,
    second: PackedMatrix<'_>,
    second_output_dim: usize,
    input: &[f32],
    batch: usize,
    expected_input_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), PleError> {
    if first.input_dim != expected_input_dim || first.output_dim != first_output_dim {
        return Err(PleError::InvalidGeometry(first_stage));
    }
    if second.input_dim != expected_input_dim || second.output_dim != second_output_dim {
        return Err(PleError::InvalidGeometry(second_stage));
    }
    provider
        .project_pair(first, second, input, batch)
        .map_err(PleError::PackedLinearProvider)
}

#[allow(clippy::too_many_arguments)]
fn gated_ffn_checked_with(
    provider: &dyn PackedLinearProvider,
    stage: &'static str,
    gate: PackedMatrix<'_>,
    up: PackedMatrix<'_>,
    down: PackedMatrix<'_>,
    input: &[f32],
    batch: usize,
    expected_input_dim: usize,
    intermediate_size: usize,
    expected_output_dim: usize,
) -> Result<Vec<f32>, PleError> {
    if gate.input_dim != expected_input_dim
        || gate.output_dim != intermediate_size
        || up.input_dim != expected_input_dim
        || up.output_dim != intermediate_size
        || down.input_dim != intermediate_size
        || down.output_dim != expected_output_dim
    {
        return Err(PleError::InvalidGeometry(stage));
    }
    provider
        .gated_ffn(gate, up, down, input, batch)
        .map_err(PleError::PackedLinearProvider)
}

fn grouped_rms_norm(
    input: &[f32],
    weight: &[f32],
    batch: usize,
    group_size: usize,
    group_count: usize,
    eps: f32,
) -> Result<Vec<f32>, PleError> {
    let width = checked_product(group_size, group_count, "PLE RMS width")?;
    expect_len(
        "RMS input",
        input.len(),
        checked_product(batch, width, "PLE RMS input length")?,
    )?;
    expect_len("RMS weight", weight.len(), width)?;
    let mut output = vec![0.0f32; input.len()];
    for batch_index in 0..batch {
        for group in 0..group_count {
            let base = batch_index * width + group * group_size;
            let mut square_sum = 0.0f32;
            for index in 0..group_size {
                let value = input[base + index];
                square_sum += value * value;
            }
            let inverse_rms = 1.0f32 / (square_sum / group_size as f32 + eps).sqrt();
            for index in 0..group_size {
                output[base + index] =
                    input[base + index] * inverse_rms * weight[group * group_size + index];
            }
        }
    }
    Ok(output)
}

fn effective_rms_norm_rows(
    input: &[f32],
    weight: &[f32],
    row_count: usize,
    row_dim: usize,
    eps: f32,
) -> Result<Vec<f32>, PleError> {
    expect_len(
        "effective RMS input",
        input.len(),
        checked_product(row_count, row_dim, "effective RMS input length")?,
    )?;
    expect_len("effective RMS weight", weight.len(), row_dim)?;
    let mut output = vec![0.0f32; input.len()];
    for row in 0..row_count {
        let base = row * row_dim;
        let square_sum = input[base..base + row_dim]
            .iter()
            .fold(0.0f32, |sum, value| sum + value * value);
        let inverse_rms = 1.0f32 / (square_sum / row_dim as f32 + eps).sqrt();
        for dim in 0..row_dim {
            output[base + dim] = input[base + dim] * inverse_rms * weight[dim];
        }
    }
    Ok(output)
}

/// Compose the Flash Next MTP one-layer input from the target-selected token
/// embedding and the target model's pre-terminal hyper residual. Projection
/// work is delegated to the active packed provider so the same quant kernels
/// and weight residency policy remain in force.
pub fn run_mtp_prefc_with_provider(
    provider: &dyn PackedLinearProvider,
    token_embeddings: &[f32],
    target_hyper_states: &[f32],
    token_count: usize,
    weights: MtpPreFcWeights<'_>,
    geometry: PleGeometry,
) -> Result<MtpPreFcOutputs, PleError> {
    if token_count == 0 {
        return Err(PleError::InvalidGeometry("MTP pre-FC token count"));
    }
    let hidden = geometry.hidden_size;
    let hyper = geometry
        .hc_hidden_size()
        .ok_or(PleError::ArithmeticOverflow("MTP pre-FC hyper width"))?;
    expect_len(
        "MTP pre-FC embeddings",
        token_embeddings.len(),
        checked_product(token_count, hidden, "MTP pre-FC embedding length")?,
    )?;
    expect_len(
        "MTP pre-FC target hyper states",
        target_hyper_states.len(),
        checked_product(token_count, hyper, "MTP pre-FC target length")?,
    )?;
    if weights.embedding_projection.input_dim != hidden
        || weights.embedding_projection.output_dim != hidden
        || weights.hidden_projection.input_dim != hidden
        || weights.hidden_projection.output_dim != hidden
    {
        return Err(PleError::InvalidGeometry("MTP pre-FC projection shape"));
    }

    let normalized_embeddings = effective_rms_norm_rows(
        token_embeddings,
        weights.embedding_norm_f32,
        token_count,
        hidden,
        geometry.rms_norm_eps,
    )?;
    let normalized_hidden = effective_rms_norm_rows(
        target_hyper_states,
        weights.hidden_norm_f32,
        token_count,
        hyper,
        geometry.rms_norm_eps,
    )?;
    let projected_embeddings = provider
        .project(
            weights.embedding_projection,
            &normalized_embeddings,
            token_count,
        )
        .map_err(PleError::PackedLinearProvider)?;
    let projected_hidden = provider
        .project(
            weights.hidden_projection,
            &normalized_hidden,
            token_count
                .checked_mul(geometry.hc_count)
                .ok_or(PleError::ArithmeticOverflow("MTP pre-FC hidden rows"))?,
        )
        .map_err(PleError::PackedLinearProvider)?;
    expect_len(
        "MTP pre-FC projected embeddings",
        projected_embeddings.len(),
        checked_product(token_count, hidden, "MTP pre-FC projected embedding length")?,
    )?;
    expect_len(
        "MTP pre-FC projected hidden",
        projected_hidden.len(),
        checked_product(token_count, hyper, "MTP pre-FC projected hidden length")?,
    )?;

    let mut hyper_states = projected_hidden;
    for token in 0..token_count {
        let embedding = &projected_embeddings[token * hidden..(token + 1) * hidden];
        for stream in 0..geometry.hc_count {
            let start = token * hyper + stream * hidden;
            for dim in 0..hidden {
                hyper_states[start + dim] += embedding[dim];
            }
        }
    }
    if hyper_states.iter().any(|value| !value.is_finite()) {
        return Err(PleError::NonFiniteOutput("MTP pre-FC hyper states"));
    }
    Ok(MtpPreFcOutputs { hyper_states })
}

#[allow(clippy::too_many_arguments)]
fn apply_rotary_token_heads(
    input: &[f32],
    token_count: usize,
    head_count: usize,
    head_dim: usize,
    rotary_dim: usize,
    cos: &[f32],
    sin: &[f32],
) -> Result<Vec<f32>, PleError> {
    expect_len(
        "rotary input",
        input.len(),
        checked_product(
            checked_product(token_count, head_count, "rotary rows")?,
            head_dim,
            "rotary input length",
        )?,
    )?;
    expect_len(
        "rotary cosine",
        cos.len(),
        checked_product(token_count, rotary_dim, "rotary cosine length")?,
    )?;
    expect_len("rotary sine", sin.len(), cos.len())?;
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(PleError::InvalidGeometry("rotary dimension"));
    }
    let mut output = input.to_vec();
    let half = rotary_dim / 2;
    for token in 0..token_count {
        let trig_base = token * rotary_dim;
        for head in 0..head_count {
            let base = (token * head_count + head) * head_dim;
            for dim in 0..half {
                let first = input[base + dim];
                let second = input[base + half + dim];
                output[base + dim] = first * cos[trig_base + dim] - second * sin[trig_base + dim];
                output[base + half + dim] =
                    second * cos[trig_base + half + dim] + first * sin[trig_base + half + dim];
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
fn dilated_depthwise_conv_silu(
    input: &[f32],
    weights_f16: &[u8],
    token_count: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
) -> Result<Vec<f32>, PleError> {
    let history_tokens = (kernel_size - 1)
        .checked_mul(dilation)
        .ok_or(PleError::ArithmeticOverflow("PLE convolution history"))?;
    let history =
        vec![0.0; checked_product(history_tokens, channels, "PLE convolution zero state")?];
    Ok(dilated_depthwise_conv_silu_stateful(
        input,
        weights_f16,
        token_count,
        channels,
        kernel_size,
        dilation,
        &history,
    )?
    .0)
}

#[allow(clippy::too_many_arguments)]
fn dilated_depthwise_conv_silu_stateful(
    input: &[f32],
    weights_f16: &[u8],
    token_count: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    history: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), PleError> {
    expect_len(
        "convolution input",
        input.len(),
        checked_product(token_count, channels, "PLE convolution input length")?,
    )?;
    expect_len(
        "convolution weights",
        weights_f16.len(),
        checked_product(
            checked_product(channels, kernel_size, "PLE convolution weight elements")?,
            2,
            "PLE convolution weight bytes",
        )?,
    )?;
    let history_tokens = (kernel_size - 1)
        .checked_mul(dilation)
        .ok_or(PleError::ArithmeticOverflow("PLE convolution history"))?;
    expect_len(
        "PLE convolution history",
        history.len(),
        checked_product(history_tokens, channels, "PLE convolution history length")?,
    )?;
    let mut output = vec![0.0f32; input.len()];
    if channels == 0 {
        return Ok((output, Vec::new()));
    }
    // Keep each channel's tap accumulation order while exposing contiguous
    // channel work to SIMD. Immutable half weights are decoded once per call.
    let mut taps = vec![0.0f32; weights_f16.len() / 2];
    for (channel, weights) in weights_f16.chunks_exact(kernel_size * 2).enumerate() {
        for (kernel, bytes) in weights.chunks_exact(2).enumerate() {
            taps[kernel * channels + channel] = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
        }
    }
    for (token, output_row) in output.chunks_exact_mut(channels).enumerate() {
        for (kernel, weights) in taps.chunks_exact(channels).enumerate() {
            let distance = (kernel_size - 1 - kernel) * dilation;
            let (source, row) = if token >= distance {
                (input, token - distance)
            } else {
                (history, history_tokens - (distance - token))
            };
            let source = &source[row * channels..(row + 1) * channels];
            for ((sum, &value), &weight) in output_row.iter_mut().zip(source).zip(weights) {
                *sum += value * weight;
            }
        }
        for sum in output_row {
            *sum /= 1.0f32 + (-*sum).exp();
        }
    }
    let mut next_history = vec![0.0f32; history.len()];
    if history_tokens > 0 {
        if token_count >= history_tokens {
            let start = (token_count - history_tokens) * channels;
            next_history.copy_from_slice(&input[start..]);
        } else {
            let retained_tokens = history_tokens - token_count;
            next_history[..retained_tokens * channels]
                .copy_from_slice(&history[token_count * channels..]);
            next_history[retained_tokens * channels..].copy_from_slice(input);
        }
    }
    Ok((output, next_history))
}

pub fn run_gated_residual_f32(
    hyper_input: &[f32],
    token_count: usize,
    low_rank: usize,
    weights: GatedResidualWeights<'_>,
    geometry: PleGeometry,
) -> Result<GatedResidualOutputs, PleError> {
    run_gated_residual_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        hyper_input,
        token_count,
        low_rank,
        weights,
        geometry,
    )
}

pub fn run_gated_residual_with_provider(
    provider: &dyn PackedLinearProvider,
    hyper_input: &[f32],
    token_count: usize,
    low_rank: usize,
    weights: GatedResidualWeights<'_>,
    geometry: PleGeometry,
) -> Result<GatedResidualOutputs, PleError> {
    if token_count == 0 || low_rank == 0 {
        return Err(PleError::EmptyShape("gated residual shape"));
    }
    let width = geometry
        .hc_hidden_size()
        .ok_or(PleError::ArithmeticOverflow("gated residual width"))?;
    expect_len(
        "gated residual input",
        hyper_input.len(),
        checked_product(token_count, width, "gated residual input length")?,
    )?;
    expect_len("gated residual norm", weights.norm_f32.len(), width)?;
    let hyper_input_normed = grouped_rms_norm(
        hyper_input,
        weights.norm_f32,
        token_count,
        geometry.hidden_size,
        geometry.hc_count,
        geometry.rms_norm_eps,
    )?;
    let mut down = project_packed_checked_with(
        provider,
        "gated residual down projection",
        PackedMatrix {
            format: PackedFormat::Bf16,
            payload: weights.down_bf16,
            input_dim: width,
            output_dim: low_rank,
        },
        &hyper_input_normed,
        token_count,
        width,
        low_rank,
    )?;
    let hc_scale = geometry.hc_count as f32;
    for value in &mut down {
        *value /= hc_scale;
        *value /= 1.0 + (-*value).exp();
    }
    let mut input_mix_weight = project_packed_checked_with(
        provider,
        "gated residual up projection",
        PackedMatrix {
            format: PackedFormat::Bf16,
            payload: weights.up_bf16,
            input_dim: low_rank,
            output_dim: width,
        },
        &down,
        token_count,
        low_rank,
        width,
    )?;
    for value in &mut input_mix_weight {
        *value = 1.0 / (1.0 + (-*value).exp());
    }
    let mut mixed_input = vec![0.0f32; token_count * geometry.hidden_size];
    for token in 0..token_count {
        for feature in 0..geometry.hidden_size {
            let mut sum = 0.0f32;
            for stream in 0..geometry.hc_count {
                let offset = token * width + stream * geometry.hidden_size + feature;
                sum += input_mix_weight[offset] * hyper_input_normed[offset];
            }
            mixed_input[token * geometry.hidden_size + feature] = sum / hc_scale;
        }
    }
    let mut injection_weights = project_packed_checked_with(
        provider,
        "gated residual injection projection",
        PackedMatrix {
            format: PackedFormat::Bf16,
            payload: weights.inject_bf16,
            input_dim: width,
            output_dim: geometry.hc_count,
        },
        &hyper_input_normed,
        token_count,
        width,
        geometry.hc_count,
    )?;
    for value in &mut injection_weights {
        *value = 2.0 / (1.0 + (-*value / hc_scale).exp());
    }
    for (stage, values) in [
        ("gated residual norm", hyper_input_normed.as_slice()),
        ("gated residual mix", input_mix_weight.as_slice()),
        ("gated residual mixed input", mixed_input.as_slice()),
        ("gated residual injection", injection_weights.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }
    Ok(GatedResidualOutputs {
        hyper_input_normed,
        input_mix_weight,
        mixed_input,
        injection_weights,
    })
}

pub fn run_gated_residual_boundary_with_provider(
    provider: &dyn PackedLinearProvider,
    hyper_input: &[f32],
    token_count: usize,
    low_rank: usize,
    weights: GatedResidualWeights<'_>,
    geometry: PleGeometry,
) -> Result<GatedResidualBoundaryOutputs, PleError> {
    if token_count == 0 || low_rank == 0 {
        return Err(PleError::EmptyShape("gated residual boundary shape"));
    }
    let width = geometry
        .hc_hidden_size()
        .ok_or(PleError::ArithmeticOverflow(
            "gated residual boundary width",
        ))?;
    expect_len(
        "gated residual boundary input",
        hyper_input.len(),
        checked_product(token_count, width, "gated residual boundary input length")?,
    )?;
    expect_len(
        "gated residual boundary norm",
        weights.norm_f32.len(),
        width,
    )?;
    if let Some(output) = provider
        .gated_residual_boundary(hyper_input, token_count, low_rank, weights, geometry)
        .map_err(PleError::PackedLinearProvider)?
    {
        expect_len(
            "gated residual boundary mixed input",
            output.mixed_input.len(),
            checked_product(
                token_count,
                geometry.hidden_size,
                "gated residual boundary mixed input length",
            )?,
        )?;
        expect_len(
            "gated residual boundary injection",
            output.injection_weights.len(),
            checked_product(
                token_count,
                geometry.hc_count,
                "gated residual boundary injection length",
            )?,
        )?;
        if output
            .mixed_input
            .iter()
            .chain(&output.injection_weights)
            .any(|value| !value.is_finite())
        {
            return Err(PleError::NonFiniteOutput("gated residual boundary"));
        }
        return Ok(output);
    }

    let output = run_gated_residual_with_provider(
        provider,
        hyper_input,
        token_count,
        low_rank,
        weights,
        geometry,
    )?;
    Ok(GatedResidualBoundaryOutputs {
        mixed_input: output.mixed_input,
        injection_weights: output.injection_weights,
    })
}

pub fn run_hyper_connection_mixer_f32(
    hyper_input: &[f32],
    token_count: usize,
    low_rank: usize,
    weights: HyperConnectionMixerWeights<'_>,
    geometry: PleGeometry,
) -> Result<HyperConnectionMixerOutputs, PleError> {
    run_hyper_connection_mixer_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        hyper_input,
        token_count,
        low_rank,
        weights,
        geometry,
    )
}

pub fn run_hyper_connection_mixer_with_provider(
    provider: &dyn PackedLinearProvider,
    hyper_input: &[f32],
    token_count: usize,
    low_rank: usize,
    weights: HyperConnectionMixerWeights<'_>,
    geometry: PleGeometry,
) -> Result<HyperConnectionMixerOutputs, PleError> {
    if token_count == 0 || low_rank == 0 {
        return Err(PleError::EmptyShape("hyper connection mixer"));
    }
    let width = geometry
        .hc_hidden_size()
        .ok_or(PleError::ArithmeticOverflow("hyper connection mixer width"))?;
    expect_len(
        "hyper connection mixer input",
        hyper_input.len(),
        checked_product(token_count, width, "hyper connection mixer input length")?,
    )?;
    expect_len("hyper connection mixer norm", weights.norm_f32.len(), width)?;
    let hyper_input_normed = grouped_rms_norm(
        hyper_input,
        weights.norm_f32,
        token_count,
        geometry.hidden_size,
        geometry.hc_count,
        geometry.rms_norm_eps,
    )?;
    let mut down = project_packed_checked_with(
        provider,
        "terminal mixer down projection",
        PackedMatrix {
            format: PackedFormat::Bf16,
            payload: weights.down_bf16,
            input_dim: width,
            output_dim: low_rank,
        },
        &hyper_input_normed,
        token_count,
        width,
        low_rank,
    )?;
    let hc_scale = geometry.hc_count as f32;
    for value in &mut down {
        *value /= hc_scale;
        *value /= 1.0 + (-*value).exp();
    }
    let mut input_mix_weight = project_packed_checked_with(
        provider,
        "terminal mixer up projection",
        PackedMatrix {
            format: PackedFormat::Bf16,
            payload: weights.up_bf16,
            input_dim: low_rank,
            output_dim: width,
        },
        &down,
        token_count,
        low_rank,
        width,
    )?;
    for value in &mut input_mix_weight {
        *value = 1.0 / (1.0 + (-*value).exp());
    }
    let mut mixed_input = vec![0.0f32; token_count * geometry.hidden_size];
    for token in 0..token_count {
        for feature in 0..geometry.hidden_size {
            let mut sum = 0.0f32;
            for stream in 0..geometry.hc_count {
                let offset = token * width + stream * geometry.hidden_size + feature;
                sum += input_mix_weight[offset] * hyper_input_normed[offset];
            }
            mixed_input[token * geometry.hidden_size + feature] = sum / hc_scale;
        }
    }
    for (stage, values) in [
        ("terminal mixer norm", hyper_input_normed.as_slice()),
        ("terminal mixer weight", input_mix_weight.as_slice()),
        ("terminal mixer output", mixed_input.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }
    Ok(HyperConnectionMixerOutputs {
        hyper_input_normed,
        input_mix_weight,
        mixed_input,
    })
}

pub fn run_output_head_packed_f32(
    hidden_states: &[f32],
    token_count: usize,
    output_head: PackedMatrix<'_>,
    geometry: PleGeometry,
) -> Result<Vec<f32>, PleError> {
    run_output_head_packed_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        hidden_states,
        token_count,
        output_head,
        geometry,
    )
}

pub fn run_output_head_packed_with_provider(
    provider: &dyn PackedLinearProvider,
    hidden_states: &[f32],
    token_count: usize,
    output_head: PackedMatrix<'_>,
    geometry: PleGeometry,
) -> Result<Vec<f32>, PleError> {
    if token_count == 0 {
        return Err(PleError::EmptyShape("output head"));
    }
    expect_len(
        "output head input",
        hidden_states.len(),
        checked_product(
            token_count,
            geometry.hidden_size,
            "output head input length",
        )?,
    )?;
    if output_head.input_dim != geometry.hidden_size || output_head.output_dim == 0 {
        return Err(PleError::InvalidGeometry("output head geometry"));
    }
    let output = project_packed_checked_with(
        provider,
        "output head projection",
        output_head,
        hidden_states,
        token_count,
        geometry.hidden_size,
        output_head.output_dim,
    )?;
    if output.iter().any(|value| !value.is_finite()) {
        return Err(PleError::NonFiniteOutput("output head"));
    }
    Ok(output)
}

pub fn run_output_head_topk_packed_with_provider(
    provider: &dyn PackedLinearProvider,
    hidden_states: &[f32],
    token_count: usize,
    top_k: usize,
    output_head: PackedMatrix<'_>,
    geometry: PleGeometry,
) -> Result<PackedTopKOutputs, PleError> {
    if token_count == 0 || top_k == 0 {
        return Err(PleError::EmptyShape("output head top-k"));
    }
    expect_len(
        "output head top-k input",
        hidden_states.len(),
        checked_product(
            token_count,
            geometry.hidden_size,
            "output head top-k input length",
        )?,
    )?;
    if output_head.input_dim != geometry.hidden_size
        || output_head.output_dim == 0
        || top_k > output_head.output_dim
    {
        return Err(PleError::InvalidGeometry("output head top-k geometry"));
    }

    if let Some(output) = provider
        .project_topk(output_head, hidden_states, token_count, top_k)
        .map_err(PleError::PackedLinearProvider)?
    {
        validate_packed_topk(&output, token_count, top_k, output_head.output_dim)?;
        return Ok(output);
    }

    let logits = run_output_head_packed_with_provider(
        provider,
        hidden_states,
        token_count,
        output_head,
        geometry,
    )?;
    deterministic_host_topk(&logits, token_count, output_head.output_dim, top_k)
}

fn validate_packed_topk(
    output: &PackedTopKOutputs,
    rows: usize,
    top_k: usize,
    vocab_size: usize,
) -> Result<(), PleError> {
    let expected = checked_product(rows, top_k, "output head top-k result length")?;
    if output.rows != rows || output.top_k != top_k {
        return Err(PleError::InvalidGeometry(
            "output head top-k result geometry",
        ));
    }
    expect_len(
        "output head top-k token ids",
        output.token_ids.len(),
        expected,
    )?;
    expect_len(
        "output head top-k logit values",
        output.logit_values.len(),
        expected,
    )?;
    if output
        .token_ids
        .iter()
        .any(|token_id| *token_id as usize >= vocab_size)
    {
        return Err(PleError::InvalidGeometry("output head top-k token id"));
    }
    if output.logit_values.iter().any(|value| !value.is_finite()) {
        return Err(PleError::NonFiniteOutput("output head top-k"));
    }
    Ok(())
}

fn deterministic_host_topk(
    logits: &[f32],
    rows: usize,
    vocab_size: usize,
    top_k: usize,
) -> Result<PackedTopKOutputs, PleError> {
    let mut token_ids = Vec::with_capacity(rows * top_k);
    let mut logit_values = Vec::with_capacity(rows * top_k);
    for row in 0..rows {
        let start = row * vocab_size;
        let values = &logits[start..start + vocab_size];
        let mut selected = Vec::<(u32, f32)>::with_capacity(top_k);
        for (token_id, value) in values.iter().copied().enumerate() {
            if !value.is_finite() {
                return Err(PleError::NonFiniteOutput("output head top-k"));
            }
            let token_id = u32::try_from(token_id)
                .map_err(|_| PleError::InvalidGeometry("output head vocabulary exceeds u32"))?;
            let position = selected
                .iter()
                .position(|(current_id, current_value)| {
                    value > *current_value || (value == *current_value && token_id < *current_id)
                })
                .unwrap_or(selected.len());
            if position < top_k {
                selected.insert(position, (token_id, value));
                selected.truncate(top_k);
            }
        }
        for (token_id, value) in selected {
            token_ids.push(token_id);
            logit_values.push(value);
        }
    }
    let output = PackedTopKOutputs {
        token_ids,
        logit_values,
        rows,
        top_k,
    };
    validate_packed_topk(&output, rows, top_k, vocab_size)?;
    Ok(output)
}

pub fn run_linear_attention_input_projections_f32(
    mixed_input: &[f32],
    token_count: usize,
    qkv_dim: usize,
    value_dim: usize,
    state_heads: usize,
    weights: LinearAttentionProjectionWeights<'_>,
    geometry: PleGeometry,
) -> Result<LinearAttentionProjectionOutputs, PleError> {
    run_linear_attention_input_projections_packed_f32(
        mixed_input,
        token_count,
        qkv_dim,
        value_dim,
        state_heads,
        PackedLinearAttentionProjectionWeights {
            qkv: PackedMatrix {
                format: PackedFormat::Iq4Xs,
                payload: weights.qkv_iq4_xs,
                input_dim: geometry.hidden_size,
                output_dim: qkv_dim,
            },
            z: PackedMatrix {
                format: PackedFormat::Iq4Xs,
                payload: weights.z_iq4_xs,
                input_dim: geometry.hidden_size,
                output_dim: value_dim,
            },
            beta: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: weights.beta_bf16,
                input_dim: geometry.hidden_size,
                output_dim: state_heads,
            },
            alpha: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: weights.alpha_bf16,
                input_dim: geometry.hidden_size,
                output_dim: state_heads,
            },
        },
        geometry,
    )
}

pub fn run_linear_attention_input_projections_packed_f32(
    mixed_input: &[f32],
    token_count: usize,
    qkv_dim: usize,
    value_dim: usize,
    state_heads: usize,
    weights: PackedLinearAttentionProjectionWeights<'_>,
    geometry: PleGeometry,
) -> Result<LinearAttentionProjectionOutputs, PleError> {
    run_linear_attention_input_projections_packed_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        mixed_input,
        token_count,
        qkv_dim,
        value_dim,
        state_heads,
        weights,
        geometry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_linear_attention_input_projections_packed_with_provider(
    provider: &dyn PackedLinearProvider,
    mixed_input: &[f32],
    token_count: usize,
    qkv_dim: usize,
    value_dim: usize,
    state_heads: usize,
    weights: PackedLinearAttentionProjectionWeights<'_>,
    geometry: PleGeometry,
) -> Result<LinearAttentionProjectionOutputs, PleError> {
    expect_len(
        "linear attention mixed input",
        mixed_input.len(),
        checked_product(token_count, geometry.hidden_size, "linear input length")?,
    )?;
    let (qkv, z) = project_packed_pair_checked_with(
        provider,
        "linear attention qkv",
        weights.qkv,
        qkv_dim,
        "linear attention z",
        weights.z,
        value_dim,
        mixed_input,
        token_count,
        geometry.hidden_size,
    )?;
    let (beta, alpha) = project_packed_pair_checked_with(
        provider,
        "linear attention beta",
        weights.beta,
        state_heads,
        "linear attention alpha",
        weights.alpha,
        state_heads,
        mixed_input,
        token_count,
        geometry.hidden_size,
    )?;
    for (stage, values) in [
        ("linear attention qkv", qkv.as_slice()),
        ("linear attention z", z.as_slice()),
        ("linear attention beta", beta.as_slice()),
        ("linear attention alpha", alpha.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }
    Ok(LinearAttentionProjectionOutputs {
        qkv,
        z,
        beta,
        alpha,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_gated_linear_attention_input_projections_packed_with_provider(
    provider: &dyn PackedLinearProvider,
    hyper_input: &[f32],
    token_count: usize,
    low_rank: usize,
    hyper_weights: GatedResidualWeights<'_>,
    qkv_dim: usize,
    value_dim: usize,
    state_heads: usize,
    projection_weights: PackedLinearAttentionProjectionWeights<'_>,
    geometry: PleGeometry,
) -> Result<GatedLinearAttentionProjectionOutputs, PleError> {
    if token_count == 0 || low_rank == 0 || qkv_dim == 0 || value_dim == 0 || state_heads == 0 {
        return Err(PleError::EmptyShape(
            "gated linear attention input projections",
        ));
    }
    let width = geometry
        .hc_hidden_size()
        .ok_or(PleError::ArithmeticOverflow(
            "gated linear attention hyper width",
        ))?;
    expect_len(
        "gated linear attention hyper input",
        hyper_input.len(),
        checked_product(token_count, width, "gated linear attention input length")?,
    )?;
    expect_len(
        "gated linear attention norm",
        hyper_weights.norm_f32.len(),
        width,
    )?;
    for (field, matrix, output_dim) in [
        ("linear attention qkv", projection_weights.qkv, qkv_dim),
        ("linear attention z", projection_weights.z, value_dim),
        (
            "linear attention beta",
            projection_weights.beta,
            state_heads,
        ),
        (
            "linear attention alpha",
            projection_weights.alpha,
            state_heads,
        ),
    ] {
        if matrix.input_dim != geometry.hidden_size || matrix.output_dim != output_dim {
            return Err(PleError::InvalidGeometry(field));
        }
    }

    if let Some(output) = provider
        .gated_linear_attention_projections(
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
        .map_err(PleError::PackedLinearProvider)?
    {
        expect_len(
            "gated linear attention injection",
            output.injection_weights.len(),
            checked_product(
                token_count,
                geometry.hc_count,
                "gated linear attention injection length",
            )?,
        )?;
        for (stage, actual, width) in [
            (
                "linear attention qkv",
                output.projections.qkv.len(),
                qkv_dim,
            ),
            ("linear attention z", output.projections.z.len(), value_dim),
            (
                "linear attention beta",
                output.projections.beta.len(),
                state_heads,
            ),
            (
                "linear attention alpha",
                output.projections.alpha.len(),
                state_heads,
            ),
        ] {
            expect_len(
                stage,
                actual,
                checked_product(token_count, width, "gated linear projection output")?,
            )?;
        }
        if output
            .injection_weights
            .iter()
            .chain(&output.projections.qkv)
            .chain(&output.projections.z)
            .chain(&output.projections.beta)
            .chain(&output.projections.alpha)
            .any(|value| !value.is_finite())
        {
            return Err(PleError::NonFiniteOutput(
                "gated linear attention projections",
            ));
        }
        return Ok(output);
    }

    let entry = run_gated_residual_boundary_with_provider(
        provider,
        hyper_input,
        token_count,
        low_rank,
        hyper_weights,
        geometry,
    )?;
    let projections = run_linear_attention_input_projections_packed_with_provider(
        provider,
        &entry.mixed_input,
        token_count,
        qkv_dim,
        value_dim,
        state_heads,
        projection_weights,
        geometry,
    )?;
    Ok(GatedLinearAttentionProjectionOutputs {
        injection_weights: entry.injection_weights,
        projections,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_full_attention_input_projections_f32(
    mixed_input: &[f32],
    token_count: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    index_attention_heads: usize,
    index_key_value_heads: usize,
    index_head_dim: usize,
    weights: FullAttentionProjectionWeights<'_>,
    geometry: PleGeometry,
) -> Result<FullAttentionProjectionOutputs, PleError> {
    let query_dim = checked_product(num_attention_heads, head_dim, "full query width")?;
    let query_gate_dim = checked_product(query_dim, 2, "full query/gate width")?;
    let key_value_dim = checked_product(num_key_value_heads, head_dim, "full KV width")?;
    let index_query_dim =
        checked_product(index_attention_heads, index_head_dim, "index query width")?;
    let index_key_dim = checked_product(index_key_value_heads, index_head_dim, "index key width")?;
    run_full_attention_input_projections_packed_f32(
        mixed_input,
        token_count,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        index_attention_heads,
        index_key_value_heads,
        index_head_dim,
        PackedFullAttentionProjectionWeights {
            query_gate: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: weights.query_q2_0,
                input_dim: geometry.hidden_size,
                output_dim: query_gate_dim,
            },
            key: PackedMatrix {
                format: PackedFormat::Q3K,
                payload: weights.key_q3_k,
                input_dim: geometry.hidden_size,
                output_dim: key_value_dim,
            },
            value: PackedMatrix {
                format: PackedFormat::Q5K,
                payload: weights.value_q5_k,
                input_dim: geometry.hidden_size,
                output_dim: key_value_dim,
            },
            index_query: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: weights.index_query_bf16,
                input_dim: geometry.hidden_size,
                output_dim: index_query_dim,
            },
            index_key: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: weights.index_key_bf16,
                input_dim: geometry.hidden_size,
                output_dim: index_key_dim,
            },
        },
        geometry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_full_attention_input_projections_packed_f32(
    mixed_input: &[f32],
    token_count: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    index_attention_heads: usize,
    index_key_value_heads: usize,
    index_head_dim: usize,
    weights: PackedFullAttentionProjectionWeights<'_>,
    geometry: PleGeometry,
) -> Result<FullAttentionProjectionOutputs, PleError> {
    run_full_attention_input_projections_packed_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        mixed_input,
        token_count,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        index_attention_heads,
        index_key_value_heads,
        index_head_dim,
        weights,
        geometry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_full_attention_input_projections_packed_with_provider(
    provider: &dyn PackedLinearProvider,
    mixed_input: &[f32],
    token_count: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    index_attention_heads: usize,
    index_key_value_heads: usize,
    index_head_dim: usize,
    weights: PackedFullAttentionProjectionWeights<'_>,
    geometry: PleGeometry,
) -> Result<FullAttentionProjectionOutputs, PleError> {
    if token_count == 0
        || num_attention_heads == 0
        || num_key_value_heads == 0
        || head_dim == 0
        || index_attention_heads == 0
        || index_key_value_heads == 0
        || index_head_dim == 0
    {
        return Err(PleError::EmptyShape("full attention input projections"));
    }
    expect_len(
        "full attention mixed input",
        mixed_input.len(),
        checked_product(
            token_count,
            geometry.hidden_size,
            "full attention input length",
        )?,
    )?;

    let query_dim = checked_product(num_attention_heads, head_dim, "full query width")?;
    let query_gate_dim = checked_product(query_dim, 2, "full query/gate width")?;
    let key_value_dim = checked_product(num_key_value_heads, head_dim, "full KV width")?;
    let index_query_dim =
        checked_product(index_attention_heads, index_head_dim, "index query width")?;
    let index_key_dim = checked_product(index_key_value_heads, index_head_dim, "index key width")?;
    let (packed_query_gate, key) = project_packed_pair_checked_with(
        provider,
        "full attention query/gate",
        weights.query_gate,
        query_gate_dim,
        "full attention key",
        weights.key,
        key_value_dim,
        mixed_input,
        token_count,
        geometry.hidden_size,
    )?;
    let (value, index_query) = project_packed_pair_checked_with(
        provider,
        "full attention value",
        weights.value,
        key_value_dim,
        "full attention index query",
        weights.index_query,
        index_query_dim,
        mixed_input,
        token_count,
        geometry.hidden_size,
    )?;
    let index_key = project_packed_checked_with(
        provider,
        "full attention index key",
        weights.index_key,
        mixed_input,
        token_count,
        geometry.hidden_size,
        index_key_dim,
    )?;

    let mut query = vec![0.0f32; checked_product(token_count, query_dim, "query output")?];
    let mut gate = vec![0.0f32; query.len()];
    for token in 0..token_count {
        for head in 0..num_attention_heads {
            let packed_base = token * query_gate_dim + head * head_dim * 2;
            let output_base = token * query_dim + head * head_dim;
            query[output_base..output_base + head_dim]
                .copy_from_slice(&packed_query_gate[packed_base..packed_base + head_dim]);
            gate[output_base..output_base + head_dim].copy_from_slice(
                &packed_query_gate[packed_base + head_dim..packed_base + head_dim * 2],
            );
        }
    }

    for (stage, values) in [
        ("full attention query", query.as_slice()),
        ("full attention gate", gate.as_slice()),
        ("full attention key", key.as_slice()),
        ("full attention value", value.as_slice()),
        ("full attention index query", index_query.as_slice()),
        ("full attention index key", index_key.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }

    Ok(FullAttentionProjectionOutputs {
        query,
        gate,
        key,
        value,
        index_query,
        index_key,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_gated_full_attention_input_projections_packed_with_provider(
    provider: &dyn PackedLinearProvider,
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
) -> Result<GatedFullAttentionProjectionOutputs, PleError> {
    if token_count == 0
        || low_rank == 0
        || num_attention_heads == 0
        || num_key_value_heads == 0
        || head_dim == 0
        || index_attention_heads == 0
        || index_key_value_heads == 0
        || index_head_dim == 0
    {
        return Err(PleError::EmptyShape(
            "gated full attention input projections",
        ));
    }
    let width = geometry
        .hc_hidden_size()
        .ok_or(PleError::ArithmeticOverflow(
            "gated full attention hyper width",
        ))?;
    expect_len(
        "gated full attention hyper input",
        hyper_input.len(),
        checked_product(token_count, width, "gated full attention input length")?,
    )?;
    expect_len(
        "gated full attention norm",
        hyper_weights.norm_f32.len(),
        width,
    )?;
    let query_dim = checked_product(num_attention_heads, head_dim, "full query width")?;
    let query_gate_dim = checked_product(query_dim, 2, "full query/gate width")?;
    let key_value_dim = checked_product(num_key_value_heads, head_dim, "full KV width")?;
    let index_query_dim =
        checked_product(index_attention_heads, index_head_dim, "index query width")?;
    let index_key_dim = checked_product(index_key_value_heads, index_head_dim, "index key width")?;
    for (field, matrix, output_dim) in [
        (
            "full attention query/gate",
            projection_weights.query_gate,
            query_gate_dim,
        ),
        ("full attention key", projection_weights.key, key_value_dim),
        (
            "full attention value",
            projection_weights.value,
            key_value_dim,
        ),
        (
            "full attention index query",
            projection_weights.index_query,
            index_query_dim,
        ),
        (
            "full attention index key",
            projection_weights.index_key,
            index_key_dim,
        ),
    ] {
        if matrix.input_dim != geometry.hidden_size || matrix.output_dim != output_dim {
            return Err(PleError::InvalidGeometry(field));
        }
    }

    if let Some(output) = provider
        .gated_full_attention_projections(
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
        )
        .map_err(PleError::PackedLinearProvider)?
    {
        expect_len(
            "gated full attention injection",
            output.injection_weights.len(),
            checked_product(
                token_count,
                geometry.hc_count,
                "gated full attention injection length",
            )?,
        )?;
        for (stage, actual, output_dim) in [
            (
                "full attention query",
                output.projections.query.len(),
                query_dim,
            ),
            (
                "full attention gate",
                output.projections.gate.len(),
                query_dim,
            ),
            (
                "full attention key",
                output.projections.key.len(),
                key_value_dim,
            ),
            (
                "full attention value",
                output.projections.value.len(),
                key_value_dim,
            ),
            (
                "full attention index query",
                output.projections.index_query.len(),
                index_query_dim,
            ),
            (
                "full attention index key",
                output.projections.index_key.len(),
                index_key_dim,
            ),
        ] {
            expect_len(
                stage,
                actual,
                checked_product(token_count, output_dim, "gated full projection output")?,
            )?;
        }
        if output
            .injection_weights
            .iter()
            .chain(&output.projections.query)
            .chain(&output.projections.gate)
            .chain(&output.projections.key)
            .chain(&output.projections.value)
            .chain(&output.projections.index_query)
            .chain(&output.projections.index_key)
            .any(|value| !value.is_finite())
        {
            return Err(PleError::NonFiniteOutput(
                "gated full attention projections",
            ));
        }
        return Ok(output);
    }

    let entry = run_gated_residual_boundary_with_provider(
        provider,
        hyper_input,
        token_count,
        low_rank,
        hyper_weights,
        geometry,
    )?;
    let projections = run_full_attention_input_projections_packed_with_provider(
        provider,
        &entry.mixed_input,
        token_count,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        index_attention_heads,
        index_key_value_heads,
        index_head_dim,
        projection_weights,
        geometry,
    )?;
    Ok(GatedFullAttentionProjectionOutputs {
        injection_weights: entry.injection_weights,
        projections,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_full_attention_body_f32(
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
    cos: &[f32],
    sin: &[f32],
    weights: FullAttentionBodyWeights<'_>,
    eps: f32,
) -> Result<FullAttentionBodyOutputs, PleError> {
    let mut state =
        FullAttentionState::new(num_key_value_heads, head_dim, index_head_dim, rotary_dim)?;
    run_full_attention_body_stateful_f32(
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
        cos,
        sin,
        weights,
        eps,
        &mut state,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_full_attention_body_stateful_f32(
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
    cos: &[f32],
    sin: &[f32],
    weights: FullAttentionBodyWeights<'_>,
    eps: f32,
    state: &mut FullAttentionState,
) -> Result<FullAttentionBodyOutputs, PleError> {
    if state.provider_owned {
        return Err(PleError::PackedLinearProvider(
            "full_attention_provider_state_cannot_fall_back_to_host".into(),
        ));
    }
    if token_count == 0
        || num_attention_heads == 0
        || num_key_value_heads == 0
        || head_dim == 0
        || index_attention_heads == 0
        || index_head_dim == 0
        || compression_ratio == 0
        || block_top_k == 0
    {
        return Err(PleError::EmptyShape("full attention body"));
    }
    if num_attention_heads % num_key_value_heads != 0
        || rotary_dim == 0
        || rotary_dim > head_dim
        || rotary_dim > index_head_dim
        || rotary_dim % 2 != 0
    {
        return Err(PleError::InvalidGeometry("full attention head geometry"));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(PleError::InvalidGeometry("full attention RMS epsilon"));
    }
    if state.num_key_value_heads != num_key_value_heads
        || state.head_dim != head_dim
        || state.index_head_dim != index_head_dim
        || state.rotary_dim != rotary_dim
    {
        return Err(PleError::InvalidGeometry("full attention state geometry"));
    }
    let query_dim = checked_product(num_attention_heads, head_dim, "full body query width")?;
    let key_value_dim = checked_product(num_key_value_heads, head_dim, "full body KV width")?;
    let index_query_dim = checked_product(
        index_attention_heads,
        index_head_dim,
        "full body index query width",
    )?;
    expect_len(
        "full body query",
        projections.query.len(),
        checked_product(token_count, query_dim, "full body query length")?,
    )?;
    expect_len(
        "full body gate",
        projections.gate.len(),
        projections.query.len(),
    )?;
    expect_len(
        "full body key",
        projections.key.len(),
        checked_product(token_count, key_value_dim, "full body key length")?,
    )?;
    expect_len(
        "full body value",
        projections.value.len(),
        projections.key.len(),
    )?;
    expect_len(
        "full body index query",
        projections.index_query.len(),
        checked_product(token_count, index_query_dim, "full body index query length")?,
    )?;
    expect_len(
        "full body index key",
        projections.index_key.len(),
        checked_product(token_count, index_head_dim, "full body index key length")?,
    )?;
    expect_len(
        "full body query norm",
        weights.query_norm_f32.len(),
        head_dim,
    )?;
    expect_len("full body key norm", weights.key_norm_f32.len(), head_dim)?;
    expect_len(
        "full body index query norm",
        weights.index_query_norm_f32.len(),
        index_head_dim,
    )?;
    expect_len(
        "full body index key norm",
        weights.index_key_norm_f32.len(),
        index_head_dim,
    )?;
    expect_len(
        "full body cosine",
        cos.len(),
        checked_product(token_count, rotary_dim, "full body cosine length")?,
    )?;
    expect_len("full body sine", sin.len(), cos.len())?;
    expect_len(
        "full attention cached key",
        state.key_rotated.len(),
        checked_product(state.tokens_seen, key_value_dim, "cached key length")?,
    )?;
    expect_len(
        "full attention cached value",
        state.value.len(),
        checked_product(state.tokens_seen, key_value_dim, "cached value length")?,
    )?;
    expect_len(
        "full attention cached index key",
        state.index_key.len(),
        checked_product(state.tokens_seen, index_head_dim, "cached index key length")?,
    )?;
    expect_len(
        "full attention cached cosine",
        state.cos.len(),
        checked_product(state.tokens_seen, rotary_dim, "cached cosine length")?,
    )?;
    expect_len(
        "full attention cached sine",
        state.sin.len(),
        state.cos.len(),
    )?;
    let total_tokens =
        state
            .tokens_seen
            .checked_add(token_count)
            .ok_or(PleError::ArithmeticOverflow(
                "full attention token position",
            ))?;

    let query_normalized = effective_rms_norm_rows(
        &projections.query,
        weights.query_norm_f32,
        token_count * num_attention_heads,
        head_dim,
        eps,
    )?;
    let key_normalized = effective_rms_norm_rows(
        &projections.key,
        weights.key_norm_f32,
        token_count * num_key_value_heads,
        head_dim,
        eps,
    )?;
    let index_query_normalized = effective_rms_norm_rows(
        &projections.index_query,
        weights.index_query_norm_f32,
        token_count * index_attention_heads,
        index_head_dim,
        eps,
    )?;
    let query_rotated = apply_rotary_token_heads(
        &query_normalized,
        token_count,
        num_attention_heads,
        head_dim,
        rotary_dim,
        cos,
        sin,
    )?;
    let key_rotated = apply_rotary_token_heads(
        &key_normalized,
        token_count,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        cos,
        sin,
    )?;
    let index_query_rotated = apply_rotary_token_heads(
        &index_query_normalized,
        token_count,
        index_attention_heads,
        index_head_dim,
        rotary_dim,
        cos,
        sin,
    )?;

    let mut all_key_rotated = state.key_rotated.clone();
    all_key_rotated.extend_from_slice(&key_rotated);
    let mut all_value = state.value.clone();
    all_value.extend_from_slice(&projections.value);
    let mut all_index_key = state.index_key.clone();
    all_index_key.extend_from_slice(&projections.index_key);
    let mut all_cos = state.cos.clone();
    all_cos.extend_from_slice(cos);
    let mut all_sin = state.sin.clone();
    all_sin.extend_from_slice(sin);

    let mut selected_token_mask =
        vec![0u8; checked_product(token_count, total_tokens, "full attention selected mask")?];
    let index_scale = 1.0f32 / (index_head_dim as f32).sqrt();
    for query_token in 0..token_count {
        let global_query_token = state.tokens_seen + query_token;
        let visible_count = global_query_token + 1;
        let complete_blocks = visible_count / compression_ratio;
        let mut ranked_blocks = Vec::with_capacity(complete_blocks);
        for block in 0..complete_blocks {
            let token_start = block * compression_ratio;
            let mut pooled = vec![0.0f32; index_head_dim];
            for source_token in token_start..token_start + compression_ratio {
                for dim in 0..index_head_dim {
                    pooled[dim] += all_index_key[source_token * index_head_dim + dim]
                        / compression_ratio as f32;
                }
            }
            pooled = effective_rms_norm_rows(
                &pooled,
                weights.index_key_norm_f32,
                1,
                index_head_dim,
                eps,
            )?;
            let pooled_rotated = apply_rotary_token_heads(
                &pooled,
                1,
                1,
                index_head_dim,
                rotary_dim,
                &all_cos[token_start * rotary_dim..(token_start + 1) * rotary_dim],
                &all_sin[token_start * rotary_dim..(token_start + 1) * rotary_dim],
            )?;
            let mut score = 0.0f32;
            for head in 0..index_attention_heads {
                let query_base = query_token * index_query_dim + head * index_head_dim;
                let mut dot = 0.0f32;
                for dim in 0..index_head_dim {
                    dot += index_query_rotated[query_base + dim] * pooled_rotated[dim];
                }
                score += dot.max(0.0);
            }
            ranked_blocks.push((block, score * index_scale));
        }
        ranked_blocks.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        for (block, _) in ranked_blocks.into_iter().take(block_top_k) {
            let token_start = block * compression_ratio;
            for source_token in token_start..token_start + compression_ratio {
                selected_token_mask[query_token * total_tokens + source_token] = 1;
            }
        }
        for source_token in complete_blocks * compression_ratio..visible_count {
            selected_token_mask[query_token * total_tokens + source_token] = 1;
        }
    }

    let groups = num_attention_heads / num_key_value_heads;
    let attention_scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut gated_attention = vec![0.0f32; token_count * query_dim];
    let mut logits = vec![f32::NEG_INFINITY; total_tokens];
    for query_token in 0..token_count {
        for query_head in 0..num_attention_heads {
            let key_head = query_head / groups;
            let query_base = query_token * query_dim + query_head * head_dim;
            let mut maximum = f32::NEG_INFINITY;
            for source_token in 0..total_tokens {
                if selected_token_mask[query_token * total_tokens + source_token] == 0 {
                    logits[source_token] = f32::NEG_INFINITY;
                    continue;
                }
                let key_base = source_token * key_value_dim + key_head * head_dim;
                let mut score = 0.0f32;
                for dim in 0..head_dim {
                    score += query_rotated[query_base + dim] * all_key_rotated[key_base + dim];
                }
                score *= attention_scale;
                logits[source_token] = score;
                maximum = maximum.max(score);
            }
            let mut denominator = 0.0f32;
            for source_token in 0..total_tokens {
                if logits[source_token].is_finite() {
                    logits[source_token] = (logits[source_token] - maximum).exp();
                    denominator += logits[source_token];
                }
            }
            if !denominator.is_finite() || denominator <= 0.0 {
                return Err(PleError::NonFiniteOutput("full attention softmax"));
            }
            for dim in 0..head_dim {
                let mut value = 0.0f32;
                for source_token in 0..total_tokens {
                    if logits[source_token].is_finite() {
                        let value_base = source_token * key_value_dim + key_head * head_dim;
                        value += logits[source_token] / denominator * all_value[value_base + dim];
                    }
                }
                let gate = projections.gate[query_base + dim].clamp(-60.0, 60.0);
                gated_attention[query_base + dim] = value / (1.0 + (-gate).exp());
            }
        }
    }
    for (stage, values) in [
        ("full attention rotated query", query_rotated.as_slice()),
        ("full attention rotated key", key_rotated.as_slice()),
        (
            "full attention rotated index query",
            index_query_rotated.as_slice(),
        ),
        ("full attention gated output", gated_attention.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }
    state.key_rotated = all_key_rotated;
    state.value = all_value;
    state.index_key = all_index_key;
    state.cos = all_cos;
    state.sin = all_sin;
    state.tokens_seen = total_tokens;
    Ok(FullAttentionBodyOutputs {
        query_rotated,
        key_rotated,
        index_query_rotated,
        selected_token_mask,
        gated_attention,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_linear_attention_body_f32(
    projections: &LinearAttentionProjectionOutputs,
    token_count: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    conv_kernel: usize,
    weights: LinearAttentionBodyWeights<'_>,
    eps: f32,
) -> Result<LinearAttentionBodyOutputs, PleError> {
    let key_dim = checked_product(num_k_heads, head_k_dim, "linear key width")?;
    let value_dim = checked_product(num_v_heads, head_v_dim, "linear value width")?;
    let qkv_dim = key_dim
        .checked_mul(2)
        .and_then(|width| width.checked_add(value_dim))
        .ok_or(PleError::ArithmeticOverflow("linear QKV width"))?;
    let mut state =
        LinearAttentionState::new(qkv_dim, num_v_heads, head_k_dim, head_v_dim, conv_kernel)?;
    run_linear_attention_body_stateful_f32(
        projections,
        token_count,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        conv_kernel,
        weights,
        eps,
        &mut state,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_linear_attention_body_stateful_f32(
    projections: &LinearAttentionProjectionOutputs,
    token_count: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    conv_kernel: usize,
    weights: LinearAttentionBodyWeights<'_>,
    eps: f32,
    state: &mut LinearAttentionState,
) -> Result<LinearAttentionBodyOutputs, PleError> {
    if token_count == 0 || num_k_heads == 0 || num_v_heads == 0 || conv_kernel == 0 {
        return Err(PleError::EmptyShape("linear attention body"));
    }
    if num_v_heads % num_k_heads != 0 || head_k_dim == 0 || head_v_dim == 0 {
        return Err(PleError::InvalidGeometry("linear attention head geometry"));
    }
    let key_dim = checked_product(num_k_heads, head_k_dim, "linear key width")?;
    let value_dim = checked_product(num_v_heads, head_v_dim, "linear value width")?;
    let qkv_dim = key_dim
        .checked_mul(2)
        .and_then(|width| width.checked_add(value_dim))
        .ok_or(PleError::ArithmeticOverflow("linear QKV width"))?;
    if state.qkv_dim != qkv_dim
        || state.num_v_heads != num_v_heads
        || state.head_k_dim != head_k_dim
        || state.head_v_dim != head_v_dim
        || state.conv_kernel != conv_kernel
    {
        return Err(PleError::InvalidGeometry("linear attention state geometry"));
    }
    let history_tokens = conv_kernel - 1;
    expect_len(
        "linear convolution state",
        state.conv_history.len(),
        checked_product(history_tokens, qkv_dim, "linear convolution state length")?,
    )?;
    let state_width = checked_product(head_k_dim, head_v_dim, "linear state width")?;
    expect_len(
        "linear recurrent state",
        state.recurrent_state.len(),
        checked_product(num_v_heads, state_width, "linear recurrent state length")?,
    )?;
    let next_tokens_seen =
        state
            .tokens_seen
            .checked_add(token_count)
            .ok_or(PleError::ArithmeticOverflow(
                "linear attention token position",
            ))?;
    expect_len("linear qkv", projections.qkv.len(), token_count * qkv_dim)?;
    expect_len("linear z", projections.z.len(), token_count * value_dim)?;
    expect_len(
        "linear beta",
        projections.beta.len(),
        token_count * num_v_heads,
    )?;
    expect_len(
        "linear alpha",
        projections.alpha.len(),
        token_count * num_v_heads,
    )?;
    expect_len("linear conv", weights.conv_f32.len(), qkv_dim * conv_kernel)?;
    expect_len("linear ssm a", weights.ssm_a_f32.len(), num_v_heads)?;
    expect_len("linear dt bias", weights.dt_bias_f32.len(), num_v_heads)?;
    expect_len("linear norm", weights.norm_f32.len(), head_v_dim)?;
    if state
        .value_head_layout
        .is_some_and(|layout| layout != weights.value_head_layout)
    {
        return Err(PleError::InvalidGeometry(
            "linear attention head layout changed",
        ));
    }

    let mut convolved_qkv = vec![0.0f32; projections.qkv.len()];
    for token in 0..token_count {
        for channel in 0..qkv_dim {
            let mut sum = 0.0f32;
            for kernel in 0..conv_kernel {
                let distance = conv_kernel - 1 - kernel;
                let source = if token >= distance {
                    projections.qkv[(token - distance) * qkv_dim + channel]
                } else {
                    state.conv_history[(history_tokens + token - distance) * qkv_dim + channel]
                };
                sum += source * weights.conv_f32[channel * conv_kernel + kernel];
            }
            convolved_qkv[token * qkv_dim + channel] = sum / (1.0 + (-sum).exp());
        }
    }
    let mut query = vec![0.0f32; token_count * key_dim];
    let mut key = vec![0.0f32; token_count * key_dim];
    let mut value = vec![0.0f32; token_count * value_dim];
    for token in 0..token_count {
        let source = token * qkv_dim;
        query[token * key_dim..(token + 1) * key_dim]
            .copy_from_slice(&convolved_qkv[source..source + key_dim]);
        key[token * key_dim..(token + 1) * key_dim]
            .copy_from_slice(&convolved_qkv[source + key_dim..source + 2 * key_dim]);
        value[token * value_dim..(token + 1) * value_dim]
            .copy_from_slice(&convolved_qkv[source + 2 * key_dim..source + qkv_dim]);
    }
    for token in 0..token_count {
        for head in 0..num_k_heads {
            for values in [&mut query, &mut key] {
                let start = token * key_dim + head * head_k_dim;
                let row = &mut values[start..start + head_k_dim];
                let sum = row.iter().fold(0.0f32, |acc, value| acc + value * value);
                let inv = 1.0 / (sum + 1.0e-6).sqrt();
                for value in row {
                    *value *= inv;
                }
            }
            let start = token * key_dim + head * head_k_dim;
            let scale = 1.0 / (head_k_dim as f32).sqrt();
            for value in &mut query[start..start + head_k_dim] {
                *value *= scale;
            }
        }
    }
    let mut beta = projections.beta.clone();
    let mut log_decay = projections.alpha.clone();
    for token in 0..token_count {
        for head in 0..num_v_heads {
            let offset = token * num_v_heads + head;
            beta[offset] = 1.0 / (1.0 + (-beta[offset].clamp(-60.0, 60.0)).exp());
            let x = (log_decay[offset] + weights.dt_bias_f32[head]).clamp(-60.0, 60.0);
            log_decay[offset] = weights.ssm_a_f32[head] * x.exp().ln_1p();
        }
    }
    let kv_ratio = num_v_heads / num_k_heads;
    let mut next_recurrent_state = state.recurrent_state.clone();
    let mut recurrent = vec![0.0f32; token_count * value_dim];
    for token in 0..token_count {
        for value_head in 0..num_v_heads {
            let key_head = match weights.value_head_layout {
                LinearValueHeadLayout::HfGrouped => value_head / kv_ratio,
                LinearValueHeadLayout::GgufTiled => value_head % num_k_heads,
            };
            let q_base = token * key_dim + key_head * head_k_dim;
            let v_base = token * value_dim + value_head * head_v_dim;
            let state_base = value_head * state_width;
            let decay = log_decay[token * num_v_heads + value_head].exp();
            for item in &mut next_recurrent_state[state_base..state_base + state_width] {
                *item *= decay;
            }
            let mut memory = vec![0.0f32; head_v_dim];
            for kd in 0..head_k_dim {
                for vd in 0..head_v_dim {
                    memory[vd] +=
                        next_recurrent_state[state_base + kd * head_v_dim + vd] * key[q_base + kd];
                }
            }
            for kd in 0..head_k_dim {
                for vd in 0..head_v_dim {
                    let delta =
                        (value[v_base + vd] - memory[vd]) * beta[token * num_v_heads + value_head];
                    next_recurrent_state[state_base + kd * head_v_dim + vd] +=
                        key[q_base + kd] * delta;
                }
            }
            for vd in 0..head_v_dim {
                let mut sum = 0.0f32;
                for kd in 0..head_k_dim {
                    sum += next_recurrent_state[state_base + kd * head_v_dim + vd]
                        * query[q_base + kd];
                }
                recurrent[v_base + vd] = sum;
            }
        }
    }
    let mut gated_norm = vec![0.0f32; recurrent.len()];
    for row in 0..token_count * num_v_heads {
        let base = row * head_v_dim;
        let sum = recurrent[base..base + head_v_dim]
            .iter()
            .fold(0.0f32, |acc, v| acc + v * v);
        let inv = 1.0 / (sum / head_v_dim as f32 + eps).sqrt();
        for index in 0..head_v_dim {
            let z = projections.z[base + index];
            let sigmoid_z = 1.0 / (1.0 + (-z).exp());
            gated_norm[base + index] =
                recurrent[base + index] * inv * weights.norm_f32[index] * sigmoid_z;
        }
    }
    for (stage, values) in [
        ("linear convolution", convolved_qkv.as_slice()),
        ("linear recurrence", recurrent.as_slice()),
        ("linear gated norm", gated_norm.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }
    let mut next_conv_history = vec![0.0f32; state.conv_history.len()];
    if history_tokens > 0 {
        if token_count >= history_tokens {
            let start = (token_count - history_tokens) * qkv_dim;
            next_conv_history.copy_from_slice(&projections.qkv[start..]);
        } else {
            let retained_tokens = history_tokens - token_count;
            next_conv_history[..retained_tokens * qkv_dim]
                .copy_from_slice(&state.conv_history[token_count * qkv_dim..]);
            next_conv_history[retained_tokens * qkv_dim..].copy_from_slice(&projections.qkv);
        }
    }
    state.conv_history = next_conv_history;
    state.recurrent_state = next_recurrent_state;
    state.value_head_layout = Some(weights.value_head_layout);
    state.tokens_seen = next_tokens_seen;
    Ok(LinearAttentionBodyOutputs {
        convolved_qkv,
        beta,
        log_decay,
        recurrent,
        gated_norm,
    })
}

pub fn run_linear_attention_output_projection_f32(
    gated_norm: &[f32],
    token_count: usize,
    value_dim: usize,
    output_q4_k: &[u8],
    geometry: PleGeometry,
) -> Result<Vec<f32>, PleError> {
    run_attention_output_projection_packed_f32(
        gated_norm,
        token_count,
        value_dim,
        PackedMatrix {
            format: PackedFormat::Q4K,
            payload: output_q4_k,
            input_dim: value_dim,
            output_dim: geometry.hidden_size,
        },
        geometry,
    )
}

pub fn run_attention_output_projection_packed_f32(
    attention_output: &[f32],
    token_count: usize,
    attention_width: usize,
    output: PackedMatrix<'_>,
    geometry: PleGeometry,
) -> Result<Vec<f32>, PleError> {
    run_attention_output_projection_packed_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        attention_output,
        token_count,
        attention_width,
        output,
        geometry,
    )
}

pub fn run_attention_output_projection_packed_with_provider(
    provider: &dyn PackedLinearProvider,
    attention_output: &[f32],
    token_count: usize,
    attention_width: usize,
    output: PackedMatrix<'_>,
    geometry: PleGeometry,
) -> Result<Vec<f32>, PleError> {
    expect_len(
        "attention projection input",
        attention_output.len(),
        checked_product(
            token_count,
            attention_width,
            "attention output input length",
        )?,
    )?;
    let output = project_packed_checked_with(
        provider,
        "attention output projection",
        output,
        attention_output,
        token_count,
        attention_width,
        geometry.hidden_size,
    )?;
    if output.iter().any(|value| !value.is_finite()) {
        return Err(PleError::NonFiniteOutput("linear output projection"));
    }
    Ok(output)
}

pub fn run_full_attention_output_projection_f32(
    gated_attention: &[f32],
    token_count: usize,
    attention_width: usize,
    output_q4_k: &[u8],
    geometry: PleGeometry,
) -> Result<Vec<f32>, PleError> {
    run_attention_output_projection_packed_f32(
        gated_attention,
        token_count,
        attention_width,
        PackedMatrix {
            format: PackedFormat::Q4K,
            payload: output_q4_k,
            input_dim: attention_width,
            output_dim: geometry.hidden_size,
        },
        geometry,
    )
}

pub fn run_hyper_connection_scatter_f32(
    hyper_input: &[f32],
    injection_weights: &[f32],
    branch_output: &[f32],
    token_count: usize,
    geometry: PleGeometry,
) -> Result<Vec<f32>, PleError> {
    let hyper_width = geometry
        .hc_hidden_size()
        .ok_or(PleError::ArithmeticOverflow("hyper scatter width"))?;
    expect_len(
        "hyper scatter input",
        hyper_input.len(),
        checked_product(token_count, hyper_width, "hyper scatter input length")?,
    )?;
    expect_len(
        "hyper scatter injection",
        injection_weights.len(),
        checked_product(
            token_count,
            geometry.hc_count,
            "hyper scatter injection length",
        )?,
    )?;
    expect_len(
        "hyper scatter branch",
        branch_output.len(),
        checked_product(
            token_count,
            geometry.hidden_size,
            "hyper scatter branch length",
        )?,
    )?;
    let mut output = hyper_input.to_vec();
    for token in 0..token_count {
        for stream in 0..geometry.hc_count {
            let scale = injection_weights[token * geometry.hc_count + stream];
            let destination = token * hyper_width + stream * geometry.hidden_size;
            let source = token * geometry.hidden_size;
            for index in 0..geometry.hidden_size {
                output[destination + index] += scale * branch_output[source + index];
            }
        }
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err(PleError::NonFiniteOutput("hyper connection scatter"));
    }
    Ok(output)
}

pub fn run_sparse_router_f32(
    hidden_states: &[f32],
    token_count: usize,
    num_experts: usize,
    top_k: usize,
    normalize_top_k: bool,
    router_bf16: &[u8],
    geometry: PleGeometry,
) -> Result<SparseRouterOutputs, PleError> {
    run_sparse_router_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        hidden_states,
        token_count,
        num_experts,
        top_k,
        normalize_top_k,
        router_bf16,
        geometry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_sparse_router_with_provider(
    provider: &dyn PackedLinearProvider,
    hidden_states: &[f32],
    token_count: usize,
    num_experts: usize,
    top_k: usize,
    normalize_top_k: bool,
    router_bf16: &[u8],
    geometry: PleGeometry,
) -> Result<SparseRouterOutputs, PleError> {
    if token_count == 0 || num_experts == 0 || top_k == 0 {
        return Err(PleError::EmptyShape("sparse router"));
    }
    if top_k > num_experts {
        return Err(PleError::InvalidGeometry(
            "sparse router top-k exceeds expert count",
        ));
    }
    expect_len(
        "sparse router input",
        hidden_states.len(),
        checked_product(token_count, geometry.hidden_size, "router input length")?,
    )?;
    let logits = project_packed_checked_with(
        provider,
        "sparse router projection",
        PackedMatrix {
            format: PackedFormat::Bf16,
            payload: router_bf16,
            input_dim: geometry.hidden_size,
            output_dim: num_experts,
        },
        hidden_states,
        token_count,
        geometry.hidden_size,
        num_experts,
    )?;
    run_sparse_router_from_logits(logits, token_count, num_experts, top_k, normalize_top_k)
}

pub fn run_sparse_router_from_logits(
    logits: Vec<f32>,
    token_count: usize,
    num_experts: usize,
    top_k: usize,
    normalize_top_k: bool,
) -> Result<SparseRouterOutputs, PleError> {
    run_sparse_router_from_logits_with_selection(
        logits,
        token_count,
        num_experts,
        top_k,
        normalize_top_k,
        false,
    )
}

pub fn run_sparse_router_from_logits_partial(
    logits: Vec<f32>,
    token_count: usize,
    num_experts: usize,
    top_k: usize,
    normalize_top_k: bool,
) -> Result<SparseRouterOutputs, PleError> {
    run_sparse_router_from_logits_with_selection(
        logits,
        token_count,
        num_experts,
        top_k,
        normalize_top_k,
        true,
    )
}

pub fn accept_sparse_router_normalized_topk(
    scores: Vec<f32>,
    expert_indices: Vec<usize>,
    token_count: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<SparseRouterOutputs, PleError> {
    if token_count == 0 || num_experts == 0 || top_k == 0 {
        return Err(PleError::EmptyShape("normalized sparse router top-k"));
    }
    if top_k > num_experts {
        return Err(PleError::InvalidGeometry(
            "normalized sparse router top-k exceeds expert count",
        ));
    }
    let selected_values = checked_product(token_count, top_k, "normalized router top-k length")?;
    expect_len(
        "normalized sparse router scores",
        scores.len(),
        selected_values,
    )?;
    expect_len(
        "normalized sparse router indices",
        expert_indices.len(),
        selected_values,
    )?;
    for token in 0..token_count {
        let start = token * top_k;
        let end = start + top_k;
        let row_scores = &scores[start..end];
        let row_indices = &expert_indices[start..end];
        if row_scores
            .iter()
            .any(|score| !score.is_finite() || *score < 0.0)
        {
            return Err(PleError::NonFiniteOutput("normalized sparse router scores"));
        }
        let sum = row_scores.iter().copied().sum::<f32>();
        if !sum.is_finite() || sum <= 0.0 || (sum - 1.0).abs() > 1.0e-4 {
            return Err(PleError::InvalidGeometry(
                "normalized sparse router scores do not sum to one",
            ));
        }
        for (route, expert_index) in row_indices.iter().copied().enumerate() {
            if expert_index >= num_experts {
                return Err(PleError::InvalidGeometry(
                    "normalized sparse router expert index out of range",
                ));
            }
            if row_indices[..route].contains(&expert_index) {
                return Err(PleError::InvalidGeometry(
                    "normalized sparse router duplicate expert index",
                ));
            }
        }
    }
    Ok(SparseRouterOutputs {
        logits: Vec::new(),
        scores,
        expert_indices,
        device_resident: false,
    })
}

fn run_sparse_router_from_logits_with_selection(
    logits: Vec<f32>,
    token_count: usize,
    num_experts: usize,
    top_k: usize,
    normalize_top_k: bool,
    partial_selection: bool,
) -> Result<SparseRouterOutputs, PleError> {
    if token_count == 0 || num_experts == 0 || top_k == 0 {
        return Err(PleError::EmptyShape("sparse router logits"));
    }
    if top_k > num_experts {
        return Err(PleError::InvalidGeometry(
            "sparse router top-k exceeds expert count",
        ));
    }
    expect_len(
        "sparse router logits",
        logits.len(),
        checked_product(token_count, num_experts, "router logits length")?,
    )?;
    let mut scores = Vec::with_capacity(token_count * top_k);
    let mut expert_indices = Vec::with_capacity(token_count * top_k);
    let mut probabilities = vec![0.0f32; num_experts];
    let mut ranked = Vec::with_capacity(num_experts);
    for token in 0..token_count {
        let row = &logits[token * num_experts..(token + 1) * num_experts];
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for (index, probability) in probabilities.iter_mut().enumerate() {
            *probability = (row[index] - maximum).exp();
            sum += *probability;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(PleError::NonFiniteOutput("sparse router softmax"));
        }
        for probability in &mut probabilities {
            *probability /= sum;
        }
        ranked.clear();
        ranked.extend(0..num_experts);
        if partial_selection && top_k < num_experts {
            ranked.select_nth_unstable_by(top_k, |left, right| {
                probabilities[*right]
                    .total_cmp(&probabilities[*left])
                    .then_with(|| left.cmp(right))
            });
        }
        if partial_selection {
            ranked[..top_k].sort_unstable_by(|left, right| {
                probabilities[*right]
                    .total_cmp(&probabilities[*left])
                    .then_with(|| left.cmp(right))
            });
        } else {
            ranked.sort_unstable_by(|left, right| {
                probabilities[*right]
                    .total_cmp(&probabilities[*left])
                    .then_with(|| left.cmp(right))
            });
        }
        let selected = &ranked[..top_k];
        let selected_sum = selected
            .iter()
            .fold(0.0f32, |acc, index| acc + probabilities[*index]);
        for index in selected {
            expert_indices.push(*index);
            scores.push(if normalize_top_k {
                probabilities[*index] / selected_sum
            } else {
                probabilities[*index]
            });
        }
    }
    for (stage, values) in [
        ("sparse router logits", logits.as_slice()),
        ("sparse router scores", scores.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }
    Ok(SparseRouterOutputs {
        logits,
        scores,
        expert_indices,
        device_resident: false,
    })
}

pub fn run_sparse_moe_f32(
    hidden_states: &[f32],
    token_count: usize,
    routing_scores: &[f32],
    expert_indices: &[usize],
    expert_sources: &[SparseExpertWeights<'_>],
    shared: SharedExpertWeights<'_>,
    intermediate_size: usize,
    geometry: PleGeometry,
) -> Result<SparseMoeOutputs, PleError> {
    let packed_experts = expert_sources
        .iter()
        .map(|source| PackedSparseExpertWeights {
            expert_index: source.expert_index,
            gate: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: source.gate_q2_0,
                input_dim: geometry.hidden_size,
                output_dim: intermediate_size,
            },
            up: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: source.up_q2_0,
                input_dim: geometry.hidden_size,
                output_dim: intermediate_size,
            },
            down: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: source.down_q2_0,
                input_dim: intermediate_size,
                output_dim: geometry.hidden_size,
            },
        })
        .collect::<Vec<_>>();
    run_sparse_moe_packed_f32(
        hidden_states,
        token_count,
        routing_scores,
        expert_indices,
        &packed_experts,
        PackedSharedExpertWeights {
            gate: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: shared.gate_q2_0,
                input_dim: geometry.hidden_size,
                output_dim: intermediate_size,
            },
            up: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: shared.up_q2_0,
                input_dim: geometry.hidden_size,
                output_dim: intermediate_size,
            },
            down: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: shared.down_q2_0,
                input_dim: intermediate_size,
                output_dim: geometry.hidden_size,
            },
            output_gate: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: shared.output_gate_bf16,
                input_dim: geometry.hidden_size,
                output_dim: 1,
            },
        },
        intermediate_size,
        geometry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_sparse_moe_packed_f32(
    hidden_states: &[f32],
    token_count: usize,
    routing_scores: &[f32],
    expert_indices: &[usize],
    expert_sources: &[PackedSparseExpertWeights<'_>],
    shared: PackedSharedExpertWeights<'_>,
    intermediate_size: usize,
    geometry: PleGeometry,
) -> Result<SparseMoeOutputs, PleError> {
    run_sparse_moe_packed_with_provider(
        &REFERENCE_CPU_PACKED_LINEAR,
        hidden_states,
        token_count,
        routing_scores,
        expert_indices,
        expert_sources,
        shared,
        intermediate_size,
        geometry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_sparse_moe_packed_with_provider(
    provider: &dyn PackedLinearProvider,
    hidden_states: &[f32],
    token_count: usize,
    routing_scores: &[f32],
    expert_indices: &[usize],
    expert_sources: &[PackedSparseExpertWeights<'_>],
    shared: PackedSharedExpertWeights<'_>,
    intermediate_size: usize,
    geometry: PleGeometry,
) -> Result<SparseMoeOutputs, PleError> {
    if token_count == 0 || intermediate_size == 0 || expert_sources.is_empty() {
        return Err(PleError::EmptyShape("sparse MoE"));
    }
    expect_len(
        "sparse MoE input",
        hidden_states.len(),
        checked_product(token_count, geometry.hidden_size, "MoE input length")?,
    )?;
    if routing_scores.len() != expert_indices.len()
        || routing_scores.is_empty()
        || routing_scores.len() % token_count != 0
    {
        return Err(PleError::InvalidGeometry("sparse MoE routing geometry"));
    }
    let top_k = routing_scores.len() / token_count;
    let maximum_expert = expert_sources
        .iter()
        .map(|source| source.expert_index)
        .max()
        .ok_or(PleError::EmptyShape("sparse expert sources"))?;
    let mut source_by_expert = vec![None; maximum_expert + 1];
    for (source_index, source) in expert_sources.iter().enumerate() {
        if source_by_expert[source.expert_index]
            .replace(source_index)
            .is_some()
        {
            return Err(PleError::InvalidGeometry("duplicate sparse expert source"));
        }
    }

    let output_len = token_count * geometry.hidden_size;
    let provider_complete = provider
        .complete_sparse_moe(
            hidden_states,
            token_count,
            routing_scores,
            expert_indices,
            expert_sources,
            shared,
            intermediate_size,
            geometry,
        )
        .map_err(PleError::PackedLinearProvider)?;
    if let Some(outputs) = provider_complete {
        for (stage, values) in [
            (
                "provider sparse MoE routed output",
                outputs.routed.as_slice(),
            ),
            (
                "provider sparse MoE shared output",
                outputs.shared.as_slice(),
            ),
            (
                "provider sparse MoE combined output",
                outputs.output.as_slice(),
            ),
        ] {
            expect_len(stage, values.len(), output_len)?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(PleError::NonFiniteOutput(stage));
            }
        }
        return Ok(outputs);
    }

    let mut routed = vec![0.0f32; output_len];
    let provider_shared = provider
        .sparse_shared_expert_components(
            hidden_states,
            token_count,
            shared,
            intermediate_size,
            geometry,
        )
        .map_err(PleError::PackedLinearProvider)?;
    let (shared_down, shared_gate_logits) = if let Some(components) = provider_shared {
        expect_len(
            "provider shared expert down",
            components.down.len(),
            routed.len(),
        )?;
        expect_len(
            "provider shared expert gate logits",
            components.gate_logits.len(),
            token_count,
        )?;
        (components.down, components.gate_logits)
    } else {
        (
            gated_ffn_checked_with(
                provider,
                "shared expert gated FFN",
                shared.gate,
                shared.up,
                shared.down,
                hidden_states,
                token_count,
                geometry.hidden_size,
                intermediate_size,
                geometry.hidden_size,
            )?,
            project_packed_checked_with(
                provider,
                "shared expert output gate",
                shared.output_gate,
                hidden_states,
                token_count,
                geometry.hidden_size,
                1,
            )?,
        )
    };
    let mut shared_output = vec![0.0f32; routed.len()];
    for token in 0..token_count {
        let shared_gate_logit = shared_gate_logits[token];
        let shared_scale = 1.0 / (1.0 + (-shared_gate_logit.clamp(-60.0, 60.0)).exp());
        for index in 0..geometry.hidden_size {
            let offset = token * geometry.hidden_size + index;
            shared_output[offset] = shared_down[offset] * shared_scale;
        }
    }

    let mut assignments_by_source = vec![Vec::<(usize, usize)>::new(); expert_sources.len()];
    for token in 0..token_count {
        for route in 0..top_k {
            let route_index = token * top_k + route;
            let expert_index = expert_indices[route_index];
            let source_index = source_by_expert
                .get(expert_index)
                .and_then(|source| *source)
                .ok_or(PleError::InvalidGeometry("missing sparse expert source"))?;
            assignments_by_source[source_index].push((route_index, token));
        }
    }

    let provider_routed_output = provider
        .sparse_expert_routed_output(
            hidden_states,
            token_count,
            routing_scores,
            expert_indices,
            expert_sources,
            intermediate_size,
            geometry,
        )
        .map_err(PleError::PackedLinearProvider)?;
    if let Some(provider_routed_output) = provider_routed_output {
        expect_len(
            "provider sparse routed output",
            provider_routed_output.len(),
            routed.len(),
        )?;
        routed = provider_routed_output;
    } else {
        let route_output_len = checked_product(
            routing_scores.len(),
            geometry.hidden_size,
            "sparse route output length",
        )?;
        let provider_route_outputs = provider
            .sparse_expert_route_outputs(
                hidden_states,
                token_count,
                expert_indices,
                expert_sources,
                intermediate_size,
                geometry,
            )
            .map_err(PleError::PackedLinearProvider)?;
        let route_outputs = if let Some(route_outputs) = provider_route_outputs {
            expect_len(
                "provider sparse route output",
                route_outputs.len(),
                route_output_len,
            )?;
            route_outputs
        } else {
            let mut route_outputs = vec![0.0f32; route_output_len];
            for (source_index, assignments) in assignments_by_source.iter().enumerate() {
                if assignments.is_empty() {
                    continue;
                }
                let source = &expert_sources[source_index];
                let expert_batch = assignments.len();
                let mut expert_input = Vec::with_capacity(expert_batch * geometry.hidden_size);
                for (_, token) in assignments {
                    expert_input.extend_from_slice(
                        &hidden_states
                            [token * geometry.hidden_size..(token + 1) * geometry.hidden_size],
                    );
                }
                let down = gated_ffn_checked_with(
                    provider,
                    "sparse expert gated FFN",
                    source.gate,
                    source.up,
                    source.down,
                    &expert_input,
                    expert_batch,
                    geometry.hidden_size,
                    intermediate_size,
                    geometry.hidden_size,
                )?;
                for (expert_row, (route_index, _)) in assignments.iter().enumerate() {
                    let source_start = expert_row * geometry.hidden_size;
                    let destination_start = route_index * geometry.hidden_size;
                    route_outputs[destination_start..destination_start + geometry.hidden_size]
                        .copy_from_slice(&down[source_start..source_start + geometry.hidden_size]);
                }
            }
            route_outputs
        };

        // Scatter in original token/route order so grouping does not alter the
        // deterministic expert-weight accumulation contract.
        for token in 0..token_count {
            for route in 0..top_k {
                let route_index = token * top_k + route;
                let weight = routing_scores[route_index];
                for index in 0..geometry.hidden_size {
                    routed[token * geometry.hidden_size + index] +=
                        route_outputs[route_index * geometry.hidden_size + index] * weight;
                }
            }
        }
    }
    let output: Vec<f32> = routed
        .iter()
        .zip(&shared_output)
        .map(|(routed, shared)| routed + shared)
        .collect();
    for (stage, values) in [
        ("sparse MoE routed output", routed.as_slice()),
        ("sparse MoE shared output", shared_output.as_slice()),
        ("sparse MoE combined output", output.as_slice()),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput(stage));
        }
    }
    Ok(SparseMoeOutputs {
        routed,
        shared: shared_output,
        output,
    })
}

fn silu_product(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(gate, up)| (gate / (1.0 + (-gate).exp())) * up)
        .collect()
}

fn checked_product(left: usize, right: usize, stage: &'static str) -> Result<usize, PleError> {
    left.checked_mul(right)
        .ok_or(PleError::ArithmeticOverflow(stage))
}

fn expect_len(field: &'static str, actual: usize, expected: usize) -> Result<(), PleError> {
    if actual != expected {
        return Err(PleError::LengthMismatch {
            field,
            actual,
            expected,
        });
    }
    Ok(())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 0x1);
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let f32_bits = if exponent == 0 {
        if mantissa == 0 {
            sign << 31
        } else {
            let mut unbiased_exponent = -14i32;
            let mut normalized_mantissa = mantissa;
            while (normalized_mantissa & 0x400) == 0 {
                normalized_mantissa <<= 1;
                unbiased_exponent -= 1;
            }
            normalized_mantissa &= 0x3ff;
            let exponent32 = (unbiased_exponent + 127) as u32;
            (sign << 31) | (exponent32 << 23) | (normalized_mantissa << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mantissa << 13)
    } else {
        let exponent32 = (exponent as i32 - 15 + 127) as u32;
        (sign << 31) | (exponent32 << 23) | (mantissa << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f32_bits_equal(left: &[f32], right: &[f32]) {
        assert_eq!(left.len(), right.len());
        for (index, (left, right)) in left.iter().zip(right).enumerate() {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "F32 mismatch at element {index}: {left} != {right}"
            );
        }
    }

    fn q2_ones(rows: usize, input_dim: usize) -> Vec<u8> {
        let blocks = rows * input_dim / 64;
        let mut payload = vec![0u8; blocks * 18];
        for block in payload.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[2..].fill(0xaa);
        }
        payload
    }

    fn bf16_ones(values: usize) -> Vec<u8> {
        let mut payload = Vec::with_capacity(values * 2);
        for _ in 0..values {
            payload.extend_from_slice(&0x3f80u16.to_le_bytes());
        }
        payload
    }

    fn f32_payload(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn mtp_prefc_normalizes_projects_and_broadcasts_embedding_per_stream() {
        let identity = f32_payload(&[1.0, 0.0, 0.0, 1.0]);
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 2,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 0.0,
        };
        let embeddings = [3.0, 4.0];
        let target = [3.0, 4.0, 0.0, 5.0];
        let embedding_norm = [1.0, 1.0];
        let hidden_norm = [1.0, 1.0, 1.0, 1.0];
        let output = run_mtp_prefc_with_provider(
            &REFERENCE_CPU_PACKED_LINEAR,
            &embeddings,
            &target,
            1,
            MtpPreFcWeights {
                embedding_norm_f32: &embedding_norm,
                hidden_norm_f32: &hidden_norm,
                embedding_projection: PackedMatrix {
                    format: PackedFormat::F32,
                    payload: &identity,
                    input_dim: 2,
                    output_dim: 2,
                },
                hidden_projection: PackedMatrix {
                    format: PackedFormat::F32,
                    payload: &identity,
                    input_dim: 2,
                    output_dim: 2,
                },
            },
            geometry,
        )
        .unwrap();
        let normalized_embedding =
            effective_rms_norm_rows(&embeddings, &embedding_norm, 1, 2, 0.0).unwrap();
        let mut expected = effective_rms_norm_rows(&target, &hidden_norm, 1, 4, 0.0).unwrap();
        for stream in 0..2 {
            for dim in 0..2 {
                expected[stream * 2 + dim] += normalized_embedding[dim];
            }
        }
        assert_f32_bits_equal(&output.hyper_states, &expected);
    }

    fn iq4_xs_zeros(rows: usize, input_dim: usize) -> Vec<u8> {
        assert_eq!(input_dim % 256, 0);
        vec![0u8; rows * (input_dim / 256) * 136]
    }

    fn q3_k_zeros(rows: usize, input_dim: usize) -> Vec<u8> {
        assert_eq!(input_dim % 256, 0);
        vec![0u8; rows * (input_dim / 256) * 110]
    }

    fn q5_k_zeros(rows: usize, input_dim: usize) -> Vec<u8> {
        assert_eq!(input_dim % 256, 0);
        vec![0u8; rows * (input_dim / 256) * 176]
    }

    fn q6_k_zeros(rows: usize, input_dim: usize) -> Vec<u8> {
        assert_eq!(input_dim % 256, 0);
        vec![0u8; rows * (input_dim / 256) * 210]
    }

    fn q4_0_zeros(rows: usize, input_dim: usize) -> Vec<u8> {
        assert_eq!(input_dim % 32, 0);
        vec![0u8; rows * (input_dim / 32) * 18]
    }

    fn q8_0_zeros(rows: usize, input_dim: usize) -> Vec<u8> {
        assert_eq!(input_dim % 32, 0);
        vec![0u8; rows * (input_dim / 32) * 34]
    }

    fn f16_values(values: &[f32]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(values.len() * 2);
        for value in values {
            let bits: u16 = if *value == 0.0 { 0x0000 } else { 0x3c00 };
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        payload
    }

    #[test]
    fn bounded_ple_path_produces_all_intermediates() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 2,
            conv_kernel_size: 2,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let embeddings = vec![1.0f32; 2 * 64];
        let hidden = vec![0.5f32; 2 * 4];
        let norm = vec![1.0f32; 4];
        let conv = f16_values(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        let output = run_ple_f32_prefill(
            &embeddings,
            &hidden,
            2,
            PleWeights {
                key: PackedMatrix { format: PackedFormat::Q2_0, payload: &q2_ones(4, 64), input_dim: 64, output_dim: 4 },
                value_bf16: &bf16_ones(2 * 64),
                norm_key_f32: &norm,
                norm_query_f32: &norm,
                norm_conv_f32: &norm,
                conv_f16: &conv,
            },
            geometry,
        )
        .unwrap();
        assert_eq!(output.key.len(), 8);
        assert_eq!(output.value.len(), 4);
        assert_eq!(output.gate.len(), 4);
        assert_eq!(output.output.len(), 8);
        assert!(output.output.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn convolution_uses_normalized_rows_at_declared_dilation() {
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let weights = f16_values(&[1.0, 1.0]);
        let output = dilated_depthwise_conv_silu(&input, &weights, 4, 1, 2, 2).unwrap();
        let expected_sum = input[1] + input[3];
        let expected = expected_sum / (1.0 + (-expected_sum).exp());
        assert_eq!(output[3].to_bits(), expected.to_bits());
    }

    #[test]
    fn channel_tiled_ple_convolution_matches_scalar_accumulation_and_history() {
        let channels = 73;
        let taps = 4;
        let dilation = 2;
        let history_rows = (taps - 1) * dilation;
        let weights = f16_values(&(0..channels * taps)
            .map(|i| (i % 17) as f32 * 0.125 - 1.0).collect::<Vec<_>>());
        let history: Vec<_> = (0..history_rows * channels)
            .map(|i| (i % 37) as f32 / 13.0 - 1.0).collect();
        for rows in [1, 2, history_rows, 31, 257] {
            let input: Vec<_> = (0..rows * channels)
                .map(|i| (i % 23) as f32 / 7.0 - 1.5).collect();
            let (output, tail) = dilated_depthwise_conv_silu_stateful(
                &input, &weights, rows, channels, taps, dilation, &history,
            ).unwrap();
            let all = [history.as_slice(), input.as_slice()].concat();
            let mut expected = Vec::new();
            for row in history_rows..history_rows + rows {
                for channel in 0..channels {
                    let mut sum = 0.0f32;
                    for tap in 0..taps {
                        let src = row - (taps - 1 - tap) * dilation;
                        let offset = (channel * taps + tap) * 2;
                        let w = f16_to_f32(u16::from_le_bytes([weights[offset], weights[offset + 1]]));
                        sum += all[src * channels + channel] * w;
                    }
                    expected.push(sum / (1.0 + (-sum).exp()));
                }
            }
            assert_f32_bits_equal(&output, &expected);
            assert_f32_bits_equal(&tail, &all[rows * channels..]);
        }
    }

    #[test]
    fn source_precision_ple_key_matches_f32_and_retained_appends() {
        let geometry = PleGeometry {
            hidden_size: 2, hc_count: 2, conv_kernel_size: 2,
            conv_dilation: 1, rms_norm_eps: 1.0e-6,
        };
        let key_values: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.25).collect();
        let bf16: Vec<u8> = key_values.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let f32: Vec<u8> = key_values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let embeddings = [0.5, -1.0, 2.0, 1.0, 0.5, -0.5, -1.0, 2.0, 0.25];
        let hidden = [0.5; 12];
        let value = bf16_ones(6);
        let norm = [1.0; 4];
        let conv = f16_values(&[1.0; 8]);
        let run = |format, payload, offset, count, state: &mut PleConvolutionState| {
            run_ple_f32_stateful(
                &embeddings[offset * 3..(offset + count) * 3],
                &hidden[offset * 4..(offset + count) * 4], count,
                PleWeights {
                    key: PackedMatrix { format, payload, input_dim: 3, output_dim: 4 },
                    value_bf16: &value, norm_key_f32: &norm, norm_query_f32: &norm,
                    norm_conv_f32: &norm, conv_f16: &conv,
                }, geometry, state,
            ).unwrap()
        };
        let mut full_state = PleConvolutionState::new(geometry).unwrap();
        let full = run(PackedFormat::Bf16, &bf16, 0, 3, &mut full_state);
        let mut reference_state = PleConvolutionState::new(geometry).unwrap();
        let reference = run(PackedFormat::F32, &f32, 0, 3, &mut reference_state);
        assert_f32_bits_equal(&full.key, &reference.key);
        assert_f32_bits_equal(&full.output, &reference.output);
        let mut append_state = PleConvolutionState::new(geometry).unwrap();
        let first = run(PackedFormat::Bf16, &bf16, 0, 1, &mut append_state);
        let second = run(PackedFormat::Bf16, &bf16, 1, 2, &mut append_state);
        let mut appended = first.output; appended.extend(second.output);
        assert_f32_bits_equal(&appended, &full.output);
        assert_eq!(append_state, full_state);
    }

    #[test]
    fn ple_append_state_matches_one_shot_prefill() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 2,
            conv_kernel_size: 3,
            conv_dilation: 2,
            rms_norm_eps: 1.0e-6,
        };
        let embeddings = (0..5 * 64)
            .map(|index| (index as f32 + 1.0) / 97.0)
            .collect::<Vec<_>>();
        let hidden = (0..5 * 4)
            .map(|index| (index as f32 + 3.0) / 31.0)
            .collect::<Vec<_>>();
        let key = q2_ones(4, 64);
        let value = bf16_ones(2 * 64);
        let norm = vec![1.0f32; 4];
        let conv = f16_values(&[1.0; 12]);
        let run = |embedding_rows: &[f32],
                   hidden_rows: &[f32],
                   tokens,
                   state: &mut PleConvolutionState| {
            run_ple_f32_stateful(
                embedding_rows,
                hidden_rows,
                tokens,
                PleWeights {
                    key: PackedMatrix { format: PackedFormat::Q2_0, payload: &key, input_dim: 64, output_dim: 4 },
                    value_bf16: &value,
                    norm_key_f32: &norm,
                    norm_query_f32: &norm,
                    norm_conv_f32: &norm,
                    conv_f16: &conv,
                },
                geometry,
                state,
            )
            .unwrap()
        };
        let mut full_state = PleConvolutionState::new(geometry).unwrap();
        let full = run(&embeddings, &hidden, 5, &mut full_state);
        let mut append_state = PleConvolutionState::new(geometry).unwrap();
        let first = run(
            &embeddings[..2 * 64],
            &hidden[..2 * 4],
            2,
            &mut append_state,
        );
        let second = run(
            &embeddings[2 * 64..],
            &hidden[2 * 4..],
            3,
            &mut append_state,
        );
        let mut append_output = first.output;
        append_output.extend(second.output);
        assert_f32_bits_equal(&append_output, &full.output);
        assert_eq!(append_state, full_state);
    }

    #[test]
    fn malformed_value_payload_fails_closed() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 2,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let norm = vec![1.0f32; 4];
        let result = run_ple_f32_prefill(
            &[1.0; 64],
            &[1.0; 4],
            1,
            PleWeights {
                key: PackedMatrix { format: PackedFormat::Q2_0, payload: &q2_ones(4, 64), input_dim: 64, output_dim: 4 },
                value_bf16: &[0; 3],
                norm_key_f32: &norm,
                norm_query_f32: &norm,
                norm_conv_f32: &norm,
                conv_f16: &[0; 8],
            },
            geometry,
        );
        assert!(matches!(
            result,
            Err(PleError::LengthMismatch {
                field: "value BF16 bytes",
                ..
            })
        ));
    }

    #[test]
    fn gated_residual_emits_mixed_input_and_injection_weights() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 2,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let output = run_gated_residual_f32(
            &[1.0, 2.0, 3.0, 4.0],
            1,
            1,
            GatedResidualWeights {
                norm_f32: &[1.0; 4],
                down_bf16: &bf16_ones(4),
                up_bf16: &bf16_ones(4),
                inject_bf16: &bf16_ones(8),
            },
            geometry,
        )
        .unwrap();
        assert_eq!(output.hyper_input_normed.len(), 4);
        assert_eq!(output.input_mix_weight.len(), 4);
        assert_eq!(output.mixed_input.len(), 2);
        assert_eq!(output.injection_weights.len(), 2);
        assert!(output
            .injection_weights
            .iter()
            .all(|value| *value > 0.0 && *value < 2.0));
    }

    #[test]
    fn gated_residual_boundary_uses_provider_and_preserves_reference_fallback() {
        #[derive(Debug, Default)]
        struct BoundaryProvider {
            called: std::cell::Cell<bool>,
        }

        impl PackedLinearProvider for BoundaryProvider {
            fn provider_id(&self) -> &'static str {
                "test.gated_residual_boundary.v1"
            }

            fn project(
                &self,
                _matrix: PackedMatrix<'_>,
                _input: &[f32],
                _batch: usize,
            ) -> Result<Vec<f32>, String> {
                Err("provider boundary unexpectedly fell back to individual projections".into())
            }

            fn gated_residual_boundary(
                &self,
                _hyper_input: &[f32],
                token_count: usize,
                _low_rank: usize,
                _weights: GatedResidualWeights<'_>,
                geometry: PleGeometry,
            ) -> Result<Option<GatedResidualBoundaryOutputs>, String> {
                self.called.set(true);
                Ok(Some(GatedResidualBoundaryOutputs {
                    mixed_input: vec![3.0; token_count * geometry.hidden_size],
                    injection_weights: vec![0.5; token_count * geometry.hc_count],
                }))
            }
        }

        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 2,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let norm = [1.0f32; 4];
        let down = bf16_ones(4);
        let up = bf16_ones(4);
        let inject = bf16_ones(8);
        let weights = GatedResidualWeights {
            norm_f32: &norm,
            down_bf16: &down,
            up_bf16: &up,
            inject_bf16: &inject,
        };
        let input = [1.0, 2.0, 3.0, 4.0];

        let provider = BoundaryProvider::default();
        let owned =
            run_gated_residual_boundary_with_provider(&provider, &input, 1, 1, weights, geometry)
                .unwrap();
        assert!(provider.called.get());
        assert_eq!(owned.mixed_input, vec![3.0; 2]);
        assert_eq!(owned.injection_weights, vec![0.5; 2]);

        let fallback = run_gated_residual_boundary_with_provider(
            &REFERENCE_CPU_PACKED_LINEAR,
            &input,
            1,
            1,
            weights,
            geometry,
        )
        .unwrap();
        let reference = run_gated_residual_f32(&input, 1, 1, weights, geometry).unwrap();
        assert_f32_bits_equal(&fallback.mixed_input, &reference.mixed_input);
        assert_f32_bits_equal(&fallback.injection_weights, &reference.injection_weights);
    }

    #[test]
    fn gated_linear_attention_projection_boundary_uses_provider_and_preserves_fallback() {
        #[derive(Debug, Default)]
        struct BoundaryProvider {
            called: std::cell::Cell<bool>,
        }

        impl PackedLinearProvider for BoundaryProvider {
            fn provider_id(&self) -> &'static str {
                "test.gated_linear_attention_projection.v1"
            }

            fn project(
                &self,
                _matrix: PackedMatrix<'_>,
                _input: &[f32],
                _batch: usize,
            ) -> Result<Vec<f32>, String> {
                Err("combined boundary unexpectedly used standalone projection".into())
            }

            fn gated_linear_attention_projections(
                &self,
                _hyper_input: &[f32],
                token_count: usize,
                _low_rank: usize,
                _hyper_weights: GatedResidualWeights<'_>,
                qkv_dim: usize,
                value_dim: usize,
                state_heads: usize,
                _projection_weights: PackedLinearAttentionProjectionWeights<'_>,
                geometry: PleGeometry,
            ) -> Result<Option<GatedLinearAttentionProjectionOutputs>, String> {
                self.called.set(true);
                Ok(Some(GatedLinearAttentionProjectionOutputs {
                    injection_weights: vec![0.5; token_count * geometry.hc_count],
                    projections: LinearAttentionProjectionOutputs {
                        qkv: vec![1.0; token_count * qkv_dim],
                        z: vec![2.0; token_count * value_dim],
                        beta: vec![3.0; token_count * state_heads],
                        alpha: vec![4.0; token_count * state_heads],
                    },
                }))
            }
        }

        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 2,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let hyper_input = [1.0, 2.0, 3.0, 4.0];
        let norm = [1.0f32; 4];
        let down = bf16_ones(4);
        let up = bf16_ones(4);
        let inject = bf16_ones(8);
        let hyper_weights = GatedResidualWeights {
            norm_f32: &norm,
            down_bf16: &down,
            up_bf16: &up,
            inject_bf16: &inject,
        };
        let qkv = bf16_ones(4);
        let z = bf16_ones(4);
        let beta = bf16_ones(2);
        let alpha = bf16_ones(2);
        let projection_weights = PackedLinearAttentionProjectionWeights {
            qkv: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: &qkv,
                input_dim: 2,
                output_dim: 2,
            },
            z: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: &z,
                input_dim: 2,
                output_dim: 2,
            },
            beta: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: &beta,
                input_dim: 2,
                output_dim: 1,
            },
            alpha: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: &alpha,
                input_dim: 2,
                output_dim: 1,
            },
        };

        let provider = BoundaryProvider::default();
        let owned = run_gated_linear_attention_input_projections_packed_with_provider(
            &provider,
            &hyper_input,
            1,
            1,
            hyper_weights,
            2,
            2,
            1,
            projection_weights,
            geometry,
        )
        .unwrap();
        assert!(provider.called.get());
        assert_eq!(owned.injection_weights, vec![0.5; 2]);
        assert_eq!(owned.projections.alpha, vec![4.0]);

        let fallback = run_gated_linear_attention_input_projections_packed_with_provider(
            &REFERENCE_CPU_PACKED_LINEAR,
            &hyper_input,
            1,
            1,
            hyper_weights,
            2,
            2,
            1,
            projection_weights,
            geometry,
        )
        .unwrap();
        let entry = run_gated_residual_boundary_with_provider(
            &REFERENCE_CPU_PACKED_LINEAR,
            &hyper_input,
            1,
            1,
            hyper_weights,
            geometry,
        )
        .unwrap();
        let reference = run_linear_attention_input_projections_packed_with_provider(
            &REFERENCE_CPU_PACKED_LINEAR,
            &entry.mixed_input,
            1,
            2,
            2,
            1,
            projection_weights,
            geometry,
        )
        .unwrap();
        assert_f32_bits_equal(&fallback.injection_weights, &entry.injection_weights);
        assert_f32_bits_equal(&fallback.projections.qkv, &reference.qkv);
        assert_f32_bits_equal(&fallback.projections.z, &reference.z);
        assert_f32_bits_equal(&fallback.projections.beta, &reference.beta);
        assert_f32_bits_equal(&fallback.projections.alpha, &reference.alpha);
    }

    #[test]
    fn linear_attention_input_projections_accept_packed_iq4_xs() {
        let geometry = PleGeometry {
            hidden_size: 256,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let output = run_linear_attention_input_projections_f32(
            &[1.0; 2 * 256],
            2,
            4,
            2,
            1,
            LinearAttentionProjectionWeights {
                qkv_iq4_xs: &iq4_xs_zeros(4, 256),
                z_iq4_xs: &iq4_xs_zeros(2, 256),
                beta_bf16: &bf16_ones(256),
                alpha_bf16: &bf16_ones(256),
            },
            geometry,
        )
        .unwrap();
        assert_eq!(output.qkv.len(), 8);
        assert_eq!(output.z.len(), 4);
        assert_eq!(output.beta.len(), 2);
        assert_eq!(output.alpha.len(), 2);
        assert!(output.qkv.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn full_attention_input_projections_split_query_gate_per_head() {
        let geometry = PleGeometry {
            hidden_size: 256,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let output = run_full_attention_input_projections_f32(
            &[1.0; 2 * 256],
            2,
            2,
            1,
            256,
            2,
            1,
            256,
            FullAttentionProjectionWeights {
                query_q2_0: &q2_ones(4 * 256, 256),
                key_q3_k: &q3_k_zeros(256, 256),
                value_q5_k: &q5_k_zeros(256, 256),
                index_query_bf16: &bf16_ones(2 * 256 * 256),
                index_key_bf16: &bf16_ones(256 * 256),
            },
            geometry,
        )
        .unwrap();
        assert_eq!(output.query.len(), 2 * 2 * 256);
        assert_eq!(output.gate.len(), 2 * 2 * 256);
        assert_eq!(output.key.len(), 2 * 256);
        assert_eq!(output.value.len(), 2 * 256);
        assert_eq!(output.index_query.len(), 2 * 2 * 256);
        assert_eq!(output.index_key.len(), 2 * 256);
        assert!(output.key.iter().all(|value| *value == 0.0));
        assert!(output.value.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn packed_full_attention_accepts_full_depth_format_rotation() {
        let geometry = PleGeometry {
            hidden_size: 256,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let query_gate = q2_ones(4 * 256, 256);
        let key = q6_k_zeros(256, 256);
        let value = q8_0_zeros(256, 256);
        let index_query = bf16_ones(2 * 256 * 256);
        let index_key = bf16_ones(256 * 256);
        let output = run_full_attention_input_projections_packed_f32(
            &[1.0; 2 * 256],
            2,
            2,
            1,
            256,
            2,
            1,
            256,
            PackedFullAttentionProjectionWeights {
                query_gate: PackedMatrix {
                    format: PackedFormat::Q2_0,
                    payload: &query_gate,
                    input_dim: 256,
                    output_dim: 4 * 256,
                },
                key: PackedMatrix {
                    format: PackedFormat::Q6K,
                    payload: &key,
                    input_dim: 256,
                    output_dim: 256,
                },
                value: PackedMatrix {
                    format: PackedFormat::Q8_0,
                    payload: &value,
                    input_dim: 256,
                    output_dim: 256,
                },
                index_query: PackedMatrix {
                    format: PackedFormat::Bf16,
                    payload: &index_query,
                    input_dim: 256,
                    output_dim: 2 * 256,
                },
                index_key: PackedMatrix {
                    format: PackedFormat::Bf16,
                    payload: &index_key,
                    input_dim: 256,
                    output_dim: 256,
                },
            },
            geometry,
        )
        .unwrap();
        assert!(output.key.iter().all(|value| *value == 0.0));
        assert!(output.value.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn full_attention_body_preserves_causal_qsa_selection() {
        let projections = FullAttentionProjectionOutputs {
            query: vec![0.25; 3 * 2 * 2],
            gate: vec![0.5; 3 * 2 * 2],
            key: vec![0.125; 3 * 2],
            value: (0..3 * 2).map(|index| index as f32 / 10.0).collect(),
            index_query: vec![0.2; 3 * 2 * 2],
            index_key: vec![0.3; 3 * 2],
        };
        let output = run_full_attention_body_f32(
            &projections,
            3,
            2,
            1,
            2,
            2,
            2,
            2,
            1,
            2,
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            &[0.0; 6],
            FullAttentionBodyWeights {
                query_norm_f32: &[1.0; 2],
                key_norm_f32: &[1.0; 2],
                index_query_norm_f32: &[1.0; 2],
                index_key_norm_f32: &[1.0; 2],
            },
            1.0e-6,
        )
        .unwrap();
        assert_eq!(output.selected_token_mask, vec![1, 0, 0, 1, 1, 0, 1, 1, 1]);
        assert_eq!(output.gated_attention.len(), 3 * 2 * 2);
        assert!(output.gated_attention.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn full_attention_append_state_matches_one_shot_prefill() {
        let token_count = 5;
        let projections = FullAttentionProjectionOutputs {
            query: (0..token_count * 2 * 2)
                .map(|index| (index as f32 + 1.0) / 37.0)
                .collect(),
            gate: (0..token_count * 2 * 2)
                .map(|index| (index as f32 - 4.0) / 19.0)
                .collect(),
            key: (0..token_count * 2)
                .map(|index| (index as f32 + 2.0) / 23.0)
                .collect(),
            value: (0..token_count * 2)
                .map(|index| (index as f32 + 5.0) / 29.0)
                .collect(),
            index_query: (0..token_count * 2 * 2)
                .map(|index| (index as f32 + 7.0) / 41.0)
                .collect(),
            index_key: (0..token_count * 2)
                .map(|index| (index as f32 + 11.0) / 43.0)
                .collect(),
        };
        let norm = [1.0f32; 2];
        let weights = || FullAttentionBodyWeights {
            query_norm_f32: &norm,
            key_norm_f32: &norm,
            index_query_norm_f32: &norm,
            index_key_norm_f32: &norm,
        };
        let cos = vec![1.0f32; token_count * 2];
        let sin = vec![0.0f32; token_count * 2];
        let full = run_full_attention_body_f32(
            &projections,
            token_count,
            2,
            1,
            2,
            2,
            2,
            2,
            1,
            2,
            &cos,
            &sin,
            weights(),
            1.0e-6,
        )
        .unwrap();

        let split = 3;
        let slice = |values: &[f32], width: usize, start: usize, end: usize| {
            values[start * width..end * width].to_vec()
        };
        let projection_slice = |start: usize, end: usize| FullAttentionProjectionOutputs {
            query: slice(&projections.query, 4, start, end),
            gate: slice(&projections.gate, 4, start, end),
            key: slice(&projections.key, 2, start, end),
            value: slice(&projections.value, 2, start, end),
            index_query: slice(&projections.index_query, 4, start, end),
            index_key: slice(&projections.index_key, 2, start, end),
        };
        let mut state = FullAttentionState::new(1, 2, 2, 2).unwrap();
        let first = run_full_attention_body_stateful_f32(
            &projection_slice(0, split),
            split,
            2,
            1,
            2,
            2,
            2,
            2,
            1,
            2,
            &cos[..split * 2],
            &sin[..split * 2],
            weights(),
            1.0e-6,
            &mut state,
        )
        .unwrap();
        let second = run_full_attention_body_stateful_f32(
            &projection_slice(split, token_count),
            token_count - split,
            2,
            1,
            2,
            2,
            2,
            2,
            1,
            2,
            &cos[split * 2..],
            &sin[split * 2..],
            weights(),
            1.0e-6,
            &mut state,
        )
        .unwrap();
        let mut append_output = first.gated_attention;
        append_output.extend(second.gated_attention);
        assert_f32_bits_equal(&append_output, &full.gated_attention);
        assert_f32_bits_equal(&state.key_rotated, &full.key_rotated);
        assert_eq!(state.tokens_seen, token_count);
        assert_eq!(
            second.selected_token_mask,
            full.selected_token_mask[split * token_count..]
        );
    }

    #[test]
    fn linear_attention_body_is_bounded_and_fails_closed() {
        let projections = LinearAttentionProjectionOutputs {
            qkv: vec![0.25; 2 * 4],
            z: vec![0.0; 2 * 2],
            beta: vec![0.0; 2 * 2],
            alpha: vec![0.0; 2 * 2],
        };
        let output = run_linear_attention_body_f32(
            &projections,
            2,
            1,
            2,
            1,
            1,
            2,
            LinearAttentionBodyWeights {
                value_head_layout: LinearValueHeadLayout::HfGrouped,
                conv_f32: &[1.0; 8],
                ssm_a_f32: &[-1.0; 2],
                dt_bias_f32: &[0.0; 2],
                norm_f32: &[1.0],
            },
            1.0e-6,
        )
        .unwrap();
        assert_eq!(output.gated_norm.len(), 4);
        assert!(output.gated_norm.iter().all(|value| value.is_finite()));
        assert!(
            output.gated_norm.iter().any(|value| value.abs() > 1.0e-6),
            "zero z must preserve the recurrent signal through sigmoid(0)=0.5"
        );

        let malformed = run_linear_attention_body_f32(
            &projections,
            2,
            2,
            3,
            1,
            1,
            2,
            LinearAttentionBodyWeights {
                value_head_layout: LinearValueHeadLayout::HfGrouped,
                conv_f32: &[1.0; 8],
                ssm_a_f32: &[-1.0; 3],
                dt_bias_f32: &[0.0; 3],
                norm_f32: &[1.0],
            },
            1.0e-6,
        );
        assert!(matches!(malformed, Err(PleError::InvalidGeometry(_))));
    }

    #[test]
    fn linear_attention_append_state_matches_prefill_and_failure_is_atomic() {
        let token_count = 5;
        let projections = LinearAttentionProjectionOutputs {
            qkv: (0..token_count * 4)
                .map(|index| (index as f32 + 1.0) / 17.0)
                .collect(),
            z: (0..token_count * 2)
                .map(|index| (index as f32 + 2.0) / 13.0)
                .collect(),
            beta: (0..token_count * 2)
                .map(|index| (index as f32 - 3.0) / 11.0)
                .collect(),
            alpha: (0..token_count * 2)
                .map(|index| (index as f32 - 7.0) / 19.0)
                .collect(),
        };
        let conv = [0.25f32, 0.5, 0.75, 1.0, 0.5, 0.25, 1.0, 0.75];
        let ssm_a = [-0.5f32, -0.75];
        let dt = [0.1f32, 0.2];
        let norm = [1.0f32];
        let weights = || LinearAttentionBodyWeights {
            value_head_layout: LinearValueHeadLayout::HfGrouped,
            conv_f32: &conv,
            ssm_a_f32: &ssm_a,
            dt_bias_f32: &dt,
            norm_f32: &norm,
        };
        let full = run_linear_attention_body_f32(
            &projections,
            token_count,
            1,
            2,
            1,
            1,
            2,
            weights(),
            1.0e-6,
        )
        .unwrap();
        let slice = |values: &[f32], width: usize, start: usize, end: usize| {
            values[start * width..end * width].to_vec()
        };
        let projection_slice = |start: usize, end: usize| LinearAttentionProjectionOutputs {
            qkv: slice(&projections.qkv, 4, start, end),
            z: slice(&projections.z, 2, start, end),
            beta: slice(&projections.beta, 2, start, end),
            alpha: slice(&projections.alpha, 2, start, end),
        };
        let mut state = LinearAttentionState::new(4, 2, 1, 1, 2).unwrap();
        let first = run_linear_attention_body_stateful_f32(
            &projection_slice(0, 2),
            2,
            1,
            2,
            1,
            1,
            2,
            weights(),
            1.0e-6,
            &mut state,
        )
        .unwrap();
        let second = run_linear_attention_body_stateful_f32(
            &projection_slice(2, token_count),
            token_count - 2,
            1,
            2,
            1,
            1,
            2,
            weights(),
            1.0e-6,
            &mut state,
        )
        .unwrap();
        let mut append_output = first.gated_norm;
        append_output.extend(second.gated_norm);
        assert_f32_bits_equal(&append_output, &full.gated_norm);
        assert_eq!(state.tokens_seen, token_count);

        let before_failure = state.clone();
        let mut malformed = projection_slice(0, 1);
        malformed.z.pop();
        assert!(run_linear_attention_body_stateful_f32(
            &malformed,
            1,
            1,
            2,
            1,
            1,
            2,
            weights(),
            1.0e-6,
            &mut state,
        )
        .is_err());
        assert_eq!(state, before_failure);
    }

    #[test]
    fn gguf_tiled_linear_heads_preserve_hf_math_and_cached_state() {
        let tokens = 5;
        let kd = 2;
        let vd = 2;
        let kernel = 3;
        for (kh, ratio) in [(2, 3), (3, 2)] {
            let vh = kh * ratio;
            let qk_width = 2 * kh * kd;
            let qkv_width = qk_width + vh * vd;
            // Implement the exporter permutation independently of body mapping.
            let tiled = |data: &[f32], rows: usize, prefix: usize, head_width: usize| {
                let width = prefix + vh * head_width;
                assert_eq!(data.len(), rows * width);
                let mut out = data.to_vec();
                for row in 0..rows {
                    for k in 0..kh {
                        for replica in 0..ratio {
                            let from = row * width + prefix + (k * ratio + replica) * head_width;
                            let to = row * width + prefix + (replica * kh + k) * head_width;
                            out[to..to + head_width]
                                .copy_from_slice(&data[from..from + head_width]);
                        }
                    }
                }
                out
            };
            let values = |n: usize, shift: usize| {
                (0..n)
                    .map(|i| (((i * 7 + shift) % 29) as f32 - 13.0) / 17.0)
                    .collect::<Vec<_>>()
            };
            let original = LinearAttentionProjectionOutputs {
                qkv: values(tokens * qkv_width, 1),
                z: values(tokens * vh * vd, 5),
                beta: values(tokens * vh, 9),
                alpha: values(tokens * vh, 13),
            };
            let exported = LinearAttentionProjectionOutputs {
                qkv: tiled(&original.qkv, tokens, qk_width, vd),
                z: tiled(&original.z, tokens, 0, vd),
                beta: tiled(&original.beta, tokens, 0, 1),
                alpha: tiled(&original.alpha, tokens, 0, 1),
            };
            let conv = values(qkv_width * kernel, 3);
            let a = (0..vh).map(|i| -0.1 * (i + 1) as f32).collect::<Vec<_>>();
            let dt = values(vh, 7);
            let exported_conv = tiled(&conv, 1, qk_width * kernel, vd * kernel);
            let exported_a = tiled(&a, 1, 0, 1);
            let exported_dt = tiled(&dt, 1, 0, 1);
            let weights = |layout| LinearAttentionBodyWeights {
                value_head_layout: layout,
                conv_f32: if layout == LinearValueHeadLayout::HfGrouped {
                    &conv
                } else {
                    &exported_conv
                },
                ssm_a_f32: if layout == LinearValueHeadLayout::HfGrouped {
                    &a
                } else {
                    &exported_a
                },
                dt_bias_f32: if layout == LinearValueHeadLayout::HfGrouped {
                    &dt
                } else {
                    &exported_dt
                },
                norm_f32: &[0.9, 1.1],
            };
            let mut grouped_state =
                LinearAttentionState::new(qkv_width, vh, kd, vd, kernel).unwrap();
            let mut tiled_state = grouped_state.clone();
            let grouped = run_linear_attention_body_stateful_f32(
                &original,
                tokens,
                kh,
                vh,
                kd,
                vd,
                kernel,
                weights(LinearValueHeadLayout::HfGrouped),
                1e-6,
                &mut grouped_state,
            )
            .unwrap();
            let exported_result = run_linear_attention_body_stateful_f32(
                &exported,
                tokens,
                kh,
                vh,
                kd,
                vd,
                kernel,
                weights(LinearValueHeadLayout::GgufTiled),
                1e-6,
                &mut tiled_state,
            )
            .unwrap();
            assert_f32_bits_equal(
                &exported_result.gated_norm,
                &tiled(&grouped.gated_norm, tokens, 0, vd),
            );
            assert_f32_bits_equal(
                &tiled_state.recurrent_state,
                &tiled(&grouped_state.recurrent_state, 1, 0, kd * vd),
            );
            assert_f32_bits_equal(
                &tiled_state.conv_history,
                &tiled(&grouped_state.conv_history, kernel - 1, qk_width, vd),
            );

            for (projection, layout, expected) in [
                (&original, LinearValueHeadLayout::HfGrouped, &grouped),
                (
                    &exported,
                    LinearValueHeadLayout::GgufTiled,
                    &exported_result,
                ),
            ] {
                let mut state = LinearAttentionState::new(qkv_width, vh, kd, vd, kernel).unwrap();
                let mut output = Vec::new();
                for token in 0..tokens {
                    let slice = |data: &[f32], width: usize| {
                        data[token * width..(token + 1) * width].to_vec()
                    };
                    let one = LinearAttentionProjectionOutputs {
                        qkv: slice(&projection.qkv, qkv_width),
                        z: slice(&projection.z, vh * vd),
                        beta: slice(&projection.beta, vh),
                        alpha: slice(&projection.alpha, vh),
                    };
                    output.extend(
                        run_linear_attention_body_stateful_f32(
                            &one,
                            1,
                            kh,
                            vh,
                            kd,
                            vd,
                            kernel,
                            weights(layout),
                            1e-6,
                            &mut state,
                        )
                        .unwrap()
                        .gated_norm,
                    );
                }
                assert_f32_bits_equal(&output, &expected.gated_norm);
                assert_eq!(
                    state,
                    if layout == LinearValueHeadLayout::HfGrouped {
                        grouped_state.clone()
                    } else {
                        tiled_state.clone()
                    }
                );
            }

            let before = tiled_state.clone();
            assert!(run_linear_attention_body_stateful_f32(
                &original,
                tokens,
                kh,
                vh,
                kd,
                vd,
                kernel,
                weights(LinearValueHeadLayout::HfGrouped),
                1e-6,
                &mut tiled_state,
            )
            .is_err());
            assert_eq!(tiled_state, before);
            let mut wrong_weights = weights(LinearValueHeadLayout::GgufTiled);
            wrong_weights.value_head_layout = LinearValueHeadLayout::HfGrouped;
            let wrong = run_linear_attention_body_f32(
                &exported,
                tokens,
                kh,
                vh,
                kd,
                vd,
                kernel,
                wrong_weights,
                1e-6,
            )
            .unwrap();
            assert_ne!(wrong.gated_norm, exported_result.gated_norm);
        }
    }

    #[test]
    fn linear_attention_output_projection_accepts_packed_q4_k() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let payload = vec![0u8; 2 * 144];
        let output =
            run_linear_attention_output_projection_f32(&[1.0; 2 * 256], 2, 256, &payload, geometry)
                .unwrap();
        assert_eq!(output, vec![0.0; 4]);
    }

    #[test]
    fn full_attention_output_projection_accepts_packed_q4_k() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let payload = vec![0u8; 2 * 144];
        let output =
            run_full_attention_output_projection_f32(&[1.0; 2 * 256], 2, 256, &payload, geometry)
                .unwrap();
        assert_eq!(output, vec![0.0; 4]);
    }

    #[test]
    fn generic_attention_output_accepts_classic_quant_and_rejects_wrong_shape() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let payload = q4_0_zeros(2, 32);
        let matrix = PackedMatrix {
            format: PackedFormat::Q4_0,
            payload: &payload,
            input_dim: 32,
            output_dim: 2,
        };
        let output =
            run_attention_output_projection_packed_f32(&[1.0; 2 * 32], 2, 32, matrix, geometry)
                .unwrap();
        assert_eq!(output, vec![0.0; 4]);

        let malformed = run_attention_output_projection_packed_f32(
            &[1.0; 2 * 32],
            2,
            32,
            PackedMatrix {
                input_dim: 64,
                ..matrix
            },
            geometry,
        );
        assert!(matches!(malformed, Err(PleError::InvalidGeometry(_))));
    }

    #[test]
    fn hyper_connection_scatter_preserves_each_stream() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 3,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let output = run_hyper_connection_scatter_f32(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[0.5, 1.0, 2.0],
            &[10.0, 20.0],
            1,
            geometry,
        )
        .unwrap();
        assert_eq!(output, vec![6.0, 12.0, 13.0, 24.0, 25.0, 46.0]);
    }

    #[test]
    fn sparse_router_selects_and_normalizes_top_experts() {
        let geometry = PleGeometry {
            hidden_size: 2,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let mut router = Vec::new();
        for bits in [0x3f80u16, 0x4000u16, 0xbf80u16] {
            for _ in 0..2 {
                router.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let output = run_sparse_router_f32(&[1.0, 1.0], 1, 3, 2, true, &router, geometry).unwrap();
        assert_eq!(output.expert_indices, vec![1, 0]);
        assert!((output.scores.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn sparse_moe_requires_exact_selected_expert_sources() {
        let geometry = PleGeometry {
            hidden_size: 64,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let expert_matrix = q2_ones(64, 64);
        let shared_gate = bf16_ones(64);
        let sources = [SparseExpertWeights {
            expert_index: 3,
            gate_q2_0: &expert_matrix,
            up_q2_0: &expert_matrix,
            down_q2_0: &expert_matrix,
        }];
        let shared = SharedExpertWeights {
            gate_q2_0: &expert_matrix,
            up_q2_0: &expert_matrix,
            down_q2_0: &expert_matrix,
            output_gate_bf16: &shared_gate,
        };
        let output =
            run_sparse_moe_f32(&[1.0; 64], 1, &[1.0], &[3], &sources, shared, 64, geometry)
                .unwrap();
        assert_eq!(output.output.len(), 64);
        assert!(output.output.iter().all(|value| value.is_finite()));

        let missing = run_sparse_moe_f32(
            &[1.0; 64],
            1,
            &[1.0],
            &[4],
            &sources,
            SharedExpertWeights {
                gate_q2_0: &expert_matrix,
                up_q2_0: &expert_matrix,
                down_q2_0: &expert_matrix,
                output_gate_bf16: &shared_gate,
            },
            64,
            geometry,
        );
        assert!(matches!(missing, Err(PleError::InvalidGeometry(_))));
    }

    #[test]
    fn packed_sparse_moe_accepts_classic_shared_down_projection() {
        let geometry = PleGeometry {
            hidden_size: 64,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let q2 = q2_ones(64, 64);
        let classic_down = q4_0_zeros(64, 64);
        let shared_gate = bf16_ones(64);
        let experts = [PackedSparseExpertWeights {
            expert_index: 3,
            gate: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: &q2,
                input_dim: 64,
                output_dim: 64,
            },
            up: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: &q2,
                input_dim: 64,
                output_dim: 64,
            },
            down: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: &q2,
                input_dim: 64,
                output_dim: 64,
            },
        }];
        let shared = PackedSharedExpertWeights {
            gate: experts[0].gate,
            up: experts[0].up,
            down: PackedMatrix {
                format: PackedFormat::Q4_0,
                payload: &classic_down,
                input_dim: 64,
                output_dim: 64,
            },
            output_gate: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: &shared_gate,
                input_dim: 64,
                output_dim: 1,
            },
        };
        let output =
            run_sparse_moe_packed_f32(&[1.0; 64], 1, &[1.0], &[3], &experts, shared, 64, geometry)
                .unwrap();
        assert_eq!(output.shared, vec![0.0; 64]);
        assert!(output.routed.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn sparse_moe_groups_repeated_expert_rows_before_deterministic_scatter() {
        #[derive(Debug, Default)]
        struct RecordingProvider {
            projects: std::cell::RefCell<Vec<usize>>,
            pairs: std::cell::RefCell<Vec<usize>>,
        }

        impl PackedLinearProvider for RecordingProvider {
            fn provider_id(&self) -> &'static str {
                "test.recording.packed_linear.v1"
            }

            fn project(
                &self,
                matrix: PackedMatrix<'_>,
                input: &[f32],
                batch: usize,
            ) -> Result<Vec<f32>, String> {
                self.projects.borrow_mut().push(batch);
                project_packed_batch(matrix, input, batch).map_err(|error| error.to_string())
            }

            fn project_pair(
                &self,
                first: PackedMatrix<'_>,
                second: PackedMatrix<'_>,
                input: &[f32],
                batch: usize,
            ) -> Result<(Vec<f32>, Vec<f32>), String> {
                self.pairs.borrow_mut().push(batch);
                Ok((
                    project_packed_batch(first, input, batch).map_err(|error| error.to_string())?,
                    project_packed_batch(second, input, batch)
                        .map_err(|error| error.to_string())?,
                ))
            }
        }

        let geometry = PleGeometry {
            hidden_size: 64,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let q2 = q2_ones(64, 64);
        let shared_gate = bf16_ones(64);
        let experts = [PackedSparseExpertWeights {
            expert_index: 3,
            gate: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: &q2,
                input_dim: 64,
                output_dim: 64,
            },
            up: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: &q2,
                input_dim: 64,
                output_dim: 64,
            },
            down: PackedMatrix {
                format: PackedFormat::Q2_0,
                payload: &q2,
                input_dim: 64,
                output_dim: 64,
            },
        }];
        let shared = PackedSharedExpertWeights {
            gate: experts[0].gate,
            up: experts[0].up,
            down: experts[0].down,
            output_gate: PackedMatrix {
                format: PackedFormat::Bf16,
                payload: &shared_gate,
                input_dim: 64,
                output_dim: 1,
            },
        };
        let provider = RecordingProvider::default();
        let output = run_sparse_moe_packed_with_provider(
            &provider,
            &[1.0; 128],
            2,
            &[1.0, 1.0],
            &[3, 3],
            &experts,
            shared,
            64,
            geometry,
        )
        .unwrap();
        assert_eq!(provider.projects.into_inner(), vec![2; 3]);
        assert_eq!(provider.pairs.into_inner(), vec![2; 2]);
        assert_f32_bits_equal(&output.routed[..64], &output.routed[64..]);
        assert_f32_bits_equal(&output.shared[..64], &output.shared[64..]);
    }

    #[test]
    fn output_head_topk_uses_provider_without_materializing_full_logits() {
        #[derive(Debug)]
        struct TopKProvider;

        impl PackedLinearProvider for TopKProvider {
            fn provider_id(&self) -> &'static str {
                "test.topk.provider.v1"
            }

            fn project(
                &self,
                _matrix: PackedMatrix<'_>,
                _input: &[f32],
                _batch: usize,
            ) -> Result<Vec<f32>, String> {
                Err("full projection must not execute".into())
            }

            fn project_topk(
                &self,
                _matrix: PackedMatrix<'_>,
                _input: &[f32],
                batch: usize,
                top_k: usize,
            ) -> Result<Option<PackedTopKOutputs>, String> {
                Ok(Some(PackedTopKOutputs {
                    token_ids: vec![3, 1],
                    logit_values: vec![8.0, 7.0],
                    rows: batch,
                    top_k,
                }))
            }
        }

        let geometry = PleGeometry {
            hidden_size: 4,
            hc_count: 1,
            conv_kernel_size: 1,
            conv_dilation: 1,
            rms_norm_eps: 1.0e-6,
        };
        let payload = bf16_ones(4 * 5);
        let output = run_output_head_topk_packed_with_provider(
            &TopKProvider,
            &[1.0; 4],
            1,
            2,
            PackedMatrix {
                format: PackedFormat::Bf16,
                payload: &payload,
                input_dim: 4,
                output_dim: 5,
            },
            geometry,
        )
        .unwrap();
        assert_eq!(output.token_ids, vec![3, 1]);
        assert_eq!(output.logit_values, vec![8.0, 7.0]);
    }

    #[test]
    fn deterministic_host_topk_breaks_equal_logit_ties_by_token_id() {
        let output = deterministic_host_topk(&[2.0, 4.0, 4.0, 1.0], 1, 4, 3).unwrap();
        assert_eq!(output.token_ids, vec![1, 2, 0]);
        assert_eq!(output.logit_values, vec![4.0, 4.0, 2.0]);
    }

    #[test]
    fn sparse_router_partial_selection_matches_full_sort() {
        let logits = vec![
            4.0, -2.0, 4.0, 0.5, 1.0, 3.0, 3.0, -1.0, 0.0, 2.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0,
            1.0, 0.0, -1.0,
        ];
        let mut expected_scores = Vec::new();
        let mut expected_indices = Vec::new();
        for row in logits.chunks_exact(10) {
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probabilities = row
                .iter()
                .map(|value| (*value - maximum).exp())
                .collect::<Vec<_>>();
            let sum = probabilities.iter().copied().sum::<f32>();
            for probability in &mut probabilities {
                *probability /= sum;
            }
            let mut ranked = (0..row.len()).collect::<Vec<_>>();
            ranked.sort_unstable_by(|left, right| {
                probabilities[*right]
                    .total_cmp(&probabilities[*left])
                    .then_with(|| left.cmp(right))
            });
            let selected = &ranked[..3];
            let selected_sum = selected
                .iter()
                .fold(0.0f32, |acc, index| acc + probabilities[*index]);
            for index in selected {
                expected_indices.push(*index);
                expected_scores.push(probabilities[*index] / selected_sum);
            }
        }

        let output = run_sparse_router_from_logits_partial(logits, 2, 10, 3, true).unwrap();
        assert_eq!(output.expert_indices, expected_indices);
        assert_f32_bits_equal(&output.scores, &expected_scores);
    }

    #[test]
    fn normalized_sparse_router_topk_accepts_compact_device_route() {
        let output =
            accept_sparse_router_normalized_topk(vec![0.5, 0.3, 0.2], vec![7, 2, 9], 1, 10, 3)
                .unwrap();
        assert!(output.logits.is_empty());
        assert_eq!(output.scores, vec![0.5, 0.3, 0.2]);
        assert_eq!(output.expert_indices, vec![7, 2, 9]);
    }

    #[test]
    fn normalized_sparse_router_topk_rejects_duplicate_expert() {
        let error =
            accept_sparse_router_normalized_topk(vec![0.6, 0.4], vec![3, 3], 1, 8, 2).unwrap_err();
        assert!(matches!(
            error,
            PleError::InvalidGeometry("normalized sparse router duplicate expert index")
        ));
    }
}
