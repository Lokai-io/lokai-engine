//! Reusable Qwen4Exp text executor and strict tensor-role contract.

use crate::{
    run_attention_output_projection_packed_with_provider, run_full_attention_body_stateful_f32,
    run_gated_full_attention_input_projections_packed_with_provider,
    run_gated_linear_attention_input_projections_packed_with_provider,
    run_gated_residual_boundary_with_provider, run_hyper_connection_mixer_with_provider,
    run_hyper_connection_scatter_f32, run_mtp_prefc_with_provider,
    run_output_head_packed_with_provider, run_output_head_topk_packed_with_provider,
    run_ple_f32_stateful_with_provider, run_sparse_moe_packed_with_provider,
    run_sparse_router_with_provider, FullAttentionBodyWeights, FullAttentionState,
    GatedResidualWeights, HyperConnectionMixerWeights, LinearAttentionBodyWeights,
    LinearAttentionState, MtpPreFcOutputs, MtpPreFcWeights, PackedFullAttentionProjectionWeights,
    PackedLinearAttentionProjectionWeights, PackedLinearLayerLeaseCompletion,
    PackedLinearLayerSpanCompletion, PackedLinearProvider, PackedSharedExpertWeights,
    PackedSparseExpertWeights, PackedTerminalTopKOutputs, PackedTopKOutputs, PleConvolutionState,
    PleError, PleGeometry, PleWeights, ReferenceCpuPackedLinearProvider,
};
use lokai_quant_dispatch::PackedMatrix;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

struct LayerTileExecution {
    layer_index: Option<usize>,
    input_device_state: Option<u64>,
    output_device_state: Option<u64>,
    prompt_destination: Option<(u64, usize)>,
}

fn graph_replay_layer_limit(layer: usize, layer_count: usize, ple_layers: &[usize]) -> usize {
    ple_layers.iter().copied().filter(|index| *index >= layer)
        .min().unwrap_or(layer_count).min(layer_count)
}

struct PromptLayerTilesGuard<'a> {
    provider: &'a dyn PackedLinearProvider,
    finished: bool,
}

impl PromptLayerTilesGuard<'_> {
    fn finish(&mut self) -> Result<(), ExecutorError> {
        self.provider.finish_prompt_layer_tiles().map_err(PleError::PackedLinearProvider)?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for PromptLayerTilesGuard<'_> {
    fn drop(&mut self) {
        if !self.finished { self.provider.cancel_prompt_layer_tiles(); }
    }
}

struct PromptLayerTiming {
    layer: usize,
    rows: usize,
    started: Instant,
    catalog_us: u128,
    ple_read_us: u128,
}

impl Drop for PromptLayerTiming {
    fn drop(&mut self) {
        eprintln!(
            "qwen4exp_prompt_layer_host_wall:layer={}:rows={}:catalog_us={}:ple_read_us={}:total_us={}",
            self.layer, self.rows, self.catalog_us, self.ple_read_us,
            self.started.elapsed().as_micros(),
        );
    }
}

struct PackedLinearLayerLeaseGuard<'a> {
    provider: &'a dyn PackedLinearProvider,
    lease_id: Option<u64>,
}

impl<'a> PackedLinearLayerLeaseGuard<'a> {
    fn new(provider: &'a dyn PackedLinearProvider, lease_id: u64) -> Self {
        Self {
            provider,
            lease_id: Some(lease_id),
        }
    }

    fn disarm(&mut self) {
        self.lease_id = None;
    }

    fn id(&self) -> Result<u64, ExecutorError> {
        self.lease_id
            .ok_or(ExecutorError::InvalidState("consumed device layer lease"))
    }
}

impl Drop for PackedLinearLayerLeaseGuard<'_> {
    fn drop(&mut self) {
        if let Some(lease_id) = self.lease_id.take() {
            self.provider.cancel_sparse_moe_layer_lease(lease_id);
        }
    }
}

fn materialize_packed_linear_layer_state(
    provider: &dyn PackedLinearProvider,
    guard: &mut Option<PackedLinearLayerLeaseGuard<'_>>,
) -> Result<Vec<f32>, ExecutorError> {
    let state = guard
        .as_mut()
        .ok_or(ExecutorError::InvalidState("missing device layer state"))?;
    let state_id = state.id()?;
    let output = provider
        .materialize_layer_device_state(state_id)
        .map_err(PleError::PackedLinearProvider)?
        .ok_or(ExecutorError::InvalidState(
            "device layer state materialization unavailable",
        ))?;
    state.disarm();
    *guard = None;
    Ok(output)
}

fn materialize_packed_linear_layer_tail(
    provider: &dyn PackedLinearProvider,
    guard: &mut Option<PackedLinearLayerLeaseGuard<'_>>,
    keep_rows: usize,
) -> Result<Vec<f32>, ExecutorError> {
    let state = guard.as_mut().ok_or(ExecutorError::InvalidState("missing device layer tail"))?;
    let output = provider.materialize_layer_device_state_tail(state.id()?, keep_rows)
        .map_err(PleError::PackedLinearProvider)?
        .ok_or(ExecutorError::InvalidState("device layer tail unavailable"))?;
    state.disarm();
    *guard = None;
    Ok(output)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    Linear,
    Indexed,
}

fn layer_can_consume_device_state(
    kind: AttentionKind,
    full_attention_device_lease_enabled: bool,
    is_ple_layer: bool,
    ple_device_state_enabled: bool,
) -> bool {
    if is_ple_layer {
        ple_device_state_enabled
    } else {
        matches!(kind, AttentionKind::Linear)
            || (matches!(kind, AttentionKind::Indexed) && full_attention_device_lease_enabled)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ExpTopology {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub layer_kinds: Vec<AttentionKind>,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embedding_dim: usize,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_table_rows: usize,
    pub ple_conv_kernel: usize,
    pub ple_conv_dilation: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel: usize,
    pub full_num_attention_heads: usize,
    pub full_num_key_value_heads: usize,
    pub full_head_dim: usize,
    pub index_num_attention_heads: usize,
    pub index_head_dim: usize,
    pub index_compression_ratio: usize,
    pub index_token_budget: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub expert_count: usize,
    pub experts_per_token: usize,
    pub expert_intermediate_size: usize,
    pub normalize_expert_weights: bool,
    pub rms_norm_eps: f32,
    pub expert_catalog_layer_offset: usize,
    pub expert_catalog_layer_count: usize,
}

impl Qwen4ExpTopology {
    pub fn qwen38_flash_next() -> Self {
        let layer_kinds = (0..48)
            .map(|layer| {
                if (layer + 1) % 4 == 0 {
                    AttentionKind::Indexed
                } else {
                    AttentionKind::Linear
                }
            })
            .collect();
        Self {
            hidden_size: 2560,
            vocab_size: 248_320,
            hc_count: 4,
            hc_low_rank: 320,
            layer_kinds,
            ple_layer_ids: vec![1],
            ple_embedding_dim: 2560,
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_table_rows: 320_001_536,
            ple_conv_kernel: 4,
            ple_conv_dilation: 3,
            linear_num_key_heads: 16,
            linear_num_value_heads: 48,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel: 4,
            full_num_attention_heads: 24,
            full_num_key_value_heads: 2,
            full_head_dim: 256,
            index_num_attention_heads: 4,
            index_head_dim: 128,
            index_compression_ratio: 4,
            index_token_budget: 2048,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            expert_count: 512,
            experts_per_token: 10,
            expert_intermediate_size: 640,
            normalize_expert_weights: true,
            rms_norm_eps: 1.0e-6,
            expert_catalog_layer_offset: 0,
            expert_catalog_layer_count: 49,
        }
    }

    pub fn qwen38_flash_next_mtp() -> Self {
        let mut topology = Self::qwen38_flash_next();
        topology.layer_kinds = vec![AttentionKind::Indexed];
        topology.ple_layer_ids.clear();
        topology.expert_catalog_layer_offset = 48;
        topology
    }

    pub fn geometry(&self) -> PleGeometry {
        PleGeometry {
            hidden_size: self.hidden_size,
            hc_count: self.hc_count,
            conv_kernel_size: self.ple_conv_kernel,
            conv_dilation: self.ple_conv_dilation,
            rms_norm_eps: self.rms_norm_eps,
        }
    }

    pub fn runtime_layer_index(&self, layer_index: usize) -> Result<usize, ExecutorError> {
        self.expert_catalog_layer_offset
            .checked_add(layer_index)
            .filter(|runtime_layer_index| *runtime_layer_index < self.expert_catalog_layer_count)
            .ok_or(ExecutorError::InvalidState(
                "runtime layer index outside execution domain",
            ))
    }

    pub fn validate(&self) -> Result<(), ExecutorError> {
        if self.hidden_size == 0
            || self.vocab_size == 0
            || self.hc_count == 0
            || self.hc_low_rank == 0
            || self.layer_kinds.is_empty()
            || self.expert_count == 0
            || self.experts_per_token == 0
            || self.expert_intermediate_size == 0
            || self.ple_ngram_size < 2
            || self.ple_heads_per_ngram == 0
            || self.ple_embedding_dim == 0
            || self.ple_conv_kernel == 0
            || self.ple_conv_dilation == 0
            || self.linear_num_key_heads == 0
            || self.linear_num_value_heads == 0
            || self.linear_key_head_dim == 0
            || self.linear_value_head_dim == 0
            || self.linear_conv_kernel == 0
            || self.full_num_attention_heads == 0
            || self.full_num_key_value_heads == 0
            || self.full_head_dim == 0
            || self.index_num_attention_heads == 0
            || self.index_head_dim == 0
            || self.expert_catalog_layer_count == 0
            || self
                .expert_catalog_layer_offset
                .checked_add(self.layer_kinds.len())
                .is_none_or(|end| end > self.expert_catalog_layer_count)
        {
            return Err(ExecutorError::InvalidTopology(
                "zero architecture dimension",
            ));
        }
        if self.experts_per_token > self.expert_count
            || self.linear_num_value_heads % self.linear_num_key_heads != 0
            || self.full_num_attention_heads % self.full_num_key_value_heads != 0
            || self.rotary_dim == 0
            || self.rotary_dim > self.full_head_dim
            || self.rotary_dim > self.index_head_dim
            || self.rotary_dim % 2 != 0
            || self.index_compression_ratio == 0
            || self.index_token_budget < self.index_compression_ratio
            || self.index_token_budget % self.index_compression_ratio != 0
        {
            return Err(ExecutorError::InvalidTopology(
                "incompatible architecture dimensions",
            ));
        }
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err(ExecutorError::InvalidTopology(
                "invalid floating-point constant",
            ));
        }
        if self
            .ple_layer_ids
            .iter()
            .any(|layer| *layer >= self.layer_kinds.len())
        {
            return Err(ExecutorError::InvalidTopology("PLE layer outside decoder"));
        }
        let ple_heads = (self.ple_ngram_size - 1)
            .checked_mul(self.ple_heads_per_ngram)
            .ok_or(ExecutorError::InvalidTopology("PLE head count overflow"))?;
        if self.ple_embedding_dim % ple_heads != 0 || self.ple_table_rows == 0 {
            return Err(ExecutorError::InvalidTopology("PLE table geometry"));
        }
        Ok(())
    }

    fn linear_key_dim(&self) -> Result<usize, ExecutorError> {
        checked_mul(
            self.linear_num_key_heads,
            self.linear_key_head_dim,
            "linear key width",
        )
    }

    fn linear_value_dim(&self) -> Result<usize, ExecutorError> {
        checked_mul(
            self.linear_num_value_heads,
            self.linear_value_head_dim,
            "linear value width",
        )
    }

    fn linear_qkv_dim(&self) -> Result<usize, ExecutorError> {
        self.linear_key_dim()?
            .checked_mul(2)
            .and_then(|value| value.checked_add(self.linear_value_dim().ok()?))
            .ok_or(ExecutorError::InvalidTopology("linear QKV width overflow"))
    }

    fn full_attention_width(&self) -> Result<usize, ExecutorError> {
        checked_mul(
            self.full_num_attention_heads,
            self.full_head_dim,
            "full attention width",
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct TensorDescriptor<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInventoryReceipt {
    pub expected_count: usize,
    pub observed_count: usize,
    pub linear_layers: usize,
    pub indexed_layers: usize,
    pub ple_layers: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InventoryError {
    Duplicate(String),
    Missing(String),
    Unexpected(String),
    ShapeMismatch {
        name: String,
        actual: Vec<usize>,
        expected: Vec<usize>,
    },
    InvalidTopology(String),
}

impl fmt::Display for InventoryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Duplicate(name) => write!(formatter, "duplicate Qwen4Exp tensor {name}"),
            Self::Missing(name) => write!(formatter, "missing Qwen4Exp tensor {name}"),
            Self::Unexpected(name) => write!(formatter, "unexpected Qwen4Exp tensor {name}"),
            Self::ShapeMismatch {
                name,
                actual,
                expected,
            } => write!(
                formatter,
                "Qwen4Exp tensor {name} has shape {actual:?}; expected {expected:?}"
            ),
            Self::InvalidTopology(detail) => {
                write!(formatter, "invalid Qwen4Exp topology: {detail}")
            }
        }
    }
}

impl Error for InventoryError {}

pub fn expected_text_tensor_specs(
    topology: &Qwen4ExpTopology,
) -> Result<Vec<TensorSpec>, InventoryError> {
    topology
        .validate()
        .map_err(|error| InventoryError::InvalidTopology(error.to_string()))?;
    let hyper_width = topology
        .hidden_size
        .checked_mul(topology.hc_count)
        .ok_or_else(|| InventoryError::InvalidTopology("hyper width overflow".to_owned()))?;
    let checked = |left: usize, right: usize, label: &str| {
        left.checked_mul(right)
            .ok_or_else(|| InventoryError::InvalidTopology(format!("{label} overflow")))
    };
    let linear_key_dim = checked(
        topology.linear_num_key_heads,
        topology.linear_key_head_dim,
        "linear key width",
    )?;
    let linear_value_dim = checked(
        topology.linear_num_value_heads,
        topology.linear_value_head_dim,
        "linear value width",
    )?;
    let linear_qkv_dim = checked(2, linear_key_dim, "linear QK width")?
        .checked_add(linear_value_dim)
        .ok_or_else(|| InventoryError::InvalidTopology("linear QKV width overflow".to_owned()))?;
    let full_width = checked(
        topology.full_num_attention_heads,
        topology.full_head_dim,
        "full attention width",
    )?;
    let full_kv_width = checked(
        topology.full_num_key_value_heads,
        topology.full_head_dim,
        "full KV width",
    )?;
    let index_query_width = checked(
        topology.index_num_attention_heads,
        topology.index_head_dim,
        "index query width",
    )?;
    let full_query_gate_width = checked(2, full_width, "full query/gate width")?;
    let mut specs = vec![
        spec(
            "output.weight",
            &[topology.hidden_size, topology.vocab_size],
        ),
        spec(
            "output_hc_down.weight",
            &[hyper_width, topology.hc_low_rank],
        ),
        spec("output_hc_norm.weight", &[hyper_width]),
        spec("output_hc_up.weight", &[topology.hc_low_rank, hyper_width]),
        spec(
            "token_embd.weight",
            &[topology.hidden_size, topology.vocab_size],
        ),
    ];
    if !topology.ple_layer_ids.is_empty() {
        let heads = (topology.ple_ngram_size - 1) * topology.ple_heads_per_ngram;
        let ple_row_width = topology.ple_embedding_dim / heads;
        specs.push(spec(
            "per_layer_token_embd.weight",
            &[ple_row_width, topology.ple_table_rows],
        ));
    }

    for (layer, kind) in topology.layer_kinds.iter().enumerate() {
        let prefix = format!("blk.{layer}.");
        for (suffix, shape) in [
            (
                "ffn_down_exps.weight",
                vec![
                    topology.expert_intermediate_size,
                    topology.hidden_size,
                    topology.expert_count,
                ],
            ),
            (
                "ffn_down_shexp.weight",
                vec![topology.expert_intermediate_size, topology.hidden_size],
            ),
            (
                "ffn_gate_exps.weight",
                vec![
                    topology.hidden_size,
                    topology.expert_intermediate_size,
                    topology.expert_count,
                ],
            ),
            (
                "ffn_gate_inp.weight",
                vec![topology.hidden_size, topology.expert_count],
            ),
            ("ffn_gate_inp_shexp.weight", vec![topology.hidden_size]),
            (
                "ffn_gate_shexp.weight",
                vec![topology.hidden_size, topology.expert_intermediate_size],
            ),
            (
                "ffn_up_exps.weight",
                vec![
                    topology.hidden_size,
                    topology.expert_intermediate_size,
                    topology.expert_count,
                ],
            ),
            (
                "ffn_up_shexp.weight",
                vec![topology.hidden_size, topology.expert_intermediate_size],
            ),
            (
                "hc_attn_down.weight",
                vec![hyper_width, topology.hc_low_rank],
            ),
            (
                "hc_attn_inject.weight",
                vec![hyper_width, topology.hc_count],
            ),
            ("hc_attn_norm.weight", vec![hyper_width]),
            ("hc_attn_up.weight", vec![topology.hc_low_rank, hyper_width]),
            (
                "hc_ffn_down.weight",
                vec![hyper_width, topology.hc_low_rank],
            ),
            ("hc_ffn_inject.weight", vec![hyper_width, topology.hc_count]),
            ("hc_ffn_norm.weight", vec![hyper_width]),
            ("hc_ffn_up.weight", vec![topology.hc_low_rank, hyper_width]),
        ] {
            specs.push(TensorSpec {
                name: format!("{prefix}{suffix}"),
                shape,
            });
        }
        match kind {
            AttentionKind::Linear => {
                for (suffix, shape) in [
                    (
                        "attn_gate.weight",
                        vec![topology.hidden_size, linear_value_dim],
                    ),
                    (
                        "attn_qkv.weight",
                        vec![topology.hidden_size, linear_qkv_dim],
                    ),
                    ("ssm_a", vec![topology.linear_num_value_heads]),
                    (
                        "ssm_alpha.weight",
                        vec![topology.hidden_size, topology.linear_num_value_heads],
                    ),
                    (
                        "ssm_beta.weight",
                        vec![topology.hidden_size, topology.linear_num_value_heads],
                    ),
                    (
                        "ssm_conv1d.weight",
                        vec![topology.linear_conv_kernel, linear_qkv_dim],
                    ),
                    ("ssm_dt.bias", vec![topology.linear_num_value_heads]),
                    ("ssm_norm.weight", vec![topology.linear_value_head_dim]),
                    (
                        "ssm_out.weight",
                        vec![linear_value_dim, topology.hidden_size],
                    ),
                ] {
                    specs.push(TensorSpec {
                        name: format!("{prefix}{suffix}"),
                        shape,
                    });
                }
            }
            AttentionKind::Indexed => {
                for (suffix, shape) in [
                    ("attn_k.weight", vec![topology.hidden_size, full_kv_width]),
                    ("attn_k_norm.weight", vec![topology.full_head_dim]),
                    ("attn_output.weight", vec![full_width, topology.hidden_size]),
                    (
                        "attn_q.weight",
                        vec![topology.hidden_size, full_query_gate_width],
                    ),
                    ("attn_q_norm.weight", vec![topology.full_head_dim]),
                    ("attn_v.weight", vec![topology.hidden_size, full_kv_width]),
                    ("indexer.k_norm.weight", vec![topology.index_head_dim]),
                    (
                        "indexer.k_proj.weight",
                        vec![topology.hidden_size, topology.index_head_dim],
                    ),
                    ("indexer.q_norm.weight", vec![topology.index_head_dim]),
                    (
                        "indexer.q_proj.weight",
                        vec![topology.hidden_size, index_query_width],
                    ),
                ] {
                    specs.push(TensorSpec {
                        name: format!("{prefix}{suffix}"),
                        shape,
                    });
                }
            }
        }
        if topology.ple_layer_ids.contains(&layer) {
            for (suffix, shape) in [
                (
                    "ple_conv1d.weight",
                    vec![topology.ple_conv_kernel, hyper_width],
                ),
                (
                    "ple_key.weight",
                    vec![topology.ple_embedding_dim, hyper_width],
                ),
                ("ple_norm_conv.weight", vec![hyper_width]),
                ("ple_norm_key.weight", vec![hyper_width]),
                ("ple_norm_query.weight", vec![hyper_width]),
                (
                    "ple_value.weight",
                    vec![topology.ple_embedding_dim, topology.hidden_size],
                ),
            ] {
                specs.push(TensorSpec {
                    name: format!("{prefix}{suffix}"),
                    shape,
                });
            }
        }
    }
    specs.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(specs)
}

pub fn validate_text_tensor_inventory(
    topology: &Qwen4ExpTopology,
    observed: &[TensorDescriptor<'_>],
) -> Result<TensorInventoryReceipt, InventoryError> {
    let expected = expected_text_tensor_specs(topology)?;
    let mut observed_by_name = BTreeMap::new();
    for descriptor in observed {
        if observed_by_name
            .insert(descriptor.name, descriptor.shape)
            .is_some()
        {
            return Err(InventoryError::Duplicate(descriptor.name.to_owned()));
        }
    }
    let expected_names = expected
        .iter()
        .map(|item| item.name.as_str())
        .collect::<BTreeSet<_>>();
    for name in observed_by_name.keys() {
        if !expected_names.contains(name) {
            return Err(InventoryError::Unexpected((*name).to_owned()));
        }
    }
    for item in &expected {
        let actual = observed_by_name
            .get(item.name.as_str())
            .ok_or_else(|| InventoryError::Missing(item.name.clone()))?;
        if *actual != item.shape.as_slice() {
            return Err(InventoryError::ShapeMismatch {
                name: item.name.clone(),
                actual: actual.to_vec(),
                expected: item.shape.clone(),
            });
        }
    }
    Ok(TensorInventoryReceipt {
        expected_count: expected.len(),
        observed_count: observed.len(),
        linear_layers: topology
            .layer_kinds
            .iter()
            .filter(|kind| **kind == AttentionKind::Linear)
            .count(),
        indexed_layers: topology
            .layer_kinds
            .iter()
            .filter(|kind| **kind == AttentionKind::Indexed)
            .count(),
        ple_layers: topology.ple_layer_ids.len(),
    })
}

fn spec(name: &str, shape: &[usize]) -> TensorSpec {
    TensorSpec {
        name: name.to_owned(),
        shape: shape.to_vec(),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum LayerSequenceState {
    Linear(LinearAttentionState),
    Indexed(FullAttentionState),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ExpSequenceState {
    pub topology: Qwen4ExpTopology,
    pub layers: Vec<LayerSequenceState>,
    pub ple: Option<PleConvolutionState>,
    pub recent_token_ids: Vec<u32>,
    image_prompt: Option<crate::image_prompt::ImagePrompt>,
    pub tokens_seen: usize,
    pub valid: bool,
}

impl Qwen4ExpSequenceState {
    pub fn bind_image(&mut self, ids: &[u32], grid: [usize; 3], values: Vec<f32>)
        -> Result<crate::image_prompt::ImageLayout, ExecutorError>
    {
        if !self.valid || self.tokens_seen != 0 || self.image_prompt.is_some()
            || self.topology.rotary_dim != 64 || self.topology.vocab_size <= 248_056
        {
            return Err(ExecutorError::InvalidState("image needs a fresh compatible sequence"));
        }
        let layout = crate::image_prompt::ImageLayout::from_prompt(ids, grid)?;
        self.image_prompt = Some(crate::image_prompt::ImagePrompt::new(
            layout, self.topology.hidden_size, values,
        )?);
        Ok(layout)
    }

    pub fn finish_image_prefill(&mut self) -> Result<(), ExecutorError> {
        if let Some(image) = &mut self.image_prompt {
            image.finish(self.tokens_seen)?;
        }
        Ok(())
    }

    pub fn image_layout(&self) -> Option<crate::image_prompt::ImageLayout> {
        self.image_prompt.as_ref().map(|image| image.layout)
    }

    pub fn new(topology: Qwen4ExpTopology) -> Result<Self, ExecutorError> {
        topology.validate()?;
        let linear_qkv_dim = topology.linear_qkv_dim()?;
        let mut layers = Vec::with_capacity(topology.layer_kinds.len());
        for kind in &topology.layer_kinds {
            layers.push(match kind {
                AttentionKind::Linear => LayerSequenceState::Linear(LinearAttentionState::new(
                    linear_qkv_dim,
                    topology.linear_num_value_heads,
                    topology.linear_key_head_dim,
                    topology.linear_value_head_dim,
                    topology.linear_conv_kernel,
                )?),
                AttentionKind::Indexed => LayerSequenceState::Indexed(FullAttentionState::new(
                    topology.full_num_key_value_heads,
                    topology.full_head_dim,
                    topology.index_head_dim,
                    topology.rotary_dim,
                )?),
            });
        }
        let ple = if topology.ple_layer_ids.is_empty() {
            None
        } else {
            Some(PleConvolutionState::new(topology.geometry())?)
        };
        Ok(Self {
            topology,
            layers,
            ple,
            recent_token_ids: Vec::new(),
            image_prompt: None,
            tokens_seen: 0,
            valid: true,
        })
    }
}

pub trait Qwen4ExpRuntimeSource {
    type Error: fmt::Display;

    fn token_embeddings_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>, Self::Error>;
    /// Optional little-endian BF16 rows for prompt entry, before hyper replication.
    fn prompt_token_rows_bf16(&self, _token_ids: &[u32]) -> Result<Option<Vec<u8>>, Self::Error> {
        Ok(None)
    }
    fn ple_embeddings_f32(
        &self,
        layer_index: usize,
        previous_token_ids: &[u32],
        token_ids: &[u32],
    ) -> Result<Vec<f32>, Self::Error>;
    fn ple_weights(&self, layer_index: usize) -> Result<PleWeights<'_>, Self::Error>;
    fn attention_hyper_weights(
        &self,
        layer_index: usize,
    ) -> Result<GatedResidualWeights<'_>, Self::Error>;
    fn linear_projection_weights(
        &self,
        layer_index: usize,
    ) -> Result<PackedLinearAttentionProjectionWeights<'_>, Self::Error>;
    fn linear_body_weights(
        &self,
        layer_index: usize,
    ) -> Result<LinearAttentionBodyWeights<'_>, Self::Error>;
    fn full_projection_weights(
        &self,
        layer_index: usize,
    ) -> Result<PackedFullAttentionProjectionWeights<'_>, Self::Error>;
    fn full_body_weights(
        &self,
        layer_index: usize,
    ) -> Result<FullAttentionBodyWeights<'_>, Self::Error>;
    fn attention_output_weight(&self, layer_index: usize) -> Result<PackedMatrix<'_>, Self::Error>;
    fn ffn_hyper_weights(
        &self,
        layer_index: usize,
    ) -> Result<GatedResidualWeights<'_>, Self::Error>;
    fn router_bf16(&self, layer_index: usize) -> Result<&[u8], Self::Error>;
    fn selected_experts(
        &self,
        layer_index: usize,
        expert_indices: &[usize],
    ) -> Result<Vec<PackedSparseExpertWeights<'_>>, Self::Error>;
    fn shared_expert(
        &self,
        layer_index: usize,
    ) -> Result<PackedSharedExpertWeights<'_>, Self::Error>;
    fn terminal_mixer_weights(&self) -> Result<HyperConnectionMixerWeights<'_>, Self::Error>;
    fn output_head(&self) -> Result<PackedMatrix<'_>, Self::Error>;
}

#[derive(Debug, Clone)]
pub struct Qwen4ExpChunkOutput {
    pub hidden_states: Vec<f32>,
    pub logits: Vec<f32>,
    pub terminal_topk: Option<PackedTopKOutputs>,
    pub logits_token_count: usize,
    pub tokens_seen: usize,
    pub prompt_workspace_released_bytes: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ExpRoutingTraceRecord {
    pub token_offset: usize,
    pub layer_index: usize,
    pub expert_indices: Vec<usize>,
    pub scores: Vec<f32>,
}

fn prompt_layer_tile_ranges(rows: usize, tile_rows: usize)
    -> impl Iterator<Item = std::ops::Range<usize>> {
    let mut offset = 0;
    std::iter::from_fn(move || {
        if offset >= rows || tile_rows == 0 { return None; }
        let remaining = rows - offset;
        let mut count = remaining.min(tile_rows);
        // Rebalance the last two tiles instead of routing a singleton tail
        // through decode machinery. Never grow beyond the requested tile size.
        if remaining - count == 1 && count >= 3 { count -= 1; }
        let start = offset;
        offset += count;
        Some(start..offset)
    })
}

fn interleave_prompt_routes(
    layers: Vec<Vec<Qwen4ExpRoutingTraceRecord>>, rows: usize,
) -> Result<Vec<Qwen4ExpRoutingTraceRecord>, ExecutorError> {
    // Production slabs have one route per (token, layer). Keep the old order
    // for partial trace providers instead of imposing a new trace contract.
    let total = layers.iter().map(Vec::len).sum();
    let complete = layers.iter().enumerate().all(|(layer, routes)| {
        routes.len() == rows && routes.iter().enumerate().all(|(row, route)|
            route.layer_index == layer && route.token_offset == row)
    });
    if !complete {
        let mut routes: Vec<_> = layers.into_iter().flatten().collect();
        routes.sort_by_key(|route| (route.token_offset, route.layer_index));
        return Ok(routes);
    }
    let mut layers = layers.into_iter().map(Vec::into_iter).collect::<Vec<_>>();
    let mut ordered = Vec::with_capacity(total);
    for _ in 0..rows {
        for layer in &mut layers {
            ordered.push(layer.next().ok_or(ExecutorError::InvalidState("prompt route interleave lost a row"))?);
        }
    }
    Ok(ordered)
}

#[derive(Debug)]
pub enum ExecutorError {
    Cancelled,
    InvalidTopology(&'static str),
    InvalidState(&'static str),
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    Source(String),
    Core(PleError),
}

impl fmt::Display for ExecutorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(formatter, "Qwen4Exp execution cancelled"),
            Self::InvalidTopology(detail) => {
                write!(formatter, "invalid Qwen4Exp topology: {detail}")
            }
            Self::InvalidState(detail) => {
                write!(formatter, "invalid Qwen4Exp sequence state: {detail}")
            }
            Self::LengthMismatch {
                field,
                actual,
                expected,
            } => write!(
                formatter,
                "Qwen4Exp {field} has length {actual}; expected {expected}"
            ),
            Self::Source(detail) => write!(formatter, "Qwen4Exp source binding failed: {detail}"),
            Self::Core(error) => {
                write!(formatter, "Qwen4Exp architecture execution failed: {error}")
            }
        }
    }
}

impl Error for ExecutorError {}

impl From<PleError> for ExecutorError {
    fn from(value: PleError) -> Self {
        Self::Core(value)
    }
}

/// Optional native prompt boundaries. The ordinary decode path has no control.
pub trait PromptExecutionControl {
    fn checkpoint(&self, completed_layers: usize, total_layers: usize) -> Result<(), ExecutorError>;
}

#[derive(Debug, Clone)]
pub struct Qwen4ExpExecutor {
    topology: Qwen4ExpTopology,
    packed_linear: Arc<dyn PackedLinearProvider>,
}

/// Borrowed diagnostic boundaries; no activation copies or I/O unless requested.
pub type ActivationObserver<'a> = dyn FnMut(&str, Option<usize>, &[f32]) + 'a;

impl Qwen4ExpExecutor {
    pub fn new(topology: Qwen4ExpTopology) -> Result<Self, ExecutorError> {
        Self::with_packed_linear_provider(topology, Arc::new(ReferenceCpuPackedLinearProvider))
    }

    pub fn with_packed_linear_provider(
        topology: Qwen4ExpTopology,
        packed_linear: Arc<dyn PackedLinearProvider>,
    ) -> Result<Self, ExecutorError> {
        topology.validate()?;
        Ok(Self {
            topology,
            packed_linear,
        })
    }

    pub fn topology(&self) -> &Qwen4ExpTopology {
        &self.topology
    }

    pub fn packed_linear_provider_id(&self) -> &'static str {
        self.packed_linear.provider_id()
    }

    pub fn execute_mtp_prefc(
        &self,
        token_embeddings: &[f32],
        target_hyper_states: &[f32],
        token_count: usize,
        weights: MtpPreFcWeights<'_>,
    ) -> Result<MtpPreFcOutputs, ExecutorError> {
        run_mtp_prefc_with_provider(
            self.packed_linear.as_ref(),
            token_embeddings,
            target_hyper_states,
            token_count,
            weights,
            self.topology.geometry(),
        )
        .map_err(ExecutorError::Core)
    }

    pub fn execute_chunk<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        logits_to_keep: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<Qwen4ExpChunkOutput, ExecutorError> {
        if !state.valid {
            return Err(ExecutorError::InvalidState(
                "state was invalidated by an earlier failure",
            ));
        }
        if state.topology != self.topology || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState("topology identity mismatch"));
        }
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            logits_to_keep,
            None,
            state,
            None,
            None,
            None,
            None,
            None,
        );
        if result.is_err() {
            state.valid = false;
        }
        result
    }

    pub fn execute_chunk_observed<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        logits_to_keep: usize,
        state: &mut Qwen4ExpSequenceState,
        observer: &mut ActivationObserver<'_>,
    ) -> Result<Qwen4ExpChunkOutput, ExecutorError> {
        if !state.valid
            || state.topology != self.topology
            || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState(
                "invalid diagnostic sequence state",
            ));
        }
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            logits_to_keep,
            None,
            state,
            None,
            Some(observer),
            None,
            None,
            None,
        );
        if result.is_err() {
            state.valid = false;
        }
        result
    }

    pub fn execute_chunk_with_routing_trace<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        logits_to_keep: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>), ExecutorError> {
        if !state.valid {
            return Err(ExecutorError::InvalidState(
                "state was invalidated by an earlier failure",
            ));
        }
        if state.topology != self.topology || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState("topology identity mismatch"));
        }
        let mut routing_trace =
            Vec::with_capacity(token_ids.len() * self.topology.layer_kinds.len());
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            logits_to_keep,
            None,
            state,
            Some(&mut routing_trace),
            None,
            None,
            None,
            None,
        );
        match result {
            Ok(output) => {
                self.append_deferred_routing_trace(token_ids.len(), &mut routing_trace)?;
                Ok((output, routing_trace))
            }
            Err(error) => {
                state.valid = false;
                Err(error)
            }
        }
    }

    pub fn execute_chunk_topk_with_routing_trace<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        logits_to_keep: usize,
        top_k: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>), ExecutorError> {
        self.execute_chunk_topk_with_routing_trace_controlled(source, token_ids, logits_to_keep, top_k, state, None)
    }

    pub fn execute_chunk_topk_with_routing_trace_controlled<S: Qwen4ExpRuntimeSource>(
        &self, source: &S, token_ids: &[u32], logits_to_keep: usize, top_k: usize,
        state: &mut Qwen4ExpSequenceState, control: Option<&dyn PromptExecutionControl>,
    ) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>), ExecutorError> {
        if !state.valid {
            return Err(ExecutorError::InvalidState(
                "state was invalidated by an earlier failure",
            ));
        }
        if state.topology != self.topology || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState("topology identity mismatch"));
        }
        let mut routing_trace =
            Vec::with_capacity(token_ids.len() * self.topology.layer_kinds.len());
        let result = self.execute_chunk_window_inner(
            source,
            token_ids,
            logits_to_keep,
            Some(top_k),
            state,
            Some(&mut routing_trace),
            None,
            None,
            None,
            None,
            None,
            control,
        );
        match result {
            Ok(output) => {
                self.append_deferred_routing_trace(token_ids.len(), &mut routing_trace)?;
                Ok((output, routing_trace))
            }
            Err(error) => {
                state.valid = false;
                Err(error)
            }
        }
    }

    /// Advance sequence state and preserve routing evidence without paying for
    /// terminal mixing or an output-head projection. Prompt chunking uses this
    /// for every non-final chunk because only the final prompt token can seed
    /// decode.
    pub fn execute_chunk_body_with_routing_trace<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<Vec<Qwen4ExpRoutingTraceRecord>, ExecutorError> {
        self.execute_chunk_body_with_routing_trace_controlled(source, token_ids, state, None)
    }

    pub fn execute_chunk_body_with_routing_trace_controlled<S: Qwen4ExpRuntimeSource>(
        &self, source: &S, token_ids: &[u32], state: &mut Qwen4ExpSequenceState,
        control: Option<&dyn PromptExecutionControl>,
    ) -> Result<Vec<Qwen4ExpRoutingTraceRecord>, ExecutorError> {
        if !state.valid {
            return Err(ExecutorError::InvalidState(
                "state was invalidated by an earlier failure",
            ));
        }
        if state.topology != self.topology || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState("topology identity mismatch"));
        }
        let mut routing_trace =
            Vec::with_capacity(token_ids.len() * self.topology.layer_kinds.len());
        let result = self.execute_chunk_window_inner(
            source,
            token_ids,
            1,
            Some(0),
            state,
            Some(&mut routing_trace),
            None,
            None,
            None,
            None,
            None,
            control,
        );
        match result {
            Ok(output)
                if output.logits.is_empty()
                    && output.terminal_topk.is_none()
                    && output.logits_token_count == 0 =>
            {
                self.append_deferred_routing_trace(token_ids.len(), &mut routing_trace)?;
                Ok(routing_trace)
            }
            Ok(_) => {
                state.valid = false;
                Err(ExecutorError::InvalidState(
                    "body-only chunk produced terminal output",
                ))
            }
            Err(error) => {
                state.valid = false;
                Err(error)
            }
        }
    }

    /// Execute a model-owned body from an already composed hyper-state batch.
    /// This is used by sidecars such as MTP whose pre-body transform is not a
    /// token-embedding replication, while preserving the ordinary layer,
    /// routing, KV, terminal, and output-head implementation.
    pub fn execute_hyper_chunk_topk_with_routing_trace<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        initial_hyper_states: &[f32],
        logits_to_keep: usize,
        top_k: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>), ExecutorError> {
        if !state.valid {
            return Err(ExecutorError::InvalidState(
                "state was invalidated by an earlier failure",
            ));
        }
        if state.topology != self.topology || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState("topology identity mismatch"));
        }
        let hyper_width = checked_mul(
            self.topology.hidden_size,
            self.topology.hc_count,
            "external hyper width",
        )?;
        expect_executor_len(
            "external hyper states",
            initial_hyper_states.len(),
            checked_mul(token_ids.len(), hyper_width, "external hyper state length")?,
        )?;
        let mut routing_trace =
            Vec::with_capacity(token_ids.len() * self.topology.layer_kinds.len());
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            logits_to_keep,
            Some(top_k),
            state,
            Some(&mut routing_trace),
            None,
            None,
            None,
            Some(initial_hyper_states),
        );
        match result {
            Ok(output) => {
                self.append_deferred_routing_trace(token_ids.len(), &mut routing_trace)?;
                Ok((output, routing_trace))
            }
            Err(error) => {
                state.valid = false;
                Err(error)
            }
        }
    }

    /// Execute a sidecar body without materializing deferred per-layer routing
    /// evidence on every token. Providers may retain compact routing on the
    /// device for a later checkpoint drain.
    pub fn execute_hyper_chunk_topk<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        initial_hyper_states: &[f32],
        logits_to_keep: usize,
        top_k: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<Qwen4ExpChunkOutput, ExecutorError> {
        if !state.valid {
            return Err(ExecutorError::InvalidState(
                "state was invalidated by an earlier failure",
            ));
        }
        if state.topology != self.topology || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState("topology identity mismatch"));
        }
        let hyper_width = checked_mul(
            self.topology.hidden_size,
            self.topology.hc_count,
            "external hyper width",
        )?;
        expect_executor_len(
            "external hyper states",
            initial_hyper_states.len(),
            checked_mul(token_ids.len(), hyper_width, "external hyper state length")?,
        )?;
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            logits_to_keep,
            Some(top_k),
            state,
            None,
            None,
            None,
            None,
            Some(initial_hyper_states),
        );
        if result.is_err() {
            state.valid = false;
        }
        result
    }

    #[doc(hidden)]
    pub fn execute_hyper_chunk_topk_with_pre_terminal_hyper_for_validation<
        S: Qwen4ExpRuntimeSource,
    >(
        &self,
        source: &S,
        token_ids: &[u32],
        initial_hyper_states: &[f32],
        logits_to_keep: usize,
        top_k: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<
        (
            Qwen4ExpChunkOutput,
            Vec<Qwen4ExpRoutingTraceRecord>,
            Vec<f32>,
        ),
        ExecutorError,
    > {
        if !state.valid
            || state.topology != self.topology
            || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState(
                "invalid external-hyper capture sequence state",
            ));
        }
        let hyper_width = checked_mul(
            self.topology.hidden_size,
            self.topology.hc_count,
            "external hyper width",
        )?;
        expect_executor_len(
            "external hyper states",
            initial_hyper_states.len(),
            checked_mul(token_ids.len(), hyper_width, "external hyper state length")?,
        )?;
        let mut routing_trace =
            Vec::with_capacity(token_ids.len() * self.topology.layer_kinds.len());
        let mut pre_terminal_hyper = Vec::new();
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            logits_to_keep,
            Some(top_k),
            state,
            Some(&mut routing_trace),
            None,
            Some(&mut pre_terminal_hyper),
            None,
            Some(initial_hyper_states),
        );
        match result {
            Ok(output) => {
                self.append_deferred_routing_trace(token_ids.len(), &mut routing_trace)?;
                Ok((output, routing_trace, pre_terminal_hyper))
            }
            Err(error) => {
                state.valid = false;
                Err(error)
            }
        }
    }

    #[doc(hidden)]
    pub fn execute_chunk_topk_with_pre_terminal_hyper_for_validation<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        logits_to_keep: usize,
        top_k: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<
        (
            Qwen4ExpChunkOutput,
            Vec<Qwen4ExpRoutingTraceRecord>,
            Vec<f32>,
        ),
        ExecutorError,
    > {
        if !state.valid
            || state.topology != self.topology
            || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState(
                "invalid pre-terminal capture sequence state",
            ));
        }
        let mut routing_trace =
            Vec::with_capacity(token_ids.len() * self.topology.layer_kinds.len());
        let mut pre_terminal_hyper = Vec::new();
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            logits_to_keep,
            Some(top_k),
            state,
            Some(&mut routing_trace),
            None,
            Some(&mut pre_terminal_hyper),
            None,
            None,
        );
        match result {
            Ok(output) => {
                self.append_deferred_routing_trace(token_ids.len(), &mut routing_trace)?;
                Ok((output, routing_trace, pre_terminal_hyper))
            }
            Err(error) => {
                state.valid = false;
                Err(error)
            }
        }
    }

    #[doc(hidden)]
    pub fn execute_chunk_topk_with_pre_terminal_device_state_for_validation<
        S: Qwen4ExpRuntimeSource,
    >(
        &self,
        source: &S,
        token_ids: &[u32],
        top_k: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>, u64), ExecutorError> {
        if token_ids.len() != 1
            || !state.valid
            || state.topology != self.topology
            || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState(
                "invalid pre-terminal device capture sequence state",
            ));
        }
        let mut routing_trace = Vec::with_capacity(self.topology.layer_kinds.len());
        let mut pre_terminal_device_state = None;
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            1,
            Some(top_k),
            state,
            Some(&mut routing_trace),
            None,
            None,
            Some(&mut pre_terminal_device_state),
            None,
        );
        match result {
            Ok(output) => {
                if let Err(error) =
                    self.append_deferred_routing_trace(token_ids.len(), &mut routing_trace)
                {
                    if let Some(retained) = pre_terminal_device_state {
                        self.packed_linear.cancel_sparse_moe_layer_lease(retained);
                    }
                    state.valid = false;
                    return Err(error);
                }
                let retained = pre_terminal_device_state.ok_or(ExecutorError::InvalidState(
                    "pre-terminal device state capture was empty",
                ))?;
                Ok((output, routing_trace, retained))
            }
            Err(error) => {
                if let Some(retained) = pre_terminal_device_state {
                    self.packed_linear.cancel_sparse_moe_layer_lease(retained);
                }
                state.valid = false;
                Err(error)
            }
        }
    }

    #[doc(hidden)]
    pub fn execute_chunk_topk_with_pre_terminal_device_state<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        top_k: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<(Qwen4ExpChunkOutput, u64), ExecutorError> {
        if token_ids.len() != 1
            || !state.valid
            || state.topology != self.topology
            || state.layers.len() != self.topology.layer_kinds.len()
        {
            return Err(ExecutorError::InvalidState(
                "invalid pre-terminal device capture sequence state",
            ));
        }
        let mut pre_terminal_device_state = None;
        let result = self.execute_chunk_inner(
            source,
            token_ids,
            1,
            Some(top_k),
            state,
            None,
            None,
            None,
            Some(&mut pre_terminal_device_state),
            None,
        );
        match result {
            Ok(output) => {
                let retained = pre_terminal_device_state.ok_or(ExecutorError::InvalidState(
                    "pre-terminal device state capture was empty",
                ))?;
                Ok((output, retained))
            }
            Err(error) => {
                if let Some(retained) = pre_terminal_device_state {
                    self.packed_linear.cancel_sparse_moe_layer_lease(retained);
                }
                state.valid = false;
                Err(error)
            }
        }
    }

    #[doc(hidden)]
    pub fn materialize_pre_terminal_device_state_for_validation(
        &self,
        device_state: u64,
    ) -> Result<Vec<f32>, ExecutorError> {
        let values = self
            .packed_linear
            .materialize_layer_device_state(device_state)
            .map_err(PleError::PackedLinearProvider)?
            .ok_or(ExecutorError::InvalidState(
                "pre-terminal device state materialization unavailable",
            ))?;
        let expected = checked_mul(
            self.topology.hidden_size,
            self.topology.hc_count,
            "pre-terminal device state width",
        )?;
        expect_executor_len("pre-terminal device state", values.len(), expected)?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PleError::NonFiniteOutput("pre-terminal device state").into());
        }
        Ok(values)
    }

    fn append_deferred_routing_trace(
        &self,
        token_count: usize,
        routing_trace: &mut Vec<Qwen4ExpRoutingTraceRecord>,
    ) -> Result<(), ExecutorError> {
        let Some(deferred) = self
            .packed_linear
            .materialize_deferred_sparse_routing_trace(
                token_count,
                self.topology.layer_kinds.len(),
                self.topology.experts_per_token,
            )
            .map_err(PleError::PackedLinearProvider)?
        else {
            return Ok(());
        };
        if deferred.token_count != token_count || deferred.top_k != self.topology.experts_per_token
        {
            return Err(ExecutorError::InvalidState(
                "deferred sparse routing trace geometry mismatch",
            ));
        }
        let values_per_layer =
            token_count
                .checked_mul(deferred.top_k)
                .ok_or(ExecutorError::InvalidTopology(
                    "deferred sparse routing trace width overflow",
                ))?;
        for layer in deferred.layers {
            if layer.layer_index >= self.topology.layer_kinds.len()
                || layer.expert_indices.len() != values_per_layer
                || layer.scores.len() != values_per_layer
                || layer
                    .expert_indices
                    .iter()
                    .any(|expert| *expert >= self.topology.expert_count)
                || layer
                    .scores
                    .iter()
                    .any(|score| !score.is_finite() || *score < 0.0)
            {
                return Err(ExecutorError::InvalidState(
                    "deferred sparse routing trace payload mismatch",
                ));
            }
            for token_offset in 0..token_count {
                let start = token_offset * deferred.top_k;
                let end = start + deferred.top_k;
                routing_trace.push(Qwen4ExpRoutingTraceRecord {
                    token_offset,
                    layer_index: layer.layer_index,
                    expert_indices: layer.expert_indices[start..end].to_vec(),
                    scores: layer.scores[start..end].to_vec(),
                });
            }
        }
        Ok(())
    }

    /// Keep a layer's model/expert staging hot while bounded row tiles advance
    /// its causal state. The host path is also used for reference differentials.
    pub fn execute_layer_major_prefill<S: Qwen4ExpRuntimeSource>(
        &self, source: &S, token_ids: &[u32], tile_rows: usize, top_k: usize,
        state: &mut Qwen4ExpSequenceState,
    ) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>), ExecutorError> {
        self.execute_layer_major_prefill_controlled(source, token_ids, tile_rows, top_k, state, None)
    }

    pub fn execute_layer_major_prefill_controlled<S: Qwen4ExpRuntimeSource>(
        &self, source: &S, token_ids: &[u32], tile_rows: usize, top_k: usize,
        state: &mut Qwen4ExpSequenceState, control: Option<&dyn PromptExecutionControl>,
    ) -> Result<(Qwen4ExpChunkOutput, Vec<Qwen4ExpRoutingTraceRecord>), ExecutorError> {
        if !state.valid || state.topology != self.topology
            || state.layers.len() != self.topology.layer_kinds.len()
            || token_ids.is_empty() || tile_rows == 0
        { return Err(ExecutorError::InvalidState("invalid layer-major prompt input")); }
        let result = (|| {
            if let Some(control) = control { control.checkpoint(0, self.topology.layer_kinds.len())?; }
            let provider = self.packed_linear.as_ref();
            let count = token_ids.len();
            let width = checked_mul(self.topology.hidden_size, self.topology.hc_count, "prompt slab width")?;
            let base = state.tokens_seen;
            base.checked_add(count).ok_or(ExecutorError::InvalidState("prompt position overflow"))?;
            let old_history = state.recent_token_ids.clone();
            let history_limit = self.topology.ple_ngram_size.saturating_sub(1);
            let mut slab = provider.allocate_prompt_layer_state(count, self.topology.geometry())
                .map_err(PleError::PackedLinearProvider)?
                .map(|id| PackedLinearLayerLeaseGuard::new(provider, id));
            if provider.layer_major_prompt_device_state_enabled() && slab.is_none() {
                return Err(ExecutorError::InvalidState("layer-major device slab unavailable"));
            }
            let mut host = if slab.is_none() {
                vec![0.0; checked_mul(count, width, "host prompt slab")?]
            } else { Vec::new() };
            let probe_layers = std::env::var("LOKAI_QWEN4EXP_DIAGNOSTIC_PROMPT_ROWS")
                .ok().and_then(|v| v.parse::<usize>().ok()) == Some(count);
            let device_embeddings = slab.is_some() && matches!(
                std::env::var("LOKAI_CUDA_PROMPT_BF16_ENTRY").as_deref(), Ok("1" | "true" | "on"));
            let entry_timing = matches!(
                std::env::var("LOKAI_QWEN4EXP_PROMPT_LAYER_HOST_TIMING").as_deref(), Ok("1" | "true" | "on"));
            let mut layer_routes = Vec::with_capacity(self.topology.layer_kinds.len());
            for layer in 0..self.topology.layer_kinds.len() {
                if let Some(control) = control { control.checkpoint(layer, self.topology.layer_kinds.len())?; }
                let mut routes = Vec::new();
                let runtime_layer = self.topology.runtime_layer_index(layer)?;
                provider.begin_prompt_layer_tiles(runtime_layer,
                    self.topology.expert_catalog_layer_count, self.topology.expert_count)
                    .map_err(|error| {
                        // A synchronization error can surface after the submitting layer.
                        let prior = if layer == 0 { "none".to_owned() } else { (runtime_layer - 1).to_string() };
                        PleError::PackedLinearProvider(format!(
                            "{error}:prompt_layer_begin={runtime_layer}:prior_layer_in_slab={prior}:cache_rows_before={base}:prompt_rows={count}:tile_rows={tile_rows}"
                        ))
                    })?;
                let mut layer_guard = PromptLayerTilesGuard { provider, finished: false };
                for range in prompt_layer_tile_ranges(count, tile_rows) {
                    if let Some(control) = control { control.checkpoint(layer, self.topology.layer_kinds.len())?; }
                    let offset = range.start;
                    let ids = &token_ids[range];
                    state.tokens_seen = base + offset;
                    state.recent_token_ids = old_history.iter().chain(&token_ids[..offset])
                        .rev().take(history_limit).copied().collect::<Vec<_>>();
                    state.recent_token_ids.reverse();
                    let mut entered = false;
                    if layer == 0 && state.image_prompt.is_none() && device_embeddings {
                        if let Some(destination) = &slab {
                            let started = Instant::now();
                            if let Some(bytes) = source.prompt_token_rows_bf16(ids).map_err(source_error)? {
                                let read = started.elapsed();
                                entered = provider.stage_prompt_token_rows_bf16(
                                    destination.id()?, offset, ids.len(), &bytes,
                                ).map_err(PleError::PackedLinearProvider)?;
                                if entry_timing {
                                    eprintln!("qwen4exp_packed_entry:rows={}:bytes={}:read_us={}:total_us={}:used={entered}",
                                        ids.len(), bytes.len(), read.as_micros(), started.elapsed().as_micros());
                                }
                            }
                        }
                    }
                    let input = if layer > 0 || entered {
                        slab.as_ref().map(|slab| {
                            provider.slice_prompt_layer_state(slab.id()?, offset, ids.len())
                                .map_err(PleError::PackedLinearProvider)?
                                .ok_or(ExecutorError::InvalidState("prompt slab row view unavailable"))
                        }).transpose()?
                    } else { None };
                    let prompt_destination = slab.as_ref().map(|slab| slab.id()).transpose()?
                        .map(|id| (id, offset));
                    let mut window = LayerTileExecution { layer_index: Some(layer),
                        input_device_state: input, output_device_state: None,
                        prompt_destination };
                    let mut tile_routes = Vec::new();
                    let output = self.execute_chunk_window_inner(source, ids, 1, Some(0), state,
                        Some(&mut tile_routes), None, None, None,
                        (layer > 0 && slab.is_none()).then(|| &host[offset * width..(offset + ids.len()) * width]),
                        Some(&mut window), None)?;
                    let mut produced = window.output_device_state
                        .map(|id| PackedLinearLayerLeaseGuard::new(provider, id));
                    if let Some(destination) = slab.as_ref() {
                        let source_state = produced.as_mut()
                            .ok_or(ExecutorError::InvalidState("layer-major tile returned host state"))?;
                        if !provider.store_prompt_layer_state(destination.id()?, offset, source_state.id()?)
                            .map_err(PleError::PackedLinearProvider)? {
                            return Err(ExecutorError::InvalidState("prompt slab store unavailable"));
                        }
                        source_state.disarm();
                    } else {
                        expect_executor_len("host layer tile", output.hidden_states.len(), ids.len() * width)?;
                        host[offset * width..(offset + ids.len()) * width].copy_from_slice(&output.hidden_states);
                    }
                    self.append_deferred_routing_trace(ids.len(), &mut tile_routes)?;
                    for route in &mut tile_routes { route.token_offset += offset; }
                    routes.extend(tile_routes);
                }
                layer_guard.finish()?;
                if let Some(slab) = slab.as_ref().filter(|_| probe_layers) {
                    if let Some(bits) = provider.prompt_row_diagnostic(slab.id()?).map_err(PleError::PackedLinearProvider)? {
                        let rows: String = bits.iter().map(|v| format!("{v:016x}")).collect();
                        eprintln!("qwen4exp_slab_fingerprint base={base} layer={runtime_layer} count={count} {rows}");
                    }
                }
                layer_routes.push(routes);
            }
            state.tokens_seen = base;
            state.recent_token_ids = old_history;
            let mut window = LayerTileExecution { layer_index: None,
                input_device_state: slab.as_ref().map(PackedLinearLayerLeaseGuard::id).transpose()?,
                output_device_state: None, prompt_destination: None };
            if let Some(control) = control {
                control.checkpoint(self.topology.layer_kinds.len(), self.topology.layer_kinds.len())?;
            }
            if let Some(slab) = slab.as_mut() { slab.disarm(); }
            let output = self.execute_chunk_window_inner(source, token_ids, 1, Some(top_k), state,
                None, None, None, None, slab.is_none().then_some(host.as_slice()), Some(&mut window), None)?;
            let routes = interleave_prompt_routes(layer_routes, count)?;
            Ok((output, routes))
        })();
        if result.is_err() { state.valid = false; }
        result
    }

    pub fn layer_major_prompt_device_state_enabled(&self) -> bool {
        self.packed_linear.layer_major_prompt_device_state_enabled()
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_chunk_inner<S: Qwen4ExpRuntimeSource>(
        &self, source: &S, token_ids: &[u32], logits_to_keep: usize,
        terminal_top_k: Option<usize>, state: &mut Qwen4ExpSequenceState,
        routing_trace: Option<&mut Vec<Qwen4ExpRoutingTraceRecord>>,
        observer: Option<&mut ActivationObserver<'_>>, pre_terminal_hyper: Option<&mut Vec<f32>>,
        pre_terminal_hyper_device_state: Option<&mut Option<u64>>, initial_hyper_states: Option<&[f32]>,
    ) -> Result<Qwen4ExpChunkOutput, ExecutorError> {
        self.execute_chunk_window_inner(source, token_ids, logits_to_keep, terminal_top_k,
            state, routing_trace, observer, pre_terminal_hyper, pre_terminal_hyper_device_state,
            initial_hyper_states, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_chunk_window_inner<S: Qwen4ExpRuntimeSource>(
        &self,
        source: &S,
        token_ids: &[u32],
        logits_to_keep: usize,
        terminal_top_k: Option<usize>,
        state: &mut Qwen4ExpSequenceState,
        mut routing_trace: Option<&mut Vec<Qwen4ExpRoutingTraceRecord>>,
        mut observer: Option<&mut ActivationObserver<'_>>,
        mut pre_terminal_hyper: Option<&mut Vec<f32>>,
        mut pre_terminal_hyper_device_state: Option<&mut Option<u64>>,
        initial_hyper_states: Option<&[f32]>,
        mut layer_tile: Option<&mut LayerTileExecution>,
        control: Option<&dyn PromptExecutionControl>,
    ) -> Result<Qwen4ExpChunkOutput, ExecutorError> {
        if token_ids.is_empty() {
            return Err(ExecutorError::InvalidState("empty token chunk"));
        }
        if let Some(control) = control { control.checkpoint(0, self.topology.layer_kinds.len())?; }
        let diagnostic_layer_fingerprint =
            std::env::var("LOKAI_QWEN4EXP_DIAGNOSTIC_LAYER_BOUNDARY_FINGERPRINT")
                .ok()
                .and_then(|value| value.trim().parse::<usize>().ok());
        let token_count = token_ids.len();
        let prompt_layer_timing = token_count > 1 && matches!(
            std::env::var("LOKAI_QWEN4EXP_PROMPT_LAYER_HOST_TIMING").as_deref(),
            Ok("1" | "true" | "on")
        );
        let entry_timing = prompt_layer_timing || token_count == 1
            && matches!(
                std::env::var("LOKAI_QWEN4EXP_TOKEN_ENTRY_TIMING"),
                Ok(value) if matches!(value.trim(), "1" | "true" | "on")
            );
        let entry_started = Instant::now();
        let geometry = self.topology.geometry();
        let hyper_width = checked_mul(
            self.topology.hidden_size,
            self.topology.hc_count,
            "hyper width",
        )?;
        let mut hidden_device_state = layer_tile.as_mut()
            .and_then(|tile| tile.input_device_state.take())
            .map(|id| PackedLinearLayerLeaseGuard::new(self.packed_linear.as_ref(), id));
        let (mut hidden_states, embedding_us, replicated_us) =
            if hidden_device_state.is_some() { (Vec::new(), 0, 0) }
            else if let Some(initial_hyper_states) = initial_hyper_states {
                expect_executor_len(
                    "initial hyper states",
                    initial_hyper_states.len(),
                    checked_mul(token_count, hyper_width, "initial hyper state length")?,
                )?;
                (
                    initial_hyper_states.to_vec(),
                    entry_started.elapsed().as_micros(),
                    0,
                )
            } else {
                let mut embeddings = source
                    .token_embeddings_f32(token_ids)
                    .map_err(source_error)?;
                let embedding_us = entry_started.elapsed().as_micros();
                expect_executor_len(
                    "token embeddings",
                    embeddings.len(),
                    checked_mul(token_count, self.topology.hidden_size, "embedding length")?,
                )?;
                if let Some(image) = &state.image_prompt {
                    image.overlay(state.tokens_seen, token_ids, self.topology.hidden_size, &mut embeddings)?;
                }
                let mut hidden_states = vec![0.0f32; token_count * hyper_width];
                for token in 0..token_count {
                    let source_row = &embeddings[token * self.topology.hidden_size
                        ..(token + 1) * self.topology.hidden_size];
                    for stream in 0..self.topology.hc_count {
                        let destination = token * hyper_width + stream * self.topology.hidden_size;
                        hidden_states[destination..destination + self.topology.hidden_size]
                            .copy_from_slice(source_row);
                    }
                }
                let replicated_us = entry_started
                    .elapsed()
                    .as_micros()
                    .saturating_sub(embedding_us);
                (hidden_states, embedding_us, replicated_us)
            };
        if let Some(observe) = observer.as_mut() {
            observe("embedding", None, &hidden_states);
        }
        // Device attention owns its positions. Only materialize the host
        // tables if a layer actually falls back, and then share them.
        let rope_base = state.tokens_seen;
        let image_layout = state.image_layout();
        let mut host_rope = None;
        if entry_timing {
            let total_us = entry_started.elapsed().as_micros();
            eprintln!(
                "qwen4exp_token_entry_timing embedding_us={} replicate_us={} entry_overhead_us={} total_us={}",
                embedding_us,
                replicated_us,
                total_us.saturating_sub(embedding_us).saturating_sub(replicated_us),
                total_us,
            );
        }

        let mut completed_layer_limit = 0usize;
        'layers: for (layer_index, kind) in self.topology.layer_kinds.iter().enumerate() {
            if layer_tile.as_ref().is_some_and(|tile| tile.layer_index != Some(layer_index)) {
                continue;
            }
            if layer_index < completed_layer_limit {
                continue;
            }
            if let Some(control) = control { control.checkpoint(layer_index, self.topology.layer_kinds.len())?; }
            // Host envelopes only: no device fence is introduced for diagnostics.
            let mut layer_timing = prompt_layer_timing.then(|| PromptLayerTiming {
                layer: layer_index, rows: token_count, started: Instant::now(),
                catalog_us: 0, ple_read_us: 0,
            });
            // Source tensors and public traces use model-local layer indices. Stateful
            // providers use this physical index so target and MTP layers cannot alias
            // attention caches, graph programs, or expert catalogs in a shared bridge.
            let runtime_layer_index = self.topology.runtime_layer_index(layer_index)?;
            if self.packed_linear.sparse_expert_host_catalog_enabled()
                && !self
                    .packed_linear
                    .sparse_expert_host_catalog_layer_resolved(runtime_layer_index)
            {
                let all_expert_indices = (0..self.topology.expert_count).collect::<Vec<_>>();
                let all_experts = source
                    .selected_experts(layer_index, &all_expert_indices)
                    .map_err(source_error)?;
                let _catalog_registered = self
                    .packed_linear
                    .register_sparse_expert_host_catalog_layer(
                        runtime_layer_index,
                        self.topology.expert_catalog_layer_count,
                        self.topology.expert_count,
                        &all_experts,
                        self.topology.expert_intermediate_size,
                        geometry,
                    )
                    .map_err(PleError::PackedLinearProvider)?;
            }
            if let Some(timing) = layer_timing.as_mut() {
                timing.catalog_us = timing.started.elapsed().as_micros();
            }
            let device_layer_lease_supported = observer.is_none()
                && self
                    .packed_linear
                    .sparse_moe_layer_device_lease_supported(runtime_layer_index);
            if token_count == 1 && observer.is_none() && layer_tile.is_none() {
                if let Some(input_state_id) = hidden_device_state
                    .as_ref()
                    .map(PackedLinearLayerLeaseGuard::id)
                    .transpose()?
                {
                    if let Some(PackedLinearLayerSpanCompletion {
                        device_layer_state,
                        layer_count,
                    }) = self
                        .packed_linear
                        .replay_completed_layer_span(
                            input_state_id,
                            layer_index,
                            runtime_layer_index,
                            token_count,
                            // PLE input and convolution updates precede graph capture.
                            &mut state.layers[layer_index..graph_replay_layer_limit(
                                layer_index, self.topology.layer_kinds.len(),
                                &self.topology.ple_layer_ids)],
                        )
                        .map_err(PleError::PackedLinearProvider)?
                    {
                        completed_layer_limit = layer_index
                            .checked_add(layer_count)
                            .ok_or(ExecutorError::InvalidState("completed layer span overflow"))?;
                        if layer_count == 0
                            || completed_layer_limit > self.topology.layer_kinds.len()
                        {
                            return Err(ExecutorError::InvalidState(
                                "completed layer span outside topology",
                            ));
                        }
                        let mut consumed =
                            hidden_device_state
                                .take()
                                .ok_or(ExecutorError::InvalidState(
                                    "missing consumed layer-span device state",
                                ))?;
                        consumed.disarm();
                        hidden_states.clear();
                        hidden_device_state = Some(PackedLinearLayerLeaseGuard::new(
                            self.packed_linear.as_ref(),
                            device_layer_state,
                        ));
                        continue 'layers;
                    }
                }
            }
            let is_ple_layer = self.topology.ple_layer_ids.contains(&layer_index);
            let ple_device_state_enabled = is_ple_layer
                && observer.is_none()
                && self
                    .packed_linear
                    .supports_ple_device_state_for_rows(token_count);
            let can_consume_device_state = layer_can_consume_device_state(
                *kind,
                self.packed_linear.full_attention_device_lease_enabled(),
                is_ple_layer,
                ple_device_state_enabled,
            ) && device_layer_lease_supported;
            if hidden_device_state.is_some() && !can_consume_device_state {
                hidden_states = materialize_packed_linear_layer_state(
                    self.packed_linear.as_ref(),
                    &mut hidden_device_state,
                )?;
                expect_executor_len(
                    "materialized device layer state",
                    hidden_states.len(),
                    checked_mul(token_count, hyper_width, "materialized device layer state")?,
                )?;
                if hidden_states.iter().any(|value| !value.is_finite()) {
                    return Err(PleError::NonFiniteOutput("materialized device layer state").into());
                }
            }
            if is_ple_layer {
                let ple_read_started = prompt_layer_timing.then(Instant::now);
                let ple_embeddings = source
                    .ple_embeddings_f32(layer_index, &state.recent_token_ids, token_ids)
                    .map_err(source_error)?;
                if let (Some(timing), Some(started)) = (layer_timing.as_mut(), ple_read_started) {
                    timing.ple_read_us = started.elapsed().as_micros();
                }
                expect_executor_len(
                    "PLE embeddings",
                    ple_embeddings.len(),
                    checked_mul(
                        token_count,
                        self.topology.ple_embedding_dim,
                        "PLE embedding length",
                    )?,
                )?;
                let ple_state = state
                    .ple
                    .as_mut()
                    .ok_or(ExecutorError::InvalidState("missing PLE convolution state"))?;
                let ple_weights = source.ple_weights(layer_index).map_err(source_error)?;
                let mut device_ple_complete = false;
                if ple_device_state_enabled && hidden_device_state.is_some() {
                    let input_state_id = hidden_device_state
                        .as_ref()
                        .ok_or(ExecutorError::InvalidState(
                            "missing PLE device layer state",
                        ))?
                        .id()?;
                    if let Some(output_state_id) = self
                        .packed_linear
                        .ple_layer_device_state(
                            input_state_id,
                            &ple_embeddings,
                            token_count,
                            ple_weights,
                            geometry,
                            ple_state,
                        )
                        .map_err(PleError::PackedLinearProvider)?
                    {
                        let mut consumed =
                            hidden_device_state
                                .take()
                                .ok_or(ExecutorError::InvalidState(
                                    "missing consumed PLE device layer state",
                                ))?;
                        consumed.disarm();
                        hidden_device_state = Some(PackedLinearLayerLeaseGuard::new(
                            self.packed_linear.as_ref(),
                            output_state_id,
                        ));
                        hidden_states.clear();
                        device_ple_complete = true;
                    } else {
                        hidden_states = materialize_packed_linear_layer_state(
                            self.packed_linear.as_ref(),
                            &mut hidden_device_state,
                        )?;
                    }
                }
                if !device_ple_complete {
                    let ple = run_ple_f32_stateful_with_provider(
                        self.packed_linear.as_ref(),
                        &ple_embeddings,
                        &hidden_states,
                        token_count,
                        ple_weights,
                        geometry,
                        ple_state,
                    )?;
                    for (hidden, injection) in hidden_states.iter_mut().zip(ple.output) {
                        *hidden += injection;
                    }
                }
                if let Some(observe) = observer.as_mut() {
                    observe("ple", Some(layer_index), &hidden_states);
                }
            }

            let attention_hyper_weights = source
                .attention_hyper_weights(layer_index)
                .map_err(source_error)?;
            let ffn_hyper_weights = source
                .ffn_hyper_weights(layer_index)
                .map_err(source_error)?;
            let (attention_output, attention_injection_weights, fused_attention_ffn_entry) =
                match (kind, &mut state.layers[layer_index]) {
                    (AttentionKind::Linear, LayerSequenceState::Linear(layer_state)) => {
                        let qkv_dim = self.topology.linear_qkv_dim()?;
                        let value_dim = self.topology.linear_value_dim()?;
                        let projection_weights = source
                            .linear_projection_weights(layer_index)
                            .map_err(source_error)?;
                        let body_weights = source
                            .linear_body_weights(layer_index)
                            .map_err(source_error)?;
                        let output_weight = source
                            .attention_output_weight(layer_index)
                            .map_err(source_error)?;
                        let input_device_state = hidden_device_state
                            .as_ref()
                            .map(PackedLinearLayerLeaseGuard::id)
                            .transpose()?;
                        let fused = self
                            .packed_linear
                            .gated_linear_attention_body(
                                runtime_layer_index,
                                device_layer_lease_supported,
                                input_device_state,
                                &hidden_states,
                                token_count,
                                self.topology.hc_low_rank,
                                attention_hyper_weights,
                                qkv_dim,
                                value_dim,
                                self.topology.linear_num_value_heads,
                                projection_weights,
                                self.topology.linear_num_key_heads,
                                self.topology.linear_num_value_heads,
                                self.topology.linear_key_head_dim,
                                self.topology.linear_value_head_dim,
                                self.topology.linear_conv_kernel,
                                body_weights,
                                output_weight,
                                ffn_hyper_weights,
                                self.topology.rms_norm_eps,
                                geometry,
                                layer_state,
                            )
                            .map_err(PleError::PackedLinearProvider)?;
                        if input_device_state.is_some() {
                            if fused.is_none() {
                                return Err(ExecutorError::InvalidState(
                                    "device layer state consumer unavailable",
                                ));
                            }
                            let mut consumed =
                                hidden_device_state
                                    .take()
                                    .ok_or(ExecutorError::InvalidState(
                                        "missing consumed device layer state",
                                    ))?;
                            consumed.disarm();
                        }
                        if let Some(completed_state_id) = fused
                            .as_ref()
                            .and_then(|output| output.completed_layer_device_state)
                        {
                            let replay = fused.as_ref().expect("completed replay checked");
                            if !replay.injection_weights.is_empty()
                                || !replay.gated_norm.is_empty()
                                || replay.attention_output.is_some()
                                || replay.attention_ffn_entry.is_some()
                            {
                                return Err(ExecutorError::InvalidState(
                                    "completed layer graph has competing outputs",
                                ));
                            }
                            hidden_states.clear();
                            hidden_device_state = Some(PackedLinearLayerLeaseGuard::new(
                                self.packed_linear.as_ref(),
                                completed_state_id,
                            ));
                            continue 'layers;
                        }
                        let (output, injection_weights, attention_ffn_entry) = if let Some(fused) =
                            fused
                        {
                            let injection_values = checked_mul(
                                token_count,
                                self.topology.hc_count,
                                "fused injection",
                            )?;
                            let device_layer_lease = fused
                                .attention_ffn_entry
                                .as_ref()
                                .is_some_and(|entry| entry.device_layer_lease.is_some());
                            if !device_layer_lease || !fused.injection_weights.is_empty() {
                                expect_executor_len(
                                    "fused linear injection weights",
                                    fused.injection_weights.len(),
                                    injection_values,
                                )?;
                            }
                            if fused
                                .injection_weights
                                .iter()
                                .any(|value| !value.is_finite())
                            {
                                return Err(PleError::NonFiniteOutput("fused linear body").into());
                            }
                            if let Some(attention_ffn_entry) = fused.attention_ffn_entry {
                                if fused.attention_output.is_some() || !fused.gated_norm.is_empty()
                                {
                                    return Err(ExecutorError::InvalidState(
                                        "fused linear layer entry has competing attention output",
                                    ));
                                }
                                let expected_mixed_input = checked_mul(
                                    token_count,
                                    self.topology.hidden_size,
                                    "fused FFN mixed input",
                                )?;
                                if attention_ffn_entry.device_layer_lease.is_none()
                                    || !attention_ffn_entry.ffn_entry.mixed_input.is_empty()
                                {
                                    expect_executor_len(
                                        "fused FFN mixed input",
                                        attention_ffn_entry.ffn_entry.mixed_input.len(),
                                        expected_mixed_input,
                                    )?;
                                }
                                if attention_ffn_entry.device_layer_lease.is_some() {
                                    if !attention_ffn_entry.post_attention_hidden.is_empty()
                                        || !attention_ffn_entry
                                            .ffn_entry
                                            .injection_weights
                                            .is_empty()
                                    {
                                        return Err(ExecutorError::InvalidState(
                                            "device layer lease has competing host state",
                                        ));
                                    }
                                } else {
                                    expect_executor_len(
                                        "fused post-attention hidden",
                                        attention_ffn_entry.post_attention_hidden.len(),
                                        checked_mul(
                                            token_count,
                                            geometry.hc_hidden_size().ok_or(
                                                ExecutorError::InvalidTopology(
                                                    "fused post-attention hidden width",
                                                ),
                                            )?,
                                            "fused post-attention hidden",
                                        )?,
                                    )?;
                                    expect_executor_len(
                                        "fused FFN injection weights",
                                        attention_ffn_entry.ffn_entry.injection_weights.len(),
                                        checked_mul(
                                            token_count,
                                            self.topology.hc_count,
                                            "fused FFN injection weights",
                                        )?,
                                    )?;
                                }
                                if attention_ffn_entry
                                    .post_attention_hidden
                                    .iter()
                                    .chain(&attention_ffn_entry.ffn_entry.mixed_input)
                                    .chain(&attention_ffn_entry.ffn_entry.injection_weights)
                                    .any(|value| !value.is_finite())
                                {
                                    return Err(PleError::NonFiniteOutput(
                                        "fused attention FFN entry",
                                    )
                                    .into());
                                }
                                (
                                    Vec::new(),
                                    fused.injection_weights,
                                    Some(attention_ffn_entry),
                                )
                            } else {
                                let output = if let Some(output) = fused.attention_output {
                                    expect_executor_len(
                                        "fused linear attention output",
                                        output.len(),
                                        checked_mul(
                                            token_count,
                                            self.topology.hidden_size,
                                            "fused linear attention output",
                                        )?,
                                    )?;
                                    if output.iter().any(|value| !value.is_finite()) {
                                        return Err(PleError::NonFiniteOutput(
                                            "fused linear output",
                                        )
                                        .into());
                                    }
                                    output
                                } else {
                                    expect_executor_len(
                                        "fused linear gated norm",
                                        fused.gated_norm.len(),
                                        checked_mul(token_count, value_dim, "fused linear output")?,
                                    )?;
                                    if fused.gated_norm.iter().any(|value| !value.is_finite()) {
                                        return Err(
                                            PleError::NonFiniteOutput("fused linear body").into()
                                        );
                                    }
                                    run_attention_output_projection_packed_with_provider(
                                        self.packed_linear.as_ref(),
                                        &fused.gated_norm,
                                        token_count,
                                        value_dim,
                                        output_weight,
                                        geometry,
                                    )?
                                };
                                (output, fused.injection_weights, None)
                            }
                        } else {
                            let entry =
                                run_gated_linear_attention_input_projections_packed_with_provider(
                                    self.packed_linear.as_ref(),
                                    &hidden_states,
                                    token_count,
                                    self.topology.hc_low_rank,
                                    attention_hyper_weights,
                                    qkv_dim,
                                    value_dim,
                                    self.topology.linear_num_value_heads,
                                    projection_weights,
                                    geometry,
                                )?;
                            let gated_norm = self
                                .packed_linear
                                .linear_attention_gated_norm(
                                    runtime_layer_index,
                                    &entry.projections,
                                    token_count,
                                    self.topology.linear_num_key_heads,
                                    self.topology.linear_num_value_heads,
                                    self.topology.linear_key_head_dim,
                                    self.topology.linear_value_head_dim,
                                    self.topology.linear_conv_kernel,
                                    body_weights,
                                    self.topology.rms_norm_eps,
                                    layer_state,
                                )
                                .map_err(PleError::PackedLinearProvider)?;
                            let output = run_attention_output_projection_packed_with_provider(
                                self.packed_linear.as_ref(),
                                &gated_norm,
                                token_count,
                                value_dim,
                                output_weight,
                                geometry,
                            )?;
                            (output, entry.injection_weights, None)
                        };
                        (output, injection_weights, attention_ffn_entry)
                    }
                    (AttentionKind::Indexed, LayerSequenceState::Indexed(layer_state)) => {
                        let projection_weights = source
                            .full_projection_weights(layer_index)
                            .map_err(source_error)?;
                        let body_weights = source
                            .full_body_weights(layer_index)
                            .map_err(source_error)?;
                        let output_weight = source
                            .attention_output_weight(layer_index)
                            .map_err(source_error)?;
                        let block_top_k = self.topology.index_token_budget
                            / self.topology.index_compression_ratio;
                        let input_device_state = hidden_device_state
                            .as_ref()
                            .map(PackedLinearLayerLeaseGuard::id)
                            .transpose()?;
                        let fused = self
                            .packed_linear
                            .gated_full_attention_body(
                                runtime_layer_index,
                                device_layer_lease_supported,
                                input_device_state,
                                &hidden_states,
                                token_count,
                                self.topology.hc_low_rank,
                                attention_hyper_weights,
                                self.topology.full_num_attention_heads,
                                self.topology.full_num_key_value_heads,
                                self.topology.full_head_dim,
                                self.topology.index_num_attention_heads,
                                1,
                                self.topology.index_head_dim,
                                projection_weights,
                                self.topology.index_compression_ratio,
                                block_top_k,
                                self.topology.rotary_dim,
                                self.topology.rope_theta,
                                body_weights,
                                output_weight,
                                ffn_hyper_weights,
                                self.topology.rms_norm_eps,
                                geometry,
                                layer_state,
                            )
                            .map_err(PleError::PackedLinearProvider)?;
                        if input_device_state.is_some() {
                            if fused.is_none() {
                                return Err(ExecutorError::InvalidState(
                                    "indexed device layer state consumer unavailable",
                                ));
                            }
                            let mut consumed =
                                hidden_device_state
                                    .take()
                                    .ok_or(ExecutorError::InvalidState(
                                        "missing consumed indexed device layer state",
                                    ))?;
                            consumed.disarm();
                        }
                        if let Some(fused) = fused {
                            if fused.attention_output.is_some()
                                || !fused.gated_norm.is_empty()
                                || !fused.injection_weights.is_empty()
                            {
                                return Err(ExecutorError::InvalidState(
                                    "fused indexed device layer has competing host attention state",
                                ));
                            }
                            if let Some(completed_state_id) = fused.completed_layer_device_state {
                                if fused.attention_ffn_entry.is_some() {
                                    return Err(ExecutorError::InvalidState(
                                        "completed indexed layer graph has competing FFN entry",
                                    ));
                                }
                                hidden_states.clear();
                                hidden_device_state = Some(PackedLinearLayerLeaseGuard::new(
                                    self.packed_linear.as_ref(),
                                    completed_state_id,
                                ));
                                continue 'layers;
                            }
                            let entry =
                                fused
                                    .attention_ffn_entry
                                    .ok_or(ExecutorError::InvalidState(
                                        "fused indexed device layer missing FFN entry",
                                    ))?;
                            if entry.device_layer_lease.is_none()
                                || !entry.post_attention_hidden.is_empty()
                                || !entry.ffn_entry.injection_weights.is_empty()
                            {
                                return Err(ExecutorError::InvalidState(
                                    "fused indexed device layer lease contract mismatch",
                                ));
                            }
                            if !entry.ffn_entry.mixed_input.is_empty() {
                                expect_executor_len(
                                    "fused indexed FFN mixed input",
                                    entry.ffn_entry.mixed_input.len(),
                                    checked_mul(
                                        token_count,
                                        self.topology.hidden_size,
                                        "fused indexed FFN mixed input",
                                    )?,
                                )?;
                            }
                            if entry
                                .ffn_entry
                                .mixed_input
                                .iter()
                                .any(|value| !value.is_finite())
                            {
                                return Err(
                                    PleError::NonFiniteOutput("fused indexed FFN entry").into()
                                );
                            }
                            (Vec::new(), Vec::new(), Some(entry))
                        } else {
                            let entry =
                                run_gated_full_attention_input_projections_packed_with_provider(
                                    self.packed_linear.as_ref(),
                                    &hidden_states,
                                    token_count,
                                    self.topology.hc_low_rank,
                                    attention_hyper_weights,
                                    self.topology.full_num_attention_heads,
                                    self.topology.full_num_key_value_heads,
                                    self.topology.full_head_dim,
                                    self.topology.index_num_attention_heads,
                                    1,
                                    self.topology.index_head_dim,
                                    projection_weights,
                                    geometry,
                                )?;
                            let body = if let Some(body) = self
                                .packed_linear
                                .full_attention_body(
                                    runtime_layer_index,
                                    &entry.projections,
                                    token_count,
                                    self.topology.full_num_attention_heads,
                                    self.topology.full_num_key_value_heads,
                                    self.topology.full_head_dim,
                                    self.topology.index_num_attention_heads,
                                    self.topology.index_head_dim,
                                    self.topology.index_compression_ratio,
                                    block_top_k,
                                    self.topology.rotary_dim,
                                    self.topology.rope_theta,
                                    body_weights,
                                    self.topology.rms_norm_eps,
                                    layer_state,
                                )
                                .map_err(PleError::PackedLinearProvider)?
                            {
                                body
                            } else {
                                if host_rope.is_none() {
                                    host_rope = Some(if let Some(layout) = image_layout {
                                        rope_for_rows(rope_base, token_count, self.topology.rotary_dim,
                                            self.topology.rope_theta, |position, pair| layout.position(position, pair))?
                                    } else {
                                        text_rope(rope_base, token_count, self.topology.rotary_dim, self.topology.rope_theta)?
                                    });
                                }
                                let (cos, sin) = host_rope.as_ref().expect("host attention positions");
                                run_full_attention_body_stateful_f32(
                                    &entry.projections,
                                    token_count,
                                    self.topology.full_num_attention_heads,
                                    self.topology.full_num_key_value_heads,
                                    self.topology.full_head_dim,
                                    self.topology.index_num_attention_heads,
                                    self.topology.index_head_dim,
                                    self.topology.index_compression_ratio,
                                    block_top_k,
                                    self.topology.rotary_dim,
                                    cos,
                                    sin,
                                    body_weights,
                                    self.topology.rms_norm_eps,
                                    layer_state,
                                )?
                            };
                            let output = run_attention_output_projection_packed_with_provider(
                                self.packed_linear.as_ref(),
                                &body.gated_attention,
                                token_count,
                                self.topology.full_attention_width()?,
                                output_weight,
                                geometry,
                            )?;
                            (output, entry.injection_weights, None)
                        }
                    }
                    _ => return Err(ExecutorError::InvalidState("layer-state kind mismatch")),
                };
            let (ffn_entry, device_layer_lease) = if let Some(fused) = fused_attention_ffn_entry {
                if fused.device_layer_lease.is_none() {
                    hidden_states = fused.post_attention_hidden;
                }
                (fused.ffn_entry, fused.device_layer_lease)
            } else {
                hidden_states = run_hyper_connection_scatter_f32(
                    &hidden_states,
                    &attention_injection_weights,
                    &attention_output,
                    token_count,
                    geometry,
                )?;
                (
                    run_gated_residual_boundary_with_provider(
                        self.packed_linear.as_ref(),
                        &hidden_states,
                        token_count,
                        self.topology.hc_low_rank,
                        ffn_hyper_weights,
                        geometry,
                    )?,
                    None,
                )
            };

            let mut device_layer_lease = device_layer_lease.map(|lease_id| {
                PackedLinearLayerLeaseGuard::new(self.packed_linear.as_ref(), lease_id)
            });

            if let Some(observe) = observer.as_mut() {
                observe("attention", Some(layer_index), &hidden_states);
            }
            if diagnostic_layer_fingerprint == Some(layer_index) {
                let fingerprint =
                    ffn_entry
                        .mixed_input
                        .iter()
                        .fold(0xcbf2_9ce4_8422_2325u64, |hash, value| {
                            hash.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(value.to_bits())
                        });
                eprintln!(
                    "qwen4exp_attention_boundary_fingerprint layer={} values={} fingerprint={:016x}",
                    layer_index,
                    ffn_entry.mixed_input.len(),
                    fingerprint,
                );
            }
            let router_bf16 = source.router_bf16(layer_index).map_err(source_error)?;
            let expert_catalog_layer_index = runtime_layer_index;
            let device_routing = if let Some(lease) = device_layer_lease.as_ref() {
                self.packed_linear
                    .route_sparse_moe_layer_lease(
                        lease.id()?,
                        runtime_layer_index,
                        layer_index,
                        self.topology.layer_kinds.len(),
                        expert_catalog_layer_index,
                        self.topology.expert_catalog_layer_count,
                        token_count,
                        self.topology.expert_count,
                        self.topology.experts_per_token,
                        self.topology.normalize_expert_weights,
                        router_bf16,
                        geometry,
                    )
                    .map_err(PleError::PackedLinearProvider)?
            } else {
                None
            };
            let routing = match device_routing {
                Some(routing) => routing,
                None => run_sparse_router_with_provider(
                    self.packed_linear.as_ref(),
                    &ffn_entry.mixed_input,
                    token_count,
                    self.topology.expert_count,
                    self.topology.experts_per_token,
                    self.topology.normalize_expert_weights,
                    router_bf16,
                    geometry,
                )?,
            };
            if !routing.device_resident {
                if let Some(records) = routing_trace.as_mut() {
                    for token_offset in 0..token_count {
                        let start = token_offset * self.topology.experts_per_token;
                        let end = start + self.topology.experts_per_token;
                        records.push(Qwen4ExpRoutingTraceRecord {
                            token_offset,
                            layer_index,
                            expert_indices: routing.expert_indices[start..end].to_vec(),
                            scores: routing.scores[start..end].to_vec(),
                        });
                    }
                }
            }
            let cross_layer_prefetch = if routing.device_resident {
                None
            } else {
                self.packed_linear
                    .predict_cross_layer_expert_prefetch(
                        layer_index,
                        token_count,
                        self.topology.experts_per_token,
                        &routing.expert_indices,
                    )
                    .map_err(PleError::PackedLinearProvider)?
            };
            if let Some(prediction) = cross_layer_prefetch.as_ref() {
                if let Ok(predicted_sources) = source
                    .selected_experts(prediction.target_layer_index, &prediction.predicted_experts)
                {
                    self.packed_linear
                        .prefetch_cross_layer_expert_sources(
                            prediction,
                            &predicted_sources,
                            self.topology.expert_intermediate_size,
                            geometry,
                        )
                        .map_err(PleError::PackedLinearProvider)?;
                }
            }
            let experts = if routing.device_resident {
                Vec::new()
            } else {
                let unique_experts = routing
                    .expert_indices
                    .iter()
                    .copied()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>();
                source
                    .selected_experts(layer_index, &unique_experts)
                    .map_err(source_error)?
            };
            let shared = source.shared_expert(layer_index).map_err(source_error)?;
            if let Some(lease) = device_layer_lease.as_mut() {
                let lease_id = lease
                    .lease_id
                    .ok_or(ExecutorError::InvalidState("consumed device layer lease"))?;
                let next_layer_index = layer_index.saturating_add(1);
                let next_can_consume_device_state = self
                    .topology
                    .layer_kinds
                    .get(next_layer_index)
                    .is_some_and(|next| {
                        self.topology.runtime_layer_index(next_layer_index).ok()
                            .is_some_and(|index| self.packed_linear.sparse_moe_layer_device_lease_supported(index))
                        && layer_can_consume_device_state(
                            *next,
                            self.packed_linear.full_attention_device_lease_enabled(),
                            self.topology.ple_layer_ids.contains(&next_layer_index),
                            self.topology.ple_layer_ids.contains(&next_layer_index)
                                && self
                                    .packed_linear
                                    .supports_ple_device_state_for_rows(token_count),
                        )
                    });
                let terminal_can_consume_device_state = next_layer_index
                    == self.topology.layer_kinds.len()
                    && terminal_top_k.is_some_and(|top_k| top_k > 0)
                    && self
                        .packed_linear
                        .terminal_device_state_for_rows(token_count);
                let retain_device_state = observer.is_none()
                    && self
                        .packed_linear
                        .supports_cross_layer_device_state_for_rows(token_count)
                    && (layer_tile.is_some() || next_can_consume_device_state || terminal_can_consume_device_state);
                let completion = self
                    .packed_linear
                    .complete_sparse_moe_layer_lease(
                        lease_id,
                        runtime_layer_index,
                        expert_catalog_layer_index,
                        self.topology.expert_catalog_layer_count,
                        retain_device_state,
                        &ffn_entry.mixed_input,
                        token_count,
                        &routing.scores,
                        &routing.expert_indices,
                        &experts,
                        shared,
                        self.topology.expert_intermediate_size,
                        geometry,
                        layer_tile.as_ref().and_then(|tile| tile.prompt_destination),
                    )
                    .map_err(PleError::PackedLinearProvider)?
                    .ok_or(ExecutorError::InvalidState(
                        "device layer lease completion unavailable",
                    ))?;
                match completion {
                    PackedLinearLayerLeaseCompletion::Device(state_id) => {
                        if !retain_device_state {
                            return Err(ExecutorError::InvalidState(
                                "unexpected retained device layer state",
                            ));
                        }
                        hidden_states.clear();
                        hidden_device_state = Some(PackedLinearLayerLeaseGuard::new(
                            self.packed_linear.as_ref(),
                            state_id,
                        ));
                    }
                    PackedLinearLayerLeaseCompletion::Host(output) => {
                        if retain_device_state {
                            return Err(ExecutorError::InvalidState(
                                "device layer state retention unavailable",
                            ));
                        }
                        expect_executor_len(
                            "device layer lease output",
                            output.len(),
                            checked_mul(token_count, hyper_width, "device layer lease output")?,
                        )?;
                        if output.iter().any(|value| !value.is_finite()) {
                            return Err(
                                PleError::NonFiniteOutput("device layer lease output").into()
                            );
                        }
                        hidden_states = output;
                    }
                }
                lease.disarm();
            } else {
                let moe = run_sparse_moe_packed_with_provider(
                    self.packed_linear.as_ref(),
                    &ffn_entry.mixed_input,
                    token_count,
                    &routing.scores,
                    &routing.expert_indices,
                    &experts,
                    shared,
                    self.topology.expert_intermediate_size,
                    geometry,
                )?;
                hidden_states = run_hyper_connection_scatter_f32(
                    &hidden_states,
                    &ffn_entry.injection_weights,
                    &moe.output,
                    token_count,
                    geometry,
                )?;
            }
            if diagnostic_layer_fingerprint == Some(layer_index) {
                let inspected = hidden_device_state.as_ref()
                    .map(|state| {
                        self.packed_linear.inspect_layer_device_first_row(state.id()?)
                            .map_err(|error| ExecutorError::from(PleError::PackedLinearProvider(error)))
                    })
                    .transpose()?.flatten();
                let values = inspected.as_deref().unwrap_or_else(|| {
                    &hidden_states[..hidden_states.len().min(hyper_width)]
                });
                expect_executor_len("diagnostic layer first row", values.len(), hyper_width)?;
                let fingerprint =
                    values
                        .iter()
                        .fold(0xcbf2_9ce4_8422_2325u64, |hash, value| {
                            hash.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(value.to_bits())
                        });
                eprintln!(
                    "qwen4exp_layer_boundary_fingerprint layer={} start={} rows={} values={} fingerprint={:016x}",
                    layer_index,
                    state.tokens_seen,
                    token_count,
                    values.len(),
                    fingerprint,
                );
            }
            if let Some(observe) = observer.as_mut() {
                observe("ffn", Some(layer_index), &hidden_states);
            }
        }

        if let Some(tile) = layer_tile.as_mut().filter(|tile| tile.layer_index.is_some()) {
            if let Some(mut state_guard) = hidden_device_state.take() {
                tile.output_device_state = Some(state_guard.id()?);
                state_guard.disarm();
            }
            return Ok(Qwen4ExpChunkOutput { hidden_states, logits: Vec::new(), terminal_topk: None,
                logits_token_count: 0, tokens_seen: state.tokens_seen, prompt_workspace_released_bytes: 0 });
        }

        if terminal_top_k == Some(0) {
            if hidden_device_state.is_some() {
                if self.packed_linear.device_state_tail_retirement_enabled() {
                    let unused = materialize_packed_linear_layer_tail(self.packed_linear.as_ref(),
                        &mut hidden_device_state, 0)?;
                    if !unused.is_empty() { return Err(ExecutorError::InvalidState("discard returned hidden rows")); }
                } else {
                    drop(materialize_packed_linear_layer_state(
                        self.packed_linear.as_ref(), &mut hidden_device_state)?);
                }
            }
            let next_tokens_seen = state
                .tokens_seen
                .checked_add(token_count)
                .ok_or(ExecutorError::InvalidState("token position overflow"))?;
            let history_limit = self.topology.ple_ngram_size.saturating_sub(1);
            let mut history = state.recent_token_ids.clone();
            history.extend_from_slice(token_ids);
            if history.len() > history_limit {
                history = history[history.len() - history_limit..].to_vec();
            }
            state.recent_token_ids = history;
            state.tokens_seen = next_tokens_seen;
            state.valid = true;
            return Ok(Qwen4ExpChunkOutput {
                hidden_states: Vec::new(),
                logits: Vec::new(),
                terminal_topk: None,
                logits_token_count: 0,
                tokens_seen: next_tokens_seen,
                prompt_workspace_released_bytes: 0,
            });
        }

        let release_prompt_workspaces = token_count > 1
            && self
                .packed_linear
                .prompt_workspace_release_before_terminal_enabled();
        let mut terminal_input_rows = token_count;
        if release_prompt_workspaces && hidden_device_state.is_some() {
            if self.packed_linear.device_state_tail_retirement_enabled()
                && observer.is_none() && pre_terminal_hyper.is_none()
                && pre_terminal_hyper_device_state.is_none() && terminal_top_k.is_some()
                && logits_to_keep > 0 && logits_to_keep < token_count
            {
                terminal_input_rows = logits_to_keep;
                hidden_states = materialize_packed_linear_layer_tail(self.packed_linear.as_ref(),
                    &mut hidden_device_state, terminal_input_rows)?;
                expect_executor_len("terminal device tail", hidden_states.len(),
                    checked_mul(terminal_input_rows, hyper_width, "terminal tail size")?)?;
            } else {
                hidden_states = materialize_packed_linear_layer_state(
                    self.packed_linear.as_ref(), &mut hidden_device_state)?;
            }
        }
        let prompt_workspace_released_bytes = if release_prompt_workspaces {
            self.packed_linear
                .release_prompt_workspaces_before_terminal()
                .map_err(PleError::PackedLinearProvider)?
        } else {
            0
        };

        let logits_token_count = if logits_to_keep == 0 {
            token_count
        } else {
            logits_to_keep.min(token_count)
        };
        if observer.is_none() {
            if let (Some(top_k), Some(device_state)) =
                (terminal_top_k, hidden_device_state.as_ref())
            {
                let terminal_weights = source.terminal_mixer_weights().map_err(source_error)?;
                let output_head = source.output_head().map_err(source_error)?;
                if let Some(PackedTerminalTopKOutputs {
                    hidden_states: terminal_hidden_states,
                    pre_terminal_hyper_states,
                    pre_terminal_hyper_device_state: retained_pre_terminal_hyper_device_state,
                    topk,
                }) = self
                    .packed_linear
                    .terminal_mixer_topk_layer_device_state(
                        device_state.id()?,
                        token_count,
                        logits_token_count,
                        pre_terminal_hyper.is_some(),
                        pre_terminal_hyper_device_state.is_some(),
                        self.topology.hc_low_rank,
                        &terminal_weights,
                        output_head,
                        top_k,
                        geometry,
                    )
                    .map_err(PleError::PackedLinearProvider)?
                {
                    let mut consumed = hidden_device_state
                        .take()
                        .ok_or(ExecutorError::InvalidState("missing terminal device state"))?;
                    consumed.disarm();
                    if !terminal_hidden_states.is_empty() {
                        expect_executor_len(
                            "terminal device hidden states",
                            terminal_hidden_states.len(),
                            checked_mul(
                                logits_token_count,
                                self.topology.hidden_size,
                                "terminal device hidden state length",
                            )?,
                        )?;
                    }
                    if terminal_hidden_states
                        .iter()
                        .any(|value| !value.is_finite())
                    {
                        return Err(
                            PleError::NonFiniteOutput("terminal device hidden states").into()
                        );
                    }
                    if let Some(capture) = pre_terminal_hyper.as_mut() {
                        let full_capture_values =
                            checked_mul(token_count, hyper_width, "terminal device hyper")?;
                        if pre_terminal_hyper_states.len() != hyper_width
                            && pre_terminal_hyper_states.len() != full_capture_values
                        {
                            return Err(ExecutorError::LengthMismatch {
                                field: "terminal device pre-terminal hyper states",
                                actual: pre_terminal_hyper_states.len(),
                                expected: full_capture_values,
                            });
                        }
                        if pre_terminal_hyper_states
                            .iter()
                            .any(|value| !value.is_finite())
                        {
                            return Err(PleError::NonFiniteOutput(
                                "terminal device pre-terminal hyper states",
                            )
                            .into());
                        }
                        capture.clear();
                        capture.extend_from_slice(&pre_terminal_hyper_states);
                    }
                    if let Some(capture) = pre_terminal_hyper_device_state.as_mut() {
                        let retained = retained_pre_terminal_hyper_device_state.ok_or(
                            ExecutorError::InvalidState(
                                "terminal device pre-terminal state was not retained",
                            ),
                        )?;
                        **capture = Some(retained);
                    } else if let Some(retained) = retained_pre_terminal_hyper_device_state {
                        self.packed_linear.cancel_sparse_moe_layer_lease(retained);
                        return Err(ExecutorError::InvalidState(
                            "unexpected retained terminal device state",
                        ));
                    }
                    let next_tokens_seen = state
                        .tokens_seen
                        .checked_add(token_count)
                        .ok_or(ExecutorError::InvalidState("token position overflow"))?;
                    let history_limit = self.topology.ple_ngram_size.saturating_sub(1);
                    let mut history = state.recent_token_ids.clone();
                    history.extend_from_slice(token_ids);
                    if history.len() > history_limit {
                        history = history[history.len() - history_limit..].to_vec();
                    }
                    state.recent_token_ids = history;
                    state.tokens_seen = next_tokens_seen;
                    state.valid = true;
                    return Ok(Qwen4ExpChunkOutput {
                        hidden_states: terminal_hidden_states,
                        logits: Vec::new(),
                        terminal_topk: Some(topk),
                        logits_token_count,
                        tokens_seen: next_tokens_seen,
                        prompt_workspace_released_bytes,
                    });
                }
            }
        }

        if pre_terminal_hyper_device_state.is_some() {
            return Err(ExecutorError::InvalidState(
                "pre-terminal device state requires the terminal device path",
            ));
        }
        if hidden_device_state.is_some() {
            hidden_states = materialize_packed_linear_layer_state(
                self.packed_linear.as_ref(),
                &mut hidden_device_state,
            )?;
        }

        if let Some(capture) = pre_terminal_hyper.as_mut() {
            capture.clear();
            capture.extend_from_slice(&hidden_states);
        }

        let terminal = run_hyper_connection_mixer_with_provider(
            self.packed_linear.as_ref(),
            &hidden_states,
            terminal_input_rows,
            self.topology.hc_low_rank,
            source.terminal_mixer_weights().map_err(source_error)?,
            geometry,
        )?;
        if let Some(observe) = observer.as_mut() {
            observe("terminal", None, &terminal.mixed_input);
        }
        let logits_start = (terminal_input_rows - logits_token_count) * self.topology.hidden_size;
        let output_head = source.output_head().map_err(source_error)?;
        let (logits, terminal_topk) = if let Some(top_k) = terminal_top_k {
            (
                Vec::new(),
                Some(run_output_head_topk_packed_with_provider(
                    self.packed_linear.as_ref(),
                    &terminal.mixed_input[logits_start..],
                    logits_token_count,
                    top_k,
                    output_head,
                    geometry,
                )?),
            )
        } else {
            (
                run_output_head_packed_with_provider(
                    self.packed_linear.as_ref(),
                    &terminal.mixed_input[logits_start..],
                    logits_token_count,
                    output_head,
                    geometry,
                )?,
                None,
            )
        };
        let next_tokens_seen = state
            .tokens_seen
            .checked_add(token_count)
            .ok_or(ExecutorError::InvalidState("token position overflow"))?;
        let history_limit = self.topology.ple_ngram_size.saturating_sub(1);
        let mut history = state.recent_token_ids.clone();
        history.extend_from_slice(token_ids);
        if history.len() > history_limit {
            history = history[history.len() - history_limit..].to_vec();
        }
        state.recent_token_ids = history;
        state.tokens_seen = next_tokens_seen;
        state.valid = true;
        Ok(Qwen4ExpChunkOutput {
            hidden_states: terminal.mixed_input,
            logits,
            terminal_topk,
            logits_token_count,
            tokens_seen: next_tokens_seen,
            prompt_workspace_released_bytes,
        })
    }
}

fn source_error<E: fmt::Display>(error: E) -> ExecutorError {
    ExecutorError::Source(error.to_string())
}

fn checked_mul(left: usize, right: usize, stage: &'static str) -> Result<usize, ExecutorError> {
    left.checked_mul(right)
        .ok_or(ExecutorError::InvalidTopology(stage))
}

fn expect_executor_len(
    field: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), ExecutorError> {
    if actual != expected {
        return Err(ExecutorError::LengthMismatch {
            field,
            actual,
            expected,
        });
    }
    Ok(())
}

fn text_rope(
    start_position: usize,
    token_count: usize,
    rotary_dim: usize,
    theta: f32,
) -> Result<(Vec<f32>, Vec<f32>), ExecutorError> {
    rope_for_rows(start_position, token_count, rotary_dim, theta, |physical, _| physical)
}

fn rope_for_rows(
    start_position: usize,
    token_count: usize,
    rotary_dim: usize,
    theta: f32,
    position_for: impl Fn(usize, usize) -> usize,
) -> Result<(Vec<f32>, Vec<f32>), ExecutorError> {
    if token_count == 0
        || rotary_dim == 0
        || rotary_dim % 2 != 0
        || !theta.is_finite()
        || theta <= 0.0
    {
        return Err(ExecutorError::InvalidTopology("text RoPE geometry"));
    }
    let half = rotary_dim / 2;
    let length = checked_mul(token_count, rotary_dim, "text RoPE output length")?;
    let mut cos = vec![0.0f32; length];
    let mut sin = vec![0.0f32; length];
    // Keep division (rather than reciprocal multiplication) identical to the
    // reference, but calculate each position-independent denominator once.
    let denominators = (0..half)
        .map(|dim| theta.powf((2 * dim) as f32 / rotary_dim as f32))
        .collect::<Vec<_>>();
    for token in 0..token_count {
        let position = start_position
            .checked_add(token)
            .ok_or(ExecutorError::InvalidState("RoPE position overflow"))?;
        for dim in 0..half {
            let frequency = position_for(position, dim) as f32 / denominators[dim];
            let cosine = frequency.cos();
            let sine = frequency.sin();
            let base = token * rotary_dim;
            cos[base + dim] = cosine;
            cos[base + half + dim] = cosine;
            sin[base + dim] = sine;
            sin[base + half + dim] = sine;
        }
    }
    Ok((cos, sin))
}

#[cfg(test)]
mod tests {
    #[test]
    fn layer_graph_fast_forward_never_skips_token_dependent_ple_work() {
        assert_eq!(super::graph_replay_layer_limit(0, 40, &[1]), 1);
        assert_eq!(super::graph_replay_layer_limit(1, 40, &[1]), 1);
        assert_eq!(super::graph_replay_layer_limit(4, 40, &[1]), 40);
        assert_eq!(super::graph_replay_layer_limit(4, 40, &[9, 1, 6]), 6);
        assert_eq!(super::graph_replay_layer_limit(4, 40, &[]), 40);
        assert_eq!(super::graph_replay_layer_limit(4, 40, &[100]), 40);
    }
    use super::*;
    use lokai_quant_dispatch::PackedFormat;

    #[derive(Debug)]
    struct TailProvider { fail: bool, cancellations: std::cell::Cell<usize> }
    impl PackedLinearProvider for TailProvider {
        fn provider_id(&self) -> &'static str { "test.tail" }
        fn project(&self, _: PackedMatrix<'_>, _: &[f32], _: usize) -> Result<Vec<f32>, String> {
            unreachable!()
        }
        fn materialize_layer_device_state_tail(&self, id: u64, rows: usize) -> Result<Option<Vec<f32>>, String> {
            assert_eq!(id, 7);
            if self.fail { Err("non-finite device state".into()) } else { Ok(Some(vec![1.; rows])) }
        }
        fn cancel_sparse_moe_layer_lease(&self, _: u64) {
            self.cancellations.set(self.cancellations.get() + 1);
        }
    }

    #[test]
    fn device_tail_success_consumes_once_and_validation_failure_is_not_swallowed() {
        for fail in [false, true] { for keep in [0, 1, 3] {
            let provider = TailProvider { fail, cancellations: std::cell::Cell::new(0) };
            let mut state = Some(PackedLinearLayerLeaseGuard::new(&provider, 7));
            let result = materialize_packed_linear_layer_tail(&provider, &mut state, keep);
            assert_eq!(result.is_err(), fail);
            assert_eq!(state.is_some(), fail);
            if let Ok(values) = result { assert_eq!(values.len(), keep); }
            drop(state);
            assert_eq!(provider.cancellations.get(), usize::from(fail));
        }}
    }

    #[test]
    fn device_state_retention_matches_next_layer_consumers() {
        assert!(layer_can_consume_device_state(
            AttentionKind::Linear,
            false,
            false,
            false,
        ));
        assert!(layer_can_consume_device_state(
            AttentionKind::Indexed,
            true,
            false,
            false,
        ));
        assert!(!layer_can_consume_device_state(
            AttentionKind::Indexed,
            false,
            false,
            false,
        ));
        assert!(!layer_can_consume_device_state(
            AttentionKind::Linear,
            true,
            true,
            false,
        ));
        assert!(layer_can_consume_device_state(
            AttentionKind::Linear,
            true,
            true,
            true,
        ));
    }

    struct TinySource {
        hyper_norm: Vec<f32>,
        hyper_down: Vec<u8>,
        hyper_up: Vec<u8>,
        hyper_inject: Vec<u8>,
        linear_qkv: Vec<u8>,
        linear_z: Vec<u8>,
        linear_beta: Vec<u8>,
        linear_alpha: Vec<u8>,
        linear_conv: Vec<f32>,
        linear_a: Vec<f32>,
        linear_dt: Vec<f32>,
        linear_norm: Vec<f32>,
        full_query_gate: Vec<u8>,
        full_key: Vec<u8>,
        full_value: Vec<u8>,
        full_index_query: Vec<u8>,
        full_index_key: Vec<u8>,
        full_norm: Vec<f32>,
        attention_output: Vec<u8>,
        router: Vec<u8>,
        expert_gate: Vec<u8>,
        expert_up: Vec<u8>,
        expert_down: Vec<u8>,
        shared_output_gate: Vec<u8>,
        output_head: Vec<u8>,
        ple_key: Vec<u8>,
        ple_value: Vec<u8>,
        ple_conv: Vec<u8>,
    }

    impl TinySource {
        fn new() -> Self {
            Self {
                hyper_norm: vec![1.0; 4],
                hyper_down: bf16_ones(4),
                hyper_up: bf16_ones(4),
                hyper_inject: bf16_ones(8),
                linear_qkv: bf16_ones(2 * 6),
                linear_z: bf16_ones(2 * 2),
                linear_beta: bf16_ones(2),
                linear_alpha: bf16_ones(2),
                linear_conv: (0..12)
                    .map(|index| if index % 2 == 0 { 0.25 } else { 0.75 })
                    .collect(),
                linear_a: vec![-0.5],
                linear_dt: vec![0.1],
                linear_norm: vec![1.0; 2],
                full_query_gate: bf16_ones(2 * 4),
                full_key: bf16_ones(2 * 2),
                full_value: bf16_ones(2 * 2),
                full_index_query: bf16_ones(2 * 2),
                full_index_key: bf16_ones(2 * 2),
                full_norm: vec![1.0; 2],
                attention_output: bf16_ones(2 * 2),
                router: bf16_ones(2 * 2),
                expert_gate: bf16_ones(2 * 2),
                expert_up: bf16_ones(2 * 2),
                expert_down: bf16_ones(2 * 2),
                shared_output_gate: bf16_ones(2),
                output_head: bf16_ones(2 * 4),
                ple_key: (0..4).flat_map(|_| {
                    let mut block = vec![0xaa; 18];
                    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                    block
                }).collect(),
                ple_value: (0..128).flat_map(|i| {
                    let value: f32 = match (i / 64, i % 64 % 3) {
                        (0, 0) => 0.25, (1, 1) => -0.125, _ => 0.0,
                    };
                    ((value.to_bits() >> 16) as u16).to_le_bytes()
                }).collect(),
                ple_conv: (0..4).flat_map(|_| [0x3400u16, 0x3a00]
                    .into_iter().flat_map(u16::to_le_bytes)).collect(),
            }
        }

        fn matrix<'a>(
            &'a self,
            payload: &'a [u8],
            input_dim: usize,
            output_dim: usize,
        ) -> PackedMatrix<'a> {
            PackedMatrix {
                format: PackedFormat::Bf16,
                payload,
                input_dim,
                output_dim,
            }
        }
    }

    fn bf16_ones(values: usize) -> Vec<u8> {
        let mut output = Vec::with_capacity(values * 2);
        for _ in 0..values {
            output.extend_from_slice(&0x3f80u16.to_le_bytes());
        }
        output
    }

    fn tiny_topology() -> Qwen4ExpTopology {
        Qwen4ExpTopology {
            hidden_size: 2,
            vocab_size: 4,
            hc_count: 2,
            hc_low_rank: 1,
            layer_kinds: vec![AttentionKind::Linear, AttentionKind::Indexed],
            ple_layer_ids: Vec::new(),
            ple_embedding_dim: 4,
            ple_ngram_size: 3,
            ple_heads_per_ngram: 1,
            ple_table_rows: 8,
            ple_conv_kernel: 2,
            ple_conv_dilation: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_key_head_dim: 2,
            linear_value_head_dim: 2,
            linear_conv_kernel: 2,
            full_num_attention_heads: 1,
            full_num_key_value_heads: 1,
            full_head_dim: 2,
            index_num_attention_heads: 1,
            index_head_dim: 2,
            index_compression_ratio: 2,
            index_token_budget: 2,
            rotary_dim: 2,
            rope_theta: 10_000.0,
            expert_count: 2,
            experts_per_token: 1,
            expert_intermediate_size: 2,
            normalize_expert_weights: true,
            rms_norm_eps: 1.0e-6,
            expert_catalog_layer_offset: 0,
            expert_catalog_layer_count: 3,
        }
    }

    impl Qwen4ExpRuntimeSource for TinySource {
        type Error = String;

        fn token_embeddings_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>, Self::Error> {
            Ok(token_ids
                .iter()
                .flat_map(|token| [*token as f32 / 10.0, (*token + 1) as f32 / 10.0])
                .collect())
        }

        fn ple_embeddings_f32(
            &self,
            _layer_index: usize,
            previous_token_ids: &[u32],
            token_ids: &[u32],
        ) -> Result<Vec<f32>, Self::Error> {
            let mut history = previous_token_ids.to_vec();
            let mut embeddings = Vec::new();
            for token in token_ids {
                history.push(*token);
                embeddings.extend((0..64).map(|i| {
                    let value = history.iter().rev().nth(i % 3).copied().unwrap_or(0);
                    (value + 1) as f32 * (i / 3 % 5 + 1) as f32 * 0.01
                        + (i % 7) as f32 * 0.001
                }));
            }
            Ok(embeddings)
        }

        fn ple_weights(&self, _layer_index: usize) -> Result<PleWeights<'_>, Self::Error> {
            Ok(PleWeights {
                key: PackedMatrix { format: PackedFormat::Q2_0, payload: &self.ple_key, input_dim: 64, output_dim: 4 },
                value_bf16: &self.ple_value,
                norm_key_f32: &self.hyper_norm, norm_query_f32: &self.hyper_norm,
                norm_conv_f32: &self.hyper_norm, conv_f16: &self.ple_conv,
            })
        }

        fn attention_hyper_weights(
            &self,
            _layer_index: usize,
        ) -> Result<GatedResidualWeights<'_>, Self::Error> {
            Ok(GatedResidualWeights {
                norm_f32: &self.hyper_norm,
                down_bf16: &self.hyper_down,
                up_bf16: &self.hyper_up,
                inject_bf16: &self.hyper_inject,
            })
        }

        fn linear_projection_weights(
            &self,
            _layer_index: usize,
        ) -> Result<PackedLinearAttentionProjectionWeights<'_>, Self::Error> {
            Ok(PackedLinearAttentionProjectionWeights {
                qkv: self.matrix(&self.linear_qkv, 2, 6),
                z: self.matrix(&self.linear_z, 2, 2),
                beta: self.matrix(&self.linear_beta, 2, 1),
                alpha: self.matrix(&self.linear_alpha, 2, 1),
            })
        }

        fn linear_body_weights(
            &self,
            _layer_index: usize,
        ) -> Result<LinearAttentionBodyWeights<'_>, Self::Error> {
            Ok(LinearAttentionBodyWeights {
                value_head_layout: crate::LinearValueHeadLayout::HfGrouped,
                conv_f32: &self.linear_conv,
                ssm_a_f32: &self.linear_a,
                dt_bias_f32: &self.linear_dt,
                norm_f32: &self.linear_norm,
            })
        }

        fn full_projection_weights(
            &self,
            _layer_index: usize,
        ) -> Result<PackedFullAttentionProjectionWeights<'_>, Self::Error> {
            Ok(PackedFullAttentionProjectionWeights {
                query_gate: self.matrix(&self.full_query_gate, 2, 4),
                key: self.matrix(&self.full_key, 2, 2),
                value: self.matrix(&self.full_value, 2, 2),
                index_query: self.matrix(&self.full_index_query, 2, 2),
                index_key: self.matrix(&self.full_index_key, 2, 2),
            })
        }

        fn full_body_weights(
            &self,
            _layer_index: usize,
        ) -> Result<FullAttentionBodyWeights<'_>, Self::Error> {
            Ok(FullAttentionBodyWeights {
                query_norm_f32: &self.full_norm,
                key_norm_f32: &self.full_norm,
                index_query_norm_f32: &self.full_norm,
                index_key_norm_f32: &self.full_norm,
            })
        }

        fn attention_output_weight(
            &self,
            _layer_index: usize,
        ) -> Result<PackedMatrix<'_>, Self::Error> {
            Ok(self.matrix(&self.attention_output, 2, 2))
        }

        fn ffn_hyper_weights(
            &self,
            layer_index: usize,
        ) -> Result<GatedResidualWeights<'_>, Self::Error> {
            self.attention_hyper_weights(layer_index)
        }

        fn router_bf16(&self, _layer_index: usize) -> Result<&[u8], Self::Error> {
            Ok(&self.router)
        }

        fn selected_experts(
            &self,
            _layer_index: usize,
            expert_indices: &[usize],
        ) -> Result<Vec<PackedSparseExpertWeights<'_>>, Self::Error> {
            Ok(expert_indices
                .iter()
                .map(|expert_index| PackedSparseExpertWeights {
                    expert_index: *expert_index,
                    gate: self.matrix(&self.expert_gate, 2, 2),
                    up: self.matrix(&self.expert_up, 2, 2),
                    down: self.matrix(&self.expert_down, 2, 2),
                })
                .collect())
        }

        fn shared_expert(
            &self,
            _layer_index: usize,
        ) -> Result<PackedSharedExpertWeights<'_>, Self::Error> {
            Ok(PackedSharedExpertWeights {
                gate: self.matrix(&self.expert_gate, 2, 2),
                up: self.matrix(&self.expert_up, 2, 2),
                down: self.matrix(&self.expert_down, 2, 2),
                output_gate: self.matrix(&self.shared_output_gate, 2, 1),
            })
        }

        fn terminal_mixer_weights(&self) -> Result<HyperConnectionMixerWeights<'_>, Self::Error> {
            Ok(HyperConnectionMixerWeights {
                norm_f32: &self.hyper_norm,
                down_bf16: &self.hyper_down,
                up_bf16: &self.hyper_up,
            })
        }

        fn output_head(&self) -> Result<PackedMatrix<'_>, Self::Error> {
            Ok(self.matrix(&self.output_head, 2, 4))
        }
    }

    #[test]
    fn qwen38_topology_matches_proven_tensor_inventory() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        topology.validate().unwrap();
        assert_eq!(topology.layer_kinds.len(), 48);
        assert_eq!(topology.expert_catalog_layer_offset, 0);
        assert_eq!(topology.expert_catalog_layer_count, 49);
        assert_eq!(topology.runtime_layer_index(0).unwrap(), 0);
        assert_eq!(topology.runtime_layer_index(47).unwrap(), 47);
        let mtp_topology = Qwen4ExpTopology::qwen38_flash_next_mtp();
        mtp_topology.validate().unwrap();
        assert_eq!(mtp_topology.expert_catalog_layer_offset, 48);
        assert_eq!(mtp_topology.expert_catalog_layer_count, 49);
        assert_eq!(mtp_topology.runtime_layer_index(0).unwrap(), 48);
        assert!(mtp_topology.runtime_layer_index(1).is_err());
        assert_eq!(
            topology
                .layer_kinds
                .iter()
                .filter(|kind| **kind == AttentionKind::Linear)
                .count(),
            36
        );
        assert_eq!(
            topology
                .layer_kinds
                .iter()
                .filter(|kind| **kind == AttentionKind::Indexed)
                .count(),
            12
        );
        let expected = expected_text_tensor_specs(&topology).unwrap();
        assert_eq!(expected.len(), 1224);
        assert_eq!(
            expected
                .iter()
                .find(|item| item.name == "blk.47.attn_q.weight")
                .unwrap()
                .shape,
            vec![2560, 12288]
        );
        assert_eq!(
            expected
                .iter()
                .find(|item| item.name == "per_layer_token_embd.weight")
                .unwrap()
                .shape,
            vec![160, 320_001_536]
        );
    }

    #[test]
    fn tensor_inventory_binding_is_exact_and_fail_closed() {
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let expected = expected_text_tensor_specs(&topology).unwrap();
        let descriptors = expected
            .iter()
            .map(|item| TensorDescriptor {
                name: &item.name,
                shape: &item.shape,
            })
            .collect::<Vec<_>>();
        let receipt = validate_text_tensor_inventory(&topology, &descriptors).unwrap();
        assert_eq!(receipt.expected_count, 1224);
        assert_eq!(receipt.linear_layers, 36);
        assert_eq!(receipt.indexed_layers, 12);

        let wrong_shape = [1usize, 2];
        let mut malformed = descriptors.clone();
        malformed[0].shape = &wrong_shape;
        assert!(matches!(
            validate_text_tensor_inventory(&topology, &malformed),
            Err(InventoryError::ShapeMismatch { .. })
        ));

        let mut missing = descriptors.clone();
        missing.pop();
        assert!(matches!(
            validate_text_tensor_inventory(&topology, &missing),
            Err(InventoryError::Missing(_))
        ));
    }

    #[test]
    fn text_rope_is_position_stable_across_chunks() {
        let (full_cos, full_sin) = text_rope(0, 5, 64, 10_000_000.0).unwrap();
        let (first_cos, first_sin) = text_rope(0, 2, 64, 10_000_000.0).unwrap();
        let (second_cos, second_sin) = text_rope(2, 3, 64, 10_000_000.0).unwrap();
        assert_eq!([first_cos, second_cos].concat(), full_cos);
        assert_eq!([first_sin, second_sin].concat(), full_sin);
    }

    #[test]
    fn text_rope_hoisted_denominators_preserve_reference_bits() {
        for (start, count, dim, theta) in [
            (0usize, 1usize, 2usize, 1.0f32), (0, 4096, 64, 10_000_000.0),
            (32768, 257, 128, 500_000.0), (262144, 31, 64, 10_000_000.0),
            (1_048_576, 7, 96, 10_000.0),
        ] {
            let (cos, sin) = text_rope(start, count, dim, theta).unwrap();
            for token in 0..count {
                for feature in 0..dim / 2 {
                    let angle = (start + token) as f32 / theta.powf((2 * feature) as f32 / dim as f32);
                    for offset in [feature, feature + dim / 2] {
                        assert_eq!(cos[token * dim + offset].to_bits(), angle.cos().to_bits());
                        assert_eq!(sin[token * dim + offset].to_bits(), angle.sin().to_bits());
                    }
                }
            }
        }
        assert!(text_rope(usize::MAX, 2, 64, 10_000.0).is_err());
        assert!(text_rope(0, usize::MAX, 64, 10_000.0).is_err());
    }

    #[test]
    fn complete_hybrid_executor_append_matches_one_shot() {
        let topology = tiny_topology();
        let executor = Qwen4ExpExecutor::new(topology.clone()).unwrap();
        let source = TinySource::new();
        let mut one_shot_state = Qwen4ExpSequenceState::new(topology.clone()).unwrap();
        let (one_shot, routing_trace) = executor
            .execute_chunk_with_routing_trace(&source, &[1, 2, 3], 0, &mut one_shot_state)
            .unwrap();
        assert_eq!(routing_trace.len(), 3 * topology.layer_kinds.len());
        assert!(routing_trace.iter().all(|record| {
            record.expert_indices.len() == topology.experts_per_token
                && record.scores.len() == topology.experts_per_token
        }));

        let mut append_state = Qwen4ExpSequenceState::new(topology).unwrap();
        let first = executor
            .execute_chunk(&source, &[1], 0, &mut append_state)
            .unwrap();
        let second = executor
            .execute_chunk(&source, &[2, 3], 0, &mut append_state)
            .unwrap();
        assert_eq!(
            [first.hidden_states, second.hidden_states].concat(),
            one_shot.hidden_states
        );
        assert_eq!([first.logits, second.logits].concat(), one_shot.logits);
        assert_eq!(append_state, one_shot_state);
        assert_eq!(append_state.tokens_seen, 3);
        assert!(append_state.valid);
    }

    #[test]
    fn layer_major_partial_routes_keep_stable_canonical_order() {
        let route = |token_offset, layer_index, expert| Qwen4ExpRoutingTraceRecord {
            token_offset,
            layer_index,
            expert_indices: vec![expert],
            scores: vec![1.0],
        };
        let first = route(0, 0, 1);
        let duplicate = route(0, 0, 2);
        let earlier = route(0, 1, 3);
        let later = route(1, 1, 4);
        let routes = interleave_prompt_routes(
            vec![vec![first.clone(), duplicate.clone()], vec![later.clone(), earlier.clone()]],
            2,
        ).unwrap();
        assert_eq!(routes, vec![first, duplicate, earlier, later]);
    }

    #[test]
    fn prompt_layer_tiles_cover_single_and_rebalanced_tail_shapes() {
        for (rows, tile, lengths) in [
            (0, 4, vec![]), (2, 4, vec![2]), (4, 4, vec![4]),
            (5, 4, vec![3, 2]), (9, 4, vec![4, 3, 2]),
            (4097, 4096, vec![4095, 2]), (3, 2, vec![2, 1]),
        ] {
            let ranges = prompt_layer_tile_ranges(rows, tile).collect::<Vec<_>>();
            assert_eq!(ranges.iter().map(|range| range.len()).collect::<Vec<_>>(), lengths);
            assert_eq!(ranges.into_iter().flatten().collect::<Vec<_>>(), (0..rows).collect::<Vec<_>>());
        }
    }

    #[test]
    fn layer_major_tiles_preserve_complete_hybrid_state_and_routes() {
        for tile_rows in [1, 2, 3, 8] {
            let topology = tiny_topology();
            let executor = Qwen4ExpExecutor::new(topology.clone()).unwrap();
            let source = TinySource::new();
            let mut expected = Qwen4ExpSequenceState::new(topology.clone()).unwrap();
            let mut actual = expected.clone();
            executor.execute_chunk(&source, &[1, 2], 1, &mut expected).unwrap();
            executor.execute_chunk(&source, &[1, 2], 1, &mut actual).unwrap();
            let tokens = [3, 1, 2, 3, 2, 1, 3];
            let mut expected_routes = Vec::new();
            let mut last = None;
            for (tile, ids) in tokens.chunks(tile_rows).enumerate() {
                let (out, mut routes) = executor.execute_chunk_topk_with_routing_trace(
                    &source, ids, 1, 2, &mut expected).unwrap();
                for route in &mut routes { route.token_offset += tile * tile_rows; }
                expected_routes.extend(routes);
                last = Some(out);
            }
            expected_routes.sort_by_key(|route| (route.token_offset, route.layer_index));
            let (out, routes) = executor.execute_layer_major_prefill(&source, &tokens,
                tile_rows, 2, &mut actual).unwrap();
            assert_eq!(out.terminal_topk, last.unwrap().terminal_topk);
            assert_eq!(routes, expected_routes);
            assert_eq!(actual, expected);
        }
    }

    struct PromptProbe {
        cancel_at: Option<usize>,
        seen: std::cell::RefCell<Vec<usize>>,
    }
    impl PromptExecutionControl for PromptProbe {
        fn checkpoint(&self, completed: usize, total: usize) -> Result<(), ExecutorError> {
            assert!(completed <= total);
            self.seen.borrow_mut().push(completed);
            if self.cancel_at.is_some_and(|limit| completed >= limit) {
                Err(ExecutorError::Cancelled)
            } else { Ok(()) }
        }
    }

    #[test]
    fn native_prompt_control_preserves_hybrid_math_and_routing() {
        for mode in 0..3 {
            let topology = tiny_topology();
            let executor = Qwen4ExpExecutor::new(topology.clone()).unwrap();
            let source = TinySource::new();
            let mut expected = Qwen4ExpSequenceState::new(topology).unwrap();
            let mut actual = expected.clone();
            let control = PromptProbe { cancel_at: None, seen: Default::default() };
            for ids in [&[1, 2, 3][..], &[2, 1][..]] {
                match mode {
                    0 => {
                        let plain = executor.execute_chunk_topk_with_routing_trace(&source, ids, 1, 2, &mut expected).unwrap();
                        let observed = executor.execute_chunk_topk_with_routing_trace_controlled(
                            &source, ids, 1, 2, &mut actual, Some(&control)).unwrap();
                        assert_eq!(plain.0.terminal_topk, observed.0.terminal_topk);
                        assert_eq!(plain.1, observed.1);
                    }
                    1 => {
                        let plain = executor.execute_chunk_body_with_routing_trace(&source, ids, &mut expected).unwrap();
                        let observed = executor.execute_chunk_body_with_routing_trace_controlled(
                            &source, ids, &mut actual, Some(&control)).unwrap();
                        assert_eq!(plain, observed);
                    }
                    _ => {
                        let plain = executor.execute_layer_major_prefill(&source, ids, 2, 2, &mut expected).unwrap();
                        let observed = executor.execute_layer_major_prefill_controlled(
                            &source, ids, 2, 2, &mut actual, Some(&control)).unwrap();
                        assert_eq!(plain.0.terminal_topk, observed.0.terminal_topk);
                        assert_eq!(plain.1, observed.1);
                    }
                }
                assert_eq!(actual, expected);
            }
            assert!(control.seen.borrow().contains(&1));
        }
    }

    #[test]
    fn native_prefill_cancel_invalidates_partial_state_and_denies_append() {
        for mode in 0..3 { for cancel_at in [0, 1] {
            let topology = tiny_topology();
            let executor = Qwen4ExpExecutor::new(topology.clone()).unwrap();
            let source = TinySource::new();
            let mut state = Qwen4ExpSequenceState::new(topology).unwrap();
            let control = PromptProbe { cancel_at: Some(cancel_at), seen: Default::default() };
            let error = match mode {
                0 => executor.execute_chunk_topk_with_routing_trace_controlled(
                    &source, &[1, 2, 3], 1, 2, &mut state, Some(&control)).unwrap_err(),
                1 => executor.execute_chunk_body_with_routing_trace_controlled(
                    &source, &[1, 2, 3], &mut state, Some(&control)).unwrap_err(),
                _ => executor.execute_layer_major_prefill_controlled(
                    &source, &[1, 2, 3], 2, 2, &mut state, Some(&control)).unwrap_err(),
            };
            assert!(matches!(error, ExecutorError::Cancelled));
            assert!(!state.valid);
            assert!(executor.execute_chunk(&source, &[1], 1, &mut state).is_err());
        }}
    }

    #[test]
    fn prompt_layer_failure_keeps_detection_boundary_and_invalidates_state() {
        #[derive(Debug)]
        struct FailAt(usize);
        impl PackedLinearProvider for FailAt {
            fn provider_id(&self) -> &'static str { "test.prompt_layer_boundary" }
            fn project(&self, matrix: PackedMatrix<'_>, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
                ReferenceCpuPackedLinearProvider.project(matrix, input, rows)
            }
            fn begin_prompt_layer_tiles(&self, layer: usize, _: usize, _: usize) -> Result<(), String> {
                if layer == self.0 { Err("cuda_session_stream_sync_failed:status=700".into()) }
                else { Ok(()) }
            }
        }
        for (layer, prior) in [(0, "none"), (1, "0")] {
            let topology = tiny_topology();
            let executor = Qwen4ExpExecutor::with_packed_linear_provider(
                topology.clone(), Arc::new(FailAt(layer)),
            ).unwrap();
            let source = TinySource::new();
            let mut state = Qwen4ExpSequenceState::new(topology).unwrap();
            executor.execute_chunk(&source, &[1, 2], 1, &mut state).unwrap();
            let error = executor.execute_layer_major_prefill(&source, &[1, 2, 3], 2, 2, &mut state)
                .unwrap_err();
            assert!(format!("{error:?}").contains(&format!(
                "cuda_session_stream_sync_failed:status=700:prompt_layer_begin={layer}:prior_layer_in_slab={prior}:cache_rows_before=2:prompt_rows=3:tile_rows=2"
            )), "{error:?}");
            assert!(!state.valid);
        }
    }

    #[test]
    fn layer_major_ple_history_survives_initial_prompt_and_retained_appends() {
        for tile_rows in [1, 2, 3, 8] {
            let mut topology = tiny_topology();
            topology.ple_layer_ids = vec![1];
            topology.ple_embedding_dim = 64;
            let executor = Qwen4ExpExecutor::new(topology.clone()).unwrap();
            let source = TinySource::new();
            let mut expected = Qwen4ExpSequenceState::new(topology).unwrap();
            let mut actual = expected.clone();
            let mut total = 0;
            let mut previous_ple_history = None;
            for tokens in [&[1, 2, 3, 2, 1][..], &[3, 1, 2, 3, 2, 1, 3][..], &[2][..]] {
                let mut expected_routes = Vec::new();
                let mut last = None;
                for (tile, ids) in tokens.chunks(tile_rows).enumerate() {
                    let (out, mut routes) = executor.execute_chunk_topk_with_routing_trace(
                        &source, ids, 1, 2, &mut expected).unwrap();
                    for route in &mut routes { route.token_offset += tile * tile_rows; }
                    expected_routes.extend(routes);
                    last = Some(out);
                }
                expected_routes.sort_by_key(|route| (route.token_offset, route.layer_index));
                let (out, routes) = executor.execute_layer_major_prefill(
                    &source, tokens, tile_rows, 2, &mut actual).unwrap();
                total += tokens.len();
                assert_eq!(out.terminal_topk, last.unwrap().terminal_topk);
                assert_eq!(routes, expected_routes);
                assert_eq!(actual, expected);
                assert_eq!(actual.tokens_seen, total);
                let ple = actual.ple.as_ref().unwrap();
                assert_eq!(ple.tokens_seen, total);
                assert!(ple.history.iter().any(|value| *value != 0.0));
                if let Some(previous) = previous_ple_history {
                    assert_ne!(ple.history, previous);
                }
                previous_ple_history = Some(ple.history.clone());
            }
        }
    }

    #[test]
    fn ple_device_capability_does_not_require_a_device_state_from_an_unleased_layer() {
        #[derive(Debug)]
        struct PleCapableHostProvider;
        impl PackedLinearProvider for PleCapableHostProvider {
            fn provider_id(&self) -> &'static str { "test.ple_capable_host" }
            fn project(&self, matrix: PackedMatrix<'_>, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
                ReferenceCpuPackedLinearProvider.project(matrix, input, rows)
            }
            fn supports_ple_device_state_for_rows(&self, _: usize) -> bool { true }
            fn sparse_moe_layer_device_lease_supported(&self, _: usize) -> bool { false }
        }
        let mut topology = tiny_topology();
        topology.ple_layer_ids = vec![1];
        topology.ple_embedding_dim = 64;
        let control = Qwen4ExpExecutor::new(topology.clone()).unwrap();
        let candidate = Qwen4ExpExecutor::with_packed_linear_provider(
            topology.clone(), Arc::new(PleCapableHostProvider),
        ).unwrap();
        let source = TinySource::new();
        let mut expected = Qwen4ExpSequenceState::new(topology).unwrap();
        let mut actual = expected.clone();
        for token in [1, 2, 3] {
            let a = control.execute_chunk(&source, &[token], 0, &mut expected).unwrap();
            let b = candidate.execute_chunk(&source, &[token], 0, &mut actual).unwrap();
            assert_eq!(a.logits, b.logits);
            assert_eq!(actual, expected);
        }
    }

    #[derive(Debug)]
    struct FusedLinearProvider {
        malformed: bool,
        fuse_attention_ffn_entry: bool,
        fuse_device_layer_lease: bool,
        fuse_cross_layer_device_state: bool,
        calls: std::sync::atomic::AtomicUsize,
        lease_calls: std::sync::atomic::AtomicUsize,
        lease_cancellations: std::sync::atomic::AtomicUsize,
        pending_lease: std::sync::Mutex<Option<(Vec<f32>, Vec<f32>)>>,
        completed_state: std::sync::Mutex<Option<Vec<f32>>>,
    }

    #[test]
    fn observation_does_not_change_execution_or_state() {
        let topology = tiny_topology();
        let executor = Qwen4ExpExecutor::new(topology.clone()).unwrap();
        let source = TinySource::new();
        let mut expected_state = Qwen4ExpSequenceState::new(topology.clone()).unwrap();
        let mut actual_state = expected_state.clone();
        let expected = executor
            .execute_chunk(&source, &[1, 2, 3], 0, &mut expected_state)
            .unwrap();
        let mut stages = Vec::new();
        let actual = executor
            .execute_chunk_observed(
                &source,
                &[1, 2, 3],
                0,
                &mut actual_state,
                &mut |stage, layer, values| {
                    assert!(values.iter().all(|x| x.is_finite()));
                    stages.push((stage.to_owned(), layer));
                },
            )
            .unwrap();
        assert_eq!(actual.logits, expected.logits);
        assert_eq!(actual.hidden_states, expected.hidden_states);
        assert_eq!(actual_state, expected_state);
        assert_eq!(
            stages,
            vec![
                ("embedding".into(), None),
                ("attention".into(), Some(0)),
                ("ffn".into(), Some(0)),
                ("attention".into(), Some(1)),
                ("ffn".into(), Some(1)),
                ("terminal".into(), None)
            ]
        );
        assert!(executor
            .execute_chunk_observed(&source, &[], 0, &mut actual_state, &mut |_, _, _| {})
            .is_err());
        assert!(!actual_state.valid);
    }

    impl PackedLinearProvider for FusedLinearProvider {
        fn provider_id(&self) -> &'static str {
            "test.fused_linear"
        }

        fn supports_cross_layer_device_state(&self) -> bool {
            self.fuse_cross_layer_device_state
        }

        fn project(
            &self,
            matrix: PackedMatrix<'_>,
            input: &[f32],
            batch: usize,
        ) -> Result<Vec<f32>, String> {
            ReferenceCpuPackedLinearProvider.project(matrix, input, batch)
        }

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
        ) -> Result<Option<crate::GatedLinearAttentionBodyOutputs>, String> {
            if token_count != 1 {
                return Ok(None);
            }
            let completed_input;
            let hyper_input = if let Some(state_id) = input_device_state {
                if !self.fuse_cross_layer_device_state || state_id != 8 {
                    return Err("test cross-layer device state unsupported".into());
                }
                completed_input = self
                    .completed_state
                    .lock()
                    .map_err(|_| "test completed device state poisoned".to_string())?
                    .take()
                    .ok_or_else(|| "test completed device state missing".to_string())?;
                completed_input.as_slice()
            } else {
                hyper_input
            };
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let entry = run_gated_linear_attention_input_projections_packed_with_provider(
                &ReferenceCpuPackedLinearProvider,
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
            let mut gated_norm = ReferenceCpuPackedLinearProvider.linear_attention_gated_norm(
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
            if self.fuse_attention_ffn_entry {
                let attention_output = run_attention_output_projection_packed_with_provider(
                    &ReferenceCpuPackedLinearProvider,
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
                let mut ffn_entry = run_gated_residual_boundary_with_provider(
                    &ReferenceCpuPackedLinearProvider,
                    &post_attention_hidden,
                    token_count,
                    low_rank,
                    ffn_hyper_weights,
                    geometry,
                )
                .map_err(|error| error.to_string())?;
                if self.malformed {
                    ffn_entry.mixed_input.clear();
                }
                let device_layer_lease =
                    self.fuse_device_layer_lease && allow_device_layer_lease && !self.malformed;
                if device_layer_lease {
                    self.pending_lease
                        .lock()
                        .map_err(|_| "test device layer lease poisoned".to_string())?
                        .replace((
                            post_attention_hidden.clone(),
                            ffn_entry.injection_weights.clone(),
                        ));
                }
                return Ok(Some(crate::GatedLinearAttentionBodyOutputs {
                    gated_norm: Vec::new(),
                    injection_weights: entry.injection_weights,
                    attention_output: None,
                    attention_ffn_entry: Some(crate::GatedLinearAttentionLayerEntryOutputs {
                        post_attention_hidden: if device_layer_lease {
                            Vec::new()
                        } else {
                            post_attention_hidden
                        },
                        ffn_entry: crate::GatedResidualBoundaryOutputs {
                            mixed_input: ffn_entry.mixed_input,
                            injection_weights: if device_layer_lease {
                                Vec::new()
                            } else {
                                ffn_entry.injection_weights
                            },
                        },
                        device_layer_lease: device_layer_lease.then_some(7),
                    }),
                    completed_layer_device_state: None,
                }));
            }
            if self.malformed {
                gated_norm.clear();
            }
            Ok(Some(crate::GatedLinearAttentionBodyOutputs {
                gated_norm,
                injection_weights: entry.injection_weights,
                attention_output: None,
                attention_ffn_entry: None,
                completed_layer_device_state: None,
            }))
        }

        fn complete_sparse_moe_layer_lease(
            &self,
            device_layer_lease: u64,
            _layer_index: usize,
            _expert_catalog_layer_index: usize,
            _expert_catalog_layer_count: usize,
            retain_device_state: bool,
            hidden_states: &[f32],
            token_count: usize,
            routing_scores: &[f32],
            expert_indices: &[usize],
            expert_sources: &[PackedSparseExpertWeights<'_>],
            shared: PackedSharedExpertWeights<'_>,
            intermediate_size: usize,
            geometry: PleGeometry,
            _prompt_destination: Option<(u64, usize)>,
        ) -> Result<Option<PackedLinearLayerLeaseCompletion>, String> {
            if !self.fuse_device_layer_lease || device_layer_lease != 7 {
                return Ok(None);
            }
            let (post_attention_hidden, injection_weights) = self
                .pending_lease
                .lock()
                .map_err(|_| "test device layer lease poisoned".to_string())?
                .take()
                .ok_or_else(|| "test device layer lease missing".to_string())?;
            let moe = run_sparse_moe_packed_with_provider(
                &ReferenceCpuPackedLinearProvider,
                hidden_states,
                token_count,
                routing_scores,
                expert_indices,
                expert_sources,
                shared,
                intermediate_size,
                geometry,
            )
            .map_err(|error| error.to_string())?;
            let output = run_hyper_connection_scatter_f32(
                &post_attention_hidden,
                &injection_weights,
                &moe.output,
                token_count,
                geometry,
            )
            .map_err(|error| error.to_string())?;
            self.lease_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if retain_device_state {
                if !self.fuse_cross_layer_device_state {
                    return Err("test cross-layer device state unsupported".into());
                }
                self.completed_state
                    .lock()
                    .map_err(|_| "test completed device state poisoned".to_string())?
                    .replace(output);
                Ok(Some(PackedLinearLayerLeaseCompletion::Device(8)))
            } else {
                Ok(Some(PackedLinearLayerLeaseCompletion::Host(output)))
            }
        }

        fn materialize_layer_device_state(
            &self,
            device_layer_state: u64,
        ) -> Result<Option<Vec<f32>>, String> {
            if !self.fuse_cross_layer_device_state || device_layer_state != 8 {
                return Ok(None);
            }
            Ok(self
                .completed_state
                .lock()
                .map_err(|_| "test completed device state poisoned".to_string())?
                .take())
        }

        fn cancel_sparse_moe_layer_lease(&self, device_layer_lease: u64) {
            let pending = device_layer_lease == 7
                && self
                    .pending_lease
                    .lock()
                    .ok()
                    .and_then(|mut lease| lease.take())
                    .is_some();
            let completed = device_layer_lease == 8
                && self
                    .completed_state
                    .lock()
                    .ok()
                    .and_then(|mut state| state.take())
                    .is_some();
            if pending || completed {
                self.lease_cancellations
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn fused_linear_dispatch_preserves_state_and_multirow_fallback() {
        let topology = tiny_topology();
        let provider = Arc::new(FusedLinearProvider {
            malformed: false,
            fuse_attention_ffn_entry: false,
            fuse_device_layer_lease: false,
            fuse_cross_layer_device_state: false,
            calls: std::sync::atomic::AtomicUsize::new(0),
            lease_calls: std::sync::atomic::AtomicUsize::new(0),
            lease_cancellations: std::sync::atomic::AtomicUsize::new(0),
            pending_lease: std::sync::Mutex::new(None),
            completed_state: std::sync::Mutex::new(None),
        });
        let candidate =
            Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), provider.clone())
                .unwrap();
        let reference = Qwen4ExpExecutor::new(topology.clone()).unwrap();
        let source = TinySource::new();
        let mut actual = Qwen4ExpSequenceState::new(topology.clone()).unwrap();
        let mut expected = Qwen4ExpSequenceState::new(topology).unwrap();
        for tokens in [&[1][..], &[2, 3][..], &[4][..]] {
            let a = candidate
                .execute_chunk(&source, tokens, 0, &mut actual)
                .unwrap();
            let b = reference
                .execute_chunk(&source, tokens, 0, &mut expected)
                .unwrap();
            assert_eq!(a.hidden_states, b.hidden_states);
            assert_eq!(a.logits, b.logits);
            assert_eq!(actual, expected);
        }
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    #[test]
    fn malformed_fused_linear_output_invalidates_sequence() {
        let topology = tiny_topology();
        let executor = Qwen4ExpExecutor::with_packed_linear_provider(
            topology.clone(),
            Arc::new(FusedLinearProvider {
                malformed: true,
                fuse_attention_ffn_entry: false,
                fuse_device_layer_lease: false,
                fuse_cross_layer_device_state: false,
                calls: std::sync::atomic::AtomicUsize::new(0),
                lease_calls: std::sync::atomic::AtomicUsize::new(0),
                lease_cancellations: std::sync::atomic::AtomicUsize::new(0),
                pending_lease: std::sync::Mutex::new(None),
                completed_state: std::sync::Mutex::new(None),
            }),
        )
        .unwrap();
        let mut state = Qwen4ExpSequenceState::new(topology).unwrap();
        assert!(matches!(
            executor.execute_chunk(&TinySource::new(), &[1], 0, &mut state),
            Err(ExecutorError::LengthMismatch {
                field: "fused linear gated norm",
                ..
            })
        ));
        assert!(!state.valid);
    }

    #[test]
    fn fused_attention_ffn_entry_preserves_execution_and_state() {
        let topology = tiny_topology();
        let provider = Arc::new(FusedLinearProvider {
            malformed: false,
            fuse_attention_ffn_entry: true,
            fuse_device_layer_lease: false,
            fuse_cross_layer_device_state: false,
            calls: std::sync::atomic::AtomicUsize::new(0),
            lease_calls: std::sync::atomic::AtomicUsize::new(0),
            lease_cancellations: std::sync::atomic::AtomicUsize::new(0),
            pending_lease: std::sync::Mutex::new(None),
            completed_state: std::sync::Mutex::new(None),
        });
        let candidate =
            Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), provider.clone())
                .unwrap();
        let reference = Qwen4ExpExecutor::new(topology.clone()).unwrap();
        let source = TinySource::new();
        let mut actual = Qwen4ExpSequenceState::new(topology.clone()).unwrap();
        let mut expected = Qwen4ExpSequenceState::new(topology).unwrap();
        for tokens in [&[1][..], &[2, 3][..], &[4][..]] {
            let a = candidate
                .execute_chunk(&source, tokens, 0, &mut actual)
                .unwrap();
            let b = reference
                .execute_chunk(&source, tokens, 0, &mut expected)
                .unwrap();
            assert_eq!(a.hidden_states, b.hidden_states);
            assert_eq!(a.logits, b.logits);
            assert_eq!(actual, expected);
        }
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    #[test]
    fn device_layer_lease_preserves_execution_and_state() {
        let topology = tiny_topology();
        let provider = Arc::new(FusedLinearProvider {
            malformed: false,
            fuse_attention_ffn_entry: true,
            fuse_device_layer_lease: true,
            fuse_cross_layer_device_state: false,
            calls: std::sync::atomic::AtomicUsize::new(0),
            lease_calls: std::sync::atomic::AtomicUsize::new(0),
            lease_cancellations: std::sync::atomic::AtomicUsize::new(0),
            pending_lease: std::sync::Mutex::new(None),
            completed_state: std::sync::Mutex::new(None),
        });
        let candidate =
            Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), provider.clone())
                .unwrap();
        let reference = Qwen4ExpExecutor::new(topology.clone()).unwrap();
        let source = TinySource::new();
        let mut actual = Qwen4ExpSequenceState::new(topology.clone()).unwrap();
        let mut expected = Qwen4ExpSequenceState::new(topology).unwrap();
        for token in [1, 2, 3] {
            let a = candidate
                .execute_chunk(&source, &[token], 0, &mut actual)
                .unwrap();
            let b = reference
                .execute_chunk(&source, &[token], 0, &mut expected)
                .unwrap();
            assert_eq!(a.hidden_states, b.hidden_states);
            assert_eq!(a.logits, b.logits);
            assert_eq!(actual, expected);
        }
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::Relaxed), 3);
        assert_eq!(
            provider
                .lease_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            3
        );
        assert_eq!(
            provider
                .lease_cancellations
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert!(provider.pending_lease.lock().unwrap().is_none());
    }

    #[test]
    fn cross_layer_device_state_preserves_consecutive_linear_layers() {
        let mut topology = tiny_topology();
        topology.layer_kinds = vec![
            AttentionKind::Linear,
            AttentionKind::Linear,
            AttentionKind::Linear,
        ];
        let provider = Arc::new(FusedLinearProvider {
            malformed: false,
            fuse_attention_ffn_entry: true,
            fuse_device_layer_lease: true,
            fuse_cross_layer_device_state: true,
            calls: std::sync::atomic::AtomicUsize::new(0),
            lease_calls: std::sync::atomic::AtomicUsize::new(0),
            lease_cancellations: std::sync::atomic::AtomicUsize::new(0),
            pending_lease: std::sync::Mutex::new(None),
            completed_state: std::sync::Mutex::new(None),
        });
        let candidate =
            Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), provider.clone())
                .unwrap();
        let reference = Qwen4ExpExecutor::new(topology.clone()).unwrap();
        let source = TinySource::new();
        let mut actual = Qwen4ExpSequenceState::new(topology.clone()).unwrap();
        let mut expected = Qwen4ExpSequenceState::new(topology).unwrap();
        for token in [1, 2, 3] {
            let a = candidate
                .execute_chunk(&source, &[token], 0, &mut actual)
                .unwrap();
            let b = reference
                .execute_chunk(&source, &[token], 0, &mut expected)
                .unwrap();
            assert_eq!(a.hidden_states, b.hidden_states);
            assert_eq!(a.logits, b.logits);
            assert_eq!(actual, expected);
        }
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::Relaxed), 9);
        assert_eq!(
            provider
                .lease_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            9
        );
        assert_eq!(
            provider
                .lease_cancellations
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert!(provider.pending_lease.lock().unwrap().is_none());
        assert!(provider.completed_state.lock().unwrap().is_none());
    }

    #[test]
    fn malformed_fused_attention_ffn_entry_invalidates_sequence() {
        let topology = tiny_topology();
        let executor = Qwen4ExpExecutor::with_packed_linear_provider(
            topology.clone(),
            Arc::new(FusedLinearProvider {
                malformed: true,
                fuse_attention_ffn_entry: true,
                fuse_device_layer_lease: false,
                fuse_cross_layer_device_state: false,
                calls: std::sync::atomic::AtomicUsize::new(0),
                lease_calls: std::sync::atomic::AtomicUsize::new(0),
                lease_cancellations: std::sync::atomic::AtomicUsize::new(0),
                pending_lease: std::sync::Mutex::new(None),
                completed_state: std::sync::Mutex::new(None),
            }),
        )
        .unwrap();
        let mut state = Qwen4ExpSequenceState::new(topology).unwrap();
        assert!(matches!(
            executor.execute_chunk(&TinySource::new(), &[1], 0, &mut state),
            Err(ExecutorError::LengthMismatch {
                field: "fused FFN mixed input",
                ..
            })
        ));
        assert!(!state.valid);
    }
}
