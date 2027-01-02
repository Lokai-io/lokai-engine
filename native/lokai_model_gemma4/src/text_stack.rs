use crate::{
    Gemma4CpuDecoderLayer, Gemma4DecoderLayerCachedKvInput, Gemma4DecoderLayerCachedStep,
    Gemma4DecoderLayerForward, Gemma4DecoderLayerKvInput,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::path::Path;
use std::time::Instant;

const MAX_STACK_JSON_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4TextStackError {
    message: String,
}

impl Gemma4TextStackError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Gemma4TextStackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Gemma4TextStackError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvAction {
    ProjectOwn,
    ProjectAndStore,
    Store,
    Reuse,
}

impl KvAction {
    fn parse(value: &str, layer_idx: usize) -> Result<Self, Gemma4TextStackError> {
        match value {
            "project_own_kv" => Ok(Self::ProjectOwn),
            "project_and_store_shared_kv" => Ok(Self::ProjectAndStore),
            "store_shared_kv" => Ok(Self::Store),
            "reuse_shared_kv" => Ok(Self::Reuse),
            other => Err(Gemma4TextStackError::new(format!(
                "shared_kv_action_unsupported:layer={layer_idx}:action={other}"
            ))),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::ProjectOwn => "project_own_kv",
            Self::ProjectAndStore => "project_and_store_shared_kv",
            Self::Store => "store_shared_kv",
            Self::Reuse => "reuse_shared_kv",
        }
    }

    const fn stores(self) -> bool {
        matches!(self, Self::ProjectAndStore | Self::Store)
    }
}

#[derive(Clone, Debug)]
struct LayerExecutionPlan {
    layer_idx: usize,
    layer_type: String,
    action: KvAction,
    producer_layer: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4TextStackForwardReceipt {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_owner: &'static str,
    pub layer_sequence: Vec<usize>,
    pub full_stack: bool,
    pub seq_len: usize,
    pub hidden_size: usize,
    pub layer_count: usize,
    pub layer_width: usize,
    pub output_shape: [usize; 2],
    pub output_flat: Vec<f32>,
    pub last_layer: Value,
    pub shared_kv_store_layers: Vec<usize>,
    pub shared_kv_reuse_events: Vec<Value>,
    pub stage_summaries: Value,
    pub semantic_contract: Value,
    pub retained_layer_count: usize,
    pub retained_tensor_count: usize,
    pub retained_source_bytes: usize,
    pub elapsed_ms: f64,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
}

pub type Gemma4LayerKvCache = HashMap<usize, (Vec<f32>, Vec<f32>)>;

#[derive(Clone, Debug)]
pub struct Gemma4TextStackForward {
    pub receipt: Gemma4TextStackForwardReceipt,
    pub layer_kv_cache: Gemma4LayerKvCache,
    pub shared_kv_cache: Gemma4LayerKvCache,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4TextStackCachedStepReceipt {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_owner: &'static str,
    pub layer_sequence: Vec<usize>,
    pub decode_position: usize,
    pub cache_seq_len: usize,
    pub hidden_size: usize,
    pub output_flat: Vec<f32>,
    pub shared_kv_store_layers: Vec<usize>,
    pub shared_kv_reuse_events: Vec<Value>,
    pub layer_kv_cache_entries: usize,
    pub shared_kv_cache_entries: usize,
    pub stage_summaries: Value,
    pub elapsed_ms: f64,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
}

pub struct Gemma4CpuTextStack {
    pub(crate) max_positions: Option<usize>,
    layers: Vec<Gemma4CpuDecoderLayer>,
    plans: Vec<LayerExecutionPlan>,
    layer_sequence: Vec<usize>,
    total_layer_count: usize,
}

impl Gemma4CpuTextStack {
    pub fn open(
        bindings_json_path: impl AsRef<Path>,
        bridge_plan_path: impl AsRef<Path>,
        pack_dir: impl AsRef<Path>,
        layer_sequence: &[usize],
    ) -> Result<Self, Gemma4TextStackError> {
        let bindings = read_bounded_json(bindings_json_path.as_ref(), "bindings")?;
        let bridge_plan = read_bounded_json(bridge_plan_path.as_ref(), "bridge_plan")?;
        Self::open_from_values(&bindings, &bridge_plan, pack_dir, layer_sequence)
    }

    pub fn open_from_values(
        bindings: &Value,
        bridge_plan: &Value,
        pack_dir: impl AsRef<Path>,
        layer_sequence: &[usize],
    ) -> Result<Self, Gemma4TextStackError> {
        if !bindings
            .get("binding_loader_ok")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Gemma4TextStackError::new(
                "gemma4_tensor_bindings_not_ok_for_text_stack",
            ));
        }
        if !bridge_plan
            .get("bridge_valid")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Gemma4TextStackError::new(
                "gemma4_bridge_plan_not_valid_for_text_stack",
            ));
        }
        if layer_sequence.is_empty() {
            return Err(Gemma4TextStackError::new("layer_sequence_empty"));
        }

        let binding_layers = bindings
            .get("layer_bindings")
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4TextStackError::new("layer_bindings_missing_array"))?;
        let total_layer_count = binding_layers.len();
        if total_layer_count == 0 {
            return Err(Gemma4TextStackError::new("layer_bindings_empty"));
        }
        let mut binding_types = BTreeMap::new();
        for layer in binding_layers {
            let layer_idx = json_usize(layer.get("layer"), "binding_layer_index")?;
            let layer_type = layer
                .get("layer_type")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    Gemma4TextStackError::new(format!(
                        "binding_layer_type_missing:layer={layer_idx}"
                    ))
                })?;
            if layer_type != "sliding_attention" && layer_type != "full_attention" {
                return Err(Gemma4TextStackError::new(format!(
                    "binding_layer_type_unsupported:layer={layer_idx}:type={layer_type}"
                )));
            }
            if binding_types
                .insert(layer_idx, layer_type.to_string())
                .is_some()
            {
                return Err(Gemma4TextStackError::new(format!(
                    "duplicate_binding_layer:{layer_idx}"
                )));
            }
        }
        for expected in 0..total_layer_count {
            if !binding_types.contains_key(&expected) {
                return Err(Gemma4TextStackError::new(format!(
                    "non_contiguous_binding_layers:missing={expected}"
                )));
            }
        }

        let shared_layers = bridge_plan
            .get("shared_kv_plan")
            .and_then(|value| value.get("layers"))
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4TextStackError::new("shared_kv_plan_layers_missing_array"))?;
        let mut shared_by_layer = BTreeMap::new();
        for entry in shared_layers {
            let layer_idx = json_usize(entry.get("layer"), "shared_kv_layer_index")?;
            let layer_type = entry
                .get("layer_type")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    Gemma4TextStackError::new(format!(
                        "shared_kv_layer_type_missing:layer={layer_idx}"
                    ))
                })?;
            let action_raw = entry
                .get("kv_action")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    Gemma4TextStackError::new(format!("shared_kv_action_missing:layer={layer_idx}"))
                })?;
            let producer_layer = json_usize(
                entry.get("producer_layer"),
                &format!("shared_kv_producer_layer:{layer_idx}"),
            )?;
            let binding_type = binding_types.get(&layer_idx).ok_or_else(|| {
                Gemma4TextStackError::new(format!(
                    "shared_kv_layer_missing_binding:layer={layer_idx}"
                ))
            })?;
            if binding_type != layer_type {
                return Err(Gemma4TextStackError::new(format!(
                    "shared_kv_layer_type_mismatch:layer={layer_idx}:{layer_type}!={binding_type}"
                )));
            }
            let action = KvAction::parse(action_raw, layer_idx)?;
            if action != KvAction::Reuse && producer_layer != layer_idx {
                return Err(Gemma4TextStackError::new(format!(
                    "projected_kv_producer_must_be_self:layer={layer_idx}:producer={producer_layer}"
                )));
            }
            if shared_by_layer
                .insert(
                    layer_idx,
                    LayerExecutionPlan {
                        layer_idx,
                        layer_type: layer_type.to_string(),
                        action,
                        producer_layer,
                    },
                )
                .is_some()
            {
                return Err(Gemma4TextStackError::new(format!(
                    "duplicate_shared_kv_layer:{layer_idx}"
                )));
            }
        }
        if shared_by_layer.len() != total_layer_count {
            return Err(Gemma4TextStackError::new(format!(
                "shared_kv_plan_layer_count_mismatch:{}!={total_layer_count}",
                shared_by_layer.len()
            )));
        }

        let mut previous = None;
        let mut selected = BTreeSet::new();
        let mut plans = Vec::with_capacity(layer_sequence.len());
        for &layer_idx in layer_sequence {
            if layer_idx >= total_layer_count {
                return Err(Gemma4TextStackError::new(format!(
                    "layer_sequence_out_of_range:{layer_idx}>={total_layer_count}"
                )));
            }
            if previous.is_some_and(|prior| layer_idx <= prior) {
                return Err(Gemma4TextStackError::new(format!(
                    "layer_sequence_not_strictly_increasing:{layer_idx}"
                )));
            }
            let plan = shared_by_layer.get(&layer_idx).cloned().ok_or_else(|| {
                Gemma4TextStackError::new(format!("shared_kv_plan_missing_layer:{layer_idx}"))
            })?;
            if plan.action == KvAction::Reuse {
                if plan.producer_layer >= layer_idx {
                    return Err(Gemma4TextStackError::new(format!(
                        "shared_kv_producer_not_prior:layer={layer_idx}:producer={}",
                        plan.producer_layer
                    )));
                }
                if !selected.contains(&plan.producer_layer) {
                    return Err(Gemma4TextStackError::new(format!(
                        "shared_kv_producer_not_selected:layer={layer_idx}:producer={}",
                        plan.producer_layer
                    )));
                }
                let producer_plan = shared_by_layer.get(&plan.producer_layer).ok_or_else(|| {
                    Gemma4TextStackError::new(format!(
                        "shared_kv_producer_plan_missing:{}",
                        plan.producer_layer
                    ))
                })?;
                if !producer_plan.action.stores() || producer_plan.layer_type != plan.layer_type {
                    return Err(Gemma4TextStackError::new(format!(
                        "shared_kv_producer_contract_mismatch:layer={layer_idx}:producer={}",
                        plan.producer_layer
                    )));
                }
            }
            selected.insert(layer_idx);
            previous = Some(layer_idx);
            plans.push(plan);
        }

        let config_path = pack_dir.as_ref().join("model_config.json");
        let (max_positions, window) = if config_path.exists() {
            let config = read_bounded_json(&config_path, "model_config")?;
            let size = |field: &str| {
                config["text_config"][field]
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| {
                        Gemma4TextStackError::new(format!("invalid_text_config:{field}"))
                    })
            };
            (
                Some(size("max_position_embeddings")?),
                Some(size("sliding_window")?),
            )
        } else {
            // Standalone layer fixtures and legacy tensor-only source packs.
            (None, None)
        };
        let mut layers = Vec::with_capacity(layer_sequence.len());
        for &layer_idx in layer_sequence {
            layers.push(
                Gemma4CpuDecoderLayer::open_from_bindings(bindings, pack_dir.as_ref(), layer_idx)
                    .map_err(|error| {
                    Gemma4TextStackError::new(format!(
                        "decoder_layer_open_failed:layer={layer_idx}:{error}"
                    ))
                })?,
            );
        }
        if let Some(rows) = window {
            for layer in &mut layers {
                if layer.sliding_window.is_some() {
                    layer.sliding_window = Some(rows);
                }
            }
        }
        Ok(Self {
            max_positions,
            layers,
            plans,
            layer_sequence: layer_sequence.to_vec(),
            total_layer_count,
        })
    }

    pub fn layer_sequence(&self) -> &[usize] {
        &self.layer_sequence
    }

    pub fn retained_source_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(Gemma4CpuDecoderLayer::retained_source_bytes)
            .sum()
    }

    pub fn forward(
        &self,
        hidden_in: &[f32],
        per_layer_inputs_flat: &[f32],
        seq_len: usize,
        layer_count: usize,
        layer_width: usize,
        rms_eps: f32,
    ) -> Result<Gemma4TextStackForwardReceipt, Gemma4TextStackError> {
        self.forward_with_cache(
            hidden_in,
            per_layer_inputs_flat,
            seq_len,
            layer_count,
            layer_width,
            rms_eps,
        )
        .map(|result| result.receipt)
    }

    pub fn forward_with_cache(
        &self,
        hidden_in: &[f32],
        per_layer_inputs_flat: &[f32],
        seq_len: usize,
        layer_count: usize,
        layer_width: usize,
        rms_eps: f32,
    ) -> Result<Gemma4TextStackForward, Gemma4TextStackError> {
        let started = Instant::now();
        if layer_count != self.total_layer_count {
            return Err(Gemma4TextStackError::new(format!(
                "text_stack_layer_count_mismatch:{layer_count}!={}",
                self.total_layer_count
            )));
        }
        if self.max_positions.is_some_and(|max| seq_len > max) {
            return Err(Gemma4TextStackError::new("prompt_exceeds_model_context"));
        }
        let mut hidden = hidden_in.to_vec();
        let initial_hidden = summary(&hidden, 8);
        let mut layer_kv_cache: Gemma4LayerKvCache = HashMap::new();
        let mut shared_kv_cache: Gemma4LayerKvCache = HashMap::new();
        let mut stores = Vec::new();
        let mut reuse_events = Vec::new();
        let mut stages = Vec::with_capacity(self.layers.len());
        let mut layer_types = Vec::with_capacity(self.layers.len());
        let mut hidden_size = 0usize;
        let mut last_layer = json!(null);

        for (layer, plan) in self.layers.iter().zip(&self.plans) {
            let result = if plan.action == KvAction::Reuse {
                let (key, value) = shared_kv_cache.get(&plan.producer_layer).ok_or_else(|| {
                    Gemma4TextStackError::new(format!(
                        "shared_kv_cache_missing:layer={}:producer={}",
                        plan.layer_idx, plan.producer_layer
                    ))
                })?;
                layer.forward_with_kv(
                    &hidden,
                    per_layer_inputs_flat,
                    seq_len,
                    layer_count,
                    layer_width,
                    rms_eps,
                    Gemma4DecoderLayerKvInput::Shared {
                        producer_layer: plan.producer_layer,
                        key,
                        value,
                    },
                )
            } else {
                layer.forward_with_kv(
                    &hidden,
                    per_layer_inputs_flat,
                    seq_len,
                    layer_count,
                    layer_width,
                    rms_eps,
                    Gemma4DecoderLayerKvInput::Projected,
                )
            }
            .map_err(|error| {
                Gemma4TextStackError::new(format!(
                    "decoder_layer_forward_failed:layer={}:{}",
                    plan.layer_idx, error
                ))
            })?;
            let Gemma4DecoderLayerForward {
                receipt,
                key,
                value,
            } = result;
            if plan.action != KvAction::Reuse {
                if plan.action.stores() {
                    shared_kv_cache.insert(plan.layer_idx, (key.clone(), value.clone()));
                    stores.push(plan.layer_idx);
                }
                layer_kv_cache.insert(plan.layer_idx, (key, value));
            }
            if plan.action == KvAction::Reuse {
                reuse_events.push(json!({
                    "layer_idx": plan.layer_idx,
                    "layer_type": plan.layer_type,
                    "action": plan.action.as_str(),
                    "producer_layer_idx": plan.producer_layer,
                }));
            }
            hidden_size = receipt.hidden_size;
            layer_types.push(receipt.layer_type.clone());
            last_layer = json!({
                "layer_type": receipt.layer_type,
                "head_dim": receipt.head_dim,
                "num_attention_heads": receipt.num_attention_heads,
                "num_key_value_heads": receipt.num_key_value_heads,
                "num_key_value_groups": receipt.num_key_value_groups,
                "mlp_width": receipt.mlp_width,
                "layer_scalar": receipt.layer_scalar,
                "rope": receipt.semantic_contract.get("rope").cloned().unwrap_or(Value::Null),
            });
            stages.push(json!({
                "layer_idx": plan.layer_idx,
                "layer_type": last_layer.get("layer_type").cloned().unwrap_or(Value::Null),
                "kv_action": plan.action.as_str(),
                "shared_kv_producer_layer": receipt.shared_kv_producer_layer,
                "elapsed_ms": receipt.elapsed_ms,
                "stage_summaries": receipt.stage_summaries,
            }));
            hidden = receipt.output_flat;
        }
        // Shared consumers needed the whole prompt. Retain only the live local
        // window now, before the first decode; global layers keep every row.
        for (layer, plan) in self.layers.iter().zip(&self.plans) {
            if let Some(window) = layer.sliding_window.filter(|&w| w < seq_len) {
                for cache in [&mut layer_kv_cache, &mut shared_kv_cache] {
                    if let Some((key, value)) = cache.get_mut(&plan.layer_idx) {
                        for rows in [key, value] {
                            *rows = rows.split_off((seq_len - window) * (rows.len() / seq_len));
                        }
                    }
                }
            }
        }
        if hidden_size == 0 || hidden.len() != seq_len.saturating_mul(hidden_size) {
            return Err(Gemma4TextStackError::new(format!(
                "text_stack_output_shape_invalid:{}!={}x{hidden_size}",
                hidden.len(),
                seq_len
            )));
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Gemma4TextStackError::new(
                "text_stack_output_contains_non_finite_value",
            ));
        }
        let full_stack = self.layer_sequence.len() == self.total_layer_count
            && self
                .layer_sequence
                .iter()
                .copied()
                .eq(0..self.total_layer_count);
        let receipt = Gemma4TextStackForwardReceipt {
            schema_version: "lokai.gemma4.model-owned-cpu-text-stack.v1",
            ok: true,
            status: "passed_fail_closed",
            execution_owner: "lokai_model_gemma4",
            layer_sequence: self.layer_sequence.clone(),
            full_stack,
            seq_len,
            hidden_size,
            layer_count,
            layer_width,
            output_shape: [seq_len, hidden_size],
            output_flat: hidden.clone(),
            last_layer,
            shared_kv_store_layers: stores,
            shared_kv_reuse_events: reuse_events,
            stage_summaries: json!({
                "input_hidden": initial_hidden,
                "final_hidden": summary(&hidden, 8),
                "layers": stages,
            }),
            semantic_contract: json!({
                "storage_dtype": "BF16",
                "compute_dtype": "f32",
                "rmsnorm_plus_one": false,
                "activation": "native_tanh_gelu",
                "attention_scaling": 1.0,
                "attention_softcap": null,
                "v_norm_with_scale": false,
                "kv_cache_policy": "real_window_shared_layers_store_and_reuse",
                "layer_types": layer_types,
            }),
            retained_layer_count: self.layers.len(),
            retained_tensor_count: self.layers.len() * 17,
            retained_source_bytes: self.retained_source_bytes(),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
        };
        Ok(Gemma4TextStackForward {
            receipt,
            layer_kv_cache,
            shared_kv_cache,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached_step(
        &self,
        hidden_in: &[f32],
        per_layer_inputs_flat: &[f32],
        layer_count: usize,
        layer_width: usize,
        abs_pos: usize,
        rms_eps: f32,
        layer_kv_cache: &mut Gemma4LayerKvCache,
        shared_kv_cache: &mut Gemma4LayerKvCache,
    ) -> Result<Gemma4TextStackCachedStepReceipt, Gemma4TextStackError> {
        let started = Instant::now();
        if self.max_positions.is_some_and(|max| abs_pos >= max) {
            return Err(Gemma4TextStackError::new("decode_exceeds_model_context"));
        }
        if layer_count != self.total_layer_count {
            return Err(Gemma4TextStackError::new(format!(
                "cached_step_layer_count_mismatch:{layer_count}!={}",
                self.total_layer_count
            )));
        }
        let mut hidden = hidden_in.to_vec();
        let initial_hidden = summary(&hidden, 8);
        let mut stores = Vec::new();
        let mut reuse_events = Vec::new();
        let mut stages = Vec::with_capacity(self.layers.len());
        let mut hidden_size = 0usize;

        for (layer, plan) in self.layers.iter().zip(&self.plans) {
            let result = if plan.action == KvAction::Reuse {
                let (key, value) = shared_kv_cache.get(&plan.producer_layer).ok_or_else(|| {
                    Gemma4TextStackError::new(format!(
                        "cached_step_shared_kv_missing:layer={}:producer={}",
                        plan.layer_idx, plan.producer_layer
                    ))
                })?;
                layer.forward_cached_step(
                    &hidden,
                    per_layer_inputs_flat,
                    layer_count,
                    layer_width,
                    abs_pos,
                    rms_eps,
                    Gemma4DecoderLayerCachedKvInput::Shared {
                        producer_layer: plan.producer_layer,
                        key,
                        value,
                    },
                )
            } else {
                let (prior_key, prior_value): (&[f32], &[f32]) =
                    if let Some((key, value)) = layer_kv_cache.get(&plan.layer_idx) {
                        (key, value)
                    } else if abs_pos == 0 {
                        (&[], &[])
                    } else {
                        return Err(Gemma4TextStackError::new(format!(
                            "cached_step_layer_kv_missing:layer={}:position={abs_pos}",
                            plan.layer_idx
                        )));
                    };
                layer.forward_cached_step(
                    &hidden,
                    per_layer_inputs_flat,
                    layer_count,
                    layer_width,
                    abs_pos,
                    rms_eps,
                    Gemma4DecoderLayerCachedKvInput::Projected {
                        prior_key,
                        prior_value,
                    },
                )
            }
            .map_err(|error| {
                Gemma4TextStackError::new(format!(
                    "decoder_layer_cached_step_failed:layer={}:{}",
                    plan.layer_idx, error
                ))
            })?;
            let Gemma4DecoderLayerCachedStep {
                receipt,
                key,
                value,
            } = result;
            if plan.action != KvAction::Reuse {
                if plan.action.stores() {
                    shared_kv_cache.insert(plan.layer_idx, (key.clone(), value.clone()));
                    stores.push(plan.layer_idx);
                }
                layer_kv_cache.insert(plan.layer_idx, (key, value));
            }
            if plan.action == KvAction::Reuse {
                reuse_events.push(json!({
                    "layer_idx": plan.layer_idx,
                    "layer_type": plan.layer_type,
                    "action": plan.action.as_str(),
                    "producer_layer_idx": plan.producer_layer,
                    "decode_position": abs_pos,
                }));
            }
            hidden_size = receipt.hidden_size;
            stages.push(json!({
                "layer_idx": plan.layer_idx,
                "layer_type": receipt.layer_type,
                "kv_action": plan.action.as_str(),
                "shared_kv_producer_layer": receipt.shared_kv_producer_layer,
                "decode_position": receipt.decode_position,
                "cache_seq_len": receipt.cache_seq_len,
                "elapsed_ms": receipt.elapsed_ms,
                "stage_summaries": receipt.stage_summaries,
            }));
            hidden = receipt.output_flat;
        }
        if hidden_size == 0 || hidden.len() != hidden_size {
            return Err(Gemma4TextStackError::new(format!(
                "cached_step_output_shape_invalid:{}!={hidden_size}",
                hidden.len()
            )));
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Gemma4TextStackError::new(
                "cached_step_output_contains_non_finite_value",
            ));
        }
        Ok(Gemma4TextStackCachedStepReceipt {
            schema_version: "lokai.gemma4.model-owned-cpu-text-stack-cached-step.v1",
            ok: true,
            status: "passed_fail_closed",
            execution_owner: "lokai_model_gemma4",
            layer_sequence: self.layer_sequence.clone(),
            decode_position: abs_pos,
            cache_seq_len: abs_pos + 1,
            hidden_size,
            output_flat: hidden.clone(),
            shared_kv_store_layers: stores,
            shared_kv_reuse_events: reuse_events,
            layer_kv_cache_entries: layer_kv_cache.len(),
            shared_kv_cache_entries: shared_kv_cache.len(),
            stage_summaries: json!({
                "input_hidden": initial_hidden,
                "final_hidden": summary(&hidden, 8),
                "layers": stages,
            }),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
        })
    }
}

fn read_bounded_json(path: &Path, label: &str) -> Result<Value, Gemma4TextStackError> {
    let metadata = fs::metadata(path)
        .map_err(|error| Gemma4TextStackError::new(format!("{label}_metadata_failed:{error}")))?;
    if metadata.len() == 0 || metadata.len() > MAX_STACK_JSON_BYTES {
        return Err(Gemma4TextStackError::new(format!(
            "{label}_size_invalid:{}",
            metadata.len()
        )));
    }
    let raw = fs::read(path)
        .map_err(|error| Gemma4TextStackError::new(format!("{label}_read_failed:{error}")))?;
    serde_json::from_slice(&raw)
        .map_err(|error| Gemma4TextStackError::new(format!("{label}_json_failed:{error}")))
}

fn json_usize(value: Option<&Value>, label: &str) -> Result<usize, Gemma4TextStackError> {
    let value = value
        .and_then(Value::as_u64)
        .ok_or_else(|| Gemma4TextStackError::new(format!("{label}:missing_u64")))?;
    usize::try_from(value).map_err(|_| Gemma4TextStackError::new(format!("{label}:usize_overflow")))
}

fn summary(values: &[f32], limit: usize) -> Vec<f32> {
    values.iter().copied().take(limit).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    const BF16_MLF_DTYPE: u8 = 1;

    fn write_tensor(root: &Path, name: &str, shape: &[usize], values: &[f32]) -> Value {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        let payload = values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<_>>();
        let mut file = File::create(root.join(format!("{name}_s000000.mlf"))).unwrap();
        file.write_all(b"MLF1").unwrap();
        file.write_all(&1u16.to_le_bytes()).unwrap();
        file.write_all(&[BF16_MLF_DTYPE, 0]).unwrap();
        file.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
        file.write_all(&0u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        file.write_all(&(payload.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&(shape.len() as u16).to_le_bytes()).unwrap();
        for dimension in shape {
            file.write_all(&(*dimension as u64).to_le_bytes()).unwrap();
        }
        file.write_all(name.as_bytes()).unwrap();
        file.write_all(&payload).unwrap();
        json!({
            "name": name,
            "shape": shape,
            "source_dtype": "BF16",
            "mlf_dtype": "bf16",
            "element_size_bytes": 2,
        })
    }

    fn layer_bindings(root: &Path, layer_idx: usize) -> Value {
        let specs = [
            ("input_layernorm", vec![2], vec![1.0, 1.0]),
            ("attn_q", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("attn_k", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("attn_v", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("attn_o", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("attn_q_norm", vec![2], vec![1.0, 1.0]),
            ("attn_k_norm", vec![2], vec![1.0, 1.0]),
            ("post_attention_layernorm", vec![2], vec![1.0, 1.0]),
            ("pre_feedforward_layernorm", vec![2], vec![1.0, 1.0]),
            ("mlp_gate", vec![2, 2], vec![0.5, 0.0, 0.0, 0.5]),
            ("mlp_up", vec![2, 2], vec![0.5, 0.0, 0.0, 0.5]),
            ("mlp_down", vec![2, 2], vec![0.5, 0.0, 0.0, 0.5]),
            ("post_feedforward_layernorm", vec![2], vec![1.0, 1.0]),
            ("per_layer_input_gate", vec![1, 2], vec![0.25, 0.25]),
            ("per_layer_projection", vec![2, 1], vec![0.25, 0.25]),
            ("post_per_layer_input_norm", vec![2], vec![1.0, 1.0]),
            ("layer_scalar", vec![1], vec![1.0]),
        ];
        let bindings = specs
            .iter()
            .map(|(role, shape, values)| {
                let name = format!("model.language_model.layers.{layer_idx}.{role}.weight");
                json!({
                    "role": role,
                    "tensor": write_tensor(root, &name, shape, values),
                })
            })
            .collect::<Vec<_>>();
        json!({
            "layer": layer_idx,
            "layer_type": "sliding_attention",
            "attention_head_dim": 2,
            "bindings": bindings,
        })
    }

    fn fixture() -> (PathBuf, Value, Value) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_gemma4_text_stack_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        let final_norm = write_tensor(&root, "model.language_model.norm.weight", &[2], &[1.0, 1.0]);
        let output_head = write_tensor(
            &root,
            "model.language_model.embed_tokens.weight",
            &[4, 2],
            &[1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
        );
        let per_layer_embedding = write_tensor(
            &root,
            "model.language_model.embed_tokens_per_layer.weight",
            &[4, 2],
            &[0.5, 0.25, 0.25, 0.5, -0.5, -0.25, -0.25, -0.5],
        );
        let per_layer_projection = write_tensor(
            &root,
            "model.language_model.per_layer_model_projection.weight",
            &[2, 2],
            &[1.0, 0.0, 0.0, 1.0],
        );
        let per_layer_projection_norm = write_tensor(
            &root,
            "model.language_model.per_layer_projection_norm.weight",
            &[1],
            &[1.0],
        );
        let bindings = json!({
            "binding_loader_ok": true,
            "layers_bound": 2,
            "root_bindings": [
                {"role": "final_rms_norm", "tensor": final_norm},
                {"role": "token_embedding_and_tied_output", "tensor": output_head},
                {"role": "per_layer_input_embedding", "tensor": per_layer_embedding},
                {"role": "per_layer_model_projection", "tensor": per_layer_projection},
                {"role": "per_layer_projection_norm", "tensor": per_layer_projection_norm},
            ],
            "layer_bindings": [layer_bindings(&root, 0), layer_bindings(&root, 1)],
        });
        let bridge = json!({
            "bridge_valid": true,
            "shared_kv_plan": {"layers": [
                {
                    "layer": 0,
                    "layer_type": "sliding_attention",
                    "kv_action": "project_and_store_shared_kv",
                    "producer_layer": 0,
                },
                {
                    "layer": 1,
                    "layer_type": "sliding_attention",
                    "kv_action": "reuse_shared_kv",
                    "producer_layer": 0,
                }
            ]}
        });
        (root, bindings, bridge)
    }

    #[test]
    fn stack_reuses_real_producer_kv_and_is_exact() {
        let (root, bindings, bridge) = fixture();
        let stack =
            Gemma4CpuTextStack::open_from_values(&bindings, &bridge, &root, &[0, 1]).unwrap();
        let first = stack
            .forward(&[0.25, -0.5], &[0.75, 0.5], 1, 2, 1, 1e-6)
            .unwrap();
        let second = stack
            .forward(&[0.25, -0.5], &[0.75, 0.5], 1, 2, 1, 1e-6)
            .unwrap();
        assert_eq!(first.output_flat, second.output_flat);
        assert_eq!(first.shared_kv_store_layers, vec![0]);
        assert_eq!(first.shared_kv_reuse_events.len(), 1);
        assert_eq!(first.shared_kv_reuse_events[0]["producer_layer_idx"], 0);
        assert!(first.full_stack);
        assert_eq!(first.retained_tensor_count, 34);
        assert!(!first.execution_ready);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn local_cache_rotates_without_changing_absolute_position_or_shared_outputs() {
        let (root, bindings, bridge) = fixture();
        fs::write(
            root.join("model_config.json"),
            br#"{"text_config":{"max_position_embeddings":131072,"sliding_window":2}}"#,
        )
        .unwrap();
        let stack =
            Gemma4CpuTextStack::open_from_values(&bindings, &bridge, &root, &[0, 1]).unwrap();
        let inputs = [0.25, -0.5, 0.125, 0.75, 0.75, 0.125, 0.35, 0.5, 0.65, -0.75];
        let extra = [0.75; 10];
        let mut state = stack
            .forward_with_cache(&inputs[..6], &extra[..6], 3, 2, 1, 1e-6)
            .unwrap();
        assert_eq!(state.layer_kv_cache[&0].0.len(), 4);
        for pos in 3..5 {
            let offset = 2 * pos;
            let cached = stack
                .forward_cached_step(
                    &inputs[offset..offset + 2],
                    &extra[..2],
                    2,
                    1,
                    pos,
                    1e-6,
                    &mut state.layer_kv_cache,
                    &mut state.shared_kv_cache,
                )
                .unwrap();
            let full = stack
                .forward_with_cache(
                    &inputs[..offset + 2],
                    &extra[..offset + 2],
                    pos + 1,
                    2,
                    1,
                    1e-6,
                )
                .unwrap();
            assert_eq!(cached.output_flat, full.receipt.output_flat[offset..]);
            assert_eq!(state.layer_kv_cache[&0].0.len(), 4);
            assert_eq!(state.layer_kv_cache, full.layer_kv_cache);
            assert_eq!(state.shared_kv_cache, full.shared_kv_cache);
            assert_eq!(cached.decode_position, pos);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn stack_cached_step_matches_full_recompute_with_shared_kv() {
        let (root, bindings, bridge) = fixture();
        let stack =
            Gemma4CpuTextStack::open_from_values(&bindings, &bridge, &root, &[0, 1]).unwrap();
        let mut prefill = stack
            .forward_with_cache(&[0.25, -0.5], &[0.75, 0.5], 1, 2, 1, 1e-6)
            .unwrap();
        let cached = stack
            .forward_cached_step(
                &[0.125, 0.75],
                &[0.25, -0.25],
                2,
                1,
                1,
                1e-6,
                &mut prefill.layer_kv_cache,
                &mut prefill.shared_kv_cache,
            )
            .unwrap();
        let full = stack
            .forward_with_cache(
                &[0.25, -0.5, 0.125, 0.75],
                &[0.75, 0.5, 0.25, -0.25],
                2,
                2,
                1,
                1e-6,
            )
            .unwrap();
        assert_eq!(cached.output_flat, full.receipt.output_flat[2..]);
        assert_eq!(prefill.layer_kv_cache, full.layer_kv_cache);
        assert_eq!(prefill.shared_kv_cache, full.shared_kv_cache);
        assert_eq!(cached.shared_kv_store_layers, vec![0]);
        assert_eq!(cached.shared_kv_reuse_events.len(), 1);
        assert_eq!(cached.layer_kv_cache_entries, 1);
        assert_eq!(cached.shared_kv_cache_entries, 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn stack_rejects_reuse_without_selected_producer() {
        let (root, bindings, bridge) = fixture();
        let error = Gemma4CpuTextStack::open_from_values(&bindings, &bridge, &root, &[1])
            .err()
            .expect("reuse without producer must fail");
        assert_eq!(
            error.to_string(),
            "shared_kv_producer_not_selected:layer=1:producer=0"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn prepared_text_session_composes_stack_norm_and_output_head() {
        let (root, bindings, bridge) = fixture();
        let bindings_path = root.join("bindings.json");
        let bridge_path = root.join("bridge.json");
        fs::write(
            &bindings_path,
            serde_json::to_vec_pretty(&bindings).unwrap(),
        )
        .unwrap();
        fs::write(&bridge_path, serde_json::to_vec_pretty(&bridge).unwrap()).unwrap();
        let session =
            crate::Gemma4CpuPreparedTextSession::open(&bindings_path, &bridge_path, &root, &[0, 1])
                .unwrap();
        let first = session
            .forward_topk(&[0.25, -0.5], &[0.75, 0.5], 1, 2, 1, 1e-6, 2, 2, 30.0)
            .unwrap();
        let second = session
            .forward_topk(&[0.25, -0.5], &[0.75, 0.5], 1, 2, 1, 1e-6, 2, 2, 30.0)
            .unwrap();
        assert_eq!(first.ids, second.ids);
        assert_eq!(first.values, second.values);
        assert_eq!(first.shared_kv_store_layers, vec![0]);
        assert_eq!(first.shared_kv_reuse_events.len(), 1);
        assert_eq!(first.execution_owner, "lokai_model_gemma4");
        assert!(!first.execution_ready);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn token_text_session_prepares_ids_and_reuses_complete_path() {
        let (root, bindings, bridge) = fixture();
        let bindings_path = root.join("bindings.json");
        let bridge_path = root.join("bridge.json");
        fs::write(
            &bindings_path,
            serde_json::to_vec_pretty(&bindings).unwrap(),
        )
        .unwrap();
        fs::write(&bridge_path, serde_json::to_vec_pretty(&bridge).unwrap()).unwrap();
        let session =
            crate::Gemma4CpuTokenTextSession::open(&bindings_path, &bridge_path, &root, &[0, 1])
                .unwrap();
        let inputs = session.prepare_token_ids(&[0], 1e-6).unwrap();
        assert_eq!(inputs.seq_len, 1);
        assert_eq!(inputs.hidden_size, 2);
        assert_eq!(inputs.layer_count, 2);
        assert_eq!(inputs.layer_width, 1);
        assert_eq!(inputs.inputs_flat.len(), 2);
        assert_eq!(inputs.per_layer_inputs_flat.len(), 2);
        let first = session
            .forward_token_ids_topk(&[0], 1e-6, 2, 2, 30.0)
            .unwrap();
        let second = session
            .forward_token_ids_topk(&[0], 1e-6, 2, 2, 30.0)
            .unwrap();
        assert_eq!(first.prepared.ids, second.prepared.ids);
        assert_eq!(first.prepared.values, second.prepared.values);
        assert_eq!(first.execution_owner, "lokai_model_gemma4");
        assert!(!first.execution_ready);
        let decode_first = session
            .generate_greedy(&[0], 2, 2, 2, 1e-6, 30.0, &[])
            .unwrap();
        let decode_second = session
            .generate_greedy(&[0], 2, 2, 2, 1e-6, 30.0, &[])
            .unwrap();
        assert_eq!(decode_first.generated_ids, decode_second.generated_ids);
        let first_topk = decode_first
            .decode_steps
            .iter()
            .map(|step| step["topk_ids"].clone())
            .collect::<Vec<_>>();
        let second_topk = decode_second
            .decode_steps
            .iter()
            .map(|step| step["topk_ids"].clone())
            .collect::<Vec<_>>();
        assert_eq!(first_topk, second_topk);
        assert_eq!(decode_first.generated_steps, 2);
        assert_eq!(decode_first.layer_kv_cache_entries, 1);
        assert_eq!(decode_first.shared_kv_cache_entries, 1);
        assert_eq!(decode_first.stopped_by, "requested_steps");
        let first_generated_id = decode_first.generated_ids[0];
        let unsorted_stop_ids = vec![
            first_generated_id + 2,
            first_generated_id,
            first_generated_id + 1,
        ];
        let stopped = session
            .generate_greedy(&[0], 2, 2, 2, 1e-6, 30.0, &unsorted_stop_ids)
            .unwrap();
        assert_eq!(stopped.generated_steps, 1);
        assert_eq!(stopped.stopped_token_id, Some(first_generated_id));
        assert_eq!(stopped.stopped_by, "stop_token");
        drop(session);
        fs::remove_dir_all(root).unwrap();
    }
}
