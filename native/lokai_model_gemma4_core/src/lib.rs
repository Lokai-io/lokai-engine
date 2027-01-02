//! Backend-free architecture and source contracts for Gemma 4.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const BRIDGE_PLAN_SCHEMA_V1: &str = "lokai.gemma4_native_runtime_bridge_plan.v1";
pub const TEXT_RUNTIME_CLASS_V1: &str = "native_lokai_mlf_gemma4_text_v1";
pub const TEXT_PREFLIGHT_SCHEMA_V1: &str = "lokai.gemma4_native_text_runtime_preflight.v1";
pub const TEXT_BINDINGS_SCHEMA_V1: &str = "lokai.gemma4_native_text_tensor_bindings.v1";

pub const FAKE_GGUF_ROOT_NAMES: [&str; 2] = ["token_embd.weight", "output_norm.weight"];

pub const VISION_PROJECTION_NAME: &str = "model.embed_vision.embedding_projection.weight";
pub const AUDIO_PROJECTION_NAME: &str = "model.embed_audio.embedding_projection.weight";

pub const REQUIRED_VISION_ROOT_NAMES: [&str; 2] = [
    "model.vision_tower.patch_embedder.input_proj.weight",
    "model.vision_tower.patch_embedder.position_embedding_table",
];

pub const REQUIRED_AUDIO_ROOT_NAMES: [&str; 7] = [
    "model.audio_tower.output_proj.bias",
    "model.audio_tower.output_proj.weight",
    "model.audio_tower.subsample_conv_projection.input_proj_linear.weight",
    "model.audio_tower.subsample_conv_projection.layer0.conv.weight",
    "model.audio_tower.subsample_conv_projection.layer0.norm.weight",
    "model.audio_tower.subsample_conv_projection.layer1.conv.weight",
    "model.audio_tower.subsample_conv_projection.layer1.norm.weight",
];

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Gemma4AttentionKind {
    SlidingAttention,
    FullAttention,
}

impl Gemma4AttentionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SlidingAttention => "sliding_attention",
            Self::FullAttention => "full_attention",
        }
    }
}

impl TryFrom<&str> for Gemma4AttentionKind {
    type Error = Gemma4ContractError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        match value {
            "sliding_attention" => Ok(Self::SlidingAttention),
            "full_attention" => Ok(Self::FullAttention),
            other => Err(Gemma4ContractError::new(format!(
                "unsupported_attention_kind:{other}"
            ))),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Gemma4RoleBinding {
    pub role: String,
    pub name: String,
    pub shape: Vec<u64>,
    pub source_dtype: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Gemma4LayerPlan {
    pub layer: u32,
    pub attention_kind: Gemma4AttentionKind,
    pub attention_head_dim: u64,
    pub mlp_width: u64,
    pub is_double_wide_mlp: bool,
    pub roles: Vec<Gemma4RoleBinding>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Gemma4SourceContract {
    pub schema_version: String,
    pub model_id: String,
    pub native_runtime_class: String,
    pub executor_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
    pub root_roles: Vec<Gemma4RoleBinding>,
    pub layers: Vec<Gemma4LayerPlan>,
    pub tensor_count: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Gemma4ModalityProjection {
    pub name: String,
    pub shape: Vec<u64>,
    pub source_dtype: String,
    pub payload_bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Gemma4ModalitySourceInventory {
    pub tensor_count: usize,
    pub language_model_tensor_count: usize,
    pub vision_tower_tensor_count: usize,
    pub audio_tower_tensor_count: usize,
    pub vision_layer_count: usize,
    pub audio_layer_count: usize,
    pub vision_projection: Gemma4ModalityProjection,
    pub audio_projection: Gemma4ModalityProjection,
}

impl Gemma4ModalitySourceInventory {
    pub fn from_tensor_map(tensor_map: &Value) -> Result<Self, Gemma4ContractError> {
        let entries = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4ContractError::new("tensor_map_missing_tensors"))?;
        let mut by_name = BTreeMap::new();
        for entry in entries {
            let name = required_str(entry, &["name"])?;
            if by_name.insert(name, entry).is_some() {
                return Err(Gemma4ContractError::new(format!(
                    "duplicate_tensor_name:{name}"
                )));
            }
        }

        for name in REQUIRED_VISION_ROOT_NAMES
            .iter()
            .chain(REQUIRED_AUDIO_ROOT_NAMES.iter())
        {
            if !by_name.contains_key(name) {
                return Err(Gemma4ContractError::new(format!(
                    "required_modality_tensor_missing:{name}"
                )));
            }
        }

        let vision_projection = parse_modality_projection(&by_name, VISION_PROJECTION_NAME)?;
        let audio_projection = parse_modality_projection(&by_name, AUDIO_PROJECTION_NAME)?;
        let vision_layers = collect_contiguous_layer_indices(
            by_name.keys().copied(),
            "model.vision_tower.encoder.layers.",
            "vision",
        )?;
        let audio_layers = collect_contiguous_layer_indices(
            by_name.keys().copied(),
            "model.audio_tower.layers.",
            "audio",
        )?;

        let mut language_model_tensor_count = 0;
        let mut vision_tower_tensor_count = 0;
        let mut audio_tower_tensor_count = 0;
        let mut projection_count = 0;
        for name in by_name.keys() {
            if name.starts_with("model.language_model.") {
                language_model_tensor_count += 1;
            } else if name.starts_with("model.vision_tower.") {
                vision_tower_tensor_count += 1;
            } else if name.starts_with("model.audio_tower.") {
                audio_tower_tensor_count += 1;
            } else if *name == VISION_PROJECTION_NAME || *name == AUDIO_PROJECTION_NAME {
                projection_count += 1;
            } else {
                return Err(Gemma4ContractError::new(format!(
                    "unclassified_tensor_namespace:{name}"
                )));
            }
        }
        if language_model_tensor_count == 0
            || vision_tower_tensor_count == 0
            || audio_tower_tensor_count == 0
            || projection_count != 2
        {
            return Err(Gemma4ContractError::new(
                "incomplete_multimodal_namespace_partition",
            ));
        }

        Ok(Self {
            tensor_count: entries.len(),
            language_model_tensor_count,
            vision_tower_tensor_count,
            audio_tower_tensor_count,
            vision_layer_count: vision_layers.len(),
            audio_layer_count: audio_layers.len(),
            vision_projection,
            audio_projection,
        })
    }
}

impl Gemma4SourceContract {
    pub fn from_json_values(
        bridge_plan: &Value,
        tensor_map: &Value,
    ) -> Result<Self, Gemma4ContractError> {
        validate_namespace_policy(bridge_plan, tensor_map)?;

        let schema_version = required_str(bridge_plan, &["schema_version"])?;
        if schema_version != BRIDGE_PLAN_SCHEMA_V1 {
            return Err(Gemma4ContractError::new(format!(
                "bridge_schema_mismatch:{schema_version}"
            )));
        }
        if !required_bool(bridge_plan, &["bridge_valid"])? {
            return Err(Gemma4ContractError::new("bridge_not_valid"));
        }

        let native_runtime_class = required_str(bridge_plan, &["native_runtime_class", "name"])?;
        if native_runtime_class != TEXT_RUNTIME_CLASS_V1 {
            return Err(Gemma4ContractError::new(format!(
                "runtime_class_mismatch:{native_runtime_class}"
            )));
        }

        let tensor_entries = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4ContractError::new("tensor_map_missing_tensors"))?;
        let tensor_names: BTreeSet<&str> = tensor_entries
            .iter()
            .filter_map(|entry| entry.get("name").and_then(Value::as_str))
            .collect();

        let root_specs = bridge_plan
            .get("native_root_roles")
            .and_then(Value::as_object)
            .ok_or_else(|| Gemma4ContractError::new("native_root_roles_missing_object"))?;
        if root_specs.is_empty() {
            return Err(Gemma4ContractError::new("native_root_roles_empty"));
        }
        let root_roles = parse_roles(root_specs, &tensor_names, "root")?;

        let layer_specs = bridge_plan
            .get("native_layer_roles")
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4ContractError::new("native_layer_roles_missing_array"))?;
        if layer_specs.is_empty() {
            return Err(Gemma4ContractError::new("native_layer_roles_empty"));
        }

        let mut seen_layers = BTreeSet::new();
        let mut layers = Vec::with_capacity(layer_specs.len());
        for layer_spec in layer_specs {
            let layer_u64 = layer_spec
                .get("layer")
                .and_then(Value::as_u64)
                .ok_or_else(|| Gemma4ContractError::new("layer_missing_index"))?;
            let layer = u32::try_from(layer_u64)
                .map_err(|_| Gemma4ContractError::new("layer_index_overflow"))?;
            if !seen_layers.insert(layer) {
                return Err(Gemma4ContractError::new(format!("duplicate_layer:{layer}")));
            }
            let attention_kind =
                Gemma4AttentionKind::try_from(required_str(layer_spec, &["layer_type"])?)?;
            let role_specs = layer_spec
                .get("roles")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    Gemma4ContractError::new(format!("layer_roles_missing_object:{layer}"))
                })?;
            let roles = parse_roles(role_specs, &tensor_names, &format!("layer:{layer}"))?;
            layers.push(Gemma4LayerPlan {
                layer,
                attention_kind,
                attention_head_dim: required_u64(layer_spec, "attention_head_dim")?,
                mlp_width: required_u64(layer_spec, "mlp_width")?,
                is_double_wide_mlp: required_bool(layer_spec, &["is_double_wide_mlp"])?,
                roles,
            });
        }
        layers.sort_by_key(|layer| layer.layer);
        for (expected, layer) in layers.iter().enumerate() {
            if layer.layer as usize != expected {
                return Err(Gemma4ContractError::new(format!(
                    "non_contiguous_layer_index:expected={expected}:actual={}",
                    layer.layer
                )));
            }
        }

        Ok(Self {
            schema_version: schema_version.to_string(),
            model_id: required_str(bridge_plan, &["model_id"])?.to_string(),
            native_runtime_class: native_runtime_class.to_string(),
            executor_ready: required_bool(
                bridge_plan,
                &["native_runtime_class", "executor_ready"],
            )?,
            promotion_allowed: required_bool(
                bridge_plan,
                &["native_runtime_class", "promotion_allowed"],
            )?,
            route_allowed: required_bool(bridge_plan, &["native_runtime_class", "route_allowed"])?,
            root_roles,
            layers,
            tensor_count: tensor_entries.len(),
        })
    }

    pub fn total_role_count(&self) -> usize {
        self.root_roles.len()
            + self
                .layers
                .iter()
                .map(|layer| layer.roles.len())
                .sum::<usize>()
    }

    pub fn attention_counts(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for layer in &self.layers {
            *counts
                .entry(layer.attention_kind.as_str().to_string())
                .or_default() += 1;
        }
        counts
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4ContractError {
    message: String,
}

impl Gemma4ContractError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Gemma4ContractError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Gemma4ContractError {}

fn parse_roles(
    role_specs: &serde_json::Map<String, Value>,
    tensor_names: &BTreeSet<&str>,
    scope: &str,
) -> Result<Vec<Gemma4RoleBinding>, Gemma4ContractError> {
    if role_specs.is_empty() {
        return Err(Gemma4ContractError::new(format!("roles_empty:{scope}")));
    }
    let mut roles = Vec::with_capacity(role_specs.len());
    for (role, spec) in role_specs {
        let name = required_str(spec, &["name"])?;
        if !tensor_names.contains(name) {
            return Err(Gemma4ContractError::new(format!(
                "tensor_missing:{scope}:{role}:{name}"
            )));
        }
        let shape = spec
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4ContractError::new(format!("shape_missing:{scope}:{role}")))?
            .iter()
            .map(|dimension| {
                dimension.as_u64().ok_or_else(|| {
                    Gemma4ContractError::new(format!("shape_non_u64:{scope}:{role}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if shape.is_empty() || shape.contains(&0) {
            return Err(Gemma4ContractError::new(format!(
                "shape_invalid:{scope}:{role}"
            )));
        }
        let shape_ok = spec
            .get("shape_ok")
            .or_else(|| spec.get("schema_binding_shape_ok"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !shape_ok {
            return Err(Gemma4ContractError::new(format!(
                "shape_not_verified:{scope}:{role}"
            )));
        }
        roles.push(Gemma4RoleBinding {
            role: role.clone(),
            name: name.to_string(),
            shape,
            source_dtype: required_str(spec, &["source_dtype"])?.to_string(),
        });
    }
    roles.sort_by(|left, right| left.role.cmp(&right.role));
    Ok(roles)
}

fn validate_namespace_policy(
    bridge_plan: &Value,
    tensor_map: &Value,
) -> Result<(), Gemma4ContractError> {
    if bridge_plan
        .pointer("/decision/fake_gguf_canonicalization_allowed")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        return Err(Gemma4ContractError::new(
            "fake_gguf_canonicalization_not_denied",
        ));
    }
    if bridge_plan
        .pointer("/current_engine_gap/compatible_with_gemma4_source_namespace")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        return Err(Gemma4ContractError::new(
            "ordinary_gguf_namespace_marked_compatible",
        ));
    }
    if !bridge_plan
        .pointer("/current_engine_gap/do_not_canonicalize_as_ordinary_gguf")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Err(Gemma4ContractError::new(
            "native_namespace_protection_missing",
        ));
    }
    let tensor_names: BTreeSet<&str> = tensor_map
        .get("tensors")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.get("name").and_then(Value::as_str))
        .collect();
    for fake_name in FAKE_GGUF_ROOT_NAMES {
        if tensor_names.contains(fake_name) {
            return Err(Gemma4ContractError::new(format!(
                "fake_gguf_tensor_present:{fake_name}"
            )));
        }
    }
    Ok(())
}

fn parse_modality_projection(
    entries: &BTreeMap<&str, &Value>,
    name: &str,
) -> Result<Gemma4ModalityProjection, Gemma4ContractError> {
    let entry = entries.get(name).copied().ok_or_else(|| {
        Gemma4ContractError::new(format!("required_modality_tensor_missing:{name}"))
    })?;
    let shape = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| Gemma4ContractError::new(format!("projection_shape_missing:{name}")))?
        .iter()
        .map(|dimension| {
            dimension
                .as_u64()
                .ok_or_else(|| Gemma4ContractError::new(format!("projection_shape_non_u64:{name}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if shape.len() != 2 || shape.contains(&0) {
        return Err(Gemma4ContractError::new(format!(
            "projection_shape_invalid:{name}"
        )));
    }
    Ok(Gemma4ModalityProjection {
        name: name.to_string(),
        shape,
        source_dtype: required_str(entry, &["source_dtype"])?.to_string(),
        payload_bytes: entry
            .get("n_bytes")
            .and_then(Value::as_u64)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| {
                Gemma4ContractError::new(format!("projection_payload_bytes_missing:{name}"))
            })?,
    })
}

fn collect_contiguous_layer_indices<'a>(
    names: impl Iterator<Item = &'a str>,
    prefix: &str,
    label: &str,
) -> Result<Vec<u32>, Gemma4ContractError> {
    let mut indices = BTreeSet::new();
    for name in names {
        let Some(suffix) = name.strip_prefix(prefix) else {
            continue;
        };
        let Some(index_text) = suffix.split('.').next() else {
            continue;
        };
        let index = index_text
            .parse::<u32>()
            .map_err(|_| Gemma4ContractError::new(format!("{label}_layer_index_invalid:{name}")))?;
        indices.insert(index);
    }
    if indices.is_empty() {
        return Err(Gemma4ContractError::new(format!("{label}_layers_missing")));
    }
    let ordered = indices.into_iter().collect::<Vec<_>>();
    for (expected, actual) in ordered.iter().enumerate() {
        if *actual as usize != expected {
            return Err(Gemma4ContractError::new(format!(
                "{label}_layers_non_contiguous:expected={expected}:actual={actual}"
            )));
        }
    }
    Ok(ordered)
}

fn json_path<'a>(value: &'a Value, path: &[&str]) -> Option<&'a Value> {
    path.iter()
        .try_fold(value, |current, key| current.get(*key))
}

fn required_str<'a>(value: &'a Value, path: &[&str]) -> Result<&'a str, Gemma4ContractError> {
    json_path(value, path)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| Gemma4ContractError::new(format!("missing_string:{}", path.join("."))))
}

fn required_bool(value: &Value, path: &[&str]) -> Result<bool, Gemma4ContractError> {
    json_path(value, path)
        .and_then(Value::as_bool)
        .ok_or_else(|| Gemma4ContractError::new(format!("missing_bool:{}", path.join("."))))
}

fn required_u64(value: &Value, key: &str) -> Result<u64, Gemma4ContractError> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .filter(|number| *number > 0)
        .ok_or_else(|| Gemma4ContractError::new(format!("missing_positive_u64:{key}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture() -> (Value, Value) {
        let plan = json!({
            "schema_version": BRIDGE_PLAN_SCHEMA_V1,
            "model_id": "gemma4_test",
            "bridge_valid": true,
            "native_runtime_class": {
                "name": TEXT_RUNTIME_CLASS_V1,
                "executor_ready": false,
                "promotion_allowed": false,
                "route_allowed": false
            },
            "decision": {"fake_gguf_canonicalization_allowed": false},
            "current_engine_gap": {
                "compatible_with_gemma4_source_namespace": false,
                "do_not_canonicalize_as_ordinary_gguf": true
            },
            "native_root_roles": {
                "token_embedding_and_tied_output": {
                    "name": "model.language_model.embed_tokens.weight",
                    "shape": [32, 8],
                    "source_dtype": "BF16",
                    "schema_binding_shape_ok": true
                }
            },
            "native_layer_roles": [{
                "layer": 0,
                "layer_type": "sliding_attention",
                "attention_head_dim": 4,
                "mlp_width": 16,
                "is_double_wide_mlp": false,
                "roles": {
                    "attn_q": {
                        "name": "model.language_model.layers.0.self_attn.q_proj.weight",
                        "shape": [8, 8],
                        "shape_ok": true,
                        "source_dtype": "BF16"
                    }
                }
            }]
        });
        let tensor_map = json!({
            "tensors": [
                {"name": "model.language_model.embed_tokens.weight"},
                {"name": "model.language_model.layers.0.self_attn.q_proj.weight"}
            ]
        });
        (plan, tensor_map)
    }

    fn modality_fixture() -> Value {
        json!({
            "tensors": [
                {"name": "model.language_model.embed_tokens.weight"},
                {
                    "name": VISION_PROJECTION_NAME,
                    "shape": [8, 4],
                    "source_dtype": "BF16",
                    "n_bytes": 64
                },
                {
                    "name": AUDIO_PROJECTION_NAME,
                    "shape": [8, 8],
                    "source_dtype": "BF16",
                    "n_bytes": 128
                },
                {"name": REQUIRED_VISION_ROOT_NAMES[0]},
                {"name": REQUIRED_VISION_ROOT_NAMES[1]},
                {"name": "model.vision_tower.encoder.layers.0.input_layernorm.weight"},
                {"name": "model.vision_tower.encoder.layers.1.input_layernorm.weight"},
                {"name": REQUIRED_AUDIO_ROOT_NAMES[0]},
                {"name": REQUIRED_AUDIO_ROOT_NAMES[1]},
                {"name": REQUIRED_AUDIO_ROOT_NAMES[2]},
                {"name": REQUIRED_AUDIO_ROOT_NAMES[3]},
                {"name": REQUIRED_AUDIO_ROOT_NAMES[4]},
                {"name": REQUIRED_AUDIO_ROOT_NAMES[5]},
                {"name": REQUIRED_AUDIO_ROOT_NAMES[6]},
                {"name": "model.audio_tower.layers.0.self_attention.q_proj.linear.weight"},
                {"name": "model.audio_tower.layers.1.self_attention.q_proj.linear.weight"}
            ]
        })
    }

    #[test]
    fn valid_native_namespace_builds_typed_contract() {
        let (plan, tensor_map) = fixture();
        let contract = Gemma4SourceContract::from_json_values(&plan, &tensor_map).unwrap();
        assert_eq!(contract.model_id, "gemma4_test");
        assert_eq!(contract.total_role_count(), 2);
        assert_eq!(
            contract.layers[0].attention_kind,
            Gemma4AttentionKind::SlidingAttention
        );
        assert_eq!(contract.attention_counts()["sliding_attention"], 1);
    }

    #[test]
    fn missing_tensor_fails_closed() {
        let (plan, mut tensor_map) = fixture();
        tensor_map["tensors"].as_array_mut().unwrap().pop();
        let error = Gemma4SourceContract::from_json_values(&plan, &tensor_map).unwrap_err();
        assert!(error
            .to_string()
            .starts_with("tensor_missing:layer:0:attn_q:"));
    }

    #[test]
    fn fake_gguf_namespace_fails_closed() {
        let (plan, mut tensor_map) = fixture();
        tensor_map["tensors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name": "token_embd.weight"}));
        let error = Gemma4SourceContract::from_json_values(&plan, &tensor_map).unwrap_err();
        assert_eq!(
            error.to_string(),
            "fake_gguf_tensor_present:token_embd.weight"
        );
    }

    #[test]
    fn unknown_attention_kind_fails_closed() {
        let (mut plan, tensor_map) = fixture();
        plan["native_layer_roles"][0]["layer_type"] = json!("mystery_attention");
        let error = Gemma4SourceContract::from_json_values(&plan, &tensor_map).unwrap_err();
        assert_eq!(
            error.to_string(),
            "unsupported_attention_kind:mystery_attention"
        );
    }

    #[test]
    fn multimodal_inventory_partitions_every_tensor() {
        let inventory =
            Gemma4ModalitySourceInventory::from_tensor_map(&modality_fixture()).unwrap();
        assert_eq!(inventory.tensor_count, 16);
        assert_eq!(inventory.language_model_tensor_count, 1);
        assert_eq!(inventory.vision_tower_tensor_count, 4);
        assert_eq!(inventory.audio_tower_tensor_count, 9);
        assert_eq!(inventory.vision_layer_count, 2);
        assert_eq!(inventory.audio_layer_count, 2);
        assert_eq!(inventory.vision_projection.shape, vec![8, 4]);
        assert_eq!(inventory.audio_projection.shape, vec![8, 8]);
    }

    #[test]
    fn multimodal_inventory_rejects_unknown_namespace() {
        let mut tensor_map = modality_fixture();
        tensor_map["tensors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name": "model.unclassified.weight"}));
        let error = Gemma4ModalitySourceInventory::from_tensor_map(&tensor_map).unwrap_err();
        assert_eq!(
            error.to_string(),
            "unclassified_tensor_namespace:model.unclassified.weight"
        );
    }

    #[test]
    fn multimodal_inventory_rejects_layer_gaps() {
        let mut tensor_map = modality_fixture();
        tensor_map["tensors"]
            .as_array_mut()
            .unwrap()
            .retain(|entry| {
                entry.get("name").and_then(Value::as_str)
                    != Some("model.vision_tower.encoder.layers.1.input_layernorm.weight")
            });
        tensor_map["tensors"].as_array_mut().unwrap().push(json!({
            "name": "model.vision_tower.encoder.layers.2.input_layernorm.weight"
        }));
        let error = Gemma4ModalitySourceInventory::from_tensor_map(&tensor_map).unwrap_err();
        assert_eq!(
            error.to_string(),
            "vision_layers_non_contiguous:expected=1:actual=2"
        );
    }
}
