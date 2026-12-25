//! Public standard-Qwen3 dense architecture and exact MLF tensor-role contract.

pub mod bf16_block_contract;
pub mod bf16_terminal_contract;
pub mod packed_ffn;
#[cfg(feature = "mapped-pack")]
mod mlf_catalog;
#[cfg(feature = "mapped-pack")]
pub mod source_pack;
#[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
pub mod ffn_panels;

use lokai_quant_dispatch::{expected_matrix_payload_bytes, PackedFormat};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

const PLAN_DOMAIN: &[u8] = b"lokai.qwen3.dense.tensor-role-plan.v1\0";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen3DenseGeometry {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layer_count: usize,
    pub attention_heads: usize,
    pub key_value_heads: usize,
    pub head_dim: usize,
    pub vocabulary_size: usize,
    pub context_length: usize,
    pub rms_norm_epsilon: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
}

impl Qwen3DenseGeometry {
    pub fn bind_json(config: &Value) -> Result<Self, Qwen3PlanError> {
        if config.get("model_type").and_then(Value::as_str) != Some("qwen3") {
            return Err(Qwen3PlanError::InvalidConfig("model_type_not_qwen3".into()));
        }
        let architectures = config
            .get("architectures")
            .and_then(Value::as_array)
            .ok_or_else(|| Qwen3PlanError::InvalidConfig("architectures_missing".into()))?;
        if !architectures
            .iter()
            .any(|value| value.as_str() == Some("Qwen3ForCausalLM"))
        {
            return Err(Qwen3PlanError::InvalidConfig(
                "qwen3_causal_lm_architecture_missing".into(),
            ));
        }
        if config.get("hidden_act").and_then(Value::as_str) != Some("silu") {
            return Err(Qwen3PlanError::InvalidConfig("hidden_act_not_silu".into()));
        }
        if config.get("attention_bias").and_then(Value::as_bool) == Some(true) {
            return Err(Qwen3PlanError::InvalidConfig(
                "attention_bias_not_supported".into(),
            ));
        }

        let geometry = Self {
            hidden_size: usize_field(config, "hidden_size")?,
            intermediate_size: usize_field(config, "intermediate_size")?,
            layer_count: usize_field(config, "num_hidden_layers")?,
            attention_heads: usize_field(config, "num_attention_heads")?,
            key_value_heads: usize_field(config, "num_key_value_heads")?,
            head_dim: usize_field(config, "head_dim")?,
            vocabulary_size: usize_field(config, "vocab_size")?,
            context_length: usize_field(config, "max_position_embeddings")?,
            rms_norm_epsilon: f32_field(config, "rms_norm_eps")?,
            rope_theta: f32_field(config, "rope_theta")?,
            tie_word_embeddings: config
                .get("tie_word_embeddings")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    Qwen3PlanError::InvalidConfig("tie_word_embeddings_missing".into())
                })?,
            bos_token_id: u32_field(config, "bos_token_id")?,
            eos_token_ids: token_ids(config, "eos_token_id")?,
        };
        geometry.validate()?;
        Ok(geometry)
    }

    pub fn validate(&self) -> Result<(), Qwen3PlanError> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.layer_count == 0
            || self.attention_heads == 0
            || self.key_value_heads == 0
            || self.head_dim == 0
            || self.vocabulary_size == 0
            || self.context_length == 0
        {
            return Err(Qwen3PlanError::InvalidGeometry("zero_dimension"));
        }
        if self.attention_heads % self.key_value_heads != 0
            || self.attention_heads.checked_mul(self.head_dim).is_none()
            || self.key_value_heads.checked_mul(self.head_dim).is_none()
            || self.head_dim % 2 != 0
        {
            return Err(Qwen3PlanError::InvalidGeometry(
                "incompatible_attention_geometry",
            ));
        }
        if !self.rms_norm_epsilon.is_finite()
            || self.rms_norm_epsilon <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || self.eos_token_ids.is_empty()
        {
            return Err(Qwen3PlanError::InvalidGeometry(
                "invalid_numeric_or_token_contract",
            ));
        }
        Ok(())
    }

    pub fn query_width(&self) -> usize {
        self.attention_heads * self.head_dim
    }

    pub fn key_value_width(&self) -> usize {
        self.key_value_heads * self.head_dim
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen3TensorMapEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub source_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen3TensorBinding {
    pub plan_slot: u64,
    pub role: String,
    pub name: String,
    pub mlf_relative_path: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub source_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen3BlockRolePlan {
    pub block_index: usize,
    pub input_norm: Qwen3TensorBinding,
    pub query: Qwen3TensorBinding,
    pub key: Qwen3TensorBinding,
    pub value: Qwen3TensorBinding,
    pub query_norm: Qwen3TensorBinding,
    pub key_norm: Qwen3TensorBinding,
    pub attention_output: Qwen3TensorBinding,
    pub post_attention_norm: Qwen3TensorBinding,
    pub gate: Qwen3TensorBinding,
    pub up: Qwen3TensorBinding,
    pub down: Qwen3TensorBinding,
}

impl Qwen3BlockRolePlan {
    pub fn bindings(&self) -> [&Qwen3TensorBinding; 11] {
        [
            &self.input_norm,
            &self.query,
            &self.key,
            &self.value,
            &self.query_norm,
            &self.key_norm,
            &self.attention_output,
            &self.post_attention_norm,
            &self.gate,
            &self.up,
            &self.down,
        ]
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen3DenseRolePlan {
    pub schema_version: String,
    pub architecture_id: String,
    pub geometry: Qwen3DenseGeometry,
    pub embedding: Qwen3TensorBinding,
    pub blocks: Vec<Qwen3BlockRolePlan>,
    pub final_norm: Qwen3TensorBinding,
    /// Tied checkpoints bind this role to the embedding's exact source slot.
    pub output_head: Qwen3TensorBinding,
    pub unique_source_count: usize,
    pub fingerprint_sha256: String,
}

impl Qwen3DenseRolePlan {
    pub fn bind_json(config: &Value, tensor_map: &Value) -> Result<Self, Qwen3PlanError> {
        let geometry = Qwen3DenseGeometry::bind_json(config)?;
        let entries = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| Qwen3PlanError::InvalidConfig("tensor_map_tensors_missing".into()))?
            .iter()
            .map(parse_entry)
            .collect::<Result<Vec<_>, _>>()?;
        Self::bind(geometry, entries)
    }

    pub fn bind(
        geometry: Qwen3DenseGeometry,
        entries: impl IntoIterator<Item = Qwen3TensorMapEntry>,
    ) -> Result<Self, Qwen3PlanError> {
        geometry.validate()?;
        let mut index = BTreeMap::new();
        for entry in entries {
            validate_entry(&entry)?;
            let name = entry.name.clone();
            if index.insert(name.clone(), entry).is_some() {
                return Err(Qwen3PlanError::DuplicateTensor(name));
            }
        }

        let mut slot = 1u64;
        let embedding = bind_tensor(
            &index,
            &mut slot,
            "embedding",
            "model.embed_tokens.weight",
            &[geometry.vocabulary_size, geometry.hidden_size],
        )?;
        let mut blocks = Vec::with_capacity(geometry.layer_count);
        for block_index in 0..geometry.layer_count {
            let prefix = format!("model.layers.{block_index}");
            let mut bind = |role: &str, suffix: &str, shape: &[usize]| {
                bind_tensor(
                    &index,
                    &mut slot,
                    role,
                    &format!("{prefix}.{suffix}"),
                    shape,
                )
            };
            blocks.push(Qwen3BlockRolePlan {
                block_index,
                input_norm: bind(
                    "input_norm",
                    "input_layernorm.weight",
                    &[geometry.hidden_size],
                )?,
                query: bind(
                    "attention.query",
                    "self_attn.q_proj.weight",
                    &[geometry.query_width(), geometry.hidden_size],
                )?,
                key: bind(
                    "attention.key",
                    "self_attn.k_proj.weight",
                    &[geometry.key_value_width(), geometry.hidden_size],
                )?,
                value: bind(
                    "attention.value",
                    "self_attn.v_proj.weight",
                    &[geometry.key_value_width(), geometry.hidden_size],
                )?,
                query_norm: bind(
                    "attention.query_norm",
                    "self_attn.q_norm.weight",
                    &[geometry.head_dim],
                )?,
                key_norm: bind(
                    "attention.key_norm",
                    "self_attn.k_norm.weight",
                    &[geometry.head_dim],
                )?,
                attention_output: bind(
                    "attention.output",
                    "self_attn.o_proj.weight",
                    &[geometry.hidden_size, geometry.query_width()],
                )?,
                post_attention_norm: bind(
                    "post_attention_norm",
                    "post_attention_layernorm.weight",
                    &[geometry.hidden_size],
                )?,
                gate: bind(
                    "ffn.gate",
                    "mlp.gate_proj.weight",
                    &[geometry.intermediate_size, geometry.hidden_size],
                )?,
                up: bind(
                    "ffn.up",
                    "mlp.up_proj.weight",
                    &[geometry.intermediate_size, geometry.hidden_size],
                )?,
                down: bind(
                    "ffn.down",
                    "mlp.down_proj.weight",
                    &[geometry.hidden_size, geometry.intermediate_size],
                )?,
            });
        }
        let final_norm = bind_tensor(
            &index,
            &mut slot,
            "final_norm",
            "model.norm.weight",
            &[geometry.hidden_size],
        )?;
        let output_head = if geometry.tie_word_embeddings {
            let mut tied = embedding.clone();
            tied.role = "output_head.tied_embedding".into();
            tied
        } else {
            bind_tensor(
                &index,
                &mut slot,
                "output_head",
                "lm_head.weight",
                &[geometry.vocabulary_size, geometry.hidden_size],
            )?
        };

        let expected = 2usize
            .checked_add(
                geometry
                    .layer_count
                    .checked_mul(11)
                    .ok_or(Qwen3PlanError::NumericOverflow("unique_source_count"))?,
            )
            .and_then(|value| value.checked_add(usize::from(!geometry.tie_word_embeddings)))
            .ok_or(Qwen3PlanError::NumericOverflow("unique_source_count"))?;
        if expected != index.len() {
            let used = blocks
                .iter()
                .flat_map(Qwen3BlockRolePlan::bindings)
                .map(|binding| binding.name.as_str())
                .chain([embedding.name.as_str(), final_norm.name.as_str()])
                .chain((!geometry.tie_word_embeddings).then_some(output_head.name.as_str()))
                .collect::<BTreeSet<_>>();
            let extras = index
                .keys()
                .filter(|name| !used.contains(name.as_str()))
                .cloned()
                .collect::<Vec<_>>();
            return Err(Qwen3PlanError::UnexpectedTensors(extras));
        }

        let mut plan = Self {
            schema_version: "lokai.qwen3.dense.tensor-role-plan.v1".into(),
            architecture_id: "qwen3_dense".into(),
            geometry,
            embedding,
            blocks,
            final_norm,
            output_head,
            unique_source_count: index.len(),
            fingerprint_sha256: String::new(),
        };
        plan.fingerprint_sha256 = fingerprint(&plan)?;
        Ok(plan)
    }

    pub fn unique_bindings(&self) -> Vec<&Qwen3TensorBinding> {
        let mut bindings = Vec::with_capacity(self.unique_source_count);
        bindings.push(&self.embedding);
        for block in &self.blocks {
            bindings.extend(block.bindings());
        }
        bindings.push(&self.final_norm);
        if !self.geometry.tie_word_embeddings {
            bindings.push(&self.output_head);
        }
        bindings
    }

    pub fn declared_source_bytes(&self) -> u64 {
        self.unique_bindings()
            .into_iter()
            .map(|binding| binding.source_bytes)
            .sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen3PackIdentityFile {
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen3PackBindingReceipt {
    pub schema_version: String,
    pub ok: bool,
    pub model_id: String,
    pub role_plan_sha256: String,
    pub unique_source_count: usize,
    pub declared_source_bytes: u64,
    pub tied_output_head: bool,
    pub pack_file_count: usize,
}

pub fn bind_pack_identity(
    plan: &Qwen3DenseRolePlan,
    identity: &Value,
) -> Result<Qwen3PackBindingReceipt, Qwen3PlanError> {
    if identity.get("type").and_then(Value::as_str) != Some("lokai_mlf_pack_identity_manifest")
        || identity.get("schema_version").and_then(Value::as_u64) != Some(1)
    {
        return Err(Qwen3PlanError::InvalidPackIdentity(
            "identity_contract_mismatch".into(),
        ));
    }
    let model_id = identity
        .get("model_id")
        .and_then(Value::as_str)
        .ok_or_else(|| Qwen3PlanError::InvalidPackIdentity("model_id_missing".into()))?;
    let files = identity
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| Qwen3PlanError::InvalidPackIdentity("files_missing".into()))?;
    let mut index = BTreeMap::new();
    for file in files {
        let row: Qwen3PackIdentityFile = serde_json::from_value(file.clone())
            .map_err(|error| Qwen3PlanError::InvalidPackIdentity(error.to_string()))?;
        if row.path.is_empty()
            || row.sha256.len() != 64
            || !row.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
            || index.insert(row.path.clone(), row).is_some()
        {
            return Err(Qwen3PlanError::InvalidPackIdentity(
                "invalid_or_duplicate_file".into(),
            ));
        }
    }
    for binding in plan.unique_bindings() {
        let file = index.get(&binding.mlf_relative_path).ok_or_else(|| {
            Qwen3PlanError::MissingIdentityFile(binding.mlf_relative_path.clone())
        })?;
        if file.size_bytes < binding.source_bytes {
            return Err(Qwen3PlanError::IdentitySizeMismatch {
                path: file.path.clone(),
                file_bytes: file.size_bytes,
                payload_bytes: binding.source_bytes,
            });
        }
    }
    Ok(Qwen3PackBindingReceipt {
        schema_version: "lokai.qwen3.pack-binding-receipt.v1".into(),
        ok: true,
        model_id: model_id.into(),
        role_plan_sha256: plan.fingerprint_sha256.clone(),
        unique_source_count: plan.unique_source_count,
        declared_source_bytes: plan.declared_source_bytes(),
        tied_output_head: plan.geometry.tie_word_embeddings,
        pack_file_count: index.len(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen3PlanError {
    InvalidConfig(String),
    InvalidGeometry(&'static str),
    InvalidTensor(String),
    DuplicateTensor(String),
    MissingTensor(String),
    ShapeMismatch {
        name: String,
        actual: Vec<usize>,
        expected: Vec<usize>,
    },
    TensorByteMismatch {
        name: String,
        actual: u64,
        expected: u64,
    },
    UnsupportedDtype {
        name: String,
        dtype: String,
    },
    UnexpectedTensors(Vec<String>),
    NumericOverflow(&'static str),
    InvalidPackIdentity(String),
    MissingIdentityFile(String),
    IdentitySizeMismatch {
        path: String,
        file_bytes: u64,
        payload_bytes: u64,
    },
    Serialization(String),
}

impl fmt::Display for Qwen3PlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for Qwen3PlanError {}

fn parse_entry(value: &Value) -> Result<Qwen3TensorMapEntry, Qwen3PlanError> {
    let name = value
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| Qwen3PlanError::InvalidTensor("name_missing".into()))?;
    let shape = value
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| Qwen3PlanError::InvalidTensor(format!("shape_missing:{name}")))?
        .iter()
        .map(|dimension| {
            dimension
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| Qwen3PlanError::InvalidTensor(format!("shape_invalid:{name}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let dtype = value
        .get("ggml_type_name")
        .or_else(|| value.get("mlf_dtype"))
        .or_else(|| value.get("source_dtype"))
        .and_then(Value::as_str)
        .ok_or_else(|| Qwen3PlanError::InvalidTensor(format!("dtype_missing:{name}")))?;
    let source_bytes = value
        .get("n_bytes")
        .or_else(|| value.get("expected_n_bytes"))
        .and_then(Value::as_u64)
        .ok_or_else(|| Qwen3PlanError::InvalidTensor(format!("bytes_missing:{name}")))?;
    Ok(Qwen3TensorMapEntry {
        name: name.into(),
        shape,
        dtype: dtype.to_ascii_uppercase(),
        source_bytes,
    })
}

fn validate_entry(entry: &Qwen3TensorMapEntry) -> Result<(), Qwen3PlanError> {
    if entry.name.is_empty()
        || entry.shape.is_empty()
        || entry.shape.contains(&0)
        || entry.source_bytes == 0
    {
        return Err(Qwen3PlanError::InvalidTensor(entry.name.clone()));
    }
    let format =
        PackedFormat::from_str(&entry.dtype).map_err(|_| Qwen3PlanError::UnsupportedDtype {
            name: entry.name.clone(),
            dtype: entry.dtype.clone(),
        })?;
    let expected = match entry.shape.as_slice() {
        [values] if !format.storage_layout().is_block_packed() => values
            .checked_mul(format.storage_layout().block_bytes)
            .ok_or(Qwen3PlanError::NumericOverflow("tensor_bytes"))?,
        [output_dim, input_dim] => expected_matrix_payload_bytes(format, *input_dim, *output_dim)
            .map_err(|error| {
            Qwen3PlanError::InvalidTensor(format!("packed_geometry:{}:{error}", entry.name))
        })?,
        _ => {
            return Err(Qwen3PlanError::InvalidTensor(format!(
                "unsupported_rank_or_packed_vector:{}",
                entry.name
            )))
        }
    } as u64;
    if expected != entry.source_bytes {
        return Err(Qwen3PlanError::TensorByteMismatch {
            name: entry.name.clone(),
            actual: entry.source_bytes,
            expected,
        });
    }
    Ok(())
}

fn bind_tensor(
    index: &BTreeMap<String, Qwen3TensorMapEntry>,
    slot: &mut u64,
    role: &str,
    name: &str,
    expected_shape: &[usize],
) -> Result<Qwen3TensorBinding, Qwen3PlanError> {
    let entry = index
        .get(name)
        .ok_or_else(|| Qwen3PlanError::MissingTensor(name.into()))?;
    if entry.shape != expected_shape {
        return Err(Qwen3PlanError::ShapeMismatch {
            name: name.into(),
            actual: entry.shape.clone(),
            expected: expected_shape.to_vec(),
        });
    }
    let binding = Qwen3TensorBinding {
        plan_slot: *slot,
        role: role.into(),
        name: name.into(),
        mlf_relative_path: format!("{name}_s000000.mlf"),
        shape: entry.shape.clone(),
        dtype: entry.dtype.clone(),
        source_bytes: entry.source_bytes,
    };
    *slot = slot
        .checked_add(1)
        .ok_or(Qwen3PlanError::NumericOverflow("plan_slot"))?;
    Ok(binding)
}

fn fingerprint(plan: &Qwen3DenseRolePlan) -> Result<String, Qwen3PlanError> {
    let mut canonical = plan.clone();
    canonical.fingerprint_sha256.clear();
    let bytes = serde_json::to_vec(&canonical)
        .map_err(|error| Qwen3PlanError::Serialization(error.to_string()))?;
    let mut hasher = Sha256::new();
    hasher.update(PLAN_DOMAIN);
    hasher.update(bytes);
    Ok(hex_digest(&hasher.finalize()))
}

fn usize_field(value: &Value, name: &'static str) -> Result<usize, Qwen3PlanError> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| Qwen3PlanError::InvalidConfig(format!("{name}_missing_or_invalid")))
}

fn u32_field(value: &Value, name: &'static str) -> Result<u32, Qwen3PlanError> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| Qwen3PlanError::InvalidConfig(format!("{name}_missing_or_invalid")))
}

fn f32_field(value: &Value, name: &'static str) -> Result<f32, Qwen3PlanError> {
    value
        .get(name)
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value >= f32::MIN as f64 && *value <= f32::MAX as f64)
        .map(|value| value as f32)
        .ok_or_else(|| Qwen3PlanError::InvalidConfig(format!("{name}_missing_or_invalid")))
}

fn token_ids(value: &Value, name: &'static str) -> Result<Vec<u32>, Qwen3PlanError> {
    let field = value
        .get(name)
        .ok_or_else(|| Qwen3PlanError::InvalidConfig(format!("{name}_missing")))?;
    let raw = field
        .as_array()
        .cloned()
        .unwrap_or_else(|| vec![field.clone()]);
    let ids = raw
        .iter()
        .map(|item| {
            item.as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| Qwen3PlanError::InvalidConfig(format!("{name}_invalid")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err(Qwen3PlanError::InvalidConfig(format!("{name}_empty")));
    }
    Ok(ids)
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config(tied: bool) -> Value {
        json!({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_act": "silu",
            "attention_bias": false,
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "vocab_size": 16,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1.0e-6,
            "rope_theta": 5000000.0,
            "tie_word_embeddings": tied,
            "bos_token_id": 14,
            "eos_token_id": 15
        })
    }

    fn entry(name: String, shape: &[usize]) -> Value {
        let values = shape.iter().product::<usize>();
        json!({
            "name": name,
            "shape": shape,
            "source_dtype": "BF16",
            "n_bytes": values * 2
        })
    }

    fn tensor_map(tied: bool) -> Value {
        let mut tensors = vec![entry("model.embed_tokens.weight".into(), &[16, 8])];
        for block in 0..2 {
            let prefix = format!("model.layers.{block}");
            for (suffix, shape) in [
                ("input_layernorm.weight", vec![8]),
                ("self_attn.q_proj.weight", vec![8, 8]),
                ("self_attn.k_proj.weight", vec![4, 8]),
                ("self_attn.v_proj.weight", vec![4, 8]),
                ("self_attn.q_norm.weight", vec![4]),
                ("self_attn.k_norm.weight", vec![4]),
                ("self_attn.o_proj.weight", vec![8, 8]),
                ("post_attention_layernorm.weight", vec![8]),
                ("mlp.gate_proj.weight", vec![12, 8]),
                ("mlp.up_proj.weight", vec![12, 8]),
                ("mlp.down_proj.weight", vec![8, 12]),
            ] {
                tensors.push(entry(format!("{prefix}.{suffix}"), &shape));
            }
        }
        tensors.push(entry("model.norm.weight".into(), &[8]));
        if !tied {
            tensors.push(entry("lm_head.weight".into(), &[16, 8]));
        }
        json!({"tensors": tensors})
    }

    #[test]
    fn binds_tied_dense_qwen3_without_duplicate_output_source() {
        let plan = Qwen3DenseRolePlan::bind_json(&config(true), &tensor_map(true)).unwrap();
        assert_eq!(plan.unique_source_count, 24);
        assert_eq!(plan.output_head.plan_slot, plan.embedding.plan_slot);
        assert_eq!(plan.output_head.role, "output_head.tied_embedding");
        assert_eq!(plan.blocks[0].query.shape, vec![8, 8]);
        assert_eq!(plan.blocks[0].key.shape, vec![4, 8]);
        assert_eq!(plan.fingerprint_sha256.len(), 64);
    }

    #[test]
    fn binds_untied_output_as_an_independent_source() {
        let plan = Qwen3DenseRolePlan::bind_json(&config(false), &tensor_map(false)).unwrap();
        assert_eq!(plan.unique_source_count, 25);
        assert_ne!(plan.output_head.plan_slot, plan.embedding.plan_slot);
    }

    #[test]
    fn packed_storage_dtype_overrides_source_precision_provenance() {
        let value = json!({
            "name": "model.layers.0.mlp.gate_proj.weight",
            "shape": [2, 32],
            "source_dtype": "BF16",
            "ggml_type_name": "Q8_0",
            "mlf_dtype": "q8_0",
            "n_bytes": 68
        });
        let entry = parse_entry(&value).unwrap();
        assert_eq!(entry.dtype, "Q8_0");
        validate_entry(&entry).unwrap();
    }

    #[test]
    fn packed_storage_rejects_unaligned_projection_rows() {
        let value = json!({
            "name": "model.layers.0.mlp.gate_proj.weight",
            "shape": [4, 16],
            "source_dtype": "BF16",
            "ggml_type_name": "Q8_0",
            "n_bytes": 68
        });
        let entry = parse_entry(&value).unwrap();
        assert!(matches!(
            validate_entry(&entry),
            Err(Qwen3PlanError::InvalidTensor(_))
        ));
    }

    #[test]
    fn binary_q1_storage_binds_without_bf16_fallback() {
        let value = json!({
            "name": "model.layers.0.mlp.gate_proj.weight",
            "shape": [2, 128],
            "source_dtype": "BF16",
            "ggml_type_name": "Q1_0",
            "mlf_dtype": "q1_0",
            "n_bytes": 36
        });
        let entry = parse_entry(&value).unwrap();
        assert_eq!(entry.dtype, "Q1_0");
        validate_entry(&entry).unwrap();
    }

    #[test]
    fn rejects_qwen36_doubled_query_shape() {
        let mut map = tensor_map(true);
        let tensors = map.get_mut("tensors").unwrap().as_array_mut().unwrap();
        let query = tensors
            .iter_mut()
            .find(|entry| {
                entry.get("name").and_then(Value::as_str)
                    == Some("model.layers.0.self_attn.q_proj.weight")
            })
            .unwrap();
        query["shape"] = json!([16, 8]);
        query["n_bytes"] = json!(256);
        assert!(matches!(
            Qwen3DenseRolePlan::bind_json(&config(true), &map),
            Err(Qwen3PlanError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn permits_declared_attention_width_larger_than_hidden_state() {
        let mut config = config(true);
        config["hidden_size"] = json!(6);
        let mut map = tensor_map(true);
        for tensor in map["tensors"].as_array_mut().unwrap() {
            let name = tensor["name"].as_str().unwrap();
            let old_shape = tensor["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as usize)
                .collect::<Vec<_>>();
            let new_shape = if name == "model.embed_tokens.weight" {
                vec![16, 6]
            } else if name == "model.norm.weight"
                || name.ends_with("input_layernorm.weight")
                || name.ends_with("post_attention_layernorm.weight")
            {
                vec![6]
            } else if name.ends_with("q_proj.weight") {
                vec![8, 6]
            } else if name.ends_with("k_proj.weight") || name.ends_with("v_proj.weight") {
                vec![4, 6]
            } else if name.ends_with("o_proj.weight") {
                vec![6, 8]
            } else if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
                vec![12, 6]
            } else if name.ends_with("down_proj.weight") {
                vec![6, 12]
            } else {
                old_shape
            };
            tensor["shape"] = json!(new_shape);
            tensor["n_bytes"] = json!(new_shape.iter().product::<usize>() * 2);
        }
        let plan = Qwen3DenseRolePlan::bind_json(&config, &map).unwrap();
        assert_eq!(plan.geometry.hidden_size, 6);
        assert_eq!(plan.geometry.query_width(), 8);
    }

    #[test]
    fn identity_binding_requires_every_exact_mlf_source() {
        let plan = Qwen3DenseRolePlan::bind_json(&config(true), &tensor_map(true)).unwrap();
        let files = plan
            .unique_bindings()
            .into_iter()
            .map(|binding| {
                json!({
                    "path": binding.mlf_relative_path,
                    "sha256": "a".repeat(64),
                    "size_bytes": binding.source_bytes + 64
                })
            })
            .collect::<Vec<_>>();
        let identity = json!({
            "type": "lokai_mlf_pack_identity_manifest",
            "schema_version": 1,
            "model_id": "fixture",
            "files": files
        });
        let receipt = bind_pack_identity(&plan, &identity).unwrap();
        assert!(receipt.ok);
        assert_eq!(receipt.unique_source_count, 24);

        let mut broken = identity;
        broken["files"].as_array_mut().unwrap().pop();
        assert!(matches!(
            bind_pack_identity(&plan, &broken),
            Err(Qwen3PlanError::MissingIdentityFile(_))
        ));
    }
}
