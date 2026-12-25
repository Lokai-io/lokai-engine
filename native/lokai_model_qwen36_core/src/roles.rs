//! Exact architecture and stable tensor-role binding shared across backends.

use crate::{DenseArchitecture, DenseBlockSourceSlots, DenseTokenSourceSlots, MixerKind};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;

const ROLE_PLAN_DOMAIN: &[u8] = b"lokai.qwen36.dense.tensor-role-plan.v2\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseTensorNamespace {
    HfQwen36Native,
    GgufQwen35CanonicalLowBit,
}

impl DenseTensorNamespace {
    pub const fn id(self) -> &'static str {
        match self {
            Self::HfQwen36Native => "hf_qwen3_6_native",
            Self::GgufQwen35CanonicalLowBit => "gguf_qwen35_canonical_low_bit",
        }
    }

    fn from_json(config_fields: &Value, tensor_map: &Value) -> Result<Self, RolePlanError> {
        let namespace = tensor_map
            .get("runtime_tensor_namespace")
            .and_then(Value::as_str)
            .or_else(|| {
                config_fields
                    .get("runtime_tensor_namespace")
                    .and_then(Value::as_str)
            });
        if let Some(namespace) = namespace {
            return match namespace {
                "hf_qwen3_6_native" | "hf_qwen3_6_language_model" => Ok(Self::HfQwen36Native),
                "gguf_qwen35_canonical_low_bit" => Ok(Self::GgufQwen35CanonicalLowBit),
                other => Err(RolePlanError::UnsupportedTensorNamespace(other.into())),
            };
        }
        let qwen35 = config_fields
            .get("general.architecture")
            .and_then(Value::as_str)
            == Some("qwen35");
        let tensors = tensor_map.get("tensors").and_then(Value::as_array);
        let gguf_names = tensors.is_some_and(|entries| {
            [
                "token_embd.weight",
                "output.weight",
                "blk.0.attn_norm.weight",
            ]
            .iter()
            .all(|required| {
                entries
                    .iter()
                    .any(|entry| entry.get("name").and_then(Value::as_str) == Some(*required))
            })
        });
        if qwen35 && gguf_names {
            Ok(Self::GgufQwen35CanonicalLowBit)
        } else {
            Err(RolePlanError::InvalidConfig(
                "runtime_tensor_namespace_missing".into(),
            ))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTensorMapEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub qtype: String,
    pub source_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTensorBinding {
    pub plan_slot: u64,
    pub role: &'static str,
    pub name: String,
    pub mlf_relative_path: String,
    pub shape: Vec<usize>,
    pub qtype: String,
    pub source_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseLinearAttentionRolePlan {
    pub in_proj_qkv: DenseTensorBinding,
    pub in_proj_z: DenseTensorBinding,
    pub in_proj_a: DenseTensorBinding,
    pub in_proj_b: DenseTensorBinding,
    pub conv1d: DenseTensorBinding,
    pub a_log: DenseTensorBinding,
    pub dt_bias: DenseTensorBinding,
    pub norm: DenseTensorBinding,
    pub out_proj: DenseTensorBinding,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseFullAttentionRolePlan {
    pub q_proj: DenseTensorBinding,
    pub k_proj: DenseTensorBinding,
    pub v_proj: DenseTensorBinding,
    pub o_proj: DenseTensorBinding,
    pub q_norm: DenseTensorBinding,
    pub k_norm: DenseTensorBinding,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DenseMixerRolePlan {
    Linear(Box<DenseLinearAttentionRolePlan>),
    Full(Box<DenseFullAttentionRolePlan>),
}

impl DenseMixerRolePlan {
    pub fn bindings(&self) -> Vec<&DenseTensorBinding> {
        match self {
            Self::Linear(plan) => vec![
                &plan.in_proj_qkv,
                &plan.in_proj_z,
                &plan.in_proj_a,
                &plan.in_proj_b,
                &plan.conv1d,
                &plan.a_log,
                &plan.dt_bias,
                &plan.norm,
                &plan.out_proj,
            ],
            Self::Full(plan) => vec![
                &plan.q_proj,
                &plan.k_proj,
                &plan.v_proj,
                &plan.o_proj,
                &plan.q_norm,
                &plan.k_norm,
            ],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseBlockRolePlan {
    pub block_index: usize,
    pub input_norm: DenseTensorBinding,
    pub mixer: DenseMixerRolePlan,
    pub post_attention_norm: DenseTensorBinding,
    pub gate: DenseTensorBinding,
    pub up: DenseTensorBinding,
    pub down: DenseTensorBinding,
}

impl DenseBlockRolePlan {
    pub fn bindings(&self) -> Vec<&DenseTensorBinding> {
        let mut bindings = Vec::with_capacity(14);
        bindings.push(&self.input_norm);
        bindings.extend(self.mixer.bindings());
        bindings.push(&self.post_attention_norm);
        bindings.push(&self.gate);
        bindings.push(&self.up);
        bindings.push(&self.down);
        bindings
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTensorRolePlan {
    pub family: crate::DenseFamily,
    pub tensor_namespace: DenseTensorNamespace,
    pub embedding: DenseTensorBinding,
    pub blocks: Vec<DenseBlockRolePlan>,
    pub final_norm: DenseTensorBinding,
    pub output_head: DenseTensorBinding,
    pub fingerprint_sha256: [u8; 32],
}

/// Verified scalar geometry needed by physical Qwen3.5-compatible backends.
/// Tensor identity and ordering remain in `DenseTensorRolePlan`; this contract
/// prevents every backend from reparsing model-config JSON independently.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35ModelGeometry {
    pub hidden: usize,
    pub vocabulary: usize,
    pub blocks: usize,
    pub ffn: usize,
    pub rms_epsilon: f32,
    pub linear_num_k_heads: usize,
    pub linear_num_v_heads: usize,
    pub linear_head_k_dim: usize,
    pub linear_head_v_dim: usize,
    pub linear_conv_kernel: usize,
    pub full_heads: usize,
    pub full_kv_heads: usize,
    pub full_head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
}

impl Qwen35ModelGeometry {
    pub fn bind_json(
        config: &Value,
        role_plan: &DenseTensorRolePlan,
    ) -> Result<Self, RolePlanError> {
        let fields = config
            .get("fields")
            .ok_or_else(|| RolePlanError::InvalidConfig("fields_missing".into()))?;
        let hidden = json_usize_any(
            fields,
            &["qwen3_6.embedding_length", "qwen35.embedding_length"],
        )?;
        let vocabulary = usize::try_from(declared_vocabulary_size(fields)?)
            .map_err(|_| RolePlanError::NumericOverflow("vocabulary_size"))?;
        let ffn = json_usize_any(
            fields,
            &["qwen3_6.feed_forward_length", "qwen35.feed_forward_length"],
        )?;
        let full_head_dim = json_usize_any(
            fields,
            &[
                "qwen3_6.attention.key_length",
                "qwen35.attention.key_length",
            ],
        )?;
        let full_value_dim = json_usize_any(
            fields,
            &[
                "qwen3_6.attention.value_length",
                "qwen35.attention.value_length",
            ],
        )?;
        if full_head_dim != full_value_dim {
            return Err(RolePlanError::InvalidConfig(format!(
                "attention_key_value_length_mismatch:{full_head_dim}!={full_value_dim}"
            )));
        }
        let geometry = Self {
            hidden,
            vocabulary,
            blocks: role_plan.blocks.len(),
            ffn,
            rms_epsilon: json_f32_any(
                fields,
                &[
                    "qwen3_6.attention.layer_norm_rms_epsilon",
                    "qwen35.attention.layer_norm_rms_epsilon",
                ],
            )?,
            linear_num_k_heads: json_usize_any(
                fields,
                &["qwen3_6.linear_num_key_heads", "qwen35.ssm.group_count"],
            )?,
            linear_num_v_heads: json_usize_any(
                fields,
                &[
                    "qwen3_6.linear_num_value_heads",
                    "qwen35.ssm.time_step_rank",
                ],
            )?,
            linear_head_k_dim: json_usize_any(
                fields,
                &["qwen3_6.linear_key_head_dim", "qwen35.ssm.state_size"],
            )?,
            linear_head_v_dim: json_usize_any(
                fields,
                &["qwen3_6.linear_value_head_dim", "qwen35.ssm.state_size"],
            )?,
            linear_conv_kernel: json_usize_any(
                fields,
                &["qwen3_6.linear_conv_kernel_dim", "qwen35.ssm.conv_kernel"],
            )?,
            full_heads: json_usize_any(
                fields,
                &[
                    "qwen3_6.attention.head_count",
                    "qwen35.attention.head_count",
                ],
            )?,
            full_kv_heads: json_usize_any(
                fields,
                &[
                    "qwen3_6.attention.head_count_kv",
                    "qwen35.attention.head_count_kv",
                ],
            )?,
            full_head_dim,
            rope_dim: json_usize_any(
                fields,
                &[
                    "qwen3_6.rope.dimension_count",
                    "qwen35.rope.dimension_count",
                ],
            )?,
            rope_theta: json_f32_any(fields, &["qwen3_6.rope.freq_base", "qwen35.rope.freq_base"])?,
        };
        if geometry.blocks == 0
            || geometry.rms_epsilon <= 0.0
            || geometry.rope_dim == 0
            || geometry.rope_dim > geometry.full_head_dim
            || geometry.rope_dim % 2 != 0
            || geometry.rope_theta <= 0.0
        {
            return Err(RolePlanError::InvalidConfig(
                "physical_geometry_out_of_range".into(),
            ));
        }
        Ok(geometry)
    }
}

impl DenseTensorRolePlan {
    pub fn bindings(&self) -> Vec<&DenseTensorBinding> {
        let mut bindings = Vec::with_capacity(
            3 + self
                .blocks
                .iter()
                .map(|block| block.bindings().len())
                .sum::<usize>(),
        );
        bindings.push(&self.embedding);
        for block in &self.blocks {
            bindings.extend(block.bindings());
        }
        bindings.push(&self.final_norm);
        bindings.push(&self.output_head);
        bindings
    }

    pub fn bind_json(
        config: &Value,
        tensor_map: &Value,
        block_count: usize,
    ) -> Result<Self, RolePlanError> {
        let fields = config
            .get("fields")
            .ok_or_else(|| RolePlanError::InvalidConfig("fields_missing".into()))?;
        let hidden_size = u32::try_from(json_u64_any(
            fields,
            &["qwen3_6.embedding_length", "qwen35.embedding_length"],
        )?)
        .map_err(|_| RolePlanError::NumericOverflow("hidden_size"))?;
        let vocabulary_size = u32::try_from(declared_vocabulary_size(fields)?)
            .map_err(|_| RolePlanError::NumericOverflow("vocabulary_size"))?;
        let layer_kinds = declared_layer_kinds(fields, block_count)?;
        let model_id = fields
            .get("general.model_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let tensor_namespace = DenseTensorNamespace::from_json(fields, tensor_map)?;
        let family = if tensor_namespace == DenseTensorNamespace::GgufQwen35CanonicalLowBit {
            crate::DenseFamily::Qwen35Hybrid
        } else if model_id.contains("qwen3_8") || model_id.contains("qwen3.8") {
            crate::DenseFamily::Qwen38ValidatedCompatible
        } else {
            crate::DenseFamily::Qwen36
        };
        let tensors = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| RolePlanError::InvalidConfig("tensors_missing".into()))?;
        let entries = tensors
            .iter()
            .map(parse_tensor_map_entry)
            .collect::<Result<Vec<_>, _>>()?;
        let plan = Self::bind_for_namespace(
            &DenseArchitecture {
                family,
                hidden_size,
                vocabulary_size,
                layer_kinds,
            },
            entries,
            tensor_namespace,
        )?;
        validate_declared_geometry(fields, &plan)?;
        Ok(plan)
    }

    pub fn bind(
        architecture: &DenseArchitecture,
        entries: impl IntoIterator<Item = DenseTensorMapEntry>,
    ) -> Result<Self, RolePlanError> {
        Self::bind_for_namespace(architecture, entries, DenseTensorNamespace::HfQwen36Native)
    }

    pub fn bind_for_namespace(
        architecture: &DenseArchitecture,
        entries: impl IntoIterator<Item = DenseTensorMapEntry>,
        tensor_namespace: DenseTensorNamespace,
    ) -> Result<Self, RolePlanError> {
        architecture
            .validate()
            .map_err(|_| RolePlanError::InvalidArchitecture)?;
        let mut index = BTreeMap::new();
        for entry in entries {
            if entry.name.is_empty() || entry.shape.is_empty() || entry.qtype.is_empty() {
                return Err(RolePlanError::InvalidTensorEntry(entry.name));
            }
            let duplicate_name = entry.name.clone();
            if index.insert(duplicate_name.clone(), entry).is_some() {
                return Err(RolePlanError::DuplicateTensor(duplicate_name));
            }
        }

        let mut next_slot = 1u64;
        let embedding = bind(
            &index,
            &mut next_slot,
            "embedding",
            global_name(
                tensor_namespace,
                "model.language_model.embed_tokens.weight",
                "token_embd.weight",
            ),
        )?;
        expect_matrix_shape(
            tensor_namespace,
            &embedding,
            architecture.vocabulary_size as usize,
            architecture.hidden_size as usize,
        )?;

        let mut blocks = Vec::with_capacity(architecture.layer_kinds.len());
        for (block_index, kind) in architecture.layer_kinds.iter().copied().enumerate() {
            let hf_prefix = format!("model.language_model.layers.{block_index}");
            let gguf_prefix = format!("blk.{block_index}");
            let block_name = |hf_suffix: &str, gguf_suffix: &str| match tensor_namespace {
                DenseTensorNamespace::HfQwen36Native => format!("{hf_prefix}.{hf_suffix}"),
                DenseTensorNamespace::GgufQwen35CanonicalLowBit => {
                    format!("{gguf_prefix}.{gguf_suffix}")
                }
            };
            let input_norm = bind(
                &index,
                &mut next_slot,
                "input_norm",
                &block_name("input_layernorm.weight", "attn_norm.weight"),
            )?;
            expect_shape(&input_norm, &[architecture.hidden_size as usize])?;
            let mixer = match kind {
                MixerKind::LinearAttention => {
                    DenseMixerRolePlan::Linear(Box::new(DenseLinearAttentionRolePlan {
                        in_proj_qkv: bind(
                            &index,
                            &mut next_slot,
                            "linear.in_proj_qkv",
                            &block_name("linear_attn.in_proj_qkv.weight", "attn_qkv.weight"),
                        )?,
                        in_proj_z: bind(
                            &index,
                            &mut next_slot,
                            "linear.in_proj_z",
                            &block_name("linear_attn.in_proj_z.weight", "attn_gate.weight"),
                        )?,
                        in_proj_a: bind(
                            &index,
                            &mut next_slot,
                            "linear.in_proj_a",
                            &block_name("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
                        )?,
                        in_proj_b: bind(
                            &index,
                            &mut next_slot,
                            "linear.in_proj_b",
                            &block_name("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
                        )?,
                        conv1d: bind(
                            &index,
                            &mut next_slot,
                            "linear.conv1d",
                            &block_name("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
                        )?,
                        a_log: bind(
                            &index,
                            &mut next_slot,
                            "linear.a_log",
                            &block_name("linear_attn.A_log", "ssm_a"),
                        )?,
                        dt_bias: bind(
                            &index,
                            &mut next_slot,
                            "linear.dt_bias",
                            &block_name("linear_attn.dt_bias", "ssm_dt.bias"),
                        )?,
                        norm: bind(
                            &index,
                            &mut next_slot,
                            "linear.norm",
                            &block_name("linear_attn.norm.weight", "ssm_norm.weight"),
                        )?,
                        out_proj: bind(
                            &index,
                            &mut next_slot,
                            "linear.out_proj",
                            &block_name("linear_attn.out_proj.weight", "ssm_out.weight"),
                        )?,
                    }))
                }
                MixerKind::FullAttention => {
                    DenseMixerRolePlan::Full(Box::new(DenseFullAttentionRolePlan {
                        q_proj: bind(
                            &index,
                            &mut next_slot,
                            "full.q_proj",
                            &block_name("self_attn.q_proj.weight", "attn_q.weight"),
                        )?,
                        k_proj: bind(
                            &index,
                            &mut next_slot,
                            "full.k_proj",
                            &block_name("self_attn.k_proj.weight", "attn_k.weight"),
                        )?,
                        v_proj: bind(
                            &index,
                            &mut next_slot,
                            "full.v_proj",
                            &block_name("self_attn.v_proj.weight", "attn_v.weight"),
                        )?,
                        o_proj: bind(
                            &index,
                            &mut next_slot,
                            "full.o_proj",
                            &block_name("self_attn.o_proj.weight", "attn_output.weight"),
                        )?,
                        q_norm: bind(
                            &index,
                            &mut next_slot,
                            "full.q_norm",
                            &block_name("self_attn.q_norm.weight", "attn_q_norm.weight"),
                        )?,
                        k_norm: bind(
                            &index,
                            &mut next_slot,
                            "full.k_norm",
                            &block_name("self_attn.k_norm.weight", "attn_k_norm.weight"),
                        )?,
                    }))
                }
            };
            let post_attention_norm = bind(
                &index,
                &mut next_slot,
                "post_attention_norm",
                &block_name(
                    "post_attention_layernorm.weight",
                    "post_attention_norm.weight",
                ),
            )?;
            expect_shape(&post_attention_norm, &[architecture.hidden_size as usize])?;
            let gate = bind(
                &index,
                &mut next_slot,
                "ffn.gate",
                &block_name("mlp.gate_proj.weight", "ffn_gate.weight"),
            )?;
            let up = bind(
                &index,
                &mut next_slot,
                "ffn.up",
                &block_name("mlp.up_proj.weight", "ffn_up.weight"),
            )?;
            let down = bind(
                &index,
                &mut next_slot,
                "ffn.down",
                &block_name("mlp.down_proj.weight", "ffn_down.weight"),
            )?;
            expect_ffn_shapes(
                tensor_namespace,
                architecture.hidden_size as usize,
                &gate,
                &up,
                &down,
            )?;
            blocks.push(DenseBlockRolePlan {
                block_index,
                input_norm,
                mixer,
                post_attention_norm,
                gate,
                up,
                down,
            });
        }

        let final_norm = bind(
            &index,
            &mut next_slot,
            "final_norm",
            global_name(
                tensor_namespace,
                "model.language_model.norm.weight",
                "output_norm.weight",
            ),
        )?;
        expect_shape(&final_norm, &[architecture.hidden_size as usize])?;
        let output_head = bind(
            &index,
            &mut next_slot,
            "output_head",
            global_name(tensor_namespace, "lm_head.weight", "output.weight"),
        )?;
        expect_matrix_shape(
            tensor_namespace,
            &output_head,
            architecture.vocabulary_size as usize,
            architecture.hidden_size as usize,
        )?;

        let mut plan = Self {
            family: architecture.family,
            tensor_namespace,
            embedding,
            blocks,
            final_norm,
            output_head,
            fingerprint_sha256: [0; 32],
        };
        plan.fingerprint_sha256 = fingerprint(&plan);
        Ok(plan)
    }

    pub fn role_count(&self) -> usize {
        3 + self
            .blocks
            .iter()
            .map(|block| block.bindings().len())
            .sum::<usize>()
    }

    pub fn source_slots(&self) -> DenseTokenSourceSlots {
        DenseTokenSourceSlots {
            embedding: self.embedding.plan_slot,
            blocks: self
                .blocks
                .iter()
                .map(|block| DenseBlockSourceSlots {
                    input_norm: block.input_norm.plan_slot,
                    mixer: block
                        .mixer
                        .bindings()
                        .into_iter()
                        .map(|binding| binding.plan_slot)
                        .collect(),
                    post_attention_norm: block.post_attention_norm.plan_slot,
                    gate: block.gate.plan_slot,
                    up: block.up.plan_slot,
                    down: block.down.plan_slot,
                })
                .collect(),
            final_norm: self.final_norm.plan_slot,
            output_head: self.output_head.plan_slot,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RolePlanError {
    InvalidArchitecture,
    InvalidConfig(String),
    UnsupportedTensorNamespace(String),
    NumericOverflow(&'static str),
    InvalidTensorEntry(String),
    DuplicateTensor(String),
    MissingTensor(String),
    ShapeMismatch {
        name: String,
        actual: Vec<usize>,
        expected: Vec<usize>,
    },
    FfnShapeMismatch {
        gate: Vec<usize>,
        up: Vec<usize>,
        down: Vec<usize>,
    },
    TensorByteMismatch {
        name: String,
        qtype: String,
        actual: u64,
        expected: u64,
    },
    InvalidQuantContract(String),
    SlotOverflow,
}

impl fmt::Display for RolePlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RolePlanError {}

fn json_u64(fields: &Value, name: &'static str) -> Result<u64, RolePlanError> {
    fields
        .get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| RolePlanError::InvalidConfig(format!("{name}_missing")))
}

fn json_u64_any(fields: &Value, names: &[&'static str]) -> Result<u64, RolePlanError> {
    names
        .iter()
        .find_map(|name| fields.get(*name).and_then(Value::as_u64))
        .ok_or_else(|| RolePlanError::InvalidConfig(format!("{}_missing", names.join("_or_"))))
}

fn optional_json_u64_any(
    fields: &Value,
    names: &[&'static str],
) -> Result<Option<u64>, RolePlanError> {
    for name in names {
        if let Some(value) = fields.get(*name) {
            return value
                .as_u64()
                .map(Some)
                .ok_or_else(|| RolePlanError::InvalidConfig(format!("{name}_invalid")));
        }
    }
    Ok(None)
}

fn json_usize_any(fields: &Value, names: &[&'static str]) -> Result<usize, RolePlanError> {
    usize::try_from(json_u64_any(fields, names)?)
        .map_err(|_| RolePlanError::NumericOverflow(names[0]))
}

fn json_f32_any(fields: &Value, names: &[&'static str]) -> Result<f32, RolePlanError> {
    let value = names
        .iter()
        .find_map(|name| fields.get(*name).and_then(Value::as_f64))
        .ok_or_else(|| RolePlanError::InvalidConfig(format!("{}_missing", names.join("_or_"))))?;
    if !value.is_finite() || value < f32::MIN as f64 || value > f32::MAX as f64 {
        return Err(RolePlanError::InvalidConfig(format!(
            "{}_out_of_range",
            names[0]
        )));
    }
    Ok(value as f32)
}

fn declared_vocabulary_size(fields: &Value) -> Result<u64, RolePlanError> {
    if let Some(value) = fields.get("qwen3_6.vocab_size").and_then(Value::as_u64) {
        return Ok(value);
    }
    fields
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .map(|tokens| tokens.len() as u64)
        .filter(|count| *count > 0)
        .ok_or_else(|| RolePlanError::InvalidConfig("vocabulary_size_missing".into()))
}

fn declared_layer_kinds(
    fields: &Value,
    block_count: usize,
) -> Result<Vec<MixerKind>, RolePlanError> {
    if block_count == 0 {
        return Err(RolePlanError::InvalidConfig(
            "block_count_out_of_range:0".into(),
        ));
    }
    if let Some(layer_types) = fields.get("qwen3_6.layer_types").and_then(Value::as_array) {
        if block_count > layer_types.len() {
            return Err(RolePlanError::InvalidConfig(format!(
                "block_count_out_of_range:{block_count}>{}",
                layer_types.len()
            )));
        }
        return layer_types[..block_count]
            .iter()
            .enumerate()
            .map(|(block, value)| match value.as_str().unwrap_or("") {
                "linear_attention" => Ok(MixerKind::LinearAttention),
                "full_attention" => Ok(MixerKind::FullAttention),
                other => Err(RolePlanError::InvalidConfig(format!(
                    "unknown_layer_type:b{block}:{other}"
                ))),
            })
            .collect();
    }
    let declared_blocks = json_usize(fields, "qwen35.block_count")?;
    let interval = json_usize(fields, "qwen35.full_attention_interval")?;
    if block_count > declared_blocks || interval == 0 {
        return Err(RolePlanError::InvalidConfig(format!(
            "qwen35_block_geometry:{block_count}>{declared_blocks}:interval={interval}"
        )));
    }
    Ok((0..block_count)
        .map(|block| {
            if (block + 1) % interval == 0 {
                MixerKind::FullAttention
            } else {
                MixerKind::LinearAttention
            }
        })
        .collect())
}

fn json_usize(fields: &Value, name: &'static str) -> Result<usize, RolePlanError> {
    usize::try_from(json_u64(fields, name)?).map_err(|_| RolePlanError::NumericOverflow(name))
}

fn parse_tensor_map_entry(entry: &Value) -> Result<DenseTensorMapEntry, RolePlanError> {
    let name = entry
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let shape_values = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| RolePlanError::InvalidTensorEntry(name.clone()))?;
    let shape = shape_values
        .iter()
        .map(|dimension| {
            dimension
                .as_u64()
                .ok_or_else(|| RolePlanError::InvalidTensorEntry(name.clone()))
                .and_then(|dimension| {
                    usize::try_from(dimension)
                        .map_err(|_| RolePlanError::NumericOverflow("tensor_dimension"))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let qtype = entry
        .get("ggml_type_name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let source_bytes = entry.get("n_bytes").and_then(Value::as_u64).unwrap_or(0);
    validate_tensor_encoding(entry, &name, &shape, &qtype, source_bytes)?;
    Ok(DenseTensorMapEntry {
        name,
        shape,
        qtype,
        source_bytes,
    })
}

fn validate_tensor_encoding(
    raw: &Value,
    name: &str,
    shape: &[usize],
    qtype: &str,
    source_bytes: u64,
) -> Result<(), RolePlanError> {
    if name.is_empty() || shape.is_empty() || qtype.is_empty() || source_bytes == 0 {
        return Err(RolePlanError::InvalidTensorEntry(name.into()));
    }
    let elements = shape.iter().try_fold(1u64, |product, dimension| {
        product
            .checked_mul(*dimension as u64)
            .ok_or(RolePlanError::NumericOverflow("tensor_element_count"))
    })?;
    let expected = if let Some(contract) = raw.get("ggml_quant_contract") {
        let block_elements = contract
            .get("block_elements")
            .and_then(Value::as_u64)
            .ok_or_else(|| RolePlanError::InvalidQuantContract(name.into()))?;
        let block_bytes = contract
            .get("block_bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| RolePlanError::InvalidQuantContract(name.into()))?;
        if block_elements == 0 || block_bytes == 0 || elements % block_elements != 0 {
            return Err(RolePlanError::InvalidQuantContract(name.into()));
        }
        Some(
            (elements / block_elements)
                .checked_mul(block_bytes)
                .ok_or(RolePlanError::NumericOverflow("quantized_tensor_bytes"))?,
        )
    } else {
        let bytes_per_element = match qtype {
            "F32" | "I32" => Some(4),
            "BF16" | "F16" => Some(2),
            "I8" | "U8" => Some(1),
            _ => None,
        };
        bytes_per_element
            .map(|bytes| {
                elements
                    .checked_mul(bytes)
                    .ok_or(RolePlanError::NumericOverflow("dense_tensor_bytes"))
            })
            .transpose()?
    };
    if let Some(expected) = expected {
        if source_bytes != expected {
            return Err(RolePlanError::TensorByteMismatch {
                name: name.into(),
                qtype: qtype.into(),
                actual: source_bytes,
                expected,
            });
        }
    }
    Ok(())
}

fn global_name<'a>(
    namespace: DenseTensorNamespace,
    hf_name: &'a str,
    gguf_name: &'a str,
) -> &'a str {
    match namespace {
        DenseTensorNamespace::HfQwen36Native => hf_name,
        DenseTensorNamespace::GgufQwen35CanonicalLowBit => gguf_name,
    }
}

fn bind(
    index: &BTreeMap<String, DenseTensorMapEntry>,
    next_slot: &mut u64,
    role: &'static str,
    name: &str,
) -> Result<DenseTensorBinding, RolePlanError> {
    let entry = index
        .get(name)
        .ok_or_else(|| RolePlanError::MissingTensor(name.to_string()))?;
    let plan_slot = *next_slot;
    *next_slot = next_slot
        .checked_add(1)
        .ok_or(RolePlanError::SlotOverflow)?;
    Ok(DenseTensorBinding {
        plan_slot,
        role,
        name: entry.name.clone(),
        mlf_relative_path: format!("{}_s000000.mlf", entry.name.replace('/', "_")),
        shape: entry.shape.clone(),
        qtype: entry.qtype.clone(),
        source_bytes: entry.source_bytes,
    })
}

fn expect_shape(binding: &DenseTensorBinding, expected: &[usize]) -> Result<(), RolePlanError> {
    if binding.shape != expected {
        return Err(RolePlanError::ShapeMismatch {
            name: binding.name.clone(),
            actual: binding.shape.clone(),
            expected: expected.to_vec(),
        });
    }
    Ok(())
}

fn matrix_shape(namespace: DenseTensorNamespace, output: usize, input: usize) -> [usize; 2] {
    match namespace {
        DenseTensorNamespace::HfQwen36Native => [output, input],
        DenseTensorNamespace::GgufQwen35CanonicalLowBit => [input, output],
    }
}

fn expect_matrix_shape(
    namespace: DenseTensorNamespace,
    binding: &DenseTensorBinding,
    output: usize,
    input: usize,
) -> Result<(), RolePlanError> {
    expect_shape(binding, &matrix_shape(namespace, output, input))
}

fn expect_ffn_shapes(
    namespace: DenseTensorNamespace,
    hidden: usize,
    gate: &DenseTensorBinding,
    up: &DenseTensorBinding,
    down: &DenseTensorBinding,
) -> Result<(), RolePlanError> {
    let valid = gate.shape.len() == 2
        && up.shape == gate.shape
        && match namespace {
            DenseTensorNamespace::HfQwen36Native => {
                gate.shape[1] == hidden && down.shape == [hidden, gate.shape[0]]
            }
            DenseTensorNamespace::GgufQwen35CanonicalLowBit => {
                gate.shape[0] == hidden && down.shape == [gate.shape[1], hidden]
            }
        };
    if !valid {
        return Err(RolePlanError::FfnShapeMismatch {
            gate: gate.shape.clone(),
            up: up.shape.clone(),
            down: down.shape.clone(),
        });
    }
    Ok(())
}

fn checked_product(left: usize, right: usize, label: &'static str) -> Result<usize, RolePlanError> {
    left.checked_mul(right)
        .ok_or(RolePlanError::NumericOverflow(label))
}

fn validate_declared_geometry(
    fields: &Value,
    plan: &DenseTensorRolePlan,
) -> Result<(), RolePlanError> {
    let hidden = json_usize_any(
        fields,
        &["qwen3_6.embedding_length", "qwen35.embedding_length"],
    )?;
    let vocabulary = usize::try_from(declared_vocabulary_size(fields)?)
        .map_err(|_| RolePlanError::NumericOverflow("vocabulary_size"))?;
    let ffn = json_usize_any(
        fields,
        &["qwen3_6.feed_forward_length", "qwen35.feed_forward_length"],
    )?;
    let attention_heads = json_usize_any(
        fields,
        &[
            "qwen3_6.attention.head_count",
            "qwen35.attention.head_count",
        ],
    )?;
    let attention_kv_heads = json_usize_any(
        fields,
        &[
            "qwen3_6.attention.head_count_kv",
            "qwen35.attention.head_count_kv",
        ],
    )?;
    let attention_key_length = json_usize_any(
        fields,
        &[
            "qwen3_6.attention.key_length",
            "qwen35.attention.key_length",
        ],
    )?;
    let attention_value_length = json_usize_any(
        fields,
        &[
            "qwen3_6.attention.value_length",
            "qwen35.attention.value_length",
        ],
    )?;
    let linear_key_heads = json_usize_any(
        fields,
        &["qwen3_6.linear_num_key_heads", "qwen35.ssm.group_count"],
    )?;
    let linear_value_heads = json_usize_any(
        fields,
        &[
            "qwen3_6.linear_num_value_heads",
            "qwen35.ssm.time_step_rank",
        ],
    )?;
    let linear_key_dim = json_usize_any(
        fields,
        &["qwen3_6.linear_key_head_dim", "qwen35.ssm.state_size"],
    )?;
    let linear_value_dim = json_usize_any(
        fields,
        &["qwen3_6.linear_value_head_dim", "qwen35.ssm.state_size"],
    )?;
    let derived_linear_inner =
        checked_product(linear_value_heads, linear_value_dim, "derived_linear_inner")?;
    let linear_inner =
        optional_json_u64_any(fields, &["qwen3_6.ssm_inner_size", "qwen35.ssm.inner_size"])?
            .map(|value| {
                usize::try_from(value).map_err(|_| RolePlanError::NumericOverflow("ssm_inner_size"))
            })
            .transpose()?
            .unwrap_or(derived_linear_inner);
    let convolution_width = json_usize_any(
        fields,
        &["qwen3_6.linear_conv_kernel_dim", "qwen35.ssm.conv_kernel"],
    )?;
    let gated_query = fields
        .get("qwen3_6.attn_output_gate")
        .and_then(Value::as_bool)
        .unwrap_or(plan.tensor_namespace == DenseTensorNamespace::GgufQwen35CanonicalLowBit);

    expect_matrix_shape(plan.tensor_namespace, &plan.embedding, vocabulary, hidden)?;
    expect_matrix_shape(plan.tensor_namespace, &plan.output_head, vocabulary, hidden)?;
    expect_shape(&plan.final_norm, &[hidden])?;

    let linear_key_width = checked_product(linear_key_heads, linear_key_dim, "linear_key_width")?;
    let linear_value_width =
        checked_product(linear_value_heads, linear_value_dim, "linear_value_width")?;
    let linear_qkv_width = linear_key_width
        .checked_mul(2)
        .and_then(|keys| keys.checked_add(linear_value_width))
        .ok_or(RolePlanError::NumericOverflow("linear_qkv_width"))?;
    let query_width = checked_product(
        attention_heads,
        attention_key_length,
        "attention_query_width",
    )?
    .checked_mul(if gated_query { 2 } else { 1 })
    .ok_or(RolePlanError::NumericOverflow(
        "gated_attention_query_width",
    ))?;
    let key_width = checked_product(
        attention_kv_heads,
        attention_key_length,
        "attention_key_width",
    )?;
    let value_width = checked_product(
        attention_kv_heads,
        attention_value_length,
        "attention_value_width",
    )?;
    let attention_output_width = checked_product(
        attention_heads,
        attention_value_length,
        "attention_output_width",
    )?;

    for block in &plan.blocks {
        expect_shape(&block.input_norm, &[hidden])?;
        expect_shape(&block.post_attention_norm, &[hidden])?;
        expect_matrix_shape(plan.tensor_namespace, &block.gate, ffn, hidden)?;
        expect_matrix_shape(plan.tensor_namespace, &block.up, ffn, hidden)?;
        expect_matrix_shape(plan.tensor_namespace, &block.down, hidden, ffn)?;
        match &block.mixer {
            DenseMixerRolePlan::Linear(linear) => {
                expect_matrix_shape(
                    plan.tensor_namespace,
                    &linear.in_proj_qkv,
                    linear_qkv_width,
                    hidden,
                )?;
                expect_matrix_shape(
                    plan.tensor_namespace,
                    &linear.in_proj_z,
                    linear_inner,
                    hidden,
                )?;
                expect_matrix_shape(
                    plan.tensor_namespace,
                    &linear.in_proj_a,
                    linear_value_heads,
                    hidden,
                )?;
                expect_matrix_shape(
                    plan.tensor_namespace,
                    &linear.in_proj_b,
                    linear_value_heads,
                    hidden,
                )?;
                let convolution_shape = match plan.tensor_namespace {
                    DenseTensorNamespace::HfQwen36Native => {
                        vec![linear_qkv_width, 1, convolution_width]
                    }
                    DenseTensorNamespace::GgufQwen35CanonicalLowBit => {
                        vec![convolution_width, linear_qkv_width]
                    }
                };
                expect_shape(&linear.conv1d, &convolution_shape)?;
                expect_shape(&linear.a_log, &[linear_value_heads])?;
                expect_shape(&linear.dt_bias, &[linear_value_heads])?;
                expect_shape(&linear.norm, &[linear_value_dim])?;
                expect_matrix_shape(
                    plan.tensor_namespace,
                    &linear.out_proj,
                    hidden,
                    linear_inner,
                )?;
            }
            DenseMixerRolePlan::Full(full) => {
                expect_matrix_shape(plan.tensor_namespace, &full.q_proj, query_width, hidden)?;
                expect_matrix_shape(plan.tensor_namespace, &full.k_proj, key_width, hidden)?;
                expect_matrix_shape(plan.tensor_namespace, &full.v_proj, value_width, hidden)?;
                expect_matrix_shape(
                    plan.tensor_namespace,
                    &full.o_proj,
                    hidden,
                    attention_output_width,
                )?;
                expect_shape(&full.q_norm, &[attention_key_length])?;
                expect_shape(&full.k_norm, &[attention_key_length])?;
            }
        }
    }
    Ok(())
}

fn family_id(family: crate::DenseFamily) -> &'static str {
    family.id()
}

fn fingerprint(plan: &DenseTensorRolePlan) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(ROLE_PLAN_DOMAIN);
    hasher.update(family_id(plan.family).as_bytes());
    hasher.update([0]);
    hasher.update(plan.tensor_namespace.id().as_bytes());
    hasher.update([0]);
    for binding in std::iter::once(&plan.embedding)
        .chain(plan.blocks.iter().flat_map(DenseBlockRolePlan::bindings))
        .chain([&plan.final_norm, &plan.output_head])
    {
        hasher.update(binding.plan_slot.to_le_bytes());
        hasher.update((binding.role.len() as u64).to_le_bytes());
        hasher.update(binding.role.as_bytes());
        hasher.update((binding.name.len() as u64).to_le_bytes());
        hasher.update(binding.name.as_bytes());
        hasher.update((binding.qtype.len() as u64).to_le_bytes());
        hasher.update(binding.qtype.as_bytes());
        hasher.update(binding.source_bytes.to_le_bytes());
        hasher.update((binding.shape.len() as u64).to_le_bytes());
        for dim in &binding.shape {
            hasher.update((*dim as u64).to_le_bytes());
        }
    }
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DenseFamily;
    use serde_json::json;

    fn entry(name: String, shape: Vec<usize>) -> DenseTensorMapEntry {
        DenseTensorMapEntry {
            name,
            source_bytes: shape.iter().product::<usize>() as u64 * 2,
            shape,
            qtype: "BF16".into(),
        }
    }

    fn entries() -> Vec<DenseTensorMapEntry> {
        let mut entries = vec![
            entry(
                "model.language_model.embed_tokens.weight".into(),
                vec![128, 16],
            ),
            entry("model.language_model.norm.weight".into(), vec![16]),
            entry("lm_head.weight".into(), vec![128, 16]),
        ];
        for (block, kind) in [MixerKind::LinearAttention, MixerKind::FullAttention]
            .into_iter()
            .enumerate()
        {
            let prefix = format!("model.language_model.layers.{block}");
            entries.extend([
                entry(format!("{prefix}.input_layernorm.weight"), vec![16]),
                entry(
                    format!("{prefix}.post_attention_layernorm.weight"),
                    vec![16],
                ),
                entry(format!("{prefix}.mlp.gate_proj.weight"), vec![32, 16]),
                entry(format!("{prefix}.mlp.up_proj.weight"), vec![32, 16]),
                entry(format!("{prefix}.mlp.down_proj.weight"), vec![16, 32]),
            ]);
            let suffixes: &[&str] = match kind {
                MixerKind::LinearAttention => &[
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.in_proj_a.weight",
                    "linear_attn.in_proj_b.weight",
                    "linear_attn.conv1d.weight",
                    "linear_attn.A_log",
                    "linear_attn.dt_bias",
                    "linear_attn.norm.weight",
                    "linear_attn.out_proj.weight",
                ],
                MixerKind::FullAttention => &[
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.o_proj.weight",
                    "self_attn.q_norm.weight",
                    "self_attn.k_norm.weight",
                ],
            };
            entries.extend(
                suffixes
                    .iter()
                    .map(|suffix| entry(format!("{prefix}.{suffix}"), vec![16, 16])),
            );
        }
        entries
    }

    fn architecture() -> DenseArchitecture {
        DenseArchitecture {
            family: DenseFamily::Qwen36,
            hidden_size: 16,
            vocabulary_size: 128,
            layer_kinds: vec![MixerKind::LinearAttention, MixerKind::FullAttention],
        }
    }

    fn gguf_entry(name: &str, shape: Vec<usize>) -> Value {
        let source_bytes = shape.iter().product::<usize>() as u64 * 4;
        json!({
            "name": name,
            "shape": shape,
            "ggml_type_name": "F32",
            "n_bytes": source_bytes,
        })
    }

    fn gguf_json() -> (Value, Value) {
        let config = json!({
            "fields": {
                "general.model_id": "prism_bonsai_synthetic",
                "runtime_tensor_namespace": "gguf_qwen35_canonical_low_bit",
                "qwen3_6.embedding_length": 16,
                "qwen3_6.vocab_size": 128,
                "qwen3_6.feed_forward_length": 32,
                "qwen3_6.layer_types": ["linear_attention", "full_attention"],
                "qwen3_6.attention.head_count": 2,
                "qwen3_6.attention.head_count_kv": 1,
                "qwen3_6.attention.key_length": 4,
                "qwen3_6.attention.value_length": 4,
                "qwen3_6.attention.layer_norm_rms_epsilon": 0.000001,
                "qwen3_6.attn_output_gate": true,
                "qwen3_6.linear_num_key_heads": 1,
                "qwen3_6.linear_num_value_heads": 2,
                "qwen3_6.linear_key_head_dim": 4,
                "qwen3_6.linear_value_head_dim": 4,
                "qwen3_6.ssm_inner_size": 8,
                "qwen3_6.linear_conv_kernel_dim": 3,
                "qwen3_6.rope.dimension_count": 4,
                "qwen3_6.rope.freq_base": 10000000.0,
            }
        });
        let mut tensors = vec![
            gguf_entry("token_embd.weight", vec![16, 128]),
            gguf_entry("output_norm.weight", vec![16]),
            gguf_entry("output.weight", vec![16, 128]),
            gguf_entry("blk.0.attn_norm.weight", vec![16]),
            gguf_entry("blk.0.attn_qkv.weight", vec![16, 16]),
            gguf_entry("blk.0.attn_gate.weight", vec![16, 8]),
            gguf_entry("blk.0.ssm_alpha.weight", vec![16, 2]),
            gguf_entry("blk.0.ssm_beta.weight", vec![16, 2]),
            gguf_entry("blk.0.ssm_conv1d.weight", vec![3, 16]),
            gguf_entry("blk.0.ssm_a", vec![2]),
            gguf_entry("blk.0.ssm_dt.bias", vec![2]),
            gguf_entry("blk.0.ssm_norm.weight", vec![4]),
            gguf_entry("blk.0.ssm_out.weight", vec![8, 16]),
            gguf_entry("blk.0.post_attention_norm.weight", vec![16]),
            gguf_entry("blk.0.ffn_gate.weight", vec![16, 32]),
            gguf_entry("blk.0.ffn_up.weight", vec![16, 32]),
            gguf_entry("blk.0.ffn_down.weight", vec![32, 16]),
            gguf_entry("blk.1.attn_norm.weight", vec![16]),
            gguf_entry("blk.1.attn_q.weight", vec![16, 16]),
            gguf_entry("blk.1.attn_k.weight", vec![16, 4]),
            gguf_entry("blk.1.attn_v.weight", vec![16, 4]),
            gguf_entry("blk.1.attn_output.weight", vec![8, 16]),
            gguf_entry("blk.1.attn_q_norm.weight", vec![4]),
            gguf_entry("blk.1.attn_k_norm.weight", vec![4]),
            gguf_entry("blk.1.post_attention_norm.weight", vec![16]),
            gguf_entry("blk.1.ffn_gate.weight", vec![16, 32]),
            gguf_entry("blk.1.ffn_up.weight", vec![16, 32]),
            gguf_entry("blk.1.ffn_down.weight", vec![32, 16]),
        ];
        tensors.sort_by_key(|entry| entry["name"].as_str().unwrap().to_string());
        let tensor_map = json!({
            "runtime_tensor_namespace": "gguf_qwen35_canonical_low_bit",
            "tensors": tensors,
        });
        (config, tensor_map)
    }

    #[test]
    fn binds_exact_roles_once_with_stable_slots_and_fingerprint() {
        let plan = DenseTensorRolePlan::bind(&architecture(), entries()).unwrap();
        assert_eq!(plan.role_count(), 28);
        assert_eq!(plan.embedding.plan_slot, 1);
        assert_eq!(plan.blocks[0].bindings().len(), 14);
        assert_eq!(plan.blocks[1].bindings().len(), 11);
        assert_ne!(plan.fingerprint_sha256, [0; 32]);
        let again = DenseTensorRolePlan::bind(&architecture(), entries()).unwrap();
        assert_eq!(plan.fingerprint_sha256, again.fingerprint_sha256);
        assert_eq!(plan.source_slots().blocks[0].input_norm, 2);
    }

    #[test]
    fn binds_gguf_qwen35_runtime_namespace_with_exact_orientation() {
        let (config, tensor_map) = gguf_json();
        let plan = DenseTensorRolePlan::bind_json(&config, &tensor_map, 2).unwrap();
        assert_eq!(plan.family, DenseFamily::Qwen35Hybrid);
        assert_eq!(
            plan.tensor_namespace,
            DenseTensorNamespace::GgufQwen35CanonicalLowBit
        );
        assert_eq!(plan.role_count(), 28);
        assert_eq!(plan.embedding.name, "token_embd.weight");
        assert_eq!(
            plan.embedding.mlf_relative_path,
            "token_embd.weight_s000000.mlf"
        );
        assert_eq!(plan.embedding.shape, vec![16, 128]);
        assert_eq!(plan.output_head.shape, vec![16, 128]);
        assert_eq!(plan.blocks[0].gate.shape, vec![16, 32]);
        assert_eq!(plan.blocks[0].down.shape, vec![32, 16]);
        assert_ne!(plan.fingerprint_sha256, [0; 32]);
        let geometry = Qwen35ModelGeometry::bind_json(&config, &plan).unwrap();
        assert_eq!(geometry.hidden, 16);
        assert_eq!(geometry.vocabulary, 128);
        assert_eq!(geometry.blocks, 2);
        assert_eq!(geometry.ffn, 32);
        assert_eq!(geometry.rope_dim, 4);
        assert_eq!(geometry.rope_theta, 10_000_000.0);

        let (mut legacy_config, tensor_map) = gguf_json();
        legacy_config["fields"]
            .as_object_mut()
            .unwrap()
            .remove("qwen3_6.ssm_inner_size");
        let legacy_plan = DenseTensorRolePlan::bind_json(&legacy_config, &tensor_map, 2).unwrap();
        assert_eq!(legacy_plan.fingerprint_sha256, plan.fingerprint_sha256);
    }

    #[test]
    fn gguf_namespace_geometry_and_byte_contracts_fail_closed() {
        let (config, mut tensor_map) = gguf_json();
        let embedding = tensor_map["tensors"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["name"] == "token_embd.weight")
            .unwrap();
        embedding["shape"] = json!([128, 16]);
        assert!(matches!(
            DenseTensorRolePlan::bind_json(&config, &tensor_map, 2),
            Err(RolePlanError::ShapeMismatch { .. })
        ));

        let (config, mut tensor_map) = gguf_json();
        tensor_map["tensors"][0]["n_bytes"] = json!(1);
        assert!(matches!(
            DenseTensorRolePlan::bind_json(&config, &tensor_map, 2),
            Err(RolePlanError::TensorByteMismatch { .. })
        ));

        let (mut config, tensor_map) = gguf_json();
        config["fields"]["runtime_tensor_namespace"] = json!("unknown_runtime_namespace");
        let mut tensor_map_without_namespace = tensor_map;
        tensor_map_without_namespace
            .as_object_mut()
            .unwrap()
            .remove("runtime_tensor_namespace");
        assert!(matches!(
            DenseTensorRolePlan::bind_json(&config, &tensor_map_without_namespace, 2),
            Err(RolePlanError::UnsupportedTensorNamespace(_))
        ));
    }

    #[test]
    fn missing_or_duplicate_required_tensor_fails_closed() {
        let mut missing = entries();
        missing.retain(|item| item.name != "model.language_model.layers.1.self_attn.k_proj.weight");
        assert!(matches!(
            DenseTensorRolePlan::bind(&architecture(), missing),
            Err(RolePlanError::MissingTensor(name)) if name.ends_with("self_attn.k_proj.weight")
        ));

        let mut duplicate = entries();
        duplicate.push(duplicate[0].clone());
        assert!(matches!(
            DenseTensorRolePlan::bind(&architecture(), duplicate),
            Err(RolePlanError::DuplicateTensor(_))
        ));
    }

    #[test]
    fn binds_real_qwen36_qwen38_and_bonsai_dense_maps() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model_config_root = root.join("memory/model_configs");
        if !model_config_root.is_dir() {
            // Public/module-only builds intentionally do not carry private
            // workspace model maps. Synthetic role binding remains covered
            // above; this integration check runs whenever fixtures exist.
            return;
        }
        let mut tested = 0usize;
        for model_id in [
            "qwen3_6_27b_safetensors_source",
            "qwen3_8_27b_safetensors_source",
            "prism_bonsai_27b_q1_0_g128",
        ] {
            let config_path = model_config_root.join(format!("{model_id}_model_config.json"));
            let tensor_map_path = model_config_root.join(format!("{model_id}_tensor_map.json"));
            if !config_path.is_file() || !tensor_map_path.is_file() {
                continue;
            }
            let config: Value =
                serde_json::from_slice(&std::fs::read(config_path).unwrap()).unwrap();
            let tensor_map: Value =
                serde_json::from_slice(&std::fs::read(tensor_map_path).unwrap()).unwrap();
            let plan = DenseTensorRolePlan::bind_json(&config, &tensor_map, 64).unwrap();
            assert_eq!(plan.blocks.len(), 64);
            assert_eq!(plan.role_count(), 851);
            let expected_matrix_shape = match plan.tensor_namespace {
                DenseTensorNamespace::HfQwen36Native => vec![248_320, 5_120],
                DenseTensorNamespace::GgufQwen35CanonicalLowBit => vec![5_120, 248_320],
            };
            assert_eq!(plan.embedding.shape, expected_matrix_shape);
            assert_eq!(plan.output_head.shape, plan.embedding.shape);
            assert_ne!(plan.fingerprint_sha256, [0; 32]);
            tested += 1;
        }
        assert!(tested >= 1);
    }
}
