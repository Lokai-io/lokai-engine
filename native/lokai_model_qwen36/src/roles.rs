use crate::{DenseArchitecture, DenseBlockSourceSlots, DenseTokenSourceSlots, MixerKind};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;

const ROLE_PLAN_DOMAIN: &[u8] = b"lokai.qwen36.dense.tensor-role-plan.v1\0";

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
    pub embedding: DenseTensorBinding,
    pub blocks: Vec<DenseBlockRolePlan>,
    pub final_norm: DenseTensorBinding,
    pub output_head: DenseTensorBinding,
    pub fingerprint_sha256: [u8; 32],
}

impl DenseTensorRolePlan {
    pub fn bind_json(
        config: &Value,
        tensor_map: &Value,
        block_count: usize,
    ) -> Result<Self, RolePlanError> {
        let fields = config
            .get("fields")
            .ok_or_else(|| RolePlanError::InvalidConfig("fields_missing".into()))?;
        let hidden_size = u32::try_from(json_u64(fields, "qwen3_6.embedding_length")?)
            .map_err(|_| RolePlanError::NumericOverflow("hidden_size"))?;
        let vocabulary_size = u32::try_from(json_u64(fields, "qwen3_6.vocab_size")?)
            .map_err(|_| RolePlanError::NumericOverflow("vocabulary_size"))?;
        let layer_types = fields
            .get("qwen3_6.layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| RolePlanError::InvalidConfig("layer_types_missing".into()))?;
        if block_count == 0 || block_count > layer_types.len() {
            return Err(RolePlanError::InvalidConfig(format!(
                "block_count_out_of_range:{block_count}>{}",
                layer_types.len()
            )));
        }
        let layer_kinds = layer_types[..block_count]
            .iter()
            .enumerate()
            .map(|(block, value)| match value.as_str().unwrap_or("") {
                "linear_attention" => Ok(MixerKind::LinearAttention),
                "full_attention" => Ok(MixerKind::FullAttention),
                other => Err(RolePlanError::InvalidConfig(format!(
                    "unknown_layer_type:b{block}:{other}"
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let model_id = fields
            .get("general.model_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let family = if model_id.contains("qwen3_8") || model_id.contains("qwen3.8") {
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
            .map(|entry| DenseTensorMapEntry {
                name: entry
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                shape: entry
                    .get("shape")
                    .and_then(Value::as_array)
                    .map(|shape| {
                        shape
                            .iter()
                            .filter_map(Value::as_u64)
                            .map(|dimension| dimension as usize)
                            .collect()
                    })
                    .unwrap_or_default(),
                qtype: entry
                    .get("ggml_type_name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                source_bytes: entry.get("n_bytes").and_then(Value::as_u64).unwrap_or(0),
            })
            .collect::<Vec<_>>();
        Self::bind(
            &DenseArchitecture {
                family,
                hidden_size,
                vocabulary_size,
                layer_kinds,
            },
            entries,
        )
    }

    pub fn bind(
        architecture: &DenseArchitecture,
        entries: impl IntoIterator<Item = DenseTensorMapEntry>,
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
            "model.language_model.embed_tokens.weight",
        )?;
        expect_shape(
            &embedding,
            &[
                architecture.vocabulary_size as usize,
                architecture.hidden_size as usize,
            ],
        )?;

        let mut blocks = Vec::with_capacity(architecture.layer_kinds.len());
        for (block_index, kind) in architecture.layer_kinds.iter().copied().enumerate() {
            let prefix = format!("model.language_model.layers.{block_index}");
            let input_norm = bind(
                &index,
                &mut next_slot,
                "input_norm",
                &format!("{prefix}.input_layernorm.weight"),
            )?;
            expect_shape(&input_norm, &[architecture.hidden_size as usize])?;
            let mixer = match kind {
                MixerKind::LinearAttention => {
                    DenseMixerRolePlan::Linear(Box::new(DenseLinearAttentionRolePlan {
                        in_proj_qkv: bind(
                            &index,
                            &mut next_slot,
                            "linear.in_proj_qkv",
                            &format!("{prefix}.linear_attn.in_proj_qkv.weight"),
                        )?,
                        in_proj_z: bind(
                            &index,
                            &mut next_slot,
                            "linear.in_proj_z",
                            &format!("{prefix}.linear_attn.in_proj_z.weight"),
                        )?,
                        in_proj_a: bind(
                            &index,
                            &mut next_slot,
                            "linear.in_proj_a",
                            &format!("{prefix}.linear_attn.in_proj_a.weight"),
                        )?,
                        in_proj_b: bind(
                            &index,
                            &mut next_slot,
                            "linear.in_proj_b",
                            &format!("{prefix}.linear_attn.in_proj_b.weight"),
                        )?,
                        conv1d: bind(
                            &index,
                            &mut next_slot,
                            "linear.conv1d",
                            &format!("{prefix}.linear_attn.conv1d.weight"),
                        )?,
                        a_log: bind(
                            &index,
                            &mut next_slot,
                            "linear.a_log",
                            &format!("{prefix}.linear_attn.A_log"),
                        )?,
                        dt_bias: bind(
                            &index,
                            &mut next_slot,
                            "linear.dt_bias",
                            &format!("{prefix}.linear_attn.dt_bias"),
                        )?,
                        norm: bind(
                            &index,
                            &mut next_slot,
                            "linear.norm",
                            &format!("{prefix}.linear_attn.norm.weight"),
                        )?,
                        out_proj: bind(
                            &index,
                            &mut next_slot,
                            "linear.out_proj",
                            &format!("{prefix}.linear_attn.out_proj.weight"),
                        )?,
                    }))
                }
                MixerKind::FullAttention => {
                    DenseMixerRolePlan::Full(Box::new(DenseFullAttentionRolePlan {
                        q_proj: bind(
                            &index,
                            &mut next_slot,
                            "full.q_proj",
                            &format!("{prefix}.self_attn.q_proj.weight"),
                        )?,
                        k_proj: bind(
                            &index,
                            &mut next_slot,
                            "full.k_proj",
                            &format!("{prefix}.self_attn.k_proj.weight"),
                        )?,
                        v_proj: bind(
                            &index,
                            &mut next_slot,
                            "full.v_proj",
                            &format!("{prefix}.self_attn.v_proj.weight"),
                        )?,
                        o_proj: bind(
                            &index,
                            &mut next_slot,
                            "full.o_proj",
                            &format!("{prefix}.self_attn.o_proj.weight"),
                        )?,
                        q_norm: bind(
                            &index,
                            &mut next_slot,
                            "full.q_norm",
                            &format!("{prefix}.self_attn.q_norm.weight"),
                        )?,
                        k_norm: bind(
                            &index,
                            &mut next_slot,
                            "full.k_norm",
                            &format!("{prefix}.self_attn.k_norm.weight"),
                        )?,
                    }))
                }
            };
            let post_attention_norm = bind(
                &index,
                &mut next_slot,
                "post_attention_norm",
                &format!("{prefix}.post_attention_layernorm.weight"),
            )?;
            expect_shape(&post_attention_norm, &[architecture.hidden_size as usize])?;
            let gate = bind(
                &index,
                &mut next_slot,
                "ffn.gate",
                &format!("{prefix}.mlp.gate_proj.weight"),
            )?;
            let up = bind(
                &index,
                &mut next_slot,
                "ffn.up",
                &format!("{prefix}.mlp.up_proj.weight"),
            )?;
            let down = bind(
                &index,
                &mut next_slot,
                "ffn.down",
                &format!("{prefix}.mlp.down_proj.weight"),
            )?;
            expect_ffn_shapes(architecture.hidden_size as usize, &gate, &up, &down)?;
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
            "model.language_model.norm.weight",
        )?;
        expect_shape(&final_norm, &[architecture.hidden_size as usize])?;
        let output_head = bind(&index, &mut next_slot, "output_head", "lm_head.weight")?;
        expect_shape(
            &output_head,
            &[
                architecture.vocabulary_size as usize,
                architecture.hidden_size as usize,
            ],
        )?;

        let mut plan = Self {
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

fn expect_ffn_shapes(
    hidden: usize,
    gate: &DenseTensorBinding,
    up: &DenseTensorBinding,
    down: &DenseTensorBinding,
) -> Result<(), RolePlanError> {
    let valid = gate.shape.len() == 2
        && up.shape == gate.shape
        && gate.shape[1] == hidden
        && down.shape == [hidden, gate.shape[0]];
    if !valid {
        return Err(RolePlanError::FfnShapeMismatch {
            gate: gate.shape.clone(),
            up: up.shape.clone(),
            down: down.shape.clone(),
        });
    }
    Ok(())
}

fn fingerprint(plan: &DenseTensorRolePlan) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(ROLE_PLAN_DOMAIN);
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
    fn binds_real_qwen36_and_qwen38_dense_maps() {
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
            assert_eq!(plan.embedding.shape, vec![248_320, 5_120]);
            assert_eq!(plan.output_head.shape, vec![248_320, 5_120]);
            assert_ne!(plan.fingerprint_sha256, [0; 32]);
            tested += 1;
        }
        assert!(tested >= 1);
    }
}
