//! Source-config normalization for the existing hybrid text operators.
//!
//! A binding describes shapes and source semantics, not backend qualification.

use lokai_conditional_memory::ExactNgramSpec;
use lokai_model_qwen4_exp_core::executor::{AttentionKind, Qwen4ExpTopology};
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct NativeTextArchitecture {
    pub topology: Qwen4ExpTopology,
    pub ple_spec: ExactNgramSpec,
    pub ple_shard_count: usize,
    pub mtp_layer_kinds: Vec<AttentionKind>,
    pub source_maximum_context_rows: usize,
    pub config_defaulted_fields: Vec<&'static str>,
}

fn integer(value: &Value, field: &str) -> Result<usize, String> {
    value.get(field).and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| format!("qwen4exp_source_config_integer:{field}"))
}

fn real(value: &Value, field: &str) -> Result<f64, String> {
    value.get(field).and_then(Value::as_f64)
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("qwen4exp_source_config_real:{field}"))
}

fn kinds(value: &Value, layers: usize) -> Result<Vec<AttentionKind>, String> {
    let rows = value.as_array()
        .ok_or_else(|| "qwen4exp_source_config_layer_types".to_owned())?;
    if rows.len() != layers || layers == 0 {
        return Err("qwen4exp_source_config_layer_count".to_owned());
    }
    rows.iter().map(|value| match value.as_str() {
        Some("linear_attention") => Ok(AttentionKind::Linear),
        Some("full_attention" | "indexed_attention") => Ok(AttentionKind::Indexed),
        _ => Err(format!("qwen4exp_source_config_operator:{value}")),
    }).collect()
}

impl NativeTextArchitecture {
    pub fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let root: Value = serde_json::from_slice(bytes)
            .map_err(|error| format!("qwen4exp_source_config_json:{error}"))?;
        Self::from_value(&root)
    }

    pub fn from_value(root: &Value) -> Result<Self, String> {
        let text = root.get("text_config").unwrap_or(root);
        if !text.is_object() {
            return Err("qwen4exp_source_config_text_object".to_owned());
        }
        if !matches!(text.get("model_type").and_then(Value::as_str),
                     Some("qwen4_moe_text" | "qwen4_moe")) {
            return Err("qwen4exp_source_config_family".to_owned());
        }
        for (field, expected) in [("hidden_act", "silu"), ("output_gate_type", "sigmoid")] {
            if text.get(field).and_then(Value::as_str) != Some(expected) {
                return Err(format!("qwen4exp_source_config_operator:{field}"));
            }
        }
        for field in ["attention_bias", "tie_word_embeddings"] {
            if text.get(field).and_then(Value::as_bool) != Some(false) {
                return Err(format!("qwen4exp_source_config_operator:{field}"));
            }
        }
        let hidden = integer(text, "hidden_size")?;
        let intermediate = integer(text, "moe_intermediate_size")?;
        if integer(text, "shared_expert_intermediate_size")? != intermediate {
            return Err("qwen4exp_source_config_shared_expert_width_not_implemented".to_owned());
        }
        if integer(text, "indexer_kv_heads")? != 1 {
            return Err("qwen4exp_source_config_indexer_key_heads_not_implemented".to_owned());
        }
        let layers = integer(text, "num_hidden_layers")?;
        let layer_kinds = kinds(&text["layer_types"], layers)?;
        let raw_ple = text["ple_layer_ids"].as_array()
            .ok_or_else(|| "qwen4exp_source_config_ple_layers".to_owned())?;
        if raw_ple.len() != 1 {
            return Err("qwen4exp_source_config_single_ple_source_required".to_owned());
        }
        let source_layer = raw_ple[0].as_u64().and_then(|v| usize::try_from(v).ok())
            .filter(|v| *v > 0 && *v <= layers)
            .ok_or_else(|| "qwen4exp_source_config_one_based_ple_layer".to_owned())?;
        // HF config ids are one-based; tensor names and the executor are not.
        let ple_layer = source_layer - 1;
        if layer_kinds[ple_layer] != AttentionKind::Linear {
            return Err("qwen4exp_source_config_ple_requires_linear_layer".to_owned());
        }
        let vocab_size = integer(text, "vocab_size")?;
        let eos = text.get("eos_token_id").ok_or("qwen4exp_source_config_eos_missing")?;
        let eos = eos.as_array().and_then(|values| values.first()).unwrap_or(eos);
        let eos = eos.as_u64().and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| "qwen4exp_source_config_eos_invalid".to_owned())?;
        let mut defaults = Vec::new();
        let seed = match text.get("seed") {
            None => { defaults.push("seed=1234"); 1234 },
            Some(value) => value.as_u64().ok_or("qwen4exp_source_config_seed_invalid")?,
        };
        let normalize = match text.get("norm_topk_prob") {
            None => { defaults.push("norm_topk_prob=true"); true },
            Some(value) => value.as_bool().ok_or("qwen4exp_source_config_norm_topk_prob_invalid")?,
        };
        let ngram_size = integer(text, "ngram_size")?;
        let heads_per_ngram = integer(text, "heads_per_ngram")?;
        let ple_spec = ExactNgramSpec::qwen4_exp(
            vocab_size as u64, ngram_size, heads_per_ngram,
            integer(text, "ngram_vocab_size_base")? as u64,
            integer(text, "make_ngram_vocab_size_divisible_by")? as u64,
            seed, eos, 0,
        ).map_err(|error| format!("qwen4exp_source_config_ngram:{error}"))?;
        let ple_shard_count = integer(text, "split_ngram_parts")?;
        let rows = usize::try_from(ple_spec.padded_row_count())
            .map_err(|_| "qwen4exp_source_config_ple_rows_overflow")?;
        if ple_shard_count == 0 || rows % ple_shard_count != 0 {
            return Err("qwen4exp_source_config_ple_shard_rows".to_owned());
        }
        let rope = &text["rope_parameters"];
        if rope.get("rope_type").and_then(Value::as_str) != Some("default") {
            return Err("qwen4exp_source_config_rope_not_implemented".to_owned());
        }
        let head_dim = integer(text, "head_dim")?;
        let rotary = head_dim as f64 * real(rope, "partial_rotary_factor")?;
        if rotary <= 0.0 || rotary.fract() != 0.0 || rotary > head_dim as f64 {
            return Err("qwen4exp_source_config_rotary_dimension".to_owned());
        }
        let mtp_layers = text.get("num_mtp_layers").map(|_| integer(text, "num_mtp_layers"))
            .or_else(|| text.get("mtp_num_hidden_layers").map(|_| integer(text, "mtp_num_hidden_layers")))
            .transpose()?.unwrap_or(0);
        if let Some(nested) = text.get("mtp").and_then(|m| m.get("num_hidden_layers")) {
            if nested.as_u64() != Some(mtp_layers as u64) {
                return Err("qwen4exp_source_config_mtp_count_conflict".to_owned());
            }
        }
        let mtp_layer_kinds = if mtp_layers == 0 { Vec::new() } else {
            kinds(text.get("mtp_layer_types").unwrap_or(&text["mtp"]["layer_types"]), mtp_layers)?
        };
        let topology = Qwen4ExpTopology {
            hidden_size: hidden, vocab_size,
            hc_count: integer(text, "hc_count")?, hc_low_rank: integer(text, "hc_lowrank")?,
            layer_kinds, ple_layer_ids: vec![ple_layer],
            ple_embedding_dim: integer(text, "ple_embed_dim")?, ple_ngram_size: ngram_size,
            ple_heads_per_ngram: heads_per_ngram, ple_table_rows: rows,
            ple_conv_kernel: integer(text, "ple_conv_kernel_size")?, ple_conv_dilation: ngram_size,
            linear_num_key_heads: integer(text, "linear_num_key_heads")?,
            linear_num_value_heads: integer(text, "linear_num_value_heads")?,
            linear_key_head_dim: integer(text, "linear_key_head_dim")?,
            linear_value_head_dim: integer(text, "linear_value_head_dim")?,
            linear_conv_kernel: integer(text, "linear_conv_kernel_dim")?,
            full_num_attention_heads: integer(text, "num_attention_heads")?,
            full_num_key_value_heads: integer(text, "num_key_value_heads")?, full_head_dim: head_dim,
            index_num_attention_heads: integer(text, "indexer_n_heads")?,
            index_head_dim: integer(text, "indexer_head_dim")?,
            index_compression_ratio: integer(text, "indexer_compress_ratio")?,
            index_token_budget: integer(text, "indexer_budget")?,
            rotary_dim: rotary as usize, rope_theta: real(rope, "rope_theta")? as f32,
            expert_count: integer(text, "num_experts")?, experts_per_token: integer(text, "num_experts_per_tok")?,
            expert_intermediate_size: intermediate, normalize_expert_weights: normalize,
            rms_norm_eps: real(text, "rms_norm_eps")? as f32,
            expert_catalog_layer_offset: 0,
            expert_catalog_layer_count: layers.checked_add(mtp_layers).ok_or("qwen4exp_source_config_layer_overflow")?,
        };
        topology.validate().map_err(|e| format!("qwen4exp_source_config_topology:{e}"))?;
        Ok(Self { topology, ple_spec, ple_shard_count, mtp_layer_kinds,
                  source_maximum_context_rows: integer(text, "max_position_embeddings")?,
                  config_defaulted_fields: defaults })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn released() -> Value {
        serde_json::from_str(include_str!("../../../projects/lokai_runtime_checks/fixtures/qwen4_35b_a3b_config.json")).unwrap()
    }
    #[test]
    fn released_geometry_normalizes_source_layer_ids() {
        let architecture = NativeTextArchitecture::from_value(&released()).unwrap();
        let t = &architecture.topology;
        assert_eq!((t.hidden_size, t.layer_kinds.len(), t.expert_count, t.experts_per_token), (2048, 40, 256, 8));
        assert_eq!(t.ple_layer_ids, [1]);
        assert_eq!((t.hc_low_rank, t.full_num_attention_heads, t.linear_num_value_heads), (256, 16, 32));
        assert_eq!(t.ple_conv_dilation, 3);
        assert_eq!(architecture.ple_shard_count, 128);
        assert_eq!(architecture.mtp_layer_kinds, [AttentionKind::Indexed]);
        assert_eq!(architecture.source_maximum_context_rows, 1048576);
        assert_eq!(architecture.ple_spec.head_count(), 16);
    }
    #[test]
    fn older_dimensions_use_the_same_binding_code() {
        let mut v = released(); let c = &mut v["text_config"];
        for (k, n) in [("hidden_size", 2560), ("num_hidden_layers", 48), ("num_experts", 512),
                       ("num_experts_per_tok", 10), ("hc_lowrank", 320), ("num_attention_heads", 24),
                       ("linear_num_value_heads", 48), ("moe_intermediate_size", 640),
                       ("shared_expert_intermediate_size", 640), ("ple_embed_dim", 2560),
                       ("ngram_vocab_size_base", 20_000_000), ("make_ngram_vocab_size_divisible_by", 128)] {
            c[k] = n.into();
        }
        c["layer_types"] = serde_json::json!((0..48).map(|i| if (i+1)%4==0 {"full_attention"} else {"linear_attention"}).collect::<Vec<_>>());
        assert_eq!(NativeTextArchitecture::from_value(&v).unwrap().topology, Qwen4ExpTopology::qwen38_flash_next());
    }
    #[test]
    fn unsupported_semantics_do_not_silently_become_old_geometry() {
        for (field, value) in [("hidden_size", serde_json::json!(true)),
                               ("output_gate_type", serde_json::json!("silu")),
                               ("ple_layer_ids", serde_json::json!([0])),
                               ("ple_layer_ids", serde_json::json!([4])),
                               ("shared_expert_intermediate_size", serde_json::json!(1024)),
                               ("layer_types", serde_json::json!(["unknown_attention"]))] {
            let mut v = released(); v["text_config"][field] = value;
            assert!(NativeTextArchitecture::from_value(&v).is_err(), "{field}");
        }
    }
}
