//! Deterministic manifest construction for the Nemotron-H planning contract.

use crate::dimensions::{Bf16Dims, TensorFamily, REQUIRED_FAMILIES};
use crate::pattern::{LayerKind, LayerPattern};
use serde_json::{json, Value};

/// A single entry in the planning manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct ManifestEntry {
    pub layer_index: usize,
    pub kind: LayerKind,
    pub tensor_families: Vec<TensorFamily>,
}

/// Build a deterministic JSON manifest from the pattern and dimensions.
pub fn build_manifest(pattern: &LayerPattern, dims: &Bf16Dims) -> Result<Value, String> {
    let mut entries = Vec::with_capacity(pattern.len());
    for (i, kind) in pattern.layers.iter().enumerate() {
        let families = families_for_kind(kind);
        entries.push(ManifestEntry {
            layer_index: i,
            kind: *kind,
            tensor_families: families,
        });
    }

    let families_json: Vec<Value> = REQUIRED_FAMILIES
        .iter()
        .map(|f| json!(f.to_string()))
        .collect();

    let entries_json: Vec<Value> = entries
        .iter()
        .map(|e| {
            json!({
                "layer_index": e.layer_index,
                "kind": e.kind.to_string(),
                "tensor_families": e.tensor_families.iter().map(|f| f.to_string()).collect::<Vec<_>>(),
            })
        })
        .collect();

    let manifest = json!({
        "model": "nemotron-h",
        "planning_only": true,
        "no_token_loop": true,
        "no_backend_executor": true,
        "no_native_warden": true,
        "no_device_token_state": true,
        "no_q8": true,
        "no_executable": true,
        "no_promotion": true,
        "source_precision": dims.source_precision,
        "hidden_size": dims.hidden_size,
        "num_layers": dims.num_layers,
        "num_attention_heads": dims.num_attention_heads,
        "num_kv_heads": dims.num_kv_heads,
        "attention_head_dim": dims.attention_head_dim,
        "intermediate_size": dims.intermediate_size,
        "vocab_size": dims.vocab_size,
        "mamba_heads": dims.mamba_heads,
        "mamba_head_dim": dims.mamba_head_dim,
        "mamba_d_state": dims.mamba_d_state,
        "mamba_groups": dims.mamba_groups,
        "mamba_d_conv": dims.mamba_d_conv,
        "mamba_expand": dims.mamba_expand,
        "mamba_chunk_size": dims.mamba_chunk_size,
        "required_tensor_families": families_json,
        "layers": entries_json,
    });

    Ok(manifest)
}

fn families_for_kind(kind: &LayerKind) -> Vec<TensorFamily> {
    match kind {
        LayerKind::Mamba2 => vec![
            TensorFamily::MambaAlog,
            TensorFamily::MambaD,
            TensorFamily::MambaDtBias,
            TensorFamily::MambaDepthwiseConv,
            TensorFamily::MambaInProj,
            TensorFamily::MambaOutProj,
            TensorFamily::Norm,
        ],
        LayerKind::Attention => vec![
            TensorFamily::AttnQ,
            TensorFamily::AttnK,
            TensorFamily::AttnV,
            TensorFamily::AttnO,
            TensorFamily::Norm,
        ],
        LayerKind::Mlp => vec![
            TensorFamily::MlpUp,
            TensorFamily::MlpDown,
            TensorFamily::Norm,
        ],
    }
}
