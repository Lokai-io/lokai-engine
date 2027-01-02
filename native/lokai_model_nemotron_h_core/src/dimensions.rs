//! Staged BF16 dimensions and tensor-family contract for Nemotron-H.

use std::fmt;

/// Required tensor families in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorFamily {
    Embedding,
    LmHead,
    Norm,
    MambaAlog,
    MambaD,
    MambaDtBias,
    MambaDepthwiseConv,
    MambaInProj,
    MambaOutProj,
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    MlpUp,
    MlpDown,
}

impl fmt::Display for TensorFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            TensorFamily::Embedding => "embedding",
            TensorFamily::LmHead => "lm_head",
            TensorFamily::Norm => "norm",
            TensorFamily::MambaAlog => "mamba_a_log",
            TensorFamily::MambaD => "mamba_d",
            TensorFamily::MambaDtBias => "mamba_dt_bias",
            TensorFamily::MambaDepthwiseConv => "mamba_depthwise_conv",
            TensorFamily::MambaInProj => "mamba_in_proj",
            TensorFamily::MambaOutProj => "mamba_out_proj",
            TensorFamily::AttnQ => "attn_q",
            TensorFamily::AttnK => "attn_k",
            TensorFamily::AttnV => "attn_v",
            TensorFamily::AttnO => "attn_o",
            TensorFamily::MlpUp => "mlp_up",
            TensorFamily::MlpDown => "mlp_down",
        };
        write!(f, "{}", s)
    }
}

/// Staged BF16 dimensions for the Nemotron-H planning contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bf16Dims {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub attention_head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub mamba_heads: usize,
    pub mamba_head_dim: usize,
    pub mamba_d_state: usize,
    pub mamba_groups: usize,
    pub mamba_d_conv: usize,
    pub mamba_expand: usize,
    pub mamba_chunk_size: usize,
    pub source_precision: &'static str,
}

impl Bf16Dims {
    pub fn canonical() -> Self {
        Self {
            hidden_size: 3136,
            num_layers: 42,
            num_attention_heads: 40,
            num_kv_heads: 8,
            attention_head_dim: 128,
            intermediate_size: 12544,
            vocab_size: 131072,
            mamba_heads: 96,
            mamba_head_dim: 80,
            mamba_d_state: 128,
            mamba_groups: 8,
            mamba_d_conv: 4,
            mamba_expand: 2,
            mamba_chunk_size: 256,
            source_precision: "bf16",
        }
    }
}

/// Required tensor families for the Nemotron-H contract.
pub const REQUIRED_FAMILIES: &[TensorFamily] = &[
    TensorFamily::Embedding,
    TensorFamily::LmHead,
    TensorFamily::Norm,
    TensorFamily::MambaAlog,
    TensorFamily::MambaD,
    TensorFamily::MambaDtBias,
    TensorFamily::MambaDepthwiseConv,
    TensorFamily::MambaInProj,
    TensorFamily::MambaOutProj,
    TensorFamily::AttnQ,
    TensorFamily::AttnK,
    TensorFamily::AttnV,
    TensorFamily::AttnO,
    TensorFamily::MlpUp,
    TensorFamily::MlpDown,
];

/// Validate that dimensions exactly match the canonical Nemotron-H descriptor.
pub fn validate_dimensions(d: &Bf16Dims) -> Result<(), String> {
    let c = Bf16Dims::canonical();
    if d.hidden_size != c.hidden_size {
        return Err(format!(
            "hidden_size must be {}, got {}",
            c.hidden_size, d.hidden_size
        ));
    }
    if d.num_layers != c.num_layers {
        return Err(format!(
            "num_layers must be {}, got {}",
            c.num_layers, d.num_layers
        ));
    }
    if d.num_attention_heads != c.num_attention_heads {
        return Err(format!(
            "num_attention_heads must be {}, got {}",
            c.num_attention_heads, d.num_attention_heads
        ));
    }
    if d.num_kv_heads != c.num_kv_heads {
        return Err(format!(
            "num_kv_heads must be {}, got {}",
            c.num_kv_heads, d.num_kv_heads
        ));
    }
    if d.attention_head_dim != c.attention_head_dim {
        return Err(format!(
            "attention_head_dim must be {}, got {}",
            c.attention_head_dim, d.attention_head_dim
        ));
    }
    if d.intermediate_size != c.intermediate_size {
        return Err(format!(
            "intermediate_size must be {}, got {}",
            c.intermediate_size, d.intermediate_size
        ));
    }
    if d.vocab_size != c.vocab_size {
        return Err(format!(
            "vocab_size must be {}, got {}",
            c.vocab_size, d.vocab_size
        ));
    }
    if d.mamba_heads != c.mamba_heads {
        return Err(format!(
            "mamba_heads must be {}, got {}",
            c.mamba_heads, d.mamba_heads
        ));
    }
    if d.mamba_head_dim != c.mamba_head_dim {
        return Err(format!(
            "mamba_head_dim must be {}, got {}",
            c.mamba_head_dim, d.mamba_head_dim
        ));
    }
    if d.mamba_d_state != c.mamba_d_state {
        return Err(format!(
            "mamba_d_state must be {}, got {}",
            c.mamba_d_state, d.mamba_d_state
        ));
    }
    if d.mamba_groups != c.mamba_groups {
        return Err(format!(
            "mamba_groups must be {}, got {}",
            c.mamba_groups, d.mamba_groups
        ));
    }
    if d.mamba_d_conv != c.mamba_d_conv {
        return Err(format!(
            "mamba_d_conv must be {}, got {}",
            c.mamba_d_conv, d.mamba_d_conv
        ));
    }
    if d.mamba_expand != c.mamba_expand {
        return Err(format!(
            "mamba_expand must be {}, got {}",
            c.mamba_expand, d.mamba_expand
        ));
    }
    if d.mamba_chunk_size != c.mamba_chunk_size {
        return Err(format!(
            "mamba_chunk_size must be {}, got {}",
            c.mamba_chunk_size, d.mamba_chunk_size
        ));
    }
    if d.source_precision != c.source_precision {
        return Err(format!(
            "source_precision must be {}, got {}",
            c.source_precision, d.source_precision
        ));
    }
    Ok(())
}
