//! Backend-neutral mutable state for Qwen3.5-compatible physical bodies.

use std::sync::Arc;

#[derive(Clone)]
pub struct Qwen3NextLinearStaticInputs {
    pub conv_channel_by_kernel: Arc<[f32]>,
    pub a_log: Arc<[f32]>,
    pub dt_bias: Arc<[f32]>,
    pub linear_norm: Arc<[f32]>,
}

#[derive(Clone)]
pub struct Qwen3NextLinearStepCache {
    pub conv_tail: Vec<f32>,
    pub state: Vec<f32>,
    pub rows: usize,
    pub static_inputs: Option<Qwen3NextLinearStaticInputs>,
}

#[derive(Clone)]
pub struct Qwen3NextFullAttentionCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub rows: usize,
}

#[derive(Clone)]
pub enum Qwen3NextLayerCache {
    Linear(Qwen3NextLinearStepCache),
    Full(Qwen3NextFullAttentionCache),
}

impl Qwen3NextLayerCache {
    pub const fn rows(&self) -> usize {
        match self {
            Self::Linear(cache) => cache.rows,
            Self::Full(cache) => cache.rows,
        }
    }
}
