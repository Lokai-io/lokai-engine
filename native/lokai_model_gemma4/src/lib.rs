//! Backend-neutral, monolith-free Gemma 4 execution components.

mod decoder_layer;
mod final_norm;
mod input_preparer;
mod output_head;
mod text_session;
mod text_stack;
mod vision;

pub use vision::Gemma4Image;

pub use decoder_layer::{
    gemma4_q8_projection_provider_id, Gemma4CpuDecoderLayer, Gemma4DecoderLayerCachedKvInput,
    Gemma4DecoderLayerCachedStep, Gemma4DecoderLayerCachedStepReceipt, Gemma4DecoderLayerError,
    Gemma4DecoderLayerForward, Gemma4DecoderLayerForwardReceipt, Gemma4DecoderLayerKvInput,
};
pub use final_norm::{Gemma4FinalNorm, Gemma4FinalNormError};
pub use input_preparer::{
    Gemma4InputPreparerError, Gemma4PreparedTextInputs, Gemma4TextInputPreparer,
};
pub use output_head::{
    parse_hidden_json, Gemma4OutputHead, Gemma4OutputHeadError, Gemma4OutputHeadTopKReceipt,
    GEMMA4_OUTPUT_HEAD_TOPK_SCHEMA_V1,
};
pub use text_session::{
    Gemma4CpuPreparedTextSession, Gemma4CpuTokenTextSession, Gemma4PreparedTextTopKReceipt,
    Gemma4TextSessionError, Gemma4TokenTextDecodeReceipt, Gemma4TokenTextTopKReceipt,
};
pub use text_stack::{
    Gemma4CpuTextStack, Gemma4LayerKvCache, Gemma4TextStackCachedStepReceipt, Gemma4TextStackError,
    Gemma4TextStackForward, Gemma4TextStackForwardReceipt,
};
