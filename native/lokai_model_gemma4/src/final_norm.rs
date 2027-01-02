use crate::decoder_layer::{rmsnorm_weighted, Bf16Tensor};
use serde_json::Value;
use std::fmt;
use std::fs;
use std::path::Path;

const MAX_BINDINGS_JSON_BYTES: u64 = 64 * 1024 * 1024;
const FINAL_NORM_ROLE: &str = "final_rms_norm";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4FinalNormError {
    message: String,
}

impl Gemma4FinalNormError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Gemma4FinalNormError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Gemma4FinalNormError {}

pub struct Gemma4FinalNorm {
    tensor: Bf16Tensor,
}

impl Gemma4FinalNorm {
    pub fn open(
        bindings_json_path: impl AsRef<Path>,
        pack_dir: impl AsRef<Path>,
    ) -> Result<Self, Gemma4FinalNormError> {
        let path = bindings_json_path.as_ref();
        let metadata = fs::metadata(path).map_err(|error| {
            Gemma4FinalNormError::new(format!("bindings_metadata_failed:{error}"))
        })?;
        if metadata.len() == 0 || metadata.len() > MAX_BINDINGS_JSON_BYTES {
            return Err(Gemma4FinalNormError::new(format!(
                "bindings_size_invalid:{}",
                metadata.len()
            )));
        }
        let raw = fs::read(path)
            .map_err(|error| Gemma4FinalNormError::new(format!("bindings_read_failed:{error}")))?;
        let bindings: Value = serde_json::from_slice(&raw)
            .map_err(|error| Gemma4FinalNormError::new(format!("bindings_json_failed:{error}")))?;
        Self::open_from_bindings(&bindings, pack_dir)
    }

    pub fn open_from_bindings(
        bindings: &Value,
        pack_dir: impl AsRef<Path>,
    ) -> Result<Self, Gemma4FinalNormError> {
        if !bindings
            .get("binding_loader_ok")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Gemma4FinalNormError::new(
                "gemma4_tensor_bindings_not_ok_for_final_norm",
            ));
        }
        let binding = bindings
            .get("root_bindings")
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4FinalNormError::new("root_bindings_missing"))?
            .iter()
            .find(|entry| entry.get("role").and_then(Value::as_str) == Some(FINAL_NORM_ROLE))
            .ok_or_else(|| Gemma4FinalNormError::new("final_rms_norm_binding_missing"))?;
        let tensor = binding
            .get("tensor")
            .ok_or_else(|| Gemma4FinalNormError::new("final_rms_norm_tensor_missing"))?;
        let pack_root = pack_dir
            .as_ref()
            .canonicalize()
            .map_err(|error| Gemma4FinalNormError::new(format!("pack_dir_open_failed:{error}")))?;
        let tensor = Bf16Tensor::open(&pack_root, tensor, FINAL_NORM_ROLE)
            .map_err(|error| Gemma4FinalNormError::new(error.to_string()))?;
        if tensor.shape.len() != 1 || tensor.shape[0] == 0 {
            return Err(Gemma4FinalNormError::new(format!(
                "final_rms_norm_expected_vector:{:?}",
                tensor.shape
            )));
        }
        Ok(Self { tensor })
    }

    pub fn hidden_size(&self) -> usize {
        self.tensor.shape[0]
    }

    pub fn retained_source_bytes(&self) -> usize {
        self.tensor.source_bytes
    }

    pub fn normalize_last(
        &self,
        hidden_flat: &[f32],
        seq_len: usize,
        rms_eps: f32,
    ) -> Result<Vec<f32>, Gemma4FinalNormError> {
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(Gemma4FinalNormError::new("rms_eps_must_be_positive_finite"));
        }
        let hidden_size = self.hidden_size();
        if seq_len == 0 || hidden_flat.len() != seq_len.saturating_mul(hidden_size) {
            return Err(Gemma4FinalNormError::new(format!(
                "final_norm_hidden_len_mismatch:{}!={}x{hidden_size}",
                hidden_flat.len(),
                seq_len
            )));
        }
        if hidden_flat.iter().any(|value| !value.is_finite()) {
            return Err(Gemma4FinalNormError::new(
                "final_norm_hidden_contains_non_finite_value",
            ));
        }
        let start = (seq_len - 1) * hidden_size;
        let weight = self
            .tensor
            .bf16_values(FINAL_NORM_ROLE)
            .map_err(|error| Gemma4FinalNormError::new(error.to_string()))?;
        Ok(rmsnorm_weighted(
            &hidden_flat[start..start + hidden_size],
            weight,
            rms_eps,
        ))
    }
}
