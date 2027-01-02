use lokai_runtime_core::parse_mlf_header_bytes;
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::Value;
use std::cmp::Ordering;
use std::fmt;
use std::fs::{self, File};
use std::path::Path;
use std::time::Instant;

pub const GEMMA4_OUTPUT_HEAD_TOPK_SCHEMA_V1: &str =
    "lokai.gemma4_native_text_output_head_topk_from_hidden.v1";
const OUTPUT_ROLE: &str = "token_embedding_and_tied_output";
const MAX_BINDINGS_JSON_BYTES: u64 = 64 * 1024 * 1024;
const BF16_MLF_DTYPE: u8 = 1;
const BF16_BYTES: usize = 2;

pub struct Gemma4OutputHead {
    bindings_json_path: String,
    pack_dir: String,
    tensor_name: String,
    mlf_path: String,
    source_dtype: String,
    mlf_dtype: String,
    vocab_size: usize,
    hidden_size: usize,
    payload_start: usize,
    mapped: Mmap,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4OutputHeadTopKReceipt {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_scope: &'static str,
    pub execution_owner: &'static str,
    pub bindings_json_path: String,
    pub pack_dir: String,
    pub tensor_name: String,
    pub mlf_path: String,
    pub source_dtype: String,
    pub mlf_dtype: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub top_k: usize,
    pub chunk_rows: usize,
    pub chunks: usize,
    pub ids: Vec<usize>,
    pub values: Vec<f32>,
    pub last_position_only: bool,
    pub post_softcap: bool,
    pub softcap: f32,
    pub elapsed_ms: f64,
    pub persistent_mmap_source: bool,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
    pub notes: [&'static str; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4OutputHeadError {
    message: String,
}

impl Gemma4OutputHeadError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Gemma4OutputHeadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Gemma4OutputHeadError {}

impl Gemma4OutputHead {
    pub fn open(
        bindings_json_path: impl AsRef<Path>,
        pack_dir: impl AsRef<Path>,
    ) -> Result<Self, Gemma4OutputHeadError> {
        let bindings_json_path = bindings_json_path.as_ref();
        let binding_metadata = fs::metadata(bindings_json_path).map_err(|error| {
            Gemma4OutputHeadError::new(format!("bindings_metadata_failed:{error}"))
        })?;
        if binding_metadata.len() == 0 || binding_metadata.len() > MAX_BINDINGS_JSON_BYTES {
            return Err(Gemma4OutputHeadError::new(format!(
                "bindings_size_invalid:{}",
                binding_metadata.len()
            )));
        }
        let bindings_raw = fs::read(bindings_json_path)
            .map_err(|error| Gemma4OutputHeadError::new(format!("bindings_read_failed:{error}")))?;
        let bindings: Value = serde_json::from_slice(&bindings_raw)
            .map_err(|error| Gemma4OutputHeadError::new(format!("bindings_json_failed:{error}")))?;
        Self::open_from_bindings(
            &bindings,
            bindings_json_path.to_string_lossy().to_string(),
            pack_dir,
        )
    }

    pub fn open_from_bindings(
        bindings: &Value,
        bindings_label: impl Into<String>,
        pack_dir: impl AsRef<Path>,
    ) -> Result<Self, Gemma4OutputHeadError> {
        let bindings_json_path = bindings_label.into();
        if !bindings
            .get("binding_loader_ok")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Gemma4OutputHeadError::new(
                "gemma4_tensor_bindings_not_ok_for_output_head_topk",
            ));
        }

        let output_binding = bindings
            .get("root_bindings")
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4OutputHeadError::new("root_bindings_missing"))?
            .iter()
            .find(|entry| entry.get("role").and_then(Value::as_str) == Some(OUTPUT_ROLE))
            .ok_or_else(|| {
                Gemma4OutputHeadError::new("token_embedding_and_tied_output_binding_missing")
            })?;
        let tensor = output_binding
            .get("tensor")
            .and_then(Value::as_object)
            .ok_or_else(|| Gemma4OutputHeadError::new("output_head_tensor_entry_missing"))?;
        let tensor_name = tensor
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| output_binding.get("name").and_then(Value::as_str))
            .ok_or_else(|| Gemma4OutputHeadError::new("output_head_tensor_name_missing"))?;
        validate_tensor_name(tensor_name)?;

        let shape = json_u64_array(tensor.get("shape"), "output_head_tensor_shape")?;
        if shape.len() != 2 {
            return Err(Gemma4OutputHeadError::new(format!(
                "output_head_expected_rank2:{shape:?}"
            )));
        }
        let vocab_size = usize::try_from(shape[0])
            .map_err(|_| Gemma4OutputHeadError::new("vocab_size_overflow"))?;
        let hidden_size = usize::try_from(shape[1])
            .map_err(|_| Gemma4OutputHeadError::new("hidden_size_overflow"))?;
        if vocab_size == 0 || hidden_size == 0 {
            return Err(Gemma4OutputHeadError::new(
                "output_head_shape_has_zero_dimension",
            ));
        }

        let source_dtype = tensor
            .get("source_dtype")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_uppercase();
        let mlf_dtype = tensor
            .get("mlf_dtype")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let element_size = tensor
            .get("element_size_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(BF16_BYTES as u64) as usize;
        if source_dtype != "BF16" || mlf_dtype != "bf16" || element_size != BF16_BYTES {
            return Err(Gemma4OutputHeadError::new(format!(
                "unsupported_output_head_tensor_format:source_dtype={source_dtype}:mlf_dtype={mlf_dtype}:element_size={element_size}"
            )));
        }

        let pack_root = pack_dir
            .as_ref()
            .canonicalize()
            .map_err(|error| Gemma4OutputHeadError::new(format!("pack_dir_open_failed:{error}")))?;
        let file_name = format!("{tensor_name}_s000000.mlf");
        let mlf_path = pack_root.join(file_name).canonicalize().map_err(|error| {
            Gemma4OutputHeadError::new(format!("output_head_mlf_open_failed:{error}"))
        })?;
        if !mlf_path.starts_with(&pack_root) {
            return Err(Gemma4OutputHeadError::new(
                "output_head_mlf_path_escapes_pack",
            ));
        }
        let file = File::open(&mlf_path).map_err(|error| {
            Gemma4OutputHeadError::new(format!("output_head_mlf_open_failed:{error}"))
        })?;
        // The file stays alive for map creation and Mmap owns the resulting mapping.
        let mapped = unsafe { Mmap::map(&file) }.map_err(|error| {
            Gemma4OutputHeadError::new(format!("output_head_mmap_failed:{error}"))
        })?;
        let (header, payload_start_u64) = parse_mlf_header_bytes(&mapped).map_err(|error| {
            Gemma4OutputHeadError::new(format!("output_head_header_invalid:{error}"))
        })?;
        if header.version != 1 {
            return Err(Gemma4OutputHeadError::new(format!(
                "output_head_mlf_version_not_supported:{}",
                header.version
            )));
        }
        if header.dtype != BF16_MLF_DTYPE {
            return Err(Gemma4OutputHeadError::new(format!(
                "output_head_mlf_dtype_not_bf16:{}",
                header.dtype
            )));
        }
        if header.tensor_name != tensor_name {
            return Err(Gemma4OutputHeadError::new(format!(
                "output_head_mlf_name_mismatch:{}!={tensor_name}",
                header.tensor_name
            )));
        }
        if header.shape != shape {
            return Err(Gemma4OutputHeadError::new(format!(
                "output_head_mlf_shape_mismatch:{:?}!={shape:?}",
                header.shape
            )));
        }
        let row_bytes = hidden_size
            .checked_mul(BF16_BYTES)
            .ok_or_else(|| Gemma4OutputHeadError::new("row_bytes_overflow"))?;
        let expected_payload = vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| Gemma4OutputHeadError::new("output_head_payload_size_overflow"))?;
        if header.payload_bytes != expected_payload as u64 {
            return Err(Gemma4OutputHeadError::new(format!(
                "output_head_payload_size_mismatch:{}!={expected_payload}",
                header.payload_bytes
            )));
        }
        let payload_start = usize::try_from(payload_start_u64)
            .map_err(|_| Gemma4OutputHeadError::new("payload_start_overflow"))?;
        let payload_end = payload_start
            .checked_add(expected_payload)
            .ok_or_else(|| Gemma4OutputHeadError::new("payload_end_overflow"))?;
        if payload_end > mapped.len() {
            return Err(Gemma4OutputHeadError::new(format!(
                "output_head_payload_exceeds_file:{payload_end}>{}",
                mapped.len()
            )));
        }

        Ok(Self {
            bindings_json_path,
            pack_dir: pack_root.to_string_lossy().to_string(),
            tensor_name: tensor_name.to_string(),
            mlf_path: mlf_path.to_string_lossy().to_string(),
            source_dtype,
            mlf_dtype,
            vocab_size,
            hidden_size,
            payload_start,
            mapped,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn retained_source_bytes(&self) -> usize {
        self.vocab_size * self.hidden_size * BF16_BYTES
    }

    pub(crate) fn embedding_row(&self, token_id: usize) -> Result<Vec<f32>, Gemma4OutputHeadError> {
        if token_id >= self.vocab_size {
            return Err(Gemma4OutputHeadError::new(format!(
                "token_id_out_of_range:{token_id}>={}",
                self.vocab_size
            )));
        }
        let row_bytes = self
            .hidden_size
            .checked_mul(BF16_BYTES)
            .ok_or_else(|| Gemma4OutputHeadError::new("embedding_row_bytes_overflow"))?;
        let start = self
            .payload_start
            .checked_add(token_id.saturating_mul(row_bytes))
            .ok_or_else(|| Gemma4OutputHeadError::new("embedding_row_start_overflow"))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| Gemma4OutputHeadError::new("embedding_row_end_overflow"))?;
        if end > self.mapped.len() {
            return Err(Gemma4OutputHeadError::new(format!(
                "embedding_row_exceeds_mapping:{end}>{}",
                self.mapped.len()
            )));
        }
        Ok(self.mapped[start..end]
            .chunks_exact(BF16_BYTES)
            .map(|raw| bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]])))
            .collect())
    }

    pub fn topk(
        &self,
        hidden: &[f32],
        top_k: usize,
        chunk_rows: usize,
        softcap: f32,
    ) -> Result<Gemma4OutputHeadTopKReceipt, Gemma4OutputHeadError> {
        let started = Instant::now();
        if top_k == 0 {
            return Err(Gemma4OutputHeadError::new("top_k_must_be_positive"));
        }
        if top_k > self.vocab_size {
            return Err(Gemma4OutputHeadError::new(format!(
                "top_k_exceeds_vocab:{top_k}>{}",
                self.vocab_size
            )));
        }
        if !softcap.is_finite() || softcap <= 0.0 {
            return Err(Gemma4OutputHeadError::new(
                "softcap_must_be_positive_finite",
            ));
        }
        if hidden.len() != self.hidden_size {
            return Err(Gemma4OutputHeadError::new(format!(
                "hidden_size_mismatch:hidden={}:tensor={}",
                hidden.len(),
                self.hidden_size
            )));
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Gemma4OutputHeadError::new(
                "hidden_contains_non_finite_value",
            ));
        }

        let row_bytes = self.hidden_size * BF16_BYTES;
        let payload =
            &self.mapped[self.payload_start..self.payload_start + self.vocab_size * row_bytes];
        let chunk_rows = chunk_rows.max(1);
        let mut best: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        let mut chunks = 0usize;
        for start_row in (0..self.vocab_size).step_by(chunk_rows) {
            let rows = chunk_rows.min(self.vocab_size - start_row);
            let start = start_row * row_bytes;
            let end = start + rows * row_bytes;
            let mut local: Vec<(usize, f32)> = payload[start..end]
                .par_chunks_exact(row_bytes)
                .enumerate()
                .map(|(row, weights)| {
                    #[cfg(all(target_arch = "aarch64", feature = "arm-dot-canary"))]
                    let sum = dot_bf16_tiled(weights, hidden);
                    #[cfg(not(all(target_arch = "aarch64", feature = "arm-dot-canary")))]
                    let sum = weights
                        .chunks_exact(BF16_BYTES)
                        .zip(hidden.iter().copied())
                        .map(|(raw, value)| {
                            bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]])) * value
                        })
                        .sum::<f32>();
                    (start_row + row, (sum / softcap).tanh() * softcap)
                })
                .collect();
            if local.iter().any(|(_, value)| !value.is_finite()) {
                return Err(Gemma4OutputHeadError::new(
                    "output_head_produced_non_finite_value",
                ));
            }
            if local.len() > top_k {
                local.select_nth_unstable_by(top_k, compare_topk_rows);
                local.truncate(top_k);
            }
            best.extend(local);
            best.sort_by(compare_topk_rows);
            best.truncate(top_k);
            chunks += 1;
        }

        Ok(Gemma4OutputHeadTopKReceipt {
            schema_version: GEMMA4_OUTPUT_HEAD_TOPK_SCHEMA_V1,
            ok: true,
            status: "passed_fail_closed",
            execution_scope: "output_head_topk_only",
            execution_owner: "lokai_model_gemma4",
            bindings_json_path: self.bindings_json_path.clone(),
            pack_dir: self.pack_dir.clone(),
            tensor_name: self.tensor_name.clone(),
            mlf_path: self.mlf_path.clone(),
            source_dtype: self.source_dtype.clone(),
            mlf_dtype: self.mlf_dtype.clone(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            top_k,
            chunk_rows,
            chunks,
            ids: best.iter().map(|(index, _)| *index).collect(),
            values: best.iter().map(|(_, value)| *value).collect(),
            last_position_only: true,
            post_softcap: true,
            softcap,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            persistent_mmap_source: true,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
            notes: [
                "model-owned native Rust executable primitive for Gemma4 tied output-head top-k only",
                "input hidden state must come from an already-gated no-Torch full-stack parity candidate",
                "does not enable cached decode, route promotion, or teacher collection",
            ],
        })
    }
}

pub fn parse_hidden_json(hidden_json: &str) -> Result<Vec<f32>, Gemma4OutputHeadError> {
    let value: Value = serde_json::from_str(hidden_json)
        .map_err(|error| Gemma4OutputHeadError::new(format!("hidden_json_parse_failed:{error}")))?;
    parse_hidden_value(&value)
}

fn parse_hidden_value(value: &Value) -> Result<Vec<f32>, Gemma4OutputHeadError> {
    if let Some(object) = value.as_object() {
        for key in ["final_hidden", "hidden", "last_hidden"] {
            if let Some(item) = object.get(key) {
                return parse_hidden_value(item);
            }
        }
        return Err(Gemma4OutputHeadError::new(
            "hidden_json_object_missing_final_hidden_or_hidden",
        ));
    }
    let array = value
        .as_array()
        .ok_or_else(|| Gemma4OutputHeadError::new("hidden_json_not_array_or_object"))?;
    if array.is_empty() {
        return Err(Gemma4OutputHeadError::new("hidden_json_empty_array"));
    }
    if array[0].is_array() || array[0].is_object() {
        return parse_hidden_value(array.last().expect("non-empty array"));
    }
    array
        .iter()
        .map(|item| {
            let value = item
                .as_f64()
                .ok_or_else(|| Gemma4OutputHeadError::new("hidden_json_non_numeric_value"))?;
            if !value.is_finite() {
                return Err(Gemma4OutputHeadError::new("hidden_json_non_finite_value"));
            }
            Ok(value as f32)
        })
        .collect()
}

fn validate_tensor_name(name: &str) -> Result<(), Gemma4OutputHeadError> {
    if name.is_empty()
        || name.len() > 16 * 1024
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(Gemma4OutputHeadError::new(
            "output_head_tensor_name_not_path_safe",
        ));
    }
    Ok(())
}

fn json_u64_array(value: Option<&Value>, label: &str) -> Result<Vec<u64>, Gemma4OutputHeadError> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| Gemma4OutputHeadError::new(format!("{label}:missing_array")))?
        .iter()
        .map(|item| {
            item.as_u64()
                .ok_or_else(|| Gemma4OutputHeadError::new(format!("{label}:non_u64_value")))
        })
        .collect()
}

fn compare_topk_rows(left: &(usize, f32), right: &(usize, f32)) -> Ordering {
    right
        .1
        .partial_cmp(&left.1)
        .unwrap_or(Ordering::Equal)
        .then_with(|| left.0.cmp(&right.0))
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

// Independent accumulators let ARM widen packed BF16 directly into vector lanes.
#[cfg(any(test, all(target_arch = "aarch64", feature = "arm-dot-canary")))]
fn dot_bf16_tiled(weights: &[u8], hidden: &[f32]) -> f32 {
    debug_assert_eq!(weights.len(), hidden.len() * BF16_BYTES);
    let mut sums = [0.0f32; 16];
    let mut blocks = weights.chunks_exact(32);
    let mut rows = hidden.chunks_exact(16);
    for (w, h) in blocks.by_ref().zip(rows.by_ref()) {
        for i in 0..16 {
            sums[i] += bf16_to_f32(u16::from_le_bytes([w[2 * i], w[2 * i + 1]])) * h[i];
        }
    }
    blocks
        .remainder()
        .chunks_exact(2)
        .zip(rows.remainder())
        .fold(sums.iter().sum(), |sum, (raw, value)| {
            sum + bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]])) * value
        })
}

#[test]
fn tiled_bf16_handles_partial_rows() {
    for n in [1, 15, 16, 17, 1536] {
        let weights: Vec<u8> = (0..n)
            .flat_map(|i| {
                let x = (i % 7) as f32 - 3.0;
                ((x.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let hidden: Vec<_> = (0..n).map(|i| (i % 11) as f32).collect();
        let expected = (0..n)
            .map(|i| ((i % 7) as f32 - 3.0) * hidden[i])
            .sum::<f32>();
        assert_eq!(dot_bf16_tiled(&weights, &hidden), expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn fixture() -> (PathBuf, PathBuf) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_gemma4_output_head_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        let name = "model.language_model.embed_tokens.weight";
        let shape = [4u64, 3u64];
        let rows = [
            [1.0f32, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let mut payload = Vec::new();
        for row in rows {
            for value in row {
                payload.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        let mlf_path = root.join(format!("{name}_s000000.mlf"));
        let mut mlf = File::create(&mlf_path).unwrap();
        mlf.write_all(b"MLF1").unwrap();
        mlf.write_all(&1u16.to_le_bytes()).unwrap();
        mlf.write_all(&[BF16_MLF_DTYPE, 0]).unwrap();
        mlf.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
        mlf.write_all(&0u32.to_le_bytes()).unwrap();
        mlf.write_all(&0u64.to_le_bytes()).unwrap();
        mlf.write_all(&(payload.len() as u64).to_le_bytes())
            .unwrap();
        mlf.write_all(&(shape.len() as u16).to_le_bytes()).unwrap();
        for dimension in shape {
            mlf.write_all(&dimension.to_le_bytes()).unwrap();
        }
        mlf.write_all(name.as_bytes()).unwrap();
        mlf.write_all(&payload).unwrap();

        let bindings_path = root.join("bindings.json");
        fs::write(
            &bindings_path,
            serde_json::to_vec_pretty(&json!({
                "binding_loader_ok": true,
                "root_bindings": [{
                    "role": OUTPUT_ROLE,
                    "name": name,
                    "tensor": {
                        "name": name,
                        "shape": shape,
                        "source_dtype": "BF16",
                        "mlf_dtype": "bf16",
                        "element_size_bytes": 2
                    }
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        (root, bindings_path)
    }

    #[test]
    fn persistent_output_head_is_exact_and_reusable() {
        let (root, bindings) = fixture();
        let output_head = Gemma4OutputHead::open(&bindings, &root).unwrap();
        assert_eq!(output_head.vocab_size(), 4);
        assert_eq!(output_head.hidden_size(), 3);
        let first = output_head.topk(&[0.5, 2.0, -1.0], 2, 2, 30.0).unwrap();
        let second = output_head.topk(&[0.5, 2.0, -1.0], 2, 4, 30.0).unwrap();
        assert_eq!(first.ids, vec![1, 3]);
        assert_eq!(second.ids, first.ids);
        assert_eq!(second.values, first.values);
        assert_eq!(first.execution_owner, "lokai_model_gemma4");
        assert!(first.persistent_mmap_source);
        assert!(!first.execution_ready);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn hidden_json_selects_last_row_and_rejects_non_finite_values() {
        assert_eq!(
            parse_hidden_json(r#"{"hidden":[[1.0,2.0],[3.0,4.0]]}"#).unwrap(),
            vec![3.0, 4.0]
        );
        assert!(parse_hidden_json(r#"{"hidden":["bad"]}"#).is_err());
    }

    #[test]
    fn output_head_fails_closed_when_binding_is_not_admitted() {
        let (root, bindings) = fixture();
        fs::write(
            &bindings,
            br#"{"binding_loader_ok":false,"root_bindings":[]}"#,
        )
        .unwrap();
        let error = Gemma4OutputHead::open(&bindings, &root)
            .err()
            .expect("binding must fail");
        assert_eq!(
            error.to_string(),
            "gemma4_tensor_bindings_not_ok_for_output_head_topk"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn output_head_rejects_non_native_path_like_tensor_names() {
        let (root, bindings) = fixture();
        let payload = json!({
            "binding_loader_ok": true,
            "root_bindings": [{
                "role": OUTPUT_ROLE,
                "tensor": {
                    "name": "../escaped",
                    "shape": [4, 3],
                    "source_dtype": "BF16",
                    "mlf_dtype": "bf16",
                    "element_size_bytes": 2
                }
            }]
        });
        fs::write(&bindings, serde_json::to_vec(&payload).unwrap()).unwrap();
        let error = Gemma4OutputHead::open(&bindings, &root)
            .err()
            .expect("path-like tensor name must fail");
        assert_eq!(error.to_string(), "output_head_tensor_name_not_path_safe");
        fs::remove_dir_all(root).unwrap();
    }
}
