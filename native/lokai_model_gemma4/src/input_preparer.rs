use crate::decoder_layer::{rmsnorm_weighted, Bf16Tensor};
use crate::Gemma4OutputHead;
use lokai_quant_q4_q5_q8::{
    decode, ClassicQuantType, BLOCK_VALUES, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
};
use lokai_runtime_core::parse_mlf_header_bytes;
use memmap2::Mmap;
use serde::Serialize;
use serde_json::Value;
use std::fmt;
use std::fs::{self, File};
use std::path::Path;
use std::time::Instant;

const MAX_BINDINGS_JSON_BYTES: u64 = 64 * 1024 * 1024;
const BF16_MLF_DTYPE: u8 = 1;
const PACKED_MLF_DTYPE: u8 = 3;
const BF16_BYTES: usize = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4InputPreparerError {
    message: String,
}

impl Gemma4InputPreparerError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Gemma4InputPreparerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Gemma4InputPreparerError {}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4PreparedTextInputs {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_owner: &'static str,
    pub token_ids: Vec<usize>,
    pub seq_len: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub layer_count: usize,
    pub layer_width: usize,
    pub inputs_flat: Vec<f32>,
    pub per_layer_inputs_flat: Vec<f32>,
    pub semantic_scales: Value,
    pub elapsed_ms: f64,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
}

enum MappedRowsFormat {
    Bf16,
    Q4_0,
    Q8_0,
}

struct MappedRows {
    shape: Vec<usize>,
    source_bytes: usize,
    payload_start: usize,
    mapped: Mmap,
    format: MappedRowsFormat,
}

impl MappedRows {
    fn open(
        pack_root: &Path,
        tensor: &Value,
        role: &str,
    ) -> Result<Self, Gemma4InputPreparerError> {
        let name = tensor
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| Gemma4InputPreparerError::new(format!("{role}:tensor_name_missing")))?;
        validate_tensor_name(name, role)?;
        let shape = json_usize_array(tensor.get("shape"), &format!("{role}:shape"))?;
        if shape.len() != 2 || shape.iter().any(|dimension| *dimension == 0) {
            return Err(Gemma4InputPreparerError::new(format!(
                "{role}:expected_nonempty_matrix:{shape:?}"
            )));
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
        let ggml_type = tensor
            .get("ggml_type_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_uppercase();
        let format = match (mlf_dtype.as_str(), ggml_type.as_str(), element_size) {
            ("bf16", "", BF16_BYTES) | ("bf16", "BF16", BF16_BYTES)
                if source_dtype == "BF16" =>
            {
                MappedRowsFormat::Bf16
            }
            ("q4_0", "Q4_0", 0) if source_dtype == "BF16" => {
                let contract = tensor
                    .get("ggml_quant_contract")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        Gemma4InputPreparerError::new(format!(
                            "{role}:q4_quant_contract_missing"
                        ))
                    })?;
                if contract.get("id").and_then(Value::as_str) != Some("ggml_q4_0_g32_v1")
                    || contract.get("block_elements").and_then(Value::as_u64)
                        != Some(BLOCK_VALUES as u64)
                    || contract.get("block_bytes").and_then(Value::as_u64)
                        != Some(Q4_0_BLOCK_BYTES as u64)
                    || shape[1] % BLOCK_VALUES != 0
                {
                    return Err(Gemma4InputPreparerError::new(format!(
                        "{role}:q4_quant_contract_mismatch"
                    )));
                }
                MappedRowsFormat::Q4_0
            }
            ("q8_0", "Q8_0", 0) if source_dtype == "BF16" => {
                let contract = tensor
                    .get("ggml_quant_contract")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        Gemma4InputPreparerError::new(format!(
                            "{role}:q8_quant_contract_missing"
                        ))
                    })?;
                if contract.get("id").and_then(Value::as_str) != Some("ggml_q8_0_g32_v1")
                    || contract.get("block_elements").and_then(Value::as_u64)
                        != Some(BLOCK_VALUES as u64)
                    || contract.get("block_bytes").and_then(Value::as_u64)
                        != Some(Q8_0_BLOCK_BYTES as u64)
                    || shape[1] % BLOCK_VALUES != 0
                {
                    return Err(Gemma4InputPreparerError::new(format!(
                        "{role}:q8_quant_contract_mismatch"
                    )));
                }
                MappedRowsFormat::Q8_0
            }
            _ => {
                return Err(Gemma4InputPreparerError::new(format!(
                    "{role}:unsupported_tensor_format:source_dtype={source_dtype}:mlf_dtype={mlf_dtype}:ggml_type={ggml_type}:element_size={element_size}"
                )))
            }
        };
        let mlf_path = pack_root
            .join(format!("{name}_s000000.mlf"))
            .canonicalize()
            .map_err(|error| {
                Gemma4InputPreparerError::new(format!("{role}:mlf_open_failed:{error}"))
            })?;
        if !mlf_path.starts_with(pack_root) {
            return Err(Gemma4InputPreparerError::new(format!(
                "{role}:mlf_path_escapes_pack"
            )));
        }
        let file = File::open(&mlf_path).map_err(|error| {
            Gemma4InputPreparerError::new(format!("{role}:mlf_open_failed:{error}"))
        })?;
        let mapped = unsafe { Mmap::map(&file) }.map_err(|error| {
            Gemma4InputPreparerError::new(format!("{role}:mmap_failed:{error}"))
        })?;
        let (header, payload_start_u64) = parse_mlf_header_bytes(&mapped).map_err(|error| {
            Gemma4InputPreparerError::new(format!("{role}:mlf_header_invalid:{error}"))
        })?;
        let expected_shape = shape.iter().map(|value| *value as u64).collect::<Vec<_>>();
        let expected_dtype = match format {
            MappedRowsFormat::Bf16 => BF16_MLF_DTYPE,
            MappedRowsFormat::Q4_0 | MappedRowsFormat::Q8_0 => PACKED_MLF_DTYPE,
        };
        if header.version != 1
            || header.dtype != expected_dtype
            || header.tensor_name != name
            || header.shape != expected_shape
        {
            return Err(Gemma4InputPreparerError::new(format!(
                "{role}:mlf_identity_mismatch:version={}:dtype={}:name={}:shape={:?}",
                header.version, header.dtype, header.tensor_name, header.shape
            )));
        }
        let source_bytes = match format {
            MappedRowsFormat::Bf16 => shape
                .iter()
                .try_fold(1usize, |total, dimension| total.checked_mul(*dimension))
                .and_then(|elements| elements.checked_mul(BF16_BYTES)),
            MappedRowsFormat::Q4_0 => shape[0]
                .checked_mul(shape[1] / BLOCK_VALUES)
                .and_then(|blocks| blocks.checked_mul(Q4_0_BLOCK_BYTES)),
            MappedRowsFormat::Q8_0 => shape[0]
                .checked_mul(shape[1] / BLOCK_VALUES)
                .and_then(|blocks| blocks.checked_mul(Q8_0_BLOCK_BYTES)),
        }
        .ok_or_else(|| Gemma4InputPreparerError::new(format!("{role}:size_overflow")))?;
        if header.payload_bytes != source_bytes as u64 {
            return Err(Gemma4InputPreparerError::new(format!(
                "{role}:payload_size_mismatch:{}!={source_bytes}",
                header.payload_bytes
            )));
        }
        let payload_start = usize::try_from(payload_start_u64)
            .map_err(|_| Gemma4InputPreparerError::new(format!("{role}:payload_start_overflow")))?;
        let payload_end = payload_start
            .checked_add(source_bytes)
            .ok_or_else(|| Gemma4InputPreparerError::new(format!("{role}:payload_end_overflow")))?;
        if payload_end > mapped.len() {
            return Err(Gemma4InputPreparerError::new(format!(
                "{role}:payload_exceeds_file:{payload_end}>{}",
                mapped.len()
            )));
        }
        Ok(Self {
            shape,
            source_bytes,
            payload_start,
            mapped,
            format,
        })
    }

    fn row(&self, row: usize, role: &str) -> Result<Vec<f32>, Gemma4InputPreparerError> {
        if row >= self.shape[0] {
            return Err(Gemma4InputPreparerError::new(format!(
                "{role}:row_out_of_range:{row}>={}",
                self.shape[0]
            )));
        }
        let row_bytes = match self.format {
            MappedRowsFormat::Bf16 => self.shape[1].checked_mul(BF16_BYTES),
            MappedRowsFormat::Q4_0 => (self.shape[1] / BLOCK_VALUES).checked_mul(Q4_0_BLOCK_BYTES),
            MappedRowsFormat::Q8_0 => (self.shape[1] / BLOCK_VALUES).checked_mul(Q8_0_BLOCK_BYTES),
        }
        .ok_or_else(|| Gemma4InputPreparerError::new(format!("{role}:row_bytes_overflow")))?;
        let start = self
            .payload_start
            .checked_add(row.saturating_mul(row_bytes))
            .ok_or_else(|| Gemma4InputPreparerError::new(format!("{role}:row_start_overflow")))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| Gemma4InputPreparerError::new(format!("{role}:row_end_overflow")))?;
        if end > self.mapped.len() {
            return Err(Gemma4InputPreparerError::new(format!(
                "{role}:row_exceeds_mapping:{end}>{}",
                self.mapped.len()
            )));
        }
        match self.format {
            MappedRowsFormat::Bf16 => Ok(self.mapped[start..end]
                .chunks_exact(BF16_BYTES)
                .map(|raw| f32::from_bits((u16::from_le_bytes([raw[0], raw[1]]) as u32) << 16))
                .collect()),
            MappedRowsFormat::Q4_0 => decode(
                ClassicQuantType::Q4_0,
                &self.mapped[start..end],
                self.shape[1],
            )
            .map_err(|error| {
                Gemma4InputPreparerError::new(format!("{role}:q4_row_decode_failed:{error}"))
            }),
            MappedRowsFormat::Q8_0 => decode(
                ClassicQuantType::Q8_0,
                &self.mapped[start..end],
                self.shape[1],
            )
            .map_err(|error| {
                Gemma4InputPreparerError::new(format!("{role}:q8_row_decode_failed:{error}"))
            }),
        }
    }

    fn storage_dtype(&self) -> &'static str {
        match self.format {
            MappedRowsFormat::Bf16 => "BF16",
            MappedRowsFormat::Q4_0 => "Q4_0",
            MappedRowsFormat::Q8_0 => "Q8_0",
        }
    }
}

pub struct Gemma4TextInputPreparer {
    per_layer_embedding: MappedRows,
    projection: Bf16Tensor,
    projection_norm: Bf16Tensor,
    vocab_size: usize,
    hidden_size: usize,
    layer_count: usize,
    layer_width: usize,
}

impl Gemma4TextInputPreparer {
    pub fn open(
        bindings_json_path: impl AsRef<Path>,
        pack_dir: impl AsRef<Path>,
    ) -> Result<Self, Gemma4InputPreparerError> {
        let path = bindings_json_path.as_ref();
        let metadata = fs::metadata(path).map_err(|error| {
            Gemma4InputPreparerError::new(format!("bindings_metadata_failed:{error}"))
        })?;
        if metadata.len() == 0 || metadata.len() > MAX_BINDINGS_JSON_BYTES {
            return Err(Gemma4InputPreparerError::new(format!(
                "bindings_size_invalid:{}",
                metadata.len()
            )));
        }
        let raw = fs::read(path).map_err(|error| {
            Gemma4InputPreparerError::new(format!("bindings_read_failed:{error}"))
        })?;
        let bindings: Value = serde_json::from_slice(&raw).map_err(|error| {
            Gemma4InputPreparerError::new(format!("bindings_json_failed:{error}"))
        })?;
        Self::open_from_bindings(&bindings, pack_dir)
    }

    pub fn open_from_bindings(
        bindings: &Value,
        pack_dir: impl AsRef<Path>,
    ) -> Result<Self, Gemma4InputPreparerError> {
        if !bindings
            .get("binding_loader_ok")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Gemma4InputPreparerError::new(
                "gemma4_tensor_bindings_not_ok_for_input_preparer",
            ));
        }
        let layer_count = bindings
            .get("layers_bound")
            .and_then(Value::as_u64)
            .or_else(|| {
                bindings
                    .get("layer_bindings")
                    .and_then(Value::as_array)
                    .map(|layers| layers.len() as u64)
            })
            .unwrap_or(0) as usize;
        if layer_count == 0 {
            return Err(Gemma4InputPreparerError::new("layers_bound_is_zero"));
        }
        let root_bindings = bindings
            .get("root_bindings")
            .and_then(Value::as_array)
            .ok_or_else(|| Gemma4InputPreparerError::new("root_bindings_missing"))?;
        let tensor_for = |role: &str| -> Result<&Value, Gemma4InputPreparerError> {
            root_bindings
                .iter()
                .find(|entry| entry.get("role").and_then(Value::as_str) == Some(role))
                .and_then(|entry| entry.get("tensor"))
                .ok_or_else(|| {
                    Gemma4InputPreparerError::new(format!("root_role_tensor_missing:{role}"))
                })
        };
        let pack_root = pack_dir.as_ref().canonicalize().map_err(|error| {
            Gemma4InputPreparerError::new(format!("pack_dir_open_failed:{error}"))
        })?;
        let per_layer_embedding = MappedRows::open(
            &pack_root,
            tensor_for("per_layer_input_embedding")?,
            "per_layer_input_embedding",
        )?;
        let projection = Bf16Tensor::open(
            &pack_root,
            tensor_for("per_layer_model_projection")?,
            "per_layer_model_projection",
        )
        .map_err(|error| Gemma4InputPreparerError::new(error.to_string()))?;
        let projection_norm = Bf16Tensor::open(
            &pack_root,
            tensor_for("per_layer_projection_norm")?,
            "per_layer_projection_norm",
        )
        .map_err(|error| Gemma4InputPreparerError::new(error.to_string()))?;
        let per_layer_total = per_layer_embedding.shape[1];
        if per_layer_total % layer_count != 0 {
            return Err(Gemma4InputPreparerError::new(format!(
                "per_layer_width_not_divisible:total={per_layer_total}:layers={layer_count}"
            )));
        }
        let layer_width = per_layer_total / layer_count;
        if projection.shape.len() != 2 || projection.shape[0] != per_layer_total {
            return Err(Gemma4InputPreparerError::new(format!(
                "projection_shape_invalid:{:?}:per_layer_total={per_layer_total}",
                projection.shape
            )));
        }
        let hidden_size = projection.shape[1];
        if projection_norm.shape != [layer_width] {
            return Err(Gemma4InputPreparerError::new(format!(
                "projection_norm_shape_mismatch:{:?}!=[{layer_width}]",
                projection_norm.shape
            )));
        }
        Ok(Self {
            vocab_size: per_layer_embedding.shape[0],
            per_layer_embedding,
            projection,
            projection_norm,
            hidden_size,
            layer_count,
            layer_width,
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn layer_count(&self) -> usize {
        self.layer_count
    }

    pub fn layer_width(&self) -> usize {
        self.layer_width
    }

    pub fn retained_source_bytes(&self) -> usize {
        self.per_layer_embedding
            .source_bytes
            .saturating_add(self.projection.source_bytes)
            .saturating_add(self.projection_norm.source_bytes)
    }

    pub fn prepare(
        &self,
        output_head: &Gemma4OutputHead,
        token_ids: &[usize],
        rms_eps: f32,
    ) -> Result<Gemma4PreparedTextInputs, Gemma4InputPreparerError> {
        self.prepare_with_features(output_head, token_ids, rms_eps, None)
    }

    pub(crate) fn prepare_with_features(
        &self,
        output_head: &Gemma4OutputHead,
        token_ids: &[usize],
        rms_eps: f32,
        features: Option<&[f32]>,
    ) -> Result<Gemma4PreparedTextInputs, Gemma4InputPreparerError> {
        let started = Instant::now();
        if token_ids.is_empty() {
            return Err(Gemma4InputPreparerError::new("token_ids_empty"));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(Gemma4InputPreparerError::new(
                "rms_eps_must_be_positive_finite",
            ));
        }
        if output_head.vocab_size() != self.vocab_size
            || output_head.hidden_size() != self.hidden_size
        {
            return Err(Gemma4InputPreparerError::new(format!(
                "tied_embedding_shape_mismatch:head=[{},{}]:prepare=[{},{}]",
                output_head.vocab_size(),
                output_head.hidden_size(),
                self.vocab_size,
                self.hidden_size
            )));
        }
        let per_layer_total = self.layer_count * self.layer_width;
        let embed_scale = (self.hidden_size as f32).sqrt();
        let per_layer_embed_scale = (self.layer_width as f32).sqrt();
        let per_layer_projection_scale = (self.hidden_size as f32).powf(-0.5);
        let per_layer_input_scale = 2.0f32.powf(-0.5);
        let mut inputs_flat = Vec::with_capacity(token_ids.len() * self.hidden_size);
        let mut per_layer_inputs_flat = Vec::with_capacity(token_ids.len() * per_layer_total);
        let projection_norm = self
            .projection_norm
            .bf16_values("per_layer_projection_norm")
            .map_err(|error| Gemma4InputPreparerError::new(error.to_string()))?;

        let mut image_rows = features.unwrap_or_default().chunks_exact(self.hidden_size);
        if features.is_some()
            && (!image_rows.remainder().is_empty()
                || image_rows.len() == 0
                || image_rows.len()
                    != token_ids
                        .iter()
                        .filter(|&&id| id == crate::vision::IMAGE_ID)
                        .count())
        {
            return Err(Gemma4InputPreparerError::new(
                "image_features_shape_mismatch",
            ));
        }
        for token_id in token_ids {
            if *token_id >= self.vocab_size {
                return Err(Gemma4InputPreparerError::new(format!(
                    "token_id_out_of_range:{token_id}>={}",
                    self.vocab_size
                )));
            }
            // Image features are already projected. Only the per-layer lookup uses PAD.
            let (hidden, lookup) = if features.is_some() && *token_id == crate::vision::IMAGE_ID {
                let row = image_rows
                    .next()
                    .ok_or_else(|| Gemma4InputPreparerError::new("missing_image_row"))?;
                (row.to_vec(), 0)
            } else {
                let mut hidden = output_head
                    .embedding_row(*token_id)
                    .map_err(|error| Gemma4InputPreparerError::new(error.to_string()))?;
                for value in &mut hidden {
                    *value *= embed_scale;
                }
                (hidden, *token_id)
            };
            let mut per_raw = self
                .per_layer_embedding
                .row(lookup, "per_layer_input_embedding")?;
            for value in &mut per_raw {
                *value *= per_layer_embed_scale;
            }
            let mut projected = self
                .projection
                .project(&hidden, 1, "per_layer_model_projection")
                .map_err(|error| Gemma4InputPreparerError::new(error.to_string()))?;
            for value in &mut projected {
                *value *= per_layer_projection_scale;
            }
            if projected.len() != per_layer_total {
                return Err(Gemma4InputPreparerError::new(format!(
                    "projection_output_len_mismatch:{}!={per_layer_total}",
                    projected.len()
                )));
            }
            for layer_idx in 0..self.layer_count {
                let start = layer_idx * self.layer_width;
                let end = start + self.layer_width;
                let normed = rmsnorm_weighted(&projected[start..end], projection_norm, rms_eps);
                for offset in 0..self.layer_width {
                    per_layer_inputs_flat
                        .push((normed[offset] + per_raw[start + offset]) * per_layer_input_scale);
                    projected[start + offset] = normed[offset];
                }
            }
            inputs_flat.extend(hidden);
        }
        if inputs_flat.iter().any(|value| !value.is_finite())
            || per_layer_inputs_flat.iter().any(|value| !value.is_finite())
        {
            return Err(Gemma4InputPreparerError::new(
                "input_preparer_produced_non_finite_value",
            ));
        }
        Ok(Gemma4PreparedTextInputs {
            schema_version: "lokai.gemma4.model-owned-cpu-text-inputs.v1",
            ok: true,
            status: "passed_fail_closed",
            execution_owner: "lokai_model_gemma4",
            token_ids: token_ids.to_vec(),
            seq_len: token_ids.len(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            layer_count: self.layer_count,
            layer_width: self.layer_width,
            inputs_flat,
            per_layer_inputs_flat,
            semantic_scales: serde_json::json!({
                "embedding_scale": embed_scale,
                "per_layer_embedding_scale": per_layer_embed_scale,
                "per_layer_model_projection_scale": per_layer_projection_scale,
                "per_layer_input_scale": per_layer_input_scale,
                "rms_eps": rms_eps,
                "rmsnorm_plus_one": false,
                "per_layer_embedding_storage_dtype": self.per_layer_embedding.storage_dtype(),
                "per_layer_projection_storage_dtype": self.projection.storage_dtype(),
            }),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
        })
    }
}

fn validate_tensor_name(name: &str, role: &str) -> Result<(), Gemma4InputPreparerError> {
    if name.is_empty()
        || name.len() > 16 * 1024
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(Gemma4InputPreparerError::new(format!(
            "{role}:tensor_name_not_path_safe"
        )));
    }
    Ok(())
}

fn json_usize_array(
    value: Option<&Value>,
    label: &str,
) -> Result<Vec<usize>, Gemma4InputPreparerError> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| Gemma4InputPreparerError::new(format!("{label}:missing_array")))?
        .iter()
        .map(|item| {
            let value = item
                .as_u64()
                .ok_or_else(|| Gemma4InputPreparerError::new(format!("{label}:non_u64_value")))?;
            usize::try_from(value)
                .map_err(|_| Gemma4InputPreparerError::new(format!("{label}:usize_overflow")))
        })
        .collect()
}
