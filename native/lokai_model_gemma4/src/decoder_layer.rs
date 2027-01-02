use lokai_quant_q4_q5_q8::{
    project_batch as project_classic_batch, ClassicQuantType, BLOCK_VALUES, Q4_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES,
};
use lokai_runtime_core::parse_mlf_header_bytes;
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use std::fmt;
use std::fs::{self, File};
use std::path::Path;
use std::time::Instant;

const MAX_BINDINGS_JSON_BYTES: u64 = 64 * 1024 * 1024;
const BF16_MLF_DTYPE: u8 = 1;
const PACKED_MLF_DTYPE: u8 = 3;
const BF16_BYTES: usize = 2;

const REQUIRED_ROLES: [&str; 17] = [
    "input_layernorm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_o",
    "attn_q_norm",
    "attn_k_norm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "mlp_gate",
    "mlp_up",
    "mlp_down",
    "post_feedforward_layernorm",
    "per_layer_input_gate",
    "per_layer_projection",
    "post_per_layer_input_norm",
    "layer_scalar",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4DecoderLayerError {
    message: String,
}

impl Gemma4DecoderLayerError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Gemma4DecoderLayerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Gemma4DecoderLayerError {}

#[derive(Clone, Copy, Debug)]
pub enum Gemma4DecoderLayerKvInput<'a> {
    Projected,
    SyntheticShared {
        producer_layer: usize,
    },
    Shared {
        producer_layer: usize,
        key: &'a [f32],
        value: &'a [f32],
    },
}

#[derive(Clone, Debug)]
pub struct Gemma4DecoderLayerForward {
    pub receipt: Gemma4DecoderLayerForwardReceipt,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub enum Gemma4DecoderLayerCachedKvInput<'a> {
    Projected {
        prior_key: &'a [f32],
        prior_value: &'a [f32],
    },
    Shared {
        producer_layer: usize,
        key: &'a [f32],
        value: &'a [f32],
    },
}

#[derive(Clone, Debug)]
pub struct Gemma4DecoderLayerCachedStep {
    pub receipt: Gemma4DecoderLayerCachedStepReceipt,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4DecoderLayerCachedStepReceipt {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_owner: &'static str,
    pub layer_idx: usize,
    pub layer_type: String,
    pub kv_mode: &'static str,
    pub shared_kv_producer_layer: Option<usize>,
    pub decode_position: usize,
    pub cache_seq_len: usize,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_key_value_groups: usize,
    pub mlp_width: usize,
    pub layer_scalar: f32,
    pub output_flat: Vec<f32>,
    pub stage_summaries: Value,
    pub semantic_contract: Value,
    pub elapsed_ms: f64,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gemma4DecoderLayerForwardReceipt {
    pub schema_version: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub execution_owner: &'static str,
    pub layer_idx: usize,
    pub layer_type: String,
    pub kv_mode: &'static str,
    pub shared_kv_producer_layer: Option<usize>,
    pub seq_len: usize,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_key_value_groups: usize,
    pub mlp_width: usize,
    pub layer_scalar: f32,
    pub output_shape: [usize; 2],
    pub output_flat: Vec<f32>,
    pub stage_summaries: Value,
    pub semantic_contract: Value,
    pub retained_tensor_count: usize,
    pub retained_source_bytes: usize,
    pub elapsed_ms: f64,
    pub execution_ready: bool,
    pub promotion_allowed: bool,
    pub route_allowed: bool,
}

enum Gemma4TensorStorage {
    Bf16(Vec<f32>),
    Q4_0 {
        mapped: Mmap,
        payload_start: usize,
        payload_end: usize,
    },
    Q8_0 {
        mapped: Mmap,
        payload_start: usize,
        payload_end: usize,
    },
}

pub(crate) struct Gemma4Tensor {
    pub(crate) shape: Vec<usize>,
    pub(crate) source_bytes: usize,
    storage: Gemma4TensorStorage,
}

pub(crate) type Bf16Tensor = Gemma4Tensor;

impl Gemma4Tensor {
    pub(crate) fn open(
        pack_root: &Path,
        tensor: &Value,
        role: &str,
    ) -> Result<Self, Gemma4DecoderLayerError> {
        let name = tensor
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| Gemma4DecoderLayerError::new(format!("{role}:tensor_name_missing")))?;
        validate_tensor_name(name, role)?;
        let shape = json_usize_array(tensor.get("shape"), &format!("{role}:shape"))?;
        if shape.is_empty() || shape.iter().any(|dimension| *dimension == 0) {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:shape_empty_or_zero:{shape:?}"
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
                ClassicTensorFormat::Bf16
            }
            ("q4_0", "Q4_0", 0) => {
                let contract = tensor
                    .get("ggml_quant_contract")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        Gemma4DecoderLayerError::new(format!(
                            "{role}:q4_quant_contract_missing"
                        ))
                    })?;
                if contract.get("id").and_then(Value::as_str) != Some("ggml_q4_0_g32_v1")
                    || contract.get("block_elements").and_then(Value::as_u64)
                        != Some(BLOCK_VALUES as u64)
                    || contract.get("block_bytes").and_then(Value::as_u64)
                        != Some(Q4_0_BLOCK_BYTES as u64)
                {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "{role}:q4_quant_contract_mismatch"
                    )));
                }
                ClassicTensorFormat::Q4_0
            }
            ("q8_0", "Q8_0", 0) => {
                let contract = tensor
                    .get("ggml_quant_contract")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        Gemma4DecoderLayerError::new(format!(
                            "{role}:q8_quant_contract_missing"
                        ))
                    })?;
                if contract.get("id").and_then(Value::as_str) != Some("ggml_q8_0_g32_v1")
                    || contract.get("block_elements").and_then(Value::as_u64)
                        != Some(BLOCK_VALUES as u64)
                    || contract.get("block_bytes").and_then(Value::as_u64)
                        != Some(Q8_0_BLOCK_BYTES as u64)
                {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "{role}:q8_quant_contract_mismatch"
                    )));
                }
                ClassicTensorFormat::Q8_0
            }
            _ => {
                return Err(Gemma4DecoderLayerError::new(format!(
                    "{role}:unsupported_tensor_format:source_dtype={source_dtype}:mlf_dtype={mlf_dtype}:ggml_type={ggml_type}:element_size={element_size}"
                )))
            }
        };

        let mlf_path = pack_root
            .join(format!("{name}_s000000.mlf"))
            .canonicalize()
            .map_err(|error| {
                Gemma4DecoderLayerError::new(format!("{role}:mlf_open_failed:{error}"))
            })?;
        if !mlf_path.starts_with(pack_root) {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:mlf_path_escapes_pack"
            )));
        }
        let file = File::open(&mlf_path).map_err(|error| {
            Gemma4DecoderLayerError::new(format!("{role}:mlf_open_failed:{error}"))
        })?;
        let mapped = unsafe { Mmap::map(&file) }
            .map_err(|error| Gemma4DecoderLayerError::new(format!("{role}:mmap_failed:{error}")))?;
        let (header, payload_start_u64) = parse_mlf_header_bytes(&mapped).map_err(|error| {
            Gemma4DecoderLayerError::new(format!("{role}:mlf_header_invalid:{error}"))
        })?;
        let expected_shape = shape.iter().map(|value| *value as u64).collect::<Vec<_>>();
        let expected_dtype = match format {
            ClassicTensorFormat::Bf16 => BF16_MLF_DTYPE,
            ClassicTensorFormat::Q4_0 | ClassicTensorFormat::Q8_0 => PACKED_MLF_DTYPE,
        };
        if header.version != 1
            || header.dtype != expected_dtype
            || header.tensor_name != name
            || header.shape != expected_shape
        {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:mlf_identity_mismatch:version={}:dtype={}:name={}:shape={:?}",
                header.version, header.dtype, header.tensor_name, header.shape
            )));
        }
        let elements = shape.iter().try_fold(1usize, |total, dimension| {
            total.checked_mul(*dimension).ok_or_else(|| {
                Gemma4DecoderLayerError::new(format!("{role}:element_count_overflow"))
            })
        })?;
        let expected_bytes = match format {
            ClassicTensorFormat::Bf16 => elements.checked_mul(BF16_BYTES),
            ClassicTensorFormat::Q4_0 => {
                if shape.len() != 2 || shape[1] % BLOCK_VALUES != 0 {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "{role}:q4_matrix_shape_invalid:{shape:?}"
                    )));
                }
                shape[0]
                    .checked_mul(shape[1] / BLOCK_VALUES)
                    .and_then(|blocks| blocks.checked_mul(Q4_0_BLOCK_BYTES))
            }
            ClassicTensorFormat::Q8_0 => {
                if shape.len() != 2 || shape[1] % BLOCK_VALUES != 0 {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "{role}:q8_matrix_shape_invalid:{shape:?}"
                    )));
                }
                shape[0]
                    .checked_mul(shape[1] / BLOCK_VALUES)
                    .and_then(|blocks| blocks.checked_mul(Q8_0_BLOCK_BYTES))
            }
        }
        .ok_or_else(|| Gemma4DecoderLayerError::new(format!("{role}:payload_size_overflow")))?;
        if header.payload_bytes != expected_bytes as u64 {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:payload_size_mismatch:{}!={expected_bytes}",
                header.payload_bytes
            )));
        }
        let payload_start = usize::try_from(payload_start_u64)
            .map_err(|_| Gemma4DecoderLayerError::new(format!("{role}:payload_start_overflow")))?;
        let payload_end = payload_start
            .checked_add(expected_bytes)
            .ok_or_else(|| Gemma4DecoderLayerError::new(format!("{role}:payload_end_overflow")))?;
        if payload_end > mapped.len() {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:payload_exceeds_file:{payload_end}>{}",
                mapped.len()
            )));
        }
        let storage = match format {
            ClassicTensorFormat::Bf16 => {
                let values = mapped[payload_start..payload_end]
                    .chunks_exact(BF16_BYTES)
                    .map(|raw| bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]])))
                    .collect::<Vec<_>>();
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "{role}:decoded_non_finite_value"
                    )));
                }
                Gemma4TensorStorage::Bf16(values)
            }
            ClassicTensorFormat::Q4_0 => Gemma4TensorStorage::Q4_0 {
                mapped,
                payload_start,
                payload_end,
            },
            ClassicTensorFormat::Q8_0 => Gemma4TensorStorage::Q8_0 {
                mapped,
                payload_start,
                payload_end,
            },
        };
        Ok(Self {
            shape,
            source_bytes: expected_bytes,
            storage,
        })
    }

    pub(crate) fn bf16_values(&self, role: &str) -> Result<&[f32], Gemma4DecoderLayerError> {
        match &self.storage {
            Gemma4TensorStorage::Bf16(values) => Ok(values),
            Gemma4TensorStorage::Q4_0 { .. } | Gemma4TensorStorage::Q8_0 { .. } => Err(
                Gemma4DecoderLayerError::new(format!("{role}:bf16_values_required")),
            ),
        }
    }

    pub(crate) fn project(
        &self,
        input: &[f32],
        input_rows: usize,
        role: &str,
    ) -> Result<Vec<f32>, Gemma4DecoderLayerError> {
        if self.shape.len() != 2 {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:expected_matrix:{:?}",
                self.shape
            )));
        }
        let rows = self.shape[0];
        let cols = self.shape[1];
        match &self.storage {
            Gemma4TensorStorage::Bf16(values) => {
                matmul_rows(values, rows, cols, input, input_rows, role)
            }
            Gemma4TensorStorage::Q4_0 {
                mapped,
                payload_start,
                payload_end,
            } => project_q4_0(
                &mapped[*payload_start..*payload_end],
                input,
                input_rows,
                cols,
                rows,
            )
            .map_err(|error| {
                Gemma4DecoderLayerError::new(format!("{role}:q4_projection_failed:{error}"))
            }),
            Gemma4TensorStorage::Q8_0 {
                mapped,
                payload_start,
                payload_end,
            } => project_q8_0(
                &mapped[*payload_start..*payload_end],
                input,
                input_rows,
                cols,
                rows,
            )
            .map_err(|error| {
                Gemma4DecoderLayerError::new(format!("{role}:q8_projection_failed:{error}"))
            }),
        }
    }

    fn project_geglu_pair(
        &self,
        up: &Self,
        input: &[f32],
        input_rows: usize,
        role: &str,
    ) -> Result<Vec<f32>, Gemma4DecoderLayerError> {
        if self.shape.len() != 2 || self.shape != up.shape {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:gate_up_shape_mismatch:{:?}!={:?}",
                self.shape, up.shape
            )));
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            if let (
                Gemma4TensorStorage::Q8_0 {
                    mapped: gate_mapped,
                    payload_start: gate_start,
                    payload_end: gate_end,
                },
                Gemma4TensorStorage::Q8_0 {
                    mapped: up_mapped,
                    payload_start: up_start,
                    payload_end: up_end,
                },
            ) = (&self.storage, &up.storage)
            {
                let output_dim = self.shape[0];
                let input_dim = self.shape[1];
                let gate_payload = &gate_mapped[*gate_start..*gate_end];
                let up_payload = &up_mapped[*up_start..*up_end];
                #[cfg(feature = "avxvnni-canary")]
                if gemma4_q8_avxvnni_enabled() {
                    let prepared =
                        lokai_quant_q4_q5_q8::quantize_activations_q8(input, input_rows, input_dim)
                            .map_err(|error| {
                                Gemma4DecoderLayerError::new(format!(
                                    "{role}:q8_activation_prepare_failed:{error}"
                                ))
                            })?;
                    let mut gate = project_prepared_q8_avxvnni(gate_payload, &prepared, output_dim)
                        .map_err(|error| {
                            Gemma4DecoderLayerError::new(format!(
                                "{role}:q8_vnni_gate_projection_failed:{error}"
                            ))
                        })?;
                    let up_values = project_prepared_q8_avxvnni(up_payload, &prepared, output_dim)
                        .map_err(|error| {
                            Gemma4DecoderLayerError::new(format!(
                                "{role}:q8_vnni_up_projection_failed:{error}"
                            ))
                        })?;
                    gelu_tanh_inplace(&mut gate);
                    for (value, up_value) in gate.iter_mut().zip(up_values) {
                        *value *= up_value;
                    }
                    return Ok(gate);
                }
                let result = if input_rows == 1 {
                    lokai_quant_q4_q5_q8::project_pb1_q8_geglu_interleaved_avx2(
                        gate_payload,
                        up_payload,
                        input,
                        input_dim,
                        output_dim,
                    )
                } else {
                    lokai_quant_q4_q5_q8::project_batch_q8_geglu_avx2(
                        gate_payload,
                        up_payload,
                        input,
                        input_rows,
                        input_dim,
                        output_dim,
                    )
                };
                return result.map_err(|error| {
                    Gemma4DecoderLayerError::new(format!(
                        "{role}:q8_geglu_projection_failed:{error}"
                    ))
                });
            }
        }

        let mut gate = self.project(input, input_rows, role)?;
        let up_values = up.project(input, input_rows, role)?;
        gelu_tanh_inplace(&mut gate);
        for (value, up_value) in gate.iter_mut().zip(up_values) {
            *value *= up_value;
        }
        Ok(gate)
    }

    pub(crate) fn storage_dtype(&self) -> &'static str {
        match &self.storage {
            Gemma4TensorStorage::Bf16(_) => "BF16",
            Gemma4TensorStorage::Q4_0 { .. } => "Q4_0",
            Gemma4TensorStorage::Q8_0 { .. } => "Q8_0",
        }
    }
}

#[derive(Clone, Copy)]
enum ClassicTensorFormat {
    Bf16,
    Q4_0,
    Q8_0,
}

pub struct Gemma4CpuDecoderLayer {
    pub(crate) sliding_window: Option<usize>,
    layer_idx: usize,
    layer_type: String,
    head_dim: usize,
    input_layernorm: Gemma4Tensor,
    attn_q: Gemma4Tensor,
    attn_k: Gemma4Tensor,
    attn_v: Gemma4Tensor,
    attn_o: Gemma4Tensor,
    attn_q_norm: Gemma4Tensor,
    attn_k_norm: Gemma4Tensor,
    post_attention_layernorm: Gemma4Tensor,
    pre_feedforward_layernorm: Gemma4Tensor,
    mlp_gate: Gemma4Tensor,
    mlp_up: Gemma4Tensor,
    mlp_down: Gemma4Tensor,
    post_feedforward_layernorm: Gemma4Tensor,
    per_layer_input_gate: Gemma4Tensor,
    per_layer_projection: Gemma4Tensor,
    post_per_layer_input_norm: Gemma4Tensor,
    layer_scalar: Gemma4Tensor,
}

impl Gemma4CpuDecoderLayer {
    pub fn open(
        bindings_json_path: impl AsRef<Path>,
        pack_dir: impl AsRef<Path>,
        layer_idx: usize,
    ) -> Result<Self, Gemma4DecoderLayerError> {
        let bindings_json_path = bindings_json_path.as_ref();
        let metadata = fs::metadata(bindings_json_path).map_err(|error| {
            Gemma4DecoderLayerError::new(format!("bindings_metadata_failed:{error}"))
        })?;
        if metadata.len() == 0 || metadata.len() > MAX_BINDINGS_JSON_BYTES {
            return Err(Gemma4DecoderLayerError::new(format!(
                "bindings_size_invalid:{}",
                metadata.len()
            )));
        }
        let raw = fs::read(bindings_json_path).map_err(|error| {
            Gemma4DecoderLayerError::new(format!("bindings_read_failed:{error}"))
        })?;
        let bindings: Value = serde_json::from_slice(&raw).map_err(|error| {
            Gemma4DecoderLayerError::new(format!("bindings_json_failed:{error}"))
        })?;
        Self::open_from_bindings(&bindings, pack_dir, layer_idx)
    }

    pub fn open_from_bindings(
        bindings: &Value,
        pack_dir: impl AsRef<Path>,
        layer_idx: usize,
    ) -> Result<Self, Gemma4DecoderLayerError> {
        if !bindings
            .get("binding_loader_ok")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Gemma4DecoderLayerError::new(
                "gemma4_tensor_bindings_not_ok_for_decoder_layer",
            ));
        }
        let layer = bindings
            .get("layer_bindings")
            .and_then(Value::as_array)
            .and_then(|layers| {
                layers.iter().find(|entry| {
                    entry.get("layer").and_then(Value::as_u64) == Some(layer_idx as u64)
                })
            })
            .ok_or_else(|| {
                Gemma4DecoderLayerError::new(format!("layer_binding_missing:{layer_idx}"))
            })?;
        let layer_type = layer
            .get("layer_type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if layer_type != "sliding_attention" && layer_type != "full_attention" {
            return Err(Gemma4DecoderLayerError::new(format!(
                "gemma4_unknown_layer_type:{layer_type}"
            )));
        }
        let head_dim = layer
            .get("attention_head_dim")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(Gemma4DecoderLayerError::new(format!(
                "gemma4_invalid_head_dim:{head_dim}"
            )));
        }
        let rows = layer
            .get("bindings")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                Gemma4DecoderLayerError::new(format!("layer_bindings_array_missing:{layer_idx}"))
            })?;
        let pack_root = pack_dir.as_ref().canonicalize().map_err(|error| {
            Gemma4DecoderLayerError::new(format!("pack_dir_open_failed:{error}"))
        })?;
        let open_role = |role: &str| -> Result<Gemma4Tensor, Gemma4DecoderLayerError> {
            let tensor = rows
                .iter()
                .find(|entry| entry.get("role").and_then(Value::as_str) == Some(role))
                .and_then(|entry| entry.get("tensor"))
                .ok_or_else(|| {
                    Gemma4DecoderLayerError::new(format!(
                        "layer_role_tensor_missing:layer={layer_idx}:role={role}"
                    ))
                })?;
            Gemma4Tensor::open(&pack_root, tensor, role)
        };
        for role in REQUIRED_ROLES {
            if !rows
                .iter()
                .any(|entry| entry.get("role").and_then(Value::as_str) == Some(role))
            {
                return Err(Gemma4DecoderLayerError::new(format!(
                    "layer_role_missing:layer={layer_idx}:role={role}"
                )));
            }
        }
        Ok(Self {
            layer_idx,
            sliding_window: (layer_type == "sliding_attention").then_some(512),
            layer_type,
            head_dim,
            input_layernorm: open_role("input_layernorm")?,
            attn_q: open_role("attn_q")?,
            attn_k: open_role("attn_k")?,
            attn_v: open_role("attn_v")?,
            attn_o: open_role("attn_o")?,
            attn_q_norm: open_role("attn_q_norm")?,
            attn_k_norm: open_role("attn_k_norm")?,
            post_attention_layernorm: open_role("post_attention_layernorm")?,
            pre_feedforward_layernorm: open_role("pre_feedforward_layernorm")?,
            mlp_gate: open_role("mlp_gate")?,
            mlp_up: open_role("mlp_up")?,
            mlp_down: open_role("mlp_down")?,
            post_feedforward_layernorm: open_role("post_feedforward_layernorm")?,
            per_layer_input_gate: open_role("per_layer_input_gate")?,
            per_layer_projection: open_role("per_layer_projection")?,
            post_per_layer_input_norm: open_role("post_per_layer_input_norm")?,
            layer_scalar: open_role("layer_scalar")?,
        })
    }

    pub fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    pub fn retained_source_bytes(&self) -> usize {
        self.tensors()
            .iter()
            .map(|tensor| tensor.source_bytes)
            .sum()
    }

    pub fn forward(
        &self,
        hidden_in: &[f32],
        per_layer_inputs_flat: &[f32],
        seq_len: usize,
        layer_count: usize,
        layer_width: usize,
        rms_eps: f32,
        kv_input: Gemma4DecoderLayerKvInput<'_>,
    ) -> Result<Gemma4DecoderLayerForwardReceipt, Gemma4DecoderLayerError> {
        self.forward_with_kv(
            hidden_in,
            per_layer_inputs_flat,
            seq_len,
            layer_count,
            layer_width,
            rms_eps,
            kv_input,
        )
        .map(|result| result.receipt)
    }

    pub fn forward_with_kv(
        &self,
        hidden_in: &[f32],
        per_layer_inputs_flat: &[f32],
        seq_len: usize,
        layer_count: usize,
        layer_width: usize,
        rms_eps: f32,
        kv_input: Gemma4DecoderLayerKvInput<'_>,
    ) -> Result<Gemma4DecoderLayerForward, Gemma4DecoderLayerError> {
        let started = Instant::now();
        if seq_len == 0 || layer_count == 0 || layer_width == 0 {
            return Err(Gemma4DecoderLayerError::new(
                "decoder_layer_shape_contains_zero",
            ));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(Gemma4DecoderLayerError::new(
                "rms_eps_must_be_positive_finite",
            ));
        }
        if hidden_in.iter().any(|value| !value.is_finite())
            || per_layer_inputs_flat.iter().any(|value| !value.is_finite())
        {
            return Err(Gemma4DecoderLayerError::new(
                "decoder_layer_input_contains_non_finite_value",
            ));
        }
        let hidden_size = self.expect_vector(&self.input_layernorm, "input_layernorm")?;
        if hidden_in.len() != seq_len.saturating_mul(hidden_size) {
            return Err(Gemma4DecoderLayerError::new(format!(
                "decoder_layer_hidden_len_mismatch:{}!={}",
                hidden_in.len(),
                seq_len.saturating_mul(hidden_size)
            )));
        }
        let per_layer_input = select_per_layer_input(
            per_layer_inputs_flat,
            seq_len,
            layer_count,
            layer_width,
            self.layer_idx,
        )?;

        let (q_rows, q_cols) = self.expect_matrix(&self.attn_q, "attn_q")?;
        let (k_rows, k_cols) = self.expect_matrix(&self.attn_k, "attn_k")?;
        let (v_rows, v_cols) = self.expect_matrix(&self.attn_v, "attn_v")?;
        let (o_rows, o_cols) = self.expect_matrix(&self.attn_o, "attn_o")?;
        if q_rows % self.head_dim != 0 || k_rows % self.head_dim != 0 || v_rows % self.head_dim != 0
        {
            return Err(Gemma4DecoderLayerError::new(
                "decoder_layer_projection_not_head_aligned",
            ));
        }
        let heads = q_rows / self.head_dim;
        let kv_heads = k_rows / self.head_dim;
        if v_rows != k_rows
            || q_cols != hidden_size
            || k_cols != hidden_size
            || v_cols != hidden_size
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
        {
            return Err(Gemma4DecoderLayerError::new(format!(
                "decoder_layer_qkv_shape_mismatch:q={:?}:k={:?}:v={:?}:hidden={hidden_size}",
                self.attn_q.shape, self.attn_k.shape, self.attn_v.shape
            )));
        }
        if [o_rows, o_cols] != [hidden_size, q_rows] {
            return Err(Gemma4DecoderLayerError::new(format!(
                "decoder_layer_attn_o_shape_mismatch:{:?}",
                self.attn_o.shape
            )));
        }
        self.expect_shape(&self.attn_q_norm, &[self.head_dim], "attn_q_norm")?;
        self.expect_shape(&self.attn_k_norm, &[self.head_dim], "attn_k_norm")?;
        for (tensor, role) in [
            (&self.post_attention_layernorm, "post_attention_layernorm"),
            (&self.pre_feedforward_layernorm, "pre_feedforward_layernorm"),
            (
                &self.post_feedforward_layernorm,
                "post_feedforward_layernorm",
            ),
            (&self.post_per_layer_input_norm, "post_per_layer_input_norm"),
        ] {
            self.expect_shape(tensor, &[hidden_size], role)?;
        }
        let (mlp_rows, mlp_cols) = self.expect_matrix(&self.mlp_gate, "mlp_gate")?;
        self.expect_shape(&self.mlp_up, &[mlp_rows, mlp_cols], "mlp_up")?;
        self.expect_shape(&self.mlp_down, &[hidden_size, mlp_rows], "mlp_down")?;
        if mlp_cols != hidden_size {
            return Err(Gemma4DecoderLayerError::new(format!(
                "decoder_layer_mlp_hidden_mismatch:{mlp_cols}!={hidden_size}"
            )));
        }
        self.expect_shape(
            &self.per_layer_input_gate,
            &[layer_width, hidden_size],
            "per_layer_input_gate",
        )?;
        self.expect_shape(
            &self.per_layer_projection,
            &[hidden_size, layer_width],
            "per_layer_projection",
        )?;
        self.expect_shape(&self.layer_scalar, &[1], "layer_scalar")?;
        let scalar = self.layer_scalar.bf16_values("layer_scalar")?[0];

        let mut hidden = hidden_in.to_vec();
        let mut normed_hidden = Vec::with_capacity(hidden.len());
        for row in hidden.chunks_exact(hidden_size) {
            normed_hidden.extend(rmsnorm_weighted(
                row,
                self.input_layernorm.bf16_values("input_layernorm")?,
                rms_eps,
            ));
        }
        let mut q = self.attn_q.project(&normed_hidden, seq_len, "attn_q")?;
        let projected_kv = matches!(kv_input, Gemma4DecoderLayerKvInput::Projected);
        let (mut k, mut v, k_source, v_source, producer_layer, kv_mode) = match kv_input {
            Gemma4DecoderLayerKvInput::Projected => (
                self.attn_k.project(&normed_hidden, seq_len, "attn_k")?,
                self.attn_v.project(&normed_hidden, seq_len, "attn_v")?,
                "projected_rope",
                "projected_v_norm_no_scale",
                None,
                "projected",
            ),
            Gemma4DecoderLayerKvInput::SyntheticShared { producer_layer } => (
                synthetic_shared_kv(seq_len, kv_heads, self.head_dim, self.layer_idx, true),
                synthetic_shared_kv(seq_len, kv_heads, self.head_dim, self.layer_idx, false),
                "synthetic_shared_layers",
                "synthetic_shared_layers",
                Some(producer_layer),
                "shared",
            ),
            Gemma4DecoderLayerKvInput::Shared {
                producer_layer,
                key,
                value,
            } => {
                let expected_k = seq_len.saturating_mul(k_rows);
                let expected_v = seq_len.saturating_mul(v_rows);
                if key.len() != expected_k || value.len() != expected_v {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "decoder_layer_shared_kv_len_mismatch:producer={producer_layer}:k={}!={expected_k}:v={}!={expected_v}",
                        key.len(),
                        value.len()
                    )));
                }
                if key.iter().chain(value.iter()).any(|item| !item.is_finite()) {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "decoder_layer_shared_kv_non_finite:producer={producer_layer}"
                    )));
                }
                (
                    key.to_vec(),
                    value.to_vec(),
                    "shared_cache",
                    "shared_cache",
                    Some(producer_layer),
                    "shared",
                )
            }
        };
        for pos in 0..seq_len {
            let q_start = pos * q_rows;
            rmsnorm_heads_weighted(
                &mut q[q_start..q_start + q_rows],
                self.head_dim,
                self.attn_q_norm.bf16_values("attn_q_norm")?,
                rms_eps,
            )?;
            apply_rope_split_inplace(
                &mut q[q_start..q_start + q_rows],
                self.head_dim,
                pos,
                &self.layer_type,
            )?;
            if projected_kv {
                let k_start = pos * k_rows;
                let v_start = pos * v_rows;
                rmsnorm_heads_weighted(
                    &mut k[k_start..k_start + k_rows],
                    self.head_dim,
                    self.attn_k_norm.bf16_values("attn_k_norm")?,
                    rms_eps,
                )?;
                rmsnorm_heads_plain(&mut v[v_start..v_start + v_rows], self.head_dim, rms_eps)?;
                apply_rope_split_inplace(
                    &mut k[k_start..k_start + k_rows],
                    self.head_dim,
                    pos,
                    &self.layer_type,
                )?;
            }
        }
        let rope_meta = rope_metadata(self.head_dim, &self.layer_type);
        let repeats = heads / kv_heads;
        let mut attn_concat = vec![0.0f32; seq_len * q_rows];
        let mut attention_head0_weights = Vec::with_capacity(16);
        let mut scores = Vec::new();
        for pos in 0..seq_len {
            let start = (pos + 1).saturating_sub(self.sliding_window.unwrap_or(usize::MAX));
            scores.resize(pos + 1 - start, 0.0f32);
            for head in 0..heads {
                let kv_head = head / repeats;
                let q_base = pos * q_rows + head * self.head_dim;
                for key_pos in start..=pos {
                    let k_base = key_pos * k_rows + kv_head * self.head_dim;
                    let mut dot = 0.0f32;
                    for dimension in 0..self.head_dim {
                        dot += q[q_base + dimension] * k[k_base + dimension];
                    }
                    scores[key_pos - start] = dot;
                }
                softmax_inplace(&mut scores);
                if head == 0 && attention_head0_weights.len() < 16 {
                    let take = scores.len().min(16 - attention_head0_weights.len());
                    attention_head0_weights.extend_from_slice(&scores[..take]);
                }
                let out_base = pos * q_rows + head * self.head_dim;
                for key_pos in start..=pos {
                    let weight = scores[key_pos - start];
                    let v_base = key_pos * v_rows + kv_head * self.head_dim;
                    for dimension in 0..self.head_dim {
                        attn_concat[out_base + dimension] += weight * v[v_base + dimension];
                    }
                }
            }
        }
        let mut attn_out = self.attn_o.project(&attn_concat, seq_len, "attn_o")?;
        for pos in 0..seq_len {
            let start = pos * hidden_size;
            let normed = rmsnorm_weighted(
                &attn_out[start..start + hidden_size],
                self.post_attention_layernorm
                    .bf16_values("post_attention_layernorm")?,
                rms_eps,
            );
            attn_out[start..start + hidden_size].copy_from_slice(&normed);
            for index in 0..hidden_size {
                hidden[start + index] += attn_out[start + index];
            }
        }

        let mut ffn_input = Vec::with_capacity(hidden.len());
        for row in hidden.chunks_exact(hidden_size) {
            ffn_input.extend(rmsnorm_weighted(
                row,
                self.pre_feedforward_layernorm
                    .bf16_values("pre_feedforward_layernorm")?,
                rms_eps,
            ));
        }
        let gate =
            self.mlp_gate
                .project_geglu_pair(&self.mlp_up, &ffn_input, seq_len, "mlp_gate_up")?;
        let mut ffn_out = self.mlp_down.project(&gate, seq_len, "mlp_down")?;
        for pos in 0..seq_len {
            let start = pos * hidden_size;
            let normed = rmsnorm_weighted(
                &ffn_out[start..start + hidden_size],
                self.post_feedforward_layernorm
                    .bf16_values("post_feedforward_layernorm")?,
                rms_eps,
            );
            ffn_out[start..start + hidden_size].copy_from_slice(&normed);
            for index in 0..hidden_size {
                hidden[start + index] += ffn_out[start + index];
            }
        }

        let mut per_gate =
            self.per_layer_input_gate
                .project(&hidden, seq_len, "per_layer_input_gate")?;
        gelu_tanh_inplace(&mut per_gate);
        for (value, input) in per_gate.iter_mut().zip(per_layer_input.iter().copied()) {
            *value *= input;
        }
        let mut per_branch =
            self.per_layer_projection
                .project(&per_gate, seq_len, "per_layer_projection")?;
        for pos in 0..seq_len {
            let start = pos * hidden_size;
            let normed = rmsnorm_weighted(
                &per_branch[start..start + hidden_size],
                self.post_per_layer_input_norm
                    .bf16_values("post_per_layer_input_norm")?,
                rms_eps,
            );
            per_branch[start..start + hidden_size].copy_from_slice(&normed);
            for index in 0..hidden_size {
                hidden[start + index] =
                    (hidden[start + index] + per_branch[start + index]) * scalar;
            }
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Gemma4DecoderLayerError::new(
                "decoder_layer_produced_non_finite_value",
            ));
        }

        let receipt = Gemma4DecoderLayerForwardReceipt {
            schema_version: "lokai.gemma4.model-owned-cpu-decoder-layer.v1",
            ok: true,
            status: "passed_fail_closed",
            execution_owner: "lokai_model_gemma4",
            layer_idx: self.layer_idx,
            layer_type: self.layer_type.clone(),
            kv_mode,
            shared_kv_producer_layer: producer_layer,
            seq_len,
            hidden_size,
            head_dim: self.head_dim,
            num_attention_heads: heads,
            num_key_value_heads: kv_heads,
            num_key_value_groups: repeats,
            mlp_width: mlp_rows,
            layer_scalar: scalar,
            output_shape: [seq_len, hidden_size],
            output_flat: hidden.clone(),
            stage_summaries: json!({
                "input_hidden": summary(&hidden_in, 8),
                "selected_per_layer_input": summary(&per_layer_input, 8),
                "q_rope": summary(&q, 8),
                "k": {"source": k_source, "summary": summary(&k, 8)},
                "v": {"source": v_source, "summary": summary(&v, 8)},
                "attention_head0_weights": summary(&attention_head0_weights, 16),
                "attention_output": summary(&attn_out, 8),
                "ffn_output": summary(&ffn_out, 8),
                "per_layer_branch": summary(&per_branch, 8),
                "layer_output": summary(&hidden, 8),
            }),
            semantic_contract: json!({
                "storage_dtype": self.storage_dtype_summary(),
                "compute_dtype": "f32",
                "rmsnorm_plus_one": false,
                "activation": "native_tanh_gelu",
                "attention_scaling": 1.0,
                "attention_softcap": null,
                "v_norm_with_scale": false,
                "rope": rope_meta,
                "kv_mode": kv_mode,
                "kv_source": {
                    "k": k_source,
                    "v": v_source,
                    "producer_layer": producer_layer,
                }
            }),
            retained_tensor_count: REQUIRED_ROLES.len(),
            retained_source_bytes: self.retained_source_bytes(),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
        };
        Ok(Gemma4DecoderLayerForward {
            receipt,
            key: k,
            value: v,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached_step(
        &self,
        hidden_in: &[f32],
        per_layer_inputs_flat: &[f32],
        layer_count: usize,
        layer_width: usize,
        abs_pos: usize,
        rms_eps: f32,
        kv_input: Gemma4DecoderLayerCachedKvInput<'_>,
    ) -> Result<Gemma4DecoderLayerCachedStep, Gemma4DecoderLayerError> {
        let started = Instant::now();
        if layer_count == 0 || layer_width == 0 {
            return Err(Gemma4DecoderLayerError::new(
                "cached_step_shape_contains_zero",
            ));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(Gemma4DecoderLayerError::new(
                "rms_eps_must_be_positive_finite",
            ));
        }
        if hidden_in.iter().any(|value| !value.is_finite())
            || per_layer_inputs_flat.iter().any(|value| !value.is_finite())
        {
            return Err(Gemma4DecoderLayerError::new(
                "cached_step_input_contains_non_finite_value",
            ));
        }
        let hidden_size = self.expect_vector(&self.input_layernorm, "input_layernorm")?;
        if hidden_in.len() != hidden_size {
            return Err(Gemma4DecoderLayerError::new(format!(
                "cached_step_hidden_len_mismatch:{}!={hidden_size}",
                hidden_in.len()
            )));
        }
        let per_layer_input = select_per_layer_input(
            per_layer_inputs_flat,
            1,
            layer_count,
            layer_width,
            self.layer_idx,
        )?;

        let (q_rows, q_cols) = self.expect_matrix(&self.attn_q, "attn_q")?;
        let (k_rows, k_cols) = self.expect_matrix(&self.attn_k, "attn_k")?;
        let (v_rows, v_cols) = self.expect_matrix(&self.attn_v, "attn_v")?;
        let (o_rows, o_cols) = self.expect_matrix(&self.attn_o, "attn_o")?;
        if q_rows % self.head_dim != 0 || k_rows % self.head_dim != 0 || v_rows % self.head_dim != 0
        {
            return Err(Gemma4DecoderLayerError::new(
                "cached_step_projection_not_head_aligned",
            ));
        }
        let heads = q_rows / self.head_dim;
        let kv_heads = k_rows / self.head_dim;
        if v_rows != k_rows
            || q_cols != hidden_size
            || k_cols != hidden_size
            || v_cols != hidden_size
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
        {
            return Err(Gemma4DecoderLayerError::new(format!(
                "cached_step_qkv_shape_mismatch:q={:?}:k={:?}:v={:?}:hidden={hidden_size}",
                self.attn_q.shape, self.attn_k.shape, self.attn_v.shape
            )));
        }
        if [o_rows, o_cols] != [hidden_size, q_rows] {
            return Err(Gemma4DecoderLayerError::new(format!(
                "cached_step_attn_o_shape_mismatch:{:?}",
                self.attn_o.shape
            )));
        }
        self.expect_shape(&self.attn_q_norm, &[self.head_dim], "attn_q_norm")?;
        self.expect_shape(&self.attn_k_norm, &[self.head_dim], "attn_k_norm")?;
        for (tensor, role) in [
            (&self.post_attention_layernorm, "post_attention_layernorm"),
            (&self.pre_feedforward_layernorm, "pre_feedforward_layernorm"),
            (
                &self.post_feedforward_layernorm,
                "post_feedforward_layernorm",
            ),
            (&self.post_per_layer_input_norm, "post_per_layer_input_norm"),
        ] {
            self.expect_shape(tensor, &[hidden_size], role)?;
        }
        let (mlp_rows, mlp_cols) = self.expect_matrix(&self.mlp_gate, "mlp_gate")?;
        self.expect_shape(&self.mlp_up, &[mlp_rows, mlp_cols], "mlp_up")?;
        self.expect_shape(&self.mlp_down, &[hidden_size, mlp_rows], "mlp_down")?;
        if mlp_cols != hidden_size {
            return Err(Gemma4DecoderLayerError::new(format!(
                "cached_step_mlp_hidden_mismatch:{mlp_cols}!={hidden_size}"
            )));
        }
        self.expect_shape(
            &self.per_layer_input_gate,
            &[layer_width, hidden_size],
            "per_layer_input_gate",
        )?;
        self.expect_shape(
            &self.per_layer_projection,
            &[hidden_size, layer_width],
            "per_layer_projection",
        )?;
        self.expect_shape(&self.layer_scalar, &[1], "layer_scalar")?;
        let scalar = self.layer_scalar.bf16_values("layer_scalar")?[0];

        let mut hidden = hidden_in.to_vec();
        let normed_hidden = rmsnorm_weighted(
            &hidden,
            self.input_layernorm.bf16_values("input_layernorm")?,
            rms_eps,
        );
        let mut q = self.attn_q.project(&normed_hidden, 1, "attn_q")?;
        rmsnorm_heads_weighted(
            &mut q,
            self.head_dim,
            self.attn_q_norm.bf16_values("attn_q_norm")?,
            rms_eps,
        )?;
        apply_rope_split_inplace(&mut q, self.head_dim, abs_pos, &self.layer_type)?;

        let absolute_len = abs_pos
            .checked_add(1)
            .ok_or_else(|| Gemma4DecoderLayerError::new("cache_seq_len_overflow"))?;
        let cache_seq_len = absolute_len.min(self.sliding_window.unwrap_or(usize::MAX));
        let (k, v, k_source, v_source, producer_layer, kv_mode) = match kv_input {
            Gemma4DecoderLayerCachedKvInput::Projected {
                prior_key,
                prior_value,
            } => {
                // Positions remain absolute for RoPE. Only local K/V can be discarded.
                let prior_rows = abs_pos.min(self.sliding_window.unwrap_or(usize::MAX));
                let expected_prior_k = prior_rows
                    .checked_mul(k_rows)
                    .ok_or_else(|| Gemma4DecoderLayerError::new("prior_key_len_overflow"))?;
                let expected_prior_v = prior_rows
                    .checked_mul(v_rows)
                    .ok_or_else(|| Gemma4DecoderLayerError::new("prior_value_len_overflow"))?;
                let full_prior = prior_key.len() == abs_pos.saturating_mul(k_rows)
                    && prior_value.len() == abs_pos.saturating_mul(v_rows);
                if !full_prior
                    && (prior_key.len() != expected_prior_k
                        || prior_value.len() != expected_prior_v)
                {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "cached_step_prior_kv_len_mismatch:k={}!={expected_prior_k}:v={}!={expected_prior_v}",
                        prior_key.len(),
                        prior_value.len()
                    )));
                }
                let prior_key = &prior_key[prior_key.len() - (cache_seq_len - 1) * k_rows..];
                let prior_value = &prior_value[prior_value.len() - (cache_seq_len - 1) * v_rows..];
                if prior_key
                    .iter()
                    .chain(prior_value.iter())
                    .any(|value| !value.is_finite())
                {
                    return Err(Gemma4DecoderLayerError::new(
                        "cached_step_prior_kv_contains_non_finite_value",
                    ));
                }
                let mut key_new = self.attn_k.project(&normed_hidden, 1, "attn_k")?;
                let mut value_new = self.attn_v.project(&normed_hidden, 1, "attn_v")?;
                rmsnorm_heads_weighted(
                    &mut key_new,
                    self.head_dim,
                    self.attn_k_norm.bf16_values("attn_k_norm")?,
                    rms_eps,
                )?;
                rmsnorm_heads_plain(&mut value_new, self.head_dim, rms_eps)?;
                apply_rope_split_inplace(&mut key_new, self.head_dim, abs_pos, &self.layer_type)?;
                let mut key = Vec::with_capacity(expected_prior_k + k_rows);
                key.extend_from_slice(prior_key);
                key.extend(key_new);
                let mut value = Vec::with_capacity(expected_prior_v + v_rows);
                value.extend_from_slice(prior_value);
                value.extend(value_new);
                (
                    key,
                    value,
                    "projected_rope_cached_append",
                    "projected_v_norm_cached_append",
                    None,
                    "projected_cached",
                )
            }
            Gemma4DecoderLayerCachedKvInput::Shared {
                producer_layer,
                key,
                value,
            } => {
                let expected_k = cache_seq_len
                    .checked_mul(k_rows)
                    .ok_or_else(|| Gemma4DecoderLayerError::new("shared_key_len_overflow"))?;
                let expected_v = cache_seq_len
                    .checked_mul(v_rows)
                    .ok_or_else(|| Gemma4DecoderLayerError::new("shared_value_len_overflow"))?;
                if key.len() != expected_k || value.len() != expected_v {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "cached_step_shared_kv_len_mismatch:producer={producer_layer}:k={}!={expected_k}:v={}!={expected_v}",
                        key.len(),
                        value.len()
                    )));
                }
                if key.iter().chain(value.iter()).any(|item| !item.is_finite()) {
                    return Err(Gemma4DecoderLayerError::new(format!(
                        "cached_step_shared_kv_non_finite:producer={producer_layer}"
                    )));
                }
                (
                    key.to_vec(),
                    value.to_vec(),
                    "shared_incremental_cache",
                    "shared_incremental_cache",
                    Some(producer_layer),
                    "shared_cached",
                )
            }
        };

        let repeats = heads / kv_heads;
        let mut attn_concat = vec![0.0f32; q_rows];
        let mut attention_head0_weights = Vec::new();
        let mut scores = vec![0.0f32; cache_seq_len];
        for head in 0..heads {
            let kv_head = head / repeats;
            let q_base = head * self.head_dim;
            for key_pos in 0..cache_seq_len {
                let k_base = key_pos * k_rows + kv_head * self.head_dim;
                let mut dot = 0.0f32;
                for dimension in 0..self.head_dim {
                    dot += q[q_base + dimension] * k[k_base + dimension];
                }
                scores[key_pos] = dot;
            }
            softmax_inplace(&mut scores);
            if head == 0 {
                attention_head0_weights.extend_from_slice(&scores[..scores.len().min(16)]);
            }
            let out_base = head * self.head_dim;
            for key_pos in 0..cache_seq_len {
                let weight = scores[key_pos];
                let v_base = key_pos * v_rows + kv_head * self.head_dim;
                for dimension in 0..self.head_dim {
                    attn_concat[out_base + dimension] += weight * v[v_base + dimension];
                }
            }
        }
        let mut attn_out = self.attn_o.project(&attn_concat, 1, "attn_o")?;
        let normed_attn = rmsnorm_weighted(
            &attn_out,
            self.post_attention_layernorm
                .bf16_values("post_attention_layernorm")?,
            rms_eps,
        );
        attn_out.copy_from_slice(&normed_attn);
        for index in 0..hidden_size {
            hidden[index] += attn_out[index];
        }

        let ffn_input = rmsnorm_weighted(
            &hidden,
            self.pre_feedforward_layernorm
                .bf16_values("pre_feedforward_layernorm")?,
            rms_eps,
        );
        let gate = self
            .mlp_gate
            .project_geglu_pair(&self.mlp_up, &ffn_input, 1, "mlp_gate_up")?;
        let mut ffn_out = self.mlp_down.project(&gate, 1, "mlp_down")?;
        let normed_ffn = rmsnorm_weighted(
            &ffn_out,
            self.post_feedforward_layernorm
                .bf16_values("post_feedforward_layernorm")?,
            rms_eps,
        );
        ffn_out.copy_from_slice(&normed_ffn);
        for index in 0..hidden_size {
            hidden[index] += ffn_out[index];
        }

        let mut per_gate = self
            .per_layer_input_gate
            .project(&hidden, 1, "per_layer_input_gate")?;
        gelu_tanh_inplace(&mut per_gate);
        for (value, input) in per_gate.iter_mut().zip(per_layer_input.iter().copied()) {
            *value *= input;
        }
        let mut per_branch =
            self.per_layer_projection
                .project(&per_gate, 1, "per_layer_projection")?;
        let normed_per = rmsnorm_weighted(
            &per_branch,
            self.post_per_layer_input_norm
                .bf16_values("post_per_layer_input_norm")?,
            rms_eps,
        );
        per_branch.copy_from_slice(&normed_per);
        for index in 0..hidden_size {
            hidden[index] = (hidden[index] + per_branch[index]) * scalar;
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Gemma4DecoderLayerError::new(
                "cached_step_produced_non_finite_value",
            ));
        }

        let receipt = Gemma4DecoderLayerCachedStepReceipt {
            schema_version: "lokai.gemma4.model-owned-cpu-decoder-layer-cached-step.v1",
            ok: true,
            status: "passed_fail_closed",
            execution_owner: "lokai_model_gemma4",
            layer_idx: self.layer_idx,
            layer_type: self.layer_type.clone(),
            kv_mode,
            shared_kv_producer_layer: producer_layer,
            decode_position: abs_pos,
            cache_seq_len,
            hidden_size,
            head_dim: self.head_dim,
            num_attention_heads: heads,
            num_key_value_heads: kv_heads,
            num_key_value_groups: repeats,
            mlp_width: mlp_rows,
            layer_scalar: scalar,
            output_flat: hidden.clone(),
            stage_summaries: json!({
                "input_hidden": summary(hidden_in, 8),
                "selected_per_layer_input": summary(&per_layer_input, 8),
                "q_rope": summary(&q, 8),
                "k": {"source": k_source, "summary": summary(&k, 8)},
                "v": {"source": v_source, "summary": summary(&v, 8)},
                "attention_head0_weights": summary(&attention_head0_weights, 16),
                "attention_output": summary(&attn_out, 8),
                "ffn_output": summary(&ffn_out, 8),
                "per_layer_branch": summary(&per_branch, 8),
                "layer_output": summary(&hidden, 8),
            }),
            semantic_contract: json!({
                "storage_dtype": self.storage_dtype_summary(),
                "compute_dtype": "f32",
                "rmsnorm_plus_one": false,
                "activation": "native_tanh_gelu",
                "attention_scaling": 1.0,
                "attention_softcap": null,
                "v_norm_with_scale": false,
                "rope": rope_metadata(self.head_dim, &self.layer_type),
                "kv_mode": kv_mode,
                "kv_source": {
                    "k": k_source,
                    "v": v_source,
                    "producer_layer": producer_layer,
                }
            }),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            execution_ready: false,
            promotion_allowed: false,
            route_allowed: false,
        };
        Ok(Gemma4DecoderLayerCachedStep {
            receipt,
            key: k,
            value: v,
        })
    }

    fn tensors(&self) -> [&Gemma4Tensor; 17] {
        [
            &self.input_layernorm,
            &self.attn_q,
            &self.attn_k,
            &self.attn_v,
            &self.attn_o,
            &self.attn_q_norm,
            &self.attn_k_norm,
            &self.post_attention_layernorm,
            &self.pre_feedforward_layernorm,
            &self.mlp_gate,
            &self.mlp_up,
            &self.mlp_down,
            &self.post_feedforward_layernorm,
            &self.per_layer_input_gate,
            &self.per_layer_projection,
            &self.post_per_layer_input_norm,
            &self.layer_scalar,
        ]
    }

    fn storage_dtype_summary(&self) -> String {
        let mut dtypes = Vec::new();
        for tensor in self.tensors() {
            let dtype = tensor.storage_dtype();
            if !dtypes.contains(&dtype) {
                dtypes.push(dtype);
            }
        }
        dtypes.join("+")
    }

    fn expect_vector(
        &self,
        tensor: &Gemma4Tensor,
        role: &str,
    ) -> Result<usize, Gemma4DecoderLayerError> {
        if tensor.shape.len() != 1 {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:expected_vector:{:?}",
                tensor.shape
            )));
        }
        Ok(tensor.shape[0])
    }

    fn expect_matrix(
        &self,
        tensor: &Gemma4Tensor,
        role: &str,
    ) -> Result<(usize, usize), Gemma4DecoderLayerError> {
        if tensor.shape.len() != 2 {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:expected_matrix:{:?}",
                tensor.shape
            )));
        }
        Ok((tensor.shape[0], tensor.shape[1]))
    }

    fn expect_shape(
        &self,
        tensor: &Gemma4Tensor,
        expected: &[usize],
        role: &str,
    ) -> Result<(), Gemma4DecoderLayerError> {
        if tensor.shape != expected {
            return Err(Gemma4DecoderLayerError::new(format!(
                "{role}:shape_mismatch:{:?}!={expected:?}",
                tensor.shape
            )));
        }
        Ok(())
    }
}

fn validate_tensor_name(name: &str, role: &str) -> Result<(), Gemma4DecoderLayerError> {
    if name.is_empty()
        || name.len() > 16 * 1024
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(Gemma4DecoderLayerError::new(format!(
            "{role}:tensor_name_not_path_safe"
        )));
    }
    Ok(())
}

fn json_usize_array(
    value: Option<&Value>,
    label: &str,
) -> Result<Vec<usize>, Gemma4DecoderLayerError> {
    value
        .and_then(Value::as_array)
        .ok_or_else(|| Gemma4DecoderLayerError::new(format!("{label}:missing_array")))?
        .iter()
        .map(|item| {
            let value = item
                .as_u64()
                .ok_or_else(|| Gemma4DecoderLayerError::new(format!("{label}:non_u64_value")))?;
            usize::try_from(value)
                .map_err(|_| Gemma4DecoderLayerError::new(format!("{label}:usize_overflow")))
        })
        .collect()
}

fn select_per_layer_input(
    values: &[f32],
    seq_len: usize,
    layer_count: usize,
    layer_width: usize,
    layer_idx: usize,
) -> Result<Vec<f32>, Gemma4DecoderLayerError> {
    if layer_idx >= layer_count {
        return Err(Gemma4DecoderLayerError::new(format!(
            "per_layer_input_layer_idx_out_of_range:{layer_idx}>={layer_count}"
        )));
    }
    let expected = seq_len
        .checked_mul(layer_count)
        .and_then(|value| value.checked_mul(layer_width))
        .ok_or_else(|| Gemma4DecoderLayerError::new("per_layer_input_expected_len_overflow"))?;
    if values.len() != expected {
        return Err(Gemma4DecoderLayerError::new(format!(
            "per_layer_input_len_mismatch:{}!={expected}",
            values.len()
        )));
    }
    let mut selected = Vec::with_capacity(seq_len * layer_width);
    for pos in 0..seq_len {
        let start = (pos * layer_count + layer_idx) * layer_width;
        selected.extend_from_slice(&values[start..start + layer_width]);
    }
    Ok(selected)
}

fn matmul_rows(
    weights: &[f32],
    rows: usize,
    cols: usize,
    input: &[f32],
    input_rows: usize,
    role: &str,
) -> Result<Vec<f32>, Gemma4DecoderLayerError> {
    if weights.len() != rows.saturating_mul(cols) {
        return Err(Gemma4DecoderLayerError::new(format!(
            "{role}:weight_shape_mismatch:{}!={}",
            weights.len(),
            rows.saturating_mul(cols)
        )));
    }
    if input.len() != input_rows.saturating_mul(cols) {
        return Err(Gemma4DecoderLayerError::new(format!(
            "{role}:input_shape_mismatch:{}!={}",
            input.len(),
            input_rows.saturating_mul(cols)
        )));
    }
    let mut output = Vec::with_capacity(input_rows * rows);
    for input_row in input.chunks_exact(cols) {
        let row_output = weights
            .par_chunks_exact(cols)
            .map(|weight_row| {
                weight_row
                    .iter()
                    .zip(input_row.iter())
                    .map(|(weight, value)| *weight * *value)
                    .sum::<f32>()
            })
            .collect::<Vec<_>>();
        output.extend(row_output);
    }
    Ok(output)
}

fn project_q4_0(
    payload: &[u8],
    input: &[f32],
    input_rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, String> {
    #[cfg(all(target_arch = "aarch64", feature = "arm-dot-canary"))]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, input_rows, input_dim)
            .map_err(|error| error.to_string())?;
        return lokai_quant_q4_q5_q8::project_batch_q4_activations_neon(
            payload, &prepared, output_dim,
        )
        .map_err(|error| error.to_string());
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return lokai_quant_q4_q5_q8::project_batch_q4_avx2(
            payload, input, input_rows, input_dim, output_dim,
        )
        .map_err(|error| error.to_string());
    }
    project_classic_batch(
        ClassicQuantType::Q4_0,
        payload,
        input,
        input_rows,
        input_dim,
        output_dim,
    )
    .map_err(|error| error.to_string())
}

fn project_q8_0(
    payload: &[u8],
    input: &[f32],
    input_rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, String> {
    #[cfg(all(target_arch = "aarch64", feature = "arm-dot-canary"))]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, input_rows, input_dim)
            .map_err(|error| error.to_string())?;
        return lokai_quant_q4_q5_q8::project_batch_q8_activations_neon(
            payload, &prepared, output_dim,
        )
        .map_err(|error| error.to_string());
    }
    #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
    if gemma4_q8_avxvnni_enabled() {
        let prepared = lokai_quant_q4_q5_q8::quantize_activations_q8(input, input_rows, input_dim)
            .map_err(|error| error.to_string())?;
        return project_prepared_q8_avxvnni(payload, &prepared, output_dim);
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return lokai_quant_q4_q5_q8::project_batch_q8_avx2(
            payload, input, input_rows, input_dim, output_dim,
        )
        .map_err(|error| error.to_string());
    }
    project_classic_batch(
        ClassicQuantType::Q8_0,
        payload,
        input,
        input_rows,
        input_dim,
        output_dim,
    )
    .map_err(|error| error.to_string())
}

#[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
fn project_prepared_q8_avxvnni(
    payload: &[u8],
    prepared: &lokai_quant_q4_q5_q8::BlockQ8Activations,
    output_dim: usize,
) -> Result<Vec<f32>, String> {
    let result = if prepared.rows() == 1 {
        lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni(payload, prepared, output_dim)
    } else {
        lokai_quant_q4_q5_q8::project_batch_q8_activations_avxvnni_multirow(
            payload, prepared, output_dim,
        )
    };
    result.map_err(|error| error.to_string())
}

#[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
fn gemma4_q8_avxvnni_enabled() -> bool {
    use std::sync::OnceLock;

    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LOKAI_GEMMA4_Q8_PROVIDER")
            .map(|value| value.eq_ignore_ascii_case("avxvnni"))
            .unwrap_or(false)
            && std::is_x86_feature_detected!("avxvnni")
    })
}

pub fn gemma4_q8_projection_provider_id() -> &'static str {
    #[cfg(all(target_arch = "aarch64", feature = "arm-dot-canary"))]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        return "q8_activation_neon_dotprod";
    }
    #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
    if gemma4_q8_avxvnni_enabled() {
        return "q8_activation_avxvnni_adaptive_multirow";
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return "q8_weight_f32_activation_avx2_fused_geglu";
    }
    "q8_weight_f32_activation_scalar_reference"
}

pub(crate) fn rmsnorm_weighted(values: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let sum = values
        .iter()
        .map(|value| {
            let value = *value as f64;
            value * value
        })
        .sum::<f64>();
    let inv = 1.0f64 / (sum / values.len() as f64 + eps as f64).sqrt();
    values
        .iter()
        .zip(weight.iter())
        .map(|(value, scale)| (*value as f64 * inv * *scale as f64) as f32)
        .collect()
}

fn rmsnorm_plain(values: &[f32], eps: f32) -> Vec<f32> {
    let sum = values
        .iter()
        .map(|value| {
            let value = *value as f64;
            value * value
        })
        .sum::<f64>();
    let inv = 1.0f64 / (sum / values.len() as f64 + eps as f64).sqrt();
    values
        .iter()
        .map(|value| (*value as f64 * inv) as f32)
        .collect()
}

pub(crate) fn rmsnorm_heads_weighted(
    values: &mut [f32],
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<(), Gemma4DecoderLayerError> {
    if head_dim == 0 || values.len() % head_dim != 0 || weight.len() != head_dim {
        return Err(Gemma4DecoderLayerError::new(
            "rmsnorm_heads_weighted_shape_mismatch",
        ));
    }
    for head in values.chunks_exact_mut(head_dim) {
        let normed = rmsnorm_weighted(head, weight, eps);
        head.copy_from_slice(&normed);
    }
    Ok(())
}

pub(crate) fn rmsnorm_heads_plain(
    values: &mut [f32],
    head_dim: usize,
    eps: f32,
) -> Result<(), Gemma4DecoderLayerError> {
    if head_dim == 0 || values.len() % head_dim != 0 {
        return Err(Gemma4DecoderLayerError::new(
            "rmsnorm_heads_plain_shape_mismatch",
        ));
    }
    for head in values.chunks_exact_mut(head_dim) {
        let normed = rmsnorm_plain(head, eps);
        head.copy_from_slice(&normed);
    }
    Ok(())
}

fn apply_rope_split_inplace(
    values: &mut [f32],
    head_dim: usize,
    pos: usize,
    layer_type: &str,
) -> Result<(), Gemma4DecoderLayerError> {
    if head_dim < 2 || head_dim % 2 != 0 || values.len() % head_dim != 0 {
        return Err(Gemma4DecoderLayerError::new(format!(
            "gemma4_rope_shape_mismatch:values={}:head_dim={head_dim}",
            values.len()
        )));
    }
    let full_attention = layer_type == "full_attention";
    let base = if full_attention {
        1_000_000.0f32
    } else {
        10_000.0f32
    };
    let partial = if full_attention { 0.25f32 } else { 1.0f32 };
    let half = head_dim / 2;
    let rope_angles = if full_attention {
        ((partial * head_dim as f32) / 2.0).floor() as usize
    } else {
        half
    }
    .min(half);
    let heads = values.len() / head_dim;
    for index in 0..half {
        let theta = if index < rope_angles {
            pos as f32 / base.powf((2 * index) as f32 / head_dim as f32)
        } else {
            0.0
        };
        let cos = theta.cos();
        let sin = theta.sin();
        for head in 0..heads {
            let first = head * head_dim + index;
            let second = first + half;
            let left = values[first];
            let right = values[second];
            values[first] = left * cos - right * sin;
            values[second] = left * sin + right * cos;
        }
    }
    Ok(())
}

fn rope_metadata(head_dim: usize, layer_type: &str) -> Value {
    let full_attention = layer_type == "full_attention";
    let partial = if full_attention { 0.25f32 } else { 1.0f32 };
    let half = head_dim / 2;
    let rope_angles = if full_attention {
        ((partial * head_dim as f32) / 2.0).floor() as usize
    } else {
        half
    }
    .min(half);
    json!({
        "layer_type": layer_type,
        "rope_type": if full_attention { "proportional" } else { "default" },
        "rope_theta": if full_attention { 1_000_000.0f32 } else { 10_000.0f32 },
        "partial_rotary_factor": partial,
        "head_dim": head_dim,
        "rotated_angle_count": rope_angles,
        "nope_angle_count": half.saturating_sub(rope_angles),
        "inv_freq_len": half,
        "split_rotate_half": true,
    })
}

fn synthetic_shared_kv(
    seq_len: usize,
    kv_heads: usize,
    head_dim: usize,
    layer_idx: usize,
    key: bool,
) -> Vec<f32> {
    let mut output = Vec::with_capacity(seq_len * kv_heads * head_dim);
    for pos in 0..seq_len {
        for kv_head in 0..kv_heads {
            for dimension in 0..head_dim {
                let source_index = ((kv_head * seq_len + pos) * head_dim + dimension) as f32;
                output.push(if key {
                    (source_index * 0.0031 + layer_idx as f32).sin() * 0.125
                } else {
                    (source_index * 0.0027 + layer_idx as f32 * 0.5).cos() * 0.125
                });
            }
        }
    }
    output
}

pub(crate) fn gelu_tanh_inplace(values: &mut [f32]) {
    let coefficient = 0.044715f32;
    let scale = (2.0 / std::f32::consts::PI).sqrt();
    for value in values {
        *value = 0.5 * *value * (1.0 + (scale * (*value + coefficient * value.powi(3))).tanh());
    }
}

pub(crate) fn softmax_inplace(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - maximum).exp();
        sum += *value;
    }
    if sum > 0.0 {
        for value in values {
            *value /= sum;
        }
    }
}

fn summary(values: &[f32], limit: usize) -> Vec<f32> {
    values.iter().copied().take(limit).collect()
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn write_tensor(root: &Path, name: &str, shape: &[usize], values: &[f32]) -> Value {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        let payload = values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<_>>();
        let path = root.join(format!("{name}_s000000.mlf"));
        let mut file = File::create(path).unwrap();
        file.write_all(b"MLF1").unwrap();
        file.write_all(&1u16.to_le_bytes()).unwrap();
        file.write_all(&[BF16_MLF_DTYPE, 0]).unwrap();
        file.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
        file.write_all(&0u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        file.write_all(&(payload.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&(shape.len() as u16).to_le_bytes()).unwrap();
        for dimension in shape {
            file.write_all(&(*dimension as u64).to_le_bytes()).unwrap();
        }
        file.write_all(name.as_bytes()).unwrap();
        file.write_all(&payload).unwrap();
        json!({
            "name": name,
            "shape": shape,
            "source_dtype": "BF16",
            "mlf_dtype": "bf16",
            "element_size_bytes": 2,
        })
    }

    fn write_q4_tensor(root: &Path, name: &str, rows: usize, cols: usize) -> (Value, Vec<u8>) {
        assert_eq!(cols % BLOCK_VALUES, 0);
        let mut payload = Vec::new();
        for row in 0..rows {
            for block in 0..(cols / BLOCK_VALUES) {
                let scale_bits = if (row + block) % 2 == 0 {
                    0x3c00u16
                } else {
                    0x3800u16
                };
                payload.extend_from_slice(&scale_bits.to_le_bytes());
                for lane in 0..16 {
                    let low = ((lane + row) % 16) as u8;
                    let high = ((15 - lane + block) % 16) as u8;
                    payload.push(low | (high << 4));
                }
            }
        }
        let path = root.join(format!("{name}_s000000.mlf"));
        let mut file = File::create(path).unwrap();
        file.write_all(b"MLF1").unwrap();
        file.write_all(&1u16.to_le_bytes()).unwrap();
        file.write_all(&[PACKED_MLF_DTYPE, 0]).unwrap();
        file.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
        file.write_all(&0u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        file.write_all(&(payload.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&2u16.to_le_bytes()).unwrap();
        file.write_all(&(rows as u64).to_le_bytes()).unwrap();
        file.write_all(&(cols as u64).to_le_bytes()).unwrap();
        file.write_all(name.as_bytes()).unwrap();
        file.write_all(&payload).unwrap();
        (
            json!({
                "name": name,
                "shape": [rows, cols],
                "source_dtype": "BF16",
                "mlf_dtype": "q4_0",
                "ggml_type_name": "Q4_0",
                "element_size_bytes": 0,
                "ggml_quant_contract": {
                    "id": "ggml_q4_0_g32_v1",
                    "block_elements": BLOCK_VALUES,
                    "block_bytes": Q4_0_BLOCK_BYTES,
                },
            }),
            payload,
        )
    }

    fn write_q8_tensor(root: &Path, name: &str, rows: usize, cols: usize) -> (Value, Vec<u8>) {
        assert_eq!(cols % BLOCK_VALUES, 0);
        let mut payload = Vec::new();
        for row in 0..rows {
            for block in 0..(cols / BLOCK_VALUES) {
                let scale_bits = if (row + block) % 2 == 0 {
                    0x3400u16
                } else {
                    0x3000u16
                };
                payload.extend_from_slice(&scale_bits.to_le_bytes());
                for lane in 0..BLOCK_VALUES {
                    let value = ((lane as i16 * 7 + row as i16 * 5 + block as i16 * 3) % 31) - 15;
                    payload.push(value as i8 as u8);
                }
            }
        }
        let path = root.join(format!("{name}_s000000.mlf"));
        let mut file = File::create(path).unwrap();
        file.write_all(b"MLF1").unwrap();
        file.write_all(&1u16.to_le_bytes()).unwrap();
        file.write_all(&[PACKED_MLF_DTYPE, 0]).unwrap();
        file.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
        file.write_all(&0u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        file.write_all(&(payload.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&2u16.to_le_bytes()).unwrap();
        file.write_all(&(rows as u64).to_le_bytes()).unwrap();
        file.write_all(&(cols as u64).to_le_bytes()).unwrap();
        file.write_all(name.as_bytes()).unwrap();
        file.write_all(&payload).unwrap();
        (
            json!({
                "name": name,
                "shape": [rows, cols],
                "source_dtype": "BF16",
                "mlf_dtype": "q8_0",
                "ggml_type_name": "Q8_0",
                "element_size_bytes": 0,
                "ggml_quant_contract": {
                    "id": "ggml_q8_0_g32_v1",
                    "block_elements": BLOCK_VALUES,
                    "block_bytes": Q8_0_BLOCK_BYTES,
                },
            }),
            payload,
        )
    }

    fn fixture() -> (PathBuf, PathBuf) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_gemma4_decoder_layer_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        let roles = [
            ("input_layernorm", vec![2], vec![1.0, 1.0]),
            ("attn_q", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("attn_k", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("attn_v", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("attn_o", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("attn_q_norm", vec![2], vec![1.0, 1.0]),
            ("attn_k_norm", vec![2], vec![1.0, 1.0]),
            ("post_attention_layernorm", vec![2], vec![1.0, 1.0]),
            ("pre_feedforward_layernorm", vec![2], vec![1.0, 1.0]),
            ("mlp_gate", vec![2, 2], vec![0.5, 0.0, 0.0, 0.5]),
            ("mlp_up", vec![2, 2], vec![0.5, 0.0, 0.0, 0.5]),
            ("mlp_down", vec![2, 2], vec![0.5, 0.0, 0.0, 0.5]),
            ("post_feedforward_layernorm", vec![2], vec![1.0, 1.0]),
            ("per_layer_input_gate", vec![1, 2], vec![0.25, 0.25]),
            ("per_layer_projection", vec![2, 1], vec![0.25, 0.25]),
            ("post_per_layer_input_norm", vec![2], vec![1.0, 1.0]),
            ("layer_scalar", vec![1], vec![1.0]),
        ];
        let bindings = roles
            .iter()
            .map(|(role, shape, values)| {
                let name = format!("model.language_model.layers.0.{role}.weight");
                json!({
                    "role": role,
                    "tensor": write_tensor(&root, &name, shape, values),
                })
            })
            .collect::<Vec<_>>();
        let bindings_path = root.join("bindings.json");
        fs::write(
            &bindings_path,
            serde_json::to_vec_pretty(&json!({
                "binding_loader_ok": true,
                "layer_bindings": [{
                    "layer": 0,
                    "layer_type": "sliding_attention",
                    "attention_head_dim": 2,
                    "bindings": bindings,
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        (root, bindings_path)
    }

    #[test]
    fn complete_layer_is_finite_exact_and_reusable() {
        let (root, bindings) = fixture();
        let layer = Gemma4CpuDecoderLayer::open(&bindings, &root, 0).unwrap();
        let args = (&[0.25, -0.5][..], &[0.75][..], 1, 1, 1, 1e-6);
        let first = layer
            .forward(
                args.0,
                args.1,
                args.2,
                args.3,
                args.4,
                args.5,
                Gemma4DecoderLayerKvInput::Projected,
            )
            .unwrap();
        let second = layer
            .forward(
                args.0,
                args.1,
                args.2,
                args.3,
                args.4,
                args.5,
                Gemma4DecoderLayerKvInput::Projected,
            )
            .unwrap();
        assert_eq!(first.output_flat, second.output_flat);
        assert!(first.output_flat.iter().all(|value| value.is_finite()));
        assert_eq!(first.retained_tensor_count, 17);
        assert_eq!(first.execution_owner, "lokai_model_gemma4");
        assert!(!first.execution_ready);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cached_step_matches_last_row_of_full_recompute() {
        let (root, bindings) = fixture();
        let layer = Gemma4CpuDecoderLayer::open(&bindings, &root, 0).unwrap();
        let prefill = layer
            .forward_with_kv(
                &[0.25, -0.5],
                &[0.75],
                1,
                1,
                1,
                1e-6,
                Gemma4DecoderLayerKvInput::Projected,
            )
            .unwrap();
        let cached = layer
            .forward_cached_step(
                &[0.125, 0.75],
                &[0.25],
                1,
                1,
                1,
                1e-6,
                Gemma4DecoderLayerCachedKvInput::Projected {
                    prior_key: &prefill.key,
                    prior_value: &prefill.value,
                },
            )
            .unwrap();
        let full = layer
            .forward_with_kv(
                &[0.25, -0.5, 0.125, 0.75],
                &[0.75, 0.25],
                2,
                1,
                1,
                1e-6,
                Gemma4DecoderLayerKvInput::Projected,
            )
            .unwrap();
        assert_eq!(cached.receipt.output_flat, full.receipt.output_flat[2..]);
        assert_eq!(cached.key, full.key);
        assert_eq!(cached.value, full.value);
        assert_eq!(cached.receipt.decode_position, 1);
        assert_eq!(cached.receipt.cache_seq_len, 2);
        assert!(!cached.receipt.execution_ready);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn layer_fails_closed_when_binding_admission_is_false() {
        let (root, bindings_path) = fixture();
        fs::write(
            &bindings_path,
            br#"{"binding_loader_ok":false,"layer_bindings":[]}"#,
        )
        .unwrap();
        let error = Gemma4CpuDecoderLayer::open(&bindings_path, &root, 0)
            .err()
            .expect("unadmitted binding must fail");
        assert_eq!(
            error.to_string(),
            "gemma4_tensor_bindings_not_ok_for_decoder_layer"
        );
        fs::remove_dir_all(root).unwrap();
    }

    fn check_projection(input: &[f32], decoded: &[f32], projected: &[f32], _q8_weights: bool) {
        #[cfg(all(target_arch = "aarch64", feature = "arm-dot-canary"))]
        let integer_input = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(all(target_arch = "x86_64", feature = "avxvnni-canary"))]
        let integer_input = _q8_weights && gemma4_q8_avxvnni_enabled();
        #[cfg(not(any(
            all(target_arch = "aarch64", feature = "arm-dot-canary"),
            all(target_arch = "x86_64", feature = "avxvnni-canary")
        )))]
        let integer_input = false;
        assert_eq!(input.len(), BLOCK_VALUES);
        assert_eq!(decoded.len(), projected.len() * BLOCK_VALUES);
        let scale = input.iter().map(|v| v.abs()).fold(0.0, f32::max) / 127.0;
        for (row, &actual) in decoded.chunks_exact(BLOCK_VALUES).zip(projected) {
            let full: f32 = row.iter().zip(input).map(|(w, v)| w * v).sum();
            let expected = if integer_input && scale > 0.0 {
                // Each activation is rounded by at most half a quantization step.
                let bound = 0.5 * scale * row.iter().map(|w| w.abs()).sum::<f32>();
                assert!((actual - full).abs() <= bound + 5.0e-4);
                row.iter()
                    .zip(input)
                    .map(|(w, v)| w * (v / scale).round() * scale)
                    .sum()
            } else {
                full
            };
            assert!((actual - expected).abs() <= 5.0e-4, "{actual}!={expected}");
        }
    }

    #[test]
    fn q4_tensor_stays_packed_and_projects_against_decoded_reference() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_gemma4_q4_tensor_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        let name = "model.language_model.layers.0.self_attn.q_proj.weight";
        let (tensor_json, payload) = write_q4_tensor(&root, name, 2, 32);
        let canonical_root = root.canonicalize().unwrap();
        let tensor = Gemma4Tensor::open(&canonical_root, &tensor_json, "attn_q").unwrap();
        assert_eq!(tensor.storage_dtype(), "Q4_0");
        assert_eq!(tensor.source_bytes, 2 * Q4_0_BLOCK_BYTES);
        assert!(tensor.bf16_values("attn_q").is_err());

        let input = (0..32)
            .map(|index| (index as f32 - 15.5) / 8.0)
            .collect::<Vec<_>>();
        let projected = tensor.project(&input, 1, "attn_q").unwrap();
        let decoded = lokai_quant_q4_q5_q8::decode(ClassicQuantType::Q4_0, &payload, 64).unwrap();
        check_projection(&input, &decoded, &projected, false);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn q8_tensor_stays_packed_and_projects_against_decoded_reference() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai_gemma4_q8_tensor_{}_{}",
            std::process::id(),
            nonce
        ));
        fs::create_dir_all(&root).unwrap();
        let name = "model.language_model.layers.0.self_attn.q_proj.weight";
        let (tensor_json, payload) = write_q8_tensor(&root, name, 2, 32);
        let canonical_root = root.canonicalize().unwrap();
        let tensor = Gemma4Tensor::open(&canonical_root, &tensor_json, "attn_q").unwrap();
        assert_eq!(tensor.storage_dtype(), "Q8_0");
        assert_eq!(tensor.source_bytes, 2 * Q8_0_BLOCK_BYTES);
        assert!(tensor.bf16_values("attn_q").is_err());

        let input = (0..32)
            .map(|index| (index as f32 - 15.5) / 8.0)
            .collect::<Vec<_>>();
        let projected = tensor.project(&input, 1, "attn_q").unwrap();
        let decoded = lokai_quant_q4_q5_q8::decode(ClassicQuantType::Q8_0, &payload, 64).unwrap();
        check_projection(&input, &decoded, &projected, true);
        fs::remove_dir_all(root).unwrap();
    }
}
