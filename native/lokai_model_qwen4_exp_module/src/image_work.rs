//! The host owns the image and encoder. The module consumes one sealed slice,
//! not an independently replaceable path to unverified floating point data.
use super::{hex_digest, required_sha256, RuntimePayload, MAX_CONTRACT_BYTES, NATIVE_FAST_K_MODEL_ID,
            QWEN4_SOURCE_Q4_MODEL_ID};
use lokai_model_qwen4_exp_core::image_prompt::ImageLayout;
use serde_json::Value;
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"LKIMG01\0";
const HEADER: usize = 16;

pub(super) struct Projection {
    pub grid: [usize; 3],
    pub values: Vec<f32>,
    pub receipt: Value,
}

fn geometry(model_id: &str) -> Result<(&'static str, usize), String> {
    match model_id {
        QWEN4_SOURCE_Q4_MODEL_ID => Ok(("qwen4_moe", 2048)),
        NATIVE_FAST_K_MODEL_ID => Ok(("qwen4_exp", 2560)),
        _ => Err("image_text_source_not_admitted".into()),
    }
}

pub(super) fn byte_limit(payload: &RuntimePayload, tokens: usize) -> Option<usize> {
    let (_, width) = geometry(&payload.model_id).ok()?;
    tokens.min(payload.context_capacity_rows).checked_mul(width)?.checked_mul(4)?
        .checked_add(HEADER + MAX_CONTRACT_BYTES)
}

fn digest(bytes: &[u8]) -> String {
    hex_digest(&Sha256::digest(bytes).into())
}

pub(super) fn parse<'a>(
    bytes: &'a [u8], ids: &[u32], payload: &RuntimePayload,
) -> Result<(&'a [u8], Projection), String> {
    if bytes.len() < HEADER || &bytes[..8] != MAGIC || ids.len() > payload.context_capacity_rows {
        return Err("image_envelope_invalid".into());
    }
    let len = usize::try_from(u64::from_le_bytes(bytes[8..HEADER].try_into().unwrap()))
        .map_err(|_| "image_contract_overflow")?;
    if len > MAX_CONTRACT_BYTES || bytes.len() < HEADER + len {
        return Err("image_envelope_size_invalid".into());
    }
    let (contract, data) = bytes[HEADER..].split_at(len);
    let root: Value = serde_json::from_slice(contract).map_err(|_| "image_contract_json")?;
    let receipt = &root["phase_a_work_authority"]["image_projection"];
    let (family, width) = geometry(&payload.model_id)?;
    let grid: [usize; 3] = serde_json::from_value(receipt["image_grid_thw"].clone())
        .map_err(|_| "image_grid_invalid")?;
    let layout = ImageLayout::from_prompt(ids, grid).map_err(|_| "image_prompt_invalid")?;
    let config = required_sha256(receipt, "text_config_sha256")?;
    let table = payload.image_binding.as_ref().ok_or("image_binding_missing")?;
    if receipt["schema"] != "lokai.qwen_moe_vision_candidate.v1"
        || receipt["model_type"] != family || receipt["format"] != "f32_le"
        || receipt["promotion_allowed"] != false || receipt.get("embedding_path").is_some()
        || receipt["rows"] != layout.rows() || receipt["width"] != width
        || receipt["text_source_sha256"] != payload.expected_source_identity_sha256
        || required_sha256(receipt, "source_config_sha256")? != config
        || layout.rows().checked_mul(width * 4) != Some(data.len())
    {
        return Err("image_model_or_shape_mismatch".into());
    }
    for field in ["encoder_sha256", "preprocessor_sha256", "vision_identity_sha256", "text_config_sha256"] {
        if required_sha256(receipt, field)? != required_sha256(table, field)? {
            return Err(format!("image_binding_mismatch:{field}"));
        }
    }
    for field in ["attention_component", "projection_component", "tensor_ops_component"] {
        if required_sha256(&receipt["components"], field)? != required_sha256(&table["components"], field)? {
            return Err(format!("image_component_mismatch:{field}"));
        }
    }
    required_sha256(receipt, "media_sha256")?;
    required_sha256(receipt, "encoding_receipt_sha256")?;
    let mut hash = Sha256::new();
    for id in ids {
        hash.update(id.to_le_bytes());
    }
    if required_sha256(receipt, "input_token_sha256")? != hex_digest(&hash.finalize().into())
        || required_sha256(receipt, "embedding_sha256")? != digest(data)
    {
        return Err("image_integrity_mismatch".into());
    }
    let values: Vec<f32> = data.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap())).collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err("image_non_finite".into());
    }
    Ok((contract, Projection {grid, values, receipt: receipt.clone()}))
}
