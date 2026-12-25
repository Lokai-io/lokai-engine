//! Exact retained-BF16 source plan for the Qwen3.5/3.6 vision entry boundary.

use lokai_backend_cuda::exact_device_source::{
    CudaExactDeviceSourceStage, CudaExactDeviceSourceView,
};
use lokai_backend_cuda::exact_source_pipeline::{
    CudaExactSourceIsland, CudaExactSourcePayload, CudaExactSourceSpec, CudaExactSourceStage,
};
use lokai_backend_cuda::execution::{
    CudaCompletionScope, CudaDemandAuthority, CudaExecutionStage, CudaSourceDemand, CudaSubmission,
};
use lokai_runtime_core::MlfSourceCatalog;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const QWEN36_VISION_PATCH_INPUT_SIZE: usize = 3 * 2 * 16 * 16;
pub const QWEN36_VISION_HIDDEN_SIZE: usize = 1_152;
pub const QWEN36_VISION_POSITION_COUNT: usize = 2_304;
pub const QWEN36_VISION_SOURCE_COUNT: usize = 3;

const PATCH_WEIGHT_NAME: &str = "model.visual.patch_embed.proj.weight";
const PATCH_BIAS_NAME: &str = "model.visual.patch_embed.proj.bias";
const POSITION_WEIGHT_NAME: &str = "model.visual.pos_embed.weight";
const BLOCK0_NORM1_WEIGHT_NAME: &str = "model.visual.blocks.0.norm1.weight";
const BLOCK0_NORM1_BIAS_NAME: &str = "model.visual.blocks.0.norm1.bias";
const BLOCK0_QKV_WEIGHT_NAME: &str = "model.visual.blocks.0.attn.qkv.weight";
const BLOCK0_QKV_BIAS_NAME: &str = "model.visual.blocks.0.attn.qkv.bias";
const BLOCK0_PROJ_WEIGHT_NAME: &str = "model.visual.blocks.0.attn.proj.weight";
const BLOCK0_PROJ_BIAS_NAME: &str = "model.visual.blocks.0.attn.proj.bias";
const BLOCK0_NORM2_WEIGHT_NAME: &str = "model.visual.blocks.0.norm2.weight";
const BLOCK0_NORM2_BIAS_NAME: &str = "model.visual.blocks.0.norm2.bias";
const BLOCK0_FC1_WEIGHT_NAME: &str = "model.visual.blocks.0.mlp.linear_fc1.weight";
const BLOCK0_FC1_BIAS_NAME: &str = "model.visual.blocks.0.mlp.linear_fc1.bias";
const BLOCK0_FC2_WEIGHT_NAME: &str = "model.visual.blocks.0.mlp.linear_fc2.weight";
const BLOCK0_FC2_BIAS_NAME: &str = "model.visual.blocks.0.mlp.linear_fc2.bias";
const MERGER_NORM_WEIGHT_NAME: &str = "model.visual.merger.norm.weight";
const MERGER_NORM_BIAS_NAME: &str = "model.visual.merger.norm.bias";
const MERGER_FC1_WEIGHT_NAME: &str = "model.visual.merger.linear_fc1.weight";
const MERGER_FC1_BIAS_NAME: &str = "model.visual.merger.linear_fc1.bias";
const MERGER_FC2_WEIGHT_NAME: &str = "model.visual.merger.linear_fc2.weight";
const MERGER_FC2_BIAS_NAME: &str = "model.visual.merger.linear_fc2.bias";
pub const QWEN36_VISION_BLOCK0_SOURCE_COUNT: usize = 4;
pub const QWEN36_VISION_BLOCK0_TAIL_SOURCE_COUNT: usize = 8;
pub const QWEN36_VISION_QKV_SIZE: usize = QWEN36_VISION_HIDDEN_SIZE * 3;
pub const QWEN36_VISION_INTERMEDIATE_SIZE: usize = 4_304;
pub const QWEN36_VISION_TRANSFORMER_BLOCKS: usize = 27;
pub const QWEN36_VISION_TRANSFORMER_BLOCK_SOURCE_COUNT: usize = 12;
pub const QWEN36_VISION_MERGE_UNIT: usize = 4;
pub const QWEN36_VISION_MERGER_HIDDEN_SIZE: usize =
    QWEN36_VISION_HIDDEN_SIZE * QWEN36_VISION_MERGE_UNIT;
pub const QWEN36_VISION_LANGUAGE_HIDDEN_SIZE: usize = 5_120;
pub const QWEN36_VISION_MERGER_SOURCE_COUNT: usize = 6;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionTensorBinding {
    pub role: &'static str,
    pub name: String,
    pub mlf_relative_path: String,
    pub shape: Vec<usize>,
    pub source_bytes: u64,
    pub plan_slot: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionSourcePlan {
    pub patch_weight: Qwen36VisionTensorBinding,
    pub patch_bias: Qwen36VisionTensorBinding,
    pub position_weight: Qwen36VisionTensorBinding,
    pub fingerprint_sha256: [u8; 32],
}

impl Qwen36VisionSourcePlan {
    pub fn bind_json(tensor_map: &Value) -> Result<Self, String> {
        let tensors = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_vision_tensor_map_tensors_missing".to_string())?;
        let patch_weight = bind_tensor(
            tensors,
            "patch_weight",
            PATCH_WEIGHT_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE, 3, 2, 16, 16],
            1,
        )?;
        let patch_bias = bind_tensor(
            tensors,
            "patch_bias",
            PATCH_BIAS_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            2,
        )?;
        let position_weight = bind_tensor(
            tensors,
            "position_weight",
            POSITION_WEIGHT_NAME,
            &[QWEN36_VISION_POSITION_COUNT, QWEN36_VISION_HIDDEN_SIZE],
            3,
        )?;
        let fingerprint_sha256 =
            source_plan_fingerprint([&patch_weight, &patch_bias, &position_weight]);
        Ok(Self {
            patch_weight,
            patch_bias,
            position_weight,
            fingerprint_sha256,
        })
    }

    pub fn bindings(&self) -> [&Qwen36VisionTensorBinding; QWEN36_VISION_SOURCE_COUNT] {
        [&self.patch_weight, &self.patch_bias, &self.position_weight]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen36VisionHostSources {
    pub patch_bias: Vec<f32>,
    pub position_weight: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionDeviceSources {
    pub patch_weight_device_address: u64,
    pub patch_weight_identity_sha256: [u8; 32],
    pub exact_source_count: usize,
    pub source_plan_fingerprint_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionBlock0SourcePlan {
    pub norm1_weight: Qwen36VisionTensorBinding,
    pub norm1_bias: Qwen36VisionTensorBinding,
    pub qkv_weight: Qwen36VisionTensorBinding,
    pub qkv_bias: Qwen36VisionTensorBinding,
    pub fingerprint_sha256: [u8; 32],
}

impl Qwen36VisionBlock0SourcePlan {
    pub fn bind_json(tensor_map: &Value) -> Result<Self, String> {
        let tensors = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_vision_tensor_map_tensors_missing".to_string())?;
        let norm1_weight = bind_tensor(
            tensors,
            "block0_norm1_weight",
            BLOCK0_NORM1_WEIGHT_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            11,
        )?;
        let norm1_bias = bind_tensor(
            tensors,
            "block0_norm1_bias",
            BLOCK0_NORM1_BIAS_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            12,
        )?;
        let qkv_weight = bind_tensor(
            tensors,
            "block0_qkv_weight",
            BLOCK0_QKV_WEIGHT_NAME,
            &[QWEN36_VISION_QKV_SIZE, QWEN36_VISION_HIDDEN_SIZE],
            13,
        )?;
        let qkv_bias = bind_tensor(
            tensors,
            "block0_qkv_bias",
            BLOCK0_QKV_BIAS_NAME,
            &[QWEN36_VISION_QKV_SIZE],
            14,
        )?;
        let fingerprint_sha256 = source_plan_fingerprint_dynamic(
            b"lokai.qwen36.vision.block0-source-plan.v1\0",
            [&norm1_weight, &norm1_bias, &qkv_weight, &qkv_bias],
        );
        Ok(Self {
            norm1_weight,
            norm1_bias,
            qkv_weight,
            qkv_bias,
            fingerprint_sha256,
        })
    }

    pub fn bindings(&self) -> [&Qwen36VisionTensorBinding; QWEN36_VISION_BLOCK0_SOURCE_COUNT] {
        [
            &self.norm1_weight,
            &self.norm1_bias,
            &self.qkv_weight,
            &self.qkv_bias,
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen36VisionBlock0HostSources {
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    pub qkv_bias: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionBlock0DeviceSources {
    pub norm1_weight_device_address: u64,
    pub norm1_bias_device_address: u64,
    pub qkv_weight_device_address: u64,
    pub qkv_bias_device_address: u64,
    pub qkv_weight_identity_sha256: [u8; 32],
    pub exact_source_count: usize,
    pub source_plan_fingerprint_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionBlock0TailSourcePlan {
    pub proj_weight: Qwen36VisionTensorBinding,
    pub proj_bias: Qwen36VisionTensorBinding,
    pub norm2_weight: Qwen36VisionTensorBinding,
    pub norm2_bias: Qwen36VisionTensorBinding,
    pub fc1_weight: Qwen36VisionTensorBinding,
    pub fc1_bias: Qwen36VisionTensorBinding,
    pub fc2_weight: Qwen36VisionTensorBinding,
    pub fc2_bias: Qwen36VisionTensorBinding,
    pub fingerprint_sha256: [u8; 32],
}

impl Qwen36VisionBlock0TailSourcePlan {
    pub fn bind_json(tensor_map: &Value) -> Result<Self, String> {
        let tensors = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_vision_tensor_map_tensors_missing".to_string())?;
        let proj_weight = bind_tensor(
            tensors,
            "block0_proj_weight",
            BLOCK0_PROJ_WEIGHT_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE, QWEN36_VISION_HIDDEN_SIZE],
            21,
        )?;
        let proj_bias = bind_tensor(
            tensors,
            "block0_proj_bias",
            BLOCK0_PROJ_BIAS_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            22,
        )?;
        let norm2_weight = bind_tensor(
            tensors,
            "block0_norm2_weight",
            BLOCK0_NORM2_WEIGHT_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            23,
        )?;
        let norm2_bias = bind_tensor(
            tensors,
            "block0_norm2_bias",
            BLOCK0_NORM2_BIAS_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            24,
        )?;
        let fc1_weight = bind_tensor(
            tensors,
            "block0_fc1_weight",
            BLOCK0_FC1_WEIGHT_NAME,
            &[QWEN36_VISION_INTERMEDIATE_SIZE, QWEN36_VISION_HIDDEN_SIZE],
            25,
        )?;
        let fc1_bias = bind_tensor(
            tensors,
            "block0_fc1_bias",
            BLOCK0_FC1_BIAS_NAME,
            &[QWEN36_VISION_INTERMEDIATE_SIZE],
            26,
        )?;
        let fc2_weight = bind_tensor(
            tensors,
            "block0_fc2_weight",
            BLOCK0_FC2_WEIGHT_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE, QWEN36_VISION_INTERMEDIATE_SIZE],
            27,
        )?;
        let fc2_bias = bind_tensor(
            tensors,
            "block0_fc2_bias",
            BLOCK0_FC2_BIAS_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            28,
        )?;
        let fingerprint_sha256 = source_plan_fingerprint_dynamic(
            b"lokai.qwen36.vision.block0-tail-source-plan.v1\0",
            [
                &proj_weight,
                &proj_bias,
                &norm2_weight,
                &norm2_bias,
                &fc1_weight,
                &fc1_bias,
                &fc2_weight,
                &fc2_bias,
            ],
        );
        Ok(Self {
            proj_weight,
            proj_bias,
            norm2_weight,
            norm2_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            fingerprint_sha256,
        })
    }

    pub fn bindings(&self) -> [&Qwen36VisionTensorBinding; QWEN36_VISION_BLOCK0_TAIL_SOURCE_COUNT] {
        [
            &self.proj_weight,
            &self.proj_bias,
            &self.norm2_weight,
            &self.norm2_bias,
            &self.fc1_weight,
            &self.fc1_bias,
            &self.fc2_weight,
            &self.fc2_bias,
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen36VisionBlock0TailHostSources {
    pub proj_bias: Vec<f32>,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    pub fc1_bias: Vec<f32>,
    pub fc2_bias: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionBlock0TailDeviceSources {
    pub proj_weight_device_address: u64,
    pub proj_bias_device_address: u64,
    pub norm2_weight_device_address: u64,
    pub norm2_bias_device_address: u64,
    pub fc1_weight_device_address: u64,
    pub fc1_bias_device_address: u64,
    pub fc2_weight_device_address: u64,
    pub fc2_bias_device_address: u64,
    pub weight_identity_sha256: [[u8; 32]; 3],
    pub exact_source_count: usize,
    pub source_plan_fingerprint_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionTransformerBlockSourcePlan {
    pub block_index: usize,
    pub norm1_weight: Qwen36VisionTensorBinding,
    pub norm1_bias: Qwen36VisionTensorBinding,
    pub qkv_weight: Qwen36VisionTensorBinding,
    pub qkv_bias: Qwen36VisionTensorBinding,
    pub proj_weight: Qwen36VisionTensorBinding,
    pub proj_bias: Qwen36VisionTensorBinding,
    pub norm2_weight: Qwen36VisionTensorBinding,
    pub norm2_bias: Qwen36VisionTensorBinding,
    pub fc1_weight: Qwen36VisionTensorBinding,
    pub fc1_bias: Qwen36VisionTensorBinding,
    pub fc2_weight: Qwen36VisionTensorBinding,
    pub fc2_bias: Qwen36VisionTensorBinding,
    pub fingerprint_sha256: [u8; 32],
}

impl Qwen36VisionTransformerBlockSourcePlan {
    pub fn bind_json(tensor_map: &Value, block_index: usize) -> Result<Self, String> {
        if block_index >= QWEN36_VISION_TRANSFORMER_BLOCKS {
            return Err(format!(
                "qwen36_vision_block_index_invalid:{block_index}>={QWEN36_VISION_TRANSFORMER_BLOCKS}"
            ));
        }
        let tensors = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_vision_tensor_map_tensors_missing".to_string())?;
        let base_slot = 1_000u64
            .checked_add(block_index as u64 * 16)
            .ok_or_else(|| "qwen36_vision_block_plan_slot_overflow".to_string())?;
        let name = |suffix: &str| format!("model.visual.blocks.{block_index}.{suffix}");
        let norm1_weight = bind_tensor(
            tensors,
            "vision_block_norm1_weight",
            &name("norm1.weight"),
            &[QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 1,
        )?;
        let norm1_bias = bind_tensor(
            tensors,
            "vision_block_norm1_bias",
            &name("norm1.bias"),
            &[QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 2,
        )?;
        let qkv_weight = bind_tensor(
            tensors,
            "vision_block_qkv_weight",
            &name("attn.qkv.weight"),
            &[QWEN36_VISION_QKV_SIZE, QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 3,
        )?;
        let qkv_bias = bind_tensor(
            tensors,
            "vision_block_qkv_bias",
            &name("attn.qkv.bias"),
            &[QWEN36_VISION_QKV_SIZE],
            base_slot + 4,
        )?;
        let proj_weight = bind_tensor(
            tensors,
            "vision_block_proj_weight",
            &name("attn.proj.weight"),
            &[QWEN36_VISION_HIDDEN_SIZE, QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 5,
        )?;
        let proj_bias = bind_tensor(
            tensors,
            "vision_block_proj_bias",
            &name("attn.proj.bias"),
            &[QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 6,
        )?;
        let norm2_weight = bind_tensor(
            tensors,
            "vision_block_norm2_weight",
            &name("norm2.weight"),
            &[QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 7,
        )?;
        let norm2_bias = bind_tensor(
            tensors,
            "vision_block_norm2_bias",
            &name("norm2.bias"),
            &[QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 8,
        )?;
        let fc1_weight = bind_tensor(
            tensors,
            "vision_block_fc1_weight",
            &name("mlp.linear_fc1.weight"),
            &[QWEN36_VISION_INTERMEDIATE_SIZE, QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 9,
        )?;
        let fc1_bias = bind_tensor(
            tensors,
            "vision_block_fc1_bias",
            &name("mlp.linear_fc1.bias"),
            &[QWEN36_VISION_INTERMEDIATE_SIZE],
            base_slot + 10,
        )?;
        let fc2_weight = bind_tensor(
            tensors,
            "vision_block_fc2_weight",
            &name("mlp.linear_fc2.weight"),
            &[QWEN36_VISION_HIDDEN_SIZE, QWEN36_VISION_INTERMEDIATE_SIZE],
            base_slot + 11,
        )?;
        let fc2_bias = bind_tensor(
            tensors,
            "vision_block_fc2_bias",
            &name("mlp.linear_fc2.bias"),
            &[QWEN36_VISION_HIDDEN_SIZE],
            base_slot + 12,
        )?;
        let fingerprint_sha256 = source_plan_fingerprint_dynamic(
            b"lokai.qwen36.vision.transformer-block-source-plan.v1\0",
            [
                &norm1_weight,
                &norm1_bias,
                &qkv_weight,
                &qkv_bias,
                &proj_weight,
                &proj_bias,
                &norm2_weight,
                &norm2_bias,
                &fc1_weight,
                &fc1_bias,
                &fc2_weight,
                &fc2_bias,
            ],
        );
        Ok(Self {
            block_index,
            norm1_weight,
            norm1_bias,
            qkv_weight,
            qkv_bias,
            proj_weight,
            proj_bias,
            norm2_weight,
            norm2_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            fingerprint_sha256,
        })
    }

    pub fn bindings(
        &self,
    ) -> [&Qwen36VisionTensorBinding; QWEN36_VISION_TRANSFORMER_BLOCK_SOURCE_COUNT] {
        [
            &self.norm1_weight,
            &self.norm1_bias,
            &self.qkv_weight,
            &self.qkv_bias,
            &self.proj_weight,
            &self.proj_bias,
            &self.norm2_weight,
            &self.norm2_bias,
            &self.fc1_weight,
            &self.fc1_bias,
            &self.fc2_weight,
            &self.fc2_bias,
        ]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionTransformerBlockDeviceSources {
    pub norm1_weight_device_address: u64,
    pub norm1_bias_device_address: u64,
    pub qkv_weight_device_address: u64,
    pub qkv_bias_device_address: u64,
    pub proj_weight_device_address: u64,
    pub proj_bias_device_address: u64,
    pub norm2_weight_device_address: u64,
    pub norm2_bias_device_address: u64,
    pub fc1_weight_device_address: u64,
    pub fc1_bias_device_address: u64,
    pub fc2_weight_device_address: u64,
    pub fc2_bias_device_address: u64,
    pub weight_identity_sha256: [[u8; 32]; 3],
    pub exact_source_count: usize,
    pub source_plan_fingerprint_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionMergerSourcePlan {
    pub norm_weight: Qwen36VisionTensorBinding,
    pub norm_bias: Qwen36VisionTensorBinding,
    pub fc1_weight: Qwen36VisionTensorBinding,
    pub fc1_bias: Qwen36VisionTensorBinding,
    pub fc2_weight: Qwen36VisionTensorBinding,
    pub fc2_bias: Qwen36VisionTensorBinding,
    pub fingerprint_sha256: [u8; 32],
}

impl Qwen36VisionMergerSourcePlan {
    pub fn bind_json(tensor_map: &Value) -> Result<Self, String> {
        Self::bind_for_language_width(tensor_map, QWEN36_VISION_LANGUAGE_HIDDEN_SIZE)
    }

    /// Only the merger changes width between these 27-block vision companions.
    /// Its two final shapes must match the receiving text model, not one another alone.
    pub fn bind_for_language_width(tensor_map: &Value, language_width: usize) -> Result<Self, String> {
        if !matches!(language_width, 2048 | 2560 | QWEN36_VISION_LANGUAGE_HIDDEN_SIZE) {
            return Err(format!("unsupported_qwen_vision_merger_width:{language_width}"));
        }
        let tensors = tensor_map
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| "qwen36_vision_tensor_map_tensors_missing".to_string())?;
        let norm_weight = bind_tensor(
            tensors,
            "vision_merger_norm_weight",
            MERGER_NORM_WEIGHT_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            2_001,
        )?;
        let norm_bias = bind_tensor(
            tensors,
            "vision_merger_norm_bias",
            MERGER_NORM_BIAS_NAME,
            &[QWEN36_VISION_HIDDEN_SIZE],
            2_002,
        )?;
        let fc1_weight = bind_tensor(
            tensors,
            "vision_merger_fc1_weight",
            MERGER_FC1_WEIGHT_NAME,
            &[
                QWEN36_VISION_MERGER_HIDDEN_SIZE,
                QWEN36_VISION_MERGER_HIDDEN_SIZE,
            ],
            2_003,
        )?;
        let fc1_bias = bind_tensor(
            tensors,
            "vision_merger_fc1_bias",
            MERGER_FC1_BIAS_NAME,
            &[QWEN36_VISION_MERGER_HIDDEN_SIZE],
            2_004,
        )?;
        let fc2_weight = bind_tensor(
            tensors,
            "vision_merger_fc2_weight",
            MERGER_FC2_WEIGHT_NAME,
            &[
                language_width,
                QWEN36_VISION_MERGER_HIDDEN_SIZE,
            ],
            2_005,
        )?;
        let fc2_bias = bind_tensor(
            tensors,
            "vision_merger_fc2_bias",
            MERGER_FC2_BIAS_NAME,
            &[language_width],
            2_006,
        )?;
        let fingerprint_sha256 = source_plan_fingerprint_dynamic(
            b"lokai.qwen36.vision.merger-source-plan.v1\0",
            [
                &norm_weight,
                &norm_bias,
                &fc1_weight,
                &fc1_bias,
                &fc2_weight,
                &fc2_bias,
            ],
        );
        Ok(Self {
            norm_weight,
            norm_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            fingerprint_sha256,
        })
    }

    pub fn bindings(&self) -> [&Qwen36VisionTensorBinding; QWEN36_VISION_MERGER_SOURCE_COUNT] {
        [
            &self.norm_weight,
            &self.norm_bias,
            &self.fc1_weight,
            &self.fc1_bias,
            &self.fc2_weight,
            &self.fc2_bias,
        ]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen36VisionMergerDeviceSources {
    pub norm_weight_device_address: u64,
    pub norm_bias_device_address: u64,
    pub fc1_weight_device_address: u64,
    pub fc1_bias_device_address: u64,
    pub fc2_weight_device_address: u64,
    pub fc2_bias_device_address: u64,
    pub weight_identity_sha256: [[u8; 32]; 2],
    pub exact_source_count: usize,
    pub source_plan_fingerprint_sha256: [u8; 32],
}

pub fn qwen36_vision_source_island(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionSourcePlan,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    if plan.fingerprint_sha256 == [0; 32] {
        return Err("qwen36_vision_source_plan_fingerprint_missing".into());
    }
    let bindings = plan.bindings();
    let mut demands = Vec::with_capacity(bindings.len());
    let mut sources = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let coordinate = catalog
            .resolve(binding.plan_slot)
            .map_err(|_| format!("qwen36_vision_catalog_slot_missing:{}", binding.plan_slot))?;
        let source_bytes = coordinate
            .source_end
            .checked_sub(coordinate.source_offset)
            .ok_or_else(|| format!("qwen36_vision_source_range_invalid:{}", binding.role))?;
        if source_bytes != binding.source_bytes {
            return Err(format!(
                "qwen36_vision_source_bytes_changed:{}:{source_bytes}!={}",
                binding.role, binding.source_bytes
            ));
        }
        demands.push(CudaSourceDemand {
            identity_sha256: coordinate.identity_sha256,
            plan_slot: coordinate.plan_slot,
            source_bytes,
            authority: CudaDemandAuthority::Exact,
        });
        sources.push(CudaExactSourceSpec {
            identity_sha256: coordinate.identity_sha256,
            plan_slot: coordinate.plan_slot,
            path: coordinate.path.clone(),
            source_offset: coordinate.source_offset,
            source_bytes,
        });
    }
    let demand_count = u16::try_from(demands.len())
        .map_err(|_| "qwen36_vision_source_count_overflow".to_string())?;
    let submission = CudaSubmission {
        submission_id: token_ordinal
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(901))
            .ok_or_else(|| "qwen36_vision_submission_id_overflow".to_string())?,
        token_ordinal,
        block_ordinal: 0,
        group_ordinal: 901,
        priority: 0,
        stage: CudaExecutionStage::ModelBlockBody,
        completion_scope: CudaCompletionScope::StreamedBlockIsland,
        source: None,
        source_demands: demands,
        source_demand_block_counts: vec![demand_count],
    };
    CudaExactSourceIsland::bind(&submission, sources)
        .map_err(|error| format!("qwen36_vision_source_island:{error}"))
}

pub fn qwen36_vision_block0_source_island(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionBlock0SourcePlan,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    source_island(
        catalog,
        &plan.bindings(),
        plan.fingerprint_sha256,
        token_ordinal,
        0,
        902,
    )
}

pub fn qwen36_vision_block0_tail_source_island(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionBlock0TailSourcePlan,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    source_island(
        catalog,
        &plan.bindings(),
        plan.fingerprint_sha256,
        token_ordinal,
        0,
        903,
    )
}

pub fn qwen36_vision_transformer_block_source_island(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionTransformerBlockSourcePlan,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    let group_ordinal = 1_000u32
        .checked_add(
            u32::try_from(plan.block_index)
                .map_err(|_| "qwen36_vision_block_group_overflow".to_string())?,
        )
        .ok_or_else(|| "qwen36_vision_block_group_overflow".to_string())?;
    source_island(
        catalog,
        &plan.bindings(),
        plan.fingerprint_sha256,
        token_ordinal,
        u32::try_from(plan.block_index)
            .map_err(|_| "qwen36_vision_block_ordinal_overflow".to_string())?,
        group_ordinal,
    )
}

pub fn qwen36_vision_merger_source_island(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionMergerSourcePlan,
    token_ordinal: u64,
) -> Result<CudaExactSourceIsland, String> {
    source_island(
        catalog,
        &plan.bindings(),
        plan.fingerprint_sha256,
        token_ordinal,
        QWEN36_VISION_TRANSFORMER_BLOCKS as u32,
        2_001,
    )
}

pub fn decode_qwen36_vision_block0_host_sources(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionBlock0SourcePlan,
    stage: &CudaExactSourceStage,
) -> Result<Qwen36VisionBlock0HostSources, String> {
    validate_host_payload_bindings(catalog, &plan.bindings(), &stage.payloads)?;
    let by_slot = stage
        .payloads
        .iter()
        .map(|payload| (payload.plan_slot, payload))
        .collect::<BTreeMap<_, _>>();
    let decode = |binding: &Qwen36VisionTensorBinding, values: usize| {
        decode_bf16(
            by_slot
                .get(&binding.plan_slot)
                .ok_or_else(|| format!("qwen36_vision_payload_missing:{}", binding.role))?
                .as_slice(),
            values,
            binding.role,
        )
    };
    Ok(Qwen36VisionBlock0HostSources {
        norm1_weight: decode(&plan.norm1_weight, QWEN36_VISION_HIDDEN_SIZE)?,
        norm1_bias: decode(&plan.norm1_bias, QWEN36_VISION_HIDDEN_SIZE)?,
        qkv_bias: decode(&plan.qkv_bias, QWEN36_VISION_QKV_SIZE)?,
    })
}

pub fn bind_qwen36_vision_block0_device_sources(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionBlock0SourcePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36VisionBlock0DeviceSources, String> {
    validate_device_view_bindings(catalog, &plan.bindings(), stage.views())?;
    let find = |binding: &Qwen36VisionTensorBinding| {
        stage
            .views()
            .iter()
            .find(|view| view.plan_slot == binding.plan_slot)
            .ok_or_else(|| format!("qwen36_vision_device_view_missing:{}", binding.role))
    };
    let norm1_weight = find(&plan.norm1_weight)?;
    let norm1_bias = find(&plan.norm1_bias)?;
    let qkv_weight = find(&plan.qkv_weight)?;
    let qkv_bias = find(&plan.qkv_bias)?;
    Ok(Qwen36VisionBlock0DeviceSources {
        norm1_weight_device_address: norm1_weight.device_pointer() as usize as u64,
        norm1_bias_device_address: norm1_bias.device_pointer() as usize as u64,
        qkv_weight_device_address: qkv_weight.device_pointer() as usize as u64,
        qkv_bias_device_address: qkv_bias.device_pointer() as usize as u64,
        qkv_weight_identity_sha256: qkv_weight.identity_sha256,
        exact_source_count: stage.views().len(),
        source_plan_fingerprint_sha256: plan.fingerprint_sha256,
    })
}

pub fn decode_qwen36_vision_block0_tail_host_sources(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionBlock0TailSourcePlan,
    stage: &CudaExactSourceStage,
) -> Result<Qwen36VisionBlock0TailHostSources, String> {
    validate_host_payload_bindings(catalog, &plan.bindings(), &stage.payloads)?;
    let by_slot = stage
        .payloads
        .iter()
        .map(|payload| (payload.plan_slot, payload))
        .collect::<BTreeMap<_, _>>();
    let decode = |binding: &Qwen36VisionTensorBinding, values: usize| {
        decode_bf16(
            by_slot
                .get(&binding.plan_slot)
                .ok_or_else(|| format!("qwen36_vision_payload_missing:{}", binding.role))?
                .as_slice(),
            values,
            binding.role,
        )
    };
    Ok(Qwen36VisionBlock0TailHostSources {
        proj_bias: decode(&plan.proj_bias, QWEN36_VISION_HIDDEN_SIZE)?,
        norm2_weight: decode(&plan.norm2_weight, QWEN36_VISION_HIDDEN_SIZE)?,
        norm2_bias: decode(&plan.norm2_bias, QWEN36_VISION_HIDDEN_SIZE)?,
        fc1_bias: decode(&plan.fc1_bias, QWEN36_VISION_INTERMEDIATE_SIZE)?,
        fc2_bias: decode(&plan.fc2_bias, QWEN36_VISION_HIDDEN_SIZE)?,
    })
}

pub fn bind_qwen36_vision_block0_tail_device_sources(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionBlock0TailSourcePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36VisionBlock0TailDeviceSources, String> {
    validate_device_view_bindings(catalog, &plan.bindings(), stage.views())?;
    let find = |binding: &Qwen36VisionTensorBinding| {
        stage
            .views()
            .iter()
            .find(|view| view.plan_slot == binding.plan_slot)
            .ok_or_else(|| format!("qwen36_vision_device_view_missing:{}", binding.role))
    };
    let proj = find(&plan.proj_weight)?;
    let proj_bias = find(&plan.proj_bias)?;
    let norm2_weight = find(&plan.norm2_weight)?;
    let norm2_bias = find(&plan.norm2_bias)?;
    let fc1 = find(&plan.fc1_weight)?;
    let fc1_bias = find(&plan.fc1_bias)?;
    let fc2 = find(&plan.fc2_weight)?;
    let fc2_bias = find(&plan.fc2_bias)?;
    Ok(Qwen36VisionBlock0TailDeviceSources {
        proj_weight_device_address: proj.device_pointer() as usize as u64,
        proj_bias_device_address: proj_bias.device_pointer() as usize as u64,
        norm2_weight_device_address: norm2_weight.device_pointer() as usize as u64,
        norm2_bias_device_address: norm2_bias.device_pointer() as usize as u64,
        fc1_weight_device_address: fc1.device_pointer() as usize as u64,
        fc1_bias_device_address: fc1_bias.device_pointer() as usize as u64,
        fc2_weight_device_address: fc2.device_pointer() as usize as u64,
        fc2_bias_device_address: fc2_bias.device_pointer() as usize as u64,
        weight_identity_sha256: [
            proj.identity_sha256,
            fc1.identity_sha256,
            fc2.identity_sha256,
        ],
        exact_source_count: stage.views().len(),
        source_plan_fingerprint_sha256: plan.fingerprint_sha256,
    })
}

pub fn bind_qwen36_vision_transformer_block_device_sources(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionTransformerBlockSourcePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36VisionTransformerBlockDeviceSources, String> {
    validate_device_view_bindings(catalog, &plan.bindings(), stage.views())?;
    let find = |binding: &Qwen36VisionTensorBinding| {
        stage
            .views()
            .iter()
            .find(|view| view.plan_slot == binding.plan_slot)
            .ok_or_else(|| format!("qwen36_vision_device_view_missing:{}", binding.name))
    };
    let norm1_weight = find(&plan.norm1_weight)?;
    let norm1_bias = find(&plan.norm1_bias)?;
    let qkv_weight = find(&plan.qkv_weight)?;
    let qkv_bias = find(&plan.qkv_bias)?;
    let proj_weight = find(&plan.proj_weight)?;
    let proj_bias = find(&plan.proj_bias)?;
    let norm2_weight = find(&plan.norm2_weight)?;
    let norm2_bias = find(&plan.norm2_bias)?;
    let fc1_weight = find(&plan.fc1_weight)?;
    let fc1_bias = find(&plan.fc1_bias)?;
    let fc2_weight = find(&plan.fc2_weight)?;
    let fc2_bias = find(&plan.fc2_bias)?;
    Ok(Qwen36VisionTransformerBlockDeviceSources {
        norm1_weight_device_address: norm1_weight.device_pointer() as usize as u64,
        norm1_bias_device_address: norm1_bias.device_pointer() as usize as u64,
        qkv_weight_device_address: qkv_weight.device_pointer() as usize as u64,
        qkv_bias_device_address: qkv_bias.device_pointer() as usize as u64,
        proj_weight_device_address: proj_weight.device_pointer() as usize as u64,
        proj_bias_device_address: proj_bias.device_pointer() as usize as u64,
        norm2_weight_device_address: norm2_weight.device_pointer() as usize as u64,
        norm2_bias_device_address: norm2_bias.device_pointer() as usize as u64,
        fc1_weight_device_address: fc1_weight.device_pointer() as usize as u64,
        fc1_bias_device_address: fc1_bias.device_pointer() as usize as u64,
        fc2_weight_device_address: fc2_weight.device_pointer() as usize as u64,
        fc2_bias_device_address: fc2_bias.device_pointer() as usize as u64,
        weight_identity_sha256: [
            qkv_weight.identity_sha256,
            fc1_weight.identity_sha256,
            fc2_weight.identity_sha256,
        ],
        exact_source_count: stage.views().len(),
        source_plan_fingerprint_sha256: plan.fingerprint_sha256,
    })
}

pub fn bind_qwen36_vision_merger_device_sources(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionMergerSourcePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36VisionMergerDeviceSources, String> {
    validate_device_view_bindings(catalog, &plan.bindings(), stage.views())?;
    let find = |binding: &Qwen36VisionTensorBinding| {
        stage
            .views()
            .iter()
            .find(|view| view.plan_slot == binding.plan_slot)
            .ok_or_else(|| format!("qwen36_vision_device_view_missing:{}", binding.name))
    };
    let norm_weight = find(&plan.norm_weight)?;
    let norm_bias = find(&plan.norm_bias)?;
    let fc1_weight = find(&plan.fc1_weight)?;
    let fc1_bias = find(&plan.fc1_bias)?;
    let fc2_weight = find(&plan.fc2_weight)?;
    let fc2_bias = find(&plan.fc2_bias)?;
    Ok(Qwen36VisionMergerDeviceSources {
        norm_weight_device_address: norm_weight.device_pointer() as usize as u64,
        norm_bias_device_address: norm_bias.device_pointer() as usize as u64,
        fc1_weight_device_address: fc1_weight.device_pointer() as usize as u64,
        fc1_bias_device_address: fc1_bias.device_pointer() as usize as u64,
        fc2_weight_device_address: fc2_weight.device_pointer() as usize as u64,
        fc2_bias_device_address: fc2_bias.device_pointer() as usize as u64,
        weight_identity_sha256: [fc1_weight.identity_sha256, fc2_weight.identity_sha256],
        exact_source_count: stage.views().len(),
        source_plan_fingerprint_sha256: plan.fingerprint_sha256,
    })
}

fn source_island<const N: usize>(
    catalog: &MlfSourceCatalog,
    bindings: &[&Qwen36VisionTensorBinding; N],
    fingerprint: [u8; 32],
    token_ordinal: u64,
    block_ordinal: u32,
    group_ordinal: u32,
) -> Result<CudaExactSourceIsland, String> {
    if fingerprint == [0; 32] {
        return Err("qwen36_vision_source_plan_fingerprint_missing".into());
    }
    let mut demands = Vec::with_capacity(N);
    let mut sources = Vec::with_capacity(N);
    for binding in bindings {
        let coordinate = catalog
            .resolve(binding.plan_slot)
            .map_err(|_| format!("qwen36_vision_catalog_slot_missing:{}", binding.plan_slot))?;
        let source_bytes = coordinate
            .source_end
            .checked_sub(coordinate.source_offset)
            .ok_or_else(|| format!("qwen36_vision_source_range_invalid:{}", binding.role))?;
        if source_bytes != binding.source_bytes {
            return Err(format!(
                "qwen36_vision_source_bytes_changed:{}:{source_bytes}!={}",
                binding.role, binding.source_bytes
            ));
        }
        demands.push(CudaSourceDemand {
            identity_sha256: coordinate.identity_sha256,
            plan_slot: coordinate.plan_slot,
            source_bytes,
            authority: CudaDemandAuthority::Exact,
        });
        sources.push(CudaExactSourceSpec {
            identity_sha256: coordinate.identity_sha256,
            plan_slot: coordinate.plan_slot,
            path: coordinate.path.clone(),
            source_offset: coordinate.source_offset,
            source_bytes,
        });
    }
    let demand_count =
        u16::try_from(N).map_err(|_| "qwen36_vision_source_count_overflow".to_string())?;
    let submission = CudaSubmission {
        submission_id: token_ordinal
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(group_ordinal as u64))
            .ok_or_else(|| "qwen36_vision_submission_id_overflow".to_string())?,
        token_ordinal,
        block_ordinal,
        group_ordinal,
        priority: 0,
        stage: CudaExecutionStage::ModelBlockBody,
        completion_scope: CudaCompletionScope::StreamedBlockIsland,
        source: None,
        source_demands: demands,
        source_demand_block_counts: vec![demand_count],
    };
    CudaExactSourceIsland::bind(&submission, sources)
        .map_err(|error| format!("qwen36_vision_source_island:{error}"))
}

pub fn decode_qwen36_vision_host_sources(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionSourcePlan,
    stage: &CudaExactSourceStage,
) -> Result<Qwen36VisionHostSources, String> {
    validate_host_payloads(catalog, plan, &stage.payloads)?;
    let by_slot = stage
        .payloads
        .iter()
        .map(|payload| (payload.plan_slot, payload))
        .collect::<BTreeMap<_, _>>();
    Ok(Qwen36VisionHostSources {
        patch_bias: decode_bf16(
            by_slot
                .get(&plan.patch_bias.plan_slot)
                .ok_or_else(|| "qwen36_vision_patch_bias_payload_missing".to_string())?
                .as_slice(),
            QWEN36_VISION_HIDDEN_SIZE,
            "patch_bias",
        )?,
        position_weight: decode_bf16(
            by_slot
                .get(&plan.position_weight.plan_slot)
                .ok_or_else(|| "qwen36_vision_position_payload_missing".to_string())?
                .as_slice(),
            QWEN36_VISION_POSITION_COUNT * QWEN36_VISION_HIDDEN_SIZE,
            "position_weight",
        )?,
    })
}

pub fn bind_qwen36_vision_device_sources(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionSourcePlan,
    stage: &CudaExactDeviceSourceStage,
) -> Result<Qwen36VisionDeviceSources, String> {
    validate_device_views(catalog, plan, stage.views())?;
    let view = stage
        .views()
        .iter()
        .find(|view| view.plan_slot == plan.patch_weight.plan_slot)
        .ok_or_else(|| "qwen36_vision_patch_weight_device_view_missing".to_string())?;
    Ok(Qwen36VisionDeviceSources {
        patch_weight_device_address: view.device_pointer() as usize as u64,
        patch_weight_identity_sha256: view.identity_sha256,
        exact_source_count: stage.views().len(),
        source_plan_fingerprint_sha256: plan.fingerprint_sha256,
    })
}

fn bind_tensor(
    tensors: &[Value],
    role: &'static str,
    expected_name: &str,
    expected_shape: &[usize],
    plan_slot: u64,
) -> Result<Qwen36VisionTensorBinding, String> {
    let matches = tensors
        .iter()
        .filter(|entry| entry.get("name").and_then(Value::as_str) == Some(expected_name))
        .collect::<Vec<_>>();
    if matches.len() != 1 {
        return Err(format!(
            "qwen36_vision_tensor_identity_count:{expected_name}:{}",
            matches.len()
        ));
    }
    let entry = matches[0];
    let dtype = entry
        .get("mlf_dtype")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !dtype.eq_ignore_ascii_case("bf16") {
        return Err(format!(
            "qwen36_vision_tensor_dtype:{expected_name}:{dtype}"
        ));
    }
    let shape = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("qwen36_vision_tensor_shape_missing:{expected_name}"))?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("qwen36_vision_tensor_shape_invalid:{expected_name}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if shape != expected_shape {
        return Err(format!(
            "qwen36_vision_tensor_shape:{expected_name}:{shape:?}!={expected_shape:?}"
        ));
    }
    let source_bytes = entry
        .get("n_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("qwen36_vision_tensor_bytes_missing:{expected_name}"))?;
    let expected_bytes = shape
        .iter()
        .try_fold(2u64, |bytes, dimension| {
            bytes.checked_mul(*dimension as u64)
        })
        .ok_or_else(|| format!("qwen36_vision_tensor_bytes_overflow:{expected_name}"))?;
    if source_bytes != expected_bytes {
        return Err(format!(
            "qwen36_vision_tensor_bytes:{expected_name}:{source_bytes}!={expected_bytes}"
        ));
    }
    Ok(Qwen36VisionTensorBinding {
        role,
        name: expected_name.to_string(),
        mlf_relative_path: format!("{expected_name}_s000000.mlf"),
        shape,
        source_bytes,
        plan_slot,
    })
}

fn source_plan_fingerprint(
    bindings: [&Qwen36VisionTensorBinding; QWEN36_VISION_SOURCE_COUNT],
) -> [u8; 32] {
    source_plan_fingerprint_dynamic(b"lokai.qwen36.vision.source-plan.v1\0", bindings)
}

fn source_plan_fingerprint_dynamic<const N: usize>(
    domain: &[u8],
    bindings: [&Qwen36VisionTensorBinding; N],
) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(domain);
    for binding in bindings {
        digest.update(binding.plan_slot.to_le_bytes());
        digest.update(binding.role.as_bytes());
        digest.update([0]);
        digest.update(binding.name.as_bytes());
        digest.update([0]);
        digest.update(binding.mlf_relative_path.as_bytes());
        digest.update([0]);
        digest.update(binding.source_bytes.to_le_bytes());
        for dimension in &binding.shape {
            digest.update((*dimension as u64).to_le_bytes());
        }
    }
    digest.finalize().into()
}

fn validate_host_payload_bindings<const N: usize>(
    catalog: &MlfSourceCatalog,
    bindings: &[&Qwen36VisionTensorBinding; N],
    payloads: &[CudaExactSourcePayload],
) -> Result<(), String> {
    if payloads.len() != N {
        return Err(format!(
            "qwen36_vision_host_source_count:{}!={N}",
            payloads.len()
        ));
    }
    for (binding, payload) in bindings.iter().zip(payloads) {
        validate_source_identity(
            catalog,
            binding,
            payload.plan_slot,
            payload.identity_sha256,
            payload.len() as u64,
        )?;
    }
    Ok(())
}

fn validate_device_view_bindings<const N: usize>(
    catalog: &MlfSourceCatalog,
    bindings: &[&Qwen36VisionTensorBinding; N],
    views: &[CudaExactDeviceSourceView],
) -> Result<(), String> {
    if views.len() != N {
        return Err(format!(
            "qwen36_vision_device_source_count:{}!={N}",
            views.len()
        ));
    }
    for (binding, view) in bindings.iter().zip(views) {
        validate_source_identity(
            catalog,
            binding,
            view.plan_slot,
            view.identity_sha256,
            view.source_bytes,
        )?;
        if view.device_pointer().is_null() {
            return Err(format!(
                "qwen36_vision_device_source_missing:{}",
                binding.role
            ));
        }
    }
    Ok(())
}

fn validate_host_payloads(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionSourcePlan,
    payloads: &[CudaExactSourcePayload],
) -> Result<(), String> {
    if payloads.len() != QWEN36_VISION_SOURCE_COUNT {
        return Err(format!(
            "qwen36_vision_host_source_count:{}!={QWEN36_VISION_SOURCE_COUNT}",
            payloads.len()
        ));
    }
    for (binding, payload) in plan.bindings().iter().zip(payloads) {
        validate_source_identity(
            catalog,
            binding,
            payload.plan_slot,
            payload.identity_sha256,
            payload.len() as u64,
        )?;
    }
    Ok(())
}

fn validate_device_views(
    catalog: &MlfSourceCatalog,
    plan: &Qwen36VisionSourcePlan,
    views: &[CudaExactDeviceSourceView],
) -> Result<(), String> {
    if views.len() != QWEN36_VISION_SOURCE_COUNT {
        return Err(format!(
            "qwen36_vision_device_source_count:{}!={QWEN36_VISION_SOURCE_COUNT}",
            views.len()
        ));
    }
    for (binding, view) in plan.bindings().iter().zip(views) {
        validate_source_identity(
            catalog,
            binding,
            view.plan_slot,
            view.identity_sha256,
            view.source_bytes,
        )?;
        if view.device_pointer().is_null() {
            return Err(format!(
                "qwen36_vision_device_source_missing:{}",
                binding.role
            ));
        }
    }
    Ok(())
}

fn validate_source_identity(
    catalog: &MlfSourceCatalog,
    binding: &Qwen36VisionTensorBinding,
    actual_slot: u64,
    actual_identity: [u8; 32],
    actual_bytes: u64,
) -> Result<(), String> {
    if actual_slot != binding.plan_slot {
        return Err(format!(
            "qwen36_vision_source_order:{}:{actual_slot}!={}",
            binding.role, binding.plan_slot
        ));
    }
    let coordinate = catalog
        .resolve(binding.plan_slot)
        .map_err(|_| format!("qwen36_vision_catalog_slot_missing:{}", binding.plan_slot))?;
    if actual_identity != coordinate.identity_sha256 {
        return Err(format!(
            "qwen36_vision_source_identity_changed:{}",
            binding.role
        ));
    }
    if actual_bytes != binding.source_bytes {
        return Err(format!(
            "qwen36_vision_source_bytes_changed:{}:{actual_bytes}!={}",
            binding.role, binding.source_bytes
        ));
    }
    Ok(())
}

fn decode_bf16(payload: &[u8], values: usize, role: &str) -> Result<Vec<f32>, String> {
    let expected = values
        .checked_mul(2)
        .ok_or_else(|| format!("qwen36_vision_decode_size_overflow:{role}"))?;
    if payload.len() != expected {
        return Err(format!(
            "qwen36_vision_decode_bytes:{role}:{}!={expected}",
            payload.len()
        ));
    }
    Ok(payload
        .chunks_exact(2)
        .map(|bytes| {
            let value = u16::from_le_bytes([bytes[0], bytes[1]]);
            f32::from_bits((value as u32) << 16)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tensor(name: &str, shape: &[usize]) -> Value {
        let values = shape.iter().product::<usize>();
        json!({"name": name, "shape": shape, "mlf_dtype": "bf16", "n_bytes": values * 2})
    }

    #[test]
    fn binds_exact_vision_entry_roles_in_stable_order() {
        let map = json!({"tensors": [
            tensor(POSITION_WEIGHT_NAME, &[2304, 1152]),
            tensor(PATCH_BIAS_NAME, &[1152]),
            tensor(PATCH_WEIGHT_NAME, &[1152, 3, 2, 16, 16]),
        ]});
        let plan = Qwen36VisionSourcePlan::bind_json(&map).expect("plan");
        assert_ne!(plan.fingerprint_sha256, [0; 32]);
        assert_eq!(plan.bindings().map(|binding| binding.plan_slot), [1, 2, 3]);
        assert_eq!(plan.patch_weight.source_bytes, 3_538_944);
    }

    #[test]
    fn rejects_wrong_shape_or_duplicate_identity() {
        let wrong = json!({"tensors": [
            tensor(PATCH_WEIGHT_NAME, &[1152, 1536]),
            tensor(PATCH_BIAS_NAME, &[1152]),
            tensor(POSITION_WEIGHT_NAME, &[2304, 1152]),
        ]});
        assert!(Qwen36VisionSourcePlan::bind_json(&wrong).is_err());

        let duplicate = json!({"tensors": [
            tensor(PATCH_WEIGHT_NAME, &[1152, 3, 2, 16, 16]),
            tensor(PATCH_WEIGHT_NAME, &[1152, 3, 2, 16, 16]),
            tensor(PATCH_BIAS_NAME, &[1152]),
            tensor(POSITION_WEIGHT_NAME, &[2304, 1152]),
        ]});
        assert!(Qwen36VisionSourcePlan::bind_json(&duplicate).is_err());
    }

    #[test]
    fn binds_block0_norm_and_qkv_roles() {
        let map = json!({"tensors": [
            tensor(BLOCK0_QKV_BIAS_NAME, &[3456]),
            tensor(BLOCK0_NORM1_WEIGHT_NAME, &[1152]),
            tensor(BLOCK0_QKV_WEIGHT_NAME, &[3456, 1152]),
            tensor(BLOCK0_NORM1_BIAS_NAME, &[1152]),
        ]});
        let plan = Qwen36VisionBlock0SourcePlan::bind_json(&map).expect("block0 plan");
        assert_ne!(plan.fingerprint_sha256, [0; 32]);
        assert_eq!(
            plan.bindings().map(|binding| binding.plan_slot),
            [11, 12, 13, 14]
        );
        assert_eq!(plan.qkv_weight.source_bytes, 7_962_624);
    }

    #[test]
    fn binds_complete_block0_tail_roles() {
        let map = json!({"tensors": [
            tensor(BLOCK0_PROJ_WEIGHT_NAME, &[1152, 1152]),
            tensor(BLOCK0_PROJ_BIAS_NAME, &[1152]),
            tensor(BLOCK0_NORM2_WEIGHT_NAME, &[1152]),
            tensor(BLOCK0_NORM2_BIAS_NAME, &[1152]),
            tensor(BLOCK0_FC1_WEIGHT_NAME, &[4304, 1152]),
            tensor(BLOCK0_FC1_BIAS_NAME, &[4304]),
            tensor(BLOCK0_FC2_WEIGHT_NAME, &[1152, 4304]),
            tensor(BLOCK0_FC2_BIAS_NAME, &[1152]),
        ]});
        let plan = Qwen36VisionBlock0TailSourcePlan::bind_json(&map).expect("block0 tail plan");
        assert_ne!(plan.fingerprint_sha256, [0; 32]);
        assert_eq!(
            plan.bindings().map(|binding| binding.plan_slot),
            [21, 22, 23, 24, 25, 26, 27, 28]
        );
        assert_eq!(plan.fc1_weight.source_bytes, 9_916_416);
        assert_eq!(plan.fc2_weight.source_bytes, 9_916_416);
    }

    #[test]
    fn binds_late_transformer_block_and_merger_roles() {
        let block_index = 26;
        let prefix = format!("model.visual.blocks.{block_index}");
        let block_map = json!({"tensors": [
            tensor(&format!("{prefix}.norm1.weight"), &[1152]),
            tensor(&format!("{prefix}.norm1.bias"), &[1152]),
            tensor(&format!("{prefix}.attn.qkv.weight"), &[3456, 1152]),
            tensor(&format!("{prefix}.attn.qkv.bias"), &[3456]),
            tensor(&format!("{prefix}.attn.proj.weight"), &[1152, 1152]),
            tensor(&format!("{prefix}.attn.proj.bias"), &[1152]),
            tensor(&format!("{prefix}.norm2.weight"), &[1152]),
            tensor(&format!("{prefix}.norm2.bias"), &[1152]),
            tensor(&format!("{prefix}.mlp.linear_fc1.weight"), &[4304, 1152]),
            tensor(&format!("{prefix}.mlp.linear_fc1.bias"), &[4304]),
            tensor(&format!("{prefix}.mlp.linear_fc2.weight"), &[1152, 4304]),
            tensor(&format!("{prefix}.mlp.linear_fc2.bias"), &[1152]),
        ]});
        let block_plan = Qwen36VisionTransformerBlockSourcePlan::bind_json(&block_map, block_index)
            .expect("late block plan");
        assert_ne!(block_plan.fingerprint_sha256, [0; 32]);
        assert_eq!(block_plan.bindings().len(), 12);
        assert_eq!(block_plan.bindings()[0].plan_slot, 1_417);
        assert!(Qwen36VisionTransformerBlockSourcePlan::bind_json(&block_map, 27).is_err());

        let merger_map = json!({"tensors": [
            tensor(MERGER_NORM_WEIGHT_NAME, &[1152]),
            tensor(MERGER_NORM_BIAS_NAME, &[1152]),
            tensor(MERGER_FC1_WEIGHT_NAME, &[4608, 4608]),
            tensor(MERGER_FC1_BIAS_NAME, &[4608]),
            tensor(MERGER_FC2_WEIGHT_NAME, &[5120, 4608]),
            tensor(MERGER_FC2_BIAS_NAME, &[5120]),
        ]});
        let merger_plan =
            Qwen36VisionMergerSourcePlan::bind_json(&merger_map).expect("merger plan");
        assert_ne!(merger_plan.fingerprint_sha256, [0; 32]);
        assert_eq!(
            merger_plan.bindings().map(|binding| binding.plan_slot),
            [2_001, 2_002, 2_003, 2_004, 2_005, 2_006]
        );
        for width in [2048, 2560] {
            let mut companion = merger_map.clone();
            companion["tensors"][4] = tensor(MERGER_FC2_WEIGHT_NAME, &[width, 4608]);
            assert!(Qwen36VisionMergerSourcePlan::bind_for_language_width(&companion, width).is_err());
            companion["tensors"][5] = tensor(MERGER_FC2_BIAS_NAME, &[width]);
            let plan = Qwen36VisionMergerSourcePlan::bind_for_language_width(&companion, width).unwrap();
            assert_ne!(plan.fingerprint_sha256, merger_plan.fingerprint_sha256);
            assert!(Qwen36VisionMergerSourcePlan::bind_json(&companion).is_err());
        }
        assert!(Qwen36VisionMergerSourcePlan::bind_for_language_width(&merger_map, 0).is_err());
    }
}
