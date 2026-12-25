//! Low-residency Vulkan Q1 SwiGLU FFN execution island.
//!
//! One reusable geometry owner admits the exact block sources, quantizes the
//! input to Q8, and submits gate/up projection, activation, and down projection
//! as one device program. Only block input and final output cross the boundary.

use crate::pixel_compute::{Buffer, Gpu, Pipeline, Program};
use crate::q1_compute::q1_projection_payload_bytes;
use crate::q1_q8_compute::quantize_q8_1;
use std::ffi::CStr;
use std::fmt;
use std::time::Instant;

const Q1_BLOCK_VALUES: usize = 128;
const Q8_BLOCK_VALUES: usize = 32;
const WORKGROUP_SIZE: usize = 64;
const Q1_Q8_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_packed_words.comp.spv"
));
const Q1_Q8_SHADER_W32_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_packed_words_w32.comp.spv"
));
const Q1_Q8_SHADER_W128_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_packed_words_w128.comp.spv"
));
const Q1_Q8_SHADER_W256_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_packed_words_w256.comp.spv"
));
const Q1_Q8_SHADER_ROW_TILE2_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_packed_words_row_tile2.comp.spv"
));
const Q1_Q8_SHADER_ROW_TILE4_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_packed_words_row_tile4.comp.spv"
));
const Q1_Q8_SHADER_ROW_TILE8_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_packed_words_row_tile8.comp.spv"
));
const Q1_Q8_SWIGLU_GATE_UP_ROW_TILE4_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_swiglu_gate_up_row_tile4.comp.spv"
));
const Q1_Q8_SWIGLU_GATE_UP_SHARED_ACTIVATION_ROW_TILE4_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_swiglu_gate_up_shared_activation_row_tile4.comp.spv"
));
const SWIGLU_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_swiglu_activation.comp.spv"
));
pub const Q8_QUANTIZE_SHADER_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_quantize.comp.spv"));
const Q1_F32_SHADER_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q1_rowdot.comp.spv"));

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q1Q8FfnDownVariant {
    #[default]
    F32,
    Q8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q1Q8FfnWorkgroupWidth {
    W32,
    #[default]
    W64,
    W128,
    W256,
}

impl Q1Q8FfnWorkgroupWidth {
    pub fn size(self) -> usize {
        match self {
            Self::W32 => 32,
            Self::W64 => 64,
            Self::W128 => 128,
            Self::W256 => 256,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::W32 => "w32",
            Self::W64 => "w64",
            Self::W128 => "w128",
            Self::W256 => "w256",
        }
    }

    fn shader(self) -> &'static [u8] {
        match self {
            Self::W32 => Q1_Q8_SHADER_W32_SPV,
            Self::W64 => Q1_Q8_SHADER_SPV,
            Self::W128 => Q1_Q8_SHADER_W128_SPV,
            Self::W256 => Q1_Q8_SHADER_W256_SPV,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q1Q8FfnRowTile {
    #[default]
    Rows1,
    Rows2,
    Rows4,
    Rows8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q1Q8FfnGateUpVariant {
    #[default]
    SeparateActivation,
    FusedSwiGluTile4,
    FusedSwiGluSharedActivationTile4,
}

impl Q1Q8FfnGateUpVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SeparateActivation => "separate_projection_activation",
            Self::FusedSwiGluTile4 => "fused_gate_up_swiglu_tile4",
            Self::FusedSwiGluSharedActivationTile4 => {
                "fused_gate_up_swiglu_shared_activation_tile4"
            }
        }
    }
}

impl Q1Q8FfnRowTile {
    pub fn size(self) -> usize {
        match self {
            Self::Rows1 => 1,
            Self::Rows2 => 2,
            Self::Rows4 => 4,
            Self::Rows8 => 8,
        }
    }

    fn shader(self, workgroup_width: Q1Q8FfnWorkgroupWidth) -> Option<&'static [u8]> {
        match (self, workgroup_width) {
            (Self::Rows1, width) => Some(width.shader()),
            (Self::Rows2, Q1Q8FfnWorkgroupWidth::W64) => Some(Q1_Q8_SHADER_ROW_TILE2_SPV),
            (Self::Rows4, Q1Q8FfnWorkgroupWidth::W64) => Some(Q1_Q8_SHADER_ROW_TILE4_SPV),
            (Self::Rows8, Q1Q8FfnWorkgroupWidth::W64) => Some(Q1_Q8_SHADER_ROW_TILE8_SPV),
            _ => None,
        }
    }
}

impl Q1Q8FfnDownVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32_activation",
            Self::Q8 => "q8_activation",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q1Q8FfnCreateReceipt {
    pub down_input_variant: String,
    pub gate_up_variant: String,
    pub projection_workgroup_width: usize,
    pub packed_projection_row_tile: usize,
    pub resource_create_ms: f64,
    pub pipeline_create_ms: f64,
    pub program_record_ms: f64,
    pub required_logical_bytes: u64,
    pub peak_owned_vulkan_bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q1Q8FfnExecutionReceipt {
    pub source_upload_performed: bool,
    pub source_upload_ms: f64,
    pub host_quantize_ms: f64,
    pub input_write_ms: f64,
    pub queue_submit_ms: f64,
    pub completion_wait_ms: f64,
    pub output_read_ms: f64,
    pub total_execution_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Q1Q8FfnVulkanError {
    EmptyShape,
    DimensionNotBlockAligned {
        name: &'static str,
        value: usize,
    },
    InputLengthMismatch {
        actual: usize,
        expected: usize,
    },
    PayloadLengthMismatch {
        name: &'static str,
        actual: usize,
        expected: usize,
    },
    LengthOverflow,
    MemoryBoundTooSmall {
        required: u64,
        admitted: u64,
    },
    UnsupportedProjectionGeometry {
        workgroup_width: usize,
        row_tile: usize,
    },
    Quantization(String),
    Vulkan(String),
}

impl fmt::Display for Q1Q8FfnVulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Q1Q8FfnVulkanError {}

fn vulkan_error(error: impl fmt::Display) -> Q1Q8FfnVulkanError {
    Q1Q8FfnVulkanError::Vulkan(error.to_string())
}

fn checked_bytes(elements: usize, element_bytes: usize) -> Result<usize, Q1Q8FfnVulkanError> {
    elements
        .checked_mul(element_bytes)
        .ok_or(Q1Q8FfnVulkanError::LengthOverflow)
}

pub fn q1_q8_ffn_required_bytes(
    hidden_dim: usize,
    ffn_dim: usize,
    rows: usize,
) -> Result<u64, Q1Q8FfnVulkanError> {
    q1_q8_ffn_required_bytes_with_down_variant(hidden_dim, ffn_dim, rows, Q1Q8FfnDownVariant::F32)
}

pub fn q1_q8_ffn_required_bytes_with_down_variant(
    hidden_dim: usize,
    ffn_dim: usize,
    rows: usize,
    down_variant: Q1Q8FfnDownVariant,
) -> Result<u64, Q1Q8FfnVulkanError> {
    if hidden_dim == 0 || ffn_dim == 0 || rows == 0 {
        return Err(Q1Q8FfnVulkanError::EmptyShape);
    }
    for (name, value) in [("hidden_dim", hidden_dim), ("ffn_dim", ffn_dim)] {
        if value % Q1_BLOCK_VALUES != 0 {
            return Err(Q1Q8FfnVulkanError::DimensionNotBlockAligned { name, value });
        }
    }
    if hidden_dim % Q8_BLOCK_VALUES != 0 {
        return Err(Q1Q8FfnVulkanError::DimensionNotBlockAligned {
            name: "hidden_dim_q8",
            value: hidden_dim,
        });
    }

    let projection_payload = q1_projection_payload_bytes(hidden_dim, ffn_dim)
        .map_err(|_| Q1Q8FfnVulkanError::LengthOverflow)?;
    let down_payload = q1_projection_payload_bytes(ffn_dim, hidden_dim)
        .map_err(|_| Q1Q8FfnVulkanError::LengthOverflow)?;
    let input_elements = rows
        .checked_mul(hidden_dim)
        .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
    let gate_up_elements = rows
        .checked_mul(ffn_dim)
        .and_then(|value| value.checked_mul(2))
        .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
    let activated_elements = rows
        .checked_mul(ffn_dim)
        .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
    let scale_elements = input_elements / Q8_BLOCK_VALUES;
    let output_elements = input_elements;
    let mut required = projection_payload
        .checked_mul(2)
        .and_then(|value| value.checked_add(down_payload))
        .and_then(|value| value.checked_add(input_elements))
        .and_then(|value| value.checked_add(checked_bytes(scale_elements, 4).ok()?))
        .and_then(|value| value.checked_add(checked_bytes(gate_up_elements, 4).ok()?))
        .and_then(|value| value.checked_add(checked_bytes(activated_elements, 4).ok()?))
        .and_then(|value| value.checked_add(checked_bytes(output_elements, 4).ok()?))
        .and_then(|value| value.checked_add(16 * 3 + 4))
        .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
    if down_variant == Q1Q8FfnDownVariant::Q8 {
        let activated_scale_elements = activated_elements / Q8_BLOCK_VALUES;
        required = required
            .checked_add(activated_elements)
            .and_then(|value| value.checked_add(checked_bytes(activated_scale_elements, 4).ok()?))
            .and_then(|value| value.checked_add(16))
            .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
    }
    u64::try_from(required).map_err(|_| Q1Q8FfnVulkanError::LengthOverflow)
}

pub struct Q1Q8FfnSession {
    gpu: Option<Gpu>,
    q8_input: Option<Buffer>,
    gate_up_payload: Option<Buffer>,
    gate_up_output: Option<Buffer>,
    gate_up_params: Option<Buffer>,
    input_scales: Option<Buffer>,
    activated: Option<Buffer>,
    activation_params: Option<Buffer>,
    activated_q8: Option<Buffer>,
    activated_scales: Option<Buffer>,
    quantize_params: Option<Buffer>,
    down_payload: Option<Buffer>,
    output: Option<Buffer>,
    down_params: Option<Buffer>,
    reserved: Option<Buffer>,
    gate_up_pipeline: Option<Pipeline>,
    activation_pipeline: Option<Pipeline>,
    quantize_pipeline: Option<Pipeline>,
    down_pipeline: Option<Pipeline>,
    program: Option<Program>,
    hidden_dim: usize,
    rows: usize,
    projection_payload_bytes: usize,
    down_payload_bytes: usize,
    create_receipt: Q1Q8FfnCreateReceipt,
}

impl Q1Q8FfnSession {
    pub fn new(
        hidden_dim: usize,
        ffn_dim: usize,
        rows: usize,
        admitted_owned_memory_bytes: u64,
    ) -> Result<Self, Q1Q8FfnVulkanError> {
        Self::new_with_down_variant(
            hidden_dim,
            ffn_dim,
            rows,
            admitted_owned_memory_bytes,
            Q1Q8FfnDownVariant::F32,
        )
    }

    pub fn new_with_down_variant(
        hidden_dim: usize,
        ffn_dim: usize,
        rows: usize,
        admitted_owned_memory_bytes: u64,
        down_variant: Q1Q8FfnDownVariant,
    ) -> Result<Self, Q1Q8FfnVulkanError> {
        Self::new_with_variants(
            hidden_dim,
            ffn_dim,
            rows,
            admitted_owned_memory_bytes,
            down_variant,
            Q1Q8FfnWorkgroupWidth::W64,
        )
    }

    pub fn new_with_variants(
        hidden_dim: usize,
        ffn_dim: usize,
        rows: usize,
        admitted_owned_memory_bytes: u64,
        down_variant: Q1Q8FfnDownVariant,
        projection_workgroup_width: Q1Q8FfnWorkgroupWidth,
    ) -> Result<Self, Q1Q8FfnVulkanError> {
        Self::new_with_geometry(
            hidden_dim,
            ffn_dim,
            rows,
            admitted_owned_memory_bytes,
            down_variant,
            projection_workgroup_width,
            Q1Q8FfnRowTile::Rows1,
        )
    }

    pub fn new_with_geometry(
        hidden_dim: usize,
        ffn_dim: usize,
        rows: usize,
        admitted_owned_memory_bytes: u64,
        down_variant: Q1Q8FfnDownVariant,
        projection_workgroup_width: Q1Q8FfnWorkgroupWidth,
        packed_projection_row_tile: Q1Q8FfnRowTile,
    ) -> Result<Self, Q1Q8FfnVulkanError> {
        Self::new_with_geometry_and_gate_up_variant(
            hidden_dim,
            ffn_dim,
            rows,
            admitted_owned_memory_bytes,
            down_variant,
            projection_workgroup_width,
            packed_projection_row_tile,
            Q1Q8FfnGateUpVariant::SeparateActivation,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_geometry_and_gate_up_variant(
        hidden_dim: usize,
        ffn_dim: usize,
        rows: usize,
        admitted_owned_memory_bytes: u64,
        down_variant: Q1Q8FfnDownVariant,
        projection_workgroup_width: Q1Q8FfnWorkgroupWidth,
        packed_projection_row_tile: Q1Q8FfnRowTile,
        gate_up_variant: Q1Q8FfnGateUpVariant,
    ) -> Result<Self, Q1Q8FfnVulkanError> {
        let fused_tile4 = gate_up_variant != Q1Q8FfnGateUpVariant::SeparateActivation;
        if fused_tile4
            && (projection_workgroup_width != Q1Q8FfnWorkgroupWidth::W64
                || packed_projection_row_tile != Q1Q8FfnRowTile::Rows4)
        {
            return Err(Q1Q8FfnVulkanError::UnsupportedProjectionGeometry {
                workgroup_width: projection_workgroup_width.size(),
                row_tile: packed_projection_row_tile.size(),
            });
        }
        let packed_projection_shader = packed_projection_row_tile
            .shader(projection_workgroup_width)
            .ok_or(Q1Q8FfnVulkanError::UnsupportedProjectionGeometry {
                workgroup_width: projection_workgroup_width.size(),
                row_tile: packed_projection_row_tile.size(),
            })?;
        let required_logical_bytes =
            q1_q8_ffn_required_bytes_with_down_variant(hidden_dim, ffn_dim, rows, down_variant)?;
        if admitted_owned_memory_bytes < required_logical_bytes {
            return Err(Q1Q8FfnVulkanError::MemoryBoundTooSmall {
                required: required_logical_bytes,
                admitted: admitted_owned_memory_bytes,
            });
        }
        let projection_payload_bytes = q1_projection_payload_bytes(hidden_dim, ffn_dim)
            .map_err(|_| Q1Q8FfnVulkanError::LengthOverflow)?;
        let down_payload_bytes = q1_projection_payload_bytes(ffn_dim, hidden_dim)
            .map_err(|_| Q1Q8FfnVulkanError::LengthOverflow)?;
        let input_elements = rows
            .checked_mul(hidden_dim)
            .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
        let gate_up_elements = rows
            .checked_mul(ffn_dim)
            .and_then(|value| value.checked_mul(2))
            .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
        let activated_elements = rows
            .checked_mul(ffn_dim)
            .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
        let scale_elements = input_elements / Q8_BLOCK_VALUES;

        let mut gpu = unsafe { Gpu::new_with_owned_memory_bound(admitted_owned_memory_bytes) }
            .map_err(vulkan_error)?;
        let resource_started = Instant::now();
        let q8_input = unsafe { gpu.streaming_buffer(input_elements) }.map_err(vulkan_error)?;
        let gate_up_payload =
            unsafe { gpu.streaming_buffer(projection_payload_bytes * 2) }.map_err(vulkan_error)?;
        let gate_up_output = unsafe { gpu.streaming_buffer(checked_bytes(gate_up_elements, 4)?) }
            .map_err(vulkan_error)?;
        let gate_up_output_dim = match gate_up_variant {
            Q1Q8FfnGateUpVariant::SeparateActivation => ffn_dim
                .checked_mul(2)
                .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?,
            Q1Q8FfnGateUpVariant::FusedSwiGluTile4 => ffn_dim,
            Q1Q8FfnGateUpVariant::FusedSwiGluSharedActivationTile4 => ffn_dim,
        };
        let gate_up_params = unsafe { gpu.params(hidden_dim, gate_up_output_dim, rows as u32) }
            .map_err(vulkan_error)?;
        let input_scales = unsafe { gpu.streaming_buffer(checked_bytes(scale_elements, 4)?) }
            .map_err(vulkan_error)?;
        let activated = unsafe { gpu.streaming_buffer(checked_bytes(activated_elements, 4)?) }
            .map_err(vulkan_error)?;
        let activation_params = unsafe { gpu.params(ffn_dim, rows, 0) }.map_err(vulkan_error)?;
        let (activated_q8, activated_scales, quantize_params) = if down_variant
            == Q1Q8FfnDownVariant::Q8
        {
            let scale_elements = activated_elements / Q8_BLOCK_VALUES;
            (
                Some(unsafe { gpu.streaming_buffer(activated_elements) }.map_err(vulkan_error)?),
                Some(
                    unsafe { gpu.streaming_buffer(checked_bytes(scale_elements, 4)?) }
                        .map_err(vulkan_error)?,
                ),
                Some(unsafe { gpu.params(ffn_dim, rows, 0) }.map_err(vulkan_error)?),
            )
        } else {
            (None, None, None)
        };
        let down_payload =
            unsafe { gpu.streaming_buffer(down_payload_bytes) }.map_err(vulkan_error)?;
        let output = unsafe { gpu.streaming_buffer(checked_bytes(input_elements, 4)?) }
            .map_err(vulkan_error)?;
        let down_params =
            unsafe { gpu.params(ffn_dim, hidden_dim, rows as u32) }.map_err(vulkan_error)?;
        let reserved = unsafe { gpu.streaming_buffer(4) }.map_err(vulkan_error)?;
        let resource_create_ms = resource_started.elapsed().as_secs_f64() * 1000.0;

        let pipeline_started = Instant::now();
        let entry = CStr::from_bytes_with_nul(b"main\0").expect("static entry point");
        let gate_up_shader = match gate_up_variant {
            Q1Q8FfnGateUpVariant::SeparateActivation => packed_projection_shader,
            Q1Q8FfnGateUpVariant::FusedSwiGluTile4 => Q1_Q8_SWIGLU_GATE_UP_ROW_TILE4_SPV,
            Q1Q8FfnGateUpVariant::FusedSwiGluSharedActivationTile4 => {
                Q1_Q8_SWIGLU_GATE_UP_SHARED_ACTIVATION_ROW_TILE4_SPV
            }
        };
        let gate_up_pipeline =
            unsafe { gpu.pipeline(gate_up_shader, entry) }.map_err(vulkan_error)?;
        let activation_pipeline = if gate_up_variant == Q1Q8FfnGateUpVariant::SeparateActivation {
            Some(unsafe { gpu.pipeline(SWIGLU_SHADER_SPV, entry) }.map_err(vulkan_error)?)
        } else {
            None
        };
        let quantize_pipeline = if down_variant == Q1Q8FfnDownVariant::Q8 {
            Some(unsafe { gpu.pipeline(Q8_QUANTIZE_SHADER_SPV, entry) }.map_err(vulkan_error)?)
        } else {
            None
        };
        let down_shader = match down_variant {
            Q1Q8FfnDownVariant::F32 => Q1_F32_SHADER_SPV,
            Q1Q8FfnDownVariant::Q8 => packed_projection_shader,
        };
        let down_pipeline = unsafe { gpu.pipeline(down_shader, entry) }.map_err(vulkan_error)?;
        let pipeline_create_ms = pipeline_started.elapsed().as_secs_f64() * 1000.0;

        let program_started = Instant::now();
        let projection_workgroup_size = projection_workgroup_width.size();
        let packed_projection_rows = packed_projection_row_tile.size();
        let row_tiles = rows.div_ceil(packed_projection_rows);
        let gate_up_projection_elements = row_tiles
            .checked_mul(gate_up_output_dim)
            .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
        let gate_up_workgroups = gate_up_projection_elements.div_ceil(projection_workgroup_size);
        let activation_workgroups = activated_elements.div_ceil(WORKGROUP_SIZE);
        let down_workgroups = match down_variant {
            Q1Q8FfnDownVariant::F32 => input_elements.div_ceil(WORKGROUP_SIZE),
            Q1Q8FfnDownVariant::Q8 => row_tiles
                .checked_mul(hidden_dim)
                .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?
                .div_ceil(projection_workgroup_size),
        };
        let gate_up_stage_output = match gate_up_variant {
            Q1Q8FfnGateUpVariant::SeparateActivation => &gate_up_output,
            Q1Q8FfnGateUpVariant::FusedSwiGluTile4 => &activated,
            Q1Q8FfnGateUpVariant::FusedSwiGluSharedActivationTile4 => &activated,
        };
        let gate_up_step = (
            &gate_up_pipeline,
            [
                &q8_input,
                &gate_up_payload,
                gate_up_stage_output,
                &gate_up_params,
                &input_scales,
            ],
            gate_up_workgroups - 1,
        );
        let program = unsafe {
            match (gate_up_variant, down_variant) {
                (Q1Q8FfnGateUpVariant::SeparateActivation, Q1Q8FfnDownVariant::F32) => {
                    let activation_pipeline_ref = activation_pipeline
                        .as_ref()
                        .expect("separate activation pipeline");
                    gpu.program(&[
                        gate_up_step,
                        (
                            activation_pipeline_ref,
                            [
                                &gate_up_output,
                                &reserved,
                                &activated,
                                &activation_params,
                                &reserved,
                            ],
                            activation_workgroups - 1,
                        ),
                        (
                            &down_pipeline,
                            [&activated, &down_payload, &output, &down_params, &reserved],
                            down_workgroups - 1,
                        ),
                    ])
                }
                (
                    Q1Q8FfnGateUpVariant::FusedSwiGluTile4
                    | Q1Q8FfnGateUpVariant::FusedSwiGluSharedActivationTile4,
                    Q1Q8FfnDownVariant::F32,
                ) => gpu.program(&[
                    gate_up_step,
                    (
                        &down_pipeline,
                        [&activated, &down_payload, &output, &down_params, &reserved],
                        down_workgroups - 1,
                    ),
                ]),
                (variant, Q1Q8FfnDownVariant::Q8) => {
                    let activated_q8_ref = activated_q8.as_ref().expect("q8 down buffer");
                    let activated_scales_ref = activated_scales.as_ref().expect("q8 down scales");
                    let quantize_params_ref = quantize_params.as_ref().expect("q8 down params");
                    let quantize_pipeline_ref =
                        quantize_pipeline.as_ref().expect("q8 down pipeline");
                    let quantize_blocks = activated_elements / Q8_BLOCK_VALUES;
                    let quantize_workgroups = quantize_blocks.div_ceil(WORKGROUP_SIZE);
                    let quantize_step = (
                        quantize_pipeline_ref,
                        [
                            &activated,
                            &reserved,
                            activated_q8_ref,
                            quantize_params_ref,
                            activated_scales_ref,
                        ],
                        quantize_workgroups - 1,
                    );
                    let down_step = (
                        &down_pipeline,
                        [
                            activated_q8_ref,
                            &down_payload,
                            &output,
                            &down_params,
                            activated_scales_ref,
                        ],
                        down_workgroups - 1,
                    );
                    if variant == Q1Q8FfnGateUpVariant::SeparateActivation {
                        let activation_pipeline_ref = activation_pipeline
                            .as_ref()
                            .expect("separate activation pipeline");
                        gpu.program(&[
                            gate_up_step,
                            (
                                activation_pipeline_ref,
                                [
                                    &gate_up_output,
                                    &reserved,
                                    &activated,
                                    &activation_params,
                                    &reserved,
                                ],
                                activation_workgroups - 1,
                            ),
                            quantize_step,
                            down_step,
                        ])
                    } else {
                        gpu.program(&[gate_up_step, quantize_step, down_step])
                    }
                }
            }
        }
        .map_err(vulkan_error)?;
        let program_record_ms = program_started.elapsed().as_secs_f64() * 1000.0;
        let peak_owned_vulkan_bytes = gpu.peak;

        Ok(Self {
            gpu: Some(gpu),
            q8_input: Some(q8_input),
            gate_up_payload: Some(gate_up_payload),
            gate_up_output: Some(gate_up_output),
            gate_up_params: Some(gate_up_params),
            input_scales: Some(input_scales),
            activated: Some(activated),
            activation_params: Some(activation_params),
            activated_q8,
            activated_scales,
            quantize_params,
            down_payload: Some(down_payload),
            output: Some(output),
            down_params: Some(down_params),
            reserved: Some(reserved),
            gate_up_pipeline: Some(gate_up_pipeline),
            activation_pipeline,
            quantize_pipeline,
            down_pipeline: Some(down_pipeline),
            program: Some(program),
            hidden_dim,
            rows,
            projection_payload_bytes,
            down_payload_bytes,
            create_receipt: Q1Q8FfnCreateReceipt {
                down_input_variant: down_variant.as_str().to_string(),
                gate_up_variant: gate_up_variant.as_str().to_string(),
                projection_workgroup_width: projection_workgroup_size,
                packed_projection_row_tile: packed_projection_rows,
                resource_create_ms,
                pipeline_create_ms,
                program_record_ms,
                required_logical_bytes,
                peak_owned_vulkan_bytes,
            },
        })
    }

    pub fn inventory(&self) -> &serde_json::Value {
        &self.gpu.as_ref().expect("live session").inventory
    }

    pub fn create_receipt(&self) -> &Q1Q8FfnCreateReceipt {
        &self.create_receipt
    }

    pub fn execute(
        &mut self,
        gate_payload: &[u8],
        up_payload: &[u8],
        down_payload: &[u8],
        input: &[f32],
    ) -> Result<(Vec<f32>, Q1Q8FfnExecutionReceipt), Q1Q8FfnVulkanError> {
        self.execute_inner(Some((gate_payload, up_payload, down_payload)), input)
    }

    /// Execute another activation tile while retaining the exact sources from
    /// the preceding call. The module owner must bind this to stable immutable
    /// source identities and may only call it after a successful source upload.
    pub fn execute_reusing_loaded_sources(
        &mut self,
        input: &[f32],
    ) -> Result<(Vec<f32>, Q1Q8FfnExecutionReceipt), Q1Q8FfnVulkanError> {
        self.execute_inner(None, input)
    }

    fn execute_inner(
        &mut self,
        sources: Option<(&[u8], &[u8], &[u8])>,
        input: &[f32],
    ) -> Result<(Vec<f32>, Q1Q8FfnExecutionReceipt), Q1Q8FfnVulkanError> {
        if let Some((gate_payload, up_payload, down_payload)) = sources {
            for (name, payload, expected) in [
                ("gate", gate_payload, self.projection_payload_bytes),
                ("up", up_payload, self.projection_payload_bytes),
                ("down", down_payload, self.down_payload_bytes),
            ] {
                if payload.len() != expected {
                    return Err(Q1Q8FfnVulkanError::PayloadLengthMismatch {
                        name,
                        actual: payload.len(),
                        expected,
                    });
                }
            }
        }
        let expected_input = self
            .rows
            .checked_mul(self.hidden_dim)
            .ok_or(Q1Q8FfnVulkanError::LengthOverflow)?;
        if input.len() != expected_input {
            return Err(Q1Q8FfnVulkanError::InputLengthMismatch {
                actual: input.len(),
                expected: expected_input,
            });
        }

        let total_started = Instant::now();
        let gpu = self.gpu.as_ref().expect("live session");
        let gate_up_buffer = self.gate_up_payload.as_ref().expect("live gate/up payload");
        let down_buffer = self.down_payload.as_ref().expect("live down payload");
        let source_started = Instant::now();
        if let Some((gate_payload, up_payload, down_payload)) = sources {
            unsafe {
                gpu.write_bytes(gate_up_buffer, gate_payload);
                gpu.write_bytes_at(gate_up_buffer, self.projection_payload_bytes, up_payload);
                gpu.write_bytes(down_buffer, down_payload);
                gpu.flush(gate_up_buffer).map_err(vulkan_error)?;
                gpu.flush(down_buffer).map_err(vulkan_error)?;
            }
        }
        let source_upload_ms = source_started.elapsed().as_secs_f64() * 1000.0;

        let quantize_started = Instant::now();
        let (packed_input, input_scales) = quantize_q8_1(input)
            .map_err(|error| Q1Q8FfnVulkanError::Quantization(error.to_string()))?;
        let host_quantize_ms = quantize_started.elapsed().as_secs_f64() * 1000.0;

        let q8_input = self.q8_input.as_ref().expect("live q8 input");
        let scales = self.input_scales.as_ref().expect("live input scales");
        let output = self.output.as_ref().expect("live output");
        let input_started = Instant::now();
        unsafe {
            gpu.write_bytes(q8_input, &packed_input);
            gpu.reset(scales, &input_scales);
            gpu.flush(q8_input).map_err(vulkan_error)?;
            gpu.flush(scales).map_err(vulkan_error)?;
        }
        let input_write_ms = input_started.elapsed().as_secs_f64() * 1000.0;

        let program = self.program.as_ref().expect("live program");
        let queue_submit_ms = unsafe { gpu.submit_async(program) }.map_err(vulkan_error)?;
        let completion_wait_ms = unsafe { gpu.wait(program) }.map_err(vulkan_error)?;
        let read_started = Instant::now();
        unsafe { gpu.invalidate(output) }.map_err(vulkan_error)?;
        let values = unsafe { gpu.read_f32_range(output, 0, expected_input) };
        let output_read_ms = read_started.elapsed().as_secs_f64() * 1000.0;
        let total_execution_ms = total_started.elapsed().as_secs_f64() * 1000.0;
        Ok((
            values,
            Q1Q8FfnExecutionReceipt {
                source_upload_performed: sources.is_some(),
                source_upload_ms,
                host_quantize_ms,
                input_write_ms,
                queue_submit_ms,
                completion_wait_ms,
                output_read_ms,
                total_execution_ms,
            },
        ))
    }

    pub fn finish(mut self) -> Result<(), Q1Q8FfnVulkanError> {
        self.cleanup()
    }

    fn cleanup(&mut self) -> Result<(), Q1Q8FfnVulkanError> {
        let Some(mut gpu) = self.gpu.take() else {
            return Ok(());
        };
        unsafe {
            if let Some(program) = self.program.take() {
                gpu.free_program(program);
            }
            for pipeline in [
                self.down_pipeline.take(),
                self.quantize_pipeline.take(),
                self.activation_pipeline.take(),
                self.gate_up_pipeline.take(),
            ]
            .into_iter()
            .flatten()
            {
                gpu.free_pipeline(pipeline);
            }
            for buffer in [
                self.reserved.take(),
                self.down_params.take(),
                self.output.take(),
                self.down_payload.take(),
                self.quantize_params.take(),
                self.activated_scales.take(),
                self.activated_q8.take(),
                self.activation_params.take(),
                self.activated.take(),
                self.input_scales.take(),
                self.gate_up_params.take(),
                self.gate_up_output.take(),
                self.gate_up_payload.take(),
                self.q8_input.take(),
            ]
            .into_iter()
            .flatten()
            {
                gpu.free(buffer);
            }
            gpu.finish().map_err(vulkan_error)
        }
    }
}

impl Drop for Q1Q8FfnSession {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_contract_scales_scratch_with_rows_not_source_payloads() {
        let single = q1_q8_ffn_required_bytes(128, 256, 1).unwrap();
        let triple = q1_q8_ffn_required_bytes(128, 256, 3).unwrap();
        let per_extra_row =
            128 + (128 / Q8_BLOCK_VALUES) * 4 + (2 * 256 * 4) + (256 * 4) + (128 * 4);
        assert_eq!(triple, single + (2 * per_extra_row) as u64);
    }

    #[test]
    fn q8_down_contract_adds_only_bounded_activation_storage() {
        let f32 = q1_q8_ffn_required_bytes(128, 256, 3).unwrap();
        let q8 = q1_q8_ffn_required_bytes_with_down_variant(128, 256, 3, Q1Q8FfnDownVariant::Q8)
            .unwrap();
        let activated_elements = 3 * 256;
        let expected = activated_elements + (activated_elements / Q8_BLOCK_VALUES) * 4 + 16;
        assert_eq!(q8, f32 + expected as u64);
    }

    #[test]
    fn memory_contract_rejects_unaligned_dimensions() {
        assert!(matches!(
            q1_q8_ffn_required_bytes(129, 256, 1),
            Err(Q1Q8FfnVulkanError::DimensionNotBlockAligned {
                name: "hidden_dim",
                value: 129
            })
        ));
    }

    #[test]
    fn row_tiling_is_bounded_to_the_qualified_workgroup_width() {
        assert!(Q1Q8FfnRowTile::Rows2
            .shader(Q1Q8FfnWorkgroupWidth::W64)
            .is_some());
        assert!(Q1Q8FfnRowTile::Rows4
            .shader(Q1Q8FfnWorkgroupWidth::W64)
            .is_some());
        assert!(Q1Q8FfnRowTile::Rows8
            .shader(Q1Q8FfnWorkgroupWidth::W64)
            .is_some());
        assert!(Q1Q8FfnRowTile::Rows2
            .shader(Q1Q8FfnWorkgroupWidth::W32)
            .is_none());
    }
}
