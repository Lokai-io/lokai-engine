//! Persistent dense-Q8 Vulkan SwiGLU FFN canary.
//!
//! Q8_0 model sources remain resident for the session. Each execution prepares
//! the F32 block input as Q8 on the host, then gate, up, SwiGLU, activation
//! quantization, and down projection execute in one Vulkan command buffer.

use crate::pixel_compute::{Buffer, Gpu, Pipeline, Program};
use lokai_quant_q4_q5_q8::{quantize_activations_q8, BLOCK_VALUES, Q8_0_BLOCK_BYTES};
use std::ffi::CStr;
use std::fmt;
use std::time::Instant;

const WORKGROUP_SIZE: usize = 64;
const Q8_Q8_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q8_q8_rowdot_packed_words.comp.spv"
));
const Q8_Q8_ROW_TILE4_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q8_q8_rowdot_packed_words_row_tile4.comp.spv"
));
const Q8_Q8_ROW_TILE8_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q8_q8_rowdot_packed_words_row_tile8.comp.spv"
));
const Q8_Q8_ROW_TILE16_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q8_q8_rowdot_packed_words_row_tile16.comp.spv"
));
const SWIGLU_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_swiglu_activation.comp.spv"
));
const Q8_QUANTIZE_SHADER_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_quantize.comp.spv"));

#[derive(Clone, Debug, PartialEq)]
pub struct Q8Q8FfnCreateReceipt {
    pub cooperative_output_rows: bool,
    pub native_half_decode: bool,
    pub projection_row_tile: usize,
    pub resource_create_ms: f64,
    pub pipeline_create_ms: f64,
    pub program_record_ms: f64,
    pub required_logical_bytes: u64,
    pub peak_owned_vulkan_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q8Q8FfnRowTile {
    #[default]
    Rows1,
    Rows4,
    Rows8,
    Rows16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q8Q8FfnProjectionVariant {
    #[default]
    PackedOutputRows,
    CooperativeOutputRows,
    NativeHalfDecode,
}

impl Q8Q8FfnRowTile {
    fn native_half_shader(self) -> &'static [u8] {
        match self {
            Self::Rows1 => include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_q8_native_half_1.spv")),
            Self::Rows4 => include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_q8_native_half_4.spv")),
            Self::Rows8 => include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_q8_native_half_8.spv")),
            Self::Rows16 => include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_q8_native_half_16.spv")),
        }
    }
    fn cooperative_shader(self) -> &'static [u8] {
        match self {
            Self::Rows1 => include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_q8_cooperative_1.spv")),
            Self::Rows4 => include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_q8_cooperative_4.spv")),
            Self::Rows8 => include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_q8_cooperative_8.spv")),
            Self::Rows16 => include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q8_q8_cooperative_16.spv")),
        }
    }
    pub fn size(self) -> usize {
        match self {
            Self::Rows1 => 1,
            Self::Rows4 => 4,
            Self::Rows8 => 8,
            Self::Rows16 => 16,
        }
    }

    fn shader(self) -> &'static [u8] {
        match self {
            Self::Rows1 => Q8_Q8_SHADER_SPV,
            Self::Rows4 => Q8_Q8_ROW_TILE4_SHADER_SPV,
            Self::Rows8 => Q8_Q8_ROW_TILE8_SHADER_SPV,
            Self::Rows16 => Q8_Q8_ROW_TILE16_SHADER_SPV,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q8Q8FfnExecutionReceipt {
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
pub enum Q8Q8FfnVulkanError {
    EmptyShape,
    DimensionNotBlockAligned {
        name: &'static str,
        value: usize,
    },
    DimensionTooLarge {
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
    SourcesNotLoaded,
    LengthOverflow,
    MemoryBoundTooSmall {
        required: u64,
        admitted: u64,
    },
    Quantization(String),
    Vulkan(String),
}

impl fmt::Display for Q8Q8FfnVulkanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for Q8Q8FfnVulkanError {}

fn vulkan_error(error: impl fmt::Display) -> Q8Q8FfnVulkanError {
    Q8Q8FfnVulkanError::Vulkan(error.to_string())
}

fn checked_product(left: usize, right: usize) -> Result<usize, Q8Q8FfnVulkanError> {
    left.checked_mul(right)
        .ok_or(Q8Q8FfnVulkanError::LengthOverflow)
}

fn checked_bytes(elements: usize, element_bytes: usize) -> Result<usize, Q8Q8FfnVulkanError> {
    checked_product(elements, element_bytes)
}

pub fn q8_projection_payload_bytes(
    input_dim: usize,
    output_dim: usize,
) -> Result<usize, Q8Q8FfnVulkanError> {
    if input_dim == 0 || output_dim == 0 {
        return Err(Q8Q8FfnVulkanError::EmptyShape);
    }
    if input_dim % BLOCK_VALUES != 0 {
        return Err(Q8Q8FfnVulkanError::DimensionNotBlockAligned {
            name: "input_dim",
            value: input_dim,
        });
    }
    checked_product(
        checked_product(input_dim / BLOCK_VALUES, Q8_0_BLOCK_BYTES)?,
        output_dim,
    )
}

pub fn q8_q8_ffn_required_bytes(
    hidden_dim: usize,
    ffn_dim: usize,
    rows: usize,
) -> Result<u64, Q8Q8FfnVulkanError> {
    if hidden_dim == 0 || ffn_dim == 0 || rows == 0 {
        return Err(Q8Q8FfnVulkanError::EmptyShape);
    }
    for (name, value) in [("hidden_dim", hidden_dim), ("ffn_dim", ffn_dim)] {
        if value % BLOCK_VALUES != 0 {
            return Err(Q8Q8FfnVulkanError::DimensionNotBlockAligned { name, value });
        }
        if u32::try_from(value).is_err() {
            return Err(Q8Q8FfnVulkanError::DimensionTooLarge { name, value });
        }
    }
    if u32::try_from(rows).is_err() {
        return Err(Q8Q8FfnVulkanError::DimensionTooLarge {
            name: "rows",
            value: rows,
        });
    }

    let gate_payload = q8_projection_payload_bytes(hidden_dim, ffn_dim)?;
    let down_payload = q8_projection_payload_bytes(ffn_dim, hidden_dim)?;
    let input_elements = checked_product(rows, hidden_dim)?;
    let activated_elements = checked_product(rows, ffn_dim)?;
    let gate_up_elements = checked_product(activated_elements, 2)?;
    let input_scale_elements = input_elements / BLOCK_VALUES;
    let activated_scale_elements = activated_elements / BLOCK_VALUES;
    let required = gate_payload
        .checked_mul(2)
        .and_then(|value| value.checked_add(down_payload))
        .and_then(|value| value.checked_add(input_elements))
        .and_then(|value| value.checked_add(input_scale_elements.checked_mul(4)?))
        .and_then(|value| value.checked_add(gate_up_elements.checked_mul(4)?))
        .and_then(|value| value.checked_add(activated_elements.checked_mul(4)?))
        .and_then(|value| value.checked_add(activated_elements))
        .and_then(|value| value.checked_add(activated_scale_elements.checked_mul(4)?))
        .and_then(|value| value.checked_add(input_elements.checked_mul(4)?))
        .and_then(|value| value.checked_add(16 * 4 + 4))
        .ok_or(Q8Q8FfnVulkanError::LengthOverflow)?;
    u64::try_from(required).map_err(|_| Q8Q8FfnVulkanError::LengthOverflow)
}

pub struct Q8Q8FfnSession {
    gpu: Option<Gpu>,
    q8_input: Option<Buffer>,
    input_scales: Option<Buffer>,
    gate_up_payload: Option<Buffer>,
    gate_up_output: Option<Buffer>,
    gate_up_params: Option<Buffer>,
    activated: Option<Buffer>,
    activation_params: Option<Buffer>,
    activated_q8: Option<Buffer>,
    activated_scales: Option<Buffer>,
    quantize_params: Option<Buffer>,
    down_payload: Option<Buffer>,
    output: Option<Buffer>,
    down_params: Option<Buffer>,
    reserved: Option<Buffer>,
    projection_pipeline: Option<Pipeline>,
    activation_pipeline: Option<Pipeline>,
    quantize_pipeline: Option<Pipeline>,
    down_pipeline: Option<Pipeline>,
    program: Option<Program>,
    hidden_dim: usize,
    rows: usize,
    projection_payload_bytes: usize,
    down_payload_bytes: usize,
    sources_loaded: bool,
    create_receipt: Q8Q8FfnCreateReceipt,
}

impl Q8Q8FfnSession {
    pub fn new(
        hidden_dim: usize,
        ffn_dim: usize,
        rows: usize,
        admitted_owned_memory_bytes: u64,
    ) -> Result<Self, Q8Q8FfnVulkanError> {
        Self::new_with_row_tile(
            hidden_dim,
            ffn_dim,
            rows,
            admitted_owned_memory_bytes,
            Q8Q8FfnRowTile::Rows1,
        )
    }

    pub fn new_with_row_tile(
        hidden_dim: usize,
        ffn_dim: usize,
        rows: usize,
        admitted_owned_memory_bytes: u64,
        projection_row_tile: Q8Q8FfnRowTile,
    ) -> Result<Self, Q8Q8FfnVulkanError> {
        Self::new_with_projection_variant(hidden_dim, ffn_dim, rows, admitted_owned_memory_bytes,
            projection_row_tile, Q8Q8FfnProjectionVariant::PackedOutputRows)
    }

    pub fn new_with_projection_variant(
        hidden_dim: usize, ffn_dim: usize, rows: usize, admitted_owned_memory_bytes: u64,
        projection_row_tile: Q8Q8FfnRowTile, variant: Q8Q8FfnProjectionVariant,
    ) -> Result<Self, Q8Q8FfnVulkanError> {
        let cooperative_output_rows = variant == Q8Q8FfnProjectionVariant::CooperativeOutputRows;
        let native_half_decode = variant == Q8Q8FfnProjectionVariant::NativeHalfDecode;
        let required_logical_bytes = q8_q8_ffn_required_bytes(hidden_dim, ffn_dim, rows)?;
        if admitted_owned_memory_bytes < required_logical_bytes {
            return Err(Q8Q8FfnVulkanError::MemoryBoundTooSmall {
                required: required_logical_bytes,
                admitted: admitted_owned_memory_bytes,
            });
        }

        let projection_payload_bytes = q8_projection_payload_bytes(hidden_dim, ffn_dim)?;
        let down_payload_bytes = q8_projection_payload_bytes(ffn_dim, hidden_dim)?;
        let input_elements = checked_product(rows, hidden_dim)?;
        let activated_elements = checked_product(rows, ffn_dim)?;
        let gate_up_elements = checked_product(activated_elements, 2)?;

        let mut gpu = unsafe { Gpu::new_with_owned_memory_bound(admitted_owned_memory_bytes) }
            .map_err(vulkan_error)?;
        let resource_started = Instant::now();
        let q8_input = unsafe { gpu.streaming_buffer(input_elements) }.map_err(vulkan_error)?;
        let input_scales =
            unsafe { gpu.streaming_buffer(checked_bytes(input_elements / BLOCK_VALUES, 4)?) }
                .map_err(vulkan_error)?;
        let gate_up_payload =
            unsafe { gpu.streaming_buffer(projection_payload_bytes * 2) }.map_err(vulkan_error)?;
        let gate_up_output = unsafe { gpu.streaming_buffer(checked_bytes(gate_up_elements, 4)?) }
            .map_err(vulkan_error)?;
        let gate_up_params =
            unsafe { gpu.params(hidden_dim, ffn_dim * 2, rows as u32) }.map_err(vulkan_error)?;
        let activated = unsafe { gpu.streaming_buffer(checked_bytes(activated_elements, 4)?) }
            .map_err(vulkan_error)?;
        let activation_params = unsafe { gpu.params(ffn_dim, rows, 0) }.map_err(vulkan_error)?;
        let activated_q8 =
            unsafe { gpu.streaming_buffer(activated_elements) }.map_err(vulkan_error)?;
        let activated_scales =
            unsafe { gpu.streaming_buffer(checked_bytes(activated_elements / BLOCK_VALUES, 4)?) }
                .map_err(vulkan_error)?;
        let quantize_params = unsafe { gpu.params(ffn_dim, rows, 0) }.map_err(vulkan_error)?;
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
        let projection_shader = if native_half_decode { projection_row_tile.native_half_shader() }
            else if cooperative_output_rows { projection_row_tile.cooperative_shader() }
            else { projection_row_tile.shader() };
        let projection_pipeline =
            unsafe { gpu.pipeline(projection_shader, entry) }.map_err(vulkan_error)?;
        let activation_pipeline =
            unsafe { gpu.pipeline(SWIGLU_SHADER_SPV, entry) }.map_err(vulkan_error)?;
        let quantize_pipeline =
            unsafe { gpu.pipeline(Q8_QUANTIZE_SHADER_SPV, entry) }.map_err(vulkan_error)?;
        let down_pipeline =
            unsafe { gpu.pipeline(projection_shader, entry) }.map_err(vulkan_error)?;
        let pipeline_create_ms = pipeline_started.elapsed().as_secs_f64() * 1000.0;

        let program_started = Instant::now();
        let row_tiles = rows.div_ceil(projection_row_tile.size());
        let dispatch_groups = |outputs: usize| {
            if cooperative_output_rows { outputs.min(gpu.maximum_dispatch_groups_x()) }
            else { outputs.div_ceil(WORKGROUP_SIZE) }
        };
        let gate_up_workgroups = dispatch_groups(checked_product(row_tiles, ffn_dim * 2)?);
        let activation_workgroups = activated_elements.div_ceil(WORKGROUP_SIZE);
        let quantize_workgroups = (activated_elements / BLOCK_VALUES).div_ceil(WORKGROUP_SIZE);
        let down_workgroups = dispatch_groups(checked_product(row_tiles, hidden_dim)?);
        let program = unsafe {
            gpu.program(&[
                (
                    &projection_pipeline,
                    [
                        &q8_input,
                        &gate_up_payload,
                        &gate_up_output,
                        &gate_up_params,
                        &input_scales,
                    ],
                    gate_up_workgroups - 1,
                ),
                (
                    &activation_pipeline,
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
                    &quantize_pipeline,
                    [
                        &activated,
                        &reserved,
                        &activated_q8,
                        &quantize_params,
                        &activated_scales,
                    ],
                    quantize_workgroups - 1,
                ),
                (
                    &down_pipeline,
                    [
                        &activated_q8,
                        &down_payload,
                        &output,
                        &down_params,
                        &activated_scales,
                    ],
                    down_workgroups - 1,
                ),
            ])
        }
        .map_err(vulkan_error)?;
        let program_record_ms = program_started.elapsed().as_secs_f64() * 1000.0;
        let peak_owned_vulkan_bytes = gpu.peak;

        Ok(Self {
            gpu: Some(gpu),
            q8_input: Some(q8_input),
            input_scales: Some(input_scales),
            gate_up_payload: Some(gate_up_payload),
            gate_up_output: Some(gate_up_output),
            gate_up_params: Some(gate_up_params),
            activated: Some(activated),
            activation_params: Some(activation_params),
            activated_q8: Some(activated_q8),
            activated_scales: Some(activated_scales),
            quantize_params: Some(quantize_params),
            down_payload: Some(down_payload),
            output: Some(output),
            down_params: Some(down_params),
            reserved: Some(reserved),
            projection_pipeline: Some(projection_pipeline),
            activation_pipeline: Some(activation_pipeline),
            quantize_pipeline: Some(quantize_pipeline),
            down_pipeline: Some(down_pipeline),
            program: Some(program),
            hidden_dim,
            rows,
            projection_payload_bytes,
            down_payload_bytes,
            sources_loaded: false,
            create_receipt: Q8Q8FfnCreateReceipt {
                cooperative_output_rows,
                native_half_decode,
                projection_row_tile: projection_row_tile.size(),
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

    pub fn create_receipt(&self) -> &Q8Q8FfnCreateReceipt {
        &self.create_receipt
    }

    pub fn execute(
        &mut self,
        gate_payload: &[u8],
        up_payload: &[u8],
        down_payload: &[u8],
        input: &[f32],
    ) -> Result<(Vec<f32>, Q8Q8FfnExecutionReceipt), Q8Q8FfnVulkanError> {
        self.execute_inner(Some((gate_payload, up_payload, down_payload)), input)
    }

    pub fn execute_reusing_loaded_sources(
        &mut self,
        input: &[f32],
    ) -> Result<(Vec<f32>, Q8Q8FfnExecutionReceipt), Q8Q8FfnVulkanError> {
        if !self.sources_loaded {
            return Err(Q8Q8FfnVulkanError::SourcesNotLoaded);
        }
        self.execute_inner(None, input)
    }

    fn execute_inner(
        &mut self,
        sources: Option<(&[u8], &[u8], &[u8])>,
        input: &[f32],
    ) -> Result<(Vec<f32>, Q8Q8FfnExecutionReceipt), Q8Q8FfnVulkanError> {
        if let Some((gate_payload, up_payload, down_payload)) = sources {
            for (name, payload, expected) in [
                ("gate", gate_payload, self.projection_payload_bytes),
                ("up", up_payload, self.projection_payload_bytes),
                ("down", down_payload, self.down_payload_bytes),
            ] {
                if payload.len() != expected {
                    return Err(Q8Q8FfnVulkanError::PayloadLengthMismatch {
                        name,
                        actual: payload.len(),
                        expected,
                    });
                }
            }
        }
        let expected_input = checked_product(self.rows, self.hidden_dim)?;
        if input.len() != expected_input {
            return Err(Q8Q8FfnVulkanError::InputLengthMismatch {
                actual: input.len(),
                expected: expected_input,
            });
        }

        let total_started = Instant::now();
        let gpu = self.gpu.as_ref().expect("live session");
        let gate_up_buffer = self.gate_up_payload.as_ref().expect("live gate/up source");
        let down_buffer = self.down_payload.as_ref().expect("live down source");
        let source_started = Instant::now();
        if let Some((gate_payload, up_payload, down_payload)) = sources {
            unsafe {
                gpu.write_bytes(gate_up_buffer, gate_payload);
                gpu.write_bytes_at(gate_up_buffer, self.projection_payload_bytes, up_payload);
                gpu.write_bytes(down_buffer, down_payload);
                gpu.flush(gate_up_buffer).map_err(vulkan_error)?;
                gpu.flush(down_buffer).map_err(vulkan_error)?;
            }
            self.sources_loaded = true;
        }
        let source_upload_ms = source_started.elapsed().as_secs_f64() * 1000.0;

        let quantize_started = Instant::now();
        let prepared = quantize_activations_q8(input, self.rows, self.hidden_dim)
            .map_err(|error| Q8Q8FfnVulkanError::Quantization(error.to_string()))?;
        let host_quantize_ms = quantize_started.elapsed().as_secs_f64() * 1000.0;

        let q8_input = self.q8_input.as_ref().expect("live q8 input");
        let input_scales = self.input_scales.as_ref().expect("live input scales");
        let output = self.output.as_ref().expect("live output");
        let input_started = Instant::now();
        unsafe {
            let packed = std::slice::from_raw_parts(
                prepared.values().as_ptr().cast::<u8>(),
                prepared.values().len(),
            );
            gpu.write_bytes(q8_input, packed);
            gpu.reset(input_scales, prepared.scales());
            gpu.flush(q8_input).map_err(vulkan_error)?;
            gpu.flush(input_scales).map_err(vulkan_error)?;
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
            Q8Q8FfnExecutionReceipt {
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

    pub fn finish(mut self) -> Result<(), Q8Q8FfnVulkanError> {
        self.cleanup()
    }

    fn cleanup(&mut self) -> Result<(), Q8Q8FfnVulkanError> {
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
                self.projection_pipeline.take(),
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
                self.gate_up_params.take(),
                self.gate_up_output.take(),
                self.gate_up_payload.take(),
                self.input_scales.take(),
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

impl Drop for Q8Q8FfnSession {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experimental_projection_variants_do_not_replace_default_shaders() {
        assert_eq!(Q8Q8FfnProjectionVariant::default(), Q8Q8FfnProjectionVariant::PackedOutputRows);
        for tile in [Q8Q8FfnRowTile::Rows1, Q8Q8FfnRowTile::Rows4,
            Q8Q8FfnRowTile::Rows8, Q8Q8FfnRowTile::Rows16] {
            for shader in [tile.shader(), tile.cooperative_shader(), tile.native_half_shader()] {
                assert!(shader.len() >= 20);
                assert_eq!(&shader[..4], &0x07230203u32.to_le_bytes());
                assert_eq!(shader.len() % 4, 0);
            }
            assert_ne!(tile.shader(), tile.cooperative_shader());
            assert_ne!(tile.shader(), tile.native_half_shader());
        }
    }

    #[test]
    fn q8_payload_contract_matches_block_layout() {
        assert_eq!(q8_projection_payload_bytes(32, 3).unwrap(), 3 * 34);
        assert!(matches!(
            q8_projection_payload_bytes(31, 3),
            Err(Q8Q8FfnVulkanError::DimensionNotBlockAligned { .. })
        ));
    }

    #[test]
    fn memory_contract_keeps_source_size_constant_across_rows() {
        let single = q8_q8_ffn_required_bytes(32, 64, 1).unwrap();
        let triple = q8_q8_ffn_required_bytes(32, 64, 3).unwrap();
        let per_row = 32
            + (32 / BLOCK_VALUES) * 4
            + (2 * 64 * 4)
            + (64 * 4)
            + 64
            + (64 / BLOCK_VALUES) * 4
            + (32 * 4);
        assert_eq!(triple, single + (2 * per_row) as u64);
    }
}
