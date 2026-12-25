//! Persistent packed-Q1 by Q8-activation Vulkan projection for PB1 execution.

use crate::pixel_compute::{Buffer, Gpu, Pipeline, Program};
use crate::q1_compute::q1_projection_payload_bytes;
use std::ffi::CStr;
use std::fmt;
use std::time::Instant;

const Q1_BLOCK_VALUES: usize = 128;
const Q8_BLOCK_VALUES: usize = 32;
const WORKGROUP_SIZE: usize = 64;
const Q1_Q8_SHADER_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q1_q8_rowdot.comp.spv"));
const Q1_Q8_COOPERATIVE_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_cooperative.comp.spv"
));
pub const Q1_Q8_PACKED_WORD_SHADER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/vulkan_q1_q8_rowdot_packed_words.comp.spv"
));

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q1Q8ProjectionVariant {
    #[default]
    OutputRow,
    CooperativeBlock,
    PackedWord,
}

impl Q1Q8ProjectionVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OutputRow => "output_row",
            Self::CooperativeBlock => "cooperative_block",
            Self::PackedWord => "packed_word",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q1Q8ProjectionCreateReceipt {
    pub execution_variant: String,
    pub payload_upload_ms: f64,
    pub resource_create_ms: f64,
    pub pipeline_create_ms: f64,
    pub program_record_ms: f64,
    pub required_logical_bytes: u64,
    pub peak_owned_vulkan_bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q1Q8ProjectionExecutionReceipt {
    pub host_quantize_ms: f64,
    pub input_write_ms: f64,
    pub queue_submit_ms: f64,
    pub completion_wait_ms: f64,
    pub output_read_ms: f64,
    pub total_execution_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Q1Q8VulkanError {
    EmptyShape,
    InputDimensionNotAligned(usize),
    InputLengthMismatch { actual: usize, expected: usize },
    NonFiniteInput(usize),
    PayloadLengthMismatch { actual: usize, expected: usize },
    LengthOverflow,
    MemoryBoundTooSmall { required: u64, admitted: u64 },
    BatchRowsRequirePackedWord { rows: usize },
    CooperativeBlockCountExceedsWorkgroup { blocks: usize, maximum: usize },
    Vulkan(String),
}

impl fmt::Display for Q1Q8VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Q1Q8VulkanError {}

fn vulkan_error(error: impl fmt::Display) -> Q1Q8VulkanError {
    Q1Q8VulkanError::Vulkan(error.to_string())
}

pub fn quantize_q8_1(input: &[f32]) -> Result<(Vec<u8>, Vec<f32>), Q1Q8VulkanError> {
    if input.is_empty() || input.len() % Q8_BLOCK_VALUES != 0 {
        return Err(Q1Q8VulkanError::InputDimensionNotAligned(input.len()));
    }
    let mut packed = Vec::with_capacity(input.len());
    let mut scales = Vec::with_capacity(input.len() / Q8_BLOCK_VALUES);
    for (block_index, block) in input.chunks_exact(Q8_BLOCK_VALUES).enumerate() {
        let mut maximum = 0.0f32;
        for (offset, value) in block.iter().copied().enumerate() {
            if !value.is_finite() {
                return Err(Q1Q8VulkanError::NonFiniteInput(
                    block_index * Q8_BLOCK_VALUES + offset,
                ));
            }
            maximum = maximum.max(value.abs());
        }
        let scale = maximum / 127.0;
        scales.push(scale);
        for value in block.iter().copied() {
            let quantized = if scale > 0.0 {
                (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            packed.push(quantized as u8);
        }
    }
    Ok((packed, scales))
}

pub fn dequantize_q8_1(packed: &[u8], scales: &[f32]) -> Result<Vec<f32>, Q1Q8VulkanError> {
    if packed.is_empty()
        || packed.len() % Q8_BLOCK_VALUES != 0
        || scales.len() != packed.len() / Q8_BLOCK_VALUES
    {
        return Err(Q1Q8VulkanError::InputDimensionNotAligned(packed.len()));
    }
    Ok(packed
        .chunks_exact(Q8_BLOCK_VALUES)
        .zip(scales.iter().copied())
        .flat_map(|(block, scale)| {
            block
                .iter()
                .copied()
                .map(move |value| f32::from(value as i8) * scale)
        })
        .collect())
}

pub fn q1_q8_required_bytes(
    payload: &[u8],
    input_dim: usize,
    output_dim: usize,
) -> Result<u64, Q1Q8VulkanError> {
    q1_q8_required_bytes_for_rows(payload, input_dim, output_dim, 1)
}

pub fn q1_q8_required_bytes_for_rows(
    payload: &[u8],
    input_dim: usize,
    output_dim: usize,
    rows: usize,
) -> Result<u64, Q1Q8VulkanError> {
    if input_dim == 0 || output_dim == 0 || rows == 0 {
        return Err(Q1Q8VulkanError::EmptyShape);
    }
    if input_dim % Q1_BLOCK_VALUES != 0 || input_dim % Q8_BLOCK_VALUES != 0 {
        return Err(Q1Q8VulkanError::InputDimensionNotAligned(input_dim));
    }
    let expected = q1_projection_payload_bytes(input_dim, output_dim)
        .map_err(|_| Q1Q8VulkanError::LengthOverflow)?;
    if payload.len() != expected {
        return Err(Q1Q8VulkanError::PayloadLengthMismatch {
            actual: payload.len(),
            expected,
        });
    }
    let input_bytes = input_dim
        .checked_mul(rows)
        .ok_or(Q1Q8VulkanError::LengthOverflow)?;
    let scales_bytes = input_dim
        .checked_div(Q8_BLOCK_VALUES)
        .and_then(|count| count.checked_mul(rows))
        .and_then(|count| count.checked_mul(4))
        .ok_or(Q1Q8VulkanError::LengthOverflow)?;
    let output_bytes = output_dim
        .checked_mul(rows)
        .and_then(|count| count.checked_mul(4))
        .ok_or(Q1Q8VulkanError::LengthOverflow)?;
    let required = payload
        .len()
        .checked_add(input_bytes)
        .and_then(|value| value.checked_add(scales_bytes))
        .and_then(|value| value.checked_add(output_bytes))
        .and_then(|value| value.checked_add(16))
        .ok_or(Q1Q8VulkanError::LengthOverflow)?;
    u64::try_from(required).map_err(|_| Q1Q8VulkanError::LengthOverflow)
}

pub struct Q1Q8ProjectionSession {
    gpu: Option<Gpu>,
    q8_input: Option<Buffer>,
    payload: Option<Buffer>,
    output: Option<Buffer>,
    params: Option<Buffer>,
    scales: Option<Buffer>,
    pipeline: Option<Pipeline>,
    program: Option<Program>,
    input_dim: usize,
    output_dim: usize,
    rows: usize,
    create_receipt: Q1Q8ProjectionCreateReceipt,
}

impl Q1Q8ProjectionSession {
    pub fn new(
        payload: &[u8],
        input_dim: usize,
        output_dim: usize,
        admitted_owned_memory_bytes: u64,
    ) -> Result<Self, Q1Q8VulkanError> {
        Self::new_with_variant(
            payload,
            input_dim,
            output_dim,
            admitted_owned_memory_bytes,
            Q1Q8ProjectionVariant::OutputRow,
        )
    }

    pub fn new_with_variant(
        payload: &[u8],
        input_dim: usize,
        output_dim: usize,
        admitted_owned_memory_bytes: u64,
        variant: Q1Q8ProjectionVariant,
    ) -> Result<Self, Q1Q8VulkanError> {
        Self::new_batched_with_variant(
            payload,
            input_dim,
            output_dim,
            1,
            admitted_owned_memory_bytes,
            variant,
        )
    }

    pub fn new_batched_with_variant(
        payload: &[u8],
        input_dim: usize,
        output_dim: usize,
        rows: usize,
        admitted_owned_memory_bytes: u64,
        variant: Q1Q8ProjectionVariant,
    ) -> Result<Self, Q1Q8VulkanError> {
        let required_logical_bytes =
            q1_q8_required_bytes_for_rows(payload, input_dim, output_dim, rows)?;
        if rows > 1 && variant != Q1Q8ProjectionVariant::PackedWord {
            return Err(Q1Q8VulkanError::BatchRowsRequirePackedWord { rows });
        }
        let blocks_per_output = input_dim / Q1_BLOCK_VALUES;
        if variant == Q1Q8ProjectionVariant::CooperativeBlock && blocks_per_output > WORKGROUP_SIZE
        {
            return Err(Q1Q8VulkanError::CooperativeBlockCountExceedsWorkgroup {
                blocks: blocks_per_output,
                maximum: WORKGROUP_SIZE,
            });
        }
        if admitted_owned_memory_bytes < required_logical_bytes {
            return Err(Q1Q8VulkanError::MemoryBoundTooSmall {
                required: required_logical_bytes,
                admitted: admitted_owned_memory_bytes,
            });
        }

        let mut gpu = unsafe { Gpu::new_with_owned_memory_bound(admitted_owned_memory_bytes) }
            .map_err(vulkan_error)?;
        let resource_started = Instant::now();
        let input_elements = input_dim
            .checked_mul(rows)
            .ok_or(Q1Q8VulkanError::LengthOverflow)?;
        let output_elements = output_dim
            .checked_mul(rows)
            .ok_or(Q1Q8VulkanError::LengthOverflow)?;
        let scale_elements = input_dim
            .checked_div(Q8_BLOCK_VALUES)
            .and_then(|count| count.checked_mul(rows))
            .ok_or(Q1Q8VulkanError::LengthOverflow)?;
        let q8_input = unsafe { gpu.buffer(&vec![0u8; input_elements]) }.map_err(vulkan_error)?;
        let output = unsafe { gpu.floats(&vec![0.0; output_elements]) }.map_err(vulkan_error)?;
        let row_param = u32::try_from(rows).map_err(|_| Q1Q8VulkanError::LengthOverflow)?;
        let params =
            unsafe { gpu.params(input_dim, output_dim, row_param) }.map_err(vulkan_error)?;
        let scales = unsafe { gpu.floats(&vec![0.0; scale_elements]) }.map_err(vulkan_error)?;
        let resource_create_ms = resource_started.elapsed().as_secs_f64() * 1000.0;

        let upload_started = Instant::now();
        let payload = unsafe { gpu.cached_upload_buffer(payload) }.map_err(vulkan_error)?;
        let payload_upload_ms = upload_started.elapsed().as_secs_f64() * 1000.0;

        let pipeline_started = Instant::now();
        let entry = CStr::from_bytes_with_nul(b"main\0").expect("static entry point");
        let shader = match variant {
            Q1Q8ProjectionVariant::OutputRow => Q1_Q8_SHADER_SPV,
            Q1Q8ProjectionVariant::CooperativeBlock => Q1_Q8_COOPERATIVE_SHADER_SPV,
            Q1Q8ProjectionVariant::PackedWord => Q1_Q8_PACKED_WORD_SHADER_SPV,
        };
        let pipeline = unsafe { gpu.pipeline(shader, entry) }.map_err(vulkan_error)?;
        let pipeline_create_ms = pipeline_started.elapsed().as_secs_f64() * 1000.0;

        let program_started = Instant::now();
        let workgroups = match variant {
            Q1Q8ProjectionVariant::OutputRow => output_elements.div_ceil(WORKGROUP_SIZE),
            Q1Q8ProjectionVariant::CooperativeBlock => output_dim,
            Q1Q8ProjectionVariant::PackedWord => output_elements.div_ceil(WORKGROUP_SIZE),
        };
        let program = unsafe {
            gpu.program(&[(
                &pipeline,
                [&q8_input, &payload, &output, &params, &scales],
                workgroups - 1,
            )])
        }
        .map_err(vulkan_error)?;
        let program_record_ms = program_started.elapsed().as_secs_f64() * 1000.0;
        let peak_owned_vulkan_bytes = gpu.peak;

        Ok(Self {
            gpu: Some(gpu),
            q8_input: Some(q8_input),
            payload: Some(payload),
            output: Some(output),
            params: Some(params),
            scales: Some(scales),
            pipeline: Some(pipeline),
            program: Some(program),
            input_dim,
            output_dim,
            rows,
            create_receipt: Q1Q8ProjectionCreateReceipt {
                execution_variant: variant.as_str().to_string(),
                payload_upload_ms,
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

    pub fn create_receipt(&self) -> &Q1Q8ProjectionCreateReceipt {
        &self.create_receipt
    }

    pub fn execute(
        &mut self,
        input_values: &[f32],
    ) -> Result<(Vec<f32>, Q1Q8ProjectionExecutionReceipt), Q1Q8VulkanError> {
        self.execute_rows(input_values)
    }

    pub fn execute_rows(
        &mut self,
        input_values: &[f32],
    ) -> Result<(Vec<f32>, Q1Q8ProjectionExecutionReceipt), Q1Q8VulkanError> {
        let expected_input = self
            .input_dim
            .checked_mul(self.rows)
            .ok_or(Q1Q8VulkanError::LengthOverflow)?;
        if input_values.len() != expected_input {
            return Err(Q1Q8VulkanError::InputLengthMismatch {
                actual: input_values.len(),
                expected: expected_input,
            });
        }
        let total_started = Instant::now();
        let quantize_started = Instant::now();
        let (packed, scale_values) = quantize_q8_1(input_values)?;
        let host_quantize_ms = quantize_started.elapsed().as_secs_f64() * 1000.0;

        let gpu = self.gpu.as_ref().expect("live session");
        let q8_input = self.q8_input.as_ref().expect("live q8 input");
        let output = self.output.as_ref().expect("live output");
        let scales = self.scales.as_ref().expect("live scales");
        let program = self.program.as_ref().expect("live program");
        let write_started = Instant::now();
        unsafe {
            gpu.write_bytes(q8_input, &packed);
            gpu.reset(scales, &scale_values);
            gpu.flush(q8_input).map_err(vulkan_error)?;
            gpu.flush(scales).map_err(vulkan_error)?;
            gpu.clear(output).map_err(vulkan_error)?;
        }
        let input_write_ms = write_started.elapsed().as_secs_f64() * 1000.0;
        let queue_submit_ms = unsafe { gpu.submit_async(program) }.map_err(vulkan_error)?;
        let completion_wait_ms = unsafe { gpu.wait(program) }.map_err(vulkan_error)?;

        let read_started = Instant::now();
        unsafe { gpu.invalidate(output) }.map_err(vulkan_error)?;
        let output_elements = self
            .output_dim
            .checked_mul(self.rows)
            .ok_or(Q1Q8VulkanError::LengthOverflow)?;
        let values = unsafe { gpu.read_f32_range(output, 0, output_elements) };
        let output_read_ms = read_started.elapsed().as_secs_f64() * 1000.0;
        let total_execution_ms = total_started.elapsed().as_secs_f64() * 1000.0;
        Ok((
            values,
            Q1Q8ProjectionExecutionReceipt {
                host_quantize_ms,
                input_write_ms,
                queue_submit_ms,
                completion_wait_ms,
                output_read_ms,
                total_execution_ms,
            },
        ))
    }

    pub fn finish(mut self) -> Result<(), Q1Q8VulkanError> {
        self.cleanup()
    }

    fn cleanup(&mut self) -> Result<(), Q1Q8VulkanError> {
        let Some(mut gpu) = self.gpu.take() else {
            return Ok(());
        };
        unsafe {
            if let Some(program) = self.program.take() {
                gpu.free_program(program);
            }
            if let Some(pipeline) = self.pipeline.take() {
                gpu.free_pipeline(pipeline);
            }
            for buffer in [
                self.scales.take(),
                self.params.take(),
                self.output.take(),
                self.payload.take(),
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

impl Drop for Q1Q8ProjectionSession {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_quantization_is_bounded_and_reconstructable() {
        let input = (0..64)
            .map(|index| index as f32 / 7.0 - 4.0)
            .collect::<Vec<_>>();
        let (packed, scales) = quantize_q8_1(&input).unwrap();
        let restored = dequantize_q8_1(&packed, &scales).unwrap();
        assert_eq!(packed.len(), input.len());
        assert_eq!(scales.len(), 2);
        assert_eq!(restored.len(), input.len());
        assert!(packed
            .iter()
            .all(|value| (-127..=127).contains(&(*value as i8))));
    }

    #[test]
    fn q1_q8_shape_rejects_unaligned_and_malformed_payloads() {
        assert!(matches!(
            q1_q8_required_bytes(&[0u8; 18], 129, 1),
            Err(Q1Q8VulkanError::InputDimensionNotAligned(129))
        ));
        assert!(matches!(
            q1_q8_required_bytes(&[0u8; 17], 128, 1),
            Err(Q1Q8VulkanError::PayloadLengthMismatch { .. })
        ));
    }

    #[test]
    fn batched_memory_contract_scales_only_activation_and_output_storage() {
        let input_dim = 128;
        let output_dim = 2;
        let payload = vec![0u8; q1_projection_payload_bytes(input_dim, output_dim).unwrap()];
        let single = q1_q8_required_bytes(&payload, input_dim, output_dim).unwrap();
        let batched = q1_q8_required_bytes_for_rows(&payload, input_dim, output_dim, 3).unwrap();
        let per_extra_row = input_dim + (input_dim / Q8_BLOCK_VALUES) * 4 + output_dim * 4;
        assert_eq!(batched, single + (2 * per_extra_row) as u64);
    }

    #[test]
    fn batched_rows_are_scoped_to_the_packed_word_shader() {
        let input_dim = 128;
        let payload = vec![0u8; q1_projection_payload_bytes(input_dim, 1).unwrap()];
        assert!(matches!(
            Q1Q8ProjectionSession::new_batched_with_variant(
                &payload,
                input_dim,
                1,
                2,
                u64::MAX,
                Q1Q8ProjectionVariant::OutputRow,
            ),
            Err(Q1Q8VulkanError::BatchRowsRequirePackedWord { rows: 2 })
        ));
    }

    #[test]
    fn cooperative_variant_rejects_more_than_one_block_per_lane() {
        let input_dim = (WORKGROUP_SIZE + 1) * Q1_BLOCK_VALUES;
        let payload = vec![0u8; q1_projection_payload_bytes(input_dim, 1).unwrap()];
        assert!(matches!(
            Q1Q8ProjectionSession::new_with_variant(
                &payload,
                input_dim,
                1,
                u64::MAX,
                Q1Q8ProjectionVariant::CooperativeBlock,
            ),
            Err(Q1Q8VulkanError::CooperativeBlockCountExceedsWorkgroup {
                blocks: 65,
                maximum: 64,
            })
        ));
    }
}
