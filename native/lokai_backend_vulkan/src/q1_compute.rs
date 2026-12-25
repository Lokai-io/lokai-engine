//! Persistent owned-buffer Vulkan execution for one PB1 packed Q1 projection.

use crate::pixel_compute::{Buffer, Gpu, Pipeline, Program};
use std::ffi::CStr;
use std::fmt;
use std::time::Instant;

const Q1_BLOCK_VALUES: usize = 128;
const Q1_BLOCK_BYTES: usize = 18;
const WORKGROUP_SIZE: usize = 64;
const Q1_SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vulkan_q1_rowdot.comp.spv"));

#[derive(Clone, Debug, PartialEq)]
pub struct Q1ProjectionCreateReceipt {
    pub payload_upload_ms: f64,
    pub resource_create_ms: f64,
    pub pipeline_create_ms: f64,
    pub program_record_ms: f64,
    pub required_logical_bytes: u64,
    pub peak_owned_vulkan_bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Q1ProjectionExecutionReceipt {
    pub input_write_ms: f64,
    pub queue_submit_ms: f64,
    pub completion_wait_ms: f64,
    pub output_read_ms: f64,
    pub total_execution_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Q1VulkanError {
    EmptyShape,
    MultipleRowsUnsupported(usize),
    InputDimensionNotBlockAligned(usize),
    InputLengthMismatch { actual: usize, expected: usize },
    PayloadLengthOverflow,
    PayloadLengthMismatch { actual: usize, expected: usize },
    MemoryBoundTooSmall { required: u64, admitted: u64 },
    Vulkan(String),
}

impl fmt::Display for Q1VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Q1VulkanError {}

fn vulkan_error(error: impl fmt::Display) -> Q1VulkanError {
    Q1VulkanError::Vulkan(error.to_string())
}

pub fn q1_projection_payload_bytes(
    input_dim: usize,
    output_dim: usize,
) -> Result<usize, Q1VulkanError> {
    if input_dim == 0 || output_dim == 0 {
        return Err(Q1VulkanError::EmptyShape);
    }
    if input_dim % Q1_BLOCK_VALUES != 0 {
        return Err(Q1VulkanError::InputDimensionNotBlockAligned(input_dim));
    }
    input_dim
        .checked_div(Q1_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q1_BLOCK_BYTES))
        .and_then(|row_bytes| row_bytes.checked_mul(output_dim))
        .ok_or(Q1VulkanError::PayloadLengthOverflow)
}

pub fn validate_q1_projection_shape(
    payload: &[u8],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<u64, Q1VulkanError> {
    if rows != 1 {
        return Err(Q1VulkanError::MultipleRowsUnsupported(rows));
    }
    let expected_payload = q1_projection_payload_bytes(input_dim, output_dim)?;
    if payload.len() != expected_payload {
        return Err(Q1VulkanError::PayloadLengthMismatch {
            actual: payload.len(),
            expected: expected_payload,
        });
    }
    let required = payload
        .len()
        .checked_add(
            input_dim
                .checked_mul(4)
                .ok_or(Q1VulkanError::PayloadLengthOverflow)?,
        )
        .and_then(|value| value.checked_add(output_dim.checked_mul(4)?))
        .and_then(|value| value.checked_add(20))
        .ok_or(Q1VulkanError::PayloadLengthOverflow)?;
    u64::try_from(required).map_err(|_| Q1VulkanError::PayloadLengthOverflow)
}

pub struct Q1ProjectionSession {
    gpu: Option<Gpu>,
    input: Option<Buffer>,
    payload: Option<Buffer>,
    output: Option<Buffer>,
    params: Option<Buffer>,
    reserved: Option<Buffer>,
    pipeline: Option<Pipeline>,
    program: Option<Program>,
    input_dim: usize,
    output_dim: usize,
    create_receipt: Q1ProjectionCreateReceipt,
}

impl Q1ProjectionSession {
    pub fn new(
        payload: &[u8],
        input_dim: usize,
        output_dim: usize,
        admitted_owned_memory_bytes: u64,
    ) -> Result<Self, Q1VulkanError> {
        let required_logical_bytes =
            validate_q1_projection_shape(payload, 1, input_dim, output_dim)?;
        if admitted_owned_memory_bytes < required_logical_bytes {
            return Err(Q1VulkanError::MemoryBoundTooSmall {
                required: required_logical_bytes,
                admitted: admitted_owned_memory_bytes,
            });
        }

        let started = Instant::now();
        let mut gpu = unsafe { Gpu::new_with_owned_memory_bound(admitted_owned_memory_bytes) }
            .map_err(vulkan_error)?;
        let resource_started = Instant::now();
        let input = unsafe { gpu.floats(&vec![0.0; input_dim]) }.map_err(vulkan_error)?;
        let output = unsafe { gpu.floats(&vec![0.0; output_dim]) }.map_err(vulkan_error)?;
        let params = unsafe { gpu.params(input_dim, output_dim, 1) }.map_err(vulkan_error)?;
        let reserved = unsafe { gpu.buffer(&[0, 0, 0, 0]) }.map_err(vulkan_error)?;
        let resource_create_ms = resource_started.elapsed().as_secs_f64() * 1000.0;

        let upload_started = Instant::now();
        let payload = unsafe { gpu.cached_upload_buffer(payload) }.map_err(vulkan_error)?;
        let payload_upload_ms = upload_started.elapsed().as_secs_f64() * 1000.0;

        let pipeline_started = Instant::now();
        let entry = CStr::from_bytes_with_nul(b"main\0").expect("static entry point");
        let pipeline = unsafe { gpu.pipeline(Q1_SHADER_SPV, entry) }.map_err(vulkan_error)?;
        let pipeline_create_ms = pipeline_started.elapsed().as_secs_f64() * 1000.0;

        let program_started = Instant::now();
        let workgroups = output_dim.div_ceil(WORKGROUP_SIZE);
        let program = unsafe {
            gpu.program(&[(
                &pipeline,
                [&input, &payload, &output, &params, &reserved],
                workgroups - 1,
            )])
        }
        .map_err(vulkan_error)?;
        let program_record_ms = program_started.elapsed().as_secs_f64() * 1000.0;
        let peak_owned_vulkan_bytes = gpu.peak;
        let _total_create_ms = started.elapsed().as_secs_f64() * 1000.0;

        Ok(Self {
            gpu: Some(gpu),
            input: Some(input),
            payload: Some(payload),
            output: Some(output),
            params: Some(params),
            reserved: Some(reserved),
            pipeline: Some(pipeline),
            program: Some(program),
            input_dim,
            output_dim,
            create_receipt: Q1ProjectionCreateReceipt {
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

    pub fn create_receipt(&self) -> &Q1ProjectionCreateReceipt {
        &self.create_receipt
    }

    pub fn execute(
        &mut self,
        input_values: &[f32],
    ) -> Result<(Vec<f32>, Q1ProjectionExecutionReceipt), Q1VulkanError> {
        if input_values.len() != self.input_dim {
            return Err(Q1VulkanError::InputLengthMismatch {
                actual: input_values.len(),
                expected: self.input_dim,
            });
        }
        let total_started = Instant::now();
        let gpu = self.gpu.as_ref().expect("live session");
        let input = self.input.as_ref().expect("live input");
        let output = self.output.as_ref().expect("live output");
        let program = self.program.as_ref().expect("live program");

        let write_started = Instant::now();
        unsafe {
            gpu.reset(input, input_values);
            gpu.flush(input).map_err(vulkan_error)?;
            gpu.clear(output).map_err(vulkan_error)?;
        }
        let input_write_ms = write_started.elapsed().as_secs_f64() * 1000.0;
        let queue_submit_ms = unsafe { gpu.submit_async(program) }.map_err(vulkan_error)?;
        let completion_wait_ms = unsafe { gpu.wait(program) }.map_err(vulkan_error)?;

        let read_started = Instant::now();
        unsafe { gpu.invalidate(output) }.map_err(vulkan_error)?;
        let values = unsafe { gpu.read_f32_range(output, 0, self.output_dim) };
        let output_read_ms = read_started.elapsed().as_secs_f64() * 1000.0;
        let total_execution_ms = total_started.elapsed().as_secs_f64() * 1000.0;
        Ok((
            values,
            Q1ProjectionExecutionReceipt {
                input_write_ms,
                queue_submit_ms,
                completion_wait_ms,
                output_read_ms,
                total_execution_ms,
            },
        ))
    }

    pub fn finish(mut self) -> Result<(), Q1VulkanError> {
        self.cleanup()
    }

    fn cleanup(&mut self) -> Result<(), Q1VulkanError> {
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
                self.reserved.take(),
                self.params.take(),
                self.output.take(),
                self.payload.take(),
                self.input.take(),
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

impl Drop for Q1ProjectionSession {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_q1_shape_has_expected_payload_and_working_bytes() {
        let payload = vec![0u8; 2 * 18];
        assert_eq!(q1_projection_payload_bytes(256, 1).unwrap(), 36);
        assert_eq!(
            validate_q1_projection_shape(&payload, 1, 256, 1).unwrap(),
            36 + 1024 + 4 + 20
        );
    }

    #[test]
    fn rejects_non_pb1_and_malformed_payloads() {
        assert_eq!(
            validate_q1_projection_shape(&[0u8; 18], 2, 128, 1),
            Err(Q1VulkanError::MultipleRowsUnsupported(2))
        );
        assert_eq!(
            validate_q1_projection_shape(&[0u8; 17], 1, 128, 1),
            Err(Q1VulkanError::PayloadLengthMismatch {
                actual: 17,
                expected: 18
            })
        );
    }
}
