//! Exact packed Q2_0 decoding and direct F32 projection primitives.

use std::error::Error;
use std::fmt;

pub const Q2_0_BLOCK_VALUES: usize = 64;
pub const Q2_0_BLOCK_BYTES: usize = 18;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Q2DecodeError {
    EmptyShape,
    Avx2Unavailable,
    InputDimensionNotBlockAligned(usize),
    ArithmeticOverflow(&'static str),
    PayloadLengthMismatch {
        actual: usize,
        expected: usize,
    },
    InputLengthMismatch {
        actual: usize,
        expected: usize,
    },
    OutputLengthMismatch {
        actual: usize,
        expected: usize,
    },
    NonFiniteRouteWeight(usize),
    ExpertCountMismatch {
        gate: usize,
        up: usize,
        down: usize,
        routes: usize,
    },
}

impl fmt::Display for Q2DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyShape => write!(formatter, "Q2_0 shape must be nonzero"),
            Self::Avx2Unavailable => write!(formatter, "Q2_0 AVX2 projection is unavailable"),
            Self::InputDimensionNotBlockAligned(values) => write!(
                formatter,
                "Q2_0 input dimension {values} is not aligned to {Q2_0_BLOCK_VALUES}"
            ),
            Self::ArithmeticOverflow(stage) => write!(formatter, "integer overflow during {stage}"),
            Self::PayloadLengthMismatch { actual, expected } => write!(
                formatter,
                "Q2_0 payload has {actual} bytes; expected {expected}"
            ),
            Self::InputLengthMismatch { actual, expected } => write!(
                formatter,
                "Q2_0 projection input has {actual} values; expected {expected}"
            ),
            Self::OutputLengthMismatch { actual, expected } => write!(
                formatter,
                "Q2_0 projection output has {actual} values; expected {expected}"
            ),
            Self::NonFiniteRouteWeight(index) => {
                write!(formatter, "Q2_0 sparse MoE route weight {index} is non-finite")
            }
            Self::ExpertCountMismatch {
                gate,
                up,
                down,
                routes,
            } => write!(
                formatter,
                "Q2_0 sparse MoE inputs disagree: gate={gate}, up={up}, down={down}, routes={routes}"
            ),
        }
    }
}

impl Error for Q2DecodeError {}

pub fn decode_q2_0(payload: &[u8], value_count: usize) -> Result<Vec<f32>, Q2DecodeError> {
    if value_count == 0 {
        return Err(Q2DecodeError::EmptyShape);
    }
    if value_count % Q2_0_BLOCK_VALUES != 0 {
        return Err(Q2DecodeError::InputDimensionNotBlockAligned(value_count));
    }
    let block_count = value_count / Q2_0_BLOCK_VALUES;
    let expected = block_count
        .checked_mul(Q2_0_BLOCK_BYTES)
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 payload length"))?;
    if payload.len() != expected {
        return Err(Q2DecodeError::PayloadLengthMismatch {
            actual: payload.len(),
            expected,
        });
    }

    let mut output = vec![0.0f32; value_count];
    for (block_index, block) in payload.chunks_exact(Q2_0_BLOCK_BYTES).enumerate() {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let output_base = block_index * Q2_0_BLOCK_VALUES;
        for index in 0..Q2_0_BLOCK_VALUES {
            let packed = block[2 + index / 4];
            let code = (packed >> ((index % 4) * 2)) & 0x03;
            output[output_base + index] = (i32::from(code) - 1) as f32 * scale;
        }
    }
    Ok(output)
}

pub fn project_q2_0(
    payload: &[u8],
    input: &[f32],
    output_dim: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    project_q2_0_batch(payload, input, 1, input.len(), output_dim)
}

pub fn project_q2_0_batch(
    payload: &[u8],
    input: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    let output_len = batch
        .checked_mul(output_dim)
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 output length"))?;
    let mut output = vec![0.0f32; output_len];
    project_q2_0_batch_into(payload, input, &mut output, batch, input_dim, output_dim)?;
    Ok(output)
}

pub fn project_q2_0_batch_into(
    payload: &[u8],
    input: &[f32],
    output: &mut [f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
) -> Result<(), Q2DecodeError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(Q2DecodeError::EmptyShape);
    }
    if input_dim % Q2_0_BLOCK_VALUES != 0 {
        return Err(Q2DecodeError::InputDimensionNotBlockAligned(input_dim));
    }
    let expected_input = batch
        .checked_mul(input_dim)
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 input length"))?;
    if input.len() != expected_input {
        return Err(Q2DecodeError::InputLengthMismatch {
            actual: input.len(),
            expected: expected_input,
        });
    }
    let expected_output = batch
        .checked_mul(output_dim)
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 output length"))?;
    if output.len() != expected_output {
        return Err(Q2DecodeError::OutputLengthMismatch {
            actual: output.len(),
            expected: expected_output,
        });
    }
    let blocks_per_row = input_dim / Q2_0_BLOCK_VALUES;
    let bytes_per_row = blocks_per_row
        .checked_mul(Q2_0_BLOCK_BYTES)
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 row byte length"))?;
    let expected_payload = output_dim
        .checked_mul(bytes_per_row)
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 matrix byte length"))?;
    if payload.len() != expected_payload {
        return Err(Q2DecodeError::PayloadLengthMismatch {
            actual: payload.len(),
            expected: expected_payload,
        });
    }

    for batch_index in 0..batch {
        let input_row = &input[batch_index * input_dim..(batch_index + 1) * input_dim];
        let output_row = &mut output[batch_index * output_dim..(batch_index + 1) * output_dim];
        for (row_index, result) in output_row.iter_mut().enumerate() {
            let weight_row = &payload[row_index * bytes_per_row..(row_index + 1) * bytes_per_row];
            let mut sum = 0.0f32;
            for (block_index, block) in weight_row.chunks_exact(Q2_0_BLOCK_BYTES).enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let input_base = block_index * Q2_0_BLOCK_VALUES;
                for index in 0..Q2_0_BLOCK_VALUES {
                    let packed = block[2 + index / 4];
                    let code = (packed >> ((index % 4) * 2)) & 0x03;
                    let weight = (i32::from(code) - 1) as f32 * scale;
                    sum += weight * input_row[input_base + index];
                }
            }
            *result = sum;
        }
    }
    Ok(())
}

/// PB1 Q2 projection using independent output-row parallelism and AVX2.
///
/// The vector reduction order differs from the scalar reference. Callers must
/// qualify model-level numerical behavior before admitting this path.
#[cfg(target_arch = "x86_64")]
pub fn project_q2_0_pb1_avx2(
    payload: &[u8],
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    use rayon::prelude::*;

    validate_pb1_projection(payload, input, input_dim, output_dim)?;
    if !std::is_x86_feature_detected!("avx2") {
        return Err(Q2DecodeError::Avx2Unavailable);
    }
    let row_bytes = input_dim / Q2_0_BLOCK_VALUES * Q2_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; output_dim];
    output.par_iter_mut().enumerate().for_each(|(row, target)| {
        let start = row * row_bytes;
        let end = start + row_bytes;
        *target = unsafe { q2_row_dot_f32_avx2(&payload[start..end], input) };
    });
    Ok(output)
}

/// Fused PB1 Q2 gate/up projection followed by SwiGLU using AVX2.
///
/// Gate and up share activation loads and one Rayon traversal. This is the CPU
/// primitive used by the Qwen4Exp expert-miss tier.
#[cfg(target_arch = "x86_64")]
pub fn project_q2_0_swiglu_pb1_avx2(
    gate_payload: &[u8],
    up_payload: &[u8],
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    use rayon::prelude::*;

    validate_pb1_projection(gate_payload, input, input_dim, output_dim)?;
    validate_pb1_projection(up_payload, input, input_dim, output_dim)?;
    if !std::is_x86_feature_detected!("avx2") {
        return Err(Q2DecodeError::Avx2Unavailable);
    }
    let row_bytes = input_dim / Q2_0_BLOCK_VALUES * Q2_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; output_dim];
    output.par_iter_mut().enumerate().for_each(|(row, target)| {
        let start = row * row_bytes;
        let end = start + row_bytes;
        let (gate, up) = unsafe {
            q2_pair_row_dot_f32_avx2(&gate_payload[start..end], &up_payload[start..end], input)
        };
        *target = gate / (1.0 + (-gate).exp()) * up;
    });
    Ok(output)
}

/// Batched PB1 Q2 sparse-MoE CPU tail using two Rayon traversals.
///
/// Gate/up work for every missed expert is submitted as one row-parallel phase.
/// Down projection and route reduction share a second phase, avoiding two pool
/// submissions and an intermediate output allocation for every missed expert.
#[cfg(target_arch = "x86_64")]
pub fn project_q2_0_sparse_moe_pb1_avx2(
    gate_payloads: &[&[u8]],
    up_payloads: &[&[u8]],
    down_payloads: &[&[u8]],
    route_weights: &[f32],
    input: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    use rayon::prelude::*;

    let expert_count = gate_payloads.len();
    if expert_count == 0 {
        return Err(Q2DecodeError::EmptyShape);
    }
    if up_payloads.len() != expert_count
        || down_payloads.len() != expert_count
        || route_weights.len() != expert_count
    {
        return Err(Q2DecodeError::ExpertCountMismatch {
            gate: expert_count,
            up: up_payloads.len(),
            down: down_payloads.len(),
            routes: route_weights.len(),
        });
    }
    if let Some(index) = route_weights.iter().position(|weight| !weight.is_finite()) {
        return Err(Q2DecodeError::NonFiniteRouteWeight(index));
    }
    let down_probe = vec![0.0f32; intermediate_dim];
    for expert in 0..expert_count {
        validate_pb1_projection(gate_payloads[expert], input, hidden_dim, intermediate_dim)?;
        validate_pb1_projection(up_payloads[expert], input, hidden_dim, intermediate_dim)?;
        // Only payload geometry is needed here; every expert receives its own
        // activated row in the second phase.
        validate_pb1_projection(
            down_payloads[expert],
            &down_probe,
            intermediate_dim,
            hidden_dim,
        )?;
    }
    if !std::is_x86_feature_detected!("avx2") {
        return Err(Q2DecodeError::Avx2Unavailable);
    }

    let gate_row_bytes = hidden_dim / Q2_0_BLOCK_VALUES * Q2_0_BLOCK_BYTES;
    let down_row_bytes = intermediate_dim / Q2_0_BLOCK_VALUES * Q2_0_BLOCK_BYTES;
    let activated_len =
        expert_count
            .checked_mul(intermediate_dim)
            .ok_or(Q2DecodeError::ArithmeticOverflow(
                "Q2_0 sparse MoE activation length",
            ))?;
    let mut activated = vec![0.0f32; activated_len];
    activated
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let expert = index / intermediate_dim;
            let row = index % intermediate_dim;
            let start = row * gate_row_bytes;
            let end = start + gate_row_bytes;
            let (gate, up) = unsafe {
                q2_pair_row_dot_f32_avx2(
                    &gate_payloads[expert][start..end],
                    &up_payloads[expert][start..end],
                    input,
                )
            };
            *target = gate / (1.0 + (-gate).exp()) * up;
        });

    let mut output = vec![0.0f32; hidden_dim];
    output.par_iter_mut().enumerate().for_each(|(row, target)| {
        let start = row * down_row_bytes;
        let end = start + down_row_bytes;
        let mut sum = 0.0f32;
        for expert in 0..expert_count {
            let expert_input =
                &activated[expert * intermediate_dim..(expert + 1) * intermediate_dim];
            let value =
                unsafe { q2_row_dot_f32_avx2(&down_payloads[expert][start..end], expert_input) };
            sum += value * route_weights[expert];
        }
        *target = sum;
    });
    Ok(output)
}

/// Sparse-MoE Q2 projection using the same per-32-value Q8 activation
/// quantization contract as the CUDA decode kernels.
///
/// This is intended for the CPU expert-miss tier. The Q8 representation is
/// rebuilt after SwiGLU for each expert before its down projection, matching
/// the two quantization boundaries in the admitted GPU path.
pub fn project_q2_0_sparse_moe_pb1_q8(
    gate_payloads: &[&[u8]],
    up_payloads: &[&[u8]],
    down_payloads: &[&[u8]],
    route_weights: &[f32],
    input: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    project_q2_0_moe_pb1_q8(
        gate_payloads,
        up_payloads,
        down_payloads,
        route_weights,
        input,
        hidden_dim,
        intermediate_dim,
        false,
        false,
    )
}

/// Unweighted expert-major outputs for a device-side router reduction. Keeping
/// the rows separate allows CPU and GPU experts to retain the router's order.
pub fn project_q2_0_experts_pb1_q8(
    gate_payloads: &[&[u8]],
    up_payloads: &[&[u8]],
    down_payloads: &[&[u8]],
    input: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    project_q2_0_moe_pb1_q8(
        gate_payloads,
        up_payloads,
        down_payloads,
        &vec![1.0; gate_payloads.len()],
        input,
        hidden_dim,
        intermediate_dim,
        true,
        false,
    )
}

/// Expert-major CPU rows matching the native CUDA linear kernel's 16-lane
/// block/FMA reduction and reciprocal-multiply hidden-Q8 boundary.
pub fn project_q2_0_experts_native_linear_pb1_q8(
    gate_payloads: &[&[u8]],
    up_payloads: &[&[u8]],
    down_payloads: &[&[u8]],
    input: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    project_q2_0_moe_pb1_q8(
        gate_payloads,
        up_payloads,
        down_payloads,
        &vec![1.0; gate_payloads.len()],
        input,
        hidden_dim,
        intermediate_dim,
        true,
        true,
    )
}

/// Native execution blobs: interleaved gate/up code rows, down code rows,
/// gate/up FP16 scale rows, then down FP16 scale rows. No weight expansion.
pub fn project_q2_native_blob_experts_pb1_q8(
    blobs: &[&[u8]],
    input: &[f32],
    hidden: usize,
    intermediate: usize,
) -> Result<Vec<f32>, Q2DecodeError> {
    use rayon::prelude::*;
    if blobs.is_empty() || hidden == 0 || intermediate == 0 {
        return Err(Q2DecodeError::EmptyShape);
    }
    if hidden % 64 != 0 || intermediate % 64 != 0 {
        return Err(Q2DecodeError::InputDimensionNotBlockAligned(
            if hidden % 64 != 0 {
                hidden
            } else {
                intermediate
            },
        ));
    }
    if input.len() != hidden {
        return Err(Q2DecodeError::InputLengthMismatch {
            actual: input.len(),
            expected: hidden,
        });
    }
    let matrix = hidden
        .checked_mul(intermediate)
        .ok_or(Q2DecodeError::ArithmeticOverflow("native Q2 matrix"))?;
    let code_bytes = matrix / 4;
    let scale_bytes = matrix / 64 * 2;
    let expected = (code_bytes + scale_bytes)
        .checked_mul(3)
        .ok_or(Q2DecodeError::ArithmeticOverflow("native Q2 blob"))?;
    for blob in blobs {
        if blob.len() != expected {
            return Err(Q2DecodeError::PayloadLengthMismatch {
                actual: blob.len(),
                expected,
            });
        }
    }
    let (q8, scales) = quantize_q8_1_groups(input);
    let mut activated = vec![
        0.0f32;
        blobs.len().checked_mul(intermediate).ok_or(
            Q2DecodeError::ArithmeticOverflow("native Q2 activations")
        )?
    ];
    activated
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let blob = blobs[index / intermediate];
            let row = index % intermediate;
            let project = |which: usize| {
                let r = row * 2 + which;
                q2_split_row_dot_q8_native_linear(
                    &blob[r * (hidden / 4)..(r + 1) * (hidden / 4)],
                    &blob[code_bytes * 3 + r * (hidden / 64 * 2)
                        ..code_bytes * 3 + (r + 1) * (hidden / 64 * 2)],
                    &q8,
                    &scales,
                )
            };
            let gate = project(0);
            let up = project(1);
            *target = gate / (1.0 + (-gate).exp()) * up;
        });
    let quantized = activated
        .par_chunks(intermediate)
        .map(quantize_native_hidden_q8)
        .collect::<Vec<_>>();
    let mut output = vec![
        0.0f32;
        blobs
            .len()
            .checked_mul(hidden)
            .ok_or(Q2DecodeError::ArithmeticOverflow("native Q2 output"))?
    ];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let expert = index / hidden;
            let row = index % hidden;
            let blob = blobs[expert];
            let code_offset = code_bytes * 2 + row * (intermediate / 4);
            let scale_offset = code_bytes * 3 + scale_bytes * 2 + row * (intermediate / 64 * 2);
            let (q8, scales) = &quantized[expert];
            *target = q2_split_row_dot_q8_native_linear(
                &blob[code_offset..code_offset + intermediate / 4],
                &blob[scale_offset..scale_offset + intermediate / 64 * 2],
                q8,
                scales,
            );
        });
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn project_q2_0_moe_pb1_q8(
    gate_payloads: &[&[u8]],
    up_payloads: &[&[u8]],
    down_payloads: &[&[u8]],
    route_weights: &[f32],
    input: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
    separate_outputs: bool,
    native_linear_order: bool,
) -> Result<Vec<f32>, Q2DecodeError> {
    use rayon::prelude::*;

    let expert_count = gate_payloads.len();
    if expert_count == 0 {
        return Err(Q2DecodeError::EmptyShape);
    }
    if up_payloads.len() != expert_count
        || down_payloads.len() != expert_count
        || route_weights.len() != expert_count
    {
        return Err(Q2DecodeError::ExpertCountMismatch {
            gate: expert_count,
            up: up_payloads.len(),
            down: down_payloads.len(),
            routes: route_weights.len(),
        });
    }
    if let Some(index) = route_weights.iter().position(|weight| !weight.is_finite()) {
        return Err(Q2DecodeError::NonFiniteRouteWeight(index));
    }
    if hidden_dim % 32 != 0 || intermediate_dim % 32 != 0 {
        return Err(Q2DecodeError::InputDimensionNotBlockAligned(
            if hidden_dim % 32 != 0 {
                hidden_dim
            } else {
                intermediate_dim
            },
        ));
    }
    let down_probe = vec![0.0f32; intermediate_dim];
    for expert in 0..expert_count {
        validate_pb1_projection(gate_payloads[expert], input, hidden_dim, intermediate_dim)?;
        validate_pb1_projection(up_payloads[expert], input, hidden_dim, intermediate_dim)?;
        validate_pb1_projection(
            down_payloads[expert],
            &down_probe,
            intermediate_dim,
            hidden_dim,
        )?;
    }

    let (input_q8, input_scales) = quantize_q8_1_groups(input);
    let row_dot: fn(&[u8], &[i8], &[f32]) -> f32 = if native_linear_order {
        q2_row_dot_q8_native_linear
    } else {
        q2_row_dot_q8
    };
    let gate_row_bytes = hidden_dim / Q2_0_BLOCK_VALUES * Q2_0_BLOCK_BYTES;
    let down_row_bytes = intermediate_dim / Q2_0_BLOCK_VALUES * Q2_0_BLOCK_BYTES;
    let activated_len =
        expert_count
            .checked_mul(intermediate_dim)
            .ok_or(Q2DecodeError::ArithmeticOverflow(
                "Q2_0 sparse MoE Q8 activation length",
            ))?;
    let mut activated = vec![0.0f32; activated_len];
    activated
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let expert = index / intermediate_dim;
            let row = index % intermediate_dim;
            let start = row * gate_row_bytes;
            let end = start + gate_row_bytes;
            let gate = row_dot(&gate_payloads[expert][start..end], &input_q8, &input_scales);
            let up = row_dot(&up_payloads[expert][start..end], &input_q8, &input_scales);
            *target = gate / (1.0 + (-gate).exp()) * up;
        });

    let quantized_activated = activated
        .par_chunks(intermediate_dim)
        .map(if native_linear_order {
            quantize_native_hidden_q8
        } else {
            quantize_q8_1_groups
        })
        .collect::<Vec<_>>();
    let output_len = hidden_dim
        .checked_mul(if separate_outputs { expert_count } else { 1 })
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 expert outputs"))?;
    let mut output = vec![0.0f32; output_len];
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, target)| {
            let row = index % hidden_dim;
            let start = row * down_row_bytes;
            let end = start + down_row_bytes;
            if separate_outputs {
                let expert = index / hidden_dim;
                let (q8, scales) = &quantized_activated[expert];
                *target = row_dot(&down_payloads[expert][start..end], q8, scales);
                return;
            }
            let mut sum = 0.0f32;
            for expert in 0..expert_count {
                let (q8, scales) = &quantized_activated[expert];
                let value = row_dot(&down_payloads[expert][start..end], q8, scales);
                sum += value * route_weights[expert];
            }
            *target = sum;
        });
    Ok(output)
}

fn quantize_q8_1_groups(input: &[f32]) -> (Vec<i8>, Vec<f32>) {
    debug_assert_eq!(input.len() % 32, 0);
    let mut q8 = vec![0i8; input.len()];
    let mut scales = vec![0.0f32; input.len() / 32];
    for (group, values) in input.chunks_exact(32).enumerate() {
        let maximum = values
            .iter()
            .map(|value| value.abs())
            .fold(0.0f32, f32::max);
        let scale = if maximum > 0.0 {
            maximum * (1.0 / 127.0)
        } else {
            0.0
        };
        scales[group] = scale;
        let output = &mut q8[group * 32..(group + 1) * 32];
        for (target, value) in output.iter_mut().zip(values) {
            let quantized = if scale > 0.0 {
                (*value / scale).round_ties_even() as i32
            } else {
                0
            };
            *target = quantized.clamp(-127, 127) as i8;
        }
    }
    (q8, scales)
}

fn quantize_native_hidden_q8(input: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q8 = vec![0i8; input.len()];
    let mut scales = vec![0.0f32; input.len() / 32];
    for (group, values) in input.chunks_exact(32).enumerate() {
        let maximum = values.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let inverse = if maximum > 0. { 127.0 / maximum } else { 0. };
        scales[group] = maximum / 127.0;
        for (target, value) in q8[group * 32..(group + 1) * 32].iter_mut().zip(values) {
            *target = (value * inverse).round_ties_even().clamp(-127., 127.) as i8;
        }
    }
    (q8, scales)
}

fn q2_row_dot_q8(weight_row: &[u8], q8: &[i8], q8_scales: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // The SIMD stage is integer-only; scale products and FP32 accumulation
        // retain the scalar group's order rather than reassociating the dot.
        return unsafe { q2_row_dot_q8_avx2(weight_row, q8, q8_scales) };
    }
    q2_row_dot_q8_scalar(weight_row, q8, q8_scales)
}

fn q2_row_dot_q8_scalar(weight_row: &[u8], q8: &[i8], q8_scales: &[f32]) -> f32 {
    debug_assert_eq!(q8.len() % Q2_0_BLOCK_VALUES, 0);
    debug_assert_eq!(
        weight_row.len(),
        q8.len() / Q2_0_BLOCK_VALUES * Q2_0_BLOCK_BYTES
    );
    debug_assert_eq!(q8_scales.len(), q8.len() / 32);
    let mut sum = 0.0f32;
    for (block_index, block) in weight_row.chunks_exact(Q2_0_BLOCK_BYTES).enumerate() {
        let weight_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for half in 0..2 {
            let value_base = block_index * Q2_0_BLOCK_VALUES + half * 32;
            let mut dot = 0i32;
            for index in 0..32 {
                let packed_index = 2 + (half * 32 + index) / 4;
                let shift = ((half * 32 + index) % 4) * 2;
                let code = (block[packed_index] >> shift) & 0x03;
                dot += (i32::from(code) - 1) * i32::from(q8[value_base + index]);
            }
            let activation_scale = q8_scales[block_index * 2 + half];
            sum += weight_scale * activation_scale * dot as f32;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q2_dot32_avx2(packed: *const u8, activation: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let mask = _mm_set1_epi8(3);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let packed = _mm_loadl_epi64(packed.cast());
    let c0 = _mm_and_si128(packed, mask);
    let c1 = _mm_and_si128(_mm_srli_epi16::<2>(packed), mask);
    let c2 = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
    let c3 = _mm_and_si128(_mm_srli_epi16::<6>(packed), mask);
    let c01 = _mm_unpacklo_epi8(c0, c1);
    let c23 = _mm_unpacklo_epi8(c2, c3);
    let codes = _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(_mm_unpacklo_epi16(c01, c23)),
        _mm_unpackhi_epi16(c01, c23),
    );
    let activation = _mm256_loadu_si256(activation.cast());
    // Unsigned codes are [0,3]; subtract the activation sum for zero point -1.
    // Pair sums cannot saturate i16, including activation -128.
    let pairs = _mm256_sub_epi16(
        _mm256_maddubs_epi16(codes, activation),
        _mm256_maddubs_epi16(ones8, activation),
    );
    let dots = _mm256_madd_epi16(pairs, ones16);
    let halves = _mm_add_epi32(
        _mm256_castsi256_si128(dots),
        _mm256_extracti128_si256::<1>(dots),
    );
    let pairs = _mm_hadd_epi32(halves, halves);
    _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q2_row_dot_q8_avx2(weight_row: &[u8], q8: &[i8], q8_scales: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block_index, block) in weight_row.chunks_exact(Q2_0_BLOCK_BYTES).enumerate() {
        let weight_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for half in 0..2 {
            let dot = q2_dot32_avx2(
                block.as_ptr().add(2 + half * 8),
                q8.as_ptr().add(block_index * Q2_0_BLOCK_VALUES + half * 32),
            );
            let activation_scale = q8_scales[block_index * 2 + half];
            sum += weight_scale * activation_scale * dot as f32;
        }
    }
    sum
}

fn q2_row_dot_q8_native_linear(weights: &[u8], q8: &[i8], scales: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return unsafe { q2_row_dot_q8_native_linear_simd(weights, q8, scales) };
    }
    q2_native_linear_dot(weights, q8, scales, |codes, input| {
        (0..32)
            .map(|i| ((codes[i / 4] >> (i % 4 * 2) & 3) as i32 - 1) * input[i] as i32)
            .sum()
    })
}

#[inline(always)]
fn q2_native_linear_dot(
    weights: &[u8],
    q8: &[i8],
    scales: &[f32],
    dot32: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    q2_native_linear_dot_blocks(
        weights.len() / 18,
        q8,
        scales,
        |b| {
            let block = &weights[b * 18..(b + 1) * 18];
            (
                &block[2..],
                f16_to_f32(u16::from_le_bytes([block[0], block[1]])),
            )
        },
        dot32,
    )
}

#[inline(always)]
fn q2_native_linear_dot_blocks<'a>(
    blocks: usize,
    q8: &[i8],
    scales: &[f32],
    weight: impl Fn(usize) -> (&'a [u8], f32),
    dot32: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    let mut lanes = [0.0f32; 16];
    for b in 0..blocks {
        let (codes, scale) = weight(b);
        let a = dot32(&codes[..8], &q8[b * 64..b * 64 + 32]) as f32;
        let c = dot32(&codes[8..16], &q8[b * 64 + 32..(b + 1) * 64]) as f32;
        let combined = scales[b * 2 + 1].mul_add(c, scales[b * 2] * a);
        lanes[b % 16] = scale.mul_add(combined, lanes[b % 16]);
    }
    for offset in [8, 4, 2, 1] {
        for lane in 0..offset {
            lanes[lane] += lanes[lane + offset];
        }
    }
    lanes[0]
}

fn q2_split_row_dot_q8_native_linear(
    codes: &[u8],
    weights: &[u8],
    q8: &[i8],
    scales: &[f32],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return unsafe { q2_split_row_dot_native_simd(codes, weights, q8, scales) };
    }
    q2_native_linear_dot_blocks(
        weights.len() / 2,
        q8,
        scales,
        |b| {
            (
                &codes[b * 16..(b + 1) * 16],
                f16_to_f32(u16::from_le_bytes([weights[b * 2], weights[b * 2 + 1]])),
            )
        },
        |codes, input| {
            (0..32)
                .map(|i| ((codes[i / 4] >> (i % 4 * 2) & 3) as i32 - 1) * input[i] as i32)
                .sum()
        },
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q2_split_row_dot_native_simd(
    codes: &[u8],
    weights: &[u8],
    q8: &[i8],
    scales: &[f32],
) -> f32 {
    q2_native_linear_dot_blocks(
        weights.len() / 2,
        q8,
        scales,
        |b| {
            (
                &codes[b * 16..(b + 1) * 16],
                f16_to_f32(u16::from_le_bytes([weights[b * 2], weights[b * 2 + 1]])),
            )
        },
        |codes, input| q2_dot32_avx2(codes.as_ptr(), input.as_ptr()),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q2_row_dot_q8_native_linear_simd(weights: &[u8], q8: &[i8], scales: &[f32]) -> f32 {
    q2_native_linear_dot(weights, q8, scales, |codes, input| {
        q2_dot32_avx2(codes.as_ptr(), input.as_ptr())
    })
}

fn validate_pb1_projection(
    payload: &[u8],
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
) -> Result<(), Q2DecodeError> {
    if input_dim == 0 || output_dim == 0 {
        return Err(Q2DecodeError::EmptyShape);
    }
    if input_dim % Q2_0_BLOCK_VALUES != 0 {
        return Err(Q2DecodeError::InputDimensionNotBlockAligned(input_dim));
    }
    if input.len() != input_dim {
        return Err(Q2DecodeError::InputLengthMismatch {
            actual: input.len(),
            expected: input_dim,
        });
    }
    let row_bytes = input_dim
        .checked_div(Q2_0_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q2_0_BLOCK_BYTES))
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 row byte length"))?;
    let expected = output_dim
        .checked_mul(row_bytes)
        .ok_or(Q2DecodeError::ArithmeticOverflow("Q2_0 matrix byte length"))?;
    if payload.len() != expected {
        return Err(Q2DecodeError::PayloadLengthMismatch {
            actual: payload.len(),
            expected,
        });
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q2_row_dot_f32_avx2(weight_row: &[u8], input: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setr_epi32, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let mut sum = _mm256_setzero_ps();
    for (block_index, block) in weight_row.chunks_exact(Q2_0_BLOCK_BYTES).enumerate() {
        let scale = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([block[0], block[1]])));
        let input_base = block_index * Q2_0_BLOCK_VALUES;
        for group in 0..8 {
            let first = block[2 + group * 2];
            let second = block[3 + group * 2];
            let weights = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                i32::from(first & 0x03) - 1,
                i32::from((first >> 2) & 0x03) - 1,
                i32::from((first >> 4) & 0x03) - 1,
                i32::from((first >> 6) & 0x03) - 1,
                i32::from(second & 0x03) - 1,
                i32::from((second >> 2) & 0x03) - 1,
                i32::from((second >> 4) & 0x03) - 1,
                i32::from((second >> 6) & 0x03) - 1,
            ));
            let values = _mm256_loadu_ps(input.as_ptr().add(input_base + group * 8));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(values, _mm256_mul_ps(weights, scale)));
        }
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
    lanes.into_iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q2_pair_row_dot_f32_avx2(gate_row: &[u8], up_row: &[u8], input: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setr_epi32, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    debug_assert_eq!(gate_row.len(), up_row.len());
    let mut gate_sum = _mm256_setzero_ps();
    let mut up_sum = _mm256_setzero_ps();
    for (block_index, (gate_block, up_block)) in gate_row
        .chunks_exact(Q2_0_BLOCK_BYTES)
        .zip(up_row.chunks_exact(Q2_0_BLOCK_BYTES))
        .enumerate()
    {
        let gate_scale = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([
            gate_block[0],
            gate_block[1],
        ])));
        let up_scale = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([up_block[0], up_block[1]])));
        let input_base = block_index * Q2_0_BLOCK_VALUES;
        for group in 0..8 {
            let gate_first = gate_block[2 + group * 2];
            let gate_second = gate_block[3 + group * 2];
            let up_first = up_block[2 + group * 2];
            let up_second = up_block[3 + group * 2];
            let gate_weights = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                i32::from(gate_first & 0x03) - 1,
                i32::from((gate_first >> 2) & 0x03) - 1,
                i32::from((gate_first >> 4) & 0x03) - 1,
                i32::from((gate_first >> 6) & 0x03) - 1,
                i32::from(gate_second & 0x03) - 1,
                i32::from((gate_second >> 2) & 0x03) - 1,
                i32::from((gate_second >> 4) & 0x03) - 1,
                i32::from((gate_second >> 6) & 0x03) - 1,
            ));
            let up_weights = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                i32::from(up_first & 0x03) - 1,
                i32::from((up_first >> 2) & 0x03) - 1,
                i32::from((up_first >> 4) & 0x03) - 1,
                i32::from((up_first >> 6) & 0x03) - 1,
                i32::from(up_second & 0x03) - 1,
                i32::from((up_second >> 2) & 0x03) - 1,
                i32::from((up_second >> 4) & 0x03) - 1,
                i32::from((up_second >> 6) & 0x03) - 1,
            ));
            let values = _mm256_loadu_ps(input.as_ptr().add(input_base + group * 8));
            gate_sum = _mm256_add_ps(
                gate_sum,
                _mm256_mul_ps(values, _mm256_mul_ps(gate_weights, gate_scale)),
            );
            up_sum = _mm256_add_ps(
                up_sum,
                _mm256_mul_ps(values, _mm256_mul_ps(up_weights, up_scale)),
            );
        }
    }
    let mut gate_lanes = [0.0f32; 8];
    let mut up_lanes = [0.0f32; 8];
    _mm256_storeu_ps(gate_lanes.as_mut_ptr(), gate_sum);
    _mm256_storeu_ps(up_lanes.as_mut_ptr(), up_sum);
    (gate_lanes.into_iter().sum(), up_lanes.into_iter().sum())
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 0x1);
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let f32_bits = if exponent == 0 {
        if mantissa == 0 {
            sign << 31
        } else {
            let mut unbiased_exponent = -14i32;
            let mut normalized_mantissa = mantissa;
            while (normalized_mantissa & 0x400) == 0 {
                normalized_mantissa <<= 1;
                unbiased_exponent -= 1;
            }
            normalized_mantissa &= 0x3ff;
            let exponent32 = (unbiased_exponent + 127) as u32;
            (sign << 31) | (exponent32 << 23) | (normalized_mantissa << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mantissa << 13)
    } else {
        let exponent32 = (exponent as i32 - 15 + 127) as u32;
        (sign << 31) | (exponent32 << 23) | (mantissa << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed_block(scale: u16, mut codes: impl FnMut(usize) -> u8) -> [u8; Q2_0_BLOCK_BYTES] {
        let mut block = [0u8; Q2_0_BLOCK_BYTES];
        block[..2].copy_from_slice(&scale.to_le_bytes());
        for index in 0..Q2_0_BLOCK_VALUES {
            block[2 + index / 4] |= (codes(index) & 0x03) << ((index % 4) * 2);
        }
        block
    }

    #[test]
    fn block_decodes_four_codes_in_little_endian_order() {
        let block = packed_block(0x3c00, |index| (index % 4) as u8);
        let output = decode_q2_0(&block, 64).unwrap();
        assert_eq!(&output[..8], &[-1.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn direct_projection_matches_decoded_reference_order() {
        let first = packed_block(0x3800, |index| (index % 4) as u8);
        let second = packed_block(0xbc00, |index| ((index + 1) % 4) as u8);
        let mut payload = Vec::new();
        payload.extend_from_slice(&first);
        payload.extend_from_slice(&second);
        let input: Vec<f32> = (0..64).map(|index| index as f32 / 17.0 - 1.0).collect();
        let decoded = decode_q2_0(&payload, 128).unwrap();
        let expected = [
            decoded[..64]
                .iter()
                .zip(&input)
                .fold(0.0f32, |sum, (weight, value)| sum + weight * value),
            decoded[64..]
                .iter()
                .zip(&input)
                .fold(0.0f32, |sum, (weight, value)| sum + weight * value),
        ];
        let actual = project_q2_0(&payload, &input, 2).unwrap();
        assert_eq!(actual[0].to_bits(), expected[0].to_bits());
        assert_eq!(actual[1].to_bits(), expected[1].to_bits());
    }

    #[test]
    fn batch_projection_reuses_one_weight_matrix() {
        let block = packed_block(0x3c00, |_| 2);
        let input = vec![1.0f32; 128];
        let output = project_q2_0_batch(&block, &input, 2, 64, 1).unwrap();
        assert_eq!(output, vec![64.0, 64.0]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_projection_and_swiglu_track_scalar_reference() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut payload = Vec::new();
        for row in 0..8 {
            for block in 0..2 {
                payload.extend_from_slice(&packed_block(0x3000 + row, |index| {
                    ((index + row as usize + block) % 4) as u8
                }));
            }
        }
        let input = (0..128)
            .map(|index| (index as f32 * 0.03125).sin())
            .collect::<Vec<_>>();
        let scalar = project_q2_0(&payload, &input, 8).unwrap();
        let avx2 = project_q2_0_pb1_avx2(&payload, &input, 128, 8).unwrap();
        for (expected, actual) in scalar.iter().zip(&avx2) {
            assert!((expected - actual).abs() <= 1.0e-4);
        }
        let swiglu = project_q2_0_swiglu_pb1_avx2(&payload, &payload, &input, 128, 8).unwrap();
        for (projected, actual) in avx2.iter().zip(swiglu) {
            let expected = projected / (1.0 + (-projected).exp()) * projected;
            assert!((expected - actual).abs() <= 1.0e-4);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn batched_sparse_moe_matches_individual_avx2_experts() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        const HIDDEN: usize = 128;
        const INTERMEDIATE: usize = 64;
        let build_payload = |rows: usize, cols: usize, offset: usize| {
            let mut payload = Vec::new();
            for row in 0..rows {
                for block in 0..cols / Q2_0_BLOCK_VALUES {
                    payload.extend_from_slice(&packed_block(
                        0x3400 + ((row + offset) % 8) as u16,
                        |index| ((index + row + block + offset) % 4) as u8,
                    ));
                }
            }
            payload
        };
        let gates = [
            build_payload(INTERMEDIATE, HIDDEN, 0),
            build_payload(INTERMEDIATE, HIDDEN, 3),
        ];
        let ups = [
            build_payload(INTERMEDIATE, HIDDEN, 1),
            build_payload(INTERMEDIATE, HIDDEN, 5),
        ];
        let downs = [
            build_payload(HIDDEN, INTERMEDIATE, 2),
            build_payload(HIDDEN, INTERMEDIATE, 7),
        ];
        let routes = [0.625f32, 0.375f32];
        let input = (0..HIDDEN)
            .map(|index| (index as f32 * 0.017).cos())
            .collect::<Vec<_>>();

        let mut expected = vec![0.0f32; HIDDEN];
        for expert in 0..gates.len() {
            let activated = project_q2_0_swiglu_pb1_avx2(
                &gates[expert],
                &ups[expert],
                &input,
                HIDDEN,
                INTERMEDIATE,
            )
            .unwrap();
            let down =
                project_q2_0_pb1_avx2(&downs[expert], &activated, INTERMEDIATE, HIDDEN).unwrap();
            for (target, value) in expected.iter_mut().zip(down) {
                *target += value * routes[expert];
            }
        }
        let actual = project_q2_0_sparse_moe_pb1_avx2(
            &[&gates[0], &gates[1]],
            &[&ups[0], &ups[1]],
            &[&downs[0], &downs[1]],
            &routes,
            &input,
            HIDDEN,
            INTERMEDIATE,
        )
        .unwrap();
        for (expected, actual) in expected.iter().zip(actual) {
            assert!((expected - actual).abs() <= 1.0e-5);
        }
    }

    #[test]
    fn malformed_contracts_fail_closed() {
        assert!(matches!(
            decode_q2_0(&[], 0),
            Err(Q2DecodeError::EmptyShape)
        ));
        assert!(matches!(
            decode_q2_0(&[0; 18], 63),
            Err(Q2DecodeError::InputDimensionNotBlockAligned(63))
        ));
        assert!(matches!(
            project_q2_0(&[0; 18], &[0.0; 64], 2),
            Err(Q2DecodeError::PayloadLengthMismatch {
                actual: 18,
                expected: 36
            })
        ));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_avx2_preserves_scalar_bits_for_codes_extremes_and_unaligned_rows() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x917ac3a93b2c7d13u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for blocks in [1, 2, 3, 10, 40, 160] {
            let mut weights = vec![0u8];
            let mut input = vec![0i8];
            let mut scales = Vec::new();
            for block in 0..blocks {
                let scale = [0, 1, 0x03ff, 0x0400, 0x3000, 0xb400, 0x3c00][block % 7];
                weights.extend_from_slice(&packed_block(scale, |_| (next() % 4) as u8));
                for index in 0..64 {
                    input.push(match index % 9 {
                        0 => -128,
                        1 => 127,
                        2 => 0,
                        _ => next() as i8,
                    });
                }
                scales.push((next() % 1000) as f32 / 9999.0);
                scales.push((next() % 1000) as f32 / 7777.0);
            }
            let expected = q2_row_dot_q8_scalar(&weights[1..], &input[1..], &scales);
            let actual = unsafe { q2_row_dot_q8_avx2(&weights[1..], &input[1..], &scales) };
            assert_eq!(expected.to_bits(), actual.to_bits(), "blocks={blocks}");
            assert_eq!(
                expected.to_bits(),
                q2_row_dot_q8(&weights[1..], &input[1..], &scales).to_bits()
            );
        }
        for code in 0..4 {
            for activation in [-128, -127, -1, 0, 1, 127] {
                let block = packed_block(0x3c00, |_| code);
                let q8 = vec![activation; 64];
                let expected = q2_row_dot_q8_scalar(&block, &q8, &[0.25, 0.75]);
                let actual = unsafe { q2_row_dot_q8_avx2(&block, &q8, &[0.25, 0.75]) };
                assert_eq!(expected.to_bits(), actual.to_bits());
            }
        }
    }

    #[test]
    fn native_linear_row_matches_independent_lane_fma_oracle() {
        for blocks in [1, 10, 16, 17, 40] {
            let weights = (0..blocks)
                .flat_map(|b| {
                    packed_block(0x2400 + b as u16, |i| ((i * 7 + i / 3 + b * 11) % 4) as u8)
                })
                .collect::<Vec<_>>();
            let q8 = (0..blocks * 64)
                .map(|i| ((i * 31 % 255) as i16 - 127) as i8)
                .collect::<Vec<_>>();
            let scales = (0..blocks * 2)
                .map(|i| (i % 7 + 1) as f32 / 117.0)
                .collect::<Vec<_>>();
            let mut lanes = [0.0f32; 16];
            for lane in 0..16 {
                for b in (lane..blocks).step_by(16) {
                    let mut dots = [0i32; 2];
                    for i in 0..64 {
                        let code = (weights[b * 18 + 2 + i / 4] >> (i % 4 * 2)) & 3;
                        dots[i / 32] += (code as i32 - 1) * q8[b * 64 + i] as i32;
                    }
                    let scale =
                        f16_to_f32(u16::from_le_bytes([weights[b * 18], weights[b * 18 + 1]]));
                    lanes[lane] = scale.mul_add(
                        scales[b * 2 + 1].mul_add(dots[1] as f32, scales[b * 2] * dots[0] as f32),
                        lanes[lane],
                    );
                }
            }
            for offset in [8, 4, 2, 1] {
                let previous = lanes;
                for lane in 0..16 {
                    lanes[lane] += previous[lane ^ offset];
                }
            }
            assert_eq!(
                q2_row_dot_q8_native_linear(&weights, &q8, &scales).to_bits(),
                lanes[0].to_bits()
            );
        }
    }

    #[test]
    fn native_blob_rows_match_canonical_native_order_for_every_output() {
        const H: usize = 256;
        const I: usize = 128;
        let make = |salt| {
            (0..H * I / 64)
                .flat_map(|b| {
                    packed_block(0x2400 + (b % 19) as u16, |i| {
                        ((i * 11 + i / 3 + b * 5 + salt) % 4) as u8
                    })
                })
                .collect::<Vec<_>>()
        };
        let gates = [make(0), make(1)];
        let ups = [make(2), make(3)];
        let downs = [make(4), make(5)];
        let mut blobs = Vec::new();
        for expert in 0..2 {
            let mut blob = vec![0u8; H * I / 64 * 18 * 3];
            for (payload, rows, cols, down, which) in [
                (&gates[expert], I, H, false, 0),
                (&ups[expert], I, H, false, 1),
                (&downs[expert], H, I, true, 0),
            ] {
                for row in 0..rows {
                    for block in 0..cols / 64 {
                        let src = (row * (cols / 64) + block) * 18;
                        let out_row = if down { row } else { row * 2 + which };
                        let code =
                            if down { H * I / 2 } else { 0 } + out_row * (cols / 4) + block * 16;
                        let scale = H * I / 4 * 3
                            + if down { H * I / 64 * 4 } else { 0 }
                            + (out_row * (cols / 64) + block) * 2;
                        blob[code..code + 16].copy_from_slice(&payload[src + 2..src + 18]);
                        blob[scale..scale + 2].copy_from_slice(&payload[src..src + 2]);
                    }
                }
            }
            blobs.push(blob);
        }
        let input = (0..H).map(|i| (i as f32 * 0.011).cos()).collect::<Vec<_>>();
        let expected = project_q2_0_experts_native_linear_pb1_q8(
            &[&gates[0], &gates[1]],
            &[&ups[0], &ups[1]],
            &[&downs[0], &downs[1]],
            &input,
            H,
            I,
        )
        .unwrap();
        let actual =
            project_q2_native_blob_experts_pb1_q8(&[&blobs[0], &blobs[1]], &input, H, I).unwrap();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(project_q2_native_blob_experts_pb1_q8(&[&[]], &input, H, I).is_err());
        assert!(project_q2_native_blob_experts_pb1_q8(&[], &input, H, I).is_err());
    }

    #[test]
    fn q8_sparse_moe_matches_scalar_gate_activation_and_down_reference() {
        const HIDDEN: usize = 256;
        const INTERMEDIATE: usize = 128;
        let payload = |rows: usize, cols: usize, salt: usize| {
            (0..rows * cols / 64)
                .flat_map(|block| {
                    packed_block(0x2000 + (block % 29) as u16, |i| {
                        ((i * 13 + block * 7 + salt + i / 3) % 4) as u8
                    })
                })
                .collect::<Vec<_>>()
        };
        let gates = (0..3)
            .map(|i| payload(INTERMEDIATE, HIDDEN, i))
            .collect::<Vec<_>>();
        let ups = (0..3)
            .map(|i| payload(INTERMEDIATE, HIDDEN, i + 2))
            .collect::<Vec<_>>();
        let downs = (0..3)
            .map(|i| payload(HIDDEN, INTERMEDIATE, i + 1))
            .collect::<Vec<_>>();
        let input = (0..HIDDEN)
            .map(|i| (i as f32 * 0.051).cos())
            .collect::<Vec<_>>();
        let routes = [0.125, 0.5, 0.375];
        let (q8, scales) = quantize_q8_1_groups(&input);
        let mut expected = vec![0.0f32; HIDDEN];
        for expert in 0..3 {
            let activated = (0..INTERMEDIATE)
                .map(|row| {
                    let start = row * (HIDDEN / 64 * 18);
                    let end = start + HIDDEN / 64 * 18;
                    let gate = q2_row_dot_q8_scalar(&gates[expert][start..end], &q8, &scales);
                    let up = q2_row_dot_q8_scalar(&ups[expert][start..end], &q8, &scales);
                    gate / (1.0 + (-gate).exp()) * up
                })
                .collect::<Vec<_>>();
            let (q8, scales) = quantize_q8_1_groups(&activated);
            for (row, target) in expected.iter_mut().enumerate() {
                let start = row * (INTERMEDIATE / 64 * 18);
                let end = start + INTERMEDIATE / 64 * 18;
                *target +=
                    q2_row_dot_q8_scalar(&downs[expert][start..end], &q8, &scales) * routes[expert];
            }
        }
        let actual = project_q2_0_sparse_moe_pb1_q8(
            &gates.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &ups.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &downs.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &routes,
            &input,
            HIDDEN,
            INTERMEDIATE,
        )
        .unwrap();
        let rows = project_q2_0_experts_pb1_q8(
            &gates.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &ups.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &downs.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &input,
            HIDDEN,
            INTERMEDIATE,
        )
        .unwrap();
        assert_eq!(rows.len(), 3 * HIDDEN);
        for row in 0..HIDDEN {
            let mut sum = 0.0f32;
            for expert in 0..3 {
                sum += rows[expert * HIDDEN + row] * routes[expert];
            }
            assert_eq!(sum.to_bits(), actual[row].to_bits());
        }
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
